import numpy as np
import pytest

import pytensor
import pytensor.scalar as ps
import pytensor.tensor as pt
from pytensor import shared
from pytensor.assumptions import assume
from pytensor.compile.maker import function
from pytensor.compile.mode import Mode, get_default_mode, get_mode
from pytensor.compile.ops import DeepCopyOp
from pytensor.configdefaults import config
from pytensor.graph import FunctionGraph, rewrite_graph, vectorize_graph
from pytensor.graph.basic import Constant, Variable, equal_computations
from pytensor.graph.rewriting.basic import check_stack_trace, in2out, out2in
from pytensor.tensor.basic import Alloc, ExtractDiag, _convert_to_int8
from pytensor.tensor.blockwise import Blockwise
from pytensor.tensor.elemwise import Elemwise
from pytensor.tensor.math import Dot, dot, exp, sqr
from pytensor.tensor.rewriting.fused_elemwise import FusedElemwise
from pytensor.tensor.rewriting.subtensor import (
    _index_provably_unique,
    _slice_to_arange,
    local_add_of_sparse_write,
    local_adv_idx_to_slice,
    local_advanced_read_of_write_constant_indices,
    local_basic_read_of_write_constant_indices,
    local_blockwise_inc_subtensor,
    local_inc_subtensor_remove_broadcastable_index,
    local_join_subtensors,
    local_read_of_write_same_indices,
    local_reads_of_shared_basic_write,
    local_sum_of_basic_write,
    local_useless_slice,
    local_write_of_write_same_indices,
)
from pytensor.tensor.shape import (
    Shape_i,
    SpecifyShape,
    specify_shape,
)
from pytensor.tensor.subtensor import (
    AdvancedIncSubtensor,
    AdvancedSubtensor,
    IncSubtensor,
    Subtensor,
    advanced_inc_subtensor1,
    inc_subtensor,
    set_subtensor,
    slice_len,
)
from pytensor.tensor.type import (
    bmatrix,
    col,
    dmatrix,
    fmatrix,
    iscalar,
    ivector,
    lvector,
    matrix,
    scalar,
    tensor,
    tensor3,
    tensor4,
    vector,
)
from tests import unittest_tools as utt


mode_opt = config.mode
if mode_opt == "FAST_COMPILE":
    mode_opt = "FAST_RUN"
mode_opt = get_mode(mode_opt)


@pytest.mark.parametrize("s", [slice(None), slice(None, None, -1)])
@pytest.mark.parametrize("op", [set_subtensor, inc_subtensor], ids=["set", "inc"])
def test_local_useless_inc_subtensor(op, s):
    x = matrix("x")
    y = matrix("y")

    mode = get_default_mode().including("local_useless_inc_subtensor")

    dx = np.asarray([[2, 3]], dtype=config.floatX)
    dy = np.asarray([[3, 4]], dtype=config.floatX)
    # inc(x[:, s], y) writes y into the s-view of x, so when the result is
    # viewed normally the y values appear at positions y[:, s] (e.g. reversed
    # for s=::-1).  Set is the same, sans the base.
    expected = (dx + dy[:, s]) if op is inc_subtensor else dy[:, s]

    # Without shape info: rewrite fires but inserts alloc to handle broadcast
    o = op(x[:, s], y)
    f = function([x, y], o, mode=mode)
    topo = f.maker.fgraph.toposort()
    assert not any(isinstance(n.op, IncSubtensor) for n in topo)
    np.testing.assert_array_equal(f(dx, dy), expected)

    # With shape info: rewrite fires without alloc
    o_shape = op(x[:, s], specify_shape(y, x.shape))
    f_shape = function([x, y], o_shape, mode=mode)
    topo = f_shape.maker.fgraph.toposort()
    assert not any(isinstance(n.op, IncSubtensor | Alloc) for n in topo)
    np.testing.assert_array_equal(f_shape(dx, dy), expected)


def test_local_useless_setsubtensor_alloc_empty():
    """SetSubtensor(AllocEmpty(1, n), y, :1) -> y when y fills the buffer.

    This is the pattern produced by scan_reduce_trace for sit_sot with buffer=1.
    local_useless_slice canonicalizes [:1] to [:] on the size-1 dim,
    then local_useless_inc_subtensor removes the SetSubtensor entirely.
    """
    from pytensor.graph.rewriting.utils import rewrite_graph
    from pytensor.tensor.basic import AllocEmpty

    y = matrix("y", shape=(1, 5))
    x = AllocEmpty("float64")(pt.constant(1), pt.constant(5))
    buf = set_subtensor(x[:1], y)
    result = rewrite_graph(buf, include=("specialize",))
    utt.assert_equal_computations([result], [y], original=[buf])


def test_local_useless_inc_subtensor_increment_zeros():
    r"""Make sure we remove `IncSubtensor`\s that are increments on entire zero arrays."""
    y = matrix("y")

    s = pt.zeros((2, 2))[:, :]
    o_shape = inc_subtensor(s, specify_shape(y, s.shape))

    result = utt.RewriteTester([y], [o_shape])
    result.assert_graph(specify_shape(y, (2, 2)))


def test_local_useless_inc_subtensor_no_opt():
    r"""Make sure we don't remove `IncSubtensor`\s that involve slices with steps that skip elements and non-zero increments."""
    x = matrix("x")
    y = matrix("y")

    # Stepped slice — can't be removed.
    s = x[:, ::2]
    o_shape = set_subtensor(s, specify_shape(y, s.shape))
    result = utt.RewriteTester([x, y], [o_shape])
    result.assert_graph(o_shape)
    result.assert_eval([[2, 3, 6, 7]], [[8, 9]])

    # Increment with a non-constant target array, full slices collapse to x + y.
    s = x[:, :]
    o_shape = inc_subtensor(s, specify_shape(y, s.shape))
    result = utt.RewriteTester([x, y], [o_shape])
    result.assert_graph(x + specify_shape(y, x.shape))
    result.assert_eval([[1, 2], [3, 4]], [[10, 20], [30, 40]])

    # Increment with a non-zero constant target array, same collapse to x + y.
    # ``ones`` has a static shape, so ``ones.shape`` folds to the constants (2, 2).
    ones = pt.ones((2, 2))
    s = ones[:, :]
    o_shape = inc_subtensor(s, specify_shape(y, s.shape))
    result = utt.RewriteTester([y], [o_shape])
    result.assert_graph(ones + specify_shape(y, (2, 2)))
    result.assert_eval([[10, 20], [30, 40]])


def test_local_add_of_sparse_write():
    """``x + set(zeros, v, idx) -> inc(x, v, idx)``: avoid materialising
    the dense sparse representation when adding a sparse set into a base.

    The set form needs duplicate-free ``idx`` (a dense set is last-wins). The
    inc form ``x + inc(zeros, v, idx)`` is rewritten unconditionally: inc applies
    the same per-position delta on both sides, so duplicates accumulate
    identically.
    """
    sparse_rewriter = in2out(local_add_of_sparse_write, name="add_of_sparse_write")

    x = vector("x")
    v = vector("v")
    idx = ivector("idx")

    # set-into-zeros with a provably unique index is rewritten: a dense set into
    # zeros equals a sparse inc only when each position is written exactly once.
    cst = np.array([1, 3])
    out = x + pt.zeros(x.shape)[cst].set(v)
    rewritten = rewrite_graph(out, include=[], custom_rewrite=sparse_rewriter)
    utt.assert_equal_computations([rewritten], [x[cst].inc(v)], strict_dtype=False)

    f = function([x, v], out)
    f_ref = function([x, v], out, mode=Mode(linker="py", optimizer=None))
    dx = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=config.floatX)
    dv = np.array([10.0, 20.0], dtype=config.floatX)
    np.testing.assert_allclose(f(dx, dv), f_ref(dx, dv))

    # set-into-zeros with a possibly-duplicated index is left alone: a dense set
    # is last-wins, while a sparse inc would accumulate at repeated positions.
    # ``assert_eval`` with a duplicated index pins the soundness independently of
    # the graph check: a wrongly-collapsed inc would accumulate at the repeated
    # position (index 1 -> 2 + 10 + 20 instead of 2 + 20).
    out_set_unsafe = x + pt.zeros(x.shape)[idx].set(v)
    result = utt.RewriteTester(
        [x, v, idx], [out_set_unsafe], include=[], custom_rewrite=sparse_rewriter
    )
    result.assert_graph(out_set_unsafe)
    result.assert_eval(dx, dv, np.array([1, 1], dtype="int32"))

    # inc-into-zeros with unique constant indices is rewritten.
    out_inc = x + pt.zeros(x.shape)[np.array([1, 3])].inc(v)
    rewritten_inc = rewrite_graph(out_inc)
    utt.assert_equal_computations(
        [rewritten_inc], [x[np.array([1, 3])].inc(v)], strict_dtype=False
    )

    # inc-into-zeros with a non-constant (potentially duplicated) index is
    # rewritten unconditionally: inc accumulates the same per-position delta
    # whether the base is zeros (then added to x) or x itself. ``assert_eval``
    # with a duplicated index pins the soundness: index 1 -> 2 + 10 + 20 on both
    # the original and the rewritten graph.
    out_dup = x + pt.zeros(x.shape)[idx].inc(v)
    result_dup = utt.RewriteTester(
        [x, v, idx], [out_dup], include=[], custom_rewrite=sparse_rewriter
    )
    result_dup.assert_graph(x[idx].inc(v))
    result_dup.assert_eval(dx, dv, np.array([1, 1], dtype="int32"))

    # Basic (scalar) inc-into-zeros is trivially unique and should be rewritten.
    s = iscalar("s")
    out_basic = x + pt.zeros(x.shape)[s].inc(v[0])
    rewritten_basic = rewrite_graph(
        out_basic, include=[], custom_rewrite=sparse_rewriter
    )
    utt.assert_equal_computations(
        [rewritten_basic], [x[s].inc(v[0])], strict_dtype=False
    )

    # set-into-zeros with jointly-unique advanced indices (neither axis unique on
    # its own) is rewritten via the joint-uniqueness check on the set path.
    X = matrix("X")
    rows = pt.constant(np.array([0, 1, 1], dtype="int32"))
    cols = pt.constant(np.array([0, 0, 1], dtype="int32"))
    out_joint = X + pt.zeros(X.shape)[rows, cols].set(v)
    rewritten_joint = rewrite_graph(
        out_joint, include=[], custom_rewrite=sparse_rewriter
    )
    utt.assert_equal_computations([rewritten_joint], [X[rows, cols].inc(v)])

    # set-into-zeros with a jointly-duplicated advanced index is left alone (the
    # (1, 1) coordinate repeats), since a dense set there is last-wins.
    dup_rows = pt.constant(np.array([0, 1, 1], dtype="int32"))
    dup_cols = pt.constant(np.array([0, 1, 1], dtype="int32"))
    out_joint_dup = X + pt.zeros(X.shape)[dup_rows, dup_cols].set(v)
    rewritten_joint_dup = rewrite_graph(
        out_joint_dup, include=[], custom_rewrite=sparse_rewriter
    )
    utt.assert_equal_computations([rewritten_joint_dup], [out_joint_dup])

    # A bounded slice flattens its (symbolic) bounds into the index variables;
    # those must not be mistaken for advanced indices. With a leading slice and a
    # unique advanced index the sparse write still collapses.
    w = matrix("w")
    u = pt.constant(np.array([0, 2], dtype="int32"))
    lo, hi = iscalar("lo"), iscalar("hi")
    out_slice = X + pt.zeros(X.shape)[lo:hi, u].set(w)
    rewritten_slice = rewrite_graph(
        out_slice, include=[], custom_rewrite=sparse_rewriter
    )
    utt.assert_equal_computations(
        [rewritten_slice], [X[lo:hi, u].inc(w)], strict_dtype=False
    )


def test_local_add_of_sparse_write_broadcast():
    """A broadcast ``x`` is alloc'd up to the base it replaces; a broadcast write,
    in any of its spellings, is left alone.
    """
    sparse_rewriter = in2out(local_add_of_sparse_write, name="add_of_sparse_write")

    def rewrite(inputs, out):
        return utt.RewriteTester(
            inputs, [out], include=[], custom_rewrite=sparse_rewriter
        )

    # ``x`` is the broadcast side: it must be alloc'd before it can be written into.
    y = vector("y", shape=(1,))
    v = vector("v", shape=(3,))
    idx3 = np.array([0, 2, 4])
    zeros = pt.zeros((7,))
    result = rewrite([y, v], y + zeros[idx3].inc(v))
    result.assert_graph(pt.alloc(y, 7)[idx3].inc(v))
    result.assert_eval(
        np.array([10.0], dtype=config.floatX),
        np.array([1.0, 2.0, 3.0], dtype=config.floatX),
    )

    # The write is the broadcast side, whether the add gives it a new dim or
    # stretches a size-1 one it already has.
    idx = np.array([0, 2])
    m = matrix("m", shape=(3, 4))
    w = vector("w", shape=(2,))
    ws = matrix("ws", shape=(2, 1))
    for inputs, write in (
        ([m, w], pt.zeros((4,))[idx].set(w)),
        ([m, ws], pt.zeros((3, 1))[idx].set(ws)),
        ([m, w], pt.zeros((3, 1))[idx, 0].set(w)),
    ):
        out = m + write
        rewrite(inputs, out).assert_graph(out)


def test_local_add_of_sparse_write_dtype():
    """Neither the write's cast of ``v`` to the base dtype nor the add's own output
    dtype may be dropped when the write collapses into ``x``.
    """
    sparse_rewriter = in2out(local_add_of_sparse_write, name="add_of_sparse_write")

    def rewrite(inputs, out):
        return utt.RewriteTester(
            inputs, [out], include=[], custom_rewrite=sparse_rewriter
        )

    idx = np.array([0, 2, 4])
    v = vector("v", dtype="float64", shape=(3,))

    # A base narrower than the add truncates ``v`` before the add ever sees it.
    x = vector("x", dtype="float64", shape=(7,))
    result = rewrite([x, v], x + pt.zeros((7,), dtype="int64")[idx].set(v))
    result.assert_graph(x[idx].inc(v.astype("int64")))
    result.assert_eval(np.zeros(7), np.array([1.7, 2.3, 3.9]))

    # An ``x`` narrower than the add is cast up, so the write can land in it.
    xi = vector("xi", dtype="int32", shape=(7,))
    result = rewrite([xi, v], xi + pt.zeros((7,), dtype="float64")[idx].set(v))
    result.assert_graph(xi.astype("float64")[idx].inc(v))
    result.assert_eval(np.arange(7, dtype="int32"), np.array([1.5, 2.5, 3.5]))


class TestIndexProvablyUniqueArange:
    """An ``arange`` index is duplicate-free when its entries don't wrap around
    zero, i.e. they all share a sign. ``_index_provably_unique`` proves this for
    non-negative ascending ranges (symbolic-friendly) and, with constant bounds,
    for any single-signed range regardless of step direction."""

    def test_arange(self):
        k = iscalar("k")
        n = vector("v").shape[0]

        def unique(arange):
            return _index_provably_unique(arange, None)

        # Non-negative, symbolic-friendly (proved without constant bounds).
        assert unique(pt.arange(k)) is True
        assert unique(pt.arange(n)) is True  # n = shape, provably >= 0
        assert unique(pt.arange(2, k)) is True
        assert unique(pt.arange(n, 0, -1)) is True  # reverse range, both bounds >= 0

        # Descending into a non-negative stop: entries > stop >= 0, any start.
        assert unique(pt.arange(k, 0, -1)) is True
        assert unique(pt.arange(k, 5, -1)) is True

        # Descending from a negative start: entries <= start < 0, any stop.
        assert unique(pt.arange(-1, k, -1)) is True

        # Constant single-signed ranges, either step direction.
        assert unique(pt.arange(2, 6)) is True
        assert unique(pt.arange(-6, -2)) is True  # all negative
        assert unique(pt.arange(5, -1, -1)) is True  # descending, [5..0]
        assert (
            unique(pt.arange(6, -2, -2)) is True
        )  # descending, [6,4,2,0], overshoots stop
        assert (
            unique(pt.arange(-5, 1, 3)) is True
        )  # ascending, [-5,-2], overshoots stop
        assert unique(pt.arange(-1, -6, -1)) is True  # descending, all negative

        # Straddling zero -> may wrap -> not provably unique.
        assert unique(pt.arange(-2, 2)) is False
        assert unique(pt.arange(0, -5, -1)) is False  # 0 with negatives

    def test_shifted_arange(self):
        """A constant shift slides the whole range, so folding it into the bounds
        decides uniqueness -- a shift can rescue a straddling range or ruin a
        single-signed one."""
        k = iscalar("k")

        def unique(arange):
            return _index_provably_unique(arange, None)

        # Shifted clear of zero: unique even though the unshifted range is not.
        assert unique(pt.arange(-5, 5) + 5) is True
        assert unique(pt.arange(-5, 5) + 6) is True
        assert unique(pt.arange(5) - 10) is True  # shifted to all-negative

        # Still straddling after the shift.
        assert unique(pt.arange(-5, 5) + 1) is False
        assert unique(pt.arange(5) - 2) is False

        # Symbolic stop: a non-negative start and positive step still suffice.
        assert unique(pt.arange(k) + 2) is True
        assert unique(2 + pt.arange(k)) is True
        assert unique(pt.arange(k) - 2) is False  # start -2, may straddle

        # Descending and negative ranges shift the same way: the entry count depends
        # only on ``stop - start`` and the step, both of which a shift preserves.
        assert unique(pt.arange(10, 0, -1) + 5) is True  # [15..6]
        assert unique(pt.arange(10, 0, -1) - 5) is False  # [5..-4] straddles
        assert unique(pt.arange(-1, -9, -2) - 1) is True  # [-2,-4,-6,-8]
        assert unique(pt.arange(-1, -9, -2) + 1) is False  # [0,-2,-4,-6] straddles

        # The shifted bound can outgrow the dtype the original bounds were stored in
        # (``arange(5)`` carries int8 bounds).
        assert unique(pt.arange(5) + 200) is True
        assert unique(pt.arange(5) - 200) is True

        # A symbolic shift leaves the range's position unknown.
        assert unique(pt.arange(k) + lvector("i")) is False
        assert unique(pt.arange(k) + pt.arange(k)) is False

        # Sign not statically known.
        assert unique(pt.arange(5, k, -1)) is False  # unknown stop sign
        assert unique(pt.arange(k, 5)) is False  # unknown start sign
        assert unique(pt.arange(k, -5, -1)) is False  # unknown start, neg stop


class TestLocalUselessSubtensor:
    x = matrix("x")
    s = ps.int32("s")
    mode = mode_opt.including("local_useless_subtensor", "local_adv_idx_to_slice")

    @pytest.mark.parametrize(
        "idx",
        [
            (slice(0, None),),
            (slice(0, None), slice(0, None)),
        ],
    )
    def test_local_useless_subtensor_1(self, idx):
        f = function([self.x], exp(self.x).__getitem__(idx), mode=self.mode)
        prog = f.maker.fgraph.toposort()
        assert prog[0].op == exp
        assert len(prog) == 1

        x_val = np.array([[0, 1, 2], [3, 4, 5]], dtype=pytensor.config.floatX)
        idx_val = idx
        exp_res = np.exp(x_val)[idx_val]
        res = f(x_val)
        assert np.allclose(res, exp_res)

    @pytest.mark.parametrize(
        "idx, res",
        [
            ((slice(0, 2),), True),
            ((slice(0, 2), slice(0, None)), True),
            ((slice(0, 2), slice(0, 3)), True),
            ((slice(0, None), slice(0, 3)), True),
            ((slice(0, 3), slice(0, 13)), True),
            ((slice(0, 3), slice(0, 2)), False),
            ((slice(0, 1), slice(0, None)), False),
            ((slice(0, 1), 1), False),
        ],
    )
    def test_local_useless_subtensor_2(self, idx, res):
        x_c = specify_shape(self.x, (2, 3))
        f = function([self.x], exp(x_c).__getitem__(idx), mode=self.mode)
        prog = f.maker.fgraph.toposort()
        if res:
            assert isinstance(prog[0].op, SpecifyShape)
            assert prog[1].op == exp
            assert len(prog) == 2
        else:
            assert any(isinstance(node.op, Subtensor) for node in prog)

        x_val = np.array([[0, 1, 2], [3, 4, 5]], dtype=pytensor.config.floatX)
        idx_val = idx
        exp_res = np.exp(x_val)[idx_val]
        res = f(x_val)
        assert np.allclose(res, exp_res)

    @pytest.mark.parametrize(
        "idx_fn, res",
        [
            (lambda x: (slice(0, x.shape[0]),), True),
            (lambda x: (slice(0, x.shape[1]),), False),
            (
                lambda x: (
                    slice(0, x.shape[0]),
                    slice(0, x.shape[1]),
                ),
                True,
            ),
            (
                lambda x: (
                    slice(0, x.shape[0]),
                    slice(0, x.shape[0]),
                ),
                False,
            ),
            (
                lambda x: (
                    slice(0, x.shape[1]),
                    slice(0, x.shape[0]),
                ),
                False,
            ),
            (
                lambda x: (
                    slice(0, x.shape[1]),
                    slice(0, x.shape[1]),
                ),
                False,
            ),
            (lambda x: (slice(0, x.shape[1]), 2), False),
            (
                lambda x: (
                    slice(0, x.shape[1]),
                    slice(x.shape[0] - x.shape[0], x.shape[1]),
                ),
                False,
            ),
            (
                lambda x: (
                    slice(
                        0,
                        pt.scalar_from_tensor(x.shape[0])
                        if isinstance(x, Variable)
                        else x.shape[0],
                    ),
                ),
                True,
            ),
        ],
    )
    def test_local_useless_subtensor_3(self, idx_fn, res):
        idx = idx_fn(self.x)
        f = function([self.x], exp(self.x).__getitem__(idx), mode=self.mode)
        prog = f.maker.fgraph.toposort()
        if res:
            assert prog[0].op == exp
            assert len(prog) == 1
        else:
            assert any(isinstance(node.op, Subtensor) for node in prog)

        x_val = np.array([[0, 1, 2], [3, 4, 5]], dtype=pytensor.config.floatX)
        idx_val = idx_fn(x_val)
        exp_res = np.exp(x_val)[idx_val]
        res = f(x_val)
        assert np.allclose(res, exp_res)

    @pytest.mark.parametrize(
        "idx_fn, res",
        [
            (lambda x: (slice(0, x.shape[0]), slice(0, 3)), False),
            (lambda x: (slice(0, 3), slice(0, x.shape[1])), False),
        ],
    )
    def test_local_useless_subtensor_4(self, idx_fn, res):
        # Test mix Variable and Constant
        # Currently not supported
        x_c = specify_shape(self.x, (2, 3))
        idx = idx_fn(self.x)
        f = function([self.x], exp(x_c).__getitem__(idx), mode=self.mode)
        prog = f.maker.fgraph.toposort()
        if res:
            assert prog[0].op == exp
            assert len(prog) == 1
        else:
            assert any(isinstance(node.op, Subtensor) for node in prog)

        x_val = np.array([[0, 1, 2], [3, 4, 5]], dtype=pytensor.config.floatX)
        idx_val = idx_fn(x_val)
        exp_res = np.exp(x_val)[idx_val]
        res = f(x_val)
        assert np.allclose(res, exp_res)

    @pytest.mark.parametrize(
        "idx_fn, res",
        [
            (lambda s: (slice(0, s),), False),
        ],
    )
    def test_local_useless_subtensor_5(self, idx_fn, res):
        # Test scalar variable
        idx = idx_fn(self.s)
        f = function([self.x, self.s], exp(self.x).__getitem__(idx), mode=mode_opt)

        prog = f.maker.fgraph.toposort()
        if res:
            assert prog[0].op == exp
            assert len(prog) == 1
        else:
            assert any(isinstance(node.op, Subtensor) for node in prog)

        x_val = np.array([[0, 1, 2], [3, 4, 5]], dtype=pytensor.config.floatX)
        idx_val = idx_fn(1)
        exp_res = np.exp(x_val)[idx_val]
        res = f(x_val, 1)
        assert np.allclose(res, exp_res)

        idx_val = idx_fn(3)
        exp_res = np.exp(x_val)[idx_val]
        res = f(x_val, 3)
        assert np.allclose(res, exp_res)

    @pytest.mark.parametrize(
        "idx, res",
        [
            ([0, 1], True),
            ([1, 0], False),
            ([0, 0], False),
            ([0, 0, 1], False),
            (pt.arange(2), True),
            (pt.arange(0, 2), True),
            (pt.arange(0, 2, 2), False),
            (pt.arange(0, 2, -1), False),
            (pt.arange(1, 2), False),
        ],
    )
    def test_local_useless_subtensor_6(self, idx, res):
        # Test AdvancedSubtensor1 case when all rows are selected by a list/vector
        # or ARange op
        x_c = specify_shape(self.x, (2, 3))
        f = function([self.x], exp(x_c).__getitem__(idx), mode=mode_opt)
        prog = f.maker.fgraph.toposort()
        if res:
            assert isinstance(prog[0].op, SpecifyShape)
            assert prog[1].op == exp
            assert len(prog) == 2
        else:
            # Arange-with-offset indices get rewritten to a Subtensor slice;
            # other advanced indices stay as AdvancedSubtensor (or get
            # absorbed into FusedElemwise by FuseElemwise).
            assert any(
                isinstance(node.op, AdvancedSubtensor | Subtensor | FusedElemwise)
                for node in prog
            )

        x_val = np.array([[0, 1, 2], [3, 4, 5]], dtype=pytensor.config.floatX)
        idx_val = idx.eval() if isinstance(idx, Variable) else idx
        exp_res = np.exp(x_val)[idx_val]
        res = f(x_val)
        assert np.allclose(res, exp_res)


def test_local_subtensor_remove_broadcastable_index():
    # testing local_subtensor_remove_broadcastable_index optimization
    #
    # tests removing broadcastable dimensions with index 0 or -1,
    # otherwise the optimization should not be applied

    mode = get_default_mode()
    mode = mode.including("local_subtensor_remove_broadcastable_index")
    x = dmatrix("x")
    y1 = x.dimshuffle(0, "x", 1)
    y2 = x.dimshuffle("x", 1, 0, "x")
    y3 = x.dimshuffle("x", 1, "x", 0, "x")

    # testing for cases that the optimization should be applied
    z1 = y1[:, 0, :]
    z2 = y1[:, -1, :]
    z3 = y2[0, :, :, -1]
    z4 = y2[0, :, :, 0]
    z5 = y2[-1, :, :, -1]
    z6 = y3[-1, :, 0, :, -1]
    z7 = y3[-1, :, -1, :, -1]
    z8 = y3[0, :, 0, :, 0]
    f = function([x], [z1, z2, z3, z4, z5, z6, z7, z8], mode=mode)
    for elem in f.maker.fgraph.toposort():
        assert not isinstance(
            elem.op, Subtensor | AdvancedSubtensor | IncSubtensor | AdvancedIncSubtensor
        )
    rng = np.random.default_rng(seed=utt.fetch_seed())
    xn = rng.random((5, 5))
    f(xn)

    # testing for cases that the optimization should not be applied
    # to verify that other subtensor usage are passed without errors
    w1 = y1[3, 0, :]
    w2 = y1[2:4, -1, :]
    w3 = y2[0, :, 4:, -1]
    w4 = y2[:, :, 0, -1]
    w5 = y2[0, 2:4, :, 0]
    w6 = y2[0, -1, :, -1]
    w7 = y2[-1, 4:, :, -1]
    w8 = y2[-1, :, :3, -1]
    w9 = y2[-1, :, -1, -1]
    w10 = y3[-1, 2, 0, :, -1]
    w11 = y3[-1, 0, -1, :, -1]
    w12 = y3[-1, :, -1, -1, -1]
    w13 = y3[0, 0, 0, :, 0]
    w14 = y3[-1, 2:4, 0, 1:5, -1]
    w15 = y3[-1, 0, -1, 0, -1]
    w16 = y3[0, 2, 0, 4, 0]
    w17 = y3[:, 0, :, 1]
    w18 = y3[0, :, :, 2]
    w19 = y3[:, 2, 0]
    w20 = y3[:, 3]
    f2 = function(
        [x],
        [
            w1,
            w2,
            w3,
            w4,
            w5,
            w6,
            w7,
            w8,
            w9,
            w10,
            w11,
            w12,
            w13,
            w14,
            w15,
            w16,
            w17,
            w18,
            w19,
            w20,
        ],
        mode=mode,
    )
    f2(xn)


class TestAdvancedSubtensorRemoveBroadcastableIndex:
    def test_basic(self):
        x = tensor("x", shape=(1,))
        idx = tensor("idx", shape=(1,), dtype="int64")
        outputs = [x[idx]]

        result = utt.RewriteTester([x, idx], outputs)
        result.assert_graph(x)
        result.assert_eval(
            np.array([7], dtype=x.dtype),
            np.array([0], dtype=idx.dtype),
        )

    def test_symbolic_index(self):
        x = tensor("x", shape=(1,))
        idx = pt.lvector("idx")
        outputs = [x[idx]]

        result = utt.RewriteTester(
            [x, idx], outputs, include=("ShapeOpt", "canonicalize")
        )
        result.assert_graph(pt.broadcast_to(x, (Shape_i(0)(idx),)))
        for indices in ([], [0], [0, -1]):
            result.assert_eval(
                np.array([7], dtype=x.dtype),
                np.array(indices, dtype=idx.dtype),
            )

    def test_split_axes(self):
        x = tensor("x", shape=(1, 3, 1))
        idx = tensor("idx", shape=(1,), dtype="int64")
        outputs = [x[idx, 1:, idx]]

        result = utt.RewriteTester([x, idx], outputs)
        result.assert_graph(x[:, 1:].dimshuffle("x", 1))
        result.assert_eval(
            np.arange(3, dtype=x.dtype).reshape(x.type.shape),
            np.array([-1], dtype=idx.dtype),
        )

    def test_mixed_indices(self):
        x = tensor("x", shape=(1, 3))
        i, j = pt.lvectors("i", "j")
        outputs = [x[i, j], x[j, j], x[i[None], j]]

        result = utt.RewriteTester([x, i, j], outputs)
        zero = pt.constant(0, dtype="int64")
        result.assert_graph(
            x[zero, j],
            x[zero, j],
            x[zero, j[None]],
        )
        result.assert_eval(
            np.array([[10, 20, 30]], dtype=x.dtype),
            np.array([0, 0], dtype=i.dtype),
            np.array([-1, 0], dtype=j.dtype),
        )

    def test_mixed_indices_need_broadcast(self):
        x = tensor("x", shape=(1, 3))
        i = tensor("i", shape=(2, 1), dtype="int64")
        j = tensor("j", shape=(3,), dtype="int64")
        outputs = [x[i, j]]

        result = utt.RewriteTester([x, i, j], outputs)
        result.assert_graph(*outputs)

    def test_runtime_broadcast_shape_unsafe(self):
        """Document the assumption about runtime broadcasting of index arrays."""
        x = tensor("x", shape=(1, 1))
        rows, cols = pt.lvectors("rows", "cols")
        inputs = [x, rows, cols]
        outputs = [x[rows, cols]]
        include = ("ShapeOpt", "canonicalize")
        base = x.dimshuffle("x")

        # The rewrite uses the row index's length. On backends that still allow
        # runtime broadcasting, the original gather can expand rows=[0] to match
        # cols=[0, -1].
        default = utt.RewriteTester(inputs, outputs, include=include)
        default.assert_graph(pt.broadcast_to(base, (Shape_i(0)(rows),)))
        safe = utt.RewriteTester(
            inputs, outputs, include=include, exclude=("shape_unsafe",)
        )
        safe.assert_graph(*outputs)

        # Static length one makes rows broadcastable, so cols determines the length.
        rows = tensor("rows", shape=(1,), dtype="int64")
        outputs = [x[rows, cols]]
        result = utt.RewriteTester([x, rows, cols], outputs, include=include)
        result.assert_graph(pt.broadcast_to(base, (Shape_i(0)(cols),)))
        result.assert_eval(
            np.array([[7]], dtype=x.dtype),
            np.array([0], dtype=rows.dtype),
            np.array([0, -1], dtype=cols.dtype),
        )


def test_extract_diag_of_broadcastable_axes():
    x = tensor("x", shape=(1, 1, 3))
    outputs = [x.diagonal(axis1=0, axis2=1)]

    result = utt.RewriteTester([x], outputs, exclude=("shape_unsafe",))
    result.assert_graph(x.dimshuffle(2, "x"))
    result.assert_eval(np.arange(3, dtype=x.dtype).reshape(1, 1, 3))


class TestAdvancedIncSubtensorRemoveBroadcastableIndex:
    @pytest.mark.parametrize("set_instead_of_inc", [True, False], ids=["set", "inc"])
    def test_basic(self, set_instead_of_inc):
        x = tensor("x", shape=(1,))
        idx = tensor("idx", shape=(1,), dtype="int64")
        y = pt.scalar("y", dtype=x.dtype)
        view = x[idx]
        outputs = [view.set(y) if set_instead_of_inc else view.inc(y)]
        expected = y[None] if set_instead_of_inc else x + y[None]

        result = utt.RewriteTester([x, idx, y], outputs)
        result.assert_graph(expected)
        result.assert_eval(
            np.array([10], dtype=x.dtype),
            np.array([0], dtype=idx.dtype),
            np.array(7, dtype=y.dtype),
        )

    def test_repeated_indices(self):
        x = tensor("x", shape=(1,))
        idx = tensor("idx", shape=(2,), dtype="int64")
        y = tensor("y", shape=(2,), dtype=x.dtype)
        view = x[idx]
        outputs = [
            view.set(y),
            pt.inc_subtensor(view, y, ignore_duplicates=True),
            view.inc(y),
            view.inc(y[0]),
        ]

        result = utt.RewriteTester([x, idx, y], outputs)
        last = y[1][None]
        repeats = pt.constant([2], dtype=x.dtype)
        result.assert_graph(
            last,
            x + last,
            x + y.sum()[None],
            x + repeats * y[0][None],
        )
        result.assert_eval(
            np.array([10], dtype=x.dtype),
            np.array([0, -1], dtype=idx.dtype),
            np.array([3, 7], dtype=y.dtype),
        )

    def test_nonempty_symbolic_index(self):
        x = tensor("x", shape=(1,))
        n = pt.lscalar("n")
        y = pt.scalar("y", dtype=x.dtype)
        length = pt.maximum(n, 1)
        idx = pt.zeros((length,), dtype="int64")
        view = x[idx]
        outputs = [view.set(y), view.inc(y)]

        result = utt.RewriteTester(
            [x, n, y], outputs, include=("ShapeOpt", "canonicalize")
        )
        repeats = pt.maximum(n[None], pt.constant([1], dtype=n.dtype)).astype(x.dtype)
        result.assert_graph(
            y[None],
            x + y[None] * repeats,
        )
        for size in (0, 3):
            result.assert_eval(
                np.array([10], dtype=x.dtype),
                np.array(size, dtype=n.dtype),
                np.array(7, dtype=y.dtype),
            )

    def test_kept_axes_and_slice_bounds(self):
        x = tensor("x", shape=(3, 1, 1, 4))
        x_split = tensor("x_split", shape=(3, 1, 4, 1))
        idx = tensor("idx", shape=(2,), dtype="int64")
        start, stop = pt.lscalars("start", "stop")
        y, y_split = pt.tensor3s("y", "y_split")
        consecutive = x[start:, idx, idx, :stop].inc(y)
        split = x_split[:, idx, start:stop, idx].set(y_split)

        result = utt.RewriteTester(
            [x, x_split, idx, start, stop, y, y_split], [consecutive, split]
        )
        result.assert_graph(
            x[start:, :, :, :stop].inc(y.sum(1)[:, None, None, :]),
            x_split[:, :, start:stop].set(y_split[-1][:, None, :, None]),
        )
        result.assert_eval(
            np.arange(12, dtype=x.dtype).reshape(3, 1, 1, 4),
            np.arange(12, dtype=x_split.dtype).reshape(3, 1, 4, 1),
            np.array([0, -1], dtype=idx.dtype),
            np.array(1, dtype=start.dtype),
            np.array(3, dtype=stop.dtype),
            np.arange(12, dtype=y.dtype).reshape(2, 2, 3) + 100,
            np.arange(12, dtype=y_split.dtype).reshape(2, 3, 2) + 200,
        )

    def test_maybe_empty_symbolic_index(self):
        x = tensor("x", shape=(1,))
        idx = pt.lvector("idx")
        y = pt.vector("y", dtype=x.dtype)
        outputs = [x[idx].inc(y)]

        result = utt.RewriteTester([x, idx, y], outputs)
        result.assert_graph(x + y.sum()[None])
        for indices in ([], [0, -1, 0]):
            result.assert_eval(
                np.array([10], dtype=x.dtype),
                np.array(indices, dtype=idx.dtype),
                np.full(len(indices), 7, dtype=y.dtype),
            )

    def test_maybe_empty_with_large_repeat_count(self):
        x = tensor("x", shape=(1, 1), dtype="float16")
        rows = tensor("rows", shape=(None, 1), dtype="int64")
        cols = tensor("cols", shape=(1, 65536), dtype="int64")
        y = tensor("y", shape=(None, 1), dtype=x.dtype)
        outputs = [x[rows, cols].inc(y)]

        result = utt.RewriteTester([x, rows, cols, y], outputs)
        repeats = pt.constant([[65536]], dtype="float32")
        total = y.squeeze(1).sum(dtype=y.dtype)[None, None]
        result.assert_graph(x + (repeats * total).astype(x.dtype))
        result.assert_eval(
            np.array([[7]], dtype=x.dtype),
            np.empty((0, 1), dtype=rows.dtype),
            np.zeros(cols.type.shape, dtype=cols.dtype),
            np.empty((0, 1), dtype=y.dtype),
        )

    def test_mixed_dtype_accumulation(self):
        x = tensor("x", shape=(1,))
        x_int8 = tensor("x_int8", shape=(1,), dtype="int8")
        idx = tensor("idx", shape=(2,), dtype="int64")
        y = pt.scalar("y", dtype="float32")
        lossy = x_int8[idx].inc(y)

        result = utt.RewriteTester([x, x_int8, idx, y], [x[idx].inc(y), lossy])
        repeats = pt.constant([2], dtype=x.dtype)
        result.assert_graph(x + repeats * y[None].astype(x.dtype), lossy)

    def test_mixed_indices(self):
        x = tensor("x", shape=(1, 3), dtype="int8")
        idx = pt.lvector("idx")
        y = pt.vector("y", dtype="float64")
        outputs = [x[idx, idx].inc(y)]

        result = utt.RewriteTester([x, idx, y], outputs)
        zero = pt.constant(0, dtype="int64")
        result.assert_graph(x[zero, idx].inc(y))
        result.assert_eval(
            np.array([[10, 20, 30]], dtype=x.dtype),
            np.array([0, -1, 0], dtype=idx.dtype),
            np.array([1.2, 2.4, 3.6], dtype=y.dtype),
        )


class TestSubtensorIncSubtensor:
    @classmethod
    def setup_class(cls):
        cls.rng = np.random.default_rng(utt.fetch_seed())
        cls.mode = get_default_mode().including(
            "local_read_of_write_same_indices",
        )

    @pytest.mark.parametrize(
        "val, indices, optype",
        [
            (vector(), (iscalar(),), IncSubtensor),
            (vector(), (ivector(),), AdvancedIncSubtensor),
            (vector(), (ivector(), ivector()), AdvancedIncSubtensor),
        ],
    )
    def test_inplace(self, val, indices, optype):
        x = matrix("x")
        y = set_subtensor((2 * x)[indices], val, inplace=False)
        assert y.owner.op.inplace is False
        f = function(
            [x, val, *indices],
            y,
            mode=self.mode.including("inplace"),
        )
        assert isinstance(f.maker.fgraph.outputs[0].owner.op, optype)
        assert f.maker.fgraph.outputs[0].owner.op.inplace is True

    @pytest.mark.parametrize("advanced", [True, False])
    def test_inplace_shared_alloc(self, advanced):
        # Writers sharing one Alloc each get their own copy of it, and all go inplace
        idx = np.array([0, 1, 2, 0, 1, 2]) if advanced else slice(1, None)
        y1, y2 = vector("y1"), vector("y2")
        x = pt.zeros(3)
        f = function(
            [y1, y2],
            [x[idx].inc(y1), x[idx].inc(y2)],
            mode=self.mode.including("inplace"),
        )
        op = AdvancedIncSubtensor if advanced else IncSubtensor
        inc_ops = [n.op for n in f.maker.fgraph.apply_nodes if isinstance(n.op, op)]
        assert len(inc_ops) == 2
        assert all(op.inplace for op in inc_ops)
        y1v = np.arange(6 if advanced else 2).astype(y1.type.dtype)
        res1, res2 = f(y1v, 10 * y1v)
        for res, yv in [(res1, y1v), (res2, 10 * y1v)]:
            expected = np.zeros(3, dtype=res.dtype)
            np.add.at(expected, idx, yv)
            np.testing.assert_allclose(res, expected)

    def test_basic(self):
        # basic test
        x = matrix("x")
        i = iscalar("i")
        v = vector("v")
        y = set_subtensor(x[i], v)
        z = y[i]
        f = function([x, i, v], z, mode=self.mode)
        prog = f.maker.fgraph.toposort()
        assert len(prog) == 1
        assert isinstance(prog[0].op, DeepCopyOp)
        # basic test, numerical check
        x_ = np.random.uniform(size=[3, 4]).astype(config.floatX)
        v_ = np.random.uniform(
            size=[
                4,
            ]
        ).astype(config.floatX)
        i_ = 1
        assert np.array_equal(f(x_, i_, v_), v_)

    def test_multiple_idx(self):
        # complicated test
        x = tensor4("x")
        i1 = iscalar("i1")
        i2 = iscalar("i2")
        i3 = iscalar("i3")
        i4 = iscalar("i4")
        v = tensor3("v")
        y = set_subtensor(x[i1, :i2, i3:, ::i4], v)
        z = y[i1, :i2, i3:, ::i4]
        f = function([x, i1, i2, i3, i4, v], z, mode=self.mode)
        prog = f.maker.fgraph.toposort()
        assert len(prog) == 1
        assert isinstance(prog[0].op, DeepCopyOp)
        # complicated test, numerical check
        x_ = np.random.uniform(size=[3, 4, 5, 6]).astype(config.floatX)
        v_ = np.random.uniform(size=[2, 2, 2]).astype(config.floatX)
        i1_, i2_, i3_, i4_ = 1, 2, 3, 4
        assert np.array_equal(f(x_, i1_, i2_, i3_, i4_, v_), v_)

    def test_not_applied(self):
        # case not use this optimization
        x = tensor4("x")
        i1 = iscalar("i1")
        i2 = iscalar("i2")
        i3 = iscalar("i3")
        i4 = iscalar("i4")
        v = tensor3("v")
        y = set_subtensor(x[i1, :i2, i3:, ::i4], v)
        z = y[i1, :i3, i2:, ::i4]
        f = function([x, i1, i2, i3, i4, v], z, mode=self.mode)
        prog = f.maker.fgraph.toposort()
        assert len(prog) != 1
        assert any(isinstance(x.op, IncSubtensor) for x in prog)
        assert any(isinstance(x.op, Subtensor) for x in prog)
        # case not use this optimization, numerical check
        x_ = np.random.uniform(size=[3, 4, 5, 6]).astype(config.floatX)
        v_ = np.random.uniform(size=[2, 2, 2]).astype(config.floatX)
        i1_, i2_, i3_, i4_ = 1, 2, 3, 4
        x_[i1_, :i2_, i3_:, ::i4_] = v_
        assert np.array_equal(f(x_, i1_, i2_, i3_, i4_, v_), x_[i1_, :i3_, i2_:, ::i4_])

    def test_fewer_dims(self):
        # case when v has fewer dimensions
        x = matrix("x")
        i1 = iscalar("i")
        i2 = iscalar("i")
        v = vector("v")
        y = set_subtensor(x[:i1, :i2], v)
        z = y[:i1, :i2]
        f = function([x, i1, i2, v], z, mode=self.mode)
        prog = f.maker.fgraph.toposort()
        assert any(isinstance(x.op, Alloc) for x in prog)
        # case when v is broadcastable, numerical check
        x_ = np.random.uniform(size=[3, 4]).astype(config.floatX)
        v_ = np.random.uniform(
            size=[
                2,
            ]
        ).astype(config.floatX)
        i1_, i2_ = 2, 2
        x_[:i1_, :i2_] = v_
        assert np.array_equal(f(x_, i1_, i2_, v_), x_[:i1_, :i2_])

    def test_broadcasted(self):
        # case when v has the same number of dimensions, some broadcastable
        x = matrix("x")
        i1 = iscalar("i")
        i2 = iscalar("i")
        v = col("v")
        y = set_subtensor(x[:i1, :i2], v)
        z = y[:i1, :i2]
        f = function([x, i1, i2, v], z, mode=self.mode)
        prog = f.maker.fgraph.toposort()
        assert any(isinstance(x.op, Alloc) for x in prog)
        # case when v is broadcastable, numerical check
        x_ = np.random.uniform(size=[3, 4]).astype(config.floatX)
        v_ = np.random.uniform(size=[2, 1]).astype(config.floatX)
        i1_, i2_ = 2, 2
        x_[:i1_, :i2_] = v_
        assert np.array_equal(f(x_, i1_, i2_, v_), x_[:i1_, :i2_])

    def test_different_dtypes(self):
        # Case when the dtype differs
        x = bmatrix("x")
        i = iscalar("i")
        v = vector("v")
        y = set_subtensor(x[i], v)
        z = y[i]
        f = function([x, i, v], z, mode=self.mode)
        prog = f.maker.fgraph.toposort()
        assert len(prog) == 1
        assert prog[0].op == _convert_to_int8
        # basic test, numerical check
        x_ = self.rng.integers(12, size=[3, 4]).astype("int8")
        v_ = np.random.uniform(
            12,
            size=[
                4,
            ],
        ).astype(config.floatX)
        i_ = 1
        assert np.array_equal(f(x_, i_, v_), v_.astype("int8"))


class TestLocalSubtensorMerge:
    def setup_method(self):
        self.x_shapes = [(2, 2), (5, 3), (4, 1), (1, 2), (0, 2), (2, 0), (1, 0), (0, 0)]
        self.rng = np.random.default_rng(seed=utt.fetch_seed())

    def test_const(self):
        # var[const::][-1] -> var[-1]
        x = matrix("x")
        no_merge = mode_opt.excluding(
            "local_subtensor_merge_slice", "local_subtensor_merge_integer"
        )
        for idx in range(-7, 6):
            f = function([x], x[idx::][-1], mode=mode_opt)
            g = function([x], x[idx::][-1], mode=no_merge)

            # Check stacktrace was copied over correctly after opt was applied
            assert check_stack_trace(f, ops_to_check=Subtensor)

            topo = f.maker.fgraph.toposort()
            assert len([t for t in topo if isinstance(t.op, Subtensor)]) == 1
            assert isinstance(topo[-1].op, DeepCopyOp)

            for x_s in self.x_shapes:
                x_val = self.rng.uniform(size=x_s).astype(config.floatX)

                if idx < x_s[0] and x_s[0] > 0:
                    # The first subtensor is non-empty, so it makes sense
                    f(x_val)  # let debugmode test something
                else:
                    # A non-empty subtensor of an empty one should be
                    # an IndexError
                    with pytest.raises(IndexError):
                        g(x_val)

    def test_scalar(self):
        # var[int::][-1] -> var[-1]
        x = matrix("x")
        y = iscalar("y")
        f = function([x, y], x[y::][-1], mode=mode_opt)
        no_merge = mode_opt.excluding(
            "local_subtensor_merge_slice", "local_subtensor_merge_integer"
        )
        g = function([x, y], x[y::][-1], mode=no_merge)

        # Check stacktrace was copied over correctly after opt was applied
        assert check_stack_trace(f, ops_to_check=Subtensor)

        topo = f.maker.fgraph.toposort()
        assert len([t for t in topo if isinstance(t.op, Subtensor)]) == 1
        assert isinstance(topo[-1].op, DeepCopyOp)

        for x_s in self.x_shapes:
            x_val = self.rng.uniform(size=x_s).astype(config.floatX)

            for idx in range(-9, 8):
                if (idx < x_s[0]) and (x_s[0] > 0):
                    # The first subtensor is non-empty
                    f(x_val, idx)  # let debugmode test something
                else:
                    with pytest.raises(IndexError):
                        g(x_val, idx)

    @pytest.mark.slow
    def test_const2(self):
        # var[::-1][const] -> var[-1]
        x = matrix("x")
        for idx in range(-8, 7):
            f = function([x], x[::-1][idx], mode=mode_opt)
            g = function(
                [x],
                x[::-1][idx],
                mode=mode_opt.excluding("local_subtensor_merge_slice"),
            )

            # Check stacktrace was copied over correctly after opt was applied
            assert check_stack_trace(f, ops_to_check=Subtensor)

            topo = f.maker.fgraph.toposort()
            assert len([t for t in topo if isinstance(t.op, Subtensor)]) == 1
            assert isinstance(topo[-1].op, DeepCopyOp)

            for x_s in self.x_shapes:
                x_val = self.rng.uniform(size=x_s).astype(config.floatX)
                if (idx < x_s[0]) and (idx >= -x_s[0]):
                    # The first subtensor is non-empty, so it makes sense
                    f(x_val)  # let debugmode test something
                else:
                    # A non-empty subtensor of an empty one should be
                    # an IndexError
                    with pytest.raises(IndexError):
                        f(x_val)
                    with pytest.raises(IndexError):
                        g(x_val)

    def test_scalar2(self):
        # var[::-1][int] -> var[-1]
        x = matrix("x")
        y = iscalar("y")
        f = function([x, y], x[::-1][y], mode=mode_opt)
        no_merge = mode_opt.excluding(
            "local_subtensor_merge_slice", "local_subtensor_merge_integer"
        )
        g = function([x, y], x[::-1][y], mode=no_merge)

        # Check stacktrace was copied over correctly after opt was applied
        assert check_stack_trace(f, ops_to_check=Subtensor)

        topo = f.maker.fgraph.toposort()
        assert len([t for t in topo if isinstance(t.op, Subtensor)]) == 1
        assert isinstance(topo[-1].op, DeepCopyOp)

        for x_s in self.x_shapes:
            x_val = self.rng.uniform(size=x_s).astype(config.floatX)

            for idx in range(-x_s[0], x_s[0]):
                f(x_val, idx)  # let debugmode test something
            for idx in list(range(x_s[0], 9)) + list(range(-9, -x_s[0])):
                with pytest.raises(IndexError):
                    g(x_val, idx)

    def test_const3(self):
        # ``var[::-1][:const]`` always merges to a single Subtensor via the
        # ``[::-1][a2:b2]`` reflection rule in ``_safe_slice_slice_merge``.
        x = matrix("x")
        for idx in range(-9, 8):
            f = function([x], x[::-1][:idx], mode=mode_opt)

            assert check_stack_trace(f, ops_to_check=Subtensor)

            topo = f.maker.fgraph.toposort()
            assert len([t for t in topo if isinstance(t.op, Subtensor)]) == 1
            assert isinstance(topo[-1].op, DeepCopyOp)

            for x_s in self.x_shapes:
                x_val = self.rng.uniform(size=x_s).astype(config.floatX)
                f(x_val)  # let debugmode test something

    def test_scalar3(self):
        # var[::-1][:int] kept as two Subtensors -- symbolic stop bound and
        # symbolic var shape -> no clean merge.
        x = matrix("x")
        y = iscalar("y")
        f = function([x, y], x[::-1][:y], mode=mode_opt)

        # Check stacktrace was copied over correctly after opt was applied
        assert check_stack_trace(f, ops_to_check=Subtensor)

        topo = f.maker.fgraph.toposort()
        assert len([t for t in topo if isinstance(t.op, Subtensor)]) == 2
        assert isinstance(topo[-1].op, DeepCopyOp)

        for x_s in self.x_shapes:
            x_val = self.rng.uniform(size=x_s).astype(config.floatX)
            for idx in range(-7, 7):
                f(x_val, idx)  # let debugmode test something

    def test_const4(self):
        # var[const1:][:const2] merges to one Subtensor when the chain is
        # representable without symbolic length (``const1 >= 0`` or
        # ``const2 < 0``). The ``const1 < 0 and const2 >= 0`` corner needs
        # the var length to translate; we can't fold it without a shape,
        # so it stays as two Subtensors.
        x = matrix("x")
        for idx1 in range(-7, 7):
            for idx2 in range(-7, 7):
                f = function([x], x[idx1:][:idx2], mode=mode_opt)

                # Check stacktrace was copied over correctly after opt was applied
                assert check_stack_trace(f, ops_to_check=Subtensor)

                topo = f.maker.fgraph.toposort()
                expected = 1 if (idx1 >= 0 or idx2 < 0) else 2
                assert len([t for t in topo if isinstance(t.op, Subtensor)]) == expected
                assert isinstance(topo[-1].op, DeepCopyOp)

                for x_s in self.x_shapes:
                    x_val = self.rng.uniform(size=x_s).astype(config.floatX)
                    f(x_val)  # let debugmode test something

    def test_scalar4(self):
        # var[int1:][:int2] kept as two Subtensors -- symbolic bounds.
        x = matrix("x")
        y = iscalar("y")
        z = iscalar("y")
        f = function([x, y, z], x[y:][:z], mode=mode_opt)

        # Check stacktrace was copied over correctly after opt was applied
        assert check_stack_trace(f, ops_to_check=Subtensor)

        topo = f.maker.fgraph.toposort()
        assert len([t for t in topo if isinstance(t.op, Subtensor)]) == 2
        assert isinstance(topo[-1].op, DeepCopyOp)

        for x_s in self.x_shapes:
            x_val = self.rng.uniform(size=x_s).astype(config.floatX)
            for idx1 in range(-11, 11):
                for idx2 in range(-11, 11):
                    f(x_val, idx1, idx2)  # let debugmode test something

    def test_const_general(self):
        # Some cases of merge: shape, (start, stop, step) of first,
        # (start, stop, step) of second subtensor
        cases = [
            ((2, 3), (None, None, None), (None, None, -1)),
            ((12, 1), (None, None, -4), (None, None, 1)),
            ((5, 3), (1, 4, 2), (None, None, -1)),
        ]
        x = matrix("x")

        for s, sl1, sl2 in cases:
            z = x[slice(*sl1)][slice(*sl2)]
            f = function([x], z, mode=mode_opt)

            # Check stacktrace was copied over correctly after opt was applied
            assert check_stack_trace(f, ops_to_check=Subtensor)

            x_val = self.rng.uniform(size=s).astype(config.floatX)
            f(x_val)

    def test_scalar5(self):
        # General case with two real slices
        # var[b1:e1:s1][b2:e2:s2]
        x = matrix("x")
        b1 = iscalar("b1")
        e1 = iscalar("e1")
        s1 = iscalar("s1")
        b2 = iscalar("b2")
        e2 = iscalar("e2")
        s2 = iscalar("s2")
        f = function([x, b1, e1, s1, b2, e2, s2], x[b1:e1:s1][b2:e2:s2], mode=mode_opt)

        # Check stacktrace was copied over correctly after opt was applied
        assert check_stack_trace(f, ops_to_check=Subtensor)

        # Slice+slice with symbolic steps: not merged (would create switch trees)
        topo = f.maker.fgraph.toposort()
        assert len([t for t in topo if isinstance(t.op, Subtensor)]) == 2

        b1r = self.rng.permutation(list(range(-8, 8)))[:2]
        e1r = self.rng.permutation(list(range(-8, 8)))[:2]
        b2r = self.rng.permutation(list(range(-8, 8)))[:2]
        e2r = self.rng.permutation(list(range(-8, 8)))[:2]

        s1r = self.rng.permutation([-7, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7])[
            :2
        ]
        s2r = self.rng.permutation([-7, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7])[
            :2
        ]

        for x_s in self.x_shapes:
            x_val = self.rng.uniform(size=x_s).astype(config.floatX)
            for b1 in b1r:
                for e1 in e1r:
                    for s1 in s1r:
                        for b2 in b2r:
                            for e2 in e2r:
                                for s2 in s2r:
                                    f(x_val, b1, e1, s1, b2, e2, s2)

    def test_const5(self):
        # Bug reported by Razvan
        data = np.asarray(np.arange(8), dtype=config.floatX)
        x = vector("x")
        y = x[7:1:-1]
        t = shared(np.int64(0))

        fun = function([x], y[t])

        val = fun(data)
        assert val == data[7:1:-1][0]

    def test_const6(self):
        # Bug reported by Graham. Slice+scalar merges with symbolic shape
        # only fire under ``local_subtensor_merge_integer`` (shape_unsafe).
        # That rewrite is registered for canonicalize too, so the merge
        # fires in both FAST_COMPILE and FAST_RUN.
        data = self.rng.uniform(size=(8, 8, 8)).astype(config.floatX)
        x = tensor3("x")

        # test 1) slice+slice+slice + scalar -- needs slice+scalar merge.
        y = x[3:6, 2:6, 1:7][1]
        fun = function([x], y)
        val = fun(data)
        assert np.all(val == data[3:6, 2:6, 1:7][1])
        assert (
            len([n for n in fun.maker.fgraph.toposort() if isinstance(n.op, Subtensor)])
            == 1
        )

        # test 2) all-scalar chain -- merges by simple concatenation, no
        # safe-merge gate involved.
        y = x[2, 3][1]
        fun = function([x], y)
        val = fun(data)
        assert np.all(val == data[2, 3][1])
        assert (
            len([n for n in fun.maker.fgraph.toposort() if isinstance(n.op, Subtensor)])
            == 1
        )

        # test 3) slice+scalar+slice + scalar -- same gate as test 1.
        y = x[3:6, 2, 1:7][1]
        fun = function([x], y)
        val = fun(data)
        assert np.all(val == data[3:6, 2, 1:7][1])
        assert (
            len([n for n in fun.maker.fgraph.toposort() if isinstance(n.op, Subtensor)])
            == 1
        )

    def test_partial_merge_alignment(self):
        # Regression: when some dims merge and others don't, the unmerged
        # outer indices must target the correct output dimensions.
        x = matrix("x")
        y = iscalar("y")

        # dim 0: symbolic slice can't merge, dim 1: const slices merge
        z = x[y:, 1:5][1:, :3]
        rewritten = rewrite_graph(z, include=("canonicalize",))
        expected = x[y:, 1:4][1:]
        utt.assert_equal_computations([rewritten], [expected])

        # 4D: dims 1,3 merge, dims 0,2 don't — trailing placeholder stripped
        x4 = tensor("x4", shape=(None, None, None, None))
        w = iscalar("w")
        z4 = x4[y:, 1:5, w:, 2:8][1:, :3, 2:, :4]
        rewritten4 = rewrite_graph(z4, include=("canonicalize",))
        expected4 = x4[y:, 1:4, w:, 2:6][1:, :, 2:]
        utt.assert_equal_computations([rewritten4], [expected4])

    def test_scalar6(self):
        # General case with one slice and one index
        # var[b:e:s][i]
        x = matrix("x")
        b = iscalar("b")
        e = iscalar("e")
        s = iscalar("s")
        i = iscalar("i")
        f = function([x, b, e, s, i], x[b:e:s][i], mode=mode_opt)

        # Check stacktrace was copied over correctly after opt was applied
        assert check_stack_trace(f, ops_to_check=Subtensor)

        # Symbolic step: not merged (would create switch trees)
        topo = f.maker.fgraph.toposort()
        assert len([t for t in topo if isinstance(t.op, Subtensor)]) == 2
        assert isinstance(topo[-1].op, DeepCopyOp)

        b_r = self.rng.permutation(list(range(-4, 4)))[:3]
        e_r = self.rng.permutation(list(range(-4, 4)))[:3]
        i_r = self.rng.permutation(list(range(-4, 4)))[:3]

        s_r = self.rng.permutation([-3, -2, -1, 1, 2, 3])[:3]

        for x_s in self.x_shapes:
            n_index_err = 0
            n_ok = 0
            x_val = self.rng.uniform(size=x_s).astype(config.floatX)
            for b_v in b_r:
                for e_v in e_r:
                    for s_v in s_r:
                        for i_v in i_r:
                            # The index could be out of bounds
                            # In that case, an Exception should be raised
                            # without the shape_unsafe merge.
                            # With shape_unsafe, IndexError may not be raised.
                            try:
                                x_val[b_v:e_v:s_v][i_v]
                            except IndexError:
                                n_index_err += 1
                            else:
                                n_ok += 1
                                f(x_val, b_v, e_v, s_v, i_v)

    @pytest.mark.slow
    def test_none_slice(self):
        # Test case of two slices, var[b1:e1:s1][b2:e2:s2]
        # where any of the b, e, and s can be None
        x = matrix("x")
        b1 = iscalar("b1")
        e1 = iscalar("e1")
        s1 = iscalar("s1")
        b2 = iscalar("b2")
        e2 = iscalar("e2")
        s2 = iscalar("s2")

        # Generate all possible lists of positions for None in those 6 slots
        # A 1 indicates None is present, 0 that there is an PyTensor scalar.
        none_positions = np.ndindex(2, 2, 2, 2, 2, 2)

        # Ranges to be used when not None
        b1r = self.rng.permutation(list(range(-4, 4)))[:]
        e1r = self.rng.permutation(list(range(-4, 4)))[:]
        b2r = self.rng.permutation(list(range(-4, 4)))[:]
        e2r = self.rng.permutation(list(range(-4, 4)))[:]
        s1r = self.rng.permutation([-4, -3, -2, -1, 1, 2, 3, 4])[:]
        s2r = self.rng.permutation([-4, -3, -2, -1, 1, 2, 3, 4])[:]

        scalar_vars = [b1, e1, s1, b2, e2, s2]
        scalar_ranges = [b1r, e1r, s1r, b2r, e2r, s2r]

        # For each case, we will build a graph, function, and list of values
        # Then, we test it on each input shape.
        for none_pos in none_positions:
            slice_inputs = []
            input_vars = []
            values = []
            if sum(none_pos) == 0:
                # Those case are already tested in test_scalar4
                continue

            for i, none_i in enumerate(none_pos):
                if none_i:
                    slice_inputs.append(None)
                else:
                    slice_inputs.append(scalar_vars[i])
                    input_vars.append(scalar_vars[i])
                    values.append(scalar_ranges[i])

            slice1 = slice(*slice_inputs[:3])
            slice2 = slice(*slice_inputs[3:])
            sub_x = x[slice1][slice2]
            f = function([x, *input_vars], sub_x, mode=mode_opt)

            # Check stacktrace was copied over correctly after opt was applied
            # for some cases, the optimization may remove all Subtensors,
            # which is why we pass "bug_print='ignore'".
            assert check_stack_trace(f, ops_to_check=Subtensor, bug_print="ignore")

            topo = f.maker.fgraph.toposort()
            n_subs = len([t for t in topo if isinstance(t.op, Subtensor)])
            # Slice+slice with symbolic bounds is no longer merged (the
            # ``local_subtensor_merge_slice`` gate refuses non-constant bounds and
            # ``local_subtensor_merge_integer`` only handles slice+scalar).
            # The only simplifications left here are identity-slice removals
            # by ``local_useless_subtensor``: a slice with all three
            # components ``None`` collapses to ``x``.
            slice1_identity = none_pos[0] and none_pos[1] and none_pos[2]
            slice2_identity = none_pos[3] and none_pos[4] and none_pos[5]
            if slice1_identity and slice2_identity:
                expected_subs = 0
            elif slice1_identity or slice2_identity:
                expected_subs = 1
            else:
                expected_subs = 2
            assert n_subs == expected_subs, (
                f"none_pos={none_pos}: got {n_subs} Subtensor, expected {expected_subs}"
            )
            assert isinstance(topo[-1].op, DeepCopyOp)

            for x_s in self.x_shapes:
                x_val = self.rng.uniform(size=x_s).astype(config.floatX)
                for i_val in zip(*values, strict=True):
                    f(x_val, *i_val)

    def test_none_index(self):
        # Test the general case of indexing into a subvector,
        # like x[b:e:s][i], where any of b, e, and s can be None
        x = matrix("x")
        b = iscalar("b")
        e = iscalar("e")
        s = iscalar("s")
        i = iscalar("i")

        # Generate all possible lists of positions for None in those 6 slots
        # A 1 indicates None is present, 0 that there is an PyTensor scalar.
        # The last index (i) is never None
        none_positions = np.ndindex(2, 2, 2, 1)

        # Ranges to be used when not None
        b_r = self.rng.permutation(list(range(-4, 4)))[:]
        e_r = self.rng.permutation(list(range(-4, 4)))[:]
        i_r = self.rng.permutation(list(range(-4, 4)))[:]
        s_r = self.rng.permutation([-4, -3, -2, -1, 1, 2, 3, 4])[:]

        scalar_vars = [b, e, s, i]
        scalar_ranges = [b_r, e_r, s_r, i_r]

        # For each case, we will build a graph, function, and list of values
        # Then, we test it on each input shape.
        for none_pos in none_positions:
            slice_inputs = []
            input_vars = []
            values = []
            if sum(none_pos) == 0:
                # Those case are already tested in test_scalar6
                continue

            for j, none_j in enumerate(none_pos):
                if none_j:
                    slice_inputs.append(None)

                else:
                    slice_inputs.append(scalar_vars[j])
                    input_vars.append(scalar_vars[j])
                    values.append(scalar_ranges[j])

            symbol_slice = slice(*slice_inputs[:3])
            sub_x = x[symbol_slice][i]
            f = function([x, *input_vars], sub_x, mode=mode_opt)

            # Check stacktrace was copied over correctly after opt was applied
            assert check_stack_trace(f, ops_to_check=Subtensor)

            topo = f.maker.fgraph.toposort()
            n_subtensors = len([t for t in topo if isinstance(t.op, Subtensor)])
            # Merge fires when step is None (=1); symbolic step stays as 2 nodes
            step_is_none = none_pos[2] == 1
            assert n_subtensors == (1 if step_is_none else 2)

            for x_s in self.x_shapes:
                x_val = self.rng.uniform(size=x_s).astype(config.floatX)
                for i_val in zip(*values, strict=True):
                    # The index could be out of bounds
                    # In that case, an Exception should be raised,
                    # otherwise, we let DebugMode check f
                    # For that, we need to create a numerical slice.
                    i_val_idx = 0
                    num_slice_inputs = []
                    for none_j in none_pos:
                        if none_j:
                            num_slice_inputs.append(None)
                        else:
                            num_slice_inputs.append(i_val[i_val_idx])
                            i_val_idx += 1
                    num_slice = slice(*num_slice_inputs[:3])
                    num_i = num_slice_inputs[3]

                    try:
                        x_val[num_slice][num_i]
                    except IndexError:
                        # The shape_unsafe merge may not preserve IndexError
                        pass
                    else:
                        f(x_val, *i_val)

    def test_endpoint_overflow(self):
        x = vector("x", dtype="int64")
        x_val = np.arange(5, dtype="int64")

        # step=1: stop beyond array length must be clamped to n
        f = function([x], x[:100][-3], mode=mode_opt)
        np.testing.assert_array_equal(f(x_val), x_val[:100][-3])

        # step=-1: start beyond array length must be clamped to n-1
        f = function([x], x[100::-1][0], mode=mode_opt)
        np.testing.assert_array_equal(f(x_val), x_val[100::-1][0])


class TestReadOfWriteSameIndices:
    def setup_method(self):
        mode = get_default_mode()
        self.mode = mode.including(
            "local_read_of_write_same_indices",
        ).excluding("fusion", "fuse_indexed_into_elemwise")

    @pytest.mark.parametrize(
        "dtype1, dtype2",
        [
            ("float32", "float32"),
            ("float32", "float64"),
            ("float64", "float32"),
            ("float64", "float64"),
        ],
    )
    def test_set(self, dtype1, dtype2):
        x = matrix(dtype=dtype1)
        y = matrix(dtype=dtype2)
        idx = ivector()

        dx = np.random.random((4, 5)).astype(dtype1)
        dy = np.random.random((2, 5)).astype(dtype2)
        dy = np.vstack([dy, dy[-1:]])
        didx = np.asarray([1, 3, 3], "int32")

        inc = set_subtensor(x[idx], y)
        o = inc[idx]
        f = function([x, y, idx], o, self.mode)

        res = f(dx, dy, didx)
        np.testing.assert_allclose(dy, res)
        topo = f.maker.fgraph.toposort()
        assert not any(isinstance(n.op, AdvancedIncSubtensor) for n in topo)

    def test_set_read_same_slice_broadcasts_value(self):
        x = tensor3("x")
        v = matrix("v")
        start = ps.int64("start")
        result = utt.RewriteTester(
            [x, v, start],
            [x[:, start:, :].set(v)[:, start:, :]],
            include=None,
            custom_rewrite=in2out(
                local_read_of_write_same_indices, ignore_newtrees=True
            ),
        )
        result.assert_graph(pt.alloc(v, *x[:, start:, :].shape))

    def test_inc_narrower_buffer(self):
        """``x[slice] += v`` sums in the promoted dtype and rounds on store, so a
        buffer narrower than ``v`` must keep that rounding as an explicit cast.
        """
        x = vector("x", dtype="float32")
        v = vector("v", dtype="float64")
        stop = iscalar("stop")

        out = x[:stop].inc(v)[:stop]
        result = utt.RewriteTester(
            [x, v, stop], [out], include=("canonicalize", "specialize")
        )
        result.assert_graph((x[:stop] + v).astype("float32"))
        result.assert_eval(np.arange(7, dtype="float32"), np.array([1.7, 2.3, 3.9]), 3)

    def test_inc_unique_constant_idx(self):
        x = matrix(dtype="float64")
        y = matrix(dtype="float64")
        cidx = pt.constant(np.array([0, 2, 3], dtype="int32"))

        dx = np.random.random((4, 5))
        dy = np.random.random((3, 5))

        inc = inc_subtensor(x[cidx], y)
        o = inc[cidx]
        f = function([x, y], o, self.mode)

        expected = dx.copy()
        np.add.at(expected, [0, 2, 3], dy)
        np.testing.assert_allclose(expected[[0, 2, 3]], f(dx, dy))
        topo = f.maker.fgraph.toposort()
        assert not any(isinstance(n.op, AdvancedIncSubtensor) for n in topo)
        assert check_stack_trace(f, ops_to_check=(AdvancedSubtensor, Elemwise))

    def test_inc_jointly_unique_constant_idx(self):
        """Multiple advanced indices that are jointly (not per-axis) duplicate-free
        are recognized via the joint check, so inc read-of-write simplifies even
        though neither ``rows`` nor ``cols`` is unique on its own."""
        x = matrix(dtype="float64")
        y = vector(dtype="float64")
        rows = pt.constant(np.array([0, 1, 1], dtype="int32"))
        cols = pt.constant(np.array([0, 0, 1], dtype="int32"))

        o = inc_subtensor(x[rows, cols], y)[rows, cols]
        result = utt.RewriteTester(
            [x, y], [o], include=[], custom_rewrite=local_read_of_write_same_indices
        )
        result.assert_graph(x[rows, cols] + y)

    def test_inc_tril_indices_nonzero(self):
        """``tril_indices`` coordinates come from a single ``Nonzero``, distinct by
        construction, so the inc read-of-write simplifies even though the indices
        are symbolic and neither axis is unique on its own."""
        n = iscalar("n")
        x = matrix(dtype="float64")
        y = vector(dtype="float64")
        rows, cols = pt.tril_indices(n)

        o = inc_subtensor(x[rows, cols], y)[rows, cols]
        result = utt.RewriteTester(
            [x, y, n], [o], include=[], custom_rewrite=local_read_of_write_same_indices
        )
        result.assert_graph(x[rows, cols] + y)

    def test_inc_symbolic_bool_mask(self):
        """A boolean mask selects each position at most once, so it is duplicate-free
        even when symbolic; the inc read-of-write simplifies to ``x[mask] + v``."""
        x = vector(dtype="float64")
        v = vector(dtype="float64")
        mask = vector("mask", dtype="bool")

        o = inc_subtensor(x[mask], v)[mask]
        result = utt.RewriteTester(
            [x, v, mask],
            [o],
            include=[],
            custom_rewrite=local_read_of_write_same_indices,
        )
        result.assert_graph(x[mask] + v)

    def test_inc_symbolic_arange(self):
        """An ``arange`` is strictly monotonic, so its entries are distinct even
        when symbolic; the inc read-of-write simplifies to ``x[idx] + v``. A
        negative-start arange may wrap around (``arange(-2, k)`` aliases positions
        on a small axis), so it is not duplicate-free and inc must not be
        rewritten."""
        k = iscalar("k")
        x = vector(dtype="float64")
        v = vector(dtype="float64")

        idx = pt.arange(k)
        o = inc_subtensor(x[idx], v)[idx]
        result = utt.RewriteTester(
            [x, v, k], [o], include=[], custom_rewrite=local_read_of_write_same_indices
        )
        result.assert_graph(x[idx] + v)

        mixed = pt.arange(-2, k)
        o_mixed = inc_subtensor(x[mixed], v)[mixed]
        result_mixed = utt.RewriteTester(
            [x, v, k],
            [o_mixed],
            include=[],
            custom_rewrite=local_read_of_write_same_indices,
        )
        result_mixed.assert_graph(o_mixed)

    @pytest.mark.parametrize(
        "cidx_values, n_rows",
        [
            pytest.param([1, 3, 3], 4, id="duplicate"),
            # Positive and negative indices that alias in a 2-row buffer
            # (0 and -2 both refer to row 0).
            pytest.param([0, -2], 2, id="mixed_sign"),
        ],
    )
    def test_inc_non_unique_constant_idx(self, cidx_values, n_rows):
        """Inc with constant indices that may alias must not be rewritten."""
        x = matrix(dtype="float64")
        y = matrix(dtype="float64")
        cidx = pt.constant(np.array(cidx_values, dtype="int32"))

        dx = np.random.random((n_rows, 5))
        dy = np.random.random((len(cidx_values), 5))

        inc = inc_subtensor(x[cidx], y)
        o = inc[cidx]
        f = function([x, y], o, self.mode)

        expected = dx.copy()
        np.add.at(expected, cidx_values, dy)
        np.testing.assert_allclose(expected[cidx_values], f(dx, dy))
        topo = f.maker.fgraph.toposort()
        assert any(isinstance(n.op, AdvancedIncSubtensor) for n in topo)

    def test_inc_symbolic_idx_not_rewritten(self):
        """Non-constant indices cannot be checked, so inc must not be rewritten."""
        x = matrix(dtype="float64")
        y = matrix(dtype="float64")
        idx = ivector()

        inc = inc_subtensor(x[idx], y)
        o = inc[idx]
        f = function([x, y, idx], o, self.mode)

        dx = np.random.random((4, 5))
        dy = np.random.random((3, 5))
        didx = np.array([0, 2, 3], dtype="int32")

        expected = dx.copy()
        np.add.at(expected, didx, dy)
        np.testing.assert_allclose(expected[didx], f(dx, dy, didx))
        topo = f.maker.fgraph.toposort()
        assert any(isinstance(n.op, AdvancedIncSubtensor) for n in topo)

    def test_inc_asserted_unique_idx_rewritten(self):
        """A symbolic index asserted unique_indices is duplicate-free, so inc is rewritten."""
        x = matrix("x")
        y = matrix("y")
        idx = ivector("idx")
        idx_unique = assume(idx, unique_indices=True)

        o = x[idx_unique].inc(y)[idx_unique]

        result = utt.RewriteTester(
            [x, y, idx],
            [o],
            include="fast_run",
            exclude=(
                "fusion",
                "fuse_indexed_into_elemwise",
                "inplace",
            ),
        )
        result.assert_graph(x[idx] + y)

    def test_shape_unsafe_excluded(self):
        """When shape_unsafe is excluded the rewrite must not fire, so
        out-of-bounds and shape errors are still caught at runtime."""
        mode = self.mode.excluding("shape_unsafe")
        x = matrix("x")
        y = matrix("y")
        idx = ivector()

        inc = set_subtensor(x[idx], y)
        o = inc[idx]
        f = function([x, y, idx], o, mode)

        topo = f.maker.fgraph.toposort()
        assert any(isinstance(n.op, AdvancedIncSubtensor) for n in topo)

        dx = np.random.random((4, 5)).astype(config.floatX)
        dy = np.random.random((2, 5)).astype(config.floatX)

        # Out-of-bounds index
        with pytest.raises((IndexError, ValueError)):
            f(dx, dy, [dx.shape[0]])
        with pytest.raises((IndexError, ValueError)):
            f(dx, dy, [-dx.shape[0] - 1])
        # Shape mismatch between y and idx
        with pytest.raises((IndexError, ValueError)):
            f(dx, dy, [1])

    def test_empty_slice_shape_unsafe(self):
        """Check the rewrite for unknown and broadcastable update lengths."""
        x = vector("x", dtype="float64")
        stop = iscalar("stop")
        selected = x[:stop]

        # With unknown static length, the rewrite returns v directly. For
        # stop=0 and v=[7.0], the original returns [] on backends that allow
        # the update to broadcast from length one to zero at runtime.
        v = vector("v", dtype="float64")
        inputs = [x, v, stop]
        out = selected.set(v)[:stop]

        default = utt.RewriteTester(inputs, [out])
        default.assert_graph(v)
        safe = utt.RewriteTester(inputs, [out], exclude=("shape_unsafe",))
        safe.assert_graph(out)

        # Static length one makes v broadcastable. Alloc uses the slice length
        # and produces [] when stop=0.
        broadcastable_v = vector("broadcastable_v", dtype="float64", shape=(1,))
        out = selected.set(broadcastable_v)[:stop]
        result = utt.RewriteTester([x, broadcastable_v, stop], [out])
        result.assert_graph(pt.alloc(broadcastable_v, selected.shape.squeeze()))

    def test_set_multi_axis_symbolic(self):
        """Multi-axis ``x[idx_a, idx_b].set(v)[idx_a, idx_b]`` with symbolic
        indices collapses to ``v``."""
        x = matrix("x", dtype="float64")
        v = vector("v", dtype="float64")
        idx_a = ivector("idx_a")
        idx_b = ivector("idx_b")

        out = set_subtensor(x[idx_a, idx_b], v)[idx_a, idx_b]
        rewritten = rewrite_graph(out, include=("canonicalize", "specialize"))
        utt.assert_equal_computations([rewritten], [v])

    def test_inc_basic_slice(self):
        """Basic ``x[slice].inc(v)[slice]`` collapses to ``x[slice] + v``."""
        x = matrix("x", dtype="float64")
        v = matrix("v", dtype="float64")
        stop = iscalar("stop")

        out = inc_subtensor(x[:stop], v)[:stop]
        rewritten = rewrite_graph(out, include=("canonicalize", "specialize"))
        utt.assert_equal_computations([rewritten], [x[:stop] + v])


@pytest.mark.parametrize("sl", [slice(None), slice(None, 5), slice(2, 8, 2)])
def test_slice_to_arange_roundtrip(sl):
    x = pt.vector("x", shape=(10,))

    ar = _slice_to_arange(sl, x.shape[0])
    assert ar is not None
    arange_form = x[ar]
    utt.assert_equal_computations([arange_form], [x[ar]])

    useless_slice = out2in(local_adv_idx_to_slice, local_useless_slice)
    folded = rewrite_graph(arange_form, include=(), custom_rewrite=useless_slice)
    expected = x if sl == slice(None) else x[sl]
    utt.assert_equal_computations([folded], [expected])


def test_slice_read_of_write():
    rw_kw = dict(
        include=("canonicalize", "specialize"),
    )
    buf = pt.vector("buf", shape=(5,))

    # Full overlap: write [0,1,2], read [:3] -> val
    val = pt.vector("val", shape=(3,), dtype=buf.dtype)
    write_idx = pt.constant(np.array([0, 1, 2], dtype="int64"))
    out = buf[write_idx].set(val)[:3]
    rewritten = rewrite_graph(out, **rw_kw)
    utt.assert_equal_computations([rewritten], [val])

    # Partial overlap: write [0,2,4], read [:3] -> buf[:3][[0,2]].set(val[:2])
    write_idx = pt.constant(np.array([0, 2, 4], dtype="int64"))
    out = buf[write_idx].set(val)[:3]
    rewritten = rewrite_graph(out, **rw_kw)
    expected = buf[:3][np.array([0, 2])].set(val[:2])
    utt.assert_equal_computations([rewritten], [expected])

    # No overlap: write [3,4], read [:2] -> buf[:2]
    val2 = pt.vector("val2", shape=(2,), dtype=buf.dtype)
    write_idx = pt.constant(np.array([3, 4], dtype="int64"))
    out = buf[write_idx].set(val2)[:2]
    rewritten = rewrite_graph(out, **rw_kw)
    utt.assert_equal_computations([rewritten], [buf[:2]])

    # No match: slice on non-write axis
    buf2 = pt.matrix("buf2", shape=(5, 5))
    val3 = pt.vector("val3", shape=(5,), dtype=buf2.dtype)
    write_idx = pt.constant(np.array([0, 2, 4], dtype="int64"))
    out = buf2[write_idx].set(val3)[:, :3]
    rewritten = rewrite_graph(out, **rw_kw)
    utt.assert_equal_computations([rewritten], [out])

    # This could simplify to buf2[:2, :2], but the delegated rewrite only
    # supports 1D indices, not the Cartesian indices needed for both slices.
    out = buf2[[2, 3], [2, 3]].set(1)[:2, :2]
    rewritten = rewrite_graph(out, **rw_kw)
    utt.assert_equal_computations([rewritten], [out])


class TestReadOfWriteConstantIndices:
    def setup_method(self):
        mode = get_default_mode()
        # Exclude ``local_adv_idx_to_slice`` (the canonical arange→
        # slice rewrite): otherwise it rewrites reads like ``[2, 4]`` into a basic
        # ``Subtensor`` *before* the collapse rewrite gets a chance, hiding
        # the AdvancedIncSubtensor parent the test is exercising. In
        # FAST_RUN ``local_slice_read_of_write`` would convert the basic
        # Subtensor back in specialize, but FAST_COMPILE skips that.
        self.mode = mode.including(
            "local_advanced_read_of_write_constant_indices",
        ).excluding("fusion", "local_adv_idx_to_slice")

    def test_set_with_non_full_slice(self):
        x = matrix("x", dtype="float64")
        v = matrix("v", dtype="float64", shape=(2, 1))
        stop = pt.lscalar("stop")
        out = x[[0, 1], :stop].set(v)[[1, 0], :stop]

        result = utt.RewriteTester(
            [x, v, stop],
            [out],
            include=None,
            custom_rewrite=local_advanced_read_of_write_constant_indices,
        )
        written = pt.alloc(v, 2, slice_len(slice(None, stop), x.shape[1]))
        result.assert_graph(written[[1, 0], :])

        dx = np.arange(12.0).reshape(3, 4)
        dv = np.array([[10.0], [20.0]])
        for stop_value in (0, 2):
            result.assert_eval(dx, dv, stop_value)

    def test_inc_of_wider_float(self):
        x, v = pt.vector("x", dtype="float32"), pt.vector("v", dtype="float64")
        result = utt.RewriteTester(
            [x, v],
            [x[[0, 2]].inc(v)[[2, 0]]],
            include=None,
            custom_rewrite=local_advanced_read_of_write_constant_indices,
        )
        result.assert_graph(pt.cast(x[[2, 0]] + pt.alloc(v, 2)[[1, 0]], "float32"))
        result.assert_eval(np.full(3, -(2.0**24), "float32"), np.full(2, 2.0**24 + 1))

    def test_inc_multi_axis_unique_const(self):
        """Multi-axis ``x[idx_a, idx_b].inc(v)[idx_a, idx_b]`` with
        unique-per-axis constant indices collapses to ``x[idx] + v``."""
        x = matrix("x", dtype="float64")
        v = vector("v", dtype="float64")
        cidx_a = pt.constant(np.array([0, 2, 3], dtype="int32"))
        cidx_b = pt.constant(np.array([1, 2, 4], dtype="int32"))

        out = inc_subtensor(x[cidx_a, cidx_b], v)[cidx_a, cidx_b]
        f = function([x, v], out, self.mode)

        topo = f.maker.fgraph.toposort()
        assert not any(isinstance(n.op, AdvancedIncSubtensor) for n in topo)

        dx = np.random.random((4, 5))
        dv = np.random.random((3,))
        expected = dx.copy()
        expected[[0, 2, 3], [1, 2, 4]] += dv
        np.testing.assert_allclose(f(dx, dv), expected[[0, 2, 3], [1, 2, 4]])

    def test_non_leading_adv(self):
        """The constant-indices rewrite must place the advanced axis correctly
        for non-leading layouts: ``x[:, a, b]`` (consecutive non-leading,
        adv stays at axis 1) and ``x[a, :, b]`` (non-consecutive, numpy
        hoists adv to axis 0).
        """
        x = pt.tensor3("x", dtype="float64")
        v = matrix("v", dtype="float64")
        ca = pt.constant(np.array([0, 1], dtype="int64"))
        cb = pt.constant(np.array([2, 3], dtype="int64"))

        np.random.seed(0)
        dx = np.random.random((3, 4, 5))
        dv = np.random.random((3, 2))  # matches numpy x[:, ca, cb].shape

        # Consecutive non-leading: result shape (3, 2), adv at axis 1
        for op, expected_fn in (
            (set_subtensor, lambda dx, dv: dv),
            (inc_subtensor, lambda dx, dv: dx[:, [0, 1], [2, 3]] + dv),
        ):
            out = op(x[:, ca, cb], v)[:, ca, cb]
            f = function([x, v], out, self.mode)
            topo = f.maker.fgraph.toposort()
            assert not any(isinstance(n.op, AdvancedIncSubtensor) for n in topo)
            np.testing.assert_allclose(f(dx, dv), expected_fn(dx, dv))

        # Non-consecutive: numpy hoists adv to axis 0 → result shape (2, 4)
        dv2 = np.random.random((2, 4))
        for op, expected_fn in (
            (set_subtensor, lambda dx, dv: dv),
            (inc_subtensor, lambda dx, dv: dx[[0, 1], :, [2, 3]] + dv),
        ):
            out = op(x[ca, :, cb], v)[ca, :, cb]
            f = function([x, v], out, self.mode)
            topo = f.maker.fgraph.toposort()
            assert not any(isinstance(n.op, AdvancedIncSubtensor) for n in topo)
            np.testing.assert_allclose(f(dx, dv2), expected_fn(dx, dv2))

    def test_partial_coverage_set(self):
        """Partial-coverage set: read indices overlap only some write indices.
        Covered positions come from ``v``; uncovered positions are read from
        the base.  Works for both constant-fill and non-constant bases.

        The rewrite transforms a multi-axis write into a 1-axis write on a
        gathered slice; the marker is that no multi-axis
        ``AdvancedIncSubtensor`` remains (single-axis ``...1`` variants are
        the target state).
        """
        v = vector("v", dtype="float64")
        write_a = pt.constant(np.array([0, 1, 2], dtype="int64"))
        write_b = pt.constant(np.array([0, 1, 2], dtype="int64"))
        # Read positions: (0,0) covered (=v[0]), (1,2) uncovered (=base), (2,2) covered (=v[2])
        read_a = pt.constant(np.array([0, 1, 2], dtype="int64"))
        read_b = pt.constant(np.array([0, 2, 2], dtype="int64"))

        dv = np.array([10.0, 20.0, 30.0])

        # Constant-fill base (zeros).
        out_zeros = set_subtensor(pt.zeros((4, 4))[write_a, write_b], v)[read_a, read_b]
        f_zeros = function([v], out_zeros, self.mode)
        assert not any(
            isinstance(n.op, AdvancedIncSubtensor) and len(n.op.idx_list) > 1
            for n in f_zeros.maker.fgraph.toposort()
        )
        np.testing.assert_allclose(f_zeros(dv), [10.0, 0.0, 30.0])

        # Non-constant base: uncovered positions must read from the base.
        x = matrix("x", dtype="float64")
        out_x = set_subtensor(x[write_a, write_b], v)[read_a, read_b]
        f_x = function([x, v], out_x, self.mode)
        assert not any(
            isinstance(n.op, AdvancedIncSubtensor) and len(n.op.idx_list) > 1
            for n in f_x.maker.fgraph.toposort()
        )
        np.random.seed(0)
        dx = np.random.random((4, 4))
        # Expected: covered → v values; uncovered (1,2) → dx[1,2]
        np.testing.assert_allclose(f_x(dx, dv), [10.0, dx[1, 2], 30.0])

    def test_partial_coverage_inc(self):
        """Partial-coverage inc: works with any base since we read base and
        add v only at covered positions.  Same marker as
        ``test_partial_coverage_set``: no multi-axis ``AdvancedIncSubtensor``.
        """
        x = matrix("x", dtype="float64")
        v = vector("v", dtype="float64")
        write_a = pt.constant(np.array([0, 1, 2], dtype="int64"))
        write_b = pt.constant(np.array([0, 1, 2], dtype="int64"))
        # (0,0) covered, (1,2) uncovered, (2,2) covered
        read_a = pt.constant(np.array([0, 1, 2], dtype="int64"))
        read_b = pt.constant(np.array([0, 2, 2], dtype="int64"))

        out = inc_subtensor(x[write_a, write_b], v)[read_a, read_b]
        f = function([x, v], out, self.mode)

        topo = f.maker.fgraph.toposort()
        assert not any(
            isinstance(n.op, AdvancedIncSubtensor) and len(n.op.idx_list) > 1
            for n in topo
        )

        np.random.seed(0)
        dx = np.random.random((4, 4))
        dv = np.array([10.0, 20.0, 30.0])
        expected = dx[[0, 1, 2], [0, 2, 2]].copy()
        expected[0] += dv[0]  # (0,0) covered by write index 0
        expected[2] += dv[2]  # (2,2) covered by write index 2
        np.testing.assert_allclose(f(dx, dv), expected)

    @pytest.mark.parametrize("write_bool", [False, True])
    @pytest.mark.parametrize("read_bool", [False, True])
    def test_bool_and_int_indices(self, write_bool, read_bool):
        """Bool and int advanced indices are interchangeable at the rewrite
        boundary; all four combos must collapse the buffer identically."""
        write_pos = np.array([0, 1, 3])
        read_pos = np.array([2, 4])
        write_idx = np.zeros(5, dtype=bool) if write_bool else write_pos
        if write_bool:
            write_idx[write_pos] = True
        read_idx = np.zeros(5, dtype=bool) if read_bool else read_pos
        if read_bool:
            read_idx[read_pos] = True

        x = vector("x", dtype="float64")
        v = vector("v", dtype="float64")
        out = set_subtensor(x[pt.constant(write_idx)], v)[pt.constant(read_idx)]
        f = function([x, v], out, self.mode)
        assert not any(
            isinstance(n.op, AdvancedIncSubtensor) for n in f.maker.fgraph.toposort()
        )
        dx = np.arange(5.0)
        dv = np.array([10.0, 20.0, 30.0])
        np.testing.assert_allclose(f(dx, dv), dx[read_pos])


class TestBasicReadOfWriteConstantIndices:
    @staticmethod
    def rewrite(inputs, out, include=None):
        return utt.RewriteTester(
            list(inputs),
            [out],
            include=include,
            custom_rewrite=local_basic_read_of_write_constant_indices,
        )

    @pytest.mark.parametrize(
        "length, write, read, expected",
        [
            # Full coverage (the first is #2691)
            (None, np.s_[1:3], np.s_[2], lambda x, v: v[1]),
            (None, np.s_[1:5], np.s_[2:4], lambda x, v: v[1:3]),
            (6, np.s_[-4:], np.s_[-1], lambda x, v: v[3]),
            # No coverage
            (None, np.s_[1:3], np.s_[3:6], lambda x, v: x[3:6]),
            # Partial coverage
            (None, np.s_[1:3], np.s_[2:6], lambda x, v: x[2:6][:1].set(v[1:])),
            (6, np.s_[2:5], np.s_[:-3], lambda x, v: x[:-3][2:].set(v[:1])),
            (None, np.s_[2], np.s_[1:4], lambda x, v: x[1:4][1].set(v)),
        ],
    )
    def test_vector(self, length, write, read, expected):
        x = pt.vector("x", shape=(length,))
        v = pt.tensor("v", shape=np.empty(6)[write].shape)
        result = self.rewrite([x, v], x[write].set(v)[read])
        result.assert_graph(expected(x, v))
        result.assert_eval(np.arange(6.0), 10 + np.arange(6.0)[write])

    def test_inc(self):
        x, v = pt.matrix("x", shape=(6, 9)), pt.matrix("v", shape=(6, 3))
        written = x[:, 4:7].inc(v)
        for read, expected in [
            (np.s_[:, 5:7], x[:, 5:7] + v[:, 1:]),
            (np.s_[:, 2:6], x[:, 2:6][:, 2:].inc(v[:, :2])),
        ]:
            result = self.rewrite([x, v], written[read])
            result.assert_graph(expected)
            result.assert_eval(np.arange(54.0).reshape(6, 9), np.ones((6, 3)))

    def test_shared_partial_reads(self):
        x = pt.zeros(100)
        v = pt.vector("v", shape=(20,))
        written = x[10:30].inc(v)
        result = utt.RewriteTester(
            [v],
            [written[:20], written[20:40]],
            include=None,
            custom_rewrite=local_reads_of_shared_basic_write,
        )
        result.assert_graph(x[:20][10:].inc(v[:10]), x[20:40][:10].inc(v[10:]))
        result.assert_eval(np.arange(20, dtype=v.dtype))

        for outputs in [
            [written[:25], written[15:40]],  # overlapping patches repeat writes
            [written[:20], written[20:]],  # the replacements fill the whole buffer
            [written[:20], written[20:40], written.sum()],  # the sum uses the buffer
        ]:
            result = utt.RewriteTester(
                [v],
                outputs,
                include=None,
                custom_rewrite=local_reads_of_shared_basic_write,
            )
            result.assert_graph(*outputs)

    def test_mixed_axes(self):
        x = pt.tensor3("x", shape=(4, 5, 6))
        v = pt.matrix("v", shape=(2, 6))
        i = pt.lscalar("i")
        values = [np.arange(120.0).reshape(4, 5, 6), np.arange(12.0).reshape(2, 6), 1]
        # The same symbolic index on one axis, constants on the others
        written = x[i, 1:3].set(v)
        for read, expected in [
            (np.s_[i, 2, 3:], v[1, 3:]),
            (np.s_[i, :, 0], x[i, :, 0][1:3].set(v[:, 0])),
        ]:
            result = self.rewrite([x, v, i], written[read], include="merge")
            result.assert_graph(expected)
            result.assert_eval(*values)
        # A scalar write read through a slice of length one keeps the axis
        result = self.rewrite([x, v, i], x[:2, 3].set(v)[1, 3:4])
        result.assert_graph(pt.expand_dims(v[1], 0))
        result.assert_eval(*values)

    def test_broadcast_and_dtype(self):
        x = pt.matrix("x", shape=(4, 5), dtype="float32")
        v = pt.vector("v", shape=(5,), dtype="float64")
        values = [np.ones((4, 5), dtype="float32"), np.arange(5.0) + 0.1]
        result = self.rewrite([x, v], x[1:3].set(v)[2, 1:])
        result.assert_graph(pt.cast(pt.alloc(v, 2, 5)[1, 1:], "float32"))
        result.assert_eval(*values)
        result = self.rewrite([x, v], x[1:3].inc(v)[2, 1:])
        result.assert_graph(pt.cast(x[2, 1:] + pt.alloc(v, 2, 5)[1, 1:], "float32"))
        result.assert_eval(*values)

    def test_not_applied(self):
        x, v = pt.vector("x", shape=(6,)), pt.vector("v", shape=(2,))
        y, i = pt.vector("y"), pt.lscalar("i")
        for out in [
            x[1:3].set(v)[i],  # symbolic read
            x[i : i + 2].set(v)[2],  # symbolic write
            x[1:5:2].set(v)[3],  # step
            x[1:3].set(v)[:],  # the read takes everything
            x[:].inc(x)[2],  # the write takes everything
            x[1:3].set(v)[7],  # out of bounds
            y[-3:-1].set(v)[1:2],  # negative entries, unknown length
        ]:
            self.rewrite([x, y, v, i], out).assert_graph(out)
        # A write that is built anyway: only a covered read of a set is free
        for written, read, expected in [
            (x[1:3].set(v), np.s_[2:6], None),
            (x[1:3].inc(v), np.s_[2], None),
            (x[1:3].set(v), np.s_[2], v[1]),
        ]:
            result = utt.RewriteTester(
                [x, v],
                [written[read], pt.exp(written)],
                include=None,
                custom_rewrite=local_basic_read_of_write_constant_indices,
            )
            result.assert_graph(
                written[read] if expected is None else expected, pt.exp(written)
            )

    def test_gradient_of_slice(self):
        """The zero-padded gradient of a slice, read through another slice."""
        w = pt.matrix("w", shape=(6, 9))
        g = pt.grad((w[:, 4:7] ** 2).sum(), w)[:, 5:8]
        f = function([w], g, mode=get_mode("FAST_RUN").excluding("inplace"))
        assert not any(
            n.outputs[0].type.shape == (6, 9) for n in f.maker.fgraph.apply_nodes
        )
        w_value = np.arange(54.0).reshape(6, 9)
        expected = np.zeros((6, 3))
        expected[:, :2] = 2 * w_value[:, 5:7]
        np.testing.assert_allclose(f(w_value), expected)


class TestSumOfBasicWrite:
    @staticmethod
    def rewrite(inputs, out):
        return utt.RewriteTester(
            list(inputs), [out], include=None, custom_rewrite=local_sum_of_basic_write
        )

    def test_matrix(self):
        x, v = pt.matrix("x", shape=(6, 9)), pt.matrix("v", shape=(6, 3))
        values = [np.arange(54.0).reshape(6, 9), np.arange(18.0).reshape(6, 3)]
        result = self.rewrite([x, v], x[:, 4:7].inc(v).sum(axis=0))
        result.assert_graph(x.sum(axis=0)[4:7].inc(v.sum(axis=0)))
        result.assert_eval(*values)
        base = pt.alloc(x[0, 0], 6, 9)
        result = self.rewrite([x, v], base[:, 4:7].set(v).sum(axis=0))
        result.assert_graph(base.sum(axis=0)[4:7].set(v.sum(axis=0)))
        result.assert_eval(*values)

    def test_scalar_index_and_broadcast(self):
        x = pt.tensor3("x", shape=(2, 7, 5))
        v = pt.vector("v", shape=(5,))
        i = pt.lscalar("i")
        result = self.rewrite([x, v, i], x[:, i].inc(v).sum(axis=(0, 2)))
        result.assert_graph(
            x.sum(axis=(0, 2))[i].inc(pt.alloc(v, 2, 5).sum(axis=(0, 1)))
        )
        result.assert_eval(np.arange(70.0).reshape(2, 7, 5), np.arange(5.0), 3)

    def test_dtype(self):
        x = pt.matrix("x", shape=(3, 4), dtype="int8")
        v = pt.matrix("v", shape=(3, 2), dtype="float64")
        values = [np.full((3, 4), 100, dtype="int8"), np.full((3, 2), 2.7)]
        base = pt.alloc(x[0, 0], 3, 4)
        result = self.rewrite([x, v], base[:, 1:3].set(v).sum(axis=0, dtype="float32"))
        result.assert_graph(
            base.sum(axis=0, dtype="float32")[1:3].set(
                pt.cast(v, "int8").sum(axis=0, dtype="float32")
            )
        )
        result.assert_eval(*values)
        # An integer increment wraps around before a wider sum
        w = pt.matrix("w", shape=(3, 2), dtype="int8")
        out = x[:, 1:3].inc(w).sum(axis=0)
        self.rewrite([x, w], out).assert_graph(out)
        # A float increment of integers truncates the sum, not the increment
        out = x[:, 1:3].inc(v).sum(axis=0, dtype="int8")
        self.rewrite([x, v], out).assert_graph(out)

    def test_inc_narrower_buffer(self):
        x = pt.matrix("x", shape=(3, 4), dtype="float32")
        v = pt.matrix("v", shape=(3, 2), dtype="float64")
        out = x[:, 1:3].inc(v).sum(axis=0)
        result = self.rewrite([x, v], out)
        result.assert_graph(out)
        result.assert_eval(
            np.full((3, 4), -(2.0**24), dtype=x.dtype),
            np.full((3, 2), 2.0**24 + 1, dtype=v.dtype),
        )

    def test_not_applied(self):
        x, v = pt.matrix("x", shape=(6, 9)), pt.matrix("v", shape=(6, 3))
        for out in [
            x[:, 4:7].set(v).sum(axis=0),  # the base is neither constant nor Alloc
            x[:, 4:7].inc(v).sum(axis=1),  # an axis the write takes part of
            x[:, 4:7].inc(v).sum(),
            x[:, :].inc(x).sum(axis=0),  # the write takes everything
        ]:
            self.rewrite([x, v], out).assert_graph(out)

        written = x[:, 4:7].inc(v)
        out = written.sum(axis=0)
        result = utt.RewriteTester(
            [x, v],
            [written, out],
            include=None,
            custom_rewrite=local_sum_of_basic_write,
        )
        result.assert_graph(written, out)


class TestWriteOfWriteSameIndices:
    def test_set_of_set_basic_slice(self):
        """Outer set shadows inner write: ``x[sl].set(a)[sl].set(b) -> x[sl].set(b)``."""
        x = matrix("x")
        a = matrix("a")
        b = matrix("b")
        stop = iscalar("stop")

        out = set_subtensor(set_subtensor(x[:stop], a)[:stop], b)
        rewritten = rewrite_graph(out, include=("canonicalize", "specialize"))
        utt.assert_equal_computations([rewritten], [set_subtensor(x[:stop], b)])

    def test_inc_of_inc_basic_slice(self):
        """Inc+inc folds the increments: ``x[sl].inc(a)[sl].inc(b) -> x[sl].inc(a + b)``."""
        x = matrix("x")
        a = matrix("a")
        b = matrix("b")
        stop = iscalar("stop")

        out = inc_subtensor(inc_subtensor(x[:stop], a)[:stop], b)
        rewritten = rewrite_graph(out, include=("canonicalize", "specialize"))
        utt.assert_equal_computations([rewritten], [inc_subtensor(x[:stop], a + b)])

    def test_inc_of_set_basic_slice(self):
        """Inc-of-set with slices (trivially unique):
        ``x[sl].set(a)[sl].inc(b) -> x[sl].set(a + b)``."""
        x = matrix("x")
        a = matrix("a")
        b = matrix("b")
        stop = iscalar("stop")

        out = inc_subtensor(set_subtensor(x[:stop], a)[:stop], b)
        rewritten = rewrite_graph(out, include=("canonicalize", "specialize"))
        utt.assert_equal_computations([rewritten], [set_subtensor(x[:stop], a + b)])

    def test_inc_of_set_zero_base_emits_inc(self):
        """When the set base is zero, inc-of-set becomes an inc so that
        downstream zero-aware rewrites keep firing."""
        a = matrix("a")
        b = matrix("b")
        stop = iscalar("stop")
        zeros = pt.zeros((5, 5))

        out = inc_subtensor(set_subtensor(zeros[:stop], a)[:stop], b)
        rewritten = rewrite_graph(out, include=("canonicalize", "specialize"))
        utt.assert_equal_computations([rewritten], [inc_subtensor(zeros[:stop], a + b)])

    def test_inc_of_set_advanced_jointly_unique(self):
        """Inc-of-set fires when advanced indices are jointly duplicate-free, even
        though neither axis is unique on its own: ``tril_indices`` coordinates come
        from a single ``Nonzero`` and collapse to ``x[idx].set(a + b)``. A leading
        slice flattens its (symbolic) bounds into the index variables; those must
        not be mistaken for advanced indices that block the joint check, so the
        collapse still fires with a leading slice."""
        n = iscalar("n")
        rows, cols = pt.tril_indices(n)

        x = matrix("x", dtype="float64")
        a = vector("a", dtype="float64")
        b = vector("b", dtype="float64")
        out = inc_subtensor(set_subtensor(x[rows, cols], a)[rows, cols], b)
        result = utt.RewriteTester(
            [x, a, b, n],
            [out],
            include=[],
            custom_rewrite=local_write_of_write_same_indices,
        )
        result.assert_graph(set_subtensor(x[rows, cols], a + b))

        xs = tensor3("x", dtype="float64")
        a2 = matrix("a", dtype="float64")
        b2 = matrix("b", dtype="float64")
        lo, hi = iscalar("lo"), iscalar("hi")
        out_slice = inc_subtensor(
            set_subtensor(xs[lo:hi, rows, cols], a2)[lo:hi, rows, cols], b2
        )
        result_slice = utt.RewriteTester(
            [xs, a2, b2, lo, hi, n],
            [out_slice],
            include=[],
            custom_rewrite=local_write_of_write_same_indices,
        )
        result_slice.assert_graph(set_subtensor(xs[lo:hi, rows, cols], a2 + b2))

    def test_inc_of_set_advanced_with_slice_rewritten(self):
        """A bounded slice flattens its (symbolic) bounds into the index
        variables; those must not be mistaken for advanced indices and block the
        uniqueness check. With a leading slice and a unique advanced index the
        inc-of-set still collapses to ``x[lo:hi, idx].set(a + b)``."""
        x = tensor3("x", dtype="float64")
        a = matrix("a", dtype="float64")
        b = matrix("b", dtype="float64")
        lo, hi = iscalar("lo"), iscalar("hi")
        idx = pt.constant(np.array([0, 2], dtype="int32"))

        out = inc_subtensor(set_subtensor(x[lo:hi, idx], a)[lo:hi, idx], b)
        rewritten = rewrite_graph(out, include=("canonicalize", "specialize"))
        utt.assert_equal_computations(
            [rewritten], [set_subtensor(x[lo:hi, idx], a + b)]
        )

    def test_inc_of_set_advanced_non_unique_not_rewritten(self):
        """Inc-of-set requires unique indices; duplicate constant indices
        on advanced axes block the rewrite."""
        x = matrix("x", dtype="float64")
        a = matrix("a", dtype="float64")
        b = matrix("b", dtype="float64")
        cidx = pt.constant(np.array([1, 3, 3], dtype="int32"))

        out = inc_subtensor(set_subtensor(x[cidx], a)[cidx], b)
        f = function([x, a, b], out)

        topo = f.maker.fgraph.toposort()
        # Both writes must remain; rewrite can't prove uniqueness.
        assert sum(1 for n in topo if isinstance(n.op, AdvancedIncSubtensor)) == 2


class TestSubtensorAllocRewrites:
    def setup_method(self):
        mode = get_default_mode()
        self.mode = mode.including(
            "local_incsubtensor_of_zeros",
            "local_setsubtensor_of_constants",
            "local_0_dot_x",
        )

    def test_setsubtensor_allocs0(self):
        x = matrix()
        y = matrix()
        x0 = pt.zeros_like(x)
        y0 = pt.zeros_like(y)
        z = set_subtensor(x0[:4], y0)
        f = function([x, y], z, mode=self.mode)
        assert all(
            not isinstance(n.op, IncSubtensor) for n in f.maker.fgraph.toposort()
        )

    def test_setsubtensor_allocs1(self):
        y = matrix()
        x0 = pt.constant(np.asarray(np.zeros((4, 4)), dtype=config.floatX))
        y0 = pt.zeros_like(y)
        z = set_subtensor(x0[:4], y0)
        f = function([y], z, mode=self.mode)
        assert all(
            not isinstance(n.op, IncSubtensor) for n in f.maker.fgraph.toposort()
        )

    def test_setsubtensor_allocs1t(self):
        y = matrix()
        x0 = pt.constant(np.asarray(np.zeros((4, 4)), dtype=config.floatX))
        y0 = pt.zeros_like(y)
        z = set_subtensor(x0[:4], y0.T)
        f = function([y], z, mode=mode_opt)
        assert all(
            not isinstance(n.op, IncSubtensor) for n in f.maker.fgraph.toposort()
        )

    def test_setsubtensor_allocs2(self):
        x = matrix()
        y0 = pt.constant(np.asarray(np.zeros_like((4, 4)), dtype=config.floatX))
        x0 = pt.zeros_like(x)
        z = set_subtensor(x0[:4], y0)
        f = function([x], z, mode=self.mode)
        assert all(
            not isinstance(n.op, IncSubtensor) for n in f.maker.fgraph.toposort()
        )

    def test_incsubtensor_allocs0(self):
        x = matrix()
        y = matrix()
        y0 = pt.zeros_like(y)
        z = inc_subtensor(x[:4], y0)
        f = function([x, y], z, mode=self.mode)
        assert all(
            not isinstance(n.op, IncSubtensor) for n in f.maker.fgraph.toposort()
        )

    def test_incsubtensor_allocs0t(self):
        x = matrix()
        y = matrix()
        y0 = pt.zeros_like(y)
        z = inc_subtensor(x[:4], y0.T)
        f = function([x, y], z, mode=mode_opt)
        assert all(
            not isinstance(n.op, IncSubtensor) for n in f.maker.fgraph.toposort()
        )

    def test_incsubtensor_allocs1(self):
        x = matrix()
        y0 = pt.constant(np.asarray(np.zeros_like((4, 4)), dtype=config.floatX))
        z = inc_subtensor(x[:4], y0)
        f = function([x], z, mode=self.mode)
        assert all(
            not isinstance(n.op, IncSubtensor) for n in f.maker.fgraph.toposort()
        )

    def test_incsubtensor_x_zeros(self):
        x = pt.constant(np.asarray(np.zeros((4, 4)), dtype=config.floatX))
        y = matrix()
        z = inc_subtensor(x[:3], y)
        f = function([y], z)
        inc_nodes = [
            n for n in f.maker.fgraph.toposort() if isinstance(n.op, IncSubtensor)
        ]

        assert len(inc_nodes) == 1
        node_is_set_instead_of_inc = inc_nodes[0].op.set_instead_of_inc
        assert node_is_set_instead_of_inc
        test_y = np.random.random((3, 4)).astype(config.floatX)
        expected = np.zeros((4, 4), dtype=config.floatX)
        expected[:3] += test_y
        utt.assert_allclose(f(test_y), expected)

        # also check the flag doesn't get set if first input is not zeros:
        not_all_zeros = np.zeros((4, 4))
        not_all_zeros[1, 0] = 0.001
        x = pt.constant(np.asarray(not_all_zeros, dtype=config.floatX))
        y = matrix()
        z = inc_subtensor(x[:3], y)
        f = function([y], z)
        inc_nodes = [
            n for n in f.maker.fgraph.toposort() if isinstance(n.op, IncSubtensor)
        ]
        assert len(inc_nodes) == 1
        assert inc_nodes[0].op.set_instead_of_inc is False
        test_y = np.random.random((3, 4)).astype(config.floatX)
        expected = not_all_zeros.copy()
        expected[:3] += test_y
        utt.assert_allclose(f(test_y), expected)

    def test_advancedincsubtensor1_allocs0(self):
        x = matrix()
        y = matrix()
        y0 = pt.zeros_like(y)
        z = inc_subtensor(x[[0, 1, 2, 3]], y0)
        f = function([x, y], z, mode=self.mode)
        assert all(
            not isinstance(n.op, AdvancedIncSubtensor)
            for n in f.maker.fgraph.toposort()
        )

    def test_advancedincsubtensor1_allocs0t(self):
        x = matrix()
        y = matrix()
        y0 = pt.zeros_like(y)
        z = inc_subtensor(x[[0, 1, 2, 3]], y0.T)
        f = function([x, y], z, mode=mode_opt)
        assert all(
            not isinstance(n.op, AdvancedIncSubtensor)
            for n in f.maker.fgraph.toposort()
        )

    def test_advancedincsubtensor1_allocs1(self):
        x = matrix()
        y0 = pt.constant(np.asarray(np.zeros_like((4, 4)), dtype=config.floatX))
        z = inc_subtensor(x[[0, 1, 2, 3]], y0)
        f = function([x], z, mode=self.mode)
        assert all(
            not isinstance(n.op, AdvancedIncSubtensor)
            for n in f.maker.fgraph.toposort()
        )

    def test_advancedincsubtensor_allocs0(self):
        x = matrix()
        y = matrix()
        y0 = pt.zeros_like(y)
        z = inc_subtensor(x[[[0, 0], [1, 1]], [[0, 1], [0, 1]]], y0)
        f = function([x, y], z, mode=self.mode)
        assert all(
            not isinstance(n.op, AdvancedIncSubtensor)
            for n in f.maker.fgraph.toposort()
        )

    def test_advancedincsubtensor_allocs0t(self):
        x = matrix()
        y = matrix()
        y0 = pt.zeros_like(y)
        z = inc_subtensor(x[[[0, 0], [1, 1]], [[0, 1], [0, 1]]], y0.T)
        f = function([x, y], z, mode=mode_opt)
        assert all(
            not isinstance(n.op, AdvancedIncSubtensor)
            for n in f.maker.fgraph.toposort()
        )

    def test_advancedincsubtensor_allocs1(self):
        x = matrix()
        y0 = pt.constant(np.asarray(np.zeros_like((2, 2)), dtype=config.floatX))
        z = inc_subtensor(x[[[0, 0], [1, 1]], [[0, 1], [0, 1]]], y0)
        f = function([x], z, mode=self.mode)
        assert all(
            not isinstance(n.op, AdvancedIncSubtensor)
            for n in f.maker.fgraph.toposort()
        )

    def test_dot_allocs_0(self):
        v1 = vector("v1")
        v2 = vector("v2")
        m1 = matrix("m1")
        m2 = matrix("m2")
        vv2 = np.asarray([0, 1], dtype=config.floatX)
        vm2 = np.asarray([[1, 2], [4, 5]], dtype=config.floatX)
        vv3 = np.asarray([0, 1, 2], dtype=config.floatX)
        vm3 = np.asarray([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=config.floatX)
        for _e1 in [(v1, vv2, vv3), (m1, vm2, vm3)]:
            for _e2 in [(v2, vv2, vv3), (m2, vm2, vm3)]:
                for p in [0, 1]:
                    if p == 0:
                        e1 = pt.zeros_like(_e1[0])
                        e2 = _e2[0]
                    else:
                        e1 = _e1[0]
                        e2 = pt.zeros_like(_e2[0])
                    o = dot(e1, e2)
                    f = function([_e1[0], _e2[0]], o, mode=self.mode)
                    f(_e1[1], _e2[1])
                    f(_e1[2], _e2[2])
                    assert all(
                        not isinstance(n.op, Dot) for n in f.maker.fgraph.toposort()
                    )

                    # test that we don't remove shape errors if we exclude shape_unsafe
                    f_safe = f = function(
                        [_e1[0], _e2[0]], o, mode=self.mode.excluding("shape_unsafe")
                    )
                    with pytest.raises((ValueError, AssertionError)):
                        f_safe(_e1[1], _e2[2])
                    with pytest.raises((ValueError, AssertionError)):
                        f_safe(_e1[2], _e2[1])


def test_local_IncSubtensor_serialize():
    d = np.random.normal(0, 0.01, size=(100, 100))
    d = d.astype(config.floatX)

    W = shared(d, name="W")
    i = vector("i", dtype="int64")
    j = vector("j", dtype="int64")
    t = scalar("t")
    y = (W[i] + W[j] + W[1] + W[i, j]).sum()
    cost = sqr(t - y)
    dW = pytensor.grad(cost, W)
    mode = get_default_mode().excluding("fusion")
    mode = mode.including("local_IncSubtensor_serialize")
    f = function([i, j, t], updates=[(W, W - 0.01 * dW)], mode=mode)
    topo = f.maker.fgraph.toposort()
    adds = [
        n
        for n in topo
        if isinstance(n.op, Elemwise) and isinstance(n.op.scalar_op, ps.Add)
    ]
    for a in adds:
        assert not any(
            inp.owner
            and isinstance(
                inp.owner.op,
                IncSubtensor | AdvancedIncSubtensor,
            )
            for inp in a.inputs
        )

    # Now test that the stack trace is copied over properly,
    # if we return the gradients. We need to use same mode as before.
    f = function([i, j, t], dW, mode=mode)
    assert check_stack_trace(
        f,
        ops_to_check=[
            IncSubtensor,
            AdvancedIncSubtensor,
        ],
    )


def test_local_set_to_inc_subtensor():
    v = fmatrix()
    # Non-constant-step index keeps the AdvancedSubtensor1 in place for
    # ``local_set_to_inc_subtensor`` to match against.
    s = v[[2, 0, 1]]
    g = s + 3
    r = set_subtensor(s, g)

    mode = get_default_mode().excluding("fuse_indexed_into_elemwise")
    moder = mode.excluding("local_set_to_inc_subtensor")
    modet = mode.including("local_set_to_inc_subtensor")
    f1 = function([v], r, mode=moder)
    f2 = function([v], r, mode=modet)

    advi1 = [
        n for n in f1.maker.fgraph.toposort() if isinstance(n.op, AdvancedIncSubtensor)
    ]

    advi2 = [
        n for n in f2.maker.fgraph.toposort() if isinstance(n.op, AdvancedIncSubtensor)
    ]

    # We only have SetSubtensor in f1
    assert all(n.op.set_instead_of_inc for n in advi1)
    # We don't have any SetSubtensor in f2
    assert not any(n.op.set_instead_of_inc for n in advi2)

    val = np.random.standard_normal((3, 2)).astype("float32")

    r1 = f1(val)
    r2 = f2(val)

    utt.assert_allclose(r1, r2)

    # Finally, test that the stack trace is copied over properly,
    # before and after optimization.
    assert check_stack_trace(f1, ops_to_check=AdvancedIncSubtensor)
    assert check_stack_trace(f2, ops_to_check="all")


def test_local_set_to_inc_subtensor_duplicate_indices():
    """``set(x[idx] + other)`` collapses to ``inc(x, other, idx)`` only when
    ``idx`` is duplicate-free: a dense set is last-wins while inc accumulates, so
    with repeated indices the inc form over-counts. The rewrite must not fire on a
    possibly-duplicated symbolic index, and a wrongly-collapsed inc would diverge
    at the repeated position (index 1 -> 20 + 1 + 2 instead of 20 + 2)."""
    v = vector("v")
    other = vector("other")
    idx = ivector("idx")

    out = set_subtensor(v[idx], v[idx] + other)

    mode = get_default_mode().excluding("fuse_indexed_into_elemwise")
    f = function([v, other, idx], out, mode=mode)

    # The symbolic index is not provably unique, so the set survives.
    assert all(
        n.op.set_instead_of_inc
        for n in f.maker.fgraph.toposort()
        if isinstance(n.op, AdvancedIncSubtensor)
    )

    # Soundness pinned against a no-rewrite reference at a duplicated index.
    dv = np.array([10.0, 20.0, 30.0], dtype=v.dtype)
    dother = np.array([1.0, 2.0], dtype=v.dtype)
    didx = np.array([1, 1], dtype="int32")
    f_ref = function([v, other, idx], out, mode=Mode(linker="py", optimizer=None))
    np.testing.assert_allclose(f(dv, dother, didx), f_ref(dv, dother, didx))

    # A constant duplicated index is also left alone.
    out_const = set_subtensor(v[[1, 1]], v[[1, 1]] + other)
    f_const = function([v, other], out_const, mode=mode)
    assert all(
        n.op.set_instead_of_inc
        for n in f_const.maker.fgraph.toposort()
        if isinstance(n.op, AdvancedIncSubtensor)
    )


def test_local_set_to_inc_subtensor_indexed_axis():
    """The collapsed inc must keep indexing the axis the set wrote to. ``idx_list``
    is what pins an index to its axis, so a read of ``x[:, i]`` matching a write to
    ``x[i]`` would transpose the update."""
    x = matrix("x", shape=(3, 3))
    other = matrix("other", shape=(3, 3))
    i = pt.constant(np.array([2, 0, 1]))

    result = utt.RewriteTester([x, other], [x[:, i].set(x[:, i] + other)])
    result.assert_graph(x[:, i].inc(other))
    result.assert_eval(np.zeros((3, 3)), np.arange(9.0).reshape(3, 3))


@pytest.mark.parametrize(
    "rows, cols, collapses",
    [
        # No axis is duplicate-free on its own, but the joint pairs (0,2), (1,2)
        # are distinct, so accumulating is safe.
        ([0, 1], [2, 2], True),
        # The joint pairs (1,2), (1,2) repeat: an inc would double-count.
        ([1, 1], [2, 2], False),
    ],
)
def test_local_set_to_inc_subtensor_multiple_indices(rows, cols, collapses):
    """With several advanced indices the written positions are the broadcast tuples
    of the entries, so joint uniqueness governs the collapse. The indices also have
    to survive it: rebuilding with only the first would write the wrong positions."""
    x = matrix("x", shape=(3, 3))
    other = vector("other", shape=(2,))
    rows = pt.constant(np.array(rows))
    cols = pt.constant(np.array(cols))

    out = x[rows, cols].set(x[rows, cols] + other)
    result = utt.RewriteTester([x, other], [out])
    if collapses:
        result.assert_graph(x[rows, cols].inc(other))
    else:
        result.assert_graph(out)
    result.assert_eval(np.arange(9.0).reshape(3, 3), np.array([100.0, 200.0]))


def test_local_adv_idx_to_slice_boolean_mask():
    """A boolean mask is a single index on the leading axis just like an integer
    vector, but selects where it is True rather than by position, so the arange
    reasoning must not be applied to it."""
    x = matrix("x", shape=(5, 2))
    mask = np.zeros((5, 2), dtype=bool)
    mask[2, 0] = True
    mask[3, 1] = True

    # `o3` rather than the default `canonicalize`: the rewrites that read a
    # leading-axis index only run once the shape feature is in place.
    result = utt.RewriteTester([x], [x[mask]], include="o3")
    result.assert_graph(x[mask])
    result.assert_eval(np.arange(10.0).reshape(5, 2))


@pytest.mark.parametrize(
    "axis, slices_fn, expected_nodes",
    [
        # Below should be merged
        (0, lambda _: ((slice(None, 5, None),), (slice(5, None, None),)), 1),
        (0, lambda _: ((slice(0, 5, 1),), (slice(5, None, 1),)), 1),
        (
            0,
            lambda _: (
                (slice(0, 2, 1),),
                (slice(2, 4, None),),
                (slice(4, None, 1)),
            ),
            1,
        ),
        (
            0,
            lambda _: (
                (slice(None, 5, None), slice(None, -1, None)),
                (slice(5, None, None), slice(None, -1, None)),
            ),
            2,
        ),
        (
            1,
            lambda step: (
                (slice(2, None, step), slice(None, 2, None)),
                (slice(2, None, step), slice(2, 4, None)),
                (slice(2, None, step), slice(4, 6, None)),
            ),
            3,
        ),
        # Below NotImplemented: These could be merged, but we would need to evaluate the
        # start and stop values
        (0, lambda _: ((slice(None, 6, 3),), (slice(6, None, 3),)), 3),
        (0, lambda step: ((slice(None, 6, step),), (slice(6, None, step),)), 4),
        # Below should not be merged
        # 1 <= stop + 1 <= 5 isn't known (e.g. stop = -1), so this can't be x[1:5]
        (
            0,
            lambda stop: (
                (slice(1, stop + 1, None),),
                (slice(stop + 1, 5, None),),
                (slice(5, 7, None)),
            ),
            6,
        ),
        (0, lambda _: ((slice(5, None, None),), (slice(None, 5, None),)), 3),
        (0, lambda _: ((slice(None, 5, None),), (slice(4, None, None),)), 3),
        (1, lambda _: ((slice(None, 5, None),), (slice(5, None, None),)), 3),
        (
            0,
            lambda _: (
                (slice(2, None, None), slice(None, 2, None)),
                (slice(2, None, None), slice(2, 4, None)),
                (slice(2, None, None), slice(4, 6, None)),
            ),
            4,
        ),
        (
            0,
            lambda _: (
                (slice(None, 5, 2), slice(None, -1, None)),
                (slice(5, None, 3), slice(None, -1, None)),
            ),
            3,
        ),
        (
            0,
            lambda _: (
                (slice(None, 5, None), slice(None, -1, None)),
                (slice(5, None, None), slice(1, None, None)),
            ),
            3,
        ),
        (0, lambda stop: ((slice(None, stop, None),), (slice(3, None, None),)), 4),
        (0, lambda _: ((slice(None, 5, 2),), (slice(5, None, 2),)), 3),
    ],
)
def test_local_join_subtensors(axis, slices_fn, expected_nodes):
    x = pt.dmatrix("x")
    slice_scalar = pt.iscalar("slice_scalar")
    slices = slices_fn(slice_scalar)
    y = pt.concatenate([x[slice] for slice in slices], axis=axis)
    f = pytensor.function(
        [x, slice_scalar],
        y,
        mode=Mode("py").excluding("fusion"),
        on_unused_input="ignore",
    )
    nodes = f.maker.fgraph.toposort()
    assert len(nodes) == expected_nodes, nodes

    x_val = np.arange(100).reshape(10, 10)
    stop_val = 3
    slices_val = slices_fn(stop_val)
    f_val = np.concatenate([x_val[slice_val] for slice_val in slices_val], axis=axis)

    np.testing.assert_array_equal(f(x_val, stop_val), f_val)


@pytest.mark.parametrize(
    "slices_fn",
    [
        lambda s: [slice(None, -1), slice(-1, 2)],
        lambda s: [slice(1, s), slice(s, 5)],
        lambda s: [slice(s, 5), slice(5, 7)],
        lambda s: [slice(None, 5), slice(5, -2)],
    ],
)
def test_local_join_subtensors_unordered_bounds(slices_fn):
    # Bounds that may not be in order once clipped (here with s = 0) must not merge
    x, s = pt.dvector("x"), pt.iscalar("s")
    out = pt.concatenate([x[sl] for sl in slices_fn(s)])
    result = utt.RewriteTester([x, s], [out], custom_rewrite=local_join_subtensors)
    result.assert_graph(out)


def test_local_join_subtensors_min_max():
    # x[a:b] ++ x[b:c] is x[min(a, b):max(b, c)] for bounds all >= 0 or all negative
    x, y = pt.dvector("x"), pt.dvector("y")
    n = y.shape[0]
    cases = [
        ([x[:n], x[n:]], x[:]),
        ([x[6:8], x[8:6], x[6:9]], pt.concatenate([x[6:8], x[6:9]])),
        ([x[-5:-3], x[-3:-1]], x[-5:-1]),
    ]
    for parts, expected in cases:
        result = utt.RewriteTester(
            [x, y], [pt.concatenate(parts)], custom_rewrite=local_join_subtensors
        )
        result.assert_graph(expected)
        result.assert_eval(np.arange(10.0), np.zeros(3))

    # n >= 0 as a length, so the merge holds for any n: x[min(1, n):max(n, 5)]
    result = utt.RewriteTester(
        [x, y], [pt.concatenate([x[1:n], x[n:5]])], custom_rewrite=local_join_subtensors
    )
    [out] = result.rewr_fg.outputs
    assert isinstance(out.owner.op, Subtensor)
    for k in (0, 3, 8):
        result.assert_eval(np.arange(10.0), np.zeros(k))


def test_local_join_subtensors_skips_unmergeable_pair():
    x = pt.dvector("x")
    out = pt.concatenate([x[0:1], x[1:2], x[2:4:2], x[4:5], x[5:6]])
    result = utt.RewriteTester([x], [out], custom_rewrite=local_join_subtensors)
    result.assert_graph(pt.concatenate([x[:2], x[2:4:2], x[4:6]]))


def test_local_uint_constant_indices():
    mode = (
        get_default_mode()
        .including("specialize", "local_uint_constant_indices")
        .excluding("bool_idx_to_nonzero")
    )
    rng = np.random.default_rng(20900)

    # Subtensor, don't convert
    x = pt.vector("x")
    idx = pt.as_tensor_variable(np.array(-1, np.int64))
    z = x[idx]

    z_fn = pytensor.function([x], z, mode=mode)

    deepcopy_node = z_fn.maker.fgraph.outputs[0].owner
    subtensor_node = deepcopy_node.inputs[0].owner
    assert isinstance(subtensor_node.op, Subtensor)
    new_index = subtensor_node.inputs[1]
    assert isinstance(new_index, Constant)
    assert new_index.type.dtype == "int64"

    # `Subtensor`, one index, convert
    x = pt.vector("x")
    idx = pt.as_tensor_variable(np.array(1, np.int64))
    z = x[idx]

    z_fn = pytensor.function([x], z, mode=mode)

    deepcopy_node = z_fn.maker.fgraph.outputs[0].owner
    subtensor_node = deepcopy_node.inputs[0].owner
    assert isinstance(subtensor_node.op, Subtensor)
    new_index = subtensor_node.inputs[1]
    assert isinstance(new_index, Constant)
    assert new_index.type.dtype == "uint8"

    # `Subtensor`, two indices, one slice, convert
    x = pt.matrix("x")
    indices = (pt.as_tensor_variable(np.array(1, np.int64)), slice(None, 10))
    z = x[indices]

    z_fn = pytensor.function([x], z, mode=mode)

    deepcopy_node = z_fn.maker.fgraph.outputs[0].owner
    subtensor_node = deepcopy_node.inputs[0].owner
    assert isinstance(subtensor_node.op, Subtensor)
    new_index = subtensor_node.inputs[1]
    assert isinstance(new_index, Constant)
    assert new_index.type.dtype == "uint8"

    # `AdvancedSubtensor`, two indices, one slice, convert
    x = pt.matrix("x")
    indices = (
        pt.as_tensor_variable(np.array([1], np.int64)),
        slice(None, 10),
    )
    z = x[indices]

    z_fn = pytensor.function([x], z, mode=mode)

    subtensor_node = z_fn.maker.fgraph.outputs[0].owner
    assert isinstance(subtensor_node.op, AdvancedSubtensor)
    new_index = subtensor_node.inputs[1]
    assert isinstance(new_index, Constant)
    assert new_index.type.dtype == "uint8"

    # `AdvancedSubtensor1`, convert
    x = pt.vector("x")
    idx = pt.as_tensor_variable(rng.integers(0, 10, size=10).astype(np.int64))
    z = x[idx]

    z_fn = pytensor.function([x], z, mode=mode)

    subtensor_node = z_fn.maker.fgraph.outputs[0].owner
    assert isinstance(subtensor_node.op, AdvancedSubtensor)
    new_index = subtensor_node.inputs[1]
    assert isinstance(new_index, Constant)
    assert new_index.type.dtype == "uint8"

    # AdvancedSubtensor, empty, convert
    x = pt.matrix("x")
    idx = pt.as_tensor_variable(1, dtype=np.int64)
    z = x[idx, []]

    z_fn = pytensor.function([x], z, mode=mode)

    subtensor_node = z_fn.maker.fgraph.outputs[0].owner
    assert isinstance(subtensor_node.op, AdvancedSubtensor)
    new_index = subtensor_node.inputs[1]
    assert isinstance(new_index, Constant)
    assert new_index.type.dtype == "uint8"

    # AdvancedSubtensor, bool, don't convert
    x = pt.matrix("x")
    idx = pt.as_tensor_variable(np.array([True]), dtype=bool)
    z = x[idx, []]

    z_fn = pytensor.function([x], z, mode=mode)

    subtensor_node = z_fn.maker.fgraph.outputs[0].owner
    assert isinstance(subtensor_node.op, AdvancedSubtensor)
    new_index = subtensor_node.inputs[1]
    assert isinstance(new_index, Constant)
    assert new_index.type.dtype == "bool"

    # `IncSubtensor`, convert
    x = pt.vector("x")
    y = pt.scalar("y")
    idx = pt.as_tensor_variable(1, dtype=np.int64)
    z = inc_subtensor(x[idx], y)

    z_fn = pytensor.function([x, y], z, mode=mode)

    subtensor_node = z_fn.maker.fgraph.outputs[0].owner
    assert isinstance(subtensor_node.op, IncSubtensor)
    new_index = subtensor_node.inputs[2]
    assert isinstance(new_index, Constant)
    assert new_index.type.dtype == "uint8"

    # `AdvancedIncSubtensor1`, convert
    x = pt.vector("x")
    y = pt.vector("y")
    idx = pt.as_tensor_variable(rng.integers(0, 10, size=10).astype(np.int64))
    z = advanced_inc_subtensor1(x, y, idx)

    z_fn = pytensor.function([x, y], z, mode=mode)

    subtensor_node = z_fn.maker.fgraph.outputs[0].owner
    assert isinstance(subtensor_node.op, AdvancedIncSubtensor)
    new_index = subtensor_node.inputs[2]
    assert isinstance(new_index, Constant)
    assert new_index.type.dtype == "uint8"

    # `AdvancedIncSubtensor1`, convert
    x = pt.vector("x")
    idx = pt.as_tensor_variable(rng.integers(0, 10, size=10).astype(np.int64))
    z = x[idx, None]

    z_fn = pytensor.function([x], z, mode=mode)

    subtensor_node = z_fn.maker.fgraph.outputs[0].owner
    assert isinstance(subtensor_node.op, AdvancedSubtensor)
    new_index = subtensor_node.inputs[1]
    assert isinstance(new_index, Constant)
    assert new_index.type.dtype == "uint8"


class TestBlockwiseIncSubtensor:
    @staticmethod
    def compile_fn_and_ref(*args, **kwargs):
        fn = pytensor.function(*args, **kwargs, mode="FAST_RUN")
        ref_fn = pytensor.function(
            *args, **kwargs, mode=Mode(linker="py", optimizer=None)
        )
        return fn, ref_fn

    @staticmethod
    def has_blockwise(fn):
        return any(
            isinstance(node.op, Blockwise) for node in fn.maker.fgraph.apply_nodes
        )

    @pytest.mark.parametrize(
        "core_y_implicitly_batched", (False, True), ids=["y_explicit", "y_implicit"]
    )
    @pytest.mark.parametrize("set_instead_of_inc", (True, False), ids=["set", "inc"])
    @pytest.mark.parametrize("basic_idx", (True, False), ids=["basic_idx", "adv_idx"])
    def test_idxs_not_vectorized(
        self, basic_idx, set_instead_of_inc, core_y_implicitly_batched
    ):
        rng = np.random.default_rng(
            [1764, set_instead_of_inc, core_y_implicitly_batched, basic_idx]
        )

        core_y_shape = () if core_y_implicitly_batched else (3,)
        core_x = tensor("x", shape=(6, 6))
        core_y = tensor("y", shape=core_y_shape, dtype=int)
        core_idxs = (-1, slice(None, 3)) if basic_idx else (-1, [0, 2, 4])
        if set_instead_of_inc:
            core_graph = set_subtensor(core_x[core_idxs], core_y)
        else:
            core_graph = inc_subtensor(core_x[core_idxs], core_y)
        assert isinstance(
            core_graph.owner.op, IncSubtensor if basic_idx else AdvancedIncSubtensor
        )

        # Only x is batched
        x = tensor("x", shape=(5, 2, 6, 6))
        y = tensor("y", shape=core_y_shape, dtype=int)
        out = vectorize_graph(core_graph, replace={core_x: x, core_y: y})
        fn, ref_fn = self.compile_fn_and_ref([x, y], out)
        assert self.has_blockwise(ref_fn)
        test_x = np.ones(x.type.shape, dtype=x.type.dtype)
        test_y = rng.integers(1, 10, size=y.type.shape, dtype=y.type.dtype)
        np.testing.assert_allclose(fn(test_x, test_y), ref_fn(test_x, test_y))

        # Only y is batched
        x = tensor("y", shape=(6, 6))
        y = tensor("y", shape=(2, *core_y_shape), dtype=int)
        out = vectorize_graph(core_graph, replace={core_x: x, core_y: y})
        fn, ref_fn = self.compile_fn_and_ref([x, y], out)
        assert self.has_blockwise(ref_fn)
        assert not self.has_blockwise(fn)
        test_x = np.ones(x.type.shape, dtype=x.type.dtype)
        test_y = rng.integers(1, 10, size=y.type.shape, dtype=y.type.dtype)
        np.testing.assert_allclose(fn(test_x, test_y), ref_fn(test_x, test_y))

        # Both x and y are batched, and do not need to be broadcasted
        x = tensor("y", shape=(2, 6, 6))
        y = tensor("y", shape=(2, *core_y_shape), dtype=int)
        out = vectorize_graph(core_graph, replace={core_x: x, core_y: y})
        fn, ref_fn = self.compile_fn_and_ref([x, y], out)
        assert self.has_blockwise(ref_fn)
        assert not self.has_blockwise(fn)
        test_x = np.ones(x.type.shape, dtype=x.type.dtype)
        test_y = rng.integers(1, 10, size=y.type.shape, dtype=y.type.dtype)
        np.testing.assert_allclose(fn(test_x, test_y), ref_fn(test_x, test_y))

        # Both x and y are batched, but must be broadcasted
        x = tensor("y", shape=(5, 1, 6, 6))
        y = tensor("y", shape=(1, 2, *core_y_shape), dtype=int)
        out = vectorize_graph(core_graph, replace={core_x: x, core_y: y})
        fn, ref_fn = self.compile_fn_and_ref([x, y], out)
        assert self.has_blockwise(ref_fn)
        assert not self.has_blockwise(fn)
        test_x = np.ones(x.type.shape, dtype=x.type.dtype)
        test_y = rng.integers(1, 10, size=y.type.shape, dtype=y.type.dtype)
        np.testing.assert_allclose(fn(test_x, test_y), ref_fn(test_x, test_y))

    @pytest.mark.parametrize("basic_idx", (True, False), ids=["basic_idx", "adv_idx"])
    @pytest.mark.parametrize(
        "batched_y", (False, True), ids=("unbatched_y", "batched_y")
    )
    @pytest.mark.parametrize(
        "batched_x", (False, True), ids=("unbatched_x", "batched_x")
    )
    def test_vectorized_idxs(
        self,
        basic_idx,
        batched_y,
        batched_x,
    ):
        rng = np.random.default_rng([1874, basic_idx, batched_y, batched_x])

        core_x = tensor("x", shape=(6, 6))
        core_y = tensor("y", shape=(), dtype=int)
        scalar_idx = scalar("scalar_idx", dtype="int64")
        vector_idx = vector("vector_idx", dtype="int64")
        core_idxs = (
            (slice(None, 3), scalar_idx) if basic_idx else (scalar_idx, vector_idx)
        )
        core_graph = inc_subtensor(core_x[core_idxs], core_y)
        assert isinstance(
            core_graph.owner.op, IncSubtensor if basic_idx else AdvancedIncSubtensor
        )

        # Indices don't broadcast with each other
        x = pt.tensor("x", shape=(4, 1, *core_x.type.shape)) if batched_x else core_x
        y = pt.tensor("y", shape=(2,), dtype=int) if batched_y else core_y
        out = vectorize_graph(
            core_graph,
            replace={
                scalar_idx: pt.constant([0, -1]),
                vector_idx: pt.constant([[0, 2, 4], [1, 3, 5]]),
                core_x: x,
                core_y: y,
            },
        )
        fn, ref_fn = self.compile_fn_and_ref([x, y], out)
        assert self.has_blockwise(ref_fn)
        assert not self.has_blockwise(fn)
        test_x = np.ones(x.type.shape, dtype=core_x.type.dtype)
        test_y = rng.integers(1, 10, size=y.type.shape)
        np.testing.assert_allclose(ref_fn(test_x, test_y), ref_fn(test_x, test_y))

        # Indices broadcast with each other
        x = core_x
        y = pt.tensor("y", shape=(2,), dtype=int) if batched_y else core_y
        out = vectorize_graph(
            core_graph,
            replace={
                scalar_idx: pt.constant([0, -1, 0, -1])[:, None],
                vector_idx: pt.constant([[0, 2, 4], [1, 3, 5]])[None, :],
                core_x: x,
                core_y: y,
            },
        )
        fn, ref_fn = self.compile_fn_and_ref([x, y], out)
        assert self.has_blockwise(ref_fn)
        assert not self.has_blockwise(fn)
        test_x = np.ones(core_x.type.shape, dtype=x.type.dtype)
        test_y = rng.integers(1, 10, size=y.type.shape)
        np.testing.assert_allclose(fn(test_x, test_y), ref_fn(test_x, test_y))

    @pytest.mark.parametrize(
        "basic_idx",
        [True, False],
        ids=["basic_idx", "adv_idx"],
    )
    @pytest.mark.parametrize(
        "vectorize_idx", (False, True), ids=lambda x: f"vectorize_idx={x}"
    )
    def test_non_consecutive_integer_indices(self, vectorize_idx, basic_idx):
        """Test numpy special behavior of transposing non-consecutive advanced indices to the front.

        Either in the original graph (id adv_idx) or in the induced graph after rewrite
        """

        core_a = pt.tensor("a", shape=(4, 3, 2))
        core_v = pt.tensor("v", dtype="float64", shape=(3,) if basic_idx else (2, 3))
        core_idx = pt.tensor("idx", dtype=int, shape=() if basic_idx else (2,))

        # The empty slice before core_idx, will lead to a transposition of the advanced view
        # once it is paired with a new arange slice on the batched dimensions.
        # That's why core_v is (2, 3), and not (3, 2), in the case of advanced indexing
        core_out = core_a[0, :, core_idx].set(core_v)

        vec_a = pt.tensor(shape=(2, 2, 4, 3, 2))
        vec_idx = pt.constant([0, -1]) if vectorize_idx else pt.constant(-1, dtype=int)
        vec_v = pt.constant([[0, 1, 2], [2, 1, 0]])
        if not basic_idx:
            vec_idx = pt.repeat(vec_idx[..., None], 2, axis=-1)
            vec_v = pt.repeat(vec_v[None], repeats=2, axis=0)

        vec_out = vectorize_graph(
            core_out,
            {core_a: vec_a, core_v: vec_v, core_idx: vec_idx},
        )

        fn, ref_fn = self.compile_fn_and_ref([vec_a], vec_out)
        assert self.has_blockwise(ref_fn)
        assert not self.has_blockwise(fn)
        test_vec_a = np.arange(np.prod(vec_a.type.shape), dtype=vec_a.dtype).reshape(
            vec_a.type.shape
        )
        np.testing.assert_allclose(fn(test_vec_a), ref_fn(test_vec_a))

    def test_stale_output_type(self):
        """The rewrite must not depend on the Blockwise output type, which can be
        stale after an upstream rewrite swaps an input for a more broadcastable one.

        Here the batched buffer dim becomes length 1; the (stale) Blockwise output
        type still claims it is non-broadcastable. The batch shape / broadcast
        decision is derived from the inputs, so the lift still succeeds.
        """
        core_x = tensor("core_x", shape=(6, 6))
        core_y = tensor("core_y", shape=(3,), dtype=int)
        core_graph = core_x[-1, :3].set(core_y)

        x = tensor("x", shape=(None, 6, 6))
        x_new = tensor("x_new", shape=(1, 6, 6))
        out = vectorize_graph(core_graph, replace={core_x: x})
        assert isinstance(out.owner.op, Blockwise)

        fgraph = FunctionGraph([x, core_y], [out], clone=True)
        [cloned_out] = fgraph.outputs
        cloned_x, cloned_y = fgraph.inputs
        node = cloned_out.owner

        # Forge a stale state: the batched buffer dim becomes length 1, but the
        # Blockwise output type still claims it is non-broadcastable.
        fgraph.replace(cloned_x, x_new, import_missing=True)
        assert not cloned_out.type.broadcastable[0]
        assert node.inputs[0].type.broadcastable[0]

        # Before the fix this raised an AssertionError (asserting against the
        # stale output type); now it succeeds and matches the untouched `out`.
        [new_out] = local_blockwise_inc_subtensor.transform(fgraph, node)

        rng = np.random.default_rng(2167)
        test_x = rng.normal(size=(1, 6, 6))
        test_y = rng.integers(1, 10, size=(3,))
        ref_mode = Mode(linker="py", optimizer=None)
        np.testing.assert_allclose(
            new_out.eval({x_new: test_x, cloned_y: test_y}, mode=ref_mode),
            out.eval({x: test_x, core_y: test_y}, mode=ref_mode),
        )


class TestIncSubtensorRemoveBroadcastableIndex:
    @pytest.mark.parametrize(
        "index, value_ndim, use_set", [(0, 2, False), (-1, 1, True)]
    )
    def test_singleton_integer_update(self, index, value_ndim, use_set):
        x = pt.tensor("x", shape=(2, 1, 4))
        y = pt.tensor("y", shape=(2,) * value_ndim)
        out = inc_subtensor(x[:, index, 1:3], y, set_instead_of_inc=use_set)
        expanded_y = y[:, None, :] if value_ndim == 2 else y
        expected = inc_subtensor(x[:, :, 1:3], expanded_y, set_instead_of_inc=use_set)
        result = utt.RewriteTester(
            [x, y],
            [out],
            include=None,
            custom_rewrite=local_inc_subtensor_remove_broadcastable_index,
        )
        result.assert_graph(expected)
        rng = np.random.default_rng(257)
        result.assert_eval(
            rng.normal(size=x.type.shape).astype(x.dtype),
            rng.normal(size=y.type.shape).astype(y.dtype),
        )

    def test_multiple_singleton_integer_updates(self):
        x = pt.tensor("x", shape=(1, 3, 1, 4))
        y = pt.vector("y", shape=(2,))
        out = x[0, 1, -1, 1:3].inc(y)
        result = utt.RewriteTester(
            [x, y],
            [out],
            include=None,
            custom_rewrite=local_inc_subtensor_remove_broadcastable_index,
        )
        result.assert_graph(x[:, 1, :, 1:3].inc(y))
        rng = np.random.default_rng(257)
        result.assert_eval(
            rng.normal(size=x.type.shape).astype(x.dtype),
            rng.normal(size=y.type.shape).astype(y.dtype),
        )

    @pytest.mark.parametrize("index", [1, pt.lscalar("index")])
    def test_singleton_update_keeps_unproven_index(self, index):
        x = pt.matrix("x", shape=(2, 1))
        y = pt.vector("y")
        out = x[:, index].inc(y)
        inputs = [x, y] if isinstance(index, int) else [x, y, index]
        result = utt.RewriteTester(
            inputs,
            [out],
            include=None,
            custom_rewrite=local_inc_subtensor_remove_broadcastable_index,
        )
        result.assert_graph(out)


class TestUselessSlice:
    def test_positive_step(self):
        # When steps are positive, default start and end are `0` and `len(dim)`
        x = tensor(shape=(3, 5, None, 9), dtype="float64")
        test_x = np.random.normal(size=(3, 5, 8, 9))

        y = x[0:3:1, 1:5:2, 0:7:1, 0:9:1]
        f = pytensor.function([x], y)

        # Get the DeepCopy input and assert that the Op is a DeepCopy
        deep_copy_node = f.maker.fgraph.outputs[0].owner
        assert isinstance(deep_copy_node.op, DeepCopyOp)

        rewritten_y = deep_copy_node.inputs[0]
        expected_y = x[None:None:None, 1:None:2, None:7:None]
        assert equal_computations([rewritten_y], [expected_y])

        np.testing.assert_allclose(
            f(test_x),
            # Use the unoptimized slice to make sure our rewrite logic is correct
            test_x[0:3:1, 1:5:2, 0:7:1, 0:9:1],
        )

    def test_negative_step(self):
        # When steps are negative, default start and end are `-1` and `-len(dim) - 1`
        x = tensor(shape=(3, 5, None, 9), dtype="float64")
        test_x = np.random.normal(size=(3, 5, 8, 9))

        y = x[-1:-4:-1, 0:5:-2, -1:-9:-1, 0:9:None]
        f = pytensor.function([x], y)

        # Get the DeepCopy input and assert that the Op is a DeepCopy
        deep_copy_node = f.maker.fgraph.outputs[0].owner
        assert isinstance(deep_copy_node.op, DeepCopyOp)

        rewritten_y = deep_copy_node.inputs[0]
        expected_y = x[None:None:-1, 0:5:-2, None:-9:-1]
        assert equal_computations([rewritten_y], [expected_y])

        np.testing.assert_allclose(
            f(test_x),
            test_x[-1:-4:-1, 0:5:-2, -1:-9:-1, 0:9:None],
        )

    def test_unknown_step(self):
        # If step isn't known, we can't canonicalize start and stop points
        step = pt.scalar("step", dtype=int)
        x = tensor(shape=(3, 5, None), dtype="float64")
        test_x = np.random.normal(size=(3, 5, 7))

        y = x[0:3:step, -1:-6:-step, ::]
        # Need this rewrite when `FAST_COMPILE` otherwise step = -1 * step instead of neg(step)
        mode = (
            get_default_mode().including("local_mul_specialize").excluding("scalarize")
        )
        f = pytensor.function([x, step], y, mode=mode)

        # Get the DeepCopy input and assert that the Op is a DeepCopy
        deep_copy_node = f.maker.fgraph.outputs[0].owner
        assert isinstance(deep_copy_node.op, DeepCopyOp)

        rewritten_y = deep_copy_node.inputs[0]
        expected_y = x[0:3:step, -1:-6:-step]
        assert equal_computations([rewritten_y], [expected_y])

        np.testing.assert_allclose(
            f(test_x, 1),
            test_x[0:3:1, -1:-6:-1, ::],
        )
        np.testing.assert_allclose(
            f(test_x, -2),
            test_x[0:3:-2, -1:-6:2, ::],
        )


class TestArangeRewrites:
    """Coverage for the arange-recognition rewrites in ``rewriting/subtensor.py``:
    ``local_adv_idx_to_slice`` and
    ``local_adv_idx_to_diagonal``.
    """

    rewrite_kw = dict(
        include=("canonicalize", "specialize"),
    )

    @pytest.mark.parametrize("offset", [0, 2])
    def test_constant_arange_step_one(self, offset):
        """``x[arange(d) + r]`` with constant ``d``, ``r`` rewrites to ``x[r:r+d]``."""
        x = pt.vector("x", shape=(10,))
        out = x[pt.constant(np.arange(4, dtype=np.int64) + offset)]
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        expected = x[offset : offset + 4] if offset else x[:4]
        utt.assert_equal_computations([rewritten], [expected])

    def test_constant_arange_positive_step(self):
        """Stepped constant arange ``[2, 4, 6, 8]`` rewrites to ``x[2::2]``."""
        x = pt.vector("x", shape=(10,))
        idx = pt.constant(np.array([2, 4, 6, 8], dtype=np.int64))
        rewritten = rewrite_graph(x[idx], **self.rewrite_kw)
        expected = x[2::2]
        utt.assert_equal_computations([rewritten], [expected])

    def test_constant_arange_negative_step(self):
        """Descending constant arange ``[5, 4, 3, 2, 1, 0]`` rewrites to ``x[5::-1]``.

        Exercises the ``step < 0`` branch in ``_arange_index_to_slice`` that
        rewrites a would-be-negative ``stop`` to ``None`` so the slice doesn't
        wrap.
        """
        x = pt.vector("x", shape=(10,))
        idx = pt.constant(np.array([5, 4, 3, 2, 1, 0], dtype=np.int64))
        rewritten = rewrite_graph(x[idx], **self.rewrite_kw)
        expected = x[5::-1]
        utt.assert_equal_computations([rewritten], [expected])

    def test_symbolic_arange_with_provably_non_negative_stop(self):
        """``x[arange(n)]`` with provably non-negative symbolic ``n`` rewrites to a slice."""
        x = pt.vector("x", shape=(10,))
        n = pt.scalar("n", dtype="uint32")
        out = x[pt.arange(n)]
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        expected = x[: pt.cast(n, "int64")]
        utt.assert_equal_computations([rewritten], [expected], strict_dtype=False)

    def test_uniformly_negative_constant_does_not_rewrite(self):
        """A constant arange whose first value is negative doesn't rewrite; numpy
        wraps negative advanced indices to the tail, but a forward slice can't.
        """
        x = pt.vector("x", shape=(10,))
        idx = pt.constant(np.array([-2, -1, 0], dtype=np.int64))
        out = x[idx]
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        utt.assert_equal_computations([rewritten], [out])

    @pytest.mark.parametrize("offset", [0, 2])
    def test_arange_to_slice_roundtrip(self, offset):
        """``x[k:]`` -> ``x[arange(n)+k]`` -> rewrite back -> ``x[k:]``."""
        x = pt.vector("x", shape=(10,))
        n = 10 - offset
        slice_form = x[offset:] if offset else x

        ar = pt.arange(n, dtype="int64")
        arange_form = x[ar + offset] if offset else x[ar]
        assert isinstance(arange_form.owner.op, AdvancedSubtensor)

        folded = rewrite_graph(
            arange_form,
            include=(),
            custom_rewrite=out2in(local_adv_idx_to_slice, local_useless_slice),
        )
        utt.assert_equal_computations([folded], [slice_form])

    def test_paired_arange_both_nonzero_offsets_does_not_rewrite(self):
        """``x[arange(d)+r, arange(d)+c]`` with both ``r`` and ``c`` non-zero
        is a sub-diagonal gather that ``diagonal()`` can't express.
        """
        x = pt.matrix("x", shape=(5, 5))
        d = pt.constant(np.int64(3))
        out = x[pt.arange(d) + 1, pt.arange(d) + 2]
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        utt.assert_equal_computations([rewritten], [out])

    def test_paired_arange_partial_coverage_does_not_rewrite(self):
        """``x[arange(2), arange(2)]`` on a (5, 5) matrix is a sub-diagonal gather, not a diagonal."""
        x = pt.matrix("x", shape=(5, 5))
        d = pt.constant(np.int64(2))
        out = x[pt.arange(d), pt.arange(d)]
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        utt.assert_equal_computations([rewritten], [out])

    def test_paired_constant_arange_zero_offset(self):
        """``x[[0,1,2], [0,1,2]]`` on (3, 3) rewrites to ``diagonal(x)``."""
        x = pt.matrix("x", shape=(3, 3))
        idx = pt.constant(np.arange(3, dtype=np.int64))
        out = x[idx, idx]
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        utt.assert_equal_computations([rewritten], [pt.diagonal(x)])


@pytest.mark.skipif(
    config.mode == "FAST_COMPILE", reason="Test requires specialization rewrites"
)
@pytest.mark.parametrize("exp_before_materialize", [True, False])
def test_cholesky_unconstrain_grad(exp_before_materialize):
    """Integration test: gradient of a Cholesky-based log-density.

    Builds a lower-triangular ``L`` from a packed vector via
    ``set_subtensor``, exponentiates the diagonal, and computes
    ``sum(log(diag(L))) + sum(L @ L.T)``.  The gradient produces nested
    inc/set chains at the diagonal indices and diag-of-scatter patterns;
    the subtensor rewrites should collapse redundant indexing ops.
    """
    n = 3

    packed = pt.vector("packed")
    if exp_before_materialize:
        # Same ``L`` two ways: exponentiate the diagonal in the packed vector
        # before scattering, or (else branch) scatter first and exponentiate the
        # matrix diagonal. Equivalent, but optimize to different graphs under BlasOpt.
        packed_diag_indices = pt.arange(n + 1).cumsum()[1:] - 1
        log_diag = packed[packed_diag_indices]
        packed_update = packed[packed_diag_indices].set(pt.exp(log_diag))
    else:
        packed_update = packed

    tril_r, tril_c = np.tril_indices(n)
    L = pt.zeros((n, n))
    L = pt.set_subtensor(L[tril_r, tril_c], packed_update)

    if not exp_before_materialize:
        diag_indices = np.diag_indices(n)
        log_diag = L[diag_indices]
        L = L[diag_indices].set(pt.exp(log_diag))

    Sigma = L @ L.T
    # log-det via diag(L), not diag(Sigma) — the actual Wishart pattern

    loss = pt.sum(pt.log(pt.diagonal(L))) + pt.sum(Sigma)
    grad = pt.grad(loss, packed)

    mode = get_default_mode().excluding("fuse_indexed_into_elemwise")
    f = function([packed], [loss, grad], mode=mode)

    idx_types = (
        Subtensor,
        AdvancedSubtensor,
        IncSubtensor,
        AdvancedIncSubtensor,
        ExtractDiag,
    )
    n_idx = sum(1 for n in f.maker.fgraph.toposort() if isinstance(n.op, idx_types))
    # Post-materialization, the log-det gradient is a diagonal matrix added to
    # ``L@L.T`` at the matrix level; BlasOpt's GemmOptimizer fuses ``add(dot, C)``
    # into one Gemm, materializing that diagonal as one extra set-subtensor (7 ops).
    # Pre-materialization keeps the term in the packed vector's index space, so
    # there's no matrix-level add to fuse (6 ops). Without Gemm (BlasOpt in the
    # linker's incompatible_rewrites, e.g. numba) the term never reaches the matrix
    # and both collapse to 6. All lowerings are correct.
    blas_rewrites_run = "BlasOpt" not in f.maker.mode.linker.incompatible_rewrites
    expected_n_idx = 7 if (blas_rewrites_run and not exp_before_materialize) else 6
    assert n_idx == expected_n_idx

    x = np.array([1.0, 0.5, 2.0, 0.3, 0.1, 1.5])
    # Expected values were computed once by running ``f(x)``.
    expected_loss = 93.04980520058317
    expected_grad = np.array(
        [20.12736312, 7.03656366, 111.67411129, 7.03656366, 14.9781122, 41.17107385]
    )
    loss_out, grad_out = f(x)
    np.testing.assert_allclose(loss_out, expected_loss)
    np.testing.assert_allclose(grad_out, expected_grad)


def test_local_convert_negative_indices():
    x = pt.tensor("x", shape=(None, 3, 1))

    # Dim length is unknown rewrite can't be applied
    rewritten_out = rewrite_graph(x[-2])
    assert equal_computations([rewritten_out], [x[-2]])

    # Rewrite applies
    rewritten_out = rewrite_graph(x[:, -2])
    assert equal_computations([rewritten_out], [x[:, 1]])

    # Rewrite doesn't apply because index is invalid
    # TODO: If Subtensor decides to raise on make_node, this test can be removed
    rewritten_out = rewrite_graph(x[:, :, -2])
    assert equal_computations([rewritten_out], [x[:, :, -2]])
