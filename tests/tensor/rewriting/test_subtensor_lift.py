import random

import numpy as np
import pytest

from pytensor import (
    Mode,
    config,
    function,
    grad,
    shared,
)
from pytensor import scalar as ps
from pytensor import tensor as pt
from pytensor.assumptions import assume
from pytensor.compile import get_default_mode, get_mode
from pytensor.compile.debug.debugmode import DebugMode
from pytensor.compile.ops import DeepCopyOp
from pytensor.graph import (
    Constant,
    FunctionGraph,
    Op,
    RewriteDatabaseQuery,
    rewrite_graph,
)
from pytensor.graph.basic import equal_computations
from pytensor.graph.rewriting.basic import check_stack_trace, out2in
from pytensor.graph.traversal import graph_inputs
from pytensor.printing import debugprint
from pytensor.tensor import (
    add,
    dvector,
    exp,
    iscalar,
    iscalars,
    lscalar,
    lscalars,
    matrix,
    specify_shape,
    tensor,
    tensor3,
    vector,
)
from pytensor.tensor.basic import (
    ExtractDiag,
    MakeVector,
    alloc_diag,
    concatenate,
    expand_dims,
    make_vector,
)
from pytensor.tensor.blas import Dot22, Gemv
from pytensor.tensor.blas.blas_c import CGemv
from pytensor.tensor.blockwise import Blockwise
from pytensor.tensor.elemwise import DimShuffle, Elemwise
from pytensor.tensor.math import Dot
from pytensor.tensor.math import sum as pt_sum
from pytensor.tensor.rewriting.subtensor import (
    local_adv_idx_to_diagonal,
)
from pytensor.tensor.rewriting.subtensor_lift import (
    _diag_indices,
    extract_diag_lift_pass,
    local_adv_inc_subtensor_of_inc_subtensor,
    local_advanced_subtensor_of_dot,
    local_subtensor_make_vector,
    local_subtensor_of_adv_subtensor,
    local_subtensor_of_batch_dims,
    local_subtensor_of_expand_dims,
    local_subtensor_shape_constant,
)
from pytensor.tensor.shape import Shape_i, SpecifyShape, _shape
from pytensor.tensor.special import softmax
from pytensor.tensor.subtensor import (
    AdvancedIncSubtensor,
    IncSubtensor,
    Subtensor,
)
from tests.unittest_tools import RewriteTester, assert_equal_computations


mode_opt = config.mode
if mode_opt == "FAST_COMPILE":
    mode_opt = "FAST_RUN"
mode_opt = get_mode(mode_opt)


NO_OPTIMIZATION_MODE = Mode(linker="py", optimizer=None)


def _has_pairwise_node(fgraph):
    return any(
        output.type.ndim >= 2 and output.type.shape[:2] == (None, None)
        for node in fgraph.apply_nodes
        for output in node.outputs
    )


class TestLocalSubtensorOfBatchDims:
    rewrite_kw = dict(
        include=("ShapeOpt", "canonicalize", "specialize"),
        clone=True,
    )

    def test_unary_multiple_clients(self):
        # as test0, but we reuse the output of the elemwise
        # So we should not lift the subtensor
        x = matrix("x")
        f = function([x], [exp(x)[0], exp(x)], mode=mode_opt)

        # Check stacktrace was copied over correctly after opt was applied
        assert check_stack_trace(f, ops_to_check=[Subtensor, Elemwise])

        prog = f.maker.fgraph.toposort()
        assert prog[0].op == exp
        assert isinstance(prog[1].op, Subtensor)  # first subtensor
        assert isinstance(prog[2].op, DeepCopyOp)
        assert len(prog) == 3

        x_test = [[0, 1], [2, 3]]
        res1, res2 = f(x_test)
        np.testing.assert_allclose(
            res1,
            np.exp(x_test)[0],
        )
        np.testing.assert_allclose(res2, np.exp(x_test))

    def test_multinary_multiple_clients(self):
        # test that we don't lift when we reuse the output of the
        # elemwise for other computation.
        x = matrix("x")
        y = vector("y")
        f = function([x, y], [exp(x + y)[0], exp(x + y) + x], mode=mode_opt)

        # Opt doesn't apply, so no need for check_stack_trace
        # assert check_stack_trace(f, ops_to_check=Subtensor)

        prog = f.maker.fgraph.toposort()
        assert isinstance(prog[0].op, DimShuffle)
        assert isinstance(prog[1].op.scalar_op, ps.Composite)  # Composite{add,exp}
        # first subtensor
        assert isinstance(prog[2].op, Subtensor)
        assert len(prog) == 3

        x_test = np.array([[0, 1], [2, 3]]).astype(x.dtype)
        y_test = np.array([4, 5]).astype(y.dtype)
        res1, res2 = f(x_test, y_test)
        np.testing.assert_allclose(
            res1,
            np.exp(x_test + y_test)[0],
        )
        np.testing.assert_allclose(
            res2,
            np.exp(x_test + y_test) + x_test,
        )

    @pytest.mark.parametrize(
        "original_fn, expected_fn",
        [
            # Unary integer indexing
            (lambda x, y: exp(x)[0], lambda x, y: exp(x[0])),
            # Unary integer with expand_dims
            (lambda x, y: exp(x[:, None])[0], lambda x, y: exp(x[0][None])),
            # Integer indexing on non-broadcastable dimension
            (lambda x, y: add(x, y)[0], lambda x, y: add(x[0], y[0])),
            # Slice indexing on non-broadcastable dimension
            (lambda x, y: add(x, y)[1:], lambda x, y: add(x[1:], y[1:])),
            # Integer indexing on broacastable dimension
            (lambda x, y: add(x[None], y[None])[0], lambda x, y: add(x, y)),
            (lambda x, y: add(x[None], y[None])[0, 1], lambda x, y: add(x[1], y[1])),
            (
                lambda x, y: add(x[None, :], y[:, None])[2],
                lambda x, y: add(x, y[2][None]),
            ),
            (
                lambda x, y: add(x[:, None], y[None, :])[:, 2],
                lambda x, y: add(x, y[2][None]),
            ),
            # Slice indexing on broadcastable dimension
            (
                lambda x, y: add(x[None], y[None])[1:],
                lambda x, y: pt.alloc(pt.add(x[None], y[None]), 0, *x.type.shape),
            ),
            (
                lambda x, y: add(x[None, :], y[:, None])[1:],
                lambda x, y: add(x[None, :], y[1:][:, None]),
            ),
        ],
    )
    def test_elemwise(self, original_fn, expected_fn):
        rng = np.random.default_rng(257)
        x = pt.matrix("x", shape=(5, 3))
        y = pt.matrix("y", shape=(5, 3))
        x_test = rng.normal(size=x.type.shape).astype(x.dtype)
        y_test = rng.normal(size=y.type.shape).astype(y.dtype)

        out = original_fn(x, y)
        expected_opt_out = expected_fn(x, y)
        opt_out = rewrite_graph(out)
        assert_equal_computations([opt_out], [expected_opt_out], strict_dtype=False)
        eval_kwargs = dict(mode=NO_OPTIMIZATION_MODE, on_unused_input="ignore")
        np.testing.assert_allclose(
            opt_out.eval({x: x_test, y: y_test}, **eval_kwargs),
            out.eval({x: x_test, y: y_test}, **eval_kwargs),
        )

    @pytest.mark.parametrize(
        "read",
        [lambda x: x[0], lambda x: x[[0, 1], [0, 1]]],
        ids=["subtensor", "advanced_subtensor"],
    )
    def test_multi_output_elemwise_keeps_its_outputs(self, read):
        scalar_input = ps.float64("scalar_input")
        multi_output_op = Elemwise(
            ps.Composite([scalar_input], [ps.exp(scalar_input), ps.log(scalar_input)])
        )
        x = pt.matrix("x", shape=(3, 3))
        first, second = multi_output_op(x)

        result = RewriteTester(
            [x],
            [read(first), second],
            include=("canonicalize", "stabilize", "specialize"),
        )

        result.assert_graph(read(first), second)

    def test_elemwise_multiple_clients(self):
        x = pt.matrix("x", shape=(5, 3))
        y = pt.matrix("y", shape=(5, 3))
        out1 = add(x, y)
        out2 = out1[0]

        # Rewrite should fail when another node uses out1 directly (in this case it's an extra output)
        fgraph = FunctionGraph([x, y], [out1, out2], clone=False)
        assert local_subtensor_of_batch_dims.transform(fgraph, out2.owner) is None

        # Otherwise it should work
        fgraph.remove_output(0)
        assert local_subtensor_of_batch_dims.transform(fgraph, out2.owner) is not None

    def test_elemwise_adv_index_provably_smaller(self):
        """An adv index provably smaller than the non-broadcast Elemwise inputs lifts through Elemwise."""
        x = pt.matrix("x", shape=(10, 5))
        y = pt.matrix("y", shape=(10, 5))
        idx = pt.constant(np.array([0, 2, 5]), dtype="int64")
        out = pt.add(x, y)[idx]
        rewritten = rewrite_graph(out)
        expected = pt.add(x[idx], y[idx])
        assert_equal_computations([rewritten], [expected])

    def test_elemwise_adv_index_not_provably_smaller_bails(self):
        """An adv index whose size cannot be bounded does not lift through Elemwise."""
        x = pt.matrix("x", shape=(10, 5))
        y = pt.matrix("y", shape=(10, 5))
        idx = pt.tensor("idx", shape=(None,), dtype="int64")
        out = pt.add(x, y)[idx]
        rewritten = rewrite_graph(out)
        assert equal_computations([rewritten], [out])

    def test_elemwise_adv_index_assumed_unique_lifts(self):
        """An unbounded adv index asserted unique_indices can never enlarge, so it lifts."""
        x = pt.matrix("x")
        y = pt.matrix("y")
        idx = pt.lvector("idx")
        idx_unique = assume(idx, unique_indices=True)
        out = (x + y)[idx_unique]
        result = RewriteTester(
            [x, y, idx],
            [out],
            include="canonicalize",
        )
        result.assert_graph(x[idx] + y[idx])

    def test_elemwise_jointly_unique_adv_indices_lift(self):
        """A group of adv indices that each repeat but pair up to distinct
        coordinates (tril_indices) can't select more elements than the indexed
        axes hold, so it lifts."""
        # Symbolic indices: the outputs of a single Nonzero.
        n = pt.scalar("n", dtype="int64")
        x = pt.matrix("x")
        rows, cols = pt.tril_indices(n)
        # ``local_add_canonizer`` simplifies the ``n - 0`` inside ``tril_indices``,
        # which then lets the duplicate ``arange`` merge -- noise for this test.
        result = RewriteTester(
            [n, x], [pt.exp(x)[rows, cols]], exclude=("local_add_canonizer",)
        )
        result.assert_graph(pt.exp(x[rows, cols]))
        result.assert_eval(3, np.arange(9.0).reshape(3, 3))

        # Constant indices, static array shape: proved through the exact size.
        x = pt.matrix("x", shape=(5, 5))
        rows, cols = (pt.constant(i) for i in np.tril_indices(5))
        result = RewriteTester([x], [pt.exp(x)[rows, cols]])
        result.assert_graph(pt.exp(x[rows, cols]))
        result.assert_eval(np.arange(25.0).reshape(5, 5))

        # Constant indices, unknown array shape: proved through joint uniqueness.
        x = pt.matrix("x")
        rows, cols = (pt.constant(i) for i in np.tril_indices(5))
        result = RewriteTester([x], [pt.exp(x)[rows, cols]])
        result.assert_graph(pt.exp(x[rows, cols]))
        result.assert_eval(np.arange(25.0).reshape(5, 5))

    def test_multi_output_elemwise(self):
        x, y = pt.vectors("x", "y")
        a, b = ps.float64("a"), ps.float64("b")
        op = Elemwise(ps.Composite([a, b], [a + b, a - b]))
        _, diff = op(x, y)
        RewriteTester(
            [x, y],
            [diff[1:]],
            include=None,
            custom_rewrite=local_subtensor_of_batch_dims,
        ).assert_graph(op(x[1:], y[1:])[1])
        # The other output is still needed in full, so lifting would recompute it
        summ, diff = op(x, y)
        out = [diff[1:], summ]
        RewriteTester(
            [x, y], out, include=None, custom_rewrite=local_subtensor_of_batch_dims
        ).assert_graph(*out)

    def test_blockwise(self):
        class CoreTestOp(Op):
            itypes = [dvector, dvector]
            otypes = [dvector]

            def perform(self, node, inputs, output_storage):
                output_storage[0][0] = np.convolve(*inputs, mode="valid")

        core_test_op = CoreTestOp()
        block_test_op = Blockwise(core_test_op, signature="(a),(b)->(c)")

        x = tensor3("x", shape=(7, 5, 11), dtype="float64")
        y = tensor("y", shape=(7, 33), dtype="float64")
        out = block_test_op(x, y[:, None, :])
        assert isinstance(out.owner.op, Blockwise)

        out_sliced = out[2:][:, 3:]
        rewritten_out_sliced = rewrite_graph(out_sliced)
        expected_out_sliced = block_test_op(x[2:, 3:], y[2:][:, None, :])
        assert equal_computations([rewritten_out_sliced], [expected_out_sliced])

        rng = np.random.default_rng(191)
        x_test = rng.normal(size=x.type.shape).astype(x.type.dtype)
        y_test = rng.normal(size=y.type.shape).astype(y.type.dtype)
        np.testing.assert_allclose(
            rewritten_out_sliced.eval(
                {x: x_test, y: y_test}, mode=NO_OPTIMIZATION_MODE
            ),
            out_sliced.eval({x: x_test, y: y_test}, mode=NO_OPTIMIZATION_MODE),
        )

        # Check slice on core dims
        out_sliced = out[2:][:, 0][:, 4:]
        rewritten_out_sliced = rewrite_graph(out_sliced)
        expected_out_sliced = block_test_op(x[2:, 0], y[2:])[:, 4:]
        assert equal_computations([rewritten_out_sliced], [expected_out_sliced])

    @pytest.mark.parametrize(
        "idx", [np.zeros(20, dtype="int64"), slice(0, 5)], ids=["advanced", "slice"]
    )
    def test_stale_elemwise_output_type(self, idx):
        """When every input is length 1 on an indexed dim but elem's output type
        stale-claims non-bcast, the lift still succeeds: the broadcast-back shape
        is derived from the inputs (which are never stale), not from elem.type."""
        x_input = pt.tensor("x_input", shape=(None, 3, 3), dtype="float64")
        x_new_input = pt.tensor("x_new", shape=(1, 3, 3), dtype="float64")
        x = pt.identity(x_input)
        out = x * x
        indexed = out[idx]
        fgraph = FunctionGraph([x_input, x_new_input], [indexed], clone=False)

        # Forge a stale state: inputs are broadcastable on dim 0, but elem
        # output type is NOT. This happens naturally when upstream rewrites
        # call fgraph.replace(x, x_new_input).
        fgraph.replace(x, x_new_input)

        # Confirm the state is genuinely stale: the Elemwise output type still
        # claims dim 0 is non-broadcastable, while its (replaced) inputs are now
        # length 1 there.
        elem = indexed.owner.inputs[0]
        assert not elem.type.broadcastable[0]
        assert all(inp.type.broadcastable[0] for inp in elem.owner.inputs)

        [new_out] = local_subtensor_of_batch_dims.transform(fgraph, indexed.owner)
        # The lifted graph must be type-compatible with the (stale) original.
        fgraph.replace(indexed, new_out)

        rewritten = rewrite_graph(new_out, **self.rewrite_kw)
        if isinstance(idx, slice):
            # slice(0, 5) on a length-1 dim stays length 1, so no Alloc is needed.
            expected = pt.sqr(x_new_input)
        else:
            expected = pt.alloc(pt.sqr(x_new_input), idx.shape[0], 3, 3)
        assert_equal_computations([rewritten], [expected], strict_dtype=False)

    def test_advanced_index_on_broadcast_dim_does_not_expand_inputs(self):
        """An advanced index on a dim that is length 1 in every input must not be
        applied to those inputs (it would expand them 1->K and duplicate the
        computation). They stay length 1 and the K-sized dim comes from one Alloc."""
        x = pt.tensor("x", shape=(1, 3), dtype="float64")
        y = pt.tensor("y", shape=(1, 3), dtype="float64")
        out = (x + y)[np.zeros(5, dtype="int64")]

        rewritten = rewrite_graph(out, **self.rewrite_kw)
        expected = pt.alloc(x + y, 5, 3)
        assert_equal_computations([rewritten], [expected], strict_dtype=False)

    def test_broadcast_dim_does_not_block_lift(self):
        """An advanced index on a broadcast dim (which needs an Alloc back) must
        not stop the lift: the shrinking index on the other, non-broadcast dim
        still pushes the Elemwise inside. Here ``exp`` runs on a single row
        instead of a million."""
        x = pt.matrix("x", shape=(1_000_000, 1))
        out = pt.exp(x)[0, np.array([0, 0, 0])]

        rewritten = rewrite_graph(out, **self.rewrite_kw)
        expected = pt.alloc(pt.exp(x[0]), 3)
        assert_equal_computations([rewritten], [expected], strict_dtype=False)


def test_local_subtensor_of_dot():
    m1 = matrix()
    m2 = matrix()
    d1 = np.arange(6).reshape((3, 2)).astype(config.floatX)
    d2 = np.arange(8).reshape((2, 4)).astype(config.floatX) + 10
    mode = get_default_mode().including("local_subtensor_of_dot")

    def test_equality(a, b):
        return a.shape == b.shape and np.allclose(a, b)

    # [cst]
    f = function([m1, m2], pt.dot(m1, m2)[1], mode=mode)
    topo = f.maker.fgraph.toposort()
    assert test_equality(f(d1, d2), np.dot(d1, d2)[1])
    # DimShuffle happen in FAST_COMPILE
    assert isinstance(topo[-1].op, CGemv | Gemv | DimShuffle)

    # slice
    f = function([m1, m2], pt.dot(m1, m2)[1:2], mode=mode)
    topo = f.maker.fgraph.toposort()
    assert test_equality(f(d1, d2), np.dot(d1, d2)[1:2])
    assert isinstance(topo[-1].op, Dot | Dot22)

    m1 = tensor3()
    m2 = tensor3()
    idx = iscalar()
    d1 = np.arange(30).reshape(2, 5, 3).astype(config.floatX)
    d2 = np.arange(72).reshape(4, 3, 6).astype(config.floatX) + 100

    f = function([m1, m2, idx], pt.dot(m1, m2)[idx, 1:4, :, idx:], mode=mode)
    assert test_equality(f(d1, d2, 1), np.dot(d1, d2)[1, 1:4, :, 1:])
    # if we return the gradients. We need to use same mode as before.
    assert check_stack_trace(f, ops_to_check="last")

    f = function([m1, m2, idx], pt.dot(m1, m2)[1:4, :, idx:, idx], mode=mode)
    assert test_equality(f(d1, d2, 1), np.dot(d1, d2)[1:4, :, 1:, 1])

    # Now test that the stack trace is copied over properly,
    # if we return the gradients. We need to use same mode as before.
    assert check_stack_trace(f, ops_to_check="last")


@pytest.mark.parametrize(
    "original_fn, expected_fn",
    [
        # Indexing before axis of reduction
        (lambda x: pt_sum(x, axis=2)[0], lambda x: pt_sum(x[0], axis=1)),
        (lambda x: pt_sum(x, axis=2)[0, 1], lambda x: pt_sum(x[0, 1], axis=None)),
        (lambda x: pt_sum(x, axis=2)[1:], lambda x: pt_sum(x[1:], axis=2)),
        # Indexing "at" axis of reduction
        (lambda x: pt_sum(x, axis=0)[2], lambda x: pt_sum(x[:, 2], axis=0)),
        (lambda x: pt_sum(x, axis=0)[:-2], lambda x: pt_sum(x[:, :-2], axis=0)),
        # Index after axis of reduction
        (lambda x: pt_sum(x, axis=0)[:, 1:], lambda x: pt_sum(x[:, :, 1:], axis=0)),
        # Index before and after axis reduction
        (lambda x: pt_sum(x, axis=1)[-2, 1:], lambda x: pt_sum(x[-2, :, 1:], axis=0)),
        (lambda x: pt_sum(x, axis=1)[1:, -2], lambda x: pt_sum(x[1:, :, -2], axis=1)),
    ],
)
def test_local_subtensor_of_reduce(original_fn, expected_fn):
    rng = np.random.default_rng(245)
    x = pt.tensor("x", shape=(5, 3, 2))
    x_test = rng.normal(size=x.type.shape).astype(x.dtype)

    out = original_fn(x)
    expected_opt_out = expected_fn(x)
    opt_out = rewrite_graph(out, exclude=("local_convert_negative_indices",))
    assert equal_computations([opt_out], [expected_opt_out]), debugprint(
        [expected_opt_out, opt_out], print_type=True
    )
    np.testing.assert_allclose(
        opt_out.eval({x: x_test}, mode=NO_OPTIMIZATION_MODE),
        out.eval({x: x_test}, mode=NO_OPTIMIZATION_MODE),
    )


@pytest.mark.parametrize(
    "original_fn, expected_fn",
    [
        # Lift single index that does not ovelap with axis of softmax
        (lambda x: softmax(x, axis=1)[0], lambda x: softmax(x[0], axis=0)),
        (lambda x: softmax(x, axis=1)[1:], lambda x: softmax(x[1:], axis=1)),
        (lambda x: softmax(x, axis=0)[:, 0], lambda x: softmax(x[:, 0], axis=0)),
        (lambda x: softmax(x, axis=0)[:, 1:], lambda x: softmax(x[:, 1:], axis=0)),
        # Do nothing to single index over axis of softmax
        (lambda x: softmax(x, axis=0)[0], lambda x: softmax(x, axis=0)[0]),
        (lambda x: softmax(x, axis=1)[:, 1:], lambda x: softmax(x, axis=1)[:, 1:]),
        # Split indexing on axis of softmax
        (lambda x: softmax(x, axis=0)[1:, 0], lambda x: softmax(x[:, 0], axis=0)[1:]),
        (lambda x: softmax(x, axis=1)[1:, 0], lambda x: softmax(x[1:], axis=1)[:, 0]),
        (
            lambda x: softmax(x, axis=0)[0, :2:2],
            lambda x: softmax(x[:, :2:2], axis=0)[0],
        ),
        (lambda x: softmax(x, axis=1)[0, :2:2], lambda x: softmax(x[0], axis=0)[:2:2]),
    ],
)
def test_local_subtensor_of_softmax(original_fn, expected_fn):
    rng = np.random.default_rng(230)
    x = pt.matrix("x", shape=(5, 3))
    x_test = rng.normal(size=x.type.shape).astype(x.dtype)

    out = original_fn(x)
    expected_opt_out = expected_fn(x)
    opt_out = rewrite_graph(out)
    assert equal_computations([opt_out], [expected_opt_out]), debugprint(
        [expected_opt_out, opt_out], print_type=True
    )
    np.testing.assert_allclose(
        opt_out.eval({x: x_test}, mode=NO_OPTIMIZATION_MODE),
        out.eval({x: x_test}, mode=NO_OPTIMIZATION_MODE),
    )


@pytest.mark.parametrize(
    "original_fn, expected_fn",
    [
        # Integer indexing
        (lambda x: expand_dims(x, axis=0)[0], lambda x: x),
        (
            lambda x: expand_dims(x, axis=1)[0],
            lambda x: expand_dims(x[0], axis=0),
        ),
        (
            lambda x: expand_dims(x, axis=(1, 3))[0],
            lambda x: expand_dims(x[0], axis=(0, 2)),
        ),
        # Slice indexing
        (
            lambda x: expand_dims(x, axis=1)[1:],
            lambda x: expand_dims(x[1:], axis=1),
        ),
        (
            lambda x: expand_dims(x, axis=(1, 3))[1:],
            lambda x: expand_dims(x[1:], axis=(1, 3)),
        ),
        # Not supported, slice indexing on expanded dimension
        (
            lambda x: expand_dims(x, axis=0)[1:],
            lambda x: expand_dims(x, axis=0)[1:],
        ),
        # Mixed indexing
        (
            lambda x: expand_dims(x, axis=1)[0, :, 1:],
            lambda x: expand_dims(x[0, 1:], axis=0),
        ),
        (
            lambda x: expand_dims(x, axis=1)[1:, :, 0],
            lambda x: expand_dims(x[1:, 0], axis=1),
        ),
        (
            lambda x: expand_dims(x, axis=(1, 2))[1:, :, 0],
            lambda x: expand_dims(x[1:], axis=1),
        ),
    ],
)
def test_local_subtensor_of_expand_dims(original_fn, expected_fn):
    rng = np.random.default_rng(232)
    x = tensor("x", shape=(5, 3))
    x_test = rng.normal(size=x.type.shape).astype(x.dtype)

    out = original_fn(x)
    expected_opt_out = expected_fn(x)
    opt_out = rewrite_graph(out)
    assert equal_computations([opt_out], [expected_opt_out]), debugprint(
        [opt_out, expected_opt_out], print_type=True
    )
    np.testing.assert_allclose(
        opt_out.eval({x: x_test}, mode=NO_OPTIMIZATION_MODE),
        out.eval({x: x_test}, mode=NO_OPTIMIZATION_MODE),
    )


def test_local_subtensor_of_expand_dims_stale_output_type():
    """The re-expansion axes must be derived from the indices, not from the
    Subtensor's (possibly stale) output broadcastable pattern.

    When an upstream rewrite turns an indexed dim from non-broadcastable to
    length 1, the cached Subtensor output type still claims non-broadcastable.
    Comparing the freshly indexed result against that stale type would misplace
    the expand_dims and yield a mis-shaped (here: wrong-ndim) graph.
    """
    x = pt.tensor("x", shape=(None, None, None), dtype="float64")
    x_new = pt.tensor("x_new", shape=(None, 1, None), dtype="float64")
    out = expand_dims(x, 3)[7]

    fgraph = FunctionGraph([x], [out], clone=True)
    [cloned_out] = fgraph.outputs
    [cloned_x] = fgraph.inputs
    node = cloned_out.owner

    # Forge a stale state: dim 1 becomes length 1, but the Subtensor's cached
    # output type still claims dim 1 is non-broadcastable.
    fgraph.replace(cloned_x, x_new, import_missing=True)
    assert not cloned_out.type.broadcastable[1]
    assert node.inputs[0].owner.inputs[0].type.broadcastable[1]

    [new_out] = local_subtensor_of_expand_dims.transform(fgraph, node)
    # `new_out` (on x_new) must match the untouched `out` (on x) for the same data,
    # in particular keep the same ndim (the bug produced ndim 4).
    assert new_out.type.ndim == out.type.ndim
    x_test = np.random.default_rng(232).normal(size=(10, 1, 3))
    np.testing.assert_allclose(
        new_out.eval({x_new: x_test}, mode=NO_OPTIMIZATION_MODE),
        out.eval({x: x_test}, mode=NO_OPTIMIZATION_MODE),
    )


@pytest.mark.parametrize(
    "original_fn, expected_fn",
    [
        (lambda x: x.transpose(2, 1, 0)[0], lambda x: x[:, :, 0].transpose(1, 0)),
        (lambda x: x.transpose(2, 1, 0)[:, :, 1:], lambda x: x[1:].transpose(2, 1, 0)),
        (
            lambda x: x.transpose(2, 1, 0)[0, :1, 1:],
            lambda x: x[1:, :1, 0].transpose(1, 0),
        ),
        (lambda x: x.transpose(2, 1, 0)[0, :1, 1], lambda x: x[1, :1, 0]),
    ],
)
def test_local_subtensor_of_transpose(original_fn, expected_fn):
    rng = np.random.default_rng(232)
    x = tensor("x", shape=(7, 5, 3))
    x_test = rng.normal(size=x.type.shape).astype(x.dtype)

    out = original_fn(x)
    expected_opt_out = expected_fn(x)
    opt_out = rewrite_graph(out)
    assert equal_computations([opt_out], [expected_opt_out]), debugprint(
        [expected_opt_out, opt_out], print_type=True
    )
    np.testing.assert_allclose(
        opt_out.eval({x: x_test}, mode=NO_OPTIMIZATION_MODE),
        out.eval({x: x_test}, mode=NO_OPTIMIZATION_MODE),
    )


class TestSubtensorOfAlloc:
    """Coverage for ``local_subtensor_of_alloc`` — basic and advanced indexing."""

    rewrite_kw = dict(
        include=("ShapeOpt", "canonicalize", "specialize"),
        clone=True,
    )

    def test_basic_subtensor(self):
        for s in [(3, 5), (4, 6), (3, 8), (4, 7), (1, 5), (5, 1)]:
            x = tensor(
                dtype=config.floatX,
                shape=(1 if s[0] == 1 else None, 1 if s[1] == 1 else None),
            )

            xval = np.zeros(s, dtype=config.floatX)
            yval = np.arange(s[1], dtype=config.floatX)

            for y in [shared(yval), pt.constant([1.0])]:
                yx = pt.alloc(y, x.shape[0], x.shape[1])

                slicess: list = []
                if s[0] != 1:
                    slicess.append((2, slice(None)))
                if s[1] != 1:
                    slicess.append((slice(None), 3))
                slicess += [
                    (slice(None), slice(3, None)),
                    (slice(3, None),),
                    (slice(3, None), slice(3, None)),
                    (slice(1, 3), slice(None, -1)),
                    (slice(None, None, 2)),
                    (slice(1, None, 2)),
                ]
                for slices in slicess:
                    z = yx.__getitem__(slices)
                    f = function([x], z)
                    if config.mode != "FAST_COMPILE":
                        assert not isinstance(
                            f.maker.fgraph.toposort()[-1].op, Subtensor
                        )
                    val = f(xval)
                    assert xval.__getitem__(slices).shape == val.shape

    @pytest.mark.parametrize("idx_ndim", (0, 1, 2))
    def test_adv_int_indexing(self, idx_ndim):
        v = pt.vector("v", shape=(7,))
        # ``n`` is uint so the slice rewrite can prove non-negativity for the
        # ``arange(n) -> slice(0, n)`` round-trip; ``uint32`` (not ``uint64``)
        # because ``ShapeFeature`` rejects ``uint64`` shape dims.
        n = pt.scalar("n", dtype="uint32")
        idx = pt.tensor("idx", shape=(None,) * idx_ndim, dtype="int64")

        # On broadcasted axis idx is a no-op, only contributes shape
        out = pt.alloc(v, 5, 5, 7)[idx]
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        match idx_ndim:
            case 0:
                expected = pt.alloc(v, 5, 7)
            case 1:
                expected = pt.alloc(v, Shape_i(0)(idx), 5, 7)
            case 2:
                expected = pt.alloc(v, Shape_i(0)(idx), Shape_i(1)(idx), 5, 7)
        assert_equal_computations([rewritten], [expected], strict_dtype=False)

        # On real axis it could cause more work
        out = pt.alloc(v, 5, 5, 7)[..., idx]
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        match idx_ndim:
            case 0:
                expected = pt.alloc(v[idx], 5, 5)
            case 1 | 2:
                expected = out
        assert_equal_computations([rewritten], [expected], strict_dtype=False)

        if idx_ndim == 0:
            return

        # But if we know it's less work, we're back on game
        core_shape = (2,) * idx_ndim
        out = pt.alloc(v, 5, 5, 7)[..., pt.specify_shape(idx, core_shape)]
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        expected = pt.alloc(v[pt.specify_shape(idx, core_shape)], 5, 5, *core_shape)
        assert_equal_computations([rewritten], [expected], strict_dtype=False)

        cast_n = n.astype("int64")
        match idx_ndim:
            case 1:
                arange_idx = pt.arange(n)
                # The lift's inner slice uses ``cast_n`` directly (slice clips
                # at runtime), but the outer Alloc dim uses
                # ``minimum(cast_n, dim_length)`` since arange-to-slice clamps
                # against ``v.shape[0]`` to keep the gather in bounds.
                expected_v_indexed = v[:cast_n]
                index_shape = (pt.minimum(cast_n, v.type.shape[0]),)
            case 2:
                arange_idx = pt.arange(n).reshape((2, -1))
                # The reshape-of-arange index isn't recognized by
                # ``arange-to-slice``, so the lifted gather keeps its
                # ``AdvancedSubtensor`` form. The outer Alloc shape uses
                # ``cast_n // 2`` because ``arange`` casts the uint stop.
                expected_v_indexed = v[arange_idx]
                index_shape = (2, cast_n // 2)
        out = pt.alloc(v, 5, 5, 7)[..., arange_idx]
        expected = pt.alloc(expected_v_indexed, 5, 5, *index_shape)
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        assert_equal_computations([rewritten], [expected], strict_dtype=False)

    def test_multiple_adv_int_indexing(self):
        # Index on kept dims
        val = pt.matrix("val", shape=(5, 7))
        idx_a = pt.constant(np.array([0, 2], dtype=np.int64))
        idx_b = pt.constant(np.array([1, 1], dtype=np.int64))

        out = pt.alloc(val, 3, 4, 5, 7)[idx_a, idx_b, :, :]
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        expected = pt.alloc(val, 2, 5, 7)
        assert_equal_computations([rewritten], [expected], strict_dtype=False)

        out = pt.alloc(val, 3, 4, 5, 7)[:, idx_a, idx_b, :]
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        expected = pt.alloc(val[idx_b], 3, 2, 7)
        assert_equal_computations([rewritten], [expected], strict_dtype=False)

        out = pt.alloc(val, 3, 4, 5, 7)[:, :, idx_a, idx_b]
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        expected = pt.alloc(val[idx_a, idx_b], 3, 4, 2)
        assert_equal_computations([rewritten], [expected], strict_dtype=False)

        # Non-consecutive advanced indices make everything harder, we don't try
        out = pt.alloc(val, 3, 4, 5, 7)[:, idx_a, :, idx_b]
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        expected = out
        assert_equal_computations([rewritten], [expected], strict_dtype=False)

    def test_index_on_broadcast_val_dim(self):
        v = pt.tensor("v", shape=(7, 1))

        out = pt.alloc(v, 7, 5)[:3, :2]
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        expected = pt.alloc(v[:3], 3, 2)
        assert_equal_computations([rewritten], [expected], strict_dtype=False)

        out = pt.alloc(v, 7, 5)[:3, 2]
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        expected = v[:3].squeeze(axis=1)
        assert_equal_computations([rewritten], [expected], strict_dtype=False)

        idx_a = pt.constant(np.array([0, 2], dtype=np.int64))
        idx_b = pt.constant(np.array([0, 3], dtype=np.int64))

        out = pt.alloc(v, 7, 5)[idx_a, idx_b]
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        rng = np.random.default_rng(0)
        v_test = rng.normal(size=(7, 1))
        np.testing.assert_allclose(
            rewritten.eval({v: v_test}, mode=NO_OPTIMIZATION_MODE),
            np.broadcast_to(v_test, (7, 5))[[0, 2], [0, 3]],
        )

        out = pt.alloc(v, 7, 5)[:3, idx_b]
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        expected = pt.alloc(v[:3], 3, 2)
        assert_equal_computations([rewritten], [expected], strict_dtype=False)

    def test_boolean_idx_bails(self):
        """A boolean mask on a non-broadcast val dim does not lift through Alloc."""
        val = pt.vector("val", shape=(7,))
        mask = pt.tensor("mask", shape=(None,), dtype="bool")

        out = pt.alloc(val, 5, 7)[:, mask]
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        assert_equal_computations([rewritten], [out], strict_dtype=False)

    def test_const_idx_with_duplicates_bails(self):
        """A constant integer index larger than the val dim does not lift through Alloc."""
        val = pt.vector("val", shape=(3,))
        idx = pt.constant(np.array([0, 0, 0, 0, 0], dtype=np.int64))

        out = pt.alloc(val, 5, 3)[:, idx]
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        assert_equal_computations([rewritten], [out], strict_dtype=False)

    def test_jointly_unique_adv_indices_lift(self):
        """Indices that each repeat but pair up to distinct coordinates
        (tril_indices) don't enlarge val, so the read lifts through Alloc."""
        val = pt.matrix("val", shape=(5, 5))
        rows, cols = (pt.constant(i) for i in np.tril_indices(5))

        result = RewriteTester(
            [val],
            [pt.alloc(val, 5, 5)[rows, cols]],
            include=("ShapeOpt", "canonicalize", "specialize"),
            exclude=("local_replace_AdvancedSubtensor",),
        )
        result.assert_graph(val[rows, cols], strict_dtype=False)
        result.assert_eval(np.arange(25.0).reshape(5, 5))

    def test_negative_step_idx_to_slice(self):
        """Negative-step constant arange ``[7, 5, 3, 1]`` rewrites to ``x[7::-2]``."""
        x = pt.vector("x", shape=(10,))
        rng = np.random.default_rng(0)
        x_test = rng.normal(size=10)

        out = x[pt.constant(np.array([7, 5, 3, 1], dtype=np.int64))]
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        np.testing.assert_allclose(
            rewritten.eval({x: x_test}, mode=NO_OPTIMIZATION_MODE),
            x_test[7::-2],
        )

    def test_mixed_slice_and_adv_index(self):
        """A mix of slice and adv index across alloc dims lifts each to its own dim."""
        val = pt.matrix("val", shape=(4, 6))
        idx = pt.constant(np.array([0, 1, 3], dtype=np.int64))

        out = pt.alloc(val, 3, 4, 6)[:2, idx]
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        expected = pt.alloc(val[idx], 2, 3, 6)
        assert_equal_computations([rewritten], [expected], strict_dtype=False)


class TestLocalSubtensorSpecifyShapeLift:
    @pytest.mark.parametrize(
        "x, s, idx, x_val, s_val",
        [
            (
                vector(),
                (iscalar(),),
                (1,),
                np.array([1, 2], dtype=config.floatX),
                np.array([2], dtype=np.int64),
            ),
            (
                matrix(),
                (iscalar(), iscalar()),
                (1,),
                np.array([[1, 2], [3, 4]], dtype=config.floatX),
                np.array([2, 2], dtype=np.int64),
            ),
            (
                matrix(),
                (iscalar(), iscalar()),
                (0,),
                np.array([[1, 2, 3], [4, 5, 6]], dtype=config.floatX),
                np.array([2, 3], dtype=np.int64),
            ),
            (
                matrix(),
                (iscalar(), iscalar()),
                (1, 1),
                np.array([[1, 2, 3], [4, 5, 6]], dtype=config.floatX),
                np.array([2, 3], dtype=np.int64),
            ),
            (
                tensor3(),
                (iscalar(), iscalar(), iscalar()),
                (-1,),
                np.arange(2 * 3 * 5, dtype=config.floatX).reshape((2, 3, 5)),
                np.array([2, 3, 5], dtype=np.int64),
            ),
            (
                tensor3(),
                (iscalar(), iscalar(), iscalar()),
                (-1, 0),
                np.arange(2 * 3 * 5, dtype=config.floatX).reshape((2, 3, 5)),
                np.array([2, 3, 5], dtype=np.int64),
            ),
        ],
    )
    def test_local_subtensor_SpecifyShape_lift(self, x, s, idx, x_val, s_val):
        y = specify_shape(x, s)[idx]
        assert isinstance(y.owner.inputs[0].owner.op, SpecifyShape)

        rewrites = RewriteDatabaseQuery(include=[None])
        no_rewrites_mode = Mode(optimizer=rewrites)

        y_val_fn = function([x, *s], y, on_unused_input="ignore", mode=no_rewrites_mode)
        y_val = y_val_fn(*([x_val, *s_val]))

        # This optimization should appear in the canonicalizations
        y_opt = rewrite_graph(y, clone=False)

        if y.ndim == 0:
            # SpecifyShape should be removed altogether
            assert isinstance(y_opt.owner.op, Subtensor)
            assert y_opt.owner.inputs[0] is x
        else:
            assert isinstance(y_opt.owner.op, SpecifyShape)

        y_opt_fn = function([x, *s], y_opt, on_unused_input="ignore")
        y_opt_val = y_opt_fn(*([x_val, *s_val]))

        assert np.allclose(y_val, y_opt_val)

    @pytest.mark.parametrize(
        "x, s, idx",
        [
            (
                matrix(),
                (iscalar(), iscalar()),
                (slice(1, None),),
            ),
            (
                matrix(),
                (iscalar(), iscalar()),
                (slice(iscalar(), iscalar(), iscalar()),),
            ),
            (
                matrix(),
                (iscalar(), iscalar()),
                (1, 0),
            ),
        ],
    )
    def test_local_subtensor_SpecifyShape_lift_fail(self, x, s, idx):
        y = specify_shape(x, s)[idx]

        # This optimization should appear in the canonicalizations
        y_opt = rewrite_graph(y, clone=False)

        assert not isinstance(y_opt.owner.op, SpecifyShape)


class TestLocalSubtensorMakeVector:
    mode = get_mode("FAST_RUN").including("local_subtensor_make_vector")

    def test_scalar_idx(self):
        x, y, z = lscalars("xyz")
        v = make_vector(x, y, z)
        f = function([x, y, z], v[0], mode=self.mode)

        prog = f.maker.fgraph.toposort()
        assert len(prog) == 1
        assert isinstance(prog[0].op, DeepCopyOp)
        assert f(0, 1, 2) == 0

    def test_idx_symbolic(self):
        x, y, z = iscalars("xyz")
        v = MakeVector("int32")(x, y, z)
        idx = pt.as_tensor([0], dtype=np.int64)
        f = function([x, y, z], v[idx], mode=self.mode)

        opt_fgraph = f.maker.fgraph
        assert opt_fgraph.outputs[0].dtype == "int32"
        assert_equal_computations(
            [opt_fgraph.outputs[0].owner.inputs[0]], [expand_dims(x, 0)]
        )
        assert f(0, 1, 2) == np.array([0], dtype=np.int32)

    def test_slice_idx_start(self):
        x, y, z = iscalars("xyz")
        v = MakeVector("int32")(x, y, z)
        f = function([x, y, z], v[1:], mode=self.mode, on_unused_input="ignore")

        opt_fgraph = f.maker.fgraph
        assert opt_fgraph.outputs[0].dtype == "int32"
        assert isinstance(opt_fgraph.outputs[0].owner.op, MakeVector)
        assert len(opt_fgraph.outputs[0].owner.inputs) == 2
        r = f(0, 1, 2)
        assert r[0] == 1 and r[1] == 2

    def test_slice_idx_stop(self):
        x, y, z = lscalars("xyz")
        v = make_vector(x, y, z)
        f = function([x, y, z], v[:2], mode=self.mode)

        prog = f.maker.fgraph.toposort()
        assert len(prog) == 1
        assert isinstance(prog[0].op, MakeVector)
        assert len(prog[0].inputs) == 2
        r = f(0, 1, 2)
        assert r[0] == 0 and r[1] == 1

    def test_slice_idx_step(self):
        x, y, z = lscalars("xyz")
        v = make_vector(x, y, z)
        f = function([x, y, z], v[::2], mode=self.mode)

        prog = f.maker.fgraph.toposort()
        assert len(prog) == 1
        assert isinstance(prog[0].op, MakeVector)
        assert len(prog[0].inputs) == 2
        r = f(0, 1, 2)
        assert r[0] == 0 and r[1] == 2

    def test_AdvancedSubtensor_idx(self):
        x, y, z = lscalars("xyz")
        v = make_vector(x, y, z)
        f = function([x, y, z], v[[0, 2]], mode=self.mode)

        prog = f.maker.fgraph.toposort()
        assert len(prog) == 1
        assert isinstance(prog[0].op, MakeVector)
        assert len(prog[0].inputs) == 2
        r = f(0, 1, 2)
        assert r[0] == 0 and r[1] == 2

    @pytest.mark.parametrize(
        "mask", [[True, True, True], [True, False, True], [False, True, False]]
    )
    def test_AdvancedSubtensor_boolean_mask_idx(self, mask):
        """A boolean mask selects the entries it is True at, not the positions
        ``int(True)``/``int(False)`` would name, so it is left alone here and
        handed to `bool_idx_to_nonzero` instead."""
        x, y, z = lscalars("xyz")
        v = make_vector(x, y, z)
        out = v[np.array(mask)]

        result = RewriteTester(
            [x, y, z], [out], include=None, custom_rewrite=local_subtensor_make_vector
        )
        result.assert_graph(out)
        result.assert_eval(0, 1, 2)

    def test_MakeVector_idx(self):
        x, y, z, q = lscalars("xyzq")
        v = make_vector(x, y, z)
        q = make_vector(0, 2)
        f = function([x, y, z], v[q], mode=self.mode)

        prog = f.maker.fgraph.toposort()
        assert len(prog) == 1
        assert isinstance(prog[0].op, MakeVector)
        assert len(prog[0].inputs) == 2
        r = f(0, 1, 2)
        assert r[0] == 0 and r[1] == 2

    def test_stack_trace(self):
        x, y, z = lscalars("xyz")
        v = make_vector(x, y, z)

        mode = get_default_mode().including("local_subtensor_make_vector")

        # list of subtensor cases, where local_subtensor_make_vector
        # inserts a new MakeVector node
        v_subtensors = [v[:2], v[::2], v[[0, 2]]]

        for v_subtensor in v_subtensors:
            f = function([x, y, z], v_subtensor, mode=mode)
            assert check_stack_trace(f, ops_to_check="all")

    def test_empty_subtensor(self):
        x, y = lscalars("xy")
        v = make_vector(x, y)
        out = v[()]

        fgraph = FunctionGraph(outputs=[out], clone=False)
        node = fgraph.outputs[0].owner
        assert isinstance(node.op, Subtensor)

        assert local_subtensor_make_vector.transform(fgraph, node) == [v]


@pytest.mark.parametrize(
    "original_fn, expected_fn",
    [
        (
            lambda x, y: concatenate([x, y], axis=1)[1],
            lambda x, y: concatenate([x[1], y[1]], axis=0),
        ),
        (
            lambda x, y: concatenate([x, y], axis=-1)[1:],
            lambda x, y: concatenate([x[1:], y[1:]], axis=1),
        ),
        # Indexing on both axis of concatenation and somewhere else:
        (
            lambda x, y: concatenate([x, y], axis=1)[0, 1:],
            lambda x, y: concatenate([x[0], y[0]], axis=0)[1:],
        ),
        # Not supported, indexing on axis of concatenation
        (
            lambda x, y: concatenate([x, y], axis=0)[0],
            lambda x, y: concatenate([x, y], axis=0)[0],
        ),
        (
            lambda x, y: concatenate([x, y], axis=1)[:, 1:],
            lambda x, y: concatenate([x, y], axis=1)[:, 1:],
        ),
    ],
)
def test_local_subtensor_of_join(original_fn, expected_fn):
    rng = np.random.default_rng(257)
    x = pt.matrix("x", shape=(5, 3))
    y = pt.matrix("y", shape=(5, 3))
    x_test = rng.normal(size=x.type.shape).astype(x.dtype)
    y_test = rng.normal(size=y.type.shape).astype(y.dtype)

    out = original_fn(x, y)
    expected_opt_out = expected_fn(x, y)
    opt_out = rewrite_graph(out)
    assert equal_computations([opt_out], [expected_opt_out]), debugprint(
        [expected_opt_out, opt_out], print_type=True
    )
    np.testing.assert_allclose(
        opt_out.eval({x: x_test, y: y_test}, mode=NO_OPTIMIZATION_MODE),
        out.eval({x: x_test, y: y_test}, mode=NO_OPTIMIZATION_MODE),
    )


def test_local_subtensor_shape_constant():
    x = tensor(dtype=np.float64, shape=(1, None)).shape[0]
    (res,) = local_subtensor_shape_constant.transform(None, x.owner)
    assert isinstance(res, Constant)
    assert res.data == 1

    # Make sure it's part of the canonicalizations
    res = rewrite_graph(x)
    assert isinstance(res, Constant)
    assert res.data == 1

    x = _shape(tensor(dtype=np.float64, shape=(1, None)))[lscalar()]
    assert not local_subtensor_shape_constant.transform(None, x.owner)

    x = _shape(tensor(dtype=np.float64, shape=(1, None)))[0:]
    assert not local_subtensor_shape_constant.transform(None, x.owner)

    x = _shape(tensor(dtype=np.float64, shape=(1, None)))[lscalar() :]
    assert not local_subtensor_shape_constant.transform(None, x.owner)

    x = _shape(tensor(dtype=np.float64, shape=(1, 1)))[1:]
    (res,) = local_subtensor_shape_constant.transform(None, x.owner)
    assert isinstance(res, Constant)
    assert np.array_equal(res.data, [1])

    x = _shape(tensor(dtype=np.float64, shape=(None, 1, 1)))[1:]
    (res,) = local_subtensor_shape_constant.transform(None, x.owner)
    assert isinstance(res, Constant)
    assert np.array_equal(res.data, [1, 1])

    # Any static dim folds, not just broadcastable ones
    x = tensor(dtype=np.float64, shape=(7, None)).shape[0]
    (res,) = local_subtensor_shape_constant.transform(None, x.owner)
    assert isinstance(res, Constant)
    assert res.data == 7

    x = _shape(tensor(dtype=np.float64, shape=(None, 3, 7)))[1:]
    (res,) = local_subtensor_shape_constant.transform(None, x.owner)
    assert isinstance(res, Constant)
    assert np.array_equal(res.data, [3, 7])


@pytest.mark.parametrize(
    "original_fn, expected_fn",
    [
        # Basic indices on the left of the advanced indices
        (
            lambda x, iv, jv, im: x[:, [2, 0, 1]][0],
            lambda x, iv, jv, im: x[0][[2, 0, 1]],
        ),
        (
            lambda x, iv, jv, im: x[:, [2, 0, 1], [0, 0, 0]][1:],
            lambda x, iv, jv, im: x[1:][:, [2, 0, 1], [0, 0, 0]],
        ),
        (
            lambda x, iv, jv, im: x[:, [[2, 0], [0, 1]]][1:],
            lambda x, iv, jv, im: x[1:][:, [[2, 0], [0, 1]]],
        ),
        (
            lambda x, iv, jv, im: x[:, None, [2, 0, 1]][0],
            lambda x, iv, jv, im: x[:, None][0][:, [2, 0, 1]],
        ),
        # Basic indices on the right of the advanced indices
        (lambda x, iv, jv, im: x[iv][:, 1:3], lambda x, iv, jv, im: x[:, 1:3][iv]),
        (lambda x, iv, jv, im: x[iv][:, -1], lambda x, iv, jv, im: x[:, -1][iv]),
        (
            lambda x, iv, jv, im: x[:, iv][:, :, 2:],
            lambda x, iv, jv, im: x[:, :, 2:][:, iv],
        ),
        (
            lambda x, iv, jv, im: x[iv, jv][:, 1],
            lambda x, iv, jv, im: x[:, :, 1][iv, jv],
        ),
        (
            lambda x, iv, jv, im: x[im][:, :, :, ::-1],
            lambda x, iv, jv, im: x[:, :, ::-1][im],
        ),
        # Basic index on the advanced dim: indexes a vector index directly
        (lambda x, iv, jv, im: x[iv][1:, 1:], lambda x, iv, jv, im: x[:, 1:][iv[1:]]),
        (lambda x, iv, jv, im: x[iv][::-1], lambda x, iv, jv, im: x[iv[::-1]]),
        (
            lambda x, iv, jv, im: x[:, iv][1, 2, 2],
            lambda x, iv, jv, im: x[1, :, 2][iv[2]],
        ),
        (
            lambda x, iv, jv, im: x[[0, 1]][0],
            lambda x, iv, jv, im: x[pt.as_tensor([0, 1])[0]],
        ),
        # Basic indices on any of the advanced dims of a matrix index
        (
            lambda x, iv, jv, im: x[im][1:, :, 1:],
            lambda x, iv, jv, im: x[:, 1:][im[1:, :]],
        ),
        (
            lambda x, iv, jv, im: x[:, im][1, -1],
            lambda x, iv, jv, im: x[1][im[-1]],
        ),
        (
            lambda x, iv, jv, im: x[im][:, 1, ::-1],
            lambda x, iv, jv, im: x[:, ::-1][im[:, 1]],
        ),
        (
            lambda x, iv, jv, im: x[im][::-1, 0, 1:, -1],
            lambda x, iv, jv, im: x[:, 1:, -1][im[::-1, 0]],
        ),
        # Multiple indices broadcast before selecting their shared dimensions
        (
            lambda x, iv, jv, im: x[iv[:, None], jv][:, -1, 1:],
            lambda x, iv, jv, im: (lambda a, b: x[:, :, 1:][a[:, -1], b[:, -1]])(
                *pt.broadcast_arrays(iv[:, None], jv)
            ),
        ),
        # Several clients: disjoint reads, static size bounds, or basic views
        (
            lambda x, iv, jv, im: (lambda adv: adv[:2] * adv[2:4])(x[iv]),
            lambda x, iv, jv, im: x[iv[:2]] * x[iv[2:4]],
        ),
        (
            lambda x, iv, jv, im: (lambda adv: adv[:, :2] * adv[:, 1:3])(x[[0, 1]]),
            lambda x, iv, jv, im: x[:, :2][[0, 1]] * x[:, 1:3][[0, 1]],
        ),
        (
            lambda x, iv, jv, im: (lambda adv: adv[:, :4] * adv[:, 1:])(x[[0, 1]]),
            None,
        ),
        (
            lambda x, iv, jv, im: (lambda adv: adv[1] * adv[1:])(x[iv]),
            lambda x, iv, jv, im: x[iv[1]] * x[iv[1:]],
        ),
        (
            lambda x, iv, jv, im: (lambda adv: adv[:, :2] * adv[:, 1:3])(x[iv]),
            lambda x, iv, jv, im: x[:, :2][iv] * x[:, 1:3][iv],
        ),
        (lambda x, iv, jv, im: (lambda adv: adv[:2] * adv[1:3])(x[iv]), None),
        (lambda x, iv, jv, im: (lambda adv: adv[:, :1] * adv.sum())(x[iv]), None),
        # Not implemented, complex flavors of advanced indexing
        (lambda x, iv, jv, im: x[:, 1:, jv][0], None),
        (lambda x, iv, jv, im: x[x[:, 0, 0] > 0][:, 1:], None),
        (lambda x, iv, jv, im: x[iv, :, jv][:, 1:], None),
    ],
)
def test_local_subtensor_of_adv_subtensor(original_fn, expected_fn):
    rng = np.random.default_rng(257)
    x = pt.tensor3("x", shape=(7, 5, 3))
    iv, jv, im = pt.lvector("iv"), pt.lvector("jv"), pt.lmatrix("im")
    test_values = {
        x: rng.normal(size=x.type.shape).astype(x.dtype),
        iv: np.array([3, 0, 0, 2]),
        jv: np.array([1, 2, 2, 0]),
        im: np.array([[1, 4], [4, 0]]),
    }

    out = original_fn(x, iv, jv, im)
    result = RewriteTester(
        [x, iv, jv, im],
        [out],
        include=None,
        custom_rewrite=local_subtensor_of_adv_subtensor,
    )
    result.assert_graph(out if expected_fn is None else expected_fn(x, iv, jv, im))
    result.assert_eval(*(test_values[inp] for inp in (x, iv, jv, im)))


@pytest.mark.parametrize(
    "original_fn, expected_fn",
    [
        (
            lambda z, y, g, v, iv: z[iv].inc(y[:, 1:3].inc(g)),
            lambda z, y, g, v, iv: z[iv].inc(y)[iv, 1:3].inc(g),
        ),
        (
            lambda z, y, g, v, iv: z[iv, :].inc(y[:, 1].inc(v)),
            lambda z, y, g, v, iv: z[iv, :].inc(y)[iv, 1].inc(v),
        ),
        # Basic index on the advanced dim
        (
            lambda z, y, g, v, iv: z[iv].inc(y[1:, 1:3].inc(g[1:])),
            lambda z, y, g, v, iv: z[iv].inc(y)[iv[1:], 1:3].inc(g[1:]),
        ),
        (
            lambda z, y, g, v, iv: z[iv].inc(y[1, 1:].inc(v)),
            lambda z, y, g, v, iv: z[iv].inc(y)[iv[1], 1:].inc(v),
        ),
        # Increment into zeros: nothing else to write
        (
            lambda z, y, g, v, iv: z[iv].inc(pt.zeros((3, 4))[:, 1:3].inc(g)),
            lambda z, y, g, v, iv: z[iv, 1:3].inc(g),
        ),
        # Broadcast along a dimension left untouched by the inner indexing
        (
            lambda z, y, g, v, iv: z[iv].inc(y[0][None, :][:, 1:3].inc(g[0])),
            lambda z, y, g, v, iv: z[iv].inc(y[0][None, :])[iv, 1:3].inc(g[0]),
        ),
        # Wait for singleton integer indexing to become a full slice
        (
            lambda z, y, g, v, iv: z[iv].inc(y[0][None, :][0, 1:3].inc(g[0])),
            None,
        ),
        # Not an increment
        (lambda z, y, g, v, iv: z[iv].inc(y[:, 1:3].set(g)), None),
        (lambda z, y, g, v, iv: z[iv].set(y[:, 1:3].inc(g)), None),
        # Inner increment has other clients
        (
            lambda z, y, g, v, iv: (lambda y_inc: z[iv].inc(y_inc) + y_inc.sum())(
                y[:, 1:3].inc(g)
            ),
            None,
        ),
        # Inner increment is broadcast by the outer one, from the left
        (
            lambda z, y, g, v, iv: pt.tensor3("z3")[iv].inc(
                pt.matrix("y_low")[:, 0:1].inc(pt.matrix("g_low"))
            ),
            None,
        ),
        # Inner increment happens in a narrower dtype
        (
            lambda z, y, g, v, iv: z[iv].inc(
                pt.fmatrix("y_f32")[:, 1:3].inc(pt.fmatrix("g_f32"))
            ),
            None,
        ),
    ],
)
def test_local_adv_inc_subtensor_of_inc_subtensor(original_fn, expected_fn):
    rng = np.random.default_rng(257)
    z, y, g = pt.matrix("z"), pt.matrix("y"), pt.matrix("g")
    v, iv = pt.vector("v"), pt.lvector("iv")
    test_shapes = {
        "z": (5, 4),
        "y": (3, 4),
        "g": (3, 2),
        "v": (3,),
        "z3": (5, 2, 2),
        "y_low": (2, 2),
        "g_low": (2, 1),
        "y_f32": (3, 4),
        "g_f32": (3, 2),
    }

    out = original_fn(z, y, g, v, iv)
    inputs = [inp for inp in graph_inputs([out]) if not isinstance(inp, Constant)]
    result = RewriteTester(
        inputs,
        [out],
        include=None,
        custom_rewrite=local_adv_inc_subtensor_of_inc_subtensor,
    )
    result.assert_graph(out if expected_fn is None else expected_fn(z, y, g, v, iv))
    # Repeated indices, so that increments must accumulate
    result.assert_eval(
        *(
            np.array([4, 0, 0])
            if inp is iv
            else rng.normal(size=test_shapes[inp.name]).astype(inp.dtype)
            for inp in inputs
        )
    )


@pytest.mark.parametrize("index_shapes", [((2, 3),), ((2, 1), (1, 3))])
def test_local_adv_inc_subtensor_of_inc_subtensor_matrix_indices(index_shapes):
    rng = np.random.default_rng(257)
    z = pt.tensor("z", shape=(5,) * len(index_shapes) + (4,))
    y, g = pt.tensor3("y"), pt.matrix("g")
    indices = [
        pt.tensor(f"idx{i}", dtype="int64", shape=shape)
        for i, shape in enumerate(index_shapes)
    ]
    out = z[tuple(indices)].inc(y[:, 1, 1:3].inc(g))
    broadcast_indices = pt.broadcast_arrays(*indices) if len(indices) > 1 else indices
    expected = (
        z[tuple(indices)]
        .inc(y)[(*[idx[:, 1] for idx in broadcast_indices], slice(1, 3))]
        .inc(g)
    )
    result = RewriteTester(
        [z, y, g, *indices],
        [out],
        include=None,
        custom_rewrite=local_adv_inc_subtensor_of_inc_subtensor,
    )
    result.assert_graph(expected)
    result.assert_eval(
        rng.normal(size=z.type.shape),
        rng.normal(size=(2, 3, 4)),
        rng.normal(size=(2, 2)),
        *(rng.integers(0, 5, size=shape) for shape in index_shapes),
    )


def test_sliced_gather_gradient_does_not_materialize_the_gather():
    rng = np.random.default_rng(0)
    x = pt.matrix("x", shape=(7, 12))
    idx = rng.integers(0, 7, 50)
    gathered = x[idx]
    blocks = [
        (slice(None), slice(0, 2)),
        (slice(None), slice(2, 7)),
        (slice(10, None), slice(7, 12)),
    ]
    cost = sum(((gathered[b] - k) ** 2).sum() for k, b in enumerate(blocks))
    outs = [cost, pt.grad(cost, x)]
    f = function([x], outs, mode=mode_opt)
    assert not any(
        getattr(o.type, "shape", None) == (50, 12)
        for n in f.maker.fgraph.apply_nodes
        for o in n.outputs
    )
    x_test = rng.normal(size=(7, 12))
    for res, ref in zip(
        f(x_test), function([x], outs, mode=NO_OPTIMIZATION_MODE)(x_test)
    ):
        np.testing.assert_allclose(res, ref)


@pytest.mark.parametrize(
    "original_fn, expected_fn, x_shape",
    [
        (
            lambda x: x.squeeze(0)[0],
            lambda x: x[:, 0].squeeze(0),
            (1, 5, 2, 1),
        ),
        # Regression test for https://github.com/pymc-devs/pytensor/issues/1818
        # Squeeze multiple axes then index
        (
            lambda x: x.squeeze((0, 1, -2))[:, 0],
            lambda x: x[:, :, :, :, 0].squeeze((0, 1, 3)),
            (1, 1, 2, 1, 3),
        ),
    ],
)
def test_local_subtensor_of_squeeze(original_fn, expected_fn, x_shape):
    rng = np.random.default_rng()
    x = pt.tensor("x", shape=x_shape)
    x_test = rng.normal(size=x.type.shape).astype(x.dtype)

    out = original_fn(x)
    expected_opt_out = expected_fn(x)
    opt_out = rewrite_graph(out)
    assert_equal_computations([opt_out], [expected_opt_out])
    np.testing.assert_allclose(
        opt_out.eval({x: x_test}, mode=NO_OPTIMIZATION_MODE),
        out.eval({x: x_test}, mode=NO_OPTIMIZATION_MODE),
    )


class TestExtractDiagLiftPass:
    """Coverage for ``extract_diag_lift_pass`` and its constituent rewrites:
    ``local_extract_diag_of_alloc_diag``, ``local_extract_diag_of_eye``,
    ``local_extract_diag_lift``, and ``local_slice_read_of_write``.
    """

    rewrite_kw = dict(include=("ShapeOpt", "canonicalize", "specialize"))

    @pytest.mark.parametrize(
        "v_len, k_alloc, offset",
        [(5, 0, 0), (4, 1, 1)],
    )
    def test_extract_diag_of_alloc_diag_match(self, v_len, k_alloc, offset):
        v = pt.vector("v", shape=(v_len,))
        out = pt.diagonal(pt.diag(v, k=k_alloc), offset=offset)
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        assert_equal_computations([rewritten], [v])

    def test_extract_diag_of_alloc_diag_at_canonicalize(self):
        v = pt.vector("v", shape=(4,))
        rewritten = rewrite_graph(pt.diagonal(pt.diag(v)), include=("canonicalize",))
        assert_equal_computations([rewritten], [v])

    @pytest.mark.parametrize("v_shape", [(3,), (None,)], ids=["static", "dynamic"])
    def test_extract_diag_of_alloc_diag_offset_past_matrix(self, v_shape):
        v = pt.vector("v", shape=v_shape)
        out = pt.diagonal(pt.diag(v), offset=5)

        with config.change_flags(on_opt_error="raise"):
            result = RewriteTester([v], [out], **self.rewrite_kw)
        result.assert_eval(np.arange(3.0))

    def test_extract_diag_of_alloc_diag_offset_mismatch(self):
        """When offsets differ, the diagonals don't overlap, so the result is zeros."""
        v = pt.vector("v", shape=(4,))
        out = pt.diagonal(pt.diag(v, k=1), offset=0)
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        expected = pt.alloc(np.asarray(0.0, dtype=out.dtype), np.int64(5))
        assert_equal_computations([rewritten], [expected], strict_dtype=False)

    @pytest.mark.parametrize(
        "n, m, k_eye, diag_offset, expected_val, expected_len",
        [
            (5, 5, 0, 0, 1, 5),
            (3, 5, 0, 0, 1, 3),
            (5, 5, 0, 1, 0, 4),
        ],
    )
    def test_extract_diag_of_eye_static(
        self, n, m, k_eye, diag_offset, expected_val, expected_len
    ):
        out = pt.diagonal(pt.eye(n, m, k_eye), offset=diag_offset)
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        expected = pt.as_tensor_variable(
            np.full(expected_len, expected_val, dtype=out.dtype)
        )
        assert_equal_computations([rewritten], [expected])

    def test_extract_diag_of_eye_symbolic(self):
        n = pt.iscalar("n")
        out = pt.diagonal(pt.eye(n, n, 0))
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        expected = pt.alloc(np.asarray(1.0, dtype=out.dtype), n)
        assert_equal_computations([rewritten], [expected])

    def test_extract_diag_of_eye_partial_static_n(self):
        """Diagonal of ``eye(n, 5, 0)`` with symbolic ``n`` is ``alloc(1, min(n, 5))``."""
        n = pt.iscalar("n")
        out = pt.diagonal(pt.eye(n, 5, 0))
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        expected = pt.alloc(
            np.asarray(1.0, dtype=out.dtype), pt.minimum(n, np.int64(5))
        )
        assert_equal_computations([rewritten], [expected], strict_dtype=False)

    def test_extract_diag_of_eye_partial_static_m(self):
        """Diagonal of ``eye(5, m, 0)`` with symbolic ``m`` is ``alloc(1, min(5, m))``."""
        m = pt.iscalar("m")
        out = pt.diagonal(pt.eye(5, m, 0))
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        expected = pt.alloc(
            np.asarray(1.0, dtype=out.dtype), pt.minimum(np.int64(5), m)
        )
        assert_equal_computations([rewritten], [expected], strict_dtype=False)

    def test_extract_diag_of_alloc_zeros(self):
        n = pt.lscalar("n")
        out = pt.diagonal(pt.alloc(np.float64(0.0), n, n))
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        expected = pt.alloc(np.float64(0.0), n)
        assert_equal_computations([rewritten], [expected])

    def test_extract_diag_of_alloc_ones(self):
        n = pt.lscalar("n")
        m = pt.lscalar("m")
        out = pt.diagonal(pt.alloc(np.float64(1.0), n, m))
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        expected = pt.alloc(np.float64(1.0), pt.minimum(n, m))
        assert_equal_computations([rewritten], [expected])

    def test_extract_diag_of_alloc_symbolic_scalar(self):
        v = pt.scalar("v")
        out = pt.diagonal(pt.alloc(v, 5, 5))
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        expected = pt.alloc(v, 5)
        assert_equal_computations([rewritten], [expected], strict_dtype=False)

    def test_extract_diag_of_alloc_row_broadcast(self):
        """Diagonal of a row-broadcast alloc reduces to a slice of the row."""
        v = pt.vector("v", shape=(None,))
        out = pt.diagonal(pt.alloc(v, 5, v.shape[0]))
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        expected = v[:5]
        assert_equal_computations([rewritten], [expected], strict_dtype=False)

    def test_extract_diag_of_alloc_matrix(self):
        """Diagonal lifts through Alloc onto the underlying matrix input."""
        x = pt.matrix("x", shape=(None, None))
        out = pt.diagonal(pt.alloc(x, 3, x.shape[0], x.shape[1]), axis1=-2, axis2=-1)
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        d = pt.minimum(Shape_i(0)(x), Shape_i(1)(x))
        expected = pt.alloc(pt.diagonal(x), 3, d)
        assert_equal_computations([rewritten], [expected], strict_dtype=False)

    def test_extract_diag_of_eye_mul_matrix(self):
        x = pt.matrix("x", shape=(5, 5))
        out = pt.diagonal(pt.eye(5) * x)
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        expected = pt.diagonal(x)
        assert_equal_computations([rewritten], [expected])

    def test_extract_diag_of_eye_mul_scalar(self):
        """Diagonal of ``eye(5) * s`` reduces to a length-5 broadcast of ``s``."""
        s = pt.scalar("s")
        out = pt.diagonal(pt.eye(5) * s)
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        expected = pt.alloc(s[None], 5)
        assert_equal_computations([rewritten], [expected], strict_dtype=False)

    def test_extract_diag_of_eye_mul_row(self):
        v = pt.row("v", shape=(1, 5))
        out = pt.diagonal(pt.eye(5) * v)
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        expected = v.squeeze(axis=0)
        assert_equal_computations([rewritten], [expected])

    def test_extract_diag_of_eye_mul_col(self):
        v = pt.col("v", shape=(5, 1))
        out = pt.diagonal(pt.eye(5) * v)
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        expected = v.squeeze(axis=1)
        assert_equal_computations([rewritten], [expected])

    def test_extract_diag_of_eye_mul_nonzero_offset(self):
        """Off-diagonal of ``eye(5) * x`` is zero everywhere."""
        x = pt.matrix("x", shape=(5, 5))
        out = pt.diagonal(pt.eye(5) * x, offset=1)
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        expected = pt.alloc(np.asarray(0.0, dtype=out.dtype), 4)
        assert_equal_computations([rewritten], [expected], strict_dtype=False)

    def test_extract_diag_of_elemwise_unary(self):
        x = pt.matrix("x", shape=(5, 4))
        out = pt.diagonal(pt.exp(x))
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        expected = pt.exp(pt.diagonal(x))
        assert_equal_computations([rewritten], [expected])

    def test_extract_diag_of_elemwise_binary(self):
        x = pt.matrix("x", shape=(5, 5))
        y = pt.matrix("y", shape=(5, 5))
        out = pt.diagonal(x + y)
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        expected = pt.diagonal(x) + pt.diagonal(y)
        assert_equal_computations([rewritten], [expected])

    @pytest.mark.parametrize(
        "bcast_shape, squeeze_axis",
        [
            ((), None),
            ((1, 5), 0),
            ((5, 1), 1),
        ],
        ids=["scalar", "row", "col"],
    )
    def test_extract_diag_of_elemwise_broadcast(self, bcast_shape, squeeze_axis):
        x = pt.matrix("x", shape=(5, 5))
        b = pt.tensor("b", shape=bcast_shape)
        out = pt.diagonal(x + b) if bcast_shape else pt.diagonal(x * b)
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        b_diag = b.squeeze(axis=squeeze_axis) if squeeze_axis is not None else b
        expected = (pt.diagonal(x) + b_diag) if bcast_shape else (pt.diagonal(x) * b)
        assert_equal_computations([rewritten], [expected])

    def test_extract_diag_of_elemwise_row_broadcast_offset(self):
        """Row-broadcast input with positive offset contributes ``r[:, offset:]``."""
        x = pt.matrix("x", shape=(5, 5))
        r = pt.row("r", shape=(1, 5))
        out = pt.diagonal(x + r, offset=1)
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        expected = pt.diagonal(x, offset=1) + r[:, 1:].squeeze(axis=0)
        assert_equal_computations([rewritten], [expected], strict_dtype=False)

    def test_extract_diag_of_elemwise_unary_full_broadcast(self):
        """Diagonal of a unary Elemwise on a fully-broadcast (1, 1) matrix is length-1."""
        s = pt.scalar("s")
        m = s.dimshuffle("x", "x")
        out = pt.diagonal(-m)
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        rng = np.random.default_rng(0)
        s_test = float(rng.normal())
        np.testing.assert_allclose(rewritten.eval({s: s_test}), [-s_test])

    def test_extract_diag_of_elemwise_binary_with_full_broadcast(self):
        """Diagonal of a binary Elemwise mixing a matrix and a (1, 1) input."""
        x = pt.matrix("x", shape=(4, 4))
        s = pt.scalar("s")
        m = s.dimshuffle("x", "x")
        out = pt.diagonal(x + m)
        rewritten = rewrite_graph(out, **self.rewrite_kw)
        rng = np.random.default_rng(0)
        x_test = rng.normal(size=(4, 4))
        s_test = float(rng.normal())
        np.testing.assert_allclose(
            rewritten.eval({x: x_test, s: s_test}),
            np.diagonal(x_test + s_test),
        )

    @pytest.mark.parametrize("offset", [0, 2, -2])
    def test_diag_indices_roundtrip(self, offset):
        """``diagonal(x, k)`` -> ``_diag_indices`` -> rewrite back -> ``diagonal(x, k)``."""
        x = pt.matrix("x", shape=(5, 5))
        diag_form = pt.diagonal(x, offset=offset)

        row_off, col_off = max(0, -offset), max(0, offset)
        d = min(5 - row_off, 5 - col_off)
        idxs = _diag_indices(2, 0, 1, d, row_off, col_off)
        arange_form = x[tuple(idxs)]

        ar = pt.arange(d, dtype="int64")
        rows = ar + row_off if row_off else ar
        cols = ar + col_off if col_off else ar
        expected_lowered = x[rows, cols]
        assert_equal_computations([arange_form], [expected_lowered])

        folded = rewrite_graph(
            arange_form,
            include=(),
            custom_rewrite=out2in(local_adv_idx_to_diagonal),
        )
        assert_equal_computations([folded], [diag_form])

    @pytest.mark.skipif(
        config.mode == "FAST_COMPILE", reason="Test requires specialization rewrites"
    )
    def test_extract_diag_of_write(self):
        """Diagonal reads collapse fully-covered diagonal writes and keep partial-coverage writes."""
        # Keep the fill symbolic so constant folding cannot replace diagonal lifting.
        fill_value = pt.scalar("fill_value")
        A = pt.full((2, 6, 6), fill_value)
        rows = pt.arange(A.shape[-2])
        cols = pt.arange(A.shape[-1])
        write_offsets = [-2, -1, 0, 1, 2]
        random.shuffle(write_offsets)
        for offset in write_offsets:
            value = offset + 0.1 * offset
            if offset == 0:
                A = A[..., rows, cols].set(value)
            elif offset > 0:
                A = A[..., rows[:-offset], cols[offset:]].set(value)
            else:
                offset = -offset
                A = A[..., rows[offset:], cols[:-offset]].set(value)
        # Partial write along offset 3.
        A = A[..., rows[1:-3], cols[4:]].set(np.pi)

        read_offsets = [-2, -1, 0, 1, 2, 3]
        outs = [
            A.diagonal(offset=offset, axis1=-2, axis2=-1) for offset in read_offsets
        ]

        f_on = function([fill_value], outs)
        f_off = function(
            [fill_value],
            outs,
            mode=get_default_mode().excluding("extract_diag_lift_pass"),
        )

        # The partial-coverage read at offset=3 keeps exactly one scatter write.
        on_topo = f_on.maker.fgraph.toposort()
        n_writes = sum(
            isinstance(n.op, IncSubtensor | AdvancedIncSubtensor) for n in on_topo
        )
        assert n_writes == 1

        value = np.asarray(np.nan, dtype=fill_value.dtype)
        for got, ref in zip(f_on(value), f_off(value), strict=True):
            np.testing.assert_allclose(got, ref, equal_nan=True)

    def test_paired_arange_with_shape_from_shape_feature_is_diagonal(self):
        # The kernel's other reader keeps the index from lifting into its inputs, so
        # only ShapeFeature shows that x.shape[0] is the length of the kernel's rows.
        x = pt.vector("x")
        kernel = x[:, None] * x[None, :]
        positions = pt.arange(x.shape[0])

        result = RewriteTester(
            [x],
            [kernel, kernel[positions, positions]],
            include=("ShapeOpt", "canonicalize"),
        )

        result.assert_graph(kernel, pt.diagonal(kernel))
        result.assert_eval(np.array([1.0, 2.0, 3.0]))

    def test_paired_arange_on_rectangular_matrix_is_kept(self):
        x = pt.matrix("x")
        positions = pt.arange(x.shape[0])
        out = pt.exp(x)[positions, positions]

        rewrite_kw = dict(
            include=("ShapeOpt", "canonicalize"),
            exclude=("local_subtensor_of_batch_dims",),
        )

        result = RewriteTester([x], [out], **rewrite_kw)

        without_diagonal = dict(
            include=rewrite_kw["include"],
            exclude=(*rewrite_kw["exclude"], "local_adv_idx_to_diagonal"),
        )
        result.assert_graph(rewrite_graph(out, **without_diagonal))
        result.assert_eval(np.arange(12.0).reshape(3, 4))

    @pytest.mark.parametrize("order", [1, 2], ids=["first", "second"])
    @pytest.mark.parametrize(
        "diagonal_kwargs", [{}, {"offset": 1}], ids=["main_diagonal", "offset"]
    )
    def test_gradient_of_diagonal_builds_no_pairwise_node(self, diagonal_kwargs, order):
        X = pt.matrix("X", shape=(None, 2))
        lengthscale = pt.scalar("lengthscale")
        amplitude = pt.scalar("amplitude")
        distance = pt.sqr(X[:, 0, None] - 1.3 * X[:, 0][None, :])
        tau = pt.maximum(distance, 0.0) / lengthscale**2
        kernel = pt.switch(tau > 0.5, pt.exp(-tau) * (1 + tau), pt.exp(-tau))

        out = pt.sum(pt.diagonal(amplitude**2 * kernel, **diagonal_kwargs))
        for _ in range(order):
            out = grad(out, lengthscale)

        result = RewriteTester(
            [X, lengthscale, amplitude],
            [out],
            include=("ShapeOpt", "canonicalize", "stabilize", "specialize"),
            exclude=("fusion", "inplace"),
        )

        assert not _has_pairwise_node(result.rewr_fg)
        result.assert_eval(np.random.default_rng(0).normal(size=(6, 2)), 0.7, 1.3)

    def test_value_and_gradient_of_diagonal_build_no_pairwise_node(self):
        X = pt.matrix("X", shape=(None, 2))
        lengthscale = pt.scalar("lengthscale")
        kernel = pt.exp(-pt.sqr(X[:, 0, None] - 1.3 * X[:, 0][None, :]) / lengthscale)
        value = pt.sum(pt.diagonal(kernel))

        result = RewriteTester(
            [X, lengthscale],
            [value, grad(value, lengthscale)],
            include=("ShapeOpt", "canonicalize", "stabilize", "specialize"),
            exclude=("fusion", "inplace"),
        )

        assert not _has_pairwise_node(result.rewr_fg)
        result.assert_eval(np.random.default_rng(0).normal(size=(6, 2)), 0.7)

    def test_value_and_gradient_of_gram_diagonal_build_no_pairwise_dot22(self):
        X = pt.matrix("X", shape=(None, 2))
        lengthscale = pt.scalar("lengthscale")
        squared_norms = pt.sum(pt.sqr(X), axis=1)
        distance = squared_norms[:, None] + squared_norms[None, :] - 2 * X @ X.T
        value = pt.sum(pt.diagonal(pt.exp(-(distance + 0.1) / lengthscale)))
        outputs = [value, grad(value, lengthscale)]

        # Dot22 only appears once a full CVM compile runs BlasOpt, which RewriteTester
        # does not apply.
        fn = function(
            [X, lengthscale],
            outputs,
            mode=get_mode("CVM").excluding("fusion", "inplace"),
        )

        assert not _has_pairwise_node(fn.maker.fgraph)
        values = np.random.default_rng(0).normal(size=(6, 2)), 0.7
        reference = function([X, lengthscale], outputs, mode=NO_OPTIMIZATION_MODE)
        np.testing.assert_allclose(fn(*values), reference(*values))


class TestElemwiseOfDiagonal:
    rewrite_kw = dict(include=("canonicalize", "stabilize"))

    @pytest.mark.parametrize(
        "operation, expected",
        [
            pytest.param(lambda g, h: pt.diag(g) + pt.diag(h), pt.add, id="add"),
            pytest.param(lambda g, h: pt.diag(g) - pt.diag(h), pt.sub, id="sub"),
            pytest.param(lambda g, h: pt.diag(g) * pt.diag(h), pt.mul, id="mul"),
        ],
    )
    def test_elemwise_of_two_diagonals(self, operation, expected):
        g = pt.vector("g", shape=(3,))
        h = pt.vector("h", shape=(3,))

        result = RewriteTester([g, h], [operation(g, h)], **self.rewrite_kw)
        result.assert_graph(pt.diag(expected(g, h)))
        result.assert_eval(np.arange(3.0), np.arange(3.0, 6.0))

    def test_unary_zero_preserving(self):
        g = pt.vector("g", shape=(3,))

        result = RewriteTester([g], [pt.abs(pt.diag(g))], **self.rewrite_kw)
        result.assert_graph(pt.diag(pt.abs(g)))
        result.assert_eval(np.arange(3.0))

    @pytest.mark.parametrize(
        "other_shape, read",
        [
            ((4, 4), pt.diagonal),
            ((4, 1), lambda x: x.squeeze(axis=1)),
            ((1, 4), lambda x: x.squeeze(axis=0)),
            ((1, 1), lambda x: x.squeeze(axis=1)),
        ],
        ids=["matrix", "column", "row", "single_entry"],
    )
    @pytest.mark.parametrize(
        "operation",
        [lambda d, x: d * x, lambda d, x: d / x],
        ids=["multiply", "divide"],
    )
    def test_diagonal_with_general_operand(self, operation, other_shape, read):
        g = pt.vector("g", shape=(4,))
        other = pt.matrix("other", shape=other_shape)

        result = RewriteTester(
            [g, other], [operation(pt.diag(g), other)], **self.rewrite_kw
        )
        result.assert_graph(
            rewrite_graph(pt.diag(operation(g, read(other))), **self.rewrite_kw)
        )
        result.assert_eval(
            np.arange(4.0),
            np.arange(1.0, 1 + np.prod(other_shape)).reshape(other_shape),
        )

    def test_off_diagonal_nan_is_dropped(self):
        g = pt.vector("g", shape=(2,))
        x = pt.matrix("x", shape=(2, 2))

        result = RewriteTester([g, x], [pt.diag(g) / x], **self.rewrite_kw)
        values = np.array([1.0, 2.0]), np.array([[1.0, 0.0], [1.0, 1.0]])
        [original] = result.orig_fn(*values)
        [rewritten] = result.rewr_fn(*values)

        assert np.isnan(original[0, 1])
        np.testing.assert_allclose(rewritten, np.diag([1.0, 2.0]))

    def test_statically_rectangular_assumption_is_kept(self):
        x = pt.matrix("x", shape=(3, 4))
        out = assume(x, diagonal=True) * 2.0

        with config.change_flags(on_opt_error="raise"):
            result = RewriteTester([x], [out], **self.rewrite_kw)
        result.assert_graph(rewrite_graph(x * 2.0, **self.rewrite_kw))

    def test_batched(self):
        g = pt.vector("g", shape=(3,))
        x = pt.tensor3("x", shape=(2, 3, 3))

        result = RewriteTester([g, x], [pt.diag(g) * x], **self.rewrite_kw)
        expanded_diagonal = pt.diagonal(pt.diag(g)[None], axis1=-2, axis2=-1)
        diagonal_product = expanded_diagonal * pt.diagonal(x, axis1=-2, axis2=-1)
        result.assert_graph(
            rewrite_graph(
                alloc_diag(diagonal_product, axis1=-2, axis2=-1),
                **self.rewrite_kw,
            )
        )
        result.assert_eval(np.arange(3.0), np.arange(18.0).reshape(2, 3, 3))

    @pytest.mark.parametrize(
        "make_out",
        [
            pytest.param(lambda g, x: pt.diag(g) * x, id="mul"),
            pytest.param(lambda g, x: pt.diag(g) + pt.diag(pt.ones(3)), id="add"),
        ],
    )
    def test_broadcast_length_one_diagonal_is_kept(self, make_out):
        g = pt.vector("g", shape=(1,))
        x = pt.matrix("x", shape=(3, 3))
        out = make_out(g, x)

        result = RewriteTester([g, x], [out], include=("stabilize",))
        result.assert_graph(
            rewrite_graph(
                out, include=("stabilize",), exclude=["local_elemwise_of_diagonal"]
            )
        )
        result.assert_eval(np.array([2.0]), np.arange(1.0, 10.0).reshape(3, 3))

    def test_output_with_several_clients(self):
        g = pt.vector("g", shape=(3,))
        x = pt.matrix("x", shape=(3, 3))
        elemwise = pt.diag(g) * x

        outputs = [elemwise, elemwise.sum(axis=0), pt.diagonal(elemwise)]

        result = RewriteTester([g, x], outputs, **self.rewrite_kw)

        rewritten = alloc_diag(g * pt.diagonal(x))
        result.assert_graph(
            *rewrite_graph(
                [rewritten, rewritten.sum(axis=0), pt.diagonal(rewritten)],
                **self.rewrite_kw,
            )
        )
        result.assert_eval(np.arange(3.0), np.arange(1.0, 10.0).reshape(3, 3))

    def test_assumed_diagonal_operand(self):
        A = pt.matrix("A", shape=(3, 3))
        B = pt.matrix("B", shape=(3, 3))
        assumed = assume(A, diagonal=True)

        result = RewriteTester([A, B], [assumed * B], **self.rewrite_kw)

        result.assert_graph(
            rewrite_graph(
                alloc_diag(pt.diagonal(assumed) * pt.diagonal(B)), **self.rewrite_kw
            )
        )
        result.assert_eval(np.diag([1.0, 2.0, 3.0]), np.arange(9.0).reshape(3, 3))

    def test_dropped_nan_passes_debug_mode(self):
        g = pt.vector("g", shape=(2,))
        x = pt.matrix("x", shape=(2, 2))
        mode = DebugMode(check_py_code=True, check_c_code=False)

        fn = function([g, x], pt.diag(g) / x, mode=mode)

        np.testing.assert_allclose(
            fn(np.array([1.0, 2.0]), np.array([[1.0, 0.0], [1.0, 1.0]])),
            np.diag([1.0, 2.0]),
        )


class TestAdvancedSubtensorOfDot:
    """``dot(A, B)[i, j]``: a separable index leaves a smaller ``Dot``, a coupled
    one has to become ``Mul`` + ``Sum``.  Both are gated on the index provably not
    selecting more elements than the product holds.
    """

    rewrite_kw = dict(include=("ShapeOpt", "canonicalize", "specialize"))

    def test_coupled_constant_indices(self):
        """Statically shorter constant indices are provably not larger."""
        rng = np.random.default_rng(0)
        A = pt.matrix("A", shape=(6, 4))
        B = pt.matrix("B", shape=(4, 6))
        i = pt.constant(np.array([0, 3, 5, 1]))
        j = pt.constant(np.array([2, 2, 4, 0]))

        result = RewriteTester([A, B], [(A @ B)[i, j]], **self.rewrite_kw)
        result.assert_graph((A[i] * B.mT[j]).sum(-1))
        result.assert_eval(rng.standard_normal((6, 4)), rng.standard_normal((4, 6)))

    def test_coupled_assumed_unique_indices(self):
        """With no static shape anywhere, a ``unique_indices`` assumption is what
        proves the gather can't enlarge the operands."""
        rng = np.random.default_rng(1)
        A = pt.matrix("A")
        B = pt.matrix("B")
        i = pt.lvector("i")
        j = pt.lvector("j")
        i_unique = assume(i, unique_indices=True)
        j_unique = assume(j, unique_indices=True)

        result = RewriteTester(
            [A, B, i, j],
            [(A @ B)[i_unique, j_unique]],
            **self.rewrite_kw,
        )
        result.assert_graph((A[i] * B.mT[j]).sum(-1))
        result.assert_eval(
            rng.standard_normal((6, 4)),
            rng.standard_normal((4, 6)),
            np.array([0, 3, 5, 1]),
            np.array([2, 2, 4, 0]),
        )

    def test_coupled_unbounded_indices_bail(self):
        """A plain index vector could be longer than the product has elements, so
        folding it in may do strictly more work than materializing the product."""
        A = pt.matrix("A", shape=(6, 4))
        B = pt.matrix("B", shape=(4, 6))
        i = pt.lvector("i")
        j = pt.lvector("j")
        M = pt.dot(A, B)

        result = RewriteTester(
            [A, B, i, j],
            [M[i, j]],
            include=None,
            custom_rewrite=local_advanced_subtensor_of_dot,
        )
        result.assert_graph(M[i, j])

    def test_repeated_index(self):
        """The same index on both axes gathers a permuted diagonal."""
        rng = np.random.default_rng(2)
        A = pt.matrix("A", shape=(6, 4))
        B = pt.matrix("B", shape=(4, 6))
        i = pt.constant(np.array([0, 3, 5, 1]))

        result = RewriteTester([A, B], [(A @ B)[i, i]], **self.rewrite_kw)
        result.assert_graph((A[i] * B.mT[i]).sum(-1))
        result.assert_eval(rng.standard_normal((6, 4)), rng.standard_normal((4, 6)))

    def test_row_index_keeps_dot(self):
        """One index leaves the operands independent, so a cheaper ``Dot`` survives."""
        rng = np.random.default_rng(3)
        A = pt.matrix("A", shape=(6, 4))
        B = pt.matrix("B", shape=(4, 6))
        i = pt.constant(np.array([0, 1, 3]))

        result = RewriteTester([A, B], [(A @ B)[i]], **self.rewrite_kw)
        result.assert_graph(pt.dot(A[i], B))
        result.assert_eval(rng.standard_normal((6, 4)), rng.standard_normal((4, 6)))

    def test_column_index_keeps_dot(self):
        rng = np.random.default_rng(4)
        A = pt.matrix("A", shape=(6, 4))
        B = pt.matrix("B", shape=(4, 6))
        j = pt.constant(np.array([2, 4, 0]))

        result = RewriteTester([A, B], [(A @ B)[:, j]], **self.rewrite_kw)
        result.assert_graph(pt.dot(A, B[:, j]))
        result.assert_eval(rng.standard_normal((6, 4)), rng.standard_normal((4, 6)))

    def test_batched_coupled_indices(self):
        rng = np.random.default_rng(5)
        A = pt.tensor("A", shape=(3, 6, 4))
        B = pt.tensor("B", shape=(3, 4, 6))
        i = pt.constant(np.array([0, 3, 5, 1]))
        j = pt.constant(np.array([2, 2, 4, 0]))

        result = RewriteTester([A, B], [(A @ B)[:, i, j]], **self.rewrite_kw)
        result.assert_eval(
            rng.standard_normal((3, 6, 4)), rng.standard_normal((3, 4, 6))
        )
        assert not any(
            isinstance(node.op, Dot | Blockwise) for node in result.rewr_fg.apply_nodes
        )

    def test_provably_larger_index_bails(self):
        """Gathering more elements than the product holds is more work than
        materializing it once, so the size gate has to reject it."""
        rng = np.random.default_rng(6)
        A = pt.matrix("A", shape=(6, 4))
        B = pt.matrix("B", shape=(4, 6))
        idx = pt.constant(rng.integers(0, 6, 500))
        M = pt.dot(A, B)

        result = RewriteTester(
            [A, B],
            [M[idx, idx]],
            include=None,
            custom_rewrite=local_advanced_subtensor_of_dot,
        )
        result.assert_graph(M[idx, idx])

    def test_multi_client_bails(self):
        A = pt.matrix("A", shape=(6, 4))
        B = pt.matrix("B", shape=(4, 6))
        i = pt.constant(np.array([0, 3, 5, 1]))
        M = pt.dot(A, B)

        result = RewriteTester(
            [A, B],
            [M[i, i] + M.sum()],
            include=None,
            custom_rewrite=local_advanced_subtensor_of_dot,
        )
        result.assert_graph(M[i, i] + M.sum())

    def test_boolean_mask_bails(self):
        """A boolean mask has a data-dependent size the gate cannot weigh."""
        A = pt.matrix("A", shape=(6, 4))
        B = pt.matrix("B", shape=(4, 6))
        mask = pt.vector("mask", shape=(6,), dtype=bool)
        M = pt.dot(A, B)

        result = RewriteTester(
            [A, B, mask],
            [M[mask, mask]],
            include=None,
            custom_rewrite=local_advanced_subtensor_of_dot,
        )
        result.assert_graph(M[mask, mask])


class TestDiagOfDot:
    """``diag(A @ B)`` is lowered to a paired-arange gather by
    ``local_extract_diag_lift`` and folded into the operands by
    ``local_advanced_subtensor_of_dot``, so it needs the specialize pass.
    """

    rewrite_kw = dict(include=("ShapeOpt", "canonicalize", "specialize"))

    @pytest.mark.parametrize("batch", [(), (3,)], ids=["2d", "batched"])
    @pytest.mark.parametrize("offset", [0, 1, -1, 2, -2], ids=str)
    def test_diag_of_dot(self, batch, offset):
        rng = np.random.default_rng(0)
        n, contracted = 6, 4
        A = pt.tensor("A", shape=(*batch, n, contracted))
        B = pt.tensor("B", shape=(*batch, contracted, n))

        out = pt.diagonal(A @ B, offset=offset, axis1=-2, axis2=-1)
        result = RewriteTester([A, B], [out], **self.rewrite_kw)

        # The main diagonal has a stable closed form; shifted diagonals only differ
        # by slicing, whose exact canonical shape is verified against the oracle below.
        if offset == 0:
            result.assert_graph((A * B.mT).sum(-1))

        result.assert_eval(
            rng.standard_normal((*batch, n, contracted)),
            rng.standard_normal((*batch, contracted, n)),
        )

    @pytest.mark.parametrize("offset", [9, -9], ids=str)
    def test_out_of_range_offset(self, offset):
        """An offset past the matrix gives an empty diagonal, so only values are checked."""
        rng = np.random.default_rng(1)
        A = pt.matrix("A", shape=(6, 6))
        B = pt.matrix("B", shape=(6, 6))
        result = RewriteTester(
            [A, B], [pt.diagonal(A @ B, offset=offset)], **self.rewrite_kw
        )
        result.assert_eval(rng.standard_normal((6, 6)), rng.standard_normal((6, 6)))

    def test_rectangular_product(self):
        """A non-square product exercises the trim to the shorter side."""
        rng = np.random.default_rng(2)
        A = pt.matrix("A", shape=(6, 4))
        B = pt.matrix("B", shape=(4, 3))
        result = RewriteTester([A, B], [pt.diag(A @ B)], **self.rewrite_kw)
        result.assert_eval(rng.standard_normal((6, 4)), rng.standard_normal((4, 3)))

    @pytest.mark.parametrize("offset", [0, 2, -2], ids=str)
    def test_dynamic_shapes(self, offset):
        """With no static shapes the diagonal length stays symbolic, so the size gate
        rests on the paired ``arange``. An offset diagonal indexes with ``arange(d) +
        k``, whose entry count is the ``arange``'s even though the shift can alias
        entries onto each other -- the gate has to read it as a size, not a uniqueness.
        """
        rng = np.random.default_rng(3)
        A = pt.matrix("A")
        B = pt.matrix("B")
        result = RewriteTester(
            [A, B], [pt.diagonal(A @ B, offset=offset)], **self.rewrite_kw
        )
        assert not any(
            isinstance(node.op, Dot | ExtractDiag)
            for node in result.rewr_fg.apply_nodes
        )
        result.assert_eval(rng.standard_normal((6, 4)), rng.standard_normal((4, 6)))

    def test_trace_of_dot(self):
        """``trace`` is ``diagonal(...).sum()``, so it folds through the same path."""
        rng = np.random.default_rng(4)
        A = pt.matrix("A", shape=(6, 4))
        B = pt.matrix("B", shape=(4, 6))
        result = RewriteTester([A, B], [pt.trace(A @ B)], **self.rewrite_kw)
        assert not any(isinstance(node.op, Dot) for node in result.rewr_fg.apply_nodes)
        result.assert_eval(rng.standard_normal((6, 4)), rng.standard_normal((4, 6)))

    def test_diag_of_einsum(self):
        """``einsum`` only inlines to a ``Dot`` during specialize, so the fold has
        to be reachable there and not only in canonicalize."""
        rng = np.random.default_rng(5)
        A = pt.matrix("A", shape=(6, 4))
        B = pt.matrix("B", shape=(4, 6))
        out = pt.diagonal(pt.einsum("ik,kj->ij", A, B))
        result = RewriteTester([A, B], [out], **self.rewrite_kw)
        assert not any(isinstance(node.op, Dot) for node in result.rewr_fg.apply_nodes)
        result.assert_eval(rng.standard_normal((6, 4)), rng.standard_normal((4, 6)))

    def test_single_client_guard(self):
        """The product also feeds ``M.sum()`` so it is materialized regardless; the
        rewrite must not fire and add a redundant elementwise path."""
        A = pt.matrix("A", shape=(5, 5))
        B = pt.matrix("B", shape=(5, 5))
        M = pt.dot(A, B)
        result = RewriteTester(
            [A, B],
            [pt.diag(M) + M.sum()],
            include=None,
            custom_rewrite=extract_diag_lift_pass,
        )
        result.assert_graph(pt.diag(M) + M.sum())

    def test_wrong_axis_guard(self):
        """A diagonal over the batch/row axes, not the contracted axes, has no
        closed form in the operands and must be left alone."""
        A = pt.tensor("A", shape=(4, 5, 5))
        B = pt.tensor("B", shape=(4, 5, 5))
        out = pt.diagonal(A @ B, axis1=0, axis2=1)
        result = RewriteTester([A, B], [out], **self.rewrite_kw)
        assert any(
            isinstance(node.op, ExtractDiag) for node in result.rewr_fg.apply_nodes
        )

    def test_dtype_preserved(self):
        """``sum`` upcasts an int32 accumulator to int64, so the rewrite must cast back."""
        rng = np.random.default_rng(6)
        A = pt.matrix("A", shape=(6, 4), dtype="int32")
        B = pt.matrix("B", shape=(4, 6), dtype="int32")
        result = RewriteTester([A, B], [pt.diag(A @ B)], **self.rewrite_kw)
        result.assert_graph((A * B.mT).sum(-1).astype("int32"))
        result.assert_eval(
            rng.integers(0, 5, (6, 4)).astype("int32"),
            rng.integers(0, 5, (4, 6)).astype("int32"),
        )


class TestSparseWrites:
    """Test ``local_elemwise_of_sparse_write``, ``local_dot_of_sparse_write``,
    ``local_transpose_of_sparse_write``, ``local_sum_of_write`` and
    ``local_partial_sum_of_elementwise_write``.
    """

    rows = pt.constant(np.array([0, 1, 3]))
    columns = pt.constant(np.array([1, 1, 2]))
    repeated_rows = pt.constant(np.array([0, 0, 3]))
    value_array = np.array([1.0, 2.0, 3.0])

    def setup_method(self):
        self.value = pt.vector("value", shape=(3,))
        self.zeros = pt.zeros((4, 5))
        self.written = self.zeros[self.rows, self.columns].set(self.value)

    def test_mul_reads_other_input_at_written_positions(self):
        other = pt.matrix("other", shape=(4, 5))

        result = RewriteTester([self.value, other], [self.written * other])

        result.assert_graph(
            self.zeros[self.rows, self.columns].set(
                self.value * other[self.rows, self.columns]
            )
        )
        result.assert_eval(self.value_array, np.arange(20.0).reshape(4, 5))

    def test_mul_drops_index_on_broadcast_dim(self):
        other = pt.matrix("other", shape=(4, 1))

        result = RewriteTester([self.value, other], [self.written * other])

        result.assert_graph(
            self.zeros[self.rows, self.columns].set(
                self.value * other.squeeze(axis=1)[self.rows]
            )
        )
        result.assert_eval(self.value_array, np.arange(4.0)[:, None])

    @pytest.mark.parametrize("branch", [1, 2], ids=["true_branch", "false_branch"])
    def test_switch_with_zero_branch(self, branch):
        condition = pt.matrix("condition", shape=(4, 5), dtype="bool")
        branches = (self.written, 0.0) if branch == 1 else (0.0, self.written)

        result = RewriteTester(
            [self.value, condition], [pt.switch(condition, *branches)]
        )

        zero = pt.constant(np.zeros(1))
        value_branches = (self.value, zero) if branch == 1 else (zero, self.value)
        result.assert_graph(
            self.zeros[self.rows, self.columns].set(
                pt.switch(condition[self.rows, self.columns], *value_branches)
            )
        )
        result.assert_eval(self.value_array, np.arange(20).reshape(4, 5) % 2 == 0)

    def test_sub_at_same_location_combines_values(self):
        other_value = pt.vector("other_value", shape=(3,))
        other_write = self.zeros[self.rows, self.columns].set(other_value)

        result = RewriteTester([self.value, other_value], [self.written - other_write])

        result.assert_graph(
            self.zeros[self.rows, self.columns].set(self.value - other_value)
        )
        result.assert_eval(self.value_array, np.array([4.0, 5.0, 7.0]))

    def test_switch_of_writes_at_same_location_combines_values(self):
        other_value = pt.vector("other_value", shape=(3,))
        other_write = self.zeros[self.rows, self.columns].set(other_value)
        condition = pt.matrix("condition", shape=(4, 5), dtype="bool")

        result = RewriteTester(
            [self.value, other_value, condition],
            [pt.switch(condition, self.written, other_write)],
        )

        result.assert_graph(
            self.zeros[self.rows, self.columns].set(
                pt.switch(condition[self.rows, self.columns], self.value, other_value)
            )
        )
        result.assert_eval(
            self.value_array,
            np.array([4.0, 5.0, 7.0]),
            np.arange(20).reshape(4, 5) % 2 == 0,
        )

    def test_set_and_inc_at_unique_positions_combine(self):
        other_value = pt.vector("other_value", shape=(3,))
        unique_columns = pt.constant(np.array([1, 2, 3]))
        location = self.zeros[self.rows, unique_columns]
        condition = pt.matrix("condition", shape=(4, 5), dtype="bool")

        result = RewriteTester(
            [self.value, other_value, condition],
            [pt.switch(condition, location.set(self.value), location.inc(other_value))],
        )

        result.assert_graph(
            location.set(
                pt.switch(condition[self.rows, unique_columns], self.value, other_value)
            )
        )
        result.assert_eval(
            self.value_array,
            np.array([4.0, 5.0, 7.0]),
            np.arange(20).reshape(4, 5) % 2 == 0,
        )

    def test_sub_at_different_locations_stays_dense(self):
        other_write = self.zeros[self.columns, self.rows].set(self.value)
        out = self.written - other_write

        result = RewriteTester([self.value], [out])

        result.assert_graph(out)

    def test_write_in_denominator_stays_dense(self):
        other = pt.matrix("other", shape=(4, 5))
        out = other / self.written

        result = RewriteTester([self.value, other], [out])

        result.assert_graph(out)

    def test_set_and_inc_at_repeated_positions_keep_their_values(self):
        repeated = self.zeros[self.repeated_rows, self.columns]
        condition = pt.matrix("condition", shape=(4, 5), dtype="bool")
        out = pt.switch(condition, repeated.set(self.value), repeated.inc(self.value))

        result = RewriteTester([self.value, condition], [out])

        result.assert_graph(out)
        result.assert_eval(self.value_array, np.zeros((4, 5), dtype=bool))

    def test_switch_of_write_broadcast_along_other_write_keeps_its_values(self):
        positions = pt.constant(np.array([0, 0])), pt.constant(np.array([1, 2]))
        value = pt.vector("value", shape=(2,))
        full_write = pt.zeros((3, 4))[positions].set(value)
        broadcast_write = pt.zeros((1, 4))[positions].set(value)
        condition = pt.matrix("condition", shape=(3, 4), dtype="bool")
        out = pt.switch(condition, full_write, broadcast_write)

        result = RewriteTester([value, condition], [out])

        result.assert_eval(np.array([1.0, 2.0]), np.zeros((3, 4), dtype=bool))

    def test_nonlinear_op_needs_positions_written_once(self):
        repeated = self.zeros[self.repeated_rows, self.columns].inc(self.value)
        out = pt.sqr(repeated)

        result = RewriteTester([self.value], [out])

        result.assert_graph(out)
        result.assert_eval(self.value_array)

    def test_input_repeated_in_product_with_repeated_positions(self):
        repeated = self.zeros[self.repeated_rows, self.columns].inc(self.value)

        result = RewriteTester([self.value], [repeated * repeated])

        result.assert_eval(self.value_array)

    def test_power_with_positive_exponent_of_unique_write(self):
        result = RewriteTester([self.value], [self.written**2.5])

        result.assert_graph(
            (self.zeros ** pt.constant(np.array([[2.5]])))[self.rows, self.columns].set(
                self.value ** pt.constant(np.array([2.5]))
            )
        )
        result.assert_eval(self.value_array)

    def test_power_with_unknown_exponent_stays_dense(self):
        exponent = pt.matrix("exponent", shape=(4, 5))
        out = self.written**exponent

        result = RewriteTester([self.value, exponent], [out])

        result.assert_graph(out)

    def test_nonlinear_op_of_unique_write(self):
        out = pt.sqr(self.written)

        result = RewriteTester([self.value], [out])

        result.assert_graph(
            pt.sqr(self.zeros)[self.rows, self.columns].set(pt.sqr(self.value))
        )
        result.assert_eval(self.value_array)

    @pytest.mark.parametrize("write", ["inc", "set"])
    def test_full_sum_needs_no_zeros(self, write):
        written = getattr(self.zeros[self.rows, self.columns], write)(self.value)

        result = RewriteTester([self.value], [written.sum()])

        result.assert_graph(self.value.sum())
        result.assert_eval(self.value_array)

    def test_full_sum_of_repeated_set_keeps_write(self):
        out = self.zeros[self.repeated_rows, self.repeated_rows].set(self.value).sum()

        result = RewriteTester([self.value], [out])

        result.assert_graph(out)
        result.assert_eval(self.value_array)

    def test_full_sum_of_broadcast_value_keeps_write(self):
        written_value = pt.sqr(self.value[0])
        out = self.zeros[self.rows, self.columns].set(written_value).sum()

        result = RewriteTester([self.value], [out])

        result.assert_graph(out)
        result.assert_eval(self.value_array)

    @pytest.mark.parametrize("axis, kept", [(0, "columns"), (1, "rows")])
    def test_partial_sum(self, axis, kept):
        result = RewriteTester([self.value], [self.written.sum(axis=axis)])

        kept_write = pt.zeros(self.written.type.shape[1 - axis])[getattr(self, kept)]
        # Columns repeat, so summing over rows adds values that land in one place.
        expected = (
            kept_write.inc(self.value)
            if kept == "columns"
            else kept_write.set(self.value)
        )
        result.assert_graph(expected)
        result.assert_eval(self.value_array)

    def test_full_sum_of_dense_base(self):
        base = pt.matrix("base", shape=(4, 5))
        written = base[self.rows, self.columns].inc(self.value)

        result = RewriteTester([base, self.value], [written.sum()])

        result.assert_graph(base.sum() + self.value.sum())
        result.assert_eval(np.arange(20.0).reshape(4, 5), self.value_array)

    @pytest.mark.parametrize("axis, kept", [(0, "columns"), (1, "rows")])
    def test_partial_sum_of_dense_base(self, axis, kept):
        base = pt.matrix("base", shape=(4, 5))
        written = base[self.rows, self.columns].inc(self.value)

        result = RewriteTester([base, self.value], [written.sum(axis=axis)])

        result.assert_graph(base.sum(axis=axis)[getattr(self, kept)].inc(self.value))
        result.assert_eval(np.arange(20.0).reshape(4, 5), self.value_array)

    def test_sum_of_set_into_dense_base_keeps_write(self):
        base = pt.matrix("base", shape=(4, 5))
        written = base[self.rows, self.columns].set(self.value)
        outs = [written.sum(), written.sum(axis=0), written.sum(axis=1)]

        result = RewriteTester([base, self.value], outs)

        result.assert_graph(*outs)
        base_value = np.arange(20.0).reshape(4, 5)
        base_value[0, 1] = np.inf
        result.assert_eval(base_value, self.value_array)

    def test_partial_sum_of_repeated_set_keeps_write(self):
        out = self.zeros[self.repeated_rows, self.repeated_rows].set(self.value)
        out = out.sum(axis=0)

        result = RewriteTester([self.value], [out])

        result.assert_graph(out)
        result.assert_eval(self.value_array)

    def test_slice_write_of_static_value_is_summed(self):
        value = pt.matrix("value", shape=(3, 4))
        out = pt.zeros((6, 4))[1:4].inc(value).sum()

        result = RewriteTester([value], [out])

        result.assert_graph(value.sum())
        result.assert_eval(np.arange(12.0).reshape(3, 4))

    def test_dot_with_write_on_left(self):
        other = pt.matrix("other", shape=(5, 6))

        result = RewriteTester([self.value, other], [pt.dot(self.written, other)])

        result.assert_graph(
            pt.zeros((4, 6))[self.rows].set(self.value[:, None] * other[self.columns])
        )
        result.assert_eval(self.value_array, np.arange(30.0).reshape(5, 6))

    def test_dot_with_write_on_right(self):
        other = pt.matrix("other", shape=(6, 4))
        written = self.zeros[self.columns, self.rows].set(self.value)

        result = RewriteTester([self.value, other], [other @ written])

        result.assert_graph(
            pt.zeros((6, 5))[:, self.rows].set(other[:, self.columns] * self.value)
        )
        result.assert_eval(self.value_array, np.arange(24.0).reshape(6, 4))

    def test_dot_scattering_at_repeated_index_keeps_product(self):
        other = pt.matrix("other", shape=(6, 4))
        out = pt.dot(other, self.written)

        result = RewriteTester([self.value, other], [out])

        result.assert_graph(out)
        result.assert_eval(self.value_array, np.arange(24.0).reshape(6, 4))

    def test_dot_of_repeated_set_keeps_product(self):
        other = pt.matrix("other", shape=(5, 6))
        repeated = self.zeros[self.repeated_rows, self.repeated_rows].set(self.value)
        out = pt.dot(repeated, other)

        result = RewriteTester([self.value, other], [out])

        result.assert_graph(out)
        result.assert_eval(self.value_array, np.arange(30.0).reshape(5, 6))

    def test_index_broadcast_to_empty_selection(self):
        rows = pt.vector("rows", dtype="int64")
        columns = pt.constant(np.array([1]))
        written = self.zeros[rows, columns].inc(7.0)
        left = pt.matrix("left", shape=(6, 4))
        right = pt.matrix("right", shape=(5, 6))

        result = RewriteTester(
            [rows, left, right],
            [
                written.sum(axis=0),
                written.sum(axis=1),
                written @ right,
                left @ written,
            ],
        )

        left_value = np.arange(24.0).reshape(6, 4)
        right_value = np.arange(30.0).reshape(5, 6)
        result.assert_eval(np.array([], dtype="int64"), left_value, right_value)
        result.assert_eval(np.array([0, 3]), left_value, right_value)

    @pytest.mark.parametrize(
        "consumer",
        [
            pytest.param(lambda write: write.sum(), id="sum"),
            pytest.param(lambda write: write.sum(axis=1), id="partial_sum"),
            pytest.param(lambda write: pt.exp(write) * write, id="mul"),
            pytest.param(lambda write: write.T, id="transpose"),
        ],
    )
    def test_ignore_duplicates_with_repeated_positions_keeps_write(self, consumer):
        repeated = self.zeros[self.repeated_rows, self.columns].inc(
            self.value, ignore_duplicates=True
        )
        out = consumer(repeated)

        result = RewriteTester([self.value], [out])

        result.assert_graph(out)
        result.assert_eval(self.value_array)

    def test_ignore_duplicates_with_unique_positions_is_rewritten(self):
        unique_columns = pt.constant(np.array([1, 2, 3]))
        written = self.zeros[self.rows, unique_columns].inc(
            self.value, ignore_duplicates=True
        )

        result = RewriteTester([self.value], [written.sum()])

        result.assert_graph(self.value.sum())
        result.assert_eval(self.value_array)

    def test_full_sum_keeps_requested_dtype(self):
        value = pt.vector("value", shape=(3,), dtype="float32")
        written = pt.zeros((4, 5), dtype="float32")[self.rows, self.columns].set(value)

        result = RewriteTester([value], [written.sum(dtype="float64")])

        result.assert_graph(value.sum(dtype="float64"))
        result.assert_eval(np.array([1.0, 2.0, 3.0], dtype="float32"))

    @pytest.mark.parametrize(
        "consumer",
        [
            pytest.param(lambda write, other: write.T, id="transpose"),
            pytest.param(lambda write, other: write.sum(axis=0), id="partial_sum"),
            pytest.param(lambda write, other: pt.dot(write, other), id="dot"),
        ],
    )
    def test_dynamic_shape_without_shape_feature(self, consumer):
        n_rows, n_columns = pt.lscalar("n_rows"), pt.lscalar("n_columns")
        other = pt.matrix("other")
        written = pt.zeros((n_rows, n_columns))[self.rows, self.columns].set(self.value)
        out = consumer(written, other)

        rewritten = rewrite_graph(out, include=("canonicalize",))

        inputs = [n_rows, n_columns, self.value, other]
        values = 4, 5, self.value_array, np.arange(30.0).reshape(5, 6)
        np.testing.assert_allclose(
            function(inputs, rewritten, on_unused_input="ignore")(*values),
            function(inputs, out, on_unused_input="ignore", mode=NO_OPTIMIZATION_MODE)(
                *values
            ),
        )

    def test_diagonal_write_of_dynamic_size_sums_to_its_values(self):
        n = pt.lscalar("n")
        value = pt.vector("value")
        positions = pt.arange(n)
        out = pt.zeros((n, n))[positions, positions].inc(value).sum(axis=0)

        result = RewriteTester(
            [n, value], [out], include=("ShapeOpt", "canonicalize", "specialize")
        )

        result.assert_graph(value)
        result.assert_eval(3, np.array([1.0, 2.0, 3.0]))

    def test_transpose_of_paired_write(self):
        result = RewriteTester([self.value], [self.written.T])

        result.assert_graph(pt.zeros((5, 4))[self.columns, self.rows].set(self.value))
        result.assert_eval(self.value_array)

    def test_transpose_of_row_write(self):
        rows_value = pt.matrix("rows_value", shape=(3, 5))
        out = self.zeros[self.rows].set(rows_value).T

        result = RewriteTester([rows_value], [out])

        result.assert_graph(pt.zeros((5, 4))[:, self.rows].set(rows_value.T))
        result.assert_eval(np.arange(15.0).reshape(3, 5))

    def test_transpose_separating_advanced_indices(self):
        value = pt.matrix("value", shape=(2, 3))
        out = pt.zeros((2, 4, 5))[:, self.rows, self.columns].set(value)
        out = out.transpose(1, 0, 2)

        result = RewriteTester([value], [out])

        result.assert_graph(
            pt.zeros((4, 2, 5))[self.rows, :, self.columns].set(value.T)
        )
        result.assert_eval(np.arange(6.0).reshape(2, 3))
