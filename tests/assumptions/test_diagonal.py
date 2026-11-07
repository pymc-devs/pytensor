import numpy as np
import pytest

import pytensor.tensor as pt
from pytensor.assumptions import DIAGONAL, ConflictingAssumptionsError, FactState
from pytensor.assumptions.specify import assume
from pytensor.graph import rewrite_graph
from pytensor.graph.fg import FunctionGraph
from pytensor.tensor.math import Dot
from tests.assumptions.conftest import make_fgraph


def test_constant_identity_matrix_is_diagonal():
    """A literal Constant identity matrix is recognized as DIAGONAL via the
    Constant-data inference path. Reaches this case after constant-folding
    or ``scan_inline_invariant_constants`` collapses an ``Eye`` into a bare
    ``Constant``."""
    c = pt.constant(np.eye(5))
    _, af = make_fgraph(c)
    assert af.check(c, DIAGONAL)


def test_constant_non_diagonal_matrix_is_false():
    c = pt.constant(np.ones((5, 5)))
    _, af = make_fgraph(c)
    assert af.get(c, DIAGONAL) == FactState.FALSE


def test_constant_batched_diagonal_matrix_is_diagonal():
    data = np.broadcast_to(np.eye(4), (3, 4, 4)).copy()
    c = pt.constant(data)
    _, af = make_fgraph(c)
    assert af.check(c, DIAGONAL)


def test_constant_batched_partial_diagonal_is_false():
    """If any batch slice has off-diagonal entries, the whole tensor is NOT DIAGONAL."""
    data = np.broadcast_to(np.eye(4), (3, 4, 4)).copy()
    data[1, 0, 1] = 1.0
    c = pt.constant(data)
    _, af = make_fgraph(c)
    assert af.get(c, DIAGONAL) == FactState.FALSE


def test_constant_nonsquare_matrix_is_false():
    c = pt.constant(np.zeros((4, 5)))
    _, af = make_fgraph(c)
    assert af.get(c, DIAGONAL) == FactState.FALSE


@pytest.mark.parametrize(
    "data", [np.arange(5), np.array(3.0)], ids=["1d_vector", "0d_scalar"]
)
def test_constant_sub_matrix_ndim_is_false(data):
    """A scalar or vector is not a matrix, so it is not a diagonal matrix."""
    c = pt.constant(data)
    _, af = make_fgraph(c)
    assert af.get(c, DIAGONAL) == FactState.FALSE


@pytest.mark.parametrize(
    "shape, expected",
    [
        ((1, 1), FactState.TRUE),
        ((3, 1, 1), FactState.TRUE),
        ((1, None), FactState.UNKNOWN),
        ((1,), FactState.UNKNOWN),
    ],
    ids=["matrix", "batched", "partially_static", "vector"],
)
def test_static_unit_matrix_is_diagonal(shape, expected):
    """A matrix whose last two axes are statically (1, 1) has no off-diagonal entries,
    whatever produced it."""
    x = pt.tensor("x", shape=shape)
    y = pt.exp(x)
    _, af = make_fgraph(y)
    assert af.get(x, DIAGONAL) == expected
    assert af.get(y, DIAGONAL) == expected


def test_static_unit_matrix_declared_not_diagonal_raises():
    x = assume(pt.tensor("x", shape=(1, 1)), diagonal=False)
    _, af = make_fgraph(x)
    with pytest.raises(ConflictingAssumptionsError):
        af.get(x, DIAGONAL)


def test_dot_of_constant_eye_reduces():
    """End-to-end: ``Dot(Constant(eye), x)`` reduces via ``dot_diag_to_elemwise``
    once the Constant-DIAGONAL inference recovers the structural property that
    constant-folding stripped from the original ``Eye`` Op."""
    x = pt.matrix("x", shape=(5, 1))
    y = pt.constant(np.eye(5)) @ x
    fg = FunctionGraph([x], [y], clone=True)
    rewrite_graph(fg, include=("canonicalize",))
    # Reduces to leaf -- no Dot remains.
    assert not any(isinstance(n.op, Dot) for n in fg.toposort())


def test_cholesky_of_diagonal_is_diagonal():
    v = pt.vector("v", shape=(3,))
    L = pt.linalg.cholesky(pt.diag(v), lower=True)
    _, af = make_fgraph(L)
    assert af.check(L, DIAGONAL)


@pytest.mark.parametrize(
    "matrix_fn", [pt.linalg.inv, pt.linalg.sqrtm], ids=["inv", "sqrtm"]
)
def test_matrix_function_propagates_diagonal(matrix_fn):
    x = pt.matrix("x", shape=(3, 3))
    x_diag = assume(x, diagonal=True)
    out = matrix_fn(x_diag)
    _, af = make_fgraph(out)
    assert af.check(out, DIAGONAL)


def test_pinv_propagates_diagonal():
    x = pt.matrix("x", shape=(3, 3))
    x_diag = assume(x, diagonal=True)
    px = pt.linalg.pinv(x_diag)
    _, af = make_fgraph(px)
    assert af.check(px, DIAGONAL)


def test_block_diag_of_diagonal_blocks_is_diagonal():
    bd = pt.linalg.block_diag(pt.eye(3), pt.eye(4))
    _, af = make_fgraph(bd)
    assert af.check(bd, DIAGONAL)


def test_block_diag_of_generic_blocks_is_unknown():
    x = pt.matrix("x", shape=(3, 3))
    y = pt.matrix("y", shape=(4, 4))
    bd = pt.linalg.block_diag(x, y)
    _, af = make_fgraph(bd)
    assert af.get(bd, DIAGONAL) == FactState.UNKNOWN


def test_kron_of_eyes_is_diagonal():
    k = pt.linalg.kron(pt.eye(3), pt.eye(4))
    _, af = make_fgraph(k)
    assert af.check(k, DIAGONAL)


def test_kron_with_generic_input_not_diagonal():
    x = pt.matrix("x", shape=(3, 3))
    k = pt.linalg.kron(x, pt.eye(4))
    _, af = make_fgraph(k)
    assert af.get(k, DIAGONAL) == FactState.UNKNOWN


def test_matmul_diagonal_diagonal_is_diagonal():
    y = pt.eye(5) @ pt.diag(pt.ones(5))
    _, af = make_fgraph(y)
    assert af.check(y, DIAGONAL)


def test_matmul_diagonal_generic_is_unknown():
    x = pt.matrix("x", shape=(5, 5))
    y = pt.eye(5) @ x
    _, af = make_fgraph(y)
    assert af.get(y, DIAGONAL) == FactState.UNKNOWN


@pytest.mark.parametrize("transpose_first", [False, True], ids=["xxh", "xhx"])
@pytest.mark.parametrize(
    "dtype, conjugate, expected",
    [
        ("float64", False, FactState.TRUE),
        ("complex128", True, FactState.TRUE),
        ("complex128", False, FactState.UNKNOWN),
    ],
    ids=["real", "complex_conj_transpose", "complex_transpose"],
)
def test_dot_orthogonal_xxt_is_diagonal(dtype, conjugate, expected, transpose_first):
    x = pt.matrix("x", dtype=dtype)
    x_orth = assume(x, orthogonal=True)
    x_t = x_orth.conj().T if conjugate else x_orth.T
    y = pt.dot(x_t, x_orth) if transpose_first else pt.dot(x_orth, x_t)
    _, af = make_fgraph(y)
    assert af.get(y, DIAGONAL) == expected


class TestSubtensorDiagonalPreservation:
    def test_set_diagonal_entries(self):
        d = pt.eye(5)
        idx = pt.arange(5)
        v = pt.vector("v", shape=(5,))
        y = pt.set_subtensor(d[idx, idx], v)
        _, af = make_fgraph(y)
        assert af.check(y, DIAGONAL)

    def test_inc_diagonal_entries(self):
        d = pt.eye(5)
        idx = pt.arange(5)
        v = pt.vector("v", shape=(5,))
        y = pt.inc_subtensor(d[idx, idx], v)
        _, af = make_fgraph(y)
        assert af.check(y, DIAGONAL)

    def test_set_scalar_diagonal_entry(self):
        d = pt.eye(5)
        i = pt.iscalar("i")
        y = rewrite_graph(pt.set_subtensor(d[i, i], 1.0), include=["merge"])
        _, af = make_fgraph(y)
        assert af.check(y, DIAGONAL)

    def test_set_batched_diagonal_entries(self):
        x = pt.tensor("x", shape=(3, 5, 5))
        idx = pt.arange(5)
        v = pt.matrix("v", shape=(3, 5))
        y = pt.set_subtensor(assume(x, diagonal=True)[:, idx, idx], v)
        _, af = make_fgraph(y)
        assert af.check(y, DIAGONAL)

    def test_set_off_diagonal_entries_is_unknown(self):
        d = pt.eye(5)
        v = pt.vector("v", shape=(5,))
        y = pt.set_subtensor(d[pt.arange(5), pt.arange(1, 6)], v)
        _, af = make_fgraph(y)
        assert af.get(y, DIAGONAL) == FactState.UNKNOWN

    def test_non_diagonal_base_is_unknown(self):
        x = pt.matrix("x", shape=(5, 5))
        v = pt.vector("v", shape=(5,))
        y = pt.set_subtensor(x[pt.arange(5), pt.arange(5)], v)
        _, af = make_fgraph(y)
        assert af.get(y, DIAGONAL) == FactState.UNKNOWN


def test_transpose_preserves_diagonal():
    e = pt.eye(5)
    _, af = make_fgraph(e.T)
    assert af.check(e.T, DIAGONAL)


def test_expand_dims_preserves_diagonal():
    e = pt.eye(5)
    e3d = e.dimshuffle("x", 0, 1)
    _, af = make_fgraph(e3d)
    assert af.check(e3d, DIAGONAL)


def test_transpose_of_generic_matrix_is_unknown():
    x = pt.matrix("x", shape=(3, 3))
    xT = x.T
    _, af = make_fgraph(xT)
    assert af.get(xT, DIAGONAL) == FactState.UNKNOWN


class TestElemwiseAssumptions:
    def test_mul_diagonal_by_anything_is_diagonal(self):
        x = pt.matrix("x", shape=(5, 5))
        y = pt.eye(5) * x
        _, af = make_fgraph(y)
        assert af.check(y, DIAGONAL)

    def test_add_diagonal_plus_diagonal(self):
        y = pt.eye(5) + pt.diag(pt.ones(5))
        _, af = make_fgraph(y)
        assert af.check(y, DIAGONAL)

    def test_add_diagonal_plus_generic_is_unknown(self):
        x = pt.matrix("x", shape=(5, 5))
        y = pt.eye(5) + x
        _, af = make_fgraph(y)
        assert not af.check(y, DIAGONAL)

    def test_sub_diagonal_minus_diagonal(self):
        y = pt.eye(5) - pt.diag(pt.ones(5))
        _, af = make_fgraph(y)
        assert af.check(y, DIAGONAL)

    def test_truediv_diagonal_over_anything_is_diagonal(self):
        x = pt.matrix("x", shape=(5, 5))
        y = pt.eye(5) / x
        _, af = make_fgraph(y)
        assert af.check(y, DIAGONAL)

    def test_truediv_anything_over_diagonal_is_unknown(self):
        x = pt.matrix("x", shape=(5, 5))
        y = x / pt.eye(5)
        _, af = make_fgraph(y)
        assert not af.check(y, DIAGONAL)

    @pytest.mark.parametrize(
        "transform",
        [
            pytest.param(lambda d: -d, id="neg"),
            pytest.param(lambda d: abs(d), id="abs"),
            pytest.param(lambda d: d**2, id="pow2"),
        ],
    )
    def test_zero_preserving_unary_preserves_diagonal(self, transform):
        y = transform(pt.eye(5))
        _, af = make_fgraph(y)
        assert af.check(y, DIAGONAL)


@pytest.mark.parametrize(
    "other, expected",
    [
        pytest.param(pt.diag(pt.vector("e", shape=(3,))), True, id="diagonal"),
        pytest.param(pt.as_tensor(0.0), True, id="zero"),
        pytest.param(pt.as_tensor(1.0), False, id="nonzero_scalar"),
        pytest.param(pt.matrix("m", shape=(3, 3)), False, id="unknown"),
    ],
)
def test_switch_of_diagonal_branches(other, expected):
    condition = pt.matrix("condition", shape=(3, 3), dtype="bool")
    y = pt.switch(condition, pt.diag(pt.vector("d", shape=(3,))), other)

    _, af = make_fgraph(y)
    assert bool(af.check(y, DIAGONAL)) is expected
