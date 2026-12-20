import pytest

import pytensor.tensor as pt
from pytensor.assumptions import (
    DIAGONAL,
    LOWER_TRIANGULAR,
    UPPER_TRIANGULAR,
    FactState,
)
from pytensor.assumptions.specify import assume
from pytensor.tensor.basic import alloc_diag
from tests.assumptions.conftest import make_fgraph


@pytest.mark.parametrize(
    "offset, lower, upper, diagonal",
    [
        (0, FactState.TRUE, FactState.TRUE, FactState.TRUE),
        (1, FactState.FALSE, FactState.TRUE, FactState.FALSE),
        (-1, FactState.TRUE, FactState.FALSE, FactState.FALSE),
        (2, FactState.FALSE, FactState.TRUE, FactState.FALSE),
        (-2, FactState.TRUE, FactState.FALSE, FactState.FALSE),
    ],
)
def test_alloc_diag_offset_triangular(offset, lower, upper, diagonal):
    v = pt.ones(5)
    d = alloc_diag(v, offset=offset, axis1=0, axis2=1)
    _, af = make_fgraph(d)
    assert af.get(d, LOWER_TRIANGULAR) == lower
    assert af.get(d, UPPER_TRIANGULAR) == upper
    assert af.get(d, DIAGONAL) == diagonal


@pytest.mark.parametrize(
    "lower, expected_true, expected_false",
    [
        (True, LOWER_TRIANGULAR, UPPER_TRIANGULAR),
        (False, UPPER_TRIANGULAR, LOWER_TRIANGULAR),
    ],
)
def test_cholesky_triangularity(lower, expected_true, expected_false):
    x = pt.matrix("x", shape=(3, 3))
    L = pt.linalg.cholesky(x, lower=lower)
    _, af = make_fgraph(L)
    assert af.check(L, expected_true)
    assert not af.check(L, expected_false)


@pytest.mark.parametrize(
    "matrix_fn", [pt.linalg.inv, pt.linalg.sqrtm], ids=["inv", "sqrtm"]
)
def test_matrix_function_propagates_lower_triangular(matrix_fn):
    x = pt.matrix("x", shape=(3, 3))
    x_lower = assume(x, lower_triangular=True)
    out = matrix_fn(x_lower)
    _, af = make_fgraph(out)
    assert af.check(out, LOWER_TRIANGULAR)


@pytest.mark.parametrize("key", [LOWER_TRIANGULAR, UPPER_TRIANGULAR])
def test_kron_of_eyes_is_triangular(key):
    k = pt.linalg.kron(pt.eye(3), pt.eye(4))
    _, af = make_fgraph(k)
    assert af.check(k, key)


@pytest.mark.parametrize(
    "eye_args, lower, upper",
    [
        pytest.param((5, 5, 0), FactState.TRUE, FactState.TRUE, id="identity"),
        pytest.param((5, 5, -1), FactState.TRUE, FactState.FALSE, id="subdiagonal"),
        pytest.param((5, 5, 2), FactState.FALSE, FactState.TRUE, id="superdiagonal"),
        pytest.param((5, 3, 0), FactState.TRUE, FactState.TRUE, id="nonsquare"),
    ],
)
def test_eye_triangularity_follows_offset(eye_args, lower, upper):
    """Eye is lower-triangular iff its diagonal sits on or below the main one,
    upper-triangular iff on or above -- regardless of whether it is square."""
    e = pt.eye(*eye_args)
    _, af = make_fgraph(e)
    assert af.get(e, LOWER_TRIANGULAR) == lower
    assert af.get(e, UPPER_TRIANGULAR) == upper


def test_eye_symbolic_offset_is_unknown():
    k = pt.iscalar("k")
    e = pt.eye(5, 5, k)
    _, af = make_fgraph(e)
    assert af.get(e, LOWER_TRIANGULAR) == FactState.UNKNOWN
    assert af.get(e, UPPER_TRIANGULAR) == FactState.UNKNOWN


class TestTriangularElemwiseAssumptions:
    @pytest.mark.parametrize("key", [LOWER_TRIANGULAR, UPPER_TRIANGULAR])
    @pytest.mark.parametrize(
        "build, expected",
        [
            pytest.param(lambda a, b: a + b, True, id="add"),
            pytest.param(lambda a, b: a - b, True, id="sub"),
            pytest.param(lambda a, b: a * b, True, id="mul"),
            pytest.param(lambda a, b: 2.0 * a, True, id="scalar_mul"),
            pytest.param(lambda a, b: -a, True, id="neg"),
            pytest.param(lambda a, b: a**3, True, id="pow_const"),
            pytest.param(lambda a, b: pt.exp(a), False, id="non_zero_preserving_unary"),
        ],
    )
    def test_elemwise_propagation(self, key, build, expected):
        kwarg = {key.name: True}
        x = pt.matrix("x", shape=(5, 5))
        y = pt.matrix("y", shape=(5, 5))
        a = assume(x, **kwarg)
        b = assume(y, **kwarg)
        z = build(a, b)
        _, af = make_fgraph(z)
        assert af.check(z, key) is expected


@pytest.mark.parametrize("mode", ["full", "economic"])
def test_qr_r_is_upper_triangular(mode):
    x = pt.matrix("x", shape=(3, 3))
    Q, R = pt.linalg.qr(x, mode=mode)
    _, af = make_fgraph(Q, R)
    assert af.check(R, UPPER_TRIANGULAR)
    assert af.get(R, LOWER_TRIANGULAR) == FactState.UNKNOWN
    assert af.get(Q, UPPER_TRIANGULAR) == FactState.UNKNOWN


@pytest.mark.parametrize(
    "output, expected",
    [("complex", True), ("real", False)],
)
def test_schur_t_is_upper_triangular_only_for_complex(output, expected):
    # Complex Schur form is upper-triangular; real Schur form is only
    # quasi-upper-triangular (2x2 blocks), so it is not claimed.
    x = pt.matrix("x", shape=(3, 3))
    T, Z = pt.linalg.schur(x, output=output)
    _, af = make_fgraph(T, Z)
    assert af.check(T, UPPER_TRIANGULAR) is expected
    assert af.get(Z, UPPER_TRIANGULAR) == FactState.UNKNOWN


@pytest.mark.parametrize(
    "output, aa_expected",
    [("complex", True), ("real", False)],
)
def test_qz_bb_is_upper_triangular_and_aa_only_for_complex(output, aa_expected):
    # Real QZ gives a quasi-upper-triangular AA (2x2 blocks), so it is not claimed.
    a = pt.matrix("a", shape=(3, 3))
    b = pt.matrix("b", shape=(3, 3))
    AA, BB, Q, Z = pt.linalg.qz(a, b, output=output)
    _, af = make_fgraph(AA, BB, Q, Z)
    assert af.check(AA, UPPER_TRIANGULAR) is aa_expected
    assert af.check(BB, UPPER_TRIANGULAR)
    assert af.get(Q, UPPER_TRIANGULAR) == FactState.UNKNOWN
    assert af.get(Z, UPPER_TRIANGULAR) == FactState.UNKNOWN


def test_lu_l_is_lower_and_u_is_upper_triangular():
    x = pt.matrix("x", shape=(3, 3))
    P, L, U = pt.linalg.lu(x)
    _, af = make_fgraph(P, L, U)
    assert af.check(L, LOWER_TRIANGULAR)
    assert af.check(U, UPPER_TRIANGULAR)
    assert af.get(L, UPPER_TRIANGULAR) == FactState.UNKNOWN
    assert af.get(U, LOWER_TRIANGULAR) == FactState.UNKNOWN
    assert af.get(P, LOWER_TRIANGULAR) == FactState.UNKNOWN


def test_lu_permute_l_pl_is_not_lower_triangular():
    # With permute_l=True the outputs are (PL, U); PL is the product of a
    # permutation and a unit-lower-triangular matrix, so it is not claimed.
    x = pt.matrix("x", shape=(3, 3))
    PL, U = pt.linalg.lu(x, permute_l=True)
    _, af = make_fgraph(PL, U)
    assert af.get(PL, LOWER_TRIANGULAR) == FactState.UNKNOWN
    assert af.check(U, UPPER_TRIANGULAR)


class TestMatrixTransposeFlipsTriangle:
    """Matrix transpose maps lower-triangular to upper-triangular and vice versa."""

    @pytest.mark.parametrize(
        "asserted_value, expected",
        [(True, FactState.TRUE), (False, FactState.FALSE)],
        ids=["true", "false"],
    )
    @pytest.mark.parametrize(
        "asserted, flipped",
        [
            (LOWER_TRIANGULAR, UPPER_TRIANGULAR),
            (UPPER_TRIANGULAR, LOWER_TRIANGULAR),
        ],
    )
    def test_transpose_flips_triangle(
        self, asserted, flipped, asserted_value, expected
    ):
        x = pt.matrix("x", shape=(4, 4))
        x_tagged = assume(x, **{asserted.name: asserted_value})
        y = x_tagged.T
        _, af = make_fgraph(y)
        assert af.get(y, flipped) == expected
        assert af.get(y, asserted) == FactState.UNKNOWN

    @pytest.mark.parametrize(
        "asserted_value, expected",
        [(True, FactState.TRUE), (False, FactState.FALSE)],
        ids=["true", "false"],
    )
    @pytest.mark.parametrize(
        "asserted, flipped",
        [
            (LOWER_TRIANGULAR, UPPER_TRIANGULAR),
            (UPPER_TRIANGULAR, LOWER_TRIANGULAR),
        ],
    )
    def test_batched_transpose_flips_triangle(
        self, asserted, flipped, asserted_value, expected
    ):
        x = pt.tensor("x", shape=(2, 3, 4, 4))
        x_tagged = assume(x, **{asserted.name: asserted_value})
        y = x_tagged.mT
        _, af = make_fgraph(y)
        assert af.get(y, flipped) == expected
        assert af.get(y, asserted) == FactState.UNKNOWN

    @pytest.mark.parametrize("key", [LOWER_TRIANGULAR, UPPER_TRIANGULAR])
    def test_double_transpose_recovers_triangle(self, key):
        # Exercises the cross-key inference chain: the first transpose flips
        # via a feature.check on the input, and the second transpose flips
        # back via a feature.check on the freshly-inferred intermediate.
        x = pt.matrix("x", shape=(4, 4))
        x_tagged = assume(x, **{key.name: True})
        y = x_tagged.T.T
        _, af = make_fgraph(y)
        assert af.check(y, key)


def test_lu_solve_factor_is_unknown_triangular():
    # solve_triangular reads one triangle of the packed LU factor, so it promises nothing
    a, b = pt.matrix("a"), pt.matrix("b")
    lu, pivots = pt.linalg.lu_factor(a)
    _, af = make_fgraph(pt.linalg.lu_solve((lu, pivots), b))
    assert af.get(lu, LOWER_TRIANGULAR) == FactState.UNKNOWN
    assert af.get(lu, UPPER_TRIANGULAR) == FactState.UNKNOWN


@pytest.mark.parametrize("key", [LOWER_TRIANGULAR, UPPER_TRIANGULAR])
def test_block_diag_rectangular_inputs_not_triangular(key):
    x = pt.matrix("x", dtype="float64", shape=(3, 2))
    bd = pt.linalg.block_diag(pt.eye(1, 2), x * pt.eye(3, 2))
    _, af = make_fgraph(bd)
    assert af.get(bd, key) == FactState.UNKNOWN

    # Unknown-shape blocks could be rectangular at runtime, so stay UNKNOWN
    u = assume(pt.matrix("u"), **{key.name: True})
    v = assume(pt.matrix("v"), **{key.name: True})
    bd_dyn = pt.linalg.block_diag(u, v)
    _, af_dyn = make_fgraph(bd_dyn)
    assert af_dyn.get(bd_dyn, key) == FactState.UNKNOWN

    # Provably square blocks still propagate triangularity
    s1 = assume(pt.matrix("s1", shape=(2, 2)), **{key.name: True})
    s2 = assume(pt.matrix("s2", shape=(3, 3)), **{key.name: True})
    bd_sq = pt.linalg.block_diag(s1, s2)
    _, af_sq = make_fgraph(bd_sq)
    assert af_sq.check(bd_sq, key)


@pytest.mark.parametrize("key", [LOWER_TRIANGULAR, UPPER_TRIANGULAR])
def test_kron_rectangular_inputs_not_triangular(key):
    k = pt.linalg.kron(pt.eye(3, 2), pt.eye(2, 3))
    _, af = make_fgraph(k)
    assert af.get(k, key) == FactState.UNKNOWN

    k_mixed = pt.linalg.kron(pt.eye(2), pt.eye(2, 3))
    _, af_mixed = make_fgraph(k_mixed)
    assert af_mixed.get(k_mixed, key) == FactState.UNKNOWN

    s1 = assume(pt.matrix("s1", shape=(2, 2)), **{key.name: True})
    s2 = assume(pt.matrix("s2", shape=(3, 3)), **{key.name: True})
    k_sq = pt.linalg.kron(s1, s2)
    _, af_sq = make_fgraph(k_sq)
    assert af_sq.check(k_sq, key)


def test_solve_with_rectangular_block_diag_and_kron_not_rewritten_triangular():
    import numpy as np

    import pytensor
    from pytensor.compile.mode import Mode

    x = pt.matrix("x", dtype="float64", shape=(3, 2))
    a = pt.eye(4) + pt.linalg.block_diag(pt.eye(1, 2), x * pt.eye(3, 2))
    sol_bd = pt.linalg.solve(a, pt.ones(4))
    f_ref = pytensor.function([x], sol_bd, mode=Mode("py", None))
    f_opt = pytensor.function([x], sol_bd, mode=Mode("py", "fast_run"))
    val = np.ones((3, 2))
    np.testing.assert_allclose(f_opt(val), f_ref(val))

    k = pt.eye(6) + pt.linalg.kron(pt.eye(3, 2), pt.eye(2, 3))
    sol_k = pt.linalg.solve(k, pt.ones(6))
    fk_ref = pytensor.function([], sol_k, mode=Mode("py", None))
    fk_opt = pytensor.function([], sol_k, mode=Mode("py", "fast_run"))
    np.testing.assert_allclose(fk_opt(), fk_ref())
