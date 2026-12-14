import numpy as np
import pytest
import scipy

import pytensor
import pytensor.tensor as pt
from pytensor import In, config
from pytensor.tensor.blockwise import Blockwise, BlockwiseWithCoreShape
from pytensor.tensor.linalg.decomposition.cholesky import Cholesky, cholesky
from pytensor.tensor.linalg.decomposition.eigen import (
    Eigh,
    Eigvalsh,
    eig,
    eigh,
    eigvalsh,
)
from pytensor.tensor.linalg.decomposition.lu import (
    LU,
    LUFactor,
    lu,
    lu_factor,
    pivot_to_permutation,
)
from pytensor.tensor.linalg.decomposition.qr import QR, qr
from pytensor.tensor.linalg.decomposition.schur import qz, schur
from pytensor.tensor.linalg.decomposition.svd import SVD, svd
from tests.link.numba.test_basic import compare_numba_and_py, numba_inplace_mode


pytestmark = pytest.mark.filterwarnings("error")

numba = pytest.importorskip("numba")

floatX = config.floatX

rng = np.random.default_rng(42849)


@pytest.mark.parametrize("input_dtype", ["int64", "float64", "complex128"])
@pytest.mark.parametrize("symmetric", [True, False], ids=["symmetric", "general"])
def test_Eig(input_dtype, symmetric):
    x = pt.matrix("x", dtype=input_dtype)
    if x.type.numpy_dtype.kind in "fc":
        x_val = rng.normal(size=(3, 3)).astype(input_dtype)
    else:
        x_val = rng.integers(1, 10, size=(3, 3)).astype("int64")

    if symmetric:
        x_val = x_val + x_val.T

    def assert_fn(x, y):
        # eig can return equivalent values with some sign flips depending on impl
        np.testing.assert_allclose(np.abs(x), np.abs(y), strict=True)

    g = eig(x)
    _, [eigen_values, eigen_vectors] = compare_numba_and_py(
        graph_inputs=[x],
        graph_outputs=g,
        test_inputs=[x_val],
        assert_fn=assert_fn,
    )
    # Check eig is correct
    np.testing.assert_allclose(
        x_val @ eigen_vectors,
        eigen_vectors @ np.diag(eigen_values),
        atol=1e-7,
        rtol=1e-5,
    )


@pytest.mark.parametrize("lower", [True, False], ids=lambda x: f"lower={x}")
@pytest.mark.parametrize(
    "overwrite_a", [False, True], ids=["no_overwrite", "overwrite_a"]
)
@pytest.mark.parametrize("driver", ["evr", "evd"], ids=lambda x: f"driver={x}")
def test_Eigh(lower, overwrite_a, driver):
    x = pt.dmatrix()
    # With this seed, factoring the other triangle flips eigenvector signs in every case.
    rng = np.random.default_rng(1)
    test_x = rng.random(size=(3, 3))
    test_x = test_x.T @ test_x
    g = Eigh(lower=lower, overwrite_a=overwrite_a, driver=driver)(x)

    fn, res = compare_numba_and_py(
        [In(x, mutable=overwrite_a)],
        g,
        [test_x],
        numba_mode=numba_inplace_mode,
        inplace=True,
    )

    op = fn.maker.fgraph.outputs[0].owner.op
    assert isinstance(op, Eigh)
    assert op.destroy_map == ((0,) if overwrite_a else ())
    assert op.view_map == ({1: [0]} if overwrite_a and driver == "evd" else {})

    val_f_contig = np.copy(test_x, order="F")
    res_f_contig = fn(val_f_contig)
    for x, x_f_contig in zip(res, res_f_contig, strict=True):
        np.testing.assert_allclose(x_f_contig, x)
    assert (test_x == val_f_contig).all() == (not overwrite_a)

    val_c_contig = np.copy(test_x, order="C")
    res_c_contig = fn(val_c_contig)
    for x, x_c_contig in zip(res, res_c_contig, strict=True):
        np.testing.assert_allclose(x_c_contig, x)
    assert (test_x == val_c_contig).all() == (not overwrite_a)

    val_not_contig = np.repeat(test_x, 2, axis=0)[::2]
    res_not_contig = fn(val_not_contig)
    for x, x_not_contig in zip(res, res_not_contig, strict=True):
        np.testing.assert_allclose(x_not_contig, x)
    np.testing.assert_allclose(val_not_contig, test_x)


def test_eigvalsh_overwrites_both():
    a, b = pt.dmatrices("a", "b")
    a_val = np.array([[4.0, 1.0], [1.0, 2.0]], order="F")
    b_val = np.array([[3.0, 0.5], [0.5, 2.0]], order="F")
    fn, expected = compare_numba_and_py(
        [In(a, mutable=True), In(b, mutable=True)],
        eigvalsh(a, b),
        [a_val, b_val],
        numba_mode=numba_inplace_mode,
        inplace=True,
    )

    op = fn.maker.fgraph.outputs[0].owner.op
    assert isinstance(op, Eigvalsh)
    assert op.destroy_map == (0, 1)
    assert not op.output_aliases
    work_a, work_b = a_val.copy(order="F"), b_val.copy(order="F")
    np.testing.assert_allclose(fn(work_a, work_b), expected)
    assert not np.array_equal(work_a, a_val)
    assert not np.array_equal(work_b, b_val)


@pytest.mark.parametrize("lower", [True, False], ids=lambda x: f"lower={x}")
@pytest.mark.parametrize(
    "overwrite_a, overwrite_b",
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["no_overwrite", "overwrite_a", "overwrite_b", "overwrite_both"],
)
def test_Eigh_generalized(lower, overwrite_a, overwrite_b):
    A = pt.dmatrix("A")
    B = pt.dmatrix("B")
    # With this seed, factoring the other triangle flips eigenvector signs in every case.
    rng = np.random.default_rng(1)
    A_val = rng.random(size=(3, 3))
    A_val = A_val.T @ A_val
    B_val = rng.random(size=(3, 3))
    B_val = B_val.T @ B_val + 3 * np.eye(3)
    g = eigh(A, B, lower=lower)

    fn, res = compare_numba_and_py(
        [In(A, mutable=overwrite_a), In(B, mutable=overwrite_b)],
        g,
        [A_val, B_val],
        numba_mode=numba_inplace_mode,
        inplace=True,
    )

    op = fn.maker.fgraph.outputs[0].owner.op
    assert isinstance(op, Eigh)
    expected = ((0,) if overwrite_a else ()) + ((1,) if overwrite_b else ())
    assert op.destroy_map == expected
    assert op.view_map == ({1: [0]} if overwrite_a else {})

    A_val_f_contig = np.copy(A_val, order="F")
    B_val_f_contig = np.copy(B_val, order="F")
    res_f_contig = fn(A_val_f_contig, B_val_f_contig)
    for x, x_f_contig in zip(res, res_f_contig, strict=True):
        np.testing.assert_allclose(x_f_contig, x)
    assert (A_val == A_val_f_contig).all() == (not overwrite_a)
    assert (B_val == B_val_f_contig).all() == (not overwrite_b)

    A_val_c_contig = np.copy(A_val, order="C")
    B_val_c_contig = np.copy(B_val, order="C")
    res_c_contig = fn(A_val_c_contig, B_val_c_contig)
    for x, x_c_contig in zip(res, res_c_contig, strict=True):
        np.testing.assert_allclose(x_c_contig, x)
    assert (A_val == A_val_c_contig).all() == (not overwrite_a)
    assert (B_val == B_val_c_contig).all() == (not overwrite_b)

    A_val_not_contig = np.repeat(A_val, 2, axis=0)[::2]
    B_val_not_contig = np.repeat(B_val, 2, axis=0)[::2]
    res_not_contig = fn(A_val_not_contig, B_val_not_contig)
    for x, x_not_contig in zip(res, res_not_contig, strict=True):
        np.testing.assert_allclose(x_not_contig, x)
    np.testing.assert_allclose(A_val_not_contig, A_val)
    np.testing.assert_allclose(B_val_not_contig, B_val)


def test_Eigh_integer_input():
    x = pt.lmatrix()
    test_x = np.array([[2, 1], [1, 3]], dtype="int64")
    g = Eigh(lower=True)(x)
    compare_numba_and_py([x], g, [test_x])


@pytest.mark.parametrize(
    "x, full_matrices, compute_uv",
    [
        ((pt.dmatrix(), rng.random(size=(3, 3)).astype("float64")), True, True),
        ((pt.dmatrix(), rng.random(size=(3, 3)).astype("float64")), False, True),
        ((pt.lmatrix(), rng.integers(1, 10, size=(3, 3)).astype("int64")), True, True),
        ((pt.lmatrix(), rng.integers(1, 10, size=(3, 3)).astype("int64")), True, False),
    ],
)
def test_SVD(x, full_matrices, compute_uv):
    x, test_x = x
    test_x = test_x.T @ test_x
    g = svd(x, full_matrices=full_matrices, compute_uv=compute_uv)

    compare_numba_and_py([x], g, [test_x])


@pytest.mark.parametrize(
    "full_matrices, compute_uv",
    [(True, True), (False, True), (True, False)],
    ids=["full_uv", "econ_uv", "no_uv"],
)
@pytest.mark.parametrize(
    "overwrite_a", [False, True], ids=["no_overwrite", "overwrite_a"]
)
@pytest.mark.parametrize("is_complex", [False, True], ids=["real", "complex"])
def test_SVD_inplace(full_matrices, compute_uv, overwrite_a, is_complex):
    complex_dtype = "complex64" if floatX.endswith("32") else "complex128"
    dtype = complex_dtype if is_complex else floatX

    x = pt.matrix("x", dtype=dtype)
    outs = svd(
        x,
        full_matrices=full_matrices,
        compute_uv=compute_uv,
    )
    out_list = list(outs) if compute_uv else [outs]

    fn = pytensor.function(
        [In(x, mutable=overwrite_a)],
        out_list,
        mode=numba_inplace_mode,
        accept_inplace=True,
    )
    fn_op = fn.maker.fgraph.outputs[0].owner.op
    core_op = (
        fn_op.core_op
        if isinstance(fn_op, Blockwise | BlockwiseWithCoreShape)
        else fn_op
    )
    assert isinstance(core_op, SVD)
    assert core_op.destroyed_inputs == ((0,) if overwrite_a else ())
    assert not core_op.output_aliases

    local_rng = np.random.default_rng(0)
    val = local_rng.normal(size=(4, 4)).astype(floatX)
    if is_complex:
        val = (val + 1j * local_rng.normal(size=(4, 4)).astype(floatX)).astype(dtype)

    ref_s = np.linalg.svd(val, full_matrices=full_matrices, compute_uv=False)

    # gesdd reuses an f-contig donation. Only real singular values alone also reuse a
    # c-contig one, since they are the same for A.T.
    can_reuse_c = overwrite_a and not is_complex and not compute_uv
    ref_out = fn(np.copy(val, order="F"))

    def check(layout_val, expect_mutation):
        snapshot = np.array(layout_val)
        out = fn(layout_val)
        assert not any(np.shares_memory(value, layout_val) for value in out)
        s = out[1] if compute_uv else out[0]
        np.testing.assert_allclose(s, ref_s, atol=1e-4, rtol=1e-4)
        if compute_uv:
            U, _, Vt = out
            # Singular vector signs are arbitrary, but must not depend on layout.
            np.testing.assert_allclose(U, ref_out[0])
            np.testing.assert_allclose(Vt, ref_out[2])
            if full_matrices:
                # Pad s into the rectangular shape so we can reconstruct.
                k = s.shape[0]
                m, n = val.shape
                S_mat = np.zeros((m, n), dtype=U.dtype)
                S_mat[:k, :k] = np.diag(s.astype(U.dtype))
                recon = U @ S_mat @ Vt
            else:
                recon = (U * s.astype(U.dtype)) @ Vt
            np.testing.assert_allclose(recon, val, atol=5e-4, rtol=5e-4)
        if expect_mutation:
            assert not np.allclose(layout_val, snapshot)
        else:
            np.testing.assert_allclose(layout_val, snapshot)

    check(np.copy(val, order="F"), expect_mutation=overwrite_a)
    check(np.copy(val, order="C"), expect_mutation=can_reuse_c)
    check(np.repeat(val, 2, axis=0)[::2], expect_mutation=False)


class TestDecompositions:
    @pytest.mark.parametrize("lower", [True, False], ids=lambda x: f"lower={x}")
    @pytest.mark.parametrize(
        "overwrite_a", [False, True], ids=["no_overwrite", "overwrite_a"]
    )
    @pytest.mark.parametrize("is_complex", [True, False], ids=["complex", "real"])
    def test_cholesky(self, lower: bool, overwrite_a: bool, is_complex: bool):
        complex_dtype = "complex64" if floatX.endswith("32") else "complex128"
        dtype = complex_dtype if is_complex else floatX

        cov = pt.matrix("cov", dtype=dtype)
        chol = cholesky(cov, lower=lower)

        rng = np.random.default_rng(42)
        x = rng.normal(size=(3, 3))
        if is_complex:
            x = x + 1j * rng.normal(size=(3, 3))
        x = x.astype(dtype)
        val = np.eye(3, dtype=dtype) + x @ x.conj().T

        fn, res = compare_numba_and_py(
            [In(cov, mutable=overwrite_a)],
            [chol],
            [val],
            numba_mode=numba_inplace_mode,
            inplace=True,
        )

        op = fn.maker.fgraph.outputs[0].owner.op
        assert isinstance(op, Cholesky)
        destroy_map = op.destroy_map
        if overwrite_a:
            assert destroy_map == {0: [0]}
        else:
            assert destroy_map == {}

        val_f_contig = np.copy(val, order="F")
        res_f_contig = fn(val_f_contig)
        np.testing.assert_allclose(res_f_contig, res)
        assert (val == val_f_contig).all() == (not overwrite_a)

        val_c_contig = np.copy(val, order="C")
        res_c_contig = fn(val_c_contig)
        np.testing.assert_allclose(res_c_contig, res)
        assert (val == val_c_contig).all() == (not overwrite_a)

        val_not_contig = np.repeat(val, 2, axis=0)[::2]
        res_not_contig = fn(val_not_contig)
        np.testing.assert_allclose(res_not_contig, res)
        np.testing.assert_allclose(val_not_contig, val)

        if not overwrite_a:
            val_not_contig.flags.writeable = False
            np.testing.assert_allclose(fn(val_not_contig), res)
            np.testing.assert_array_equal(val_not_contig, val)

    def test_cholesky_raises_on_nan_input(self):
        test_value = rng.random(size=(3, 3)).astype(floatX)
        test_value[0, 0] = np.nan

        x = pt.tensor(dtype=floatX, shape=(3, 3))
        x = x.T.dot(x)
        with pytest.warns(FutureWarning):
            g = cholesky(x, check_finite=True, on_error="raise")
        f = pytensor.function([x], g, mode="NUMBA")

        with pytest.raises(
            np.linalg.LinAlgError, match=r"Matrix is not positive definite"
        ):
            f(test_value)

    @pytest.mark.parametrize("on_error", ["nan", "raise"])
    def test_cholesky_raise_on(self, on_error):
        test_value = rng.random(size=(3, 3)).astype(floatX)

        x = pt.tensor(dtype=floatX, shape=(3, 3))
        if on_error == "raise":
            with pytest.warns(FutureWarning):
                g = cholesky(x, on_error=on_error)
        else:
            g = cholesky(x, on_error=on_error)
        f = pytensor.function([x], g, mode="NUMBA")

        if on_error == "raise":
            with pytest.raises(
                np.linalg.LinAlgError,
                match=r"Matrix is not positive definite",
            ):
                f(test_value)
        else:
            assert np.all(np.isnan(f(test_value)))

    @pytest.mark.parametrize(
        "permute_l, p_indices",
        [(True, False), (False, True), (False, False)],
        ids=["PL", "p_indices", "P"],
    )
    @pytest.mark.parametrize(
        "overwrite_a", [True, False], ids=["overwrite_a", "no_overwrite"]
    )
    @pytest.mark.parametrize("complex", (False, True))
    def test_lu(self, permute_l, p_indices, overwrite_a, complex):
        shape = (5, 5)
        rng = np.random.default_rng()
        dtype = "complex128" if complex else config.floatX
        A = pt.tensor("A", shape=shape, dtype=dtype)
        if complex:
            A_val = rng.normal(size=(*shape, 2)).view(dtype=A.dtype).squeeze(-1)
        else:
            A_val = rng.normal(size=shape).astype(dtype)

        lu_outputs = lu(A, permute_l=permute_l, p_indices=p_indices)

        fn, res = compare_numba_and_py(
            [In(A, mutable=overwrite_a)],
            lu_outputs,
            [A_val],
            numba_mode=numba_inplace_mode,
            inplace=True,
        )

        op = fn.maker.fgraph.outputs[0].owner.op
        assert isinstance(op, LU)
        assert op.destroyed_inputs == ((0,) if overwrite_a else ())

        val_f_contig = np.copy(A_val, order="F")
        res_f_contig = fn(val_f_contig)
        for x, x_f_contig in zip(res, res_f_contig, strict=True):
            np.testing.assert_allclose(x, x_f_contig)
            assert not np.shares_memory(x_f_contig, val_f_contig)
        assert (A_val == val_f_contig).all() == (not overwrite_a)

        val_c_contig = np.copy(A_val, order="C")
        res_c_contig = fn(val_c_contig)
        for x, x_c_contig in zip(res, res_c_contig, strict=True):
            np.testing.assert_allclose(x, x_c_contig)
        np.testing.assert_allclose(val_c_contig, A_val)

        val_not_contig = np.repeat(A_val, 2, axis=0)[::2]
        res_not_contig = fn(val_not_contig)
        for x, x_not_contig in zip(res, res_not_contig, strict=True):
            np.testing.assert_allclose(x, x_not_contig)
        np.testing.assert_allclose(val_not_contig, A_val)

    @pytest.mark.parametrize(
        "overwrite_a", [True, False], ids=["overwrite_a", "no_overwrite"]
    )
    @pytest.mark.parametrize("complex", (False, True))
    def test_lu_factor(self, overwrite_a, complex):
        shape = (5, 5)
        rng = np.random.default_rng()

        dtype = "complex128" if complex else config.floatX
        A = pt.tensor("A", shape=shape, dtype=dtype)
        if complex:
            A_val = rng.normal(size=(*shape, 2)).view(dtype=A.dtype).squeeze(-1)
        else:
            A_val = rng.normal(size=shape).astype(dtype)

        LU_out, piv = lu_factor(A)

        fn, res = compare_numba_and_py(
            [In(A, mutable=overwrite_a)],
            [LU_out, piv],
            [A_val],
            numba_mode=numba_inplace_mode,
            inplace=True,
        )

        op = fn.maker.fgraph.outputs[0].owner.op
        assert isinstance(op, LUFactor)

        if overwrite_a:
            assert op.destroy_map == (0,)
            assert op.view_map == {0: [0]}

        val_f_contig = np.copy(A_val, order="F")
        res_f_contig = fn(val_f_contig)
        for x, x_f_contig in zip(res, res_f_contig, strict=True):
            np.testing.assert_allclose(x, x_f_contig)
        assert (A_val == val_f_contig).all() == (not overwrite_a)

        val_c_contig = np.copy(A_val, order="C")
        res_c_contig = fn(val_c_contig)
        for x, x_c_contig in zip(res, res_c_contig, strict=True):
            np.testing.assert_allclose(x, x_c_contig)
        np.testing.assert_allclose(val_c_contig, A_val)

        val_not_contig = np.repeat(A_val, 2, axis=0)[::2]
        res_not_contig = fn(val_not_contig)
        for x, x_not_contig in zip(res, res_not_contig, strict=True):
            np.testing.assert_allclose(x, x_not_contig)
        np.testing.assert_allclose(val_not_contig, A_val)

    @pytest.mark.parametrize(
        "mode, pivoting",
        [("economic", False), ("full", True), ("r", False), ("raw", True)],
        ids=["economic", "full_pivot", "r", "raw_pivot"],
    )
    @pytest.mark.parametrize(
        "overwrite_a", [False, True], ids=["overwrite_a", "no_overwrite"]
    )
    @pytest.mark.parametrize("complex", (False, True))
    def test_qr(self, mode, pivoting, overwrite_a, complex):
        shape = (5, 5)
        rng = np.random.default_rng()
        A = pt.tensor(
            "A",
            shape=shape,
            dtype="complex128" if complex else "float64",
        )
        if complex:
            A_val = rng.normal(size=(*shape, 2)).view(dtype=A.dtype).squeeze(-1)
        else:
            A_val = rng.normal(size=shape).astype(A.dtype)

        qr_outputs = qr(A, mode=mode, pivoting=pivoting)

        fn, res = compare_numba_and_py(
            [In(A, mutable=overwrite_a)],
            qr_outputs,
            [A_val],
            numba_mode=numba_inplace_mode,
            inplace=True,
        )

        op = fn.maker.fgraph.outputs[0].owner.op
        assert isinstance(op, QR)
        assert op.destroyed_inputs == ((0,) if overwrite_a else ())
        assert op.view_map == ({0: [0]} if overwrite_a and mode != "r" else {})

        val_f_contig = np.copy(A_val, order="F")
        res_f_contig = fn(val_f_contig)
        for x, x_f_contig in zip(res, res_f_contig, strict=True):
            np.testing.assert_allclose(x, x_f_contig)
        if mode in ("r", "raw"):
            assert np.shares_memory(res_f_contig[0], val_f_contig) == (
                overwrite_a and mode == "raw"
            )
        assert (A_val == val_f_contig).all() == (not overwrite_a)

        val_c_contig = np.copy(A_val, order="C")
        res_c_contig = fn(val_c_contig)
        for x, x_c_contig in zip(res, res_c_contig, strict=True):
            np.testing.assert_allclose(x, x_c_contig)
        np.testing.assert_allclose(val_c_contig, A_val)

        val_not_contig = np.repeat(A_val, 2, axis=0)[::2]
        res_not_contig = fn(val_not_contig)
        for x, x_not_contig in zip(res, res_not_contig, strict=True):
            np.testing.assert_allclose(x, x_not_contig)
        np.testing.assert_allclose(val_not_contig, A_val)

    @pytest.mark.parametrize(
        "decomp_op", (cholesky, lu, lu_factor, svd), ids=lambda x: x.__name__
    )
    def test_empty(self, decomp_op):
        x = pt.matrix("x")
        outs = decomp_op(x)
        if not isinstance(outs, tuple | list):
            outs = [outs]
        compare_numba_and_py(
            [x],
            outs,
            [np.zeros((0, 0), dtype=floatX)],
        )

    def test_cholesky_empty_non_square(self):
        x = pt.matrix("x")
        fn = pytensor.function([x], cholesky(x), mode="NUMBA")
        np.testing.assert_array_equal(
            fn(np.zeros((3, 0), dtype=floatX)), np.zeros((3, 0))
        )

    @pytest.mark.parametrize("output", ["real", "complex"], ids=lambda x: f"output_{x}")
    @pytest.mark.parametrize(
        "input_type", ["real", "complex"], ids=lambda x: f"input_{x}"
    )
    @pytest.mark.parametrize(
        "overwrite_a", [False, True], ids=["no_overwrite", "overwrite_a"]
    )
    def test_schur(self, output, input_type, overwrite_a):
        shape = (5, 5)
        requires_casting = input_type == "real" and output == "complex"

        dtype = (
            config.floatX
            if input_type == "real"
            else ("complex64" if config.floatX.endswith("32") else "complex128")
        )
        A = pt.tensor("A", shape=shape, dtype=dtype)
        T, Z = schur(A, output=output)

        rng = np.random.default_rng()
        A_val = rng.normal(size=shape).astype(dtype)

        fn, (T_res, Z_res) = compare_numba_and_py(
            [In(A, mutable=overwrite_a)],
            [T, Z],
            [A_val],
            numba_mode=numba_inplace_mode,
            inplace=True,
        )

        expected_complex_output = input_type == "complex" or output == "complex"
        assert (
            np.iscomplexobj(T_res) and np.iscomplexobj(Z_res)
        ) == expected_complex_output

        A_rebuilt = Z_res @ T_res @ Z_res.conj().T
        np.testing.assert_allclose(A_val, A_rebuilt, atol=1e-6, rtol=1e-6)

        val_f_contig = np.copy(A_val, order="F")
        T_f, Z_f = fn(val_f_contig)
        np.testing.assert_allclose(T_f, T_res, atol=1e-6)
        np.testing.assert_allclose(Z_f, Z_res, atol=1e-6)

        expect_destroy = overwrite_a and not requires_casting
        assert (A_val == val_f_contig).all() == (not expect_destroy)

        val_c_contig = np.copy(A_val, order="C")
        T_c, Z_c = fn(val_c_contig)
        np.testing.assert_allclose(T_c, T_res, atol=1e-6)
        np.testing.assert_allclose(Z_c, Z_res, atol=1e-6)
        np.testing.assert_allclose(val_c_contig, A_val)

    @pytest.mark.parametrize(
        "output, input_type, sort, return_eigenvalues",
        [
            ("real", "real", None, False),
            ("complex", "real", "lhp", True),
            ("real", "complex", "ouc", False),
            ("complex", "complex", None, True),
            ("real", "real", "iuc", True),
        ],
        ids=[
            "real_nosort",
            "real_to_complex_sort",
            "complex_sort",
            "complex_nosort_eig",
            "real_sort_eig",
        ],
    )
    def test_qz(self, output, input_type, sort, return_eigenvalues):
        shape = (5, 5)

        dtype = (
            config.floatX
            if input_type == "real"
            else ("complex64" if config.floatX.endswith("32") else "complex128")
        )
        A = pt.tensor("A", shape=shape, dtype=dtype)
        B = pt.tensor("B", shape=shape, dtype=dtype)
        outputs = qz(
            A, B, output=output, sort=sort, return_eigenvalues=return_eigenvalues
        )

        if return_eigenvalues:
            AA, BB, alpha, beta, Q, Z = outputs
            output_list = [AA, BB, alpha, beta, Q, Z]
        else:
            AA, BB, Q, Z = outputs
            output_list = [AA, BB, Q, Z]

        rng = np.random.default_rng()
        A_val = rng.normal(size=shape).astype(dtype)
        B_val = rng.normal(size=shape).astype(dtype)

        fn, res = compare_numba_and_py(
            [A, B],
            output_list,
            [A_val, B_val],
            numba_mode=numba_inplace_mode,
            inplace=True,
        )

        if return_eigenvalues:
            AA_res, BB_res, alpha_res, beta_res, Q_res, Z_res = res
        else:
            AA_res, BB_res, Q_res, Z_res = res

        expected_complex_output = input_type == "complex" or output == "complex"
        assert np.iscomplexobj(AA_res) == expected_complex_output
        assert np.iscomplexobj(BB_res) == expected_complex_output
        assert np.iscomplexobj(Q_res) == expected_complex_output
        assert np.iscomplexobj(Z_res) == expected_complex_output

        A_rebuilt = Q_res @ AA_res @ Z_res.conj().T
        B_rebuilt = Q_res @ BB_res @ Z_res.conj().T
        np.testing.assert_allclose(A_val, A_rebuilt, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(B_val, B_rebuilt, atol=1e-5, rtol=1e-5)

        A_val_f_contig = np.copy(A_val, order="F")
        B_val_f_contig = np.copy(B_val, order="F")
        res_f = fn(A_val_f_contig, B_val_f_contig)
        if return_eigenvalues:
            AA_f, BB_f, alpha_f, beta_f, Q_f, Z_f = res_f
            np.testing.assert_allclose(alpha_f, alpha_res, atol=1e-6)
            np.testing.assert_allclose(beta_f, beta_res, atol=1e-6)
        else:
            AA_f, BB_f, Q_f, Z_f = res_f
        np.testing.assert_allclose(AA_f, AA_res, atol=1e-6)
        np.testing.assert_allclose(BB_f, BB_res, atol=1e-6)
        np.testing.assert_allclose(Q_f, Q_res, atol=1e-6)
        np.testing.assert_allclose(Z_f, Z_res, atol=1e-6)

        A_val_c_contig = np.copy(A_val, order="C")
        B_val_c_contig = np.copy(B_val, order="C")
        res_c = fn(A_val_c_contig, B_val_c_contig)
        if return_eigenvalues:
            AA_c, BB_c, alpha_c, beta_c, Q_c, Z_c = res_c
            np.testing.assert_allclose(alpha_c, alpha_res, atol=1e-6)
            np.testing.assert_allclose(beta_c, beta_res, atol=1e-6)
        else:
            AA_c, BB_c, Q_c, Z_c = res_c
        np.testing.assert_allclose(AA_c, AA_res, atol=1e-6)
        np.testing.assert_allclose(BB_c, BB_res, atol=1e-6)
        np.testing.assert_allclose(Q_c, Q_res, atol=1e-6)
        np.testing.assert_allclose(Z_c, Z_res, atol=1e-6)


@pytest.mark.parametrize(
    "sort, return_eigenvalues",
    [(None, True), ("lhp", True), ("lhp", False)],
    ids=["nosort_eig", "sort_eig", "sort_noeig"],
)
def test_qz_real_float32(sort, return_eigenvalues):
    # Regression test: `ALPHAR + 1j * ALPHAI` used to upcast to complex128, which failed to unify with complex64
    A = pt.matrix("A", dtype="float32")
    B = pt.matrix("B", dtype="float32")
    outputs = qz(A, B, sort=sort, return_eigenvalues=return_eigenvalues)

    rng = np.random.default_rng(42)
    A_val = rng.normal(size=(4, 4)).astype("float32")
    B_val = rng.normal(size=(4, 4)).astype("float32")

    _, res = compare_numba_and_py(
        [A, B],
        outputs,
        [A_val, B_val],
        assert_fn=lambda x, y: np.testing.assert_allclose(x, y, atol=1e-4, rtol=1e-4),
    )
    if return_eigenvalues:
        assert res[2].dtype == "complex64"


@pytest.mark.parametrize("inverse", [True, False], ids=["p_inv", "p"])
def test_pivot_to_permutation(inverse):
    rng = np.random.default_rng(123)
    A = rng.normal(size=(5, 5)).astype(floatX)

    perm_pt = pt.vector("p", dtype="int32")
    piv_pt = pivot_to_permutation(perm_pt, inverse=inverse)
    f = pytensor.function([perm_pt], piv_pt, mode="NUMBA")

    _, piv = scipy.linalg.lu_factor(A)

    if inverse:
        p = np.arange(len(piv))
        for i in range(len(piv)):
            p[i], p[piv[i]] = p[piv[i]], p[i]
        np.testing.assert_allclose(f(piv), p)
    else:
        p, *_ = scipy.linalg.lu(A, p_indices=True)
        np.testing.assert_allclose(f(piv), p)
