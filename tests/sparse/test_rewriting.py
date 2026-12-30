import numpy as np
import pytest
import scipy as sp

import pytensor
import pytensor.sparse.math as smath
from pytensor import sparse
from pytensor.compile.mode import get_default_mode
from pytensor.configdefaults import config
from pytensor.graph.rewriting.basic import in2out
from pytensor.link.numba import NumbaLinker
from pytensor.sparse.rewriting import (
    CSMGradC,
    SamplingDotCSR,
    local_sampling_dot_csr,
    sampling_dot_csr,
    sd_csc,
)
from pytensor.tensor.basic import as_tensor_variable
from pytensor.tensor.shape import shape, specify_shape
from pytensor.tensor.type import ivector, matrix, vector
from tests import unittest_tools as utt
from tests.sparse.test_basic import random_lil


def test_local_csm_properties_csm():
    data = vector()
    indices, indptr, shape = (ivector(), ivector(), ivector())
    mode = get_default_mode()
    mode = mode.including("specialize", "local_csm_properties_csm")
    for CS, cast in [
        (sparse.CSC, sp.sparse.csc_matrix),
        (sparse.CSR, sp.sparse.csr_matrix),
    ]:
        f = pytensor.function(
            [data, indices, indptr, shape],
            sparse.csm_properties(CS(data, indices, indptr, shape)),
            mode=mode,
        )
        assert not any(
            isinstance(node.op, sparse.CSM | sparse.CSMProperties)
            for node in f.maker.fgraph.toposort()
        )
        v = cast(random_lil((10, 40), config.floatX, 3))
        f(v.data, v.indices, v.indptr, v.shape)


@pytest.mark.skipif(not config.cxx, reason="Requires a C++ compiler")
@pytest.mark.parametrize("format", ["csr", "csc"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_local_csm_grad_c(format, dtype):
    data = vector(dtype=dtype)
    indices, indptr, shape = ivector(), ivector(), ivector()
    x = sparse.CSM(format)(data, indices, indptr, shape)
    g = sparse.matrix(format, dtype=dtype)
    f = pytensor.function(
        [data, indices, indptr, shape, g], pytensor.pullback(x, data, g), mode="CVM"
    )
    assert any(isinstance(node.op, CSMGradC) for node in f.maker.fgraph.toposort())

    # Both patterns contain duplicates and unsorted indices. The second
    # segment is empty in x and the last segment is empty in g.
    grad = sp.sparse.csr_matrix(
        (np.array([1, 2, 3, 7, 8], dtype=dtype), [4, 2, 4, 1, 3], [0, 3, 5, 5]),
        shape=(3, 5),
    )
    if format == "csc":
        grad = grad.T

    # Shape and indices can be non-contiguous symbolic inputs.
    shape_val = np.repeat(np.asarray(grad.shape, dtype="int32"), 2)[::2]
    result = f(
        np.arange(6, dtype=dtype),
        np.array([1, 4, 2, 4, 0, 4], dtype="int32")[::-1],
        np.array([0, 4, 4, 6], dtype="int32"),
        shape_val,
        grad,
    )
    np.testing.assert_array_equal(
        result, np.array([4, 0, 4, 2, 0, 0], dtype=dtype), strict=True
    )


@pytest.mark.skipif(
    not pytensor.config.cxx, reason="G++ not available, so we need to skip this test."
)
@pytest.mark.skipif(
    isinstance(get_default_mode().linker, NumbaLinker),
    reason="This is a C-specific test",
)
def test_local_mul_s_d():
    for sp_format in sparse.sparse_formats:
        x = getattr(pytensor.sparse, sp_format + "_matrix")()
        y = matrix()

        # The strided transpose makes the dense operand non C-contiguous
        f = pytensor.function([x, y], smath.mul_s_d(x, y.T[::2, ::2]), mode="CVM")

        assert not any(
            isinstance(node.op, smath.MultiplySparseDense)
            for node in f.maker.fgraph.toposort()
        )

        x_value = sp.sparse.random(
            3, 4, density=0.5, format=sp_format, dtype=config.floatX, random_state=0
        )
        y_value = np.arange(48, dtype=config.floatX).reshape(8, 6)
        utt.assert_allclose(
            x_value.multiply(y_value.T[::2, ::2]).toarray(),
            f(x_value, y_value).toarray(),
        )


@pytest.mark.skipif(
    not pytensor.config.cxx, reason="G++ not available, so we need to skip this test."
)
@pytest.mark.skipif(
    isinstance(get_default_mode().linker, NumbaLinker),
    reason="This is a C-specific test",
)
def test_local_mul_s_v():
    mode = get_default_mode()
    mode = mode.including("specialize", "local_mul_s_v")

    for sp_format in ["csr"]:  # Not implemented for other format
        inputs = [getattr(pytensor.sparse, sp_format + "_matrix")(), vector()]

        f = pytensor.function(inputs, smath.mul_s_v(*inputs), mode="CVM")

        assert not any(
            isinstance(node.op, smath.MultiplySparseDenseVector)
            for node in f.maker.fgraph.toposort()
        )


@pytest.mark.skipif(
    not pytensor.config.cxx, reason="G++ not available, so we need to skip this test."
)
@pytest.mark.skipif(
    isinstance(get_default_mode().linker, NumbaLinker),
    reason="This is a C-specific test",
)
def test_local_structured_add_s_v():
    for sp_format in ["csr"]:  # Not implemented for other format
        inputs = [getattr(pytensor.sparse, sp_format + "_matrix")(), vector()]

        f = pytensor.function(inputs, smath.structured_add_s_v(*inputs), mode="CVM")

        assert not any(
            isinstance(node.op, smath.StructuredAddSparseDenseVector)
            for node in f.maker.fgraph.toposort()
        )


@pytest.mark.skipif(
    not pytensor.config.cxx, reason="G++ not available, so we need to skip this test."
)
@pytest.mark.skipif(
    isinstance(get_default_mode().linker, NumbaLinker),
    reason="This is a C-specific test",
)
def test_local_sampling_dot_csr():
    for sp_format in ["csr"]:  # Not implemented for other format
        inputs = [
            matrix(),
            matrix(),
            getattr(pytensor.sparse, sp_format + "_matrix")(),
        ]

        f = pytensor.function(inputs, smath.sampling_dot(*inputs), mode="CVM")

        if pytensor.config.blas__ldflags:
            assert not any(
                isinstance(node.op, smath.SamplingDot)
                for node in f.maker.fgraph.toposort()
            )
        else:
            # SamplingDotCSR's C implementation needs blas, so it should not
            # be inserted
            assert not any(
                isinstance(node.op, SamplingDotCSR)
                for node in f.maker.fgraph.toposort()
            )


@config.change_flags(blas__ldflags="-lblas")
def test_sampling_dot_csr_uses_pattern_shape():
    x, y = matrix("x"), matrix("y")
    p = sparse.csr_matrix("p", shape=(None, 3))
    result = utt.RewriteTester(
        [x, y, p],
        [smath.sampling_dot(x, y, p)],
        include=None,
        custom_rewrite=in2out(local_sampling_dot_csr, ignore_newtrees=True),
    )
    p_data, p_ind, p_ptr, p_shape = sparse.csm_properties(p)
    result.assert_graph(
        specify_shape(
            sparse.CSR(
                *sampling_dot_csr(x, y, p_data, p_ind, p_ptr, p_shape[1]), p_shape
            ),
            shape(p),
        )
    )


def test_local_dense_from_sparse_sparse_from_dense():
    mode = get_default_mode()
    mode = mode.including("local_dense_from_sparse_sparse_from_dense")

    m = matrix()
    for op in [pytensor.sparse.csr_from_dense, pytensor.sparse.csc_from_dense]:
        s = op(m)
        o = pytensor.sparse.dense_from_sparse(s)
        f = pytensor.function([m], o, mode=mode)
        # We should just have a deep copy.
        assert len(f.maker.fgraph.apply_nodes) == 1
        f([[1, 2], [3, 4]])


def test_sd_csc():
    A = sp.sparse.random(4, 5, density=0.60, format="csc", dtype=np.float32)
    b = np.random.random((5, 2)).astype(np.float32)
    target = A * b

    a_val = as_tensor_variable(A.data)
    a_ind = as_tensor_variable(A.indices)
    a_ptr = as_tensor_variable(A.indptr)
    nrows = as_tensor_variable(np.int32(A.shape[0]))
    b = as_tensor_variable(b)

    res = sd_csc(a_val, a_ind, a_ptr, nrows, b).eval()

    utt.assert_allclose(res, target)
