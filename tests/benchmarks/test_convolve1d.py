from functools import partial

import numpy as np
import pytest

from pytensor import function
from pytensor.tensor import grad, matrix, tensor
from pytensor.tensor.signal import convolve1d


def _test_convolve1d_benchmark(mode, batch, convolve_mode, benchmark):
    x = tensor(shape=(7, 183) if batch else (183,))
    y = tensor(shape=(7, 6) if batch else (6,))
    out = convolve1d(x, y, mode=convolve_mode)
    fn = function([x, y], out, mode=mode, trust_input=True)

    rng = np.random.default_rng()
    x_test = rng.normal(size=(x.type.shape)).astype(x.type.dtype)
    y_test = rng.normal(size=(y.type.shape)).astype(y.type.dtype)

    np_convolve1d = np.vectorize(
        partial(np.convolve, mode=convolve_mode), signature="(x),(y)->(z)"
    )

    np.testing.assert_allclose(
        fn(x_test, y_test),
        np_convolve1d(x_test, y_test),
    )
    benchmark(fn, x_test, y_test)


@pytest.mark.parametrize("convolve_mode", ("full", "valid"), ids=lambda x: f"mode={x}")
@pytest.mark.parametrize("batch", (False, True), ids=lambda x: f"batch={x}")
def test_convolve1d_benchmark_c(batch, convolve_mode, benchmark):
    _test_convolve1d_benchmark(
        mode="CVM", batch=batch, convolve_mode=convolve_mode, benchmark=benchmark
    )


@pytest.mark.parametrize("convolve_mode", ("full", "valid"), ids=lambda x: f"mode={x}")
@pytest.mark.parametrize("batch", (False, True), ids=lambda x: f"batch={x}")
def test_convolve1d_benchmark_numba(batch, convolve_mode, benchmark):
    _test_convolve1d_benchmark(
        mode="NUMBA", batch=batch, convolve_mode=convolve_mode, benchmark=benchmark
    )


def _test_convolve1d_grad_benchmark(mode, convolve_mode, order, benchmark):
    n_channels, n_dates, n_lags = 8, 156, 12
    # Keep both core lengths dynamic so the valid pullback must choose its mode at runtime.
    signal = matrix("signal", shape=(n_channels, None))
    kernel = matrix("kernel", shape=(n_channels, None))
    convolved = convolve1d(signal, kernel, mode=convolve_mode)
    # Squaring makes the upstream gradient depend on the forward convolution.
    loss = (convolved**2).sum()
    fn = function(
        [signal, kernel], [loss, grad(loss, kernel)], trust_input=True, mode=mode
    )

    # Mimic left-padded adstock inputs. Date-major data gives strided channel rows.
    rng = np.random.default_rng([119, convolve_mode == "full"])
    test_signal = rng.normal(size=(n_channels, n_dates + n_lags - 1)).astype(
        signal.dtype, order=order
    )
    test_signal[:, : n_lags - 1] = 0
    test_kernel = rng.normal(size=(n_channels, n_lags)).astype(kernel.dtype)
    fn(test_signal, test_kernel)  # JIT compile for JIT backends
    benchmark(fn, test_signal, test_kernel)


@pytest.mark.parametrize("convolve_mode", ["full", "valid"])
@pytest.mark.parametrize("order", ["C", "F"], ids=["contiguous", "strided"])
def test_convolve1d_grad_benchmark_c(convolve_mode, order, benchmark):
    _test_convolve1d_grad_benchmark(
        mode="CVM", convolve_mode=convolve_mode, order=order, benchmark=benchmark
    )


@pytest.mark.parametrize("convolve_mode", ["full", "valid"])
@pytest.mark.parametrize("order", ["C", "F"], ids=["contiguous", "strided"])
def test_convolve1d_grad_benchmark_numba(convolve_mode, order, benchmark):
    _test_convolve1d_grad_benchmark(
        mode="NUMBA", convolve_mode=convolve_mode, order=order, benchmark=benchmark
    )
