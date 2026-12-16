import numpy as np
import pytest

import pytensor
from pytensor.tensor import fft
from pytensor.tensor.type import matrix
from tests import unittest_tools as utt


N = 16


class TestFFT:
    def test_rfft_float(self):
        # Test that numpy's default float64 output is cast to pytensor input type
        eps = 1e-1

        def f_rfft(inp):
            return fft.rfft(inp)

        inputs_val = np.random.random((1, N)).astype(pytensor.config.floatX)
        utt.verify_grad(f_rfft, [inputs_val], eps=eps)

        def f_irfft(inp):
            return fft.irfft(inp)

        inputs_val = np.random.random((1, N // 2 + 1, 2)).astype(pytensor.config.floatX)
        utt.verify_grad(f_irfft, [inputs_val], eps=eps)

    def test_1Drfft(self):
        inputs_val = np.random.random((1, N)).astype(pytensor.config.floatX)

        x = matrix("x")
        rfft = fft.rfft(x)
        f_rfft = pytensor.function([x], rfft)
        res_rfft = f_rfft(inputs_val)
        res_rfft_comp = np.asarray(res_rfft[:, :, 0]) + 1j * np.asarray(
            res_rfft[:, :, 1]
        )

        rfft_ref = np.fft.rfft(inputs_val, axis=1)

        utt.assert_allclose(rfft_ref, res_rfft_comp)

        m = rfft.type()
        irfft = fft.irfft(m)
        f_irfft = pytensor.function([m], irfft)
        res_irfft = f_irfft(res_rfft)

        utt.assert_allclose(inputs_val, np.asarray(res_irfft))

        # The numerical gradient of the FFT is sensitive, must set large
        # enough epsilon to get good accuracy.
        eps = 1e-1

        def f_rfft(inp):
            return fft.rfft(inp)

        inputs_val = np.random.random((1, N)).astype(pytensor.config.floatX)
        utt.verify_grad(f_rfft, [inputs_val], eps=eps)

        def f_irfft(inp):
            return fft.irfft(inp)

        inputs_val = np.random.random((1, N // 2 + 1, 2)).astype(pytensor.config.floatX)
        utt.verify_grad(f_irfft, [inputs_val], eps=eps)

    def test_rfft(self):
        inputs_val = np.random.random((1, N, N)).astype(pytensor.config.floatX)
        inputs = pytensor.shared(inputs_val)

        rfft = fft.rfft(inputs)
        f_rfft = pytensor.function([], rfft)
        res_rfft = f_rfft()
        res_rfft_comp = np.asarray(res_rfft[:, :, :, 0]) + 1j * np.asarray(
            res_rfft[:, :, :, 1]
        )

        rfft_ref = np.fft.rfftn(inputs_val, axes=(1, 2))

        utt.assert_allclose(rfft_ref, res_rfft_comp, atol=1e-4, rtol=1e-4)

    def test_irfft(self):
        inputs_val = np.random.random((1, N, N)).astype(pytensor.config.floatX)
        inputs = pytensor.shared(inputs_val)

        rfft = fft.rfft(inputs)
        f_rfft = pytensor.function([], rfft)
        res_fft = f_rfft()

        m = rfft.type()
        irfft = fft.irfft(m)
        f_irfft = pytensor.function([m], irfft)
        res_irfft = f_irfft(res_fft)

        utt.assert_allclose(inputs_val, np.asarray(res_irfft))

        inputs_val = np.random.random((1, N, N, 2)).astype(pytensor.config.floatX)
        inputs = pytensor.shared(inputs_val)

        irfft = fft.irfft(inputs)
        f_irfft = pytensor.function([], irfft)
        res_irfft = f_irfft()
        inputs_ref = inputs_val[..., 0] + inputs_val[..., 1] * 1j

        irfft_ref = np.fft.irfftn(inputs_ref, axes=(1, 2))

        utt.assert_allclose(irfft_ref, res_irfft, atol=1e-4, rtol=1e-4)

    def test_norm_rfft(self):
        inputs_val = np.random.random((1, N, N)).astype(pytensor.config.floatX)
        inputs = pytensor.shared(inputs_val)

        # Unitary normalization
        rfft = fft.rfft(inputs, norm="ortho")
        f_rfft = pytensor.function([], rfft)
        res_rfft = f_rfft()
        res_rfft_comp = np.asarray(res_rfft[:, :, :, 0]) + 1j * np.asarray(
            res_rfft[:, :, :, 1]
        )

        rfft_ref = np.fft.rfftn(inputs_val, axes=(1, 2))

        utt.assert_allclose(rfft_ref / N, res_rfft_comp, atol=1e-4, rtol=1e-4)

        # No normalization
        rfft = fft.rfft(inputs, norm="no_norm")
        f_rfft = pytensor.function([], rfft)
        res_rfft = f_rfft()
        res_rfft_comp = np.asarray(res_rfft[:, :, :, 0]) + 1j * np.asarray(
            res_rfft[:, :, :, 1]
        )

        utt.assert_allclose(rfft_ref, res_rfft_comp, atol=1e-4, rtol=1e-4)

        # Inverse FFT inputs
        inputs_val = np.random.random((1, N, N // 2 + 1, 2)).astype(
            pytensor.config.floatX
        )
        inputs = pytensor.shared(inputs_val)
        inputs_ref = inputs_val[..., 0] + 1j * inputs_val[..., 1]

        # Unitary normalization inverse FFT
        irfft = fft.irfft(inputs, norm="ortho")
        f_irfft = pytensor.function([], irfft)
        res_irfft = f_irfft()

        irfft_ref = np.fft.irfftn(inputs_ref, axes=(1, 2))

        utt.assert_allclose(irfft_ref * N, res_irfft, atol=1e-4, rtol=1e-4)

        # No normalization inverse FFT
        irfft = fft.irfft(inputs, norm="no_norm")
        f_irfft = pytensor.function([], irfft)
        res_irfft = f_irfft()

        utt.assert_allclose(irfft_ref * N**2, res_irfft, atol=1e-4, rtol=1e-4)

    def test_params(self):
        inputs_val = np.random.random((1, N)).astype(pytensor.config.floatX)
        inputs = pytensor.shared(inputs_val)

        with pytest.raises(ValueError):
            fft.rfft(inputs, norm=123)

        inputs_val = np.random.random((1, N // 2 + 1, 2)).astype(pytensor.config.floatX)
        inputs = pytensor.shared(inputs_val)

        with pytest.raises(ValueError):
            fft.irfft(inputs, norm=123)
        with pytest.raises(ValueError):
            fft.irfft(inputs, is_odd=123)

    def test_grad_rfft(self):
        # The numerical gradient of the FFT is sensitive, must set large
        # enough epsilon to get good accuracy.
        eps = 1e-1

        def f_rfft(inp):
            return fft.rfft(inp)

        inputs_val = np.random.random((1, N, N)).astype(pytensor.config.floatX)
        utt.verify_grad(f_rfft, [inputs_val], eps=eps)

        def f_irfft(inp):
            return fft.irfft(inp)

        inputs_val = np.random.random((1, N, N // 2 + 1, 2)).astype(
            pytensor.config.floatX
        )
        utt.verify_grad(f_irfft, [inputs_val], eps=eps)

        def f_rfft(inp):
            return fft.rfft(inp, norm="ortho")

        inputs_val = np.random.random((1, N, N)).astype(pytensor.config.floatX)
        utt.verify_grad(f_rfft, [inputs_val], eps=eps)

        def f_irfft(inp):
            return fft.irfft(inp, norm="no_norm")

        inputs_val = np.random.random((1, N, N // 2 + 1, 2)).astype(
            pytensor.config.floatX
        )
        utt.verify_grad(f_irfft, [inputs_val], eps=eps)

    def test_rfft_expanded_dims_grad(self):
        # Regression test for https://github.com/pymc-devs/pytensor/issues/969
        def test_func(x):
            return fft.rfft(x[None, :])

        rng = np.random.default_rng(213)
        inputs_val = rng.random((N,)).astype(pytensor.config.floatX)
        utt.verify_grad(test_func, [inputs_val], rng=rng)


@pytest.mark.parametrize("inverse", [False, True])
def test_fft_singleton_batch_broadcast(inverse):
    x = matrix("x")
    spectrum = fft.rfft(x)
    result = fft.irfft(spectrum[0][None]) if inverse else fft.rfft(x[0][None])
    reference = x if inverse else spectrum
    f = pytensor.function([x], result + reference)
    values = np.arange(12, dtype=x.dtype).reshape(3, 4)
    expected = (
        values
        if inverse
        else np.stack([np.fft.rfft(values).real, np.fft.rfft(values).imag], axis=-1)
    )
    utt.assert_allclose(f(values), expected[:1] + expected)


@pytest.mark.parametrize("sizes", [(5,), (3, 5)])
@pytest.mark.filterwarnings("error:.*axes.*:DeprecationWarning")
def test_fft_explicit_sizes(sizes):
    x = np.arange(24.0).reshape(2, 3, 4)
    axes = tuple(range(-len(sizes), 0))
    expected = np.fft.rfftn(x, s=sizes, axes=axes)
    transformed = fft.rfft_op(x, sizes).eval()
    np.testing.assert_allclose(transformed[..., 0], expected.real)
    np.testing.assert_allclose(transformed[..., 1], expected.imag)
    restored = fft.irfft_op(transformed, sizes).eval()
    np.testing.assert_allclose(
        restored / np.prod(sizes), np.pad(x, ((0, 0), (0, 0), (0, 1))), atol=1e-12
    )
