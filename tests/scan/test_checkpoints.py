import numpy as np
import pytest

from pytensor.compile.maker import function
from pytensor.gradient import grad
from pytensor.scan.basic import scan
from pytensor.scan.checkpoints import scan_checkpoints
from pytensor.scan.utils import until
from pytensor.tensor.basic import arange, ones_like
from pytensor.tensor.math import tanh
from pytensor.tensor.type import iscalar, matrix, scalar, vector


@pytest.mark.parametrize("return_updates", [True, False])
class TestScanCheckpoint:
    @pytest.fixture(autouse=True)
    def setup(self, return_updates):
        self.k = iscalar("k")
        self.A = vector("A")
        seq = arange(self.k, dtype="float32") + 1
        result_raw = scan(
            fn=lambda s, prior_result, A: prior_result * A / s,
            outputs_info=ones_like(self.A),
            sequences=[seq],
            non_sequences=self.A,
            n_steps=self.k,
            return_updates=return_updates,
        )
        result_check_raw = scan_checkpoints(
            fn=lambda s, prior_result, A: prior_result * A / s,
            outputs_info=ones_like(self.A),
            sequences=[seq],
            non_sequences=self.A,
            n_steps=self.k,
            save_every_N=100,
            return_updates=return_updates,
        )
        if return_updates:
            result, _ = result_raw
            result_check, _ = result_check_raw
        else:
            result = result_raw
            result_check = result_check_raw
        self.result = result[-1]
        self.result_check = result_check[-1]
        self.grad_A = grad(self.result.sum(), self.A)
        self.grad_A_check = grad(self.result_check.sum(), self.A)

    def test_forward_pass(self, return_updates):
        # Test forward computation of A**k / k!. With k = 101, A must be close
        # to k / e for the result not to underflow or overflow.
        f = function(inputs=[self.A, self.k], outputs=[self.result, self.result_check])
        out, out_check = f(np.linspace(37, 41, 10), 101)
        assert np.all(out > 1e-3)
        np.testing.assert_allclose(out, out_check)

    def test_backward_pass(self, return_updates):
        # Test gradient computation of A**k / k!.
        f = function(inputs=[self.A, self.k], outputs=[self.grad_A, self.grad_A_check])
        out, out_check = f(np.linspace(37, 41, 10), 101)
        assert np.all(out > 1e-3)
        np.testing.assert_allclose(out, out_check)

    def test_taps_error(self, return_updates):
        # Test that an error rises if we use taps in outputs_info.
        with pytest.raises(RuntimeError):
            scan_checkpoints(lambda: None, [], {"initial": self.A, "taps": [-2]})


def test_no_non_sequences():
    x0 = vector("x0")
    A = matrix("A")
    kwargs = dict(outputs_info=[x0], n_steps=10, return_updates=False)
    result = scan(lambda x: tanh(A @ x), **kwargs)[-1]
    result_check = scan_checkpoints(lambda x: tanh(A @ x), save_every_N=3, **kwargs)[-1]

    rng = np.random.default_rng(0)
    f = function([x0, A], [result, result_check])
    out, out_check = f(rng.normal(size=3), rng.normal(size=(3, 3)))
    np.testing.assert_allclose(out, out_check)


@pytest.mark.parametrize(
    "save_every_N, expected", [(3, [8, 64]), (4, [16, 64]), (20, [64])]
)
def test_until(save_every_N, expected):
    x0 = scalar("x0")
    A = scalar("A")

    def step(x, A):
        return x * A, until(x * A > 50)

    kwargs = dict(
        outputs_info=[x0], non_sequences=[A], n_steps=20, return_updates=False
    )
    result = scan(step, **kwargs)
    result_check = scan_checkpoints(step, save_every_N=save_every_N, **kwargs)

    f = function(
        [x0, A],
        [result, result_check, grad(result[-1], A), grad(result_check[-1], A)],
    )
    out, out_check, grad_A, grad_A_check = f(1.0, 2.0)
    # The loop stops after 6 steps, at x = 64
    np.testing.assert_allclose(out, [2, 4, 8, 16, 32, 64])
    np.testing.assert_allclose(out_check, expected)
    np.testing.assert_allclose(grad_A_check, grad_A)


def test_nit_sot_before_sit_sot():
    x0 = vector("x0")
    A = matrix("A")

    def step(x, A):
        x_new = tanh(A @ x)
        return x_new.sum(), x_new

    kwargs = dict(
        outputs_info=[None, x0], non_sequences=[A], n_steps=10, return_updates=False
    )
    total, x = scan(step, **kwargs)
    total_check, x_check = scan_checkpoints(step, save_every_N=3, **kwargs)

    rng = np.random.default_rng(0)
    f = function([x0, A], [total[-1], total_check[-1], x[-1], x_check[-1]])
    total_out, total_out_check, x_out, x_out_check = f(
        rng.normal(size=3), rng.normal(size=(3, 3))
    )
    np.testing.assert_allclose(total_out, total_out_check)
    np.testing.assert_allclose(x_out, x_out_check)


def test_sequences_not_modified():
    s = vector("s")
    x0 = scalar("x0")
    A = scalar("A")
    sequences = [s]
    scan_checkpoints(
        lambda s_t, x, A: x * A + s_t,
        sequences=sequences,
        outputs_info=[x0],
        non_sequences=[A],
        save_every_N=3,
        return_updates=False,
    )
    assert len(sequences) == 1
    assert sequences[0] is s
