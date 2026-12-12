from functools import partial

import numpy as np
import pytest
from scipy import linalg as scipy_linalg

from pytensor import function, grad
from pytensor.configdefaults import config
from pytensor.tensor.linalg import qr
from pytensor.tensor.type import tensor
from tests import unittest_tools as utt


@pytest.mark.parametrize(
    "mode, names",
    [
        ("economic", ["Q", "R"]),
        ("full", ["Q", "R"]),
        ("r", ["R"]),
        ("raw", ["H", "tau", "R"]),
    ],
)
@pytest.mark.parametrize("pivoting", [True, False])
def test_qr_modes(mode, names, pivoting):
    rng = np.random.default_rng(utt.fetch_seed())
    shape = (4, 3) if mode == "raw" else (4, 4)
    A_val = rng.random(shape).astype(config.floatX)

    if pivoting:
        names = [*names, "pivots"]

    A = tensor("A", dtype=config.floatX, shape=(None, None))

    outputs = qr(A, mode=mode, pivoting=pivoting)
    f = function([A], outputs)

    outputs_pt = f(A_val)
    outputs_sp = scipy_linalg.qr(A_val, mode=mode, pivoting=pivoting)

    if mode == "raw":
        # The first output of scipy's qr is a tuple when mode is raw; flatten it for easier iteration
        outputs_sp = (*outputs_sp[0], *outputs_sp[1:])

        expected_shapes = [out.shape for out in outputs_sp]
        A_static = tensor("A_static", dtype=config.floatX, shape=shape)
        static_outputs = qr(A_static, mode=mode, pivoting=pivoting)
        assert [out.type.shape for out in static_outputs] == expected_shapes

        shape_fn = function([A], [out.shape for out in outputs])
        assert [tuple(out_shape) for out_shape in shape_fn(A_val)] == expected_shapes

        empty = A_val[:, :0]
        empty_sp = scipy_linalg.qr(empty, mode=mode, pivoting=pivoting)
        assert [out.shape for out in f(empty)] == [
            out.shape for out in (*empty_sp[0], *empty_sp[1:])
        ]
    elif mode == "r" and not pivoting:
        # Here there's only one output from the pytensor function; wrap it in a list for iteration
        outputs_pt = [outputs_pt]

    for out_pt, out_sp, name in zip(outputs_pt, outputs_sp, names):
        np.testing.assert_allclose(out_pt, out_sp, err_msg=f"{name} disagrees")


@pytest.mark.parametrize(
    "shape, gradient_test_case, mode",
    (
        [(s, c, "economic") for s in [(3, 3), (6, 3), (3, 6)] for c in [0, 1, 2]]
        + [(s, c, "full") for s in [(3, 3), (6, 3), (3, 6)] for c in [0, 1, 2]]
        + [(s, 0, "r") for s in [(3, 3), (6, 3), (3, 6)]]
        + [((3, 3), 0, "raw")]
    ),
    ids=(
        [
            f"shape={s}, gradient_test_case={c}, mode=economic"
            for s in [(3, 3), (6, 3), (3, 6)]
            for c in ["Q", "R", "both"]
        ]
        + [
            f"shape={s}, gradient_test_case={c}, mode=full"
            for s in [(3, 3), (6, 3), (3, 6)]
            for c in ["Q", "R", "both"]
        ]
        + [f"shape={s}, gradient_test_case=R, mode=r" for s in [(3, 3), (6, 3), (3, 6)]]
        + ["shape=(3, 3), gradient_test_case=Q, mode=raw"]
    ),
)
@pytest.mark.parametrize("is_complex", [True, False], ids=["complex", "real"])
def test_qr_grad(shape, gradient_test_case, mode, is_complex):
    rng = np.random.default_rng(utt.fetch_seed())

    def _test_fn(x, case=2, mode="reduced"):
        if case == 0:
            return qr(x, mode=mode)[0].sum()
        elif case == 1:
            return qr(x, mode=mode)[1].sum()
        elif case == 2:
            Q, R = qr(x, mode=mode)
            return Q.sum() + R.sum()

    if is_complex:
        pytest.xfail("Complex inputs currently not supported by verify_grad")

    m, n = shape
    a = rng.standard_normal(shape).astype(config.floatX)
    if is_complex:
        a += 1j * rng.standard_normal(shape).astype(config.floatX)

    if mode == "raw":
        with pytest.raises(NotImplementedError):
            utt.verify_grad(
                partial(_test_fn, case=gradient_test_case, mode=mode),
                [a],
                rng=np.random,
            )

    elif mode == "full" and m > n:
        with pytest.raises(AssertionError):
            utt.verify_grad(
                partial(_test_fn, case=gradient_test_case, mode=mode),
                [a],
                rng=np.random,
            )

    else:
        utt.verify_grad(
            partial(_test_fn, case=gradient_test_case, mode=mode), [a], rng=np.random
        )


@pytest.mark.parametrize("mode", ["economic", "r", "full"])
def test_qr_grad_dynamic_shape(mode):
    a = tensor("a", shape=(None, None), dtype=config.floatX)
    result = qr(a, mode=mode)
    r = result if mode == "r" else result[1]
    # Orthogonality gives ||R||_F² = ||A||_F² for every supported shape.
    gradient = function([a], grad((r**2).sum() / 2, a))
    rng = np.random.default_rng(4321)
    for shape in [(3, 5), (3, 3), (5, 3)]:
        if mode == "full" and shape[0] > shape[1]:
            continue
        x = rng.standard_normal(shape).astype(config.floatX)
        np.testing.assert_allclose(gradient(x), x, rtol=1e-5, atol=1e-6)
