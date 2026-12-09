import gc
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import pytensor
import pytensor.tensor as pt
from pytensor.compile.mode import get_mode
from pytensor.raise_op import CheckAndRaise


pytest.importorskip("pytensor_llvm")


LLVM = get_mode("LLVM").clone(link_kwargs={"numba_fallback": False})


class TooBig(ValueError):
    pass


def model(scale):
    """A graph built anew on each call, as while developing a model: fused elemwise,
    reductions, a product, a scan, a custom exception."""
    x, y = pt.matrix("x"), pt.vector("y")
    checked = CheckAndRaise(TooBig, "x is too big")(x, pt.all(x < 10))
    rows = pytensor.scan(
        lambda r, acc: acc + pt.exp(r),
        sequences=[checked],
        outputs_info=[y],
        return_updates=False,
    )
    out = pt.exp(x * 2 + 1).sum(axis=0) @ y + pt.dot(x, x.T).sum() * scale
    return pytensor.function([x, y], [out, rows[-1]], mode=LLVM)


def test_steps_with_equal_keys_share_a_module():
    a, b = pt.matrix("a"), pt.matrix("b")
    f = pytensor.function([a, b], [a @ b, b @ a], mode=LLVM)
    stats = f.maker.linker.stats
    assert stats.n_shared == 1
    x, y = np.arange(4.0).reshape(2, 2), np.eye(2) + 1
    for got, want in zip(f(x, y), [x @ y, y @ x], strict=True):
        np.testing.assert_allclose(got, want)


def test_programs_are_linked_apart():
    x, y = np.ones((3, 3)), np.arange(3.0)
    # the same code under the same symbols, in two packages
    first, second = model(1.0), model(1.0)
    want = first(x, y)
    del first
    gc.collect()
    for got, w in zip(second(x, y), want, strict=True):
        np.testing.assert_allclose(got, w)
    with pytest.raises(TooBig, match="x is too big"):
        second(np.full((3, 3), 20.0), y)
    # linked where the dropped program was
    other = model(2.0)
    np.testing.assert_allclose(other(x, y)[0], want[0] + 9 * 3)


def test_node_modules_set_themselves_up():
    """Node modules that call Rust kernels and hold constants need nothing from Python
    once linked: their setup loads the kernels' configs, and Python writes no entry of
    their link tables (only numba kernels need that)."""
    x = pt.matrix("x")
    out = pt.linalg.cholesky(x @ x.T + 3 * np.eye(3)) * np.arange(3.0)
    f = pytensor.function([x], out, mode=LLVM)
    modules = [m.ir for m in f.maker.linker.stats.modules if m.description != "program"]
    assert any("define i32 @setup" in ir for ir in modules)
    assert not any(re.search(r"= global ptr", ir) for ir in modules)
    xv = np.arange(9.0).reshape(3, 3) / 10
    want = np.linalg.cholesky(xv @ xv.T + 3 * np.eye(3)) * np.arange(3.0)
    np.testing.assert_allclose(f(xv), want)


def test_modules_are_loaded_in_a_fresh_process(tmp_path, monkeypatch):
    """Node modules stored by one process are loaded by the next, which only
    generates those of the nodes that changed. Their error sites raise the classes
    they name."""
    monkeypatch.setenv("PYTENSOR_LLVM_CACHE_DIR", str(tmp_path))
    # Verifying generates every module found, so none would be loaded.
    monkeypatch.delenv("PYTENSOR_LLVM_CACHE_VERIFY", raising=False)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from tests.link.llvm.test_cache import model; model(1.0)",
        ],
        cwd=Path(__file__).parents[3],
        check=True,
    )
    f = model(2.0)
    stats = f.maker.linker.stats
    assert 0 < stats.n_cached < stats.n_modules
    x, y = np.ones((3, 3)), np.arange(3.0)
    monkeypatch.setenv("PYTENSOR_LLVM_CACHE", "0")
    want = model(2.0)(x, y)
    for got, w in zip(f(x, y), want, strict=True):
        np.testing.assert_allclose(got, w)
    with pytest.raises(TooBig, match="x is too big"):
        f(np.full((3, 3), 20.0), y)
