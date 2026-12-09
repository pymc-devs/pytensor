"""Exporting compiled functions as packages (`pytensor.link.llvm.export`), run without
Python: linked with the runtime crate by `rust/pytensor-llvm/run-package`."""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import pytensor
import pytensor.tensor as pt
from pytensor.compile.mode import get_mode


pytest.importorskip("pytensor_llvm")

from pytensor.link.llvm.export import export


LLVM = get_mode("LLVM")
RUST = Path(__file__).parents[3] / "rust" / "pytensor-llvm"


def test_exported_package_runs_without_python(tmp_path):
    cargo = shutil.which("cargo")
    if cargo is None:
        pytest.skip("linking a package needs cargo")
    x = pt.vector("x", shape=(3,))
    data = np.array([0.5, -1.0, 2.0])
    # elemwise code, a reduction, and Rust kernels, which the package sets up
    logp = (-0.5 * (x - data) ** 2).sum() + pt.linalg.cholesky(
        pt.outer(x, x) + 3 * np.eye(3)
    ).sum()
    f = pytensor.function([x], [logp, pytensor.grad(logp, x)], mode=LLVM)
    obj, header = export(f, "model", tmp_path)
    assert "ptl_package_model(char *error, size_t error_len);" in header.read_text()
    xv = np.array([1.0, 2.0, 3.0])
    run = subprocess.run(
        [cargo, "run", "--release", "--quiet", "-p", "pytensor-llvm-run-package"],
        cwd=RUST,
        input=" ".join(map(str, xv)),
        capture_output=True,
        text=True,
        env={**os.environ, "PTL_PACKAGE_OBJECT": str(obj)},
    )
    assert run.returncode == 0, run.stderr
    got = [np.array(line.split(), dtype=float) for line in run.stdout.splitlines()]
    for g, want in zip(got, f(xv), strict=True):
        np.testing.assert_allclose(g, np.ravel(want), rtol=1e-12)


def test_names_must_be_c_identifiers(tmp_path):
    x = pt.vector("x")
    f = pytensor.function([x], x * 2, mode=LLVM)
    with pytest.raises(ValueError, match="isn't a C identifier"):
        export(f, "my-model", tmp_path)
