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


def _run_package(obj: Path, inputs: str, wasm: bool) -> str:
    """Link the package object `obj` with the runtime (`run-package`), natively or for
    WebAssembly (WASI, run by Node), and run it on `inputs`: its stdout."""
    cargo = shutil.which("cargo")
    if cargo is None:
        pytest.skip("linking a package needs cargo")
    build = [cargo, "build", "--release", "--quiet", "-p", "pytensor-llvm-run-package"]
    binary = RUST / "target" / "release" / "pytensor-llvm-run-package"
    command = [str(binary)]
    if wasm:
        node = shutil.which("node")
        sysroot = subprocess.run(
            ["rustc", "--print", "sysroot"], capture_output=True, text=True
        ).stdout.strip()
        if node is None or not (Path(sysroot) / "lib/rustlib/wasm32-wasip1").exists():
            pytest.skip("running a WebAssembly package needs node and wasm32-wasip1")
        build += ["--target", "wasm32-wasip1", "--no-default-features"]
        binary = RUST / "target/wasm32-wasip1/release/pytensor-llvm-run-package.wasm"
        command = [node, "--no-warnings", "run-package/run-wasi.mjs", str(binary)]
    env = {**os.environ, "PTL_PACKAGE_OBJECT": str(obj)}
    built = subprocess.run(build, cwd=RUST, env=env, capture_output=True, text=True)
    assert built.returncode == 0, built.stderr
    run = subprocess.run(
        command, cwd=RUST, input=inputs, capture_output=True, text=True
    )
    assert run.returncode == 0, run.stderr
    return run.stdout


@pytest.mark.parametrize("wasm", [False, True], ids=["native", "wasm32"])
def test_exported_package_runs_without_python(tmp_path, wasm):
    from pytensor_llvm import ir

    x = pt.matrix("x", shape=(4, 3))
    y = pt.vector("y", shape=(3,))
    # a scan, elemwise code, reductions, Rust kernels, which the package sets up, and an
    # external constant, whose data the package holds (in F order, which the code
    # reads it in)
    weights = np.asfortranarray(np.linspace(-1, 1, 3 * 200).reshape(3, 200))
    rows = pytensor.scan(
        lambda r, acc: acc + pt.exp(r) * pt.tanh(acc),
        sequences=[x],
        outputs_info=[y],
        return_updates=False,
    )
    out = rows[-1].sum() + pt.linalg.cholesky(pt.dot(x.T, x) + 3 * np.eye(3)).sum()
    out += pt.tanh(y @ pt.constant(weights)).sum()
    f = pytensor.function([x, y], [out, *pytensor.grad(out, [x, y])], mode=LLVM)
    target = ir.Target.wasm32() if wasm else None
    obj, header = export(f, "model", tmp_path, target=target)
    assert "ptl_package_model(char *error, size_t error_len);" in header.read_text()
    xv = np.arange(12.0).reshape(4, 3) / 10
    yv = np.array([0.1, -0.2, 0.3])
    stdout = _run_package(obj, " ".join(map(str, [*xv.ravel(), *yv])), wasm)
    got = [np.array(line.split(), dtype=float) for line in stdout.splitlines()]
    for g, want in zip(got, f(xv, yv), strict=True):
        np.testing.assert_allclose(g, np.ravel(want), rtol=1e-12)


def test_names_must_be_c_identifiers(tmp_path):
    x = pt.vector("x")
    f = pytensor.function([x], x * 2, mode=LLVM)
    with pytest.raises(ValueError, match="isn't a C identifier"):
        export(f, "my-model", tmp_path)
