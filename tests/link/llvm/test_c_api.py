"""Calling compiled functions through the C API, from C."""

import ctypes
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import pytensor
import pytensor.tensor as pt
from pytensor.compile.mode import get_mode


pytensor_llvm = pytest.importorskip("pytensor_llvm")

LLVM = get_mode("LLVM")


def _table():
    return pytensor_llvm.runtime.c_api_table()


class PtArray(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("owner", ctypes.c_void_p),
        ("ndim", ctypes.c_int32),
        ("dtype", ctypes.c_int32),
        ("flags", ctypes.c_int32),
    ]


#: dtype codes of the C API (`PT_FLOAT64` etc. in pytensor_llvm.h)
DTYPE_CODES = {
    name: code
    for code, name in enumerate(
        [
            "float64",
            "float32",
            "int64",
            "int32",
            "int16",
            "int8",
            "uint8",
            "bool",
            "uint16",
            "uint32",
            "uint64",
        ]
    )
}


class PtStr(ctypes.Structure):
    _fields_ = [("data", ctypes.c_char_p), ("len", ctypes.c_size_t)]


class PtErrorSite(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("exception", PtStr),
        ("message", PtStr),
        ("origin", PtStr),
    ]


class PtError(ctypes.Structure):
    _fields_ = [
        ("site", ctypes.POINTER(PtErrorSite)),
        ("detail", PtStr),
        ("path", ctypes.POINTER(ctypes.c_int64)),
        ("path_len", ctypes.c_size_t),
    ]


class PtTypeInfo(ctypes.Structure):
    _fields_ = [
        ("dtype", ctypes.c_int32),
        ("ndim", ctypes.c_int32),
        ("static_shape", ctypes.POINTER(ctypes.c_int64)),
    ]


@pytest.fixture(scope="module")
def harness(tmp_path_factory):
    if sys.platform == "win32":
        pytest.skip(
            "building the C harness on Windows needs MSVC's developer environment, "
            "which isn't set up (CI doesn't, it breaks Rust builds in Git Bash)"
        )
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        pytest.skip("no C compiler")
    d = tmp_path_factory.mktemp("capi")
    (d / "pytensor_llvm.h").write_text(pytensor_llvm.c_header())
    lib = d / "libharness.so"
    src = Path(__file__).with_name("c_harness.c")
    subprocess.run(
        [cc, "-O2", "-shared", "-fPIC", f"-I{d}", str(src), "-o", str(lib)], check=True
    )
    h = ctypes.CDLL(str(lib))
    h.pt_run_once.restype = ctypes.c_int
    h.pt_run_once.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(PtArray),
        ctypes.POINTER(PtArray),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    h.pt_bench.restype = ctypes.c_double
    h.pt_bench.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(PtArray),
        ctypes.c_int,
        ctypes.c_long,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    return h


def as_ptarrays(arrays):
    """PtArray views of numpy arrays (keeps shape/stride buffers alive)."""
    keep = []
    arr = (PtArray * max(len(arrays), 1))()
    for i, a in enumerate(arrays):
        sh = (ctypes.c_int64 * max(a.ndim, 1))(*a.shape)
        st = (ctypes.c_int64 * max(a.ndim, 1))(*a.strides)
        keep += [a, sh, st]
        arr[i] = PtArray(a.ctypes.data, sh, st, None, a.ndim, DTYPE_CODES[a.dtype.name])
    return arr, keep


class Api(ctypes.Structure):
    _fields_ = [("abi_version", ctypes.c_uint32), ("api_version", ctypes.c_uint32)] + [
        (name, ctypes.c_void_p)
        for name in [
            "function_incref",
            "function_decref",
            "n_inputs",
            "n_outputs",
            "input_type",
            "output_type",
            "session_new",
            "session_free",
            "call",
            "last_error",
            "buffer_decref",
            "seed",
            "set_parallel",
        ]
    ]


def api():
    return Api.from_address(_table())


def test_table_from_the_compiled_function():
    f, _ = _model()
    assert f.maker.linker.program.c_api_table() == _table()


def _model():
    mu = pt.dscalar("mu")
    log_sigma = pt.dscalar("log_sigma")
    data = pt.vector("data")
    sigma = pt.exp(log_sigma)
    logp = (
        (-0.5 * ((data - mu) / sigma) ** 2 - pt.log(sigma)).sum()
        - 0.5 * mu**2
        + log_sigma
    )
    grads = pytensor.grad(logp, [mu, log_sigma])
    f = pytensor.function([mu, log_sigma, data], [logp, *grads, data * 2], mode=LLVM)
    vals = [np.array(0.3), np.array(-0.2), np.random.default_rng(0).normal(size=200)]
    return f, vals


def test_api_table_and_introspection():
    a = api()
    assert a.abi_version == pytensor_llvm.ABI_VERSION and a.api_version == 5
    f, _ = _model()
    fn = f.maker.linker.program.c_function()
    n_in = ctypes.CFUNCTYPE(ctypes.c_size_t, ctypes.c_void_p)(a.n_inputs)
    n_out = ctypes.CFUNCTYPE(ctypes.c_size_t, ctypes.c_void_p)(a.n_outputs)
    in_type = ctypes.CFUNCTYPE(
        ctypes.c_int32, ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(PtTypeInfo)
    )(a.input_type)
    assert n_in(fn) == 3 and n_out(fn) == 4
    t = PtTypeInfo()
    assert in_type(fn, 2, ctypes.byref(t)) == 0
    assert (t.dtype, t.ndim, t.static_shape[0]) == (0, 1, -1)
    assert in_type(fn, 3, ctypes.byref(t)) != 0
    ctypes.CFUNCTYPE(None, ctypes.c_void_p)(a.function_decref)(fn)


@pytest.mark.parametrize("provided", [True, False])
def test_call_from_c(harness, provided):
    f, vals = _model()
    ref = f(*vals)
    fn = f.maker.linker.program.c_function()
    a = api()
    ins, _keep = as_ptarrays(vals)
    if provided:
        outs_np = [np.empty_like(r) for r in ref]
        outs, keep2 = as_ptarrays(outs_np)
    else:
        outs = (PtArray * len(ref))()
        keep2 = []
        for k, r in enumerate(ref):
            sh, st = (ctypes.c_int64 * 4)(), (ctypes.c_int64 * 4)()
            keep2 += [sh, st]
            outs[k] = PtArray(None, sh, st, None, r.ndim, DTYPE_CODES[r.dtype.name])
    err = ctypes.create_string_buffer(512)
    assert harness.pt_run_once(ctypes.addressof(a), fn, ins, outs, err, 512) == 0, (
        err.value
    )
    decref = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(a.buffer_decref)
    for k, r in enumerate(ref):
        if provided:
            got = outs_np[k]
            assert outs[k].owner is None and outs[k].flags == 0
        else:
            o = outs[k]
            shape = tuple(o.shape[d] for d in range(o.ndim))
            strides = tuple(o.strides[d] for d in range(o.ndim))
            buf = (ctypes.c_char * (int(np.prod(shape)) * 8 or 8)).from_address(o.data)
            got = np.ndarray(shape, dtype=r.dtype, buffer=buf, strides=strides).copy()
            assert o.owner is not None and o.flags == pytensor_llvm.runtime.PT_OWNED
            decref(o.owner)
        np.testing.assert_allclose(got, r, rtol=1e-13)
    ctypes.CFUNCTYPE(None, ctypes.c_void_p)(a.function_decref)(fn)


def test_c_errors_are_reported(harness):
    x = pt.vector("x")
    y = pt.vector("y")
    f = pytensor.function([x, y], x + y, mode=LLVM)
    fn = f.maker.linker.program.c_function()
    a = api()
    ins, _keep = as_ptarrays([np.zeros(3), np.zeros(4)])
    out_np = np.empty(3)
    outs, _keep = as_ptarrays([out_np])
    err = ctypes.create_string_buffer(512)
    rt = pytensor_llvm.runtime
    # a failure of the computation: its site, and the step it failed in
    rc = harness.pt_run_once(ctypes.addressof(a), fn, ins, outs, err, 512)
    assert rc == rt.ERR_VALUE
    assert err.value.startswith(b"ValueError in Add: shape mismatch")
    assert err.value.endswith(b"path 0/-1")
    # wrong provided output shape: the arguments
    ins, _keep = as_ptarrays([np.zeros(3), np.zeros(3)])
    outs, _keep2 = as_ptarrays([np.empty(5)])
    rc = harness.pt_run_once(ctypes.addressof(a), fn, ins, outs, err, 512)
    assert rc == rt.ERR_ARGUMENT
    assert err.value.startswith(b"ValueError in call: invalid arguments")
    assert b"provided output" in err.value and err.value.endswith(b"path")
    ctypes.CFUNCTYPE(None, ctypes.c_void_p)(a.function_decref)(fn)


def test_function_outlives_python_object(harness):
    f, vals = _model()
    ref = f(*vals)
    fn = f.maker.linker.program.c_function()
    del f
    import gc

    gc.collect()
    a = api()
    ins, _keep = as_ptarrays(vals)
    outs_np = [np.empty_like(r) for r in ref]
    outs, _keep2 = as_ptarrays(outs_np)
    err = ctypes.create_string_buffer(512)
    assert harness.pt_run_once(ctypes.addressof(a), fn, ins, outs, err, 512) == 0
    np.testing.assert_allclose(outs_np[0], ref[0])
    ctypes.CFUNCTYPE(None, ctypes.c_void_p)(a.function_decref)(fn)


def test_bench_runs(harness):
    f, vals = _model()
    fn = f.maker.linker.program.c_function()
    a = api()
    ins, _keep = as_ptarrays(vals)
    err = ctypes.create_string_buffer(512)
    for provided in (1, 0):
        ns = harness.pt_bench(ctypes.addressof(a), fn, ins, provided, 1000, err, 512)
        assert ns > 0, err.value
    ctypes.CFUNCTYPE(None, ctypes.c_void_p)(a.function_decref)(fn)


def test_c_boundary_checks(harness):
    x = pt.vector("x")
    f = pytensor.function([x], x * 2, mode=LLVM)
    fn = f.maker.linker.program.c_function()
    a = api()
    err = ctypes.create_string_buffer(512)

    def run(ins, outs):
        rc = harness.pt_run_once(ctypes.addressof(a), fn, ins, outs, err, 512)
        return rc, err.value

    xv = np.arange(6.0)
    # provided output overlapping the input (in-place calls aren't supported)
    ins, _k1 = as_ptarrays([xv])
    outs, _k2 = as_ptarrays([xv])
    rc, msg = run(ins, outs)
    assert rc == pytensor_llvm.runtime.ERR_ARGUMENT
    assert b"overlaps the memory of input 0" in msg
    # misaligned data, negative length, NULL data, wrong ndim, wrong dtype
    raw = np.zeros(7 * 8 + 1, dtype=np.uint8)
    bad = [
        (
            lambda p: setattr(p, "dtype", DTYPE_CODES["float32"]),
            b"input 0: expected dtype float64",
        ),
        (lambda p: setattr(p, "dtype", 99), b"input 0: expected dtype float64"),
        (lambda p: setattr(p, "data", raw.ctypes.data + 1), b"not aligned"),
        (lambda p: p.shape.__setitem__(0, -1), b"negative length"),
        (lambda p: setattr(p, "data", None), b"null data"),
        (lambda p: setattr(p, "ndim", 2), b"expected 1 axes"),
    ]
    for corrupt, expected in bad:
        ins, _k = as_ptarrays([xv.copy()])
        outs, _k = as_ptarrays([np.empty(6)])
        corrupt(ins[0])
        rc, msg = run(ins, outs)
        assert rc == pytensor_llvm.runtime.ERR_ARGUMENT and expected in msg, (
            expected,
            msg,
        )
    # the same for outputs, provided or not
    for provided in (True, False):
        ins, _k = as_ptarrays([xv])
        outs, _k = as_ptarrays([np.empty(6)])
        if not provided:
            outs[0].data = None
        outs[0].dtype = DTYPE_CODES["int64"]
        rc, msg = run(ins, outs)
        assert rc == pytensor_llvm.runtime.ERR_ARGUMENT
        assert b"output 0: expected dtype float64" in msg, msg
    # still works afterwards
    ins, _k1 = as_ptarrays([xv])
    out = np.empty(6)
    outs, _k2 = as_ptarrays([out])
    assert run(ins, outs)[0] == 0
    np.testing.assert_allclose(out, xv * 2)
    ctypes.CFUNCTYPE(None, ctypes.c_void_p)(a.function_decref)(fn)


@pytest.mark.parametrize("static", [True, False])
def test_provided_output_with_other_strides(harness, static):
    shape = (3, 4) if static else (None, None)
    x = pt.tensor("x", dtype="float64", shape=shape)
    f = pytensor.function([x], pt.exp(x) + 1, mode=LLVM)
    fn = f.maker.linker.program.c_function()
    a = api()
    xv = np.random.default_rng(1).normal(size=(3, 4))
    out = np.asfortranarray(np.zeros((3, 4)))
    ins, _k1 = as_ptarrays([xv])
    outs, _k2 = as_ptarrays([out])
    err = ctypes.create_string_buffer(512)
    assert harness.pt_run_once(ctypes.addressof(a), fn, ins, outs, err, 512) == 0, (
        err.value
    )
    np.testing.assert_allclose(out, np.exp(xv) + 1)
    ctypes.CFUNCTYPE(None, ctypes.c_void_p)(a.function_decref)(fn)


def test_function_from_its_signature(harness):
    """An exported package makes its function from the program's kernel and saved
    `FunctionSignature` (`ptl_function_new`), and the function calls `release` when
    the last reference goes; if the function can't be made, right away."""
    f, vals = _model()
    program = f.maker.linker.program
    release_type = ctypes.CFUNCTYPE(None)
    new = ctypes.CDLL(pytensor_llvm.pytensor_llvm.__file__).ptl_function_new
    new.restype = ctypes.c_void_p
    new.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        release_type,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    released = []
    release = release_type(lambda: released.append(True))
    signature = program.function_signature
    err = ctypes.create_string_buffer(512)
    fn = new(program.address, signature, len(signature), release, err, 512)
    assert fn is not None, err.value
    a = api()
    ins, _keep = as_ptarrays(vals)
    outs_np = [np.empty_like(r) for r in f(*vals)]
    outs, _keep2 = as_ptarrays(outs_np)
    assert harness.pt_run_once(ctypes.addressof(a), fn, ins, outs, err, 512) == 0
    for got, want in zip(outs_np, f(*vals), strict=True):
        np.testing.assert_allclose(got, want)
    assert not released
    ctypes.CFUNCTYPE(None, ctypes.c_void_p)(a.function_decref)(fn)
    assert released == [True]
    assert new(program.address, b"\xff", 1, release, err, 512) is None
    assert err.value.startswith(b"invalid function signature")
    assert released == [True, True]
