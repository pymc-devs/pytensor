import numpy as np
import pytest

import pytensor
import pytensor.scalar as ps
import pytensor.tensor as pt
from pytensor.graph.basic import Constant


ir = pytest.importorskip("pytensor_llvm.ir")

from pytensor.link.llvm.codegen import compile_node  # noqa: E402
from pytensor.link.llvm.planning.signature import Passing  # noqa: E402


rng = np.random.default_rng(42)


def run_node(node, *values, provided=None, provided_layouts=None):
    """Compile `node` alone and call its C ABI wrapper on `values`."""
    c = compile_node(node, provided=provided_layouts)
    outs = []
    for k, (o, spec) in enumerate(zip(node.outputs, c.signature.outputs, strict=True)):
        if spec.passing is Passing.CALLER_BUFFER:
            arr = None if provided is None else provided[k]
            outs.append(
                np.empty(o.type.shape, dtype=o.type.dtype) if arr is None else arr
            )
        else:
            outs.append((np.dtype(o.type.dtype), o.type.ndim))
    # constants are inputs of the node function too
    ins = []
    it = iter(values)
    for i in node.inputs:
        ins.append(  # noqa: PERF401
            np.asarray(
                i.data if isinstance(i, Constant) else next(it), dtype=i.type.dtype
            )
        )
    return ir.call_kernel(c.address, ins, outs)


def reference(out, inputs, values):
    f = pytensor.function(inputs, out, mode="FAST_COMPILE", on_unused_input="ignore")
    return f(*values)


def check(out, inputs, values, rtol=1e-12, atol=1e-14):
    """Run the node computing `out`, on its actual inputs (evaluated by reference)."""
    node = out.owner
    node_inputs = [i for i in node.inputs if not isinstance(i, Constant)]
    in_values = reference(node_inputs, inputs, values) if node_inputs else []
    (res,) = run_node(node, *in_values)
    np.testing.assert_allclose(
        res, reference(out, inputs, values), rtol=rtol, atol=atol
    )
    return res


# ------------------------------------------------------------------ the ir wrapper


@pytest.mark.parametrize(
    "bad",
    [
        lambda b, a, k: b.fadd(a, k),
        lambda b, a, k: b.add(a, a),
        lambda b, a, k: b.ret(k),
        lambda b, a, k: b.load(ir.f64, a),
        lambda b, a, k: b.select(a, a, a),
        lambda b, a, k: b.trunc(k, ir.i64),
        lambda b, a, k: b.extract(a, 0),
        lambda b, a, k: b.const_int(ir.i8, 300),
        lambda b, a, k: b.intrinsic(ir.Intrinsic.Sqrt, [k]),
    ],
)
def test_ir_rejects_bad_instructions(bad):
    m = ir.Module("bad")
    g = m.function("g", [ir.f64, ir.i64], ir.f64)
    b = g.builder()
    a, k = g.params
    with pytest.raises(ValueError):
        bad(b, a, k)


def test_ir_rejects_values_from_elsewhere():
    m = ir.Module("m1")
    f = m.function("f", [ir.f64], ir.f64)
    g = m.function("g", [ir.f64], ir.f64)
    bf, bg = f.builder(), g.builder()
    (x,) = f.params
    with pytest.raises(ValueError, match="different function"):
        bg.ret(x)
    other = ir.Module("m2").function("h", [ir.f64], ir.f64)
    with pytest.raises(ValueError, match="different module"):
        bf.ret(other.params[0])
    bf.ret(x)
    with pytest.raises(ValueError, match="ended"):
        bf.fadd(x, x)


def test_target():
    host = ir.Target.host()
    assert ir.Module("m").target == host == ir.Target()
    assert host.runs_here and host.pointer_bits == 64
    generic = ir.Target(cpu="generic", features="", vector_variants=[])
    assert generic != host and len({generic, host, ir.Target.host()}) == 2
    m = ir.Module("m", target=generic)
    assert m.target == generic
    f = m.function("f", [ir.f64], ir.f64, exported=True)
    b = f.builder()
    b.ret(b.libm(ir.Libm.Exp, [f.params[0]]))
    assert "vector-function-abi-variant" not in m.ir()
    m.compile()
    # the kernel ABI's array as the runtime lays it out here
    from pytensor_llvm import runtime

    assert host.ptarray_offsets == runtime.PTARRAY_OFFSETS
    assert host.ptarray_size == runtime.PTARRAY_SIZE
    # wasm32: 32-bit pointers; its code can only be exported
    wasm = ir.Target.wasm32()
    assert (wasm.pointer_bits, wasm.ptarray_size, wasm.runs_here) == (32, 28, False)
    m = ir.Module("m", target=wasm)
    f = m.function("f", [ir.f64], ir.f64, exported=True)
    f.builder().ret(f.params[0])
    with pytest.raises(ValueError, match="can't run in this process"):
        m.compile()


def test_ir_invalid_module_is_an_error():
    m = ir.Module("noret")
    f = m.function("f", [], ir.i32, exported=True)
    f.builder()  # body never returns
    with pytest.raises(ValueError, match="invalid IR"):
        m.compile()


# ------------------------------------------------------------------ Elemwise


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_elemwise_float_ops(dtype):
    x = pt.vector("x", dtype=dtype)
    y = pt.vector("y", dtype=dtype)
    xv = (rng.random(37) + 0.5).astype(dtype)
    yv = (rng.random(37) + 0.5).astype(dtype)
    tol = dict(rtol=1e-5, atol=1e-6) if dtype == "float32" else {}
    for e in [
        x + y,
        x * y - x,
        x / y,
        x**y,
        pt.exp(x),
        pt.log1p(x),
        pt.sqrt(x),
        pt.tanh(x),
        pt.arctan2(x, y),
        pt.maximum(x, y),
        pt.sigmoid(x),
        pt.softplus(x - 1),
        pt.gammaln(x),
        pt.erf(x - 1),
        pt.erfcx(4 * x - 3),
        pt.switch(x > y, x, y),
        x // y,
        x % y,
    ]:
        check(e, [x, y], [xv, yv], **tol)


def test_erfcx():
    """Both sides of the switch to the asymptotic series at 12, overflow and the
    special values. (scipy, the reference, is itself off by up to 6e-14 for large
    negative x.)"""
    x = pt.vector("x")
    special = [11.9999999, 12.0, 1e300, -27.0, np.inf, -np.inf, np.nan]
    values = np.concatenate([np.linspace(-26.5, 40, 1001), special])
    check(pt.erfcx(x), [x], [values], rtol=1e-13, atol=0)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_sigmoid_softplus_accuracy(dtype):
    """Within a few ULP over |x| up to 1e3, including the lower tail where sigmoid
    is subnormal, and the special values."""
    from scipy.special import expit

    x = pt.vector("x", dtype=dtype)
    grid = np.geomspace(1e-300 if dtype == "float64" else 1e-37, 1e3, 2001)
    grid = np.concatenate([grid, np.linspace(0, 750, 1501)])
    special = [0.0, -0.0, np.inf, -np.inf, np.nan]
    values = np.concatenate([grid, -grid, special]).astype(dtype)
    tiny = np.finfo(dtype).smallest_subnormal
    rtol = 4 * np.finfo(dtype).eps
    v = values.astype("float64")
    with np.errstate(invalid="ignore", over="ignore"):
        softplus_ref = np.logaddexp(0.0, v)
        # expit flushes to zero where exp(-x) overflows
        sigmoid_ref = np.where(v < 0, np.exp(v) / (1 + np.exp(v)), expit(v))
    for out, ref in [(pt.sigmoid(x), sigmoid_ref), (pt.softplus(x), softplus_ref)]:
        (res,) = run_node(out.owner, values)
        # the subnormal results have fewer digits: an absolute error of a few of them
        np.testing.assert_allclose(res, ref.astype(dtype), rtol=rtol, atol=4 * tiny)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_gammaln_psi(dtype):
    """Every branch of the table kernels: below 1, each octave of [1, 64), Stirling,
    the zeros at 1, 2 and x0, and the fallback for x <= 0 and NaN."""
    x = pt.vector("x", dtype=dtype)
    special = [1.0, 2.0, 1.4616321449683622, 4.0, 63.99, 64.0, 1e-30, np.inf]
    special += [0.0, np.nan]
    values = np.concatenate([np.geomspace(1e-3, 1e5, 997), special]).astype(dtype)
    tol = dict(rtol=1e-6, atol=1e-6) if dtype == "float32" else {}
    check(pt.gammaln(x), [x], [values], **tol)
    check(pt.psi(x), [x], [values], **tol)


@pytest.mark.parametrize(
    "dtype", ["int64", "int32", "int8", "uint8", "uint16", "uint32", "uint64"]
)
def test_elemwise_int_ops(dtype):
    x = pt.vector("x", dtype=dtype)
    y = pt.vector("y", dtype=dtype)
    info = np.iinfo(dtype)
    lo, hi = max(info.min, -100), min(info.max, 100)
    xv = rng.integers(lo, hi, 50).astype(dtype)
    yv = rng.integers(lo, hi, 50).astype(dtype)
    yv[:5] = 0
    if info.min < 0:
        xv[5], yv[5] = info.min, -1
    for e in [
        x + y,
        x * y,
        x - y,
        x // y,
        x % y,
        pt.maximum(x, y),
        pt.minimum(x, y),
        x < y,
        pt.eq(x, y),
        abs(x),
        x & y,
    ]:
        check(e, [x, y], [xv, yv])


def test_elemwise_bool_and_mixed_dtypes():
    x = pt.vector("x", dtype="bool")
    y = pt.vector("y", dtype="int32")
    z = pt.vector("z", dtype="float32")
    xv = rng.random(20) > 0.5
    yv = rng.integers(-5, 5, 20).astype("int32")
    zv = rng.random(20).astype("float32")
    check(x & (y > 0), [x, y], [xv, yv])
    check(y * z + x, [x, y, z], [xv, yv, zv], rtol=1e-6)
    check(pt.switch(x, y, z), [x, y, z], [xv, yv, zv])


def test_elemwise_broadcasting_and_strides():
    x = pt.matrix("x")
    r = pt.row("r")
    c = pt.col("c")
    s = pt.scalar("s")
    e = pt.exp(x) * r + c - s
    vals = [rng.random((10, 8))[::2, 1::2], rng.random((1, 4)), rng.random((5, 1)), 2.0]
    check(e, [x, r, c, s], vals)
    check(e, [x, r, c, s], [v.T.copy().T if hasattr(v, "T") else v for v in vals])


def test_elemwise_composite():
    x = pt.vector("x")
    y = pt.vector("y")
    a, bb = ps.float64(), ps.float64()
    comp = ps.Composite([a, bb], [ps.exp(a) * bb + ps.log1p(bb), ps.sqr(a - bb)])
    outs = pt.elemwise.Elemwise(comp)(x, y)
    node = outs[0].owner
    xv, yv = rng.random(13), rng.random(13)
    r1, r2 = run_node(node, xv, yv)
    np.testing.assert_allclose(r1, np.exp(xv) * yv + np.log1p(yv))
    np.testing.assert_allclose(r2, (xv - yv) ** 2)


def test_elemwise_shape_mismatch_raises():
    x = pt.vector("x")
    y = pt.vector("y")
    with pytest.raises(RuntimeError, match="shape mismatch"):
        run_node((x + y).owner, np.ones(3), np.ones(4))


def test_provided_output_with_any_strides():
    from pytensor.link.llvm.layout import Layout

    x = pt.tensor("x", shape=(4, 6))
    node = pt.exp(x).owner
    big = np.zeros((8, 12))
    view = big[::2, ::2]  # a strided slice of a larger array
    xv = rng.random((4, 6))
    # code generated for provided memory of any strides
    (res,) = run_node(node, xv, provided=[view], provided_layouts=[Layout.dynamic(2)])
    np.testing.assert_allclose(big[::2, ::2], np.exp(xv))
    assert big[1::2].sum() == 0 and big[:, 1::2].sum() == 0
    assert res is view


def test_scalar_type_nodes_have_no_kernel_abi():
    a = ps.float64("a")
    node = ps.exp(a).owner
    with pytest.raises(ValueError, match="no kernel ABI"):
        compile_node(node)


# ------------------------------------------------------------------ CAReduce


@pytest.mark.parametrize("axis", [None, 0, 1, (0, 2), 2])
@pytest.mark.parametrize("op", [pt.sum, pt.max, pt.min, pt.prod])
def test_careduce(op, axis):
    x = pt.tensor3("x")
    xv = rng.random((4, 5, 6)) + 0.5
    check(op(x, axis=axis), [x], [xv])
    check(op(x, axis=axis), [x], [xv[:, ::-1, ::2]])


def test_careduce_bool_and_int_accumulators():
    x = pt.matrix("x", dtype="bool")
    xv = rng.random((5, 7)) > 0.3
    check(pt.all(x, axis=1), [x], [xv])
    check(pt.any(x), [x], [xv])
    y = pt.matrix("y", dtype="int8")
    yv = rng.integers(-100, 100, (6, 9)).astype("int8")
    check(pt.sum(y, axis=0), [y], [yv])  # accumulates in int64
    check(pt.max(y), [y], [yv])


def test_careduce_acc_dtype_uses_a_temporary():
    x = pt.tensor("x", shape=(30, 4), dtype="float32")
    e = pt.sum(x, axis=0, acc_dtype="float64")
    node = e.owner
    xv = rng.random((30, 4)).astype("float32")
    (res,) = run_node(node, xv)
    np.testing.assert_allclose(res, xv.astype("float64").sum(0), rtol=1e-6)


def test_empty_arrays():
    x = pt.matrix("x")
    z = np.zeros((0, 3))
    for e in [
        pt.exp(x),
        pt.sum(x, axis=1),
        pt.sum(x),
        pt.prod(x, axis=0),
        pt.max(x, axis=1),
    ]:
        (res,) = run_node(e.owner, z)
        np.testing.assert_allclose(res, reference(e, [x], [z]))
    for e in [pt.max(x, axis=0), pt.max(x)]:
        with pytest.raises(RuntimeError, match="zero-size array"):
            run_node(e.owner, z)


def test_alias_metadata_on_array_accesses():
    # inputs and written outputs get scopes and TBAA tags; the gather's inner row copy
    # then doesn't reload the index (and vectorizes)
    from pytensor.link.llvm.codegen.kernel_module import KernelModule
    from pytensor.link.llvm.codegen.node import build_node_function

    x = pt.matrix("x")
    i = pt.vector("i", dtype="int32")
    node = x[i].owner
    unit = KernelModule.new("alias_test")
    build_node_function(unit, node, "gather")
    text = unit.module.ir()
    assert "!alias.scope" in text and "!noalias" in text and "!tbaa" in text
    assert "pt.alias_test.gather.i0" in text and "pt.alias_test.gather.o0" in text
