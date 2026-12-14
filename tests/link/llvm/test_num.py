"""`Num`: operators on values of a ScalarType, checked against numpy."""

import ctypes
import itertools
import operator

import numpy as np
import pytest


ir = pytest.importorskip("pytensor_llvm.ir")

import pytensor.scalar as ps  # noqa: E402
from pytensor.link.llvm.codegen.num import Num  # noqa: E402
from pytensor.link.llvm.codegen.types import value_type  # noqa: E402
from pytensor.link.llvm.types import SUPPORTED_TYPES  # noqa: E402


#: the supported dtypes, as strings (the tests' parameters, and numpy's)
SUPPORTED_DTYPES = [t.dtype for t in SUPPORTED_TYPES]
T = ps.get_scalar_type  # dtype string -> ScalarType


CTYPES = {
    "float64": ctypes.c_double,
    "float32": ctypes.c_float,
    "int64": ctypes.c_int64,
    "int32": ctypes.c_int32,
    "int16": ctypes.c_int16,
    "int8": ctypes.c_int8,
    "uint8": ctypes.c_uint8,
    "uint16": ctypes.c_uint16,
    "uint32": ctypes.c_uint32,
    "uint64": ctypes.c_uint64,
    "bool": ctypes.c_bool,
}

VALUES = {
    "f": [0.0, 1.5, -2.25, 7.0, -0.5, np.inf, np.nan],
    "i": [0, 1, -1, 3, -7, 100, -128, 127],
    "u": [0, 1, 3, 7, 100, 255],
    "b": [False, True],
}


def compile_binary_op(dtype, fn, out=None):
    """A C function (x, y) -> fn(Num x, Num y) of `dtype`."""
    out = out or dtype
    m = ir.Module("num")
    f = m.function("f", [value_type(T(dtype))] * 2, value_type(T(out)), exported=True)
    b = f.builder()
    x, y = (Num(b, p, T(dtype)) for p in f.params)
    r = fn(x, y)
    assert r.scalar_type == T(out)
    b.ret(r.value)
    c = m.compile()
    cf = ctypes.CFUNCTYPE(CTYPES[out], CTYPES[dtype], CTYPES[dtype])(c.address("f"))
    cf._keep = c
    return cf


def _assert_matches_numpy(cf, ref, dtype, out, pairs):
    """Check that the compiled function `cf` gives what the numpy function `ref` gives
    for each pair of values (x, y) of `pairs`, both cast to the output dtype `out`."""
    with np.errstate(all="ignore"):
        for x, y in pairs:
            want = np.asarray(ref(x, y)).astype(out)
            got = np.asarray(cf(x.item(), y.item())).astype(out)
            np.testing.assert_array_equal(got, want, err_msg=f"{dtype}: {x!r}, {y!r}")


def check_binary_op(dtype, fn, ref=None, out=None, skip=lambda x, y: False):
    """Check the operator `fn` on two Nums of `dtype` against `ref`, by default `fn`
    itself applied to numpy scalars, for every pair of the test values of the dtype
    except those `skip` rejects. `out`: the result's dtype, if not `dtype`.

    For example, `check_binary_op("int8", operator.add)` checks that adding two int8
    Nums wraps around like numpy does."""
    values = [np.dtype(dtype).type(v) for v in VALUES[np.dtype(dtype).kind]]
    pairs = [(x, y) for x, y in itertools.product(values, values) if not skip(x, y)]
    cf = compile_binary_op(dtype, fn, out)
    _assert_matches_numpy(cf, ref or fn, dtype, out or dtype, pairs)


def check_unary_op(dtype, fn, ref=None, out=None, skip=lambda x: False):
    """`check_binary_op` for an operator on one Num: `fn` and `ref` take one value, and
    each test value is checked once.

    For example, `check_unary_op("float32", abs)`."""
    ref = ref or fn
    values = [np.dtype(dtype).type(v) for v in VALUES[np.dtype(dtype).kind]]
    pairs = [(x, x) for x in values if not skip(x)]
    cf = compile_binary_op(dtype, lambda x, y: fn(x), out)
    _assert_matches_numpy(cf, lambda x, y: ref(x), dtype, out or dtype, pairs)


NUMERIC = [d for d in SUPPORTED_DTYPES if d != "bool"]
INTS = [d for d in NUMERIC if not d.startswith("float")]


@pytest.mark.parametrize("dtype", NUMERIC)
@pytest.mark.parametrize(
    "op", [operator.add, operator.sub, operator.mul], ids=["add", "sub", "mul"]
)
def test_arithmetic(dtype, op):
    check_binary_op(dtype, op)


@pytest.mark.parametrize("dtype", NUMERIC)
def test_floor_division_and_modulo_follow_numpy(dtype):
    # numpy: integers give 0 for a zero divisor, MIN // -1 wraps. Floats are
    # floor(x / y) and x - floor(x / y) * y (like PyTensor's C code), which differs
    # from numpy for infinite operands.
    def skip(x, y):
        return dtype.startswith("float") and not (np.isfinite(x) and np.isfinite(y))

    check_binary_op(dtype, operator.floordiv, skip=skip)
    check_binary_op(dtype, operator.mod, skip=skip)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_true_division(dtype):
    check_binary_op(dtype, operator.truediv)
    check_binary_op(dtype, lambda x, y: 1.0 / y)


@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
@pytest.mark.parametrize(
    "op",
    [operator.lt, operator.le, operator.gt, operator.ge],
    ids=["lt", "le", "gt", "ge"],
)
def test_comparisons(dtype, op):
    check_binary_op(dtype, op, out="bool")


@pytest.mark.parametrize("dtype", SUPPORTED_DTYPES)
def test_eq_ne_minimum_maximum(dtype):
    check_binary_op(dtype, lambda x, y: x.eq(y), operator.eq, out="bool")
    check_binary_op(dtype, lambda x, y: x.ne(y), operator.ne, out="bool")
    check_binary_op(dtype, lambda x, y: x.maximum(y), np.maximum)
    check_binary_op(dtype, lambda x, y: x.minimum(y), np.minimum)


@pytest.mark.parametrize("dtype", [*INTS, "bool"])
def test_bits(dtype):
    check_binary_op(dtype, operator.and_)
    check_binary_op(dtype, operator.or_)
    check_binary_op(dtype, operator.xor)
    check_binary_op(dtype, lambda x, y: ~x & y)


def test_booleans_add_and_multiply_like_numpy():
    check_binary_op("bool", operator.add, np.logical_or)
    check_binary_op("bool", operator.mul, np.logical_and)


@pytest.mark.parametrize("dtype", NUMERIC)
def test_unary_select_and_literals(dtype):
    check_unary_op(dtype, abs)
    if not dtype.startswith("uint"):
        check_unary_op(dtype, operator.neg)
    check_binary_op(
        dtype,
        lambda x, y: (x < y).select(x, y + 1),
        lambda x, y: np.where(x < y, x, y + type(y)(1)),
    )
    check_binary_op(
        dtype,
        lambda x, y: (x > 3).select(1, y),
        lambda x, y: np.where(x > 3, type(y)(1), y),
    )
    check_binary_op(
        dtype, lambda x, y: 2 * x - 1 + y, lambda x, y: type(x)(2) * x - type(x)(1) + y
    )
    check_unary_op(dtype, lambda x: 3 - x, lambda x: type(x)(3) - x)


@pytest.mark.parametrize("src", SUPPORTED_DTYPES)
@pytest.mark.parametrize("dst", SUPPORTED_DTYPES)
def test_astype(src, dst):
    # A float cast to an integer is only defined for finite values in the integer's
    # range. test_float_to_int_saturates checks what happens to the others.
    def skip(x):
        if not (src.startswith("float") and dst in INTS):
            return False
        info = np.iinfo(dst)
        return not (np.isfinite(x) and info.min <= x <= info.max)

    check_unary_op(src, lambda x: x.astype(T(dst)), lambda x: x, out=dst, skip=skip)


@pytest.mark.parametrize("src", ["float64", "float32"])
@pytest.mark.parametrize("dst", INTS)
def test_float_to_int_saturates(src, dst):
    info = np.iinfo(dst)
    cf = compile_binary_op(src, lambda x, y: x.astype(T(dst)), out=dst)
    values = [0.0, -0.5, 0.9, -1.0, 127.9, 200.5, 300.0, -300.0, 4e4, -4e4, 3e9, -3e9]
    values += [1e30, -1e30, np.inf, -np.inf, np.nan, info.min, info.max]
    for v in values:
        x = np.dtype(src).type(v).item()
        # out of range (or infinite) saturates, NaN gives 0, the rest truncates
        want = (
            0
            if np.isnan(x)
            else info.max
            if x == np.inf
            else info.min
            if x == -np.inf
            else int(x)
        )
        assert cf(x, x) == min(max(want, info.min), info.max), (src, dst, x)


def test_mistakes_raise():
    m = ir.Module("num")
    f = m.function("f", [ir.i64, ir.f64, ir.i32], ir.i64)
    b = f.builder()
    i, x, j = (
        Num(b, f.params[0], ps.int64),
        Num(b, f.params[1], ps.float64),
        Num(b, f.params[2], ps.int32),
    )
    with pytest.raises(TypeError, match="convert one with astype"):
        i + j
    with pytest.raises(TypeError, match="the float 1\\.5"):
        i + 1.5
    with pytest.raises(TypeError, match="not a Python condition"):
        if i < 3:
            pass
    with pytest.raises(TypeError, match="wrap IR values"):
        i + f.params[0]
    with pytest.raises(TypeError, match="compare it first"):
        i.select(i, i)
    with pytest.raises(NotImplementedError, match="not defined for int64"):
        i / 2
    with pytest.raises(NotImplementedError, match="not defined for float64"):
        x & x
    # `==` is identity, so Nums can be dictionary keys
    assert (i == i) is True and (i == Num(b, f.params[0], ps.int64)) is False
    assert {i: 1}[i] == 1


def test_constants_stay_constants():
    m = ir.Module("num")
    b = m.function("f", [ir.i64], ir.i64).builder()
    n = Num.const(b, ps.int64, 6)
    assert (
        (n * 2 + 1).const_value == 13
        and (n // 4).const_value == 1
        and (n % 4).const_value == 2
    )
    assert (n < 7).const_value is True and (n < 7).select(n, 0).const_value == 6
    assert (
        Num.const(b, ps.uint8, 255).const_value == 255
        and Num.const(b, ps.uint64, 2**64 - 1).const_value == 2**64 - 1
        and Num.const(b, ps.float64, 0.5).const_value == 0.5
    )
