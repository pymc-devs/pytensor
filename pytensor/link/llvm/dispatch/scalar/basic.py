"""Emitters of the scalar ops of `pytensor.scalar.basic` that aren't math functions:
arithmetic, comparisons, logic and conversions."""

from __future__ import annotations

import math
import operator
from functools import reduce

import numpy as np

import pytensor.scalar.basic as ps
from pytensor.link.llvm.codegen.num import Num, cast, constant
from pytensor.link.llvm.codegen.types import ir, value_bits
from pytensor.link.llvm.dispatch.scalar.registry import (
    conv,
    floats_only,
    ir_intrinsic,
    nums,
    register,
)
from pytensor.link.llvm.types import element_type


# ------------------------------------------------------------------ arithmetic


@register(ps.Add)
def _(b, args, out):
    return reduce(operator.add, nums(b, args, out))


@register(ps.Mul)
def _(b, args, out):
    return reduce(operator.mul, nums(b, args, out))


@register(ps.Sub)
def _(b, args, out):
    x, y = nums(b, args, out)
    return x - y


@register(ps.TrueDiv, supports=floats_only)
def _(b, args, out):
    x, y = nums(b, args, out)
    return x / y


@register(ps.IntDiv)
def _(b, args, out):
    """Python floor division; x // 0 == 0 for integers, like numpy."""
    x, y = nums(b, args, out)
    return x // y


@register(ps.Mod)
def _(b, args, out):
    """Python modulo (sign of the divisor); x % 0 == 0 for integers, like numpy."""
    x, y = nums(b, args, out)
    return x % y


@register(ps.Pow, supports=lambda out: out != ps.bool)
def _(b, args, out):
    if out in ps.float_types:
        return b.libm(ir.Libm.Pow, [conv(b, args, 0, out), conv(b, args, 1, out)])
    return int_pow(b, conv(b, args, 0, out), conv(b, args, 1, out), out)


def int_pow(b, x, e, scalar_type):
    """x**e by squaring (wrapping like numpy). A negative e gives 1 for x == 1,
    +-1 for x == -1 and 0 otherwise, as an integer truncation of the real power."""
    one, zero = constant(b, scalar_type, 1), constant(b, scalar_type, 0)
    bits = value_bits(scalar_type)

    def step(_i, acc, base, k):
        odd = b.ne(b.and_(k, one), zero)
        k2 = b.lshr(k, one)
        return [
            b.select(odd, b.mul(acc, base), acc),
            b.mul(base, base),
            k2,
            b.eq(k2, zero),
        ]

    acc, _, _, _ = b.fold(constant(b, ps.int64, bits), [one, x, e], step, until=True)
    if scalar_type not in ps.int_types:
        return acc
    neg = b.slt(e, zero)
    minus_one = constant(b, scalar_type, -1)
    odd_e = b.ne(b.and_(e, one), zero)
    at_neg = b.select(
        b.eq(x, one),
        one,
        b.select(b.eq(x, minus_one), b.select(odd_e, minus_one, one), zero),
    )
    return b.select(neg, at_neg, acc)


@register(ps.Maximum, ps.ScalarMaximum)
def _(b, args, out):
    x, y = nums(b, args, out)
    return x.maximum(y)


@register(ps.Minimum, ps.ScalarMinimum)
def _(b, args, out):
    x, y = nums(b, args, out)
    return x.minimum(y)


@register(ps.Clip)
def _(b, args, out):
    x, lo, hi = nums(b, args, out)
    # as `ps.Clip`: `lo` wins when lo > hi (unlike min(max(x, lo), hi))
    return (x < lo).select(lo, (x > hi).select(hi, x))


@register(ps.Neg)
def _(b, args, out):
    (x,) = nums(b, args, out)
    return -x


@register(ps.Abs)
def _(b, args, out):
    (x,) = nums(b, args, out)
    return abs(x)


@register(ps.Sign)
def _(b, args, out):
    (x,) = nums(b, args, out)
    return (x > 0).select(1, (x < 0).select(-1, x))  # keeps 0 and NaN


@register(ps.Sqr)
def _(b, args, out):
    (x,) = nums(b, args, out)
    return x * x


@register(ps.Reciprocal, supports=floats_only)
def _(b, args, out):
    (x,) = nums(b, args, out)
    return 1.0 / x


# ------------------------------------------------------------------ comparisons & logic


def _upcast(*types):
    return element_type(str(np.result_type(*(t.dtype for t in types))))


def _comparison(compare):
    def fn(b, args, out):
        x, y = nums(b, args, _upcast(args[0][1], args[1][1]))
        return compare(x, y).astype(out)

    return fn


register(ps.LT)(_comparison(operator.lt))
register(ps.GT)(_comparison(operator.gt))
register(ps.LE)(_comparison(operator.le))
register(ps.GE)(_comparison(operator.ge))
register(ps.EQ)(_comparison(Num.eq))
register(ps.NEQ)(_comparison(Num.ne))


@register(ps.IsNan)
def _(b, args, out):
    x, d = args[0]
    if d not in ps.float_types:
        return constant(b, out, 0)
    return cast(b, b.fcmp(ir.FCmp.UNO, x, x), ps.bool, out)


@register(ps.IsInf)
def _(b, args, out):
    x, d = args[0]
    if d not in ps.float_types:
        return constant(b, out, 0)
    c = b.fcmp(ir.FCmp.OEQ, ir_intrinsic(b, "Fabs", x), constant(b, d, math.inf))
    return cast(b, c, ps.bool, out)


@register(ps.Switch)
def _(b, args, out):
    x, y = nums(b, args[1:], out)
    return Num(b, *args[0]).astype(ps.bool).select(x, y)


def _bitwise(op):
    def fn(b, args, out):
        return op(*nums(b, args, out))

    return fn


def _not_float(out) -> bool:
    return out not in ps.float_types


register(ps.AND, supports=_not_float)(_bitwise(operator.and_))
register(ps.OR, supports=_not_float)(_bitwise(operator.or_))
register(ps.XOR, supports=_not_float)(_bitwise(operator.xor))
register(ps.Invert, supports=_not_float)(_bitwise(operator.invert))


# ------------------------------------------------------------------ conversions


@register(ps.Identity, ps.Cast)
def _(b, args, out):
    return conv(b, args, 0, out)


@register(ps.Second)
def _(b, args, out):
    return conv(b, args, 1, out)
