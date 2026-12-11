"""Emitters of the scalar math functions: LLVM intrinsics, libm calls, functions of the
Rust runtime, and functions generated here (`gamma.py`, Sigmoid, Softplus, Log1mexp)."""

from __future__ import annotations

import math

import pytensor.scalar.basic as ps
import pytensor.scalar.math as psm
from pytensor.link.llvm.codegen.num import Num, constant
from pytensor.link.llvm.codegen.types import ir
from pytensor.link.llvm.dispatch.scalar import gamma
from pytensor.link.llvm.dispatch.scalar.registry import (
    conv,
    floats_only,
    ir_intrinsic,
    nums,
    register,
)


def _intrinsic_op(name):
    def fn(b, args, out):
        return ir_intrinsic(b, name, conv(b, args, 0, out))

    return fn


for _cls, _name in [
    (ps.Sqrt, "Sqrt"),
    (ps.Floor, "Floor"),
    (ps.Ceil, "Ceil"),
    (ps.Trunc, "Trunc"),
    (ps.RoundHalfToEven, "RoundEven"),
    (ps.RoundHalfAwayFromZero, "Round"),
]:
    register(_cls, supports=floats_only)(_intrinsic_op(_name))


def _libm_op(name, arity=1):
    def fn(b, args, out):
        return b.libm(
            getattr(ir.Libm, name), [conv(b, args, k, out) for k in range(arity)]
        )

    return fn


# libm calls, not intrinsics: LLVM only vectorizes them through libmvec when the call
# carries a vector-function-abi-variant attribute (see Builder.libm)
for _cls, _name in [
    (ps.Exp, "Exp"),
    (ps.Exp2, "Exp2"),
    (ps.Log, "Log"),
    (ps.Log2, "Log2"),
    (ps.Log10, "Log10"),
    (ps.Sin, "Sin"),
    (ps.Cos, "Cos"),
    (ps.Expm1, "Expm1"),
    (ps.Log1p, "Log1p"),
    (ps.Tan, "Tan"),
    (ps.Tanh, "Tanh"),
    (ps.Sinh, "Sinh"),
    (ps.Cosh, "Cosh"),
    (ps.ArcSin, "Asin"),
    (ps.ArcCos, "Acos"),
    (ps.ArcTan, "Atan"),
    (ps.ArcSinh, "Asinh"),
    (ps.ArcCosh, "Acosh"),
    (ps.ArcTanh, "Atanh"),
    (psm.Erf, "Erf"),
    (psm.Erfc, "Erfc"),
]:
    register(_cls, supports=floats_only)(_libm_op(_name))
register(ps.ArcTan2, supports=floats_only)(_libm_op("Atan2", 2))


def _rust_op(name):
    def fn(b, args, out):
        return b.rust_math(getattr(ir.RustMath, name), conv(b, args, 0, out))

    return fn


register(psm.Gamma, supports=floats_only)(_rust_op("Gamma"))
register(psm.Erfcx, supports=floats_only)(_rust_op("Erfcx"))


@register(psm.GammaLn, supports=floats_only)
def _(b, args, out):
    return gamma.gammaln(b, conv(b, args, 0, out), out)


@register(psm.Psi, supports=floats_only)
def _(b, args, out):
    return gamma.psi(b, conv(b, args, 0, out), out)


@register(psm.Sigmoid, supports=floats_only)
def _(b, args, out):
    """(x >= 0 ? 1 : e) / (1 + e) with e = exp(-|x|): accurate in the lower tail, and
    LLVM reuses the exp of a Softplus of the same input."""
    (x,) = nums(b, args, out)
    e = Num(b, b.libm(ir.Libm.Exp, [(-abs(x)).value]), out)
    return (x >= 0.0).select(1.0, e) / (e + 1.0)


@register(psm.Softplus, supports=floats_only)
def _(b, args, out):
    """max(x, 0) + log1p(exp(-|x|)), branch-free like the C and Numba backends."""
    (x,) = nums(b, args, out)
    e = b.libm(ir.Libm.Exp, [(-abs(x)).value])
    return x.maximum(0.0) + Num(b, b.libm(ir.Libm.Log1p, [e]), out)


@register(psm.Log1mexp, supports=floats_only)
def _(b, args, out):
    x = conv(b, args, 0, out)
    # a branch, not a select: where the loop isn't vectorized, only one pair of libm
    # calls runs (the vectorizer if-converts it)
    (result,) = b.if_else(
        b.fcmp(ir.FCmp.OLT, x, constant(b, out, math.log(0.5))),
        lambda: b.libm(ir.Libm.Log1p, [b.fneg(b.libm(ir.Libm.Exp, [x]))]),
        lambda: b.libm(ir.Libm.Log, [b.fneg(b.libm(ir.Libm.Expm1, [x]))]),
    )
    return result
