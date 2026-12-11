"""The registry of scalar op emitters, and the helpers emitters are written with.

`llvm_scalar` maps a scalar op class to its emitter, `scalar_supported` says whether an
emitter handles the output types. Emitters are registered with `register`. For example,
in `basic.py`:

    @register(ps.Sub)
    def _(b, args, out):
        x, y = nums(b, args, out)
        return x - y
"""

from __future__ import annotations

from functools import singledispatch

import pytensor.scalar.basic as ps
from pytensor.link.llvm.codegen.num import Num, cast
from pytensor.link.llvm.codegen.types import ir
from pytensor.link.llvm.types import element_type


@singledispatch
def llvm_scalar(op, b, args: list, out_types: list) -> list:
    raise NotImplementedError(f"LLVM backend: scalar op {op} is not supported")


@singledispatch
def scalar_supported(op, out_types: list) -> bool:
    """Can `llvm_scalar` emit `op` with outputs of `out_types` (ScalarTypes)? Default:
    it has an emitter. `register(..., supports=)` adds a rule on the output type."""
    return llvm_scalar.dispatch(type(op)) is not llvm_scalar.dispatch(object)


def graph_supported(fgraph) -> bool:
    """Can every scalar op of the scalar graph `fgraph` be emitted (a Composite's, a
    ScalarLoop's)?"""
    for node in fgraph.toposort():
        try:
            out_types = [element_type(var.type) for var in node.outputs]
            for var in node.inputs:
                element_type(var.type)
        except NotImplementedError:
            return False
        if not scalar_supported(node.op, out_types):
            return False
    return True


def floats_only(scalar_type) -> bool:
    """A rule for `register`: the op is emitted for float outputs only."""
    return scalar_type in ps.float_types


def emit_scalar(op, b, args, out_types):
    """Emit scalar op `op` on `args` ((value, ScalarType) pairs) for outputs of
    `out_types`; return the output values."""
    out_types = [element_type(t) for t in out_types]
    return llvm_scalar(op, b, args, out_types)


def _single(fn):
    """Register helper: fn(b, args, out_type) -> value (or a Num of the output type)."""

    def wrapper(op, b, args, out_types):
        (out,) = out_types
        result = fn(b, args, out)
        if isinstance(result, Num):
            if result.scalar_type != out:
                raise AssertionError(
                    f"scalar op {op}: emitted {result.scalar_type} for an output of {out}"
                )
            result = result.value
        return [result]

    return wrapper


def register(*classes, supports=None):
    """Register `fn(b, args, out_type)` as the emitter of the scalar ops `classes`.
    `supports(out_type) -> bool`: the output types it handles (default: all)."""

    def deco(fn):
        w = _single(fn)
        for c in classes:
            llvm_scalar.register(c)(w)
            if supports is not None:
                scalar_supported.register(c)(
                    lambda op, out_types: supports(out_types[0])
                )
        return fn

    return deco


def conv(b, args, k, scalar_type):
    v, d = args[k]
    return cast(b, v, d, scalar_type)


def nums(b, args, scalar_type) -> list[Num]:
    """The arguments converted to `scalar_type`."""
    return [Num(b, v, d).astype(scalar_type) for v, d in args]


def ir_intrinsic(b, name, *xs):
    return b.intrinsic(getattr(ir.Intrinsic, name), list(xs))
