"""Emitters of the scalar ops with an inner scalar graph: Composite, and ScalarLoop."""

from __future__ import annotations

import pytensor.scalar.basic as ps
from pytensor.graph.basic import Constant
from pytensor.link.llvm.codegen.num import cast, constant
from pytensor.link.llvm.dispatch.scalar.registry import (
    emit_scalar,
    graph_supported,
    llvm_scalar,
    scalar_supported,
)
from pytensor.link.llvm.types import element_type
from pytensor.scalar.loop import ScalarLoop


def emit_inner(b, fg, args):
    """Emit the scalar graph `fg` on `args` ((value, ScalarType) per input); return the
    (value, ScalarType) of each output."""
    values = {}
    for i, (v, d) in zip(fg.inputs, args, strict=True):
        values[i] = (cast(b, v, d, element_type(i.type)), element_type(i.type))

    def get(var):
        if var in values:
            return values[var]
        if isinstance(var, Constant):
            d = element_type(var.type)
            return constant(
                b, d, var.data.item() if hasattr(var.data, "item") else var.data
            ), d
        raise NotImplementedError(f"LLVM backend: unresolved scalar variable {var}")

    for node in fg.toposort():
        outs = emit_scalar(
            node.op,
            b,
            [get(i) for i in node.inputs],
            [element_type(var.type) for var in node.outputs],
        )
        for var, v in zip(node.outputs, outs, strict=True):
            values[var] = (v, element_type(var.type))
    return [get(var) for var in fg.outputs]


@scalar_supported.register(ps.Composite)
@scalar_supported.register(ScalarLoop)
def _(op, out_types) -> bool:
    return graph_supported(op.fgraph)


@llvm_scalar.register(ps.Composite)
def _(op, b, args, out_types):
    outs = emit_inner(b, op.fgraph, args)
    return [cast(b, v, d, od) for (v, d), od in zip(outs, out_types, strict=True)]


@llvm_scalar.register(ScalarLoop)
def _(op, b, args, out_types):
    """The loop is a `fold` whose body is the inner graph, emitted inline; a while
    loop stops after the first step whose until flag is set (and returns the flag)."""
    (n, nd), *rest = args
    fg = op.fgraph
    n_carry = len(fg.outputs) - (1 if op.is_while else 0)
    carry_types = [element_type(i.type) for i in fg.inputs[:n_carry]]
    init = [
        cast(b, v, d, cd)
        for (v, d), cd in zip(rest[:n_carry], carry_types, strict=True)
    ]
    fixed = rest[n_carry:]

    def body(_i, *carry):
        outs = emit_inner(b, fg, [*zip(carry, carry_types), *fixed])
        new = [
            cast(b, v, d, cd)
            for (v, d), cd in zip(outs[:n_carry], carry_types, strict=True)
        ]
        if op.is_while:
            new.append(cast(b, *outs[n_carry], ps.bool))
        return new

    res = b.fold(cast(b, n, nd, ps.int64), init, body, until=op.is_while)
    types = [*carry_types, ps.bool] if op.is_while else carry_types
    return [cast(b, v, d, od) for v, d, od in zip(res, types, out_types, strict=True)]
