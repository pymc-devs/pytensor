"""A scalar op as a node of its own, applied to ScalarType values rather than inside an
Elemwise: its `llvm_supports`, `llvm_cache_key` and `llvm_emit`."""

from __future__ import annotations

import pytensor.scalar.basic as ps
from pytensor.link.llvm.dispatch.scalar.registry import emit_scalar, scalar_supported
from pytensor.link.llvm.registry import (
    llvm_cache_key,
    llvm_emit,
    llvm_supports,
    op_cache_key,
    supported_types,
)
from pytensor.link.llvm.types import element_type


@llvm_supports.register(ps.ScalarOp)
def _(op, node) -> bool:
    return supported_types(node) and scalar_supported(
        op, [element_type(var.type) for var in node.outputs]
    )


@llvm_cache_key.register(ps.ScalarOp)
def _(op, node):
    # Scalar ops have no `__props__` but those of subclasses with parameters (Cast,
    # Composite): the others are equal by type, the types of their values aside, which
    # the node's types give.
    props = getattr(op, "_props_dict", None)
    return op_cache_key(op, **(props() if props is not None else {}))


@llvm_emit.register(ps.ScalarOp)
def _(op, node, cg, inputs, outputs):
    """A scalar op applied to ScalarType values."""
    args = [
        (v, element_type(var.type)) for v, var in zip(inputs, node.inputs, strict=True)
    ]
    res = emit_scalar(op, cg.b, args, [element_type(var.type) for var in node.outputs])
    for out, v in zip(outputs, res, strict=True):
        out.set(v)
