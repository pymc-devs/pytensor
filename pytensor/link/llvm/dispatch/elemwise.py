"""Elemwise, bare scalar ops and CAReduce. An Elemwise and a CAReduce are loops of
the kind a FusedElemwise is (dispatch/fused.py: `emit_loop`), without indices: an
Elemwise applies its scalar op at every element, a CAReduce reduces its input."""

from __future__ import annotations

import pytensor.scalar.basic as ps
from pytensor.link.llvm.dispatch.fused import (
    NO_EMPTY_REDUCTION,
    FusedSpec,
    Reduce,
    emit_loop,
)
from pytensor.link.llvm.dispatch.scalar import emit_scalar, scalar_supported
from pytensor.link.llvm.layout import PACKED, Layout, common_order
from pytensor.link.llvm.planning.signature import overwritten_layout
from pytensor.link.llvm.registry import (
    llvm_emit,
    llvm_layout,
    llvm_supports,
    supported_types,
)
from pytensor.link.llvm.types import element_type
from pytensor.tensor.elemwise import CAReduce, Elemwise
from pytensor.tensor.math import NonZeroDimsCAReduce


@llvm_layout.register(Elemwise)
def _(op, node, input_layouts, ctx) -> list[Layout | None]:
    """New memory in the memory order most inputs are packed in (C if there is none):
    then all operands share one order and the loop is flat. Elemwise on transposed
    inputs gives a transposed output instead of a strided loop. Outputs in
    `inplace_pattern` have their input's layout, so that they can be written into it."""
    layouts: list[Layout | None] = []
    for k, output in enumerate(node.outputs):
        overwritten = overwritten_layout(node, k, input_layouts)
        if overwritten is not None:
            layouts.append(overwritten)
            continue
        shape = tuple(None if s is None else int(s) for s in output.type.shape)
        order = common_order(input_layouts, shape)
        if order is None:
            layouts.append(Layout.c(len(shape)))
        else:
            layouts.append(Layout.make(shape, order, [PACKED] * len(shape)))
    return layouts


@llvm_emit.register(Elemwise)
def _(op, node, cg, inputs, outputs):
    # Every element is read before it is written, so an output can be the memory of
    # the input it updates.
    n_in, n_out = len(node.inputs), len(node.outputs)
    spec = FusedSpec(node, op.scalar_op, n_in, (None,) * n_in, (None,) * n_out)
    emit_loop(cg, spec, node.inputs, inputs, outputs, dict(op.inplace_pattern))


@llvm_supports.register(Elemwise)
@llvm_supports.register(ps.ScalarOp)
def _(op, node) -> bool:
    scalar_op = op.scalar_op if isinstance(op, Elemwise) else op
    return supported_types(node) and scalar_supported(
        scalar_op, [element_type(var.type) for var in node.outputs]
    )


@llvm_emit.register(ps.ScalarOp)
def _(op, node, cg, inputs, outputs):
    """A scalar op applied to ScalarType values."""
    args = [
        (v, element_type(var.type)) for v, var in zip(inputs, node.inputs, strict=True)
    ]
    res = emit_scalar(op, cg.b, args, [element_type(var.type) for var in node.outputs])
    for out, v in zip(outputs, res, strict=True):
        out.set(v)


# ------------------------------------------------------------------ CAReduce


def _accumulator(op, node):
    """The type a CAReduce combines its values in."""
    out_type = element_type(node.outputs[0].type)
    return element_type(getattr(op, "acc_dtype", None) or out_type)


@llvm_supports.register(CAReduce)
def _(op, node) -> bool:
    if not supported_types(node) or op.scalar_op.identity is None:
        return False
    try:
        acc = _accumulator(op, node)
    except NotImplementedError:
        return False
    return scalar_supported(op.scalar_op, [acc])


@llvm_emit.register(CAReduce)
def _(op, node, cg, inputs, outputs):
    # the loop of an identity Elemwise over x, whose output is reduced
    (x,) = node.inputs
    nd = x.type.ndim
    axes = tuple(sorted(range(nd) if op.axis is None else [a % nd for a in op.axis]))
    # like numpy: maximum/minimum have no identity for empty reductions (unless
    # given an `initial` one)
    initial = isinstance(op, NonZeroDimsCAReduce) and op.initial
    reduce = Reduce(
        op.scalar_op,
        axes,
        op.scalar_op.identity,
        _accumulator(op, node),
        needs_values=isinstance(op.scalar_op, NO_EMPTY_REDUCTION) and not initial,
    )
    elemwise = Elemwise(ps.identity).make_node(x)
    spec = FusedSpec(elemwise, ps.identity, 1, (None,), (reduce,))
    emit_loop(cg, spec, [x], inputs, outputs)
