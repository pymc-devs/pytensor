"""Advanced indexing with integer index arrays: gathers and scatters.

Handled: integer index arrays (broadcast together) on adjacent axes, every other axis
taken in full (`x[:, idx]`, `x[i, j]`, `x[idx_a, idx_b, :]`). The indexed axes are
replaced by the broadcast shape of the indices, in place (as numpy does for adjacent
advanced indices). Other patterns (boolean masks, slices with bounds, separated index
arrays) aren't (`llvm_supports`).

Both are loops of the kind a FusedElemwise is (dispatch/fused.py: `emit_loop`): a
gather is an identity Elemwise reading `x` through the indices, a scatter an identity
Elemwise over `y` writing into (a copy of) `x` through them.
"""

from __future__ import annotations

import pytensor.scalar.basic as ps
from pytensor.graph.basic import Apply, Variable
from pytensor.link.llvm.codegen.destination import TemporaryDestination
from pytensor.link.llvm.codegen.interface import TensorOutput
from pytensor.link.llvm.dispatch.fused import (
    FusedSpec,
    Indices,
    Read,
    Write,
    emit_loop,
    indices_of,
)
from pytensor.link.llvm.layout import Layout
from pytensor.link.llvm.planning.signature import overwritten_layout
from pytensor.link.llvm.registry import (
    llvm_emit,
    llvm_layout,
    llvm_supports,
    supported_types,
)
from pytensor.tensor.elemwise import Elemwise
from pytensor.tensor.shape import shape_padleft
from pytensor.tensor.subtensor import (
    AdvancedIncSubtensor,
    AdvancedSubtensor,
    unflatten_index_variables,
)


def index_arrays(op, index_vars) -> tuple[int, list[int]] | None:
    """Where the index arrays of an advanced indexing node are: (the axis of x the
    first one indexes, their positions in `index_vars`), or None for a pattern that
    isn't handled (bounded slices, non-integer or separated index arrays, none)."""
    entries = unflatten_index_variables(list(enumerate(index_vars)), op.idx_list)
    first: int | None = None
    found: list[int] = []
    for a, e in enumerate(entries):
        if isinstance(e, slice):
            if e != slice(None):
                return None
            continue
        k, var = e
        if var.type.dtype == "bool" or not var.type.dtype.startswith(("int", "uint")):
            return None
        if first is None:
            first = a
        elif a != first + len(found):
            return None
        found.append(k)
    return None if first is None else (first, found)


def _indices(op, index_vars, start: int) -> Indices:
    """The `Indices` of the node's index arrays, which are the loop's inputs from
    `start` on, in the order of `index_vars`."""
    found = index_arrays(op, index_vars)
    if found is None:
        raise ValueError(f"{op}: an indexing pattern `llvm_supports` refuses")
    first, positions = found
    variables = [None] * start + list(index_vars)
    return indices_of(
        variables, start, [(k, first + j) for j, k in enumerate(positions)]
    )


@llvm_supports.register(AdvancedSubtensor)
def _(op, node) -> bool:
    return supported_types(node) and index_arrays(op, node.inputs[1:]) is not None


@llvm_supports.register(AdvancedIncSubtensor)
def _(op, node) -> bool:
    found = index_arrays(op, node.inputs[2:])
    if not supported_types(node) or found is None:
        return False
    # y broadcasts against the indexed view: it can't have more axes
    return bool(node.inputs[1].type.ndim <= _view(op, node).type.ndim)


def _view(op: AdvancedIncSubtensor, node: Apply) -> Variable:
    """The variable `x[indices]` of an increment `node`: the shape it writes."""
    x, _, *index_vars = node.inputs
    view: Variable = AdvancedSubtensor(op.idx_list).make_node(x, *index_vars).outputs[0]
    return view


@llvm_emit.register(AdvancedSubtensor)
def _(op, node, cg, inputs, outputs):
    index_vars = node.inputs[1:]
    view = node.outputs[0]
    elemwise = Apply(Elemwise(ps.identity), [view], [view.type()])
    read = Read(_indices(op, index_vars, 1))
    spec = FusedSpec(elemwise, ps.identity, 1, (read,), (None,))
    emit_loop(cg, spec, node.inputs, inputs, outputs)


@llvm_layout.register(AdvancedIncSubtensor)
def _(op, node, input_layouts, ctx):
    # x's, when the result can be written into it (else C)
    return [
        overwritten_layout(node, 0, input_layouts) or Layout.c(node.outputs[0].ndim)
    ]


@llvm_emit.register(AdvancedIncSubtensor)
def _(op, node, cg, inputs, outputs):
    x, y, *index_vars = node.inputs
    xv, yv, *index_values = inputs
    view = _view(op, node)
    # y broadcasts against the view, aligned on the right
    pad = view.type.ndim - y.type.ndim
    yv = yv.broadcast_to(cg, [cg.b.i64(1)] * pad + yv.shape, y.type.shape)
    y = shape_padleft(y, pad)
    k = len(index_vars)
    indices = _indices(op, index_vars, 1)
    if op.ignore_duplicates and not op.set_instead_of_inc:
        # as numpy's x[idx] += y: every x[idx] is read before any is written, so a
        # duplicate index gets one sum (the last), not all of them
        add = Apply(Elemwise(ps.add), [view, y], [view.type()])
        summed = TensorOutput(
            TemporaryDestination(cg, xv.scalar_type), Layout.c(view.ndim)
        )
        spec = FusedSpec(
            add, ps.add, 2, (Read(_indices(op, index_vars, 2)), None), (None,)
        )
        emit_loop(cg, spec, [x, y, *index_vars], [xv, yv, *index_values], [summed])
        y, yv = view, summed.destination.array
        write = Write(indices, 1 + k, True, 0)
    else:
        write = Write(indices, 1 + k, op.set_instead_of_inc, 0)
    elemwise = Apply(Elemwise(ps.identity), [y], [view.type()])
    spec = FusedSpec(elemwise, ps.identity, 1, (None,), (write,))
    emit_loop(cg, spec, [y, *index_vars, x], [yv, *index_values, xv], outputs)
