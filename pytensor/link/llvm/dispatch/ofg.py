"""OpFromGraph: it runs its inner graph, planned for the node like any graph
(`Planner.graph`), in the module of the code around it. Its outputs have the layouts
that plan makes them in, where new memory can have them (it copies an output that isn't
in its inputs' memory).

An OpFromGraph is never inlined here: a rewrite does that where it is wanted. A
`FinalizedOpFromGraph` (a FusedElemwise, a Blockwise with its core shapes) is not run
as its graph: its graph is how it is implemented, by its own emitter or an existing
implementation (`llvm_supports`).
"""

from pytensor.compile.builders import FinalizedOpFromGraph, OpFromGraph
from pytensor.link.llvm.codegen.array import Array
from pytensor.link.llvm.layout import new_memory_layout
from pytensor.link.llvm.planning.signature import known_layouts
from pytensor.link.llvm.registry import (
    Declaration,
    OutputDeclaration,
    llvm_declare,
    llvm_emit,
    llvm_supports,
)


@llvm_supports.register(OpFromGraph)
def _(op, node):
    return not isinstance(op, FinalizedOpFromGraph)


@llvm_declare.register(OpFromGraph)
def _(op, node, input_layouts, writable, planner):
    if planner is None:
        raise NotImplementedError("an OpFromGraph's outputs are known by planning it")
    inner = op.fgraph
    body = planner.graph(
        inner.inputs,
        inner.outputs,
        known_layouts(node, input_layouts),
        frozenset(writable),
    )
    outputs = []
    for k, var in zip(body.out_ids, node.outputs, strict=True):
        layout = planner.layout(k, body.layouts)
        if layout is not None:
            layout = new_memory_layout(layout, var.type)
        outputs.append(OutputDeclaration(layout))
    names = ", ".join(str(n.op) for n in inner.toposort())
    description = f"unit[{len(inner.apply_nodes)}]: {names[:120]}"
    return Declaration(tuple(outputs), description, "graph")


# (a FinalizedOpFromGraph's emitter declares its outputs as any emitter does)
llvm_declare.register(FinalizedOpFromGraph, llvm_declare.dispatch(object))


@llvm_emit.register(OpFromGraph)
def _(op, node, cg, inputs, outputs):
    layouts = [a.layout if isinstance(a, Array) else None for a in inputs]
    # (the inputs its `destroy_map` declares, where the planner lets it overwrite them)
    writable = frozenset(
        k for k, a in enumerate(inputs) if isinstance(a, Array) and a.writable
    )
    graph = cg.graph_function(
        op.fgraph.inputs, op.fgraph.outputs, layouts, "unit", writable
    )
    graph.emit_call(cg, inputs, outputs)
