"""OpFromGraph: it runs its inner graph, planned for the node like any graph
(`ctx.plan_graph`, `Planner.graph`), in the module of the code around it. Its outputs
have the layouts that plan makes them in, where new memory can have them (it copies an
output that isn't in its inputs' memory).

An OpFromGraph is never inlined here: a rewrite does that where it is wanted. A
`FinalizedOpFromGraph` (a FusedElemwise, a Blockwise with its core shapes) is not run
as its graph: its graph is how it is implemented, by its own emitter, or else the
fallback emitter, which calls an existing implementation (dispatch/fallback.py).
"""

from pytensor.compile.builders import OpFromGraph
from pytensor.link.llvm.codegen.array import Array
from pytensor.link.llvm.layout import Layout, new_memory_layout
from pytensor.link.llvm.planning.signature import known_layouts
from pytensor.link.llvm.registry import llvm_emit, llvm_layout


@llvm_layout.register(OpFromGraph)
def _(op, node, input_layouts, ctx):
    if ctx.plan_graph is None:
        raise NotImplementedError("an OpFromGraph's outputs are known by planning it")
    inner = op.fgraph
    body = ctx.plan_graph(
        inner.inputs, inner.outputs, known_layouts(node, input_layouts)
    )
    layouts = []
    for k, var in zip(body.out_ids, node.outputs, strict=True):
        if not hasattr(var.type, "ndim"):
            layouts.append(None)
            continue
        layout = body.layouts.get(k)
        if k in body.constants:  # (a constant: its own memory order)
            layout = Layout.of_const(body.constants[k][1])
        if layout is not None:
            layout = new_memory_layout(layout, var.type)
        layouts.append(layout)
    return layouts


@llvm_emit.register(OpFromGraph)
def _(op, node, cg, inputs, outputs):
    layouts = [a.layout if isinstance(a, Array) else None for a in inputs]
    graph = cg.graph_function(op.fgraph.inputs, op.fgraph.outputs, layouts, "unit")
    stats = cg.unit.stats
    if stats is not None and stats.first(node, "unit"):
        stats.n_units += 1
    graph.emit_call(cg, inputs, outputs)
