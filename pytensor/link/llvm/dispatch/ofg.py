"""OpFromGraph: it runs its inner graph, planned with its step (`llvm_plan`,
`Planner.graph`), in the module of the code around it. Its outputs have the layouts
that plan makes them in, where new memory can have them (it copies an output that isn't
in its inputs' memory).

An OpFromGraph is never inlined here: a rewrite does that where it is wanted. A
`FinalizedOpFromGraph` (a FusedElemwise, a Blockwise with its core shapes) is not run
as its graph: its graph is how it is implemented, by its own emitter, or else the
fallback emitter, which calls an existing implementation (dispatch/fallback.py).
"""

from pytensor.compile.builders import FinalizedOpFromGraph, OpFromGraph
from pytensor.link.llvm.layout import Layout, new_memory_layout
from pytensor.link.llvm.planning.signature import Passing, known_layouts
from pytensor.link.llvm.registry import (
    NodePlan,
    default_layouts,
    llvm_cache_key,
    llvm_emit,
    llvm_plan,
    op_cache_key,
)


@llvm_plan.register(OpFromGraph)
def _(op, node, input_layouts, ctx) -> NodePlan:
    """Its graph, planned for its inputs' layouts. Its outputs have the layouts the
    plan makes them in, where new memory can have them. An output is always a view of
    input k if the plan makes it from its input k through outputs that are always views
    (`Passing.VIEW`), and the op's `view_map` lists it: for example, a unit whose output
    is a row of its input (`Subtensor`) or a piece of it (`Split`)."""
    graph = ctx.planner.graph(op.fgraph, known_layouts(node, input_layouts))
    layouts = default_layouts(node)
    for position, (k, var) in enumerate(zip(graph.out_ids, node.outputs, strict=True)):
        if layouts[position] is None:
            continue  # not a tensor
        layout = graph.layout(k)
        if layout is None:
            continue
        # anything but a view, or the memory of an input it overwrites, is new
        # memory; those may still be copies (where the unit can't tell), which must
        # have their layout too
        shape, itemsize = list(var.type.shape), var.type.numpy_dtype.itemsize
        # view_map redesign: an output the unit surely views (or surely writes in
        # place) needs no allocatable layout; only a maybe-view's copy does.
        if not (op.view_map.get(position) or op.destroy_map.get(position)):
            layout = new_memory_layout(layout, var.type)
        elif layout.allocation(shape, itemsize) is None:
            layout = layout.join(Layout.c(var.type.ndim), shape, itemsize)
        layouts[position] = layout

    source = {k: position for position, k in enumerate(graph.in_ids)}
    for step in graph.steps:
        for k, output in zip(step.outputs, step.signature.outputs, strict=True):
            if output.passing is Passing.VIEW:
                (viewed,) = output.aliased_inputs
                if step.inputs[viewed] in source:
                    source[k] = source[step.inputs[viewed]]
    views: list[int | None] = []
    for position, k in enumerate(graph.out_ids):
        viewed = source.get(k)
        views.append(viewed if viewed in op.view_map.get(position, ()) else None)
    return NodePlan(layouts, views, {"graph": graph})


# Its graph is how it is implemented, not what runs (dispatch/fallback.py), so it is
# planned like an op without inner graphs.
llvm_plan.register(FinalizedOpFromGraph, llvm_plan.dispatch(object))


@llvm_cache_key.register(OpFromGraph)
def _(op, node):
    # (an OpFromGraph is compared by its graph; a subclass may add props)
    props = {name: getattr(op, name) for name in getattr(type(op), "__props__", ())}
    return op_cache_key(op, fgraph=op.fgraph, is_inline=op.is_inline, **props)


@llvm_emit.register(OpFromGraph)
def _(op, node, cg, inputs, outputs):
    graph = cg.graph_function("graph")
    stats = cg.unit.stats
    if stats is not None and stats.first(node, "unit"):
        stats.n_units += 1
    graph.emit_call(cg, inputs, outputs)
