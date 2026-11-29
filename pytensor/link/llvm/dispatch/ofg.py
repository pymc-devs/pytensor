"""OpFromGraph: a compiled unit (`execution=COMPILED`) runs its inner graph. The
planner plans that graph, and the unit's outputs have the layouts it makes them in.

Other OpFromGraphs never get to code generation: the planner inlines them.
"""

from pytensor.compile.builders import OpFromGraph
from pytensor.link.llvm.codegen.array import Array
from pytensor.link.llvm.registry import llvm_emit


@llvm_emit.register(OpFromGraph)
def _(op, node, cg, inputs, outputs):
    """A compiled unit (an OpFromGraph with `execution=COMPILED`): its code runs its
    inner graph. (Other OpFromGraphs never get here: they are inlined.)"""
    layouts = [a.layout if isinstance(a, Array) else None for a in inputs]
    # (the inputs its `destroy_map` declares, where the planner lets it overwrite them)
    writable = frozenset(
        k for k, a in enumerate(inputs) if isinstance(a, Array) and a.writable
    )
    graph = cg.graph_function(
        op.fgraph.inputs, op.fgraph.outputs, layouts, "unit", writable
    )
    graph.emit_call(cg, inputs, outputs)
