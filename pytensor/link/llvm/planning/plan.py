"""What the planner decides about a graph and codegen runs: the steps of a graph, each
with how it runs (`Step`), and the graph with them and the memory of its values
(`PlannedGraph`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NewType

from pytensor.graph.basic import Apply
from pytensor.link.llvm.layout import Layout
from pytensor.link.llvm.planning.signature import Signature
from pytensor.link.llvm.types import is_absent
from pytensor.scalar.basic import ScalarType
from pytensor.tensor.type import TensorType


if TYPE_CHECKING:
    from pytensor.graph.type import Type
    from pytensor.link.llvm.planning.memory import Memory


#: A value of a planned graph (`planner.Values`): what a variable of the graph holds,
#: one per value even where a variable appears several times (in inlined OpFromGraphs).
ValueId = NewType("ValueId", int)


@dataclass(eq=False)
class Step:
    """One thing a planned graph runs, in order, with everything decided about how."""

    #: the node it runs
    node: Apply
    #: the values it reads, one per input of the node
    inputs: list[ValueId]
    #: the values it writes, one per output
    outputs: list[ValueId]
    #: the layouts of `inputs`
    in_layouts: list[Layout | None]
    #: the signature of its function (`node_signature`)
    signature: Signature
    #: what it runs, for dumps and profiles
    description: str
    #: the plans of the inner graphs its code runs, by role (`registry.NodePlan`), for
    #: example a Scan's loop body under "body". Empty for nodes without inner graphs.
    inner: dict[str, PlannedGraph]
    #: does it run its emitter's code? Else the fallback's (dispatch/fallback.py).
    generated: bool
    #: is its code compiled in a module of its own, which the graph's code calls? The
    #: steps of the program's graph are.
    own_module: bool = False

    @property
    def arguments(self) -> list[ValueId]:
        """The values passed, one per input of the signature (folded constants and
        inputs without data aren't passed)."""
        positions = self.signature.argument_of_input
        if positions is None:
            return self.inputs
        return [
            value_id
            for value_id, position in zip(self.inputs, positions, strict=True)
            if position is not None
        ]


@dataclass
class PlannedGraph:
    """A graph with every decision made about how its nodes run (`Planner.graph`,
    `Planner.program`): a Scan's loop body, a Blockwise's core, a unit's inner graph,
    or the program.

    Its steps are in the order they run, and refer to values by their `ValueId`. The
    planner works out where the values live from the steps, as the last part of
    planning (`memory`, `plan_memory`).

    It holds everything code generation needs about its values, so it is complete
    without the planner that made it. For example, a node module is generated from its
    step and the plans of the step's inner graphs alone."""

    #: the values of the graph's inputs and outputs
    in_ids: list[ValueId]
    out_ids: list[ValueId]
    steps: list[Step]
    #: the types of its values: its inputs and outputs, and what its steps read and
    #: write
    types: dict[ValueId, Type]
    #: {value id: (type, data)} of the constants the steps read
    constants: dict[ValueId, tuple[TensorType | ScalarType, Any]]
    #: the layouts of its values (value id -> Layout; constants: `Planner.layout`)
    layouts: dict[ValueId, Layout | None]
    #: the buffers its values live in, and the frames of the buffers of a fixed size
    #: (`plan_memory`, planning/memory.py)
    memory: Memory
    #: the constants whose memory is outside the code: the code reads them where
    #: numpy keeps them, through the link table, instead of a copy built into the
    #: code. These are the external constants of the program's graph (`is_external`),
    #: whose values then don't change the code.
    external_constants: frozenset[ValueId] = frozenset()

    def layout(self, k: ValueId) -> Layout | None:
        """The layout of value `k`: a constant's own memory order, what `layouts` says
        for another tensor, None for a value that isn't a tensor."""
        t = self.types[k]
        if not hasattr(t, "ndim") or is_absent(t):
            return None
        if k in self.constants:
            return Layout.of_const(self.constants[k][1])
        return self.layouts.get(k)


__all__ = ["PlannedGraph", "Step", "ValueId"]
