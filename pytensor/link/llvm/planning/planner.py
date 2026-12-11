"""How every node of a graph runs: the planner's decisions.

The planner plans a graph: the program's (`Planner.program`), or an inner graph
generated code runs (`Planner.graph`: a Scan's loop body, a Blockwise's core, an
OpFromGraph's graph). For each node, in order, it decides

* the inputs it may overwrite: those its op destroys (`destroy_map`). PyTensor's
  DestroyHandler validated that (nothing reads them after the node, in the graph's
  order, and they aren't the caller's arrays), so the planner doesn't check it again;
* the signature of its function, and with it the layouts of its outputs: what the code
  running it says for its inputs' layouts (`registry.node_layouts`: its emitter's
  `llvm_layout`, or the fallback's). An OpFromGraph's says them by planning its inner
  graph (`LayoutContext.planner`, `graph`). They are recorded as the nodes are
  planned in order; nothing decides them before;
* whether its code is compiled in a module of its own (`Step.own_module`). That is a
  property of the graph: the program compiles each node in a module of its own, so the
  modules compile in parallel; every other graph compiles all its nodes in its module.
  Code generation then follows these decisions and makes none of its own.
The last part of planning a graph is where its values live (`plan_memory`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pytensor.compile.builders import FinalizedOpFromGraph, OpFromGraph
from pytensor.graph.basic import Apply, Constant, Variable
from pytensor.graph.traversal import io_toposort
from pytensor.link.llvm.layout import Layout
from pytensor.link.llvm.planning.memory import plan_memory
from pytensor.link.llvm.planning.plan import PlannedGraph, Step, ValueId
from pytensor.link.llvm.planning.signature import node_signature
from pytensor.link.llvm.registry import LayoutContext, can_generate
from pytensor.link.llvm.types import TensorRepr, is_absent
from pytensor.scalar.basic import ScalarType
from pytensor.tensor.basic import TensorFromScalar
from pytensor.tensor.rewriting.units import unboxed_output
from pytensor.tensor.type import TensorType


if TYPE_CHECKING:
    from pytensor.graph.type import Type
    from pytensor.link.llvm.program import Options, Stats


# ------------------------------------------------------------------ values


class Values:
    """The values of a program: a type per value id, and the data of constants."""

    #: value id -> PyTensor type
    types: dict[ValueId, Type]
    #: value id -> numpy data
    consts: dict[ValueId, np.ndarray]
    _next: int

    def __init__(self):
        self.types = {}
        self.consts = {}
        self._next = 0

    def new(self, t) -> ValueId:
        """A new value of type `t`."""
        k = ValueId(self._next)
        self._next += 1
        self.types[k] = t
        return k

    def of(self, var: Variable, scope: dict[Variable, ValueId]) -> ValueId:
        """The value of `var`: what `scope` says, or a new value for a constant."""
        if var in scope:
            return scope[var]
        if is_absent(var.type):
            # None inputs have no value; nothing ever reads this value
            k = self.new(var.type)
            scope[var] = k
            return k
        if isinstance(var, Constant):
            k = self.new(var.type)
            self.consts[k] = np.asarray(var.data)
            scope[var] = k
            return k
        raise ValueError(f"variable {var} used before it is defined")

    def constants_of(self, steps, extra=()) -> dict:
        """{value id: (type, data)} of the constants `steps` read, and of the value ids
        `extra`."""
        value_ids = [k for step in steps for k in step.arguments] + list(extra)
        return {
            k: (self.types[k], self.consts[k]) for k in value_ids if k in self.consts
        }


# ------------------------------------------------------------------ the planner


class Planner:
    """Decides how every node of a graph runs (see the module). One planner plans one
    program: its graph (`program`), and the inner graphs its code runs (`graph`,
    `core_op`)."""

    opts: Options
    stats: Stats
    #: the values of the graphs planned, by value id
    values: Values
    #: what an inner graph was planned for -> PlannedGraph (`graph`, `core_op`)
    _graphs: dict[tuple, PlannedGraph]
    #: per node, does it run its emitter's code? (`generates`)
    _generates: dict[Apply, bool]

    def __init__(self, options: Options, stats: Stats) -> None:
        self.opts = options
        self.stats = stats
        self.values = Values()
        self._graphs = {}
        self._generates = {}
        # (what an op's `llvm_layout` gets: inner graphs planned here)
        self.ctx = LayoutContext(self, options.codegen)

    def generates(self, node: Apply) -> bool:
        """Does `node` run its emitter's code, not the fallback's? Decided once per node
        (`registry.can_generate`): planning asks for its layouts and its views, and
        code generation for its code, each the same choice. An OpFromGraph asks about
        its inner nodes for its own views, again at every level it is nested in."""
        known = self._generates.get(node)
        if known is None:
            known = self._generates[node] = can_generate(node)
        return known

    def program(self, fgraph) -> PlannedGraph:
        """Plan the program's graph `fgraph`, compiling each node in a module of its own.

        # TODO: We don't use the kernel ABI anymore, no need to special case scalars
        The inputs' layouts are what the `input_layout` option says. A scalar input
        arrives as a 0-d array
        (scalars don't cross the kernel ABI): its value id in `PlannedGraph.in_ids` is
        that array's. A scalar output (`ScalarFromTensor` of a 0-d array, from the
        units rewrite) leaves as that array.

        The planned graph is the program's function: inputs and outputs without data
        (random generators, see `is_absent`) aren't among its `in_ids` and `out_ids`,
        so these don't line up with `fgraph.inputs` and `fgraph.outputs` when the
        graph has any. For example, for inputs (rng, x) the plan's only input is x."""
        values = self.values
        scope: dict = {}
        in_ids = []
        boxed = {}  # scalar input -> the 0-d array it arrives in
        for v in fgraph.inputs:
            if isinstance(v.type, ScalarType):
                # (the units rewrite reads scalar inputs through `TensorFromScalar` of
                # them: that is the 0-d array)
                k = values.new(TensorType(v.type.dtype, shape=()))
                boxed[v] = k
                scope[v] = values.new(v.type)
            else:
                k = scope[v] = values.new(v.type)
            in_ids.append(k)
        nodes = []
        unboxed = {}  # scalar output -> the 0-d array returned for it
        # (the order of a graph with a DestroyHandler respects what its ops destroy:
        # readers before what overwrites, so that liveness lets it)
        for node in fgraph.toposort():
            if isinstance(node.op, TensorFromScalar) and node.inputs[0] in boxed:
                scope[node.outputs[0]] = boxed[node.inputs[0]]
            elif unboxed_output(fgraph, node.outputs[0]):
                unboxed[node.outputs[0]] = node.inputs[0]
            else:
                nodes.append(node)
        layouts: dict = {k: Layout.c(0) for k in boxed.values()}
        c = self.opts.input_layout == "c"
        for v, k in zip(fgraph.inputs, in_ids, strict=True):
            if v not in boxed and hasattr(v.type, "ndim") and not is_absent(v.type):
                layouts[k] = Layout.c(v.type.ndim) if c else Layout.dynamic(v.type.ndim)
        in_ids = [
            k
            for v, k in zip(fgraph.inputs, in_ids, strict=True)
            if not is_absent(v.type)
        ]
        outputs = [
            unboxed.get(var, var) for var in fgraph.outputs if not is_absent(var.type)
        ]
        return self._plan(nodes, scope, in_ids, outputs, layouts, own_module=True)

    def graph(self, fgraph, in_layouts) -> PlannedGraph:
        """Plan the inner graph `fgraph` (a Scan's loop body, an OpFromGraph's graph)
        to run inside generated code, all in that code's module.

        Its nodes run in the order of `fgraph.toposort()`. When the graph has ops
        that destroy their inputs, that is the order its DestroyHandler validated:
        every node that reads a buffer runs before the node that overwrites it. An
        order of the data alone could overwrite first. `in_layouts` gives the layout
        of each input (None for inputs that aren't tensors).

        The result is cached: the same graph with the same input layouts is planned
        only once (the same OpFromGraph used twice is planned once)."""
        key = (fgraph, tuple(in_layouts))
        if key not in self._graphs:
            self._graphs[key] = self._plan_inner(
                fgraph.inputs, fgraph.outputs, fgraph.toposort(), in_layouts
            )
        return self._graphs[key]

    def core_op(self, inputs, outputs, in_layouts) -> PlannedGraph:
        """Plan the graph of an op applied by its `make_node` to the variables
        `inputs` (a Blockwise's core op, a random variable's core draw) to run inside
        generated code, all in that code's module.

        `make_node` may add nodes that convert the inputs for the op (e.g. a
        `ScalarFromTensor`); they all feed the op, so the order of the data is the
        order they run in. Nothing reads a value after the op overwrites it.
        `in_layouts` gives the layout of each input (None for inputs that aren't
        tensors). Inputs that are constants stay constants of the graph.

        An op that is a plain OpFromGraph applied directly to `inputs` is planned as
        its graph's nodes, in the graph's order (`graph`), instead of as one node
        that runs the graph. The code around runs it in a loop: this way the graph's
        temporaries are the loop's, and memory of a static size too large for the
        stack is taken once for the whole loop. Run as a node of its own, the graph
        gets that memory when its function starts, which is in every iteration once
        the function is inlined into the loop.

        The result is cached like `graph`'s."""
        key = (tuple(inputs), tuple(outputs), tuple(in_layouts))
        if key not in self._graphs:
            nodes = io_toposort(inputs, outputs)
            # A FinalizedOpFromGraph's implementation must be kept, so it isn't inlined.
            match nodes:
                case [node] if (
                    isinstance(node.op, OpFromGraph)
                    and not isinstance(node.op, FinalizedOpFromGraph)
                    and node.inputs == list(inputs)
                ):
                    fgraph = node.op.fgraph
                    planned = self._plan_inner(
                        inputs,
                        fgraph.outputs,
                        fgraph.toposort(),
                        in_layouts,
                        read_as=fgraph.inputs,
                    )
                case _:
                    planned = self._plan_inner(inputs, outputs, nodes, in_layouts)
            self._graphs[key] = planned
        return self._graphs[key]

    def _plan_inner(
        self, inputs, outputs, nodes, in_layouts, read_as=None
    ) -> PlannedGraph:
        """Plan the inner graph from the variables `inputs` to the variables
        `outputs`, whose nodes run in the order of `nodes`. Inputs that are constants
        stay constants of the graph. `read_as`: the variables the nodes read the
        inputs as, if not `inputs` themselves (the inputs of an OpFromGraph's graph,
        for `core_op`)."""
        values = self.values
        ids: dict = {}
        in_ids = [
            values.of(v, ids) if isinstance(v, Constant) else values.new(v.type)
            for v in inputs
        ]
        ids.update(zip(read_as or inputs, in_ids, strict=True))
        layouts: dict = {
            k: layout
            for k, layout in zip(in_ids, in_layouts, strict=True)
            if layout is not None and k not in values.consts
        }
        return self._plan(nodes, ids, in_ids, outputs, layouts, own_module=False)

    # ------------------------------------------------------------ a graph

    def _plan(self, nodes, scope, in_ids, outputs, layouts, own_module) -> PlannedGraph:
        """Plan the nodes `nodes` (in the order they run), whose values `scope` names
        (it is filled with their outputs'), into a graph from `in_ids` to the values
        of the variables `outputs`. `layouts` holds the inputs' layouts, and is filled
        with every value's. `own_module`: whether each node is compiled in a module of
        its own (the program's graph) instead of in the graph's module."""
        values = self.values
        items = []
        for node in nodes:
            ins = [values.of(i, scope) for i in node.inputs]
            outs = [values.new(var.type) for var in node.outputs]
            scope.update(zip(node.outputs, outs, strict=True))
            items.append((node, ins, outs))
        out_ids = [values.of(var, scope) for var in outputs]
        steps = []
        for node, ins, outs in items:
            writable = frozenset(
                i for ins_ in node.op.destroy_map.values() for i in ins_
            )
            step = self._step(node, ins, outs, layouts, writable, own_module)
            steps.append(step)
            _record(step, layouts)
        constants = values.constants_of(steps, out_ids)
        memory = plan_memory(steps, in_ids, out_ids, constants.keys())
        return PlannedGraph(in_ids, out_ids, steps, constants, layouts, memory)

    def layout(self, k, layouts):
        """The layout of value `k` (None for values that aren't tensors): a constant's
        own memory order, else what `layouts` (value id -> Layout) says."""
        t = self.values.types[k]
        if not hasattr(t, "ndim") or is_absent(t):
            return None
        if k in self.values.consts:
            return Layout.of_const(self.values.consts[k])
        return layouts.get(k)

    # ------------------------------------------------------------ a node

    def _step(self, node, ins, outs, layouts, writable, own_module) -> Step:
        """How `node`, reading the values `ins` and making `outs`, runs in a graph
        whose nodes are each compiled in a module of their own if `own_module`.
        `writable`: the inputs it may overwrite. Its outputs' layouts are what the code
        running it says (`registry.node_layouts`)."""
        in_layouts = [self.layout(k, layouts) for k in ins]
        folded: dict = {}
        if own_module:
            # constant scalar inputs are folded into the module's code
            folded = {
                pos: self.values.consts[k].item()
                for pos, (k, var) in enumerate(zip(ins, node.inputs, strict=True))
                if k in self.values.consts and isinstance(var.type, ScalarType)
            }
        signature = node_signature(
            node, in_layouts, ctx=self.ctx, folded=folded, writable=writable
        )
        description = str(node.op)
        if own_module:
            description += _layouts_note(
                [
                    representation
                    for representation in signature.inputs
                    if isinstance(representation, TensorRepr)
                    and representation.ndim > 0
                ]
            )
        return Step(node, ins, outs, in_layouts, signature, description, own_module)


# ------------------------------------------------------------------ helpers


def _layouts_note(reprs):
    """` {C x 2, [?, P0]}`: the input layouts a generated step is specialized for, in
    the order of the inputs. A layout that repeats is written once, with a count."""

    def unknown(representation):
        n = sum(1 for s in representation.shape if s != 1)
        return n > 0 and len(representation.stride_axes) == n

    if not reprs or all(unknown(representation) for representation in reprs):
        return ""
    layouts = [
        "?"
        if unknown(representation)
        else representation.layout.describe(representation.shape)
        for representation in reprs
    ]
    runs: list[list] = []
    for layout in layouts:
        if runs and runs[-1][0] == layout:
            runs[-1][1] += 1
        else:
            runs.append([layout, 1])
    parts = [layout if n == 1 else f"{layout} x {n}" for layout, n in runs]
    return " {" + ", ".join(parts) + "}"


def _record(step: Step, layouts: dict) -> None:
    """Record the layouts of what `step` makes: what its implementation declares."""
    for k, output in zip(step.outputs, step.signature.outputs, strict=True):
        if output.is_tensor:
            layouts[k] = output.tensor.layout


__all__ = ["Planner", "Values"]
