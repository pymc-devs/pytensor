"""How every node of a graph runs: the planner's decisions.

The planner plans a graph: the program's (`Planner.program`), or an inner graph
generated code runs (`Planner.graph`: a Scan's loop body, a Blockwise's core, an
OpFromGraph's graph). For each node, in order, it decides

* the inputs it may overwrite: those its op destroys (`destroy_map`). PyTensor's
  DestroyHandler validated that (nothing reads them after the node, in the graph's
  order, and they aren't the caller's arrays), so the planner doesn't check it again;
* whether it runs its emitter's code or the fallback's (`Step.generated`);
* the signature of its function, and with it the layouts of its outputs: what the code
  running it says for its inputs' layouts (`registry.node_plan`: its emitter's
  `llvm_plan`, or the fallback's). They are recorded as the nodes are planned in
  order; nothing decides them before;
* the plans of the inner graphs its code runs (`Step.inner`): a Scan's body, an
  OpFromGraph's graph, the core of a Blockwise or a random variable. Its `llvm_plan`
  plans them (`LayoutContext.planner`, `graph`, `core_op`) for the layouts its code
  will run them with, and code generation runs these plans;
* whether its code is compiled in a module of its own (`Step.own_module`). That is a
  property of the graph: the program compiles each node in a module of its own, so the
  modules compile in parallel; every other graph compiles all its nodes in its module.
  Code generation then follows these decisions and makes none of its own.
The last part of planning a graph is where its values live (`plan_memory`).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np

from pytensor.compile.builders import FinalizedOpFromGraph, OpFromGraph
from pytensor.graph.basic import Apply, Constant, Variable
from pytensor.graph.traversal import io_toposort
from pytensor.link.llvm.layout import Layout
from pytensor.link.llvm.planning.memory import plan_memory
from pytensor.link.llvm.planning.plan import PlannedGraph, Step, ValueId
from pytensor.link.llvm.planning.signature import known_layouts, node_signature
from pytensor.link.llvm.registry import LayoutContext, can_generate, node_plan
from pytensor.link.llvm.types import TensorRepr, is_absent, is_external
from pytensor.scalar.basic import ScalarType
from pytensor.tensor.basic import TensorFromScalar
from pytensor.tensor.rewriting.units import unboxed_output
from pytensor.tensor.type import TensorType


if TYPE_CHECKING:
    from pytensor.graph.fg import FunctionGraph
    from pytensor.graph.type import Type
    from pytensor.link.llvm.codegen.kernel_module import CodegenOptions


# ------------------------------------------------------------------ values


class Values:
    """The values of a program: a type per value id, and the data of constants."""

    #: value id -> PyTensor type
    types: dict[ValueId, Type]
    #: value id -> numpy data
    consts: dict[ValueId, np.ndarray]
    #: the size from which tensor constants are external (`is_external`)
    external_bytes: int
    #: the external constants; their data is a read-only copy, dense in its own memory
    #: order, so that the caller changing the array it was made from changes nothing
    external: set[ValueId]
    _next: int

    def __init__(self, external_bytes: int):
        self.types = {}
        self.consts = {}
        self.external_bytes = external_bytes
        self.external = set()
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
            data = np.asarray(var.data)
            if is_external(var, self.external_bytes):
                data = np.array(data, order="K")
                data.setflags(write=False)
                self.external.add(k)
            self.consts[k] = data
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

    #: what the program's inputs are planned for: "any" strides, or "c"
    #: (`program.Options.input_layout`)
    input_layout: str
    #: the values of the graphs planned, by value id
    values: Values
    #: the inner graphs planned (`graph`, `core_op`), by what defines the graph (an
    #: inner `FunctionGraph`, or the node whose core graph it is) and the layouts of
    #: its inputs
    _graphs: dict[tuple[FunctionGraph | Apply, tuple[Layout | None, ...]], PlannedGraph]

    def __init__(self, options: CodegenOptions, input_layout: str = "any") -> None:
        """A planner for code generated with `options`; `input_layout`: as the field
        says."""
        self.input_layout = input_layout
        self.values = Values(options.external_constant_bytes)
        self._graphs = {}
        # What an op's `llvm_layout` and `llvm_plan` get: they plan inner graphs here.
        self.ctx = LayoutContext(self, options)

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
        c = self.input_layout == "c"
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

    def core_op(
        self,
        node: Apply,
        in_layouts: Sequence[Layout | None],
        build: Callable[[], tuple[list[Variable], list[Variable]]],
    ) -> PlannedGraph:
        """Plan the core graph of `node` (a Blockwise's core op, a random variable's
        core draw) to run inside generated code, all in that code's module.
        `build()` returns that graph as (inputs, outputs): the variables an op's
        `make_node` was applied to, and its outputs. It is called only if the graph
        isn't planned for `in_layouts` yet.

        `make_node` may add nodes that convert the inputs for the op (e.g. a
        `ScalarFromTensor`); they all feed the op, so the order of the data is the
        order they run in. Nothing reads a value after the op overwrites it.
        `in_layouts` gives the layout of each input (None for inputs that aren't
        tensors). Inputs that are constants stay constants of the graph, but external
        constants (`_plan_inner`).

        An op that is a plain OpFromGraph applied directly to `inputs` is planned as
        its graph's nodes, in the graph's order (`graph`), instead of as one node
        that runs the graph. The code around runs it in a loop: this way the graph's
        temporaries are the loop's, and memory of a static size too large for the
        stack is taken once for the whole loop. Run as a node of its own, the graph
        gets that memory when its function starts, which is in every iteration once
        the function is inlined into the loop.

        The result is cached like `graph`'s, by `node`."""
        key = (node, tuple(in_layouts))
        if key not in self._graphs:
            inputs, outputs = build()
            nodes = io_toposort(inputs, outputs)
            # A FinalizedOpFromGraph's implementation must be kept, so it isn't inlined.
            match nodes:
                case [inner] if (
                    isinstance(inner.op, OpFromGraph)
                    and not isinstance(inner.op, FinalizedOpFromGraph)
                    and inner.inputs == list(inputs)
                ):
                    fgraph = inner.op.fgraph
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
        stay constants of the graph, but external constants (`is_external`):
        the code reads those as inputs, from what the code running the graph passes,
        so that it doesn't depend on their values. `read_as`: the variables the nodes
        read the inputs as, if not `inputs` themselves (the inputs of an
        OpFromGraph's graph, for `core_op`)."""
        values = self.values
        ids: dict = {}
        in_ids = [
            values.of(v, ids)
            if isinstance(v, Constant) and not is_external(v, values.external_bytes)
            else values.new(v.type)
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
        external = (
            frozenset(k for k in constants if k in values.external)
            if own_module
            else frozenset()
        )
        memory = plan_memory(steps, in_ids, out_ids, constants.keys())
        types = {
            k: values.types[k]
            for k in (
                *in_ids,
                *out_ids,
                *(k for step in steps for k in (*step.inputs, *step.outputs)),
            )
        }
        return PlannedGraph(
            in_ids, out_ids, steps, types, constants, layouts, memory, external
        )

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
        whose nodes are each compiled in a module of their own if `own_module`
        (`step`). `layouts`: the layouts of the graph's values so far. `writable`: the
        inputs it may overwrite."""
        in_layouts = [self.layout(k, layouts) for k in ins]
        folded: dict = {}
        if own_module:
            # constant scalar inputs are folded into the module's code
            folded = {
                pos: self.values.consts[k].item()
                for pos, (k, var) in enumerate(zip(ins, node.inputs, strict=True))
                if k in self.values.consts and isinstance(var.type, ScalarType)
            }
        return self.step(
            node,
            ins,
            outs,
            in_layouts,
            folded=folded,
            writable=writable,
            own_module=own_module,
        )

    def step(
        self,
        node: Apply,
        ins: list[ValueId],
        outs: list[ValueId],
        in_layouts: Sequence[Layout | None],
        *,
        folded: Mapping[int, float] | None = None,
        writable: Collection[int] = frozenset(),
        own_module: bool = False,
        provided: Sequence[Layout | None] | None = None,
    ) -> Step:
        """How `node`, reading the values `ins` with the layouts `in_layouts` and
        making `outs`, runs: whether its emitter generates it, its plan (its outputs'
        layouts and the plans of its inner graphs, `registry.node_plan`), and its
        signature. `folded`, `writable`, `provided`: see `node_signature`.

        Graphs make their steps with it as they are planned. Code that builds one node's
        function outside a graph (`codegen.node.build_node_function`) makes the step
        with it too, from values of its own."""
        generated = can_generate(node)
        plan = node_plan(node, known_layouts(node, in_layouts), self.ctx, generated)
        signature = node_signature(
            node,
            in_layouts,
            ctx=self.ctx,
            folded=folded,
            writable=writable,
            provided=provided,
            plan=plan,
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
        return Step(
            node,
            ins,
            outs,
            list(in_layouts),
            signature,
            description,
            plan.inner,
            generated,
            own_module,
        )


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
