"""How every node of a graph runs: the planner's decisions.

The planner plans a graph: the program's (`Planner.program`), or an inner graph
generated code runs (`Planner.graph`: a Scan's loop body, a Blockwise's core, an
OpFromGraph's graph). For each node, in order, it decides

* how it runs (`dispatch/fallback.py`): generated code if its emitter supports it,
  else an existing implementation, a Rust kernel or numba, called through the kernel
  ABI. An OpFromGraph runs its inner graph, which is planned the same way (`Graph`):
  planning an OpFromGraph is the first half of generating its code;
* which of the inputs its op destroys it may overwrite (by liveness, see `_writable`);
* the signature of its function, and with it the layouts of its outputs: what runs it
  declares for its inputs' layouts. They are recorded as the nodes are planned in
  order; nothing decides them before.

Where a graph's nodes are compiled is a property of the graph (`Execution`): the
program compiles each node that generates code in a module of its own
(`MODULE_PER_NODE`, an `OwnModule`), every other graph in its own module
(`ONE_MODULE`). Code generation then follows these decisions and makes none of its own.
The last part of planning a graph is where its values live (`plan_memory`).
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from pytensor.compile.builders import Execution, FinalizedOpFromGraph, OpFromGraph
from pytensor.graph.basic import Constant, Variable
from pytensor.graph.traversal import io_toposort
from pytensor.link.llvm.dispatch.fallback import implementation_of
from pytensor.link.llvm.layout import Layout, new_memory_layout
from pytensor.link.llvm.planning.implementation import (
    GENERATED,
    Graph,
    Implementation,
    OutputDeclaration,
    OwnModule,
)
from pytensor.link.llvm.planning.memory import plan_memory
from pytensor.link.llvm.planning.plan import PlannedGraph, Step, ValueId
from pytensor.link.llvm.planning.signature import known_layouts, node_signature
from pytensor.link.llvm.types import ScalarRepr, TensorRepr, is_absent, repr_of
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
    program: its graph (`program`), and the inner graphs its code runs (`graph`)."""

    opts: Options
    stats: Stats
    #: the values of the graphs planned, by value id
    values: Values
    #: (inputs, outputs, layouts, writable) -> PlannedGraph (`graph`)
    _graphs: dict[tuple, PlannedGraph]

    def __init__(self, options: Options, stats: Stats) -> None:
        self.opts = options
        self.stats = stats
        self.values = Values()
        self._graphs = {}

    def program(self, fgraph) -> PlannedGraph:
        """Plan the program's graph `fgraph`, compiling each node in a module of its own.

        The inputs' layouts are what the `input_layout` option says. They are the
        caller's arrays: nothing overwrites them, but those a node of the graph destroys
        (the caller allowed it: `In(x, mutable=True)`, and the graph's DestroyHandler
        validated it). A scalar input arrives as a 0-d array
        (scalars don't cross the kernel ABI): its value id in `PlannedGraph.in_ids` is
        that array's. A scalar output (`ScalarFromTensor` of a 0-d array, from the
        units rewrite) leaves as that array."""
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
        outputs = [unboxed.get(var, var) for var in fgraph.outputs]
        own = {
            k
            for v, k in zip(fgraph.inputs, in_ids, strict=True)
            if hasattr(fgraph, "destroyers") and fgraph.destroyers(v)
        }
        return self._plan(
            nodes, scope, in_ids, outputs, layouts, own, Execution.MODULE_PER_NODE
        )

    def graph(self, inputs, outputs, in_layouts, writable=frozenset()) -> PlannedGraph:
        """Plan a graph that runs inside generated code, all in that code's module.

        The graph goes from the variables `inputs` to the variables `outputs`.
        `in_layouts` gives the layout of each input (None for inputs that aren't
        tensors). Inputs that are constants stay constants of the graph. `writable`:
        the positions of the inputs it may overwrite (an OpFromGraph's, which its
        `destroy_map` declares, where the code around it lets it).

        The result is cached: the same graph with the same input layouts is planned
        only once (the same OpFromGraph used twice is planned once)."""
        key = (tuple(inputs), tuple(outputs), tuple(in_layouts), frozenset(writable))
        if key in self._graphs:
            return self._graphs[key]
        values = self.values
        scope: dict = {}
        in_ids = [
            values.of(v, scope) if isinstance(v, Constant) else values.new(v.type)
            for v in inputs
        ]
        scope.update(zip(inputs, in_ids, strict=True))
        layouts: dict = {
            k: layout
            for k, layout in zip(in_ids, in_layouts, strict=True)
            if layout is not None and k not in values.consts
        }
        own = {in_ids[pos] for pos in writable}
        body = self._plan(
            io_toposort(inputs, outputs),
            scope,
            in_ids,
            outputs,
            layouts,
            own,
            Execution.ONE_MODULE,
        )
        self._graphs[key] = body
        return body

    # ------------------------------------------------------------ a graph

    def _plan(
        self, nodes, scope, in_ids, outputs, layouts, own, execution
    ) -> PlannedGraph:
        """Plan the nodes `nodes` (in the order they run), whose values `scope` names
        (it is filled with their outputs'), into a graph from `in_ids` to the values
        of the variables `outputs`. `layouts` holds the inputs' layouts, and is filled
        with every value's. `own`: the inputs whose memory is the graph's (it may
        overwrite them)."""
        values = self.values
        items = []
        for node in nodes:
            ins = [values.of(i, scope) for i in node.inputs]
            outs = [values.new(var.type) for var in node.outputs]
            scope.update(zip(node.outputs, outs, strict=True))
            items.append((node, ins, outs))
        out_ids = [values.of(var, scope) for var in outputs]
        liveness = _Liveness(items, out_ids, own)
        steps = []
        for p, (node, ins, outs) in enumerate(items):
            writable = liveness.writable(p, node, ins)
            step = self._step(node, ins, outs, layouts, writable, execution)
            steps.append(step)
            _record(step, layouts)
            liveness.made(step)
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

    def _step(self, node, ins, outs, layouts, writable, execution) -> Step:
        """How `node`, reading the values `ins` and making `outs`, runs in a graph
        whose nodes are compiled as `execution` says. `writable`: the inputs it may
        overwrite."""
        in_layouts = [self.layout(k, layouts) for k in ins]
        implementation = self._implementation(node, in_layouts, writable)
        folded: dict = {}
        description = (
            str(node.op) if implementation is GENERATED else implementation.description
        )
        if execution is Execution.MODULE_PER_NODE:
            # constant scalar inputs are folded into the code
            folded = {
                pos: self.values.consts[k].item()
                for pos, (k, var) in enumerate(zip(ins, node.inputs, strict=True))
                if k in self.values.consts and isinstance(var.type, ScalarType)
            }
            _check_no_scalars(node, ins, folded, self.values.types)
            if isinstance(implementation, Graph):
                self.stats.n_units += 1
            if implementation.generates_code:
                declarations = implementation.outputs(
                    node, known_layouts(node, in_layouts)
                )
                implementation = OwnModule(
                    tuple(declarations), description, inner=implementation
                )
            else:
                folded = {}
        signature = node_signature(
            node,
            in_layouts,
            folded=folded,
            writable=writable,
            implementation=implementation,
        )
        if isinstance(implementation, OwnModule) and not isinstance(
            implementation.inner, Graph
        ):
            description += _layouts_note(
                [
                    representation
                    for representation in signature.inputs
                    if isinstance(representation, TensorRepr)
                    and representation.ndim > 0
                ]
            )
            implementation = replace(implementation, description=description)
        # An output overwrites a writable input only where its layout allows that. (An
        # OpFromGraph's nodes that do are counted where its graph is planned.)
        inner = getattr(implementation, "inner", implementation)
        if not isinstance(inner, Graph) and any(
            frozenset(writable) & set(o.aliased_inputs) for o in signature.outputs
        ):
            self.stats.inplace.append(str(node.op))
        return Step(node, ins, outs, in_layouts, implementation, signature, description)

    def _implementation(self, node, in_layouts, writable) -> Implementation:
        """How `node` runs: an OpFromGraph runs its inner graph, planned for the node
        (`Graph`); every other node as `implementation_of` says."""
        op = node.op
        if isinstance(op, OpFromGraph) and not isinstance(op, FinalizedOpFromGraph):
            if op.execution is Execution.MODULE_PER_NODE:
                raise NotImplementedError(
                    "LLVM backend: only the program compiles each node in a module "
                    "of its own"
                )
            inner = op.fgraph
            body = self.graph(
                inner.inputs,
                inner.outputs,
                known_layouts(node, in_layouts),
                frozenset(writable),
            )
            declarations = []
            for k, var in zip(body.out_ids, node.outputs, strict=True):
                layout = self.layout(k, body.layouts)
                if layout is not None:
                    layout = new_memory_layout(layout, var.type)
                declarations.append(OutputDeclaration(layout))
            names = ", ".join(str(n.op) for n in inner.toposort())
            description = f"unit[{len(inner.apply_nodes)}]: {names[:120]}"
            return Graph(body, tuple(declarations), description)
        return implementation_of(node, in_layouts, writable, self.opts, self.stats)


# ------------------------------------------------------------------ in place


class _Liveness:
    """Which inputs the nodes of a graph may overwrite, decided as they are planned in
    order (`writable`): an input its op destroys, whose memory is the graph's own (new
    memory a node made, or an input the graph may overwrite), and that nothing needs
    after the node: no value in that memory is read by a later node, read by the
    node through another input, or an output of the graph. That is right in any
    order of the nodes; `destroy_map` only lets an op overwrite, so a node the planner
    doesn't let gets a copy."""

    def __init__(self, items, out_ids, own):
        self.outputs = set(out_ids)
        self.own = set(own)
        #: value -> the position of the last node reading it
        self.last_read: dict = {}
        for p, (_, ins, _) in enumerate(items):
            for k in ins:
                self.last_read[k] = p
        #: value -> the values whose memory it may lie in (made by the graph, or its
        #: inputs); a value made in new memory is its own
        self.roots: dict[ValueId, frozenset[ValueId]] = {}
        #: memory (a root) -> the values that may lie in it
        self.members: dict[ValueId, set[ValueId]] = {}

    def roots_of(self, k: ValueId) -> frozenset[ValueId]:
        return self.roots.get(k, frozenset((k,)))

    def writable(self, p, node, ins) -> frozenset:
        """The inputs node number `p` may overwrite."""
        writable = set()
        for i in {i for ins_ in node.op.destroy_map.values() for i in ins_}:
            roots = self.roots_of(ins[i])
            if not roots <= self.own:
                continue
            sharing = set().union(*(self.members.get(r, {r}) for r in roots))
            if any(v in self.outputs or self.last_read.get(v, -1) > p for v in sharing):
                continue
            if any(
                self.roots_of(other) & roots for j, other in enumerate(ins) if j != i
            ):
                continue
            writable.add(i)
        return frozenset(writable)

    def made(self, step: Step) -> None:
        """Record the memory of what `step` makes."""
        for k, output in zip(step.outputs, step.signature.outputs, strict=True):
            aliased = [step.inputs[i] for i in output.aliased_inputs]
            if aliased:
                roots = frozenset().union(*(self.roots_of(a) for a in aliased))
            else:
                roots = frozenset((k,))
                self.own.add(k)
            self.roots[k] = roots
            for r in roots:
                self.members.setdefault(r, {r}).add(k)


# ------------------------------------------------------------------ helpers


def _check_no_scalars(node, ins, folded, types) -> None:
    """ScalarType values don't cross the kernel ABI: a node of the program can't read
    or make them (the units rewrite keeps them inside units), except constant scalars
    folded into its code."""
    if any(isinstance(repr_of(var.type), ScalarRepr) for var in node.outputs) or any(
        isinstance(repr_of(types[k]), ScalarRepr)
        for pos, k in enumerate(ins)
        if pos not in folded
    ):
        raise NotImplementedError("scalar node outside a unit")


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
