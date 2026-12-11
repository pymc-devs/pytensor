"""Split a graph into compiled units (for the LLVM backend).

A late rewrite that wraps parts of the graph in `CompilationUnit`s, OpFromGraphs: the
backend compiles each node of the program in a module of its own (in parallel with the
others), and the nodes of an OpFromGraph's graph in its module.

A few ops are *copied*: views and shapes (`COPIED_OPS`), which make no work and almost
no code. A copied node is part of each unit that reads it, so data leaves a unit only
through the nodes it owns. It is a node of its own where no unit can copy it: when it
is a graph output, or the graph's orderings constrain it (it reads what a node
overwrites).

Every other node starts a unit of its own, with the copied nodes it reads through
copied nodes only. Then units next to each other merge, small ones first, while the
result has at most one *expensive* node (more work than `cheap`, by `llvm_work`, or
work that isn't known before running: a Scan, a dynamic shape), its cheap nodes do at
most `cheap` work together, its code (`weight`) stays below `max_weight`, and the graph
of units stays acyclic. Each expensive node so has a unit and a profile entry of its
own, and the cheap nodes around it run in its module.

For example, the gradient of `x[0] * y` sets `x[0]`'s gradient into zeros:
`IncSubtensor(zeros, g)`, a cheap node, merges with the cheap nodes computing `g`.

A unit declares the inputs its nodes overwrite in its `destroy_map`, where a node
overwrites one directly: the backend lets that node overwrite it, as it would outside
the unit. A unit of one node isn't wrapped, the node itself is what the backend
compiles.

External constants (large tensor constants, `pytensor.link.llvm.types.is_external`,
by the linker's option `external_constant_bytes`) are inputs of the units that read
them, not constants of their graphs, so that their code doesn't depend on their
values. For the same reason, the rewrite first moves them out of the inner graphs of
Scans and OpFromGraphs into inputs of their nodes (`lift_external_constants`).

A ScalarType value may go from one unit to another. Only the function's own boundary
is the kernel ABI, which has no scalars: a scalar argument of the function enters as
``TensorFromScalar`` of it, which the backend passes as the 0-d array the argument
arrives in; a scalar output leaves as ``ScalarFromTensor`` of a 0-d array, which the
backend returns.
"""

from __future__ import annotations

import heapq

from pytensor.compile import optdb
from pytensor.compile.builders import OpFromGraph, SymbolicOp
from pytensor.compile.ops import TypeCastingOp
from pytensor.graph.basic import Apply, Constant, Variable
from pytensor.graph.fg import FrozenFunctionGraph, Output
from pytensor.graph.op import Op
from pytensor.graph.rewriting.basic import GraphRewriter, get_active_mode
from pytensor.graph.traversal import toposort_with_orderings
from pytensor.scalar.basic import ScalarType
from pytensor.tensor.basic import (
    ScalarFromTensor,
    Split,
    TensorFromScalar,
    scalar_from_tensor,
    tensor_from_scalar,
)
from pytensor.tensor.elemwise import DimShuffle
from pytensor.tensor.shape import Shape, Shape_i, SpecifyShape
from pytensor.tensor.subtensor import Subtensor


#: The ops whose nodes are copied into each unit that reads them: views and shapes,
#: never copies of data. Reshape isn't one of them: it copies a non-contiguous input.
COPIED_OPS = (
    DimShuffle,
    Subtensor,
    Split,
    SpecifyShape,
    TypeCastingOp,
    Shape,
    Shape_i,
    TensorFromScalar,
    ScalarFromTensor,
)


def _boxed_argument(node):
    """`TensorFromScalar` of a scalar argument of the function: the 0-d array the
    argument arrives in (see `GroupIntoUnits.box_scalar_arguments`)."""
    return isinstance(node.op, TensorFromScalar) and node.inputs[0].owner is None


def unboxed_output(fgraph, v):
    """Is `v` a `ScalarFromTensor` only the function's outputs read? The planner
    returns its 0-d array instead (see `GroupIntoUnits.box_scalar_outputs`)."""
    return isinstance(v.owner_op, ScalarFromTensor) and all(
        isinstance(c.op, Output) for c, _ in fgraph.clients[v]
    )


def _outside(fgraph, node):
    """Is `node` part of the function's boundary, not of any unit: the boxing of a
    scalar argument or the unboxing of a scalar output (the planner handles both)?"""
    return _boxed_argument(node) or unboxed_output(fgraph, node.outputs[0])


def weight(op) -> int:
    """How much code a node of `op` makes: 1, and the nodes of its inner graph (a
    Composite's scalar graph, a Scan's body, a Blockwise's core, ...)."""
    inner = (
        getattr(op, "fgraph", None)
        or getattr(getattr(op, "scalar_op", None), "fgraph", None)
        or getattr(getattr(op, "core_op", None), "fgraph", None)
    )
    if inner is None:
        return 1
    return 1 + sum(weight(n.op) for n in inner.apply_nodes)


def _copyable(node) -> bool:
    """May `node` be copied into the units that read it? Its op is one of
    `COPIED_OPS`, and it overwrites nothing (a copy would overwrite again)."""
    return isinstance(node.op, COPIED_OPS) and not node.op.destroy_map


def _unit_views(fgraph, group, inputs, outs):
    """The `view_map` of a unit of the nodes `group`: the outputs that may be views of
    an input, from the `view_map`s of its nodes. With it the destroy handler keeps
    ordering the readers of such an output before what overwrites the input.

    Its other outputs are new memory, or inputs it overwrites (`_unit_destroys`).
    Returns None when it can't declare them: an output that may view several inputs,
    one of which something overwrites."""
    pos = {v: k for k, v in enumerate(inputs)}
    views = {}  # inner variable -> positions of the inputs it may be a view of
    for n in group:
        for k, srcs in n.op.view_map.items():
            viewed = set().union(
                *(
                    {pos[i]} if i in pos else views.get(i, set())
                    for i in (n.inputs[s] for s in srcs)
                )
            )
            if viewed:
                views[n.outputs[k]] = viewed
    view_map = {}
    for j, o in enumerate(outs):
        viewed = views.get(o, set())
        if len(viewed) == 1:
            view_map[j] = list(viewed)
        elif (
            viewed
            and hasattr(fgraph, "destroy_handler")
            and fgraph.has_destroyers([inputs[i] for i in viewed])
        ):
            return None
    return view_map


def _destroyed_inputs(group, inputs):
    """The inputs of a unit of the nodes `group` that its nodes overwrite: {the output
    of the node that overwrites it: the input}. A node overwriting a view made inside
    the unit overwrites the input it is a view of. None if that isn't one input (a
    view of several), which a `destroy_map` can't say."""
    members = set(group)
    destroyed = {}
    for n in group:
        for k, srcs in n.op.destroy_map.items():
            for s in srcs:
                var = n.inputs[s]
                while var.owner in members:
                    node = var.owner
                    viewed = node.op.view_map.get(node.outputs.index(var))
                    if not viewed:
                        break  # new memory of the unit's own
                    if len(viewed) != 1:
                        return None
                    var = node.inputs[viewed[0]]
                if var in inputs:
                    destroyed[n.outputs[k]] = var
    return destroyed


def _holder(o, outs, members):
    """The output of a unit among `outs` that holds the memory inner variable `o` is
    written to: `o` itself, or an output that is only a view of it. None if there
    is none."""
    for out in outs:
        var = out
        while True:
            if var is o:
                return out
            node = var.owner
            if node not in members:
                break
            viewed = node.op.view_map.get(node.outputs.index(var))
            if not viewed or len(viewed) != 1:
                break
            var = node.inputs[viewed[0]]
    return None


def _unit_destroys(inputs, outs, destroyed):
    """The `destroy_map` of a unit: each input its nodes overwrite (`destroyed`), by the
    output holding the memory overwritten."""
    pos = {v: k for k, v in enumerate(inputs)}
    return {outs.index(o): [pos[var]] for o, var in destroyed.items()}


class CompilationUnit(OpFromGraph):
    """A unit the rewrite made: an OpFromGraph run as one module, which says what it
    holds: `unit[2]: Subtensor{i}, Alloc`."""

    def __str__(self):
        nodes = self.fgraph.toposort()
        names = ", ".join(str(n.op) for n in nodes)
        return f"unit[{len(nodes)}]: {names[:120]}"


class Unit:
    """A unit being formed: its `members` (in no order), and those it `owns`, the
    nodes no other unit has a copy of (its root, and the roots merged into it). Only
    the outputs of owned nodes leave a unit.

    For example, once the units of `exp(x[0])` and of `IncSubtensor(z, exp(x[0]))` have
    merged, the unit owns the exp and the IncSubtensor, and has a copy of `x[0]`. Any
    other unit reading `x[0]` has its own copy."""

    members: set[Apply]
    owns: set[Apply]
    #: The position of its first owned node in the graph's order: ties and the order
    #: of the units.
    first: int
    #: The code its members make (`weight`).
    weight: int
    #: How many of the nodes it owns are expensive.
    expensive: int
    #: The work of the cheap nodes it owns, together.
    cost: float

    def __init__(self, members, owns, first, weight, expensive, cost):
        self.members = members
        self.owns = owns
        self.first = first
        self.weight = weight
        self.expensive = expensive
        self.cost = cost


def _leaves(o, owns, members, clients) -> bool:
    """Is `o`, a value made in a unit, needed outside it, so an output of the unit?
    It is when a node outside the unit reads it (or the graph returns it), and when a
    copy in the unit reads it whose values are needed outside: a copy other units have
    too stays in the graph for them, reading `o`."""
    for c, _ in clients[o]:
        if c not in members:
            return True
        if c not in owns and any(_leaves(x, owns, members, clients) for x in c.outputs):
            return True
    return False


def _shares_memory(owns, members, clients) -> bool:
    """Would two outputs of a unit (values of the nodes it `owns` that are needed
    outside it) be in the same memory, made inside it (a value and a view of it)? A
    `view_map` can't say that, so no unit may be made so."""
    seen = set()
    for n in owns:
        for o in n.outputs:
            if not _leaves(o, owns, members, clients):
                continue
            root = o
            while root.owner in members:
                node = root.owner
                viewed = node.op.view_map.get(node.outputs.index(root), ())
                if len(viewed) != 1:
                    break
                root = node.inputs[viewed[0]]
            if root.owner in members:
                if root in seen:
                    return True
                seen.add(root)
    return False


def _reaches(succ, a, b) -> bool:
    """Is there a path from unit `a` to unit `b`, not through the direct edge a -> b?"""
    stack = [s for s in succ[a] if s is not b]
    seen = set(stack)
    while stack:
        s = stack.pop()
        if s is b:
            return True
        for t in succ[s] - seen:
            seen.add(t)
            stack.append(t)
    return False


class GroupIntoUnits(GraphRewriter):
    """See the module. `cheap`: the most work (`llvm_work`) a cheap node does;
    `max_cost`: the most work of a unit's cheap nodes together; `max_weight`: the
    largest unit (by `weight`) a merge may make."""

    def __init__(self, cheap=1000.0, max_cost=10_000.0, max_weight=512):
        super().__init__()
        self.cheap = cheap
        self.max_cost = max_cost
        self.max_weight = max_weight

    def units(self, fgraph) -> list[Unit]:
        """The units of the graph (see the module), in topological order of their
        first nodes."""
        # Imported here: the LLVM backend imports pytensor.tensor, which imports this.
        from pytensor.link.llvm.analysis.work import llvm_work

        orderings = fgraph.orderings()
        order = [
            n
            for n in toposort_with_orderings(fgraph.outputs, orderings=orderings)
            if not _outside(fgraph, n)
        ]
        pos = {n: k for k, n in enumerate(order)}
        ordered = set(orderings) | {m for ms in orderings.values() for m in ms}
        clients = fgraph.clients
        copied = {
            n
            for n in order
            if _copyable(n)
            and n not in ordered
            and all(
                not isinstance(c.op, Output) and c in pos
                for o in n.outputs
                for c, _ in clients[o]
            )
        }

        def cone(root):
            found, stack = set(), [root]
            while stack:
                for i in stack.pop().inputs:
                    m = i.owner
                    if m in copied and m not in found:
                        found.add(m)
                        stack.append(m)
            return found

        weights = {n: weight(n.op) for n in order}
        units = []
        unit_of = {}
        for r in order:
            if r in copied:
                continue
            work = 0.0 if _copyable(r) else llvm_work(r.op, r).total
            expensive = work is None or work > self.cheap
            members = {r, *cone(r)}
            u = Unit(
                members,
                {r},
                pos[r],
                sum(weights[n] for n in members),
                int(expensive),
                0.0 if expensive else work,
            )
            unit_of[r] = u
            units.append(u)
        self._merge(units, unit_of, orderings, weights, clients)
        return sorted(set(unit_of.values()), key=lambda u: u.first)

    def _merge(self, units, unit_of, orderings, weights, clients):
        """Merge units next to each other (one reads the other) while the result has at
        most one expensive node, cheap nodes of at most `max_cost` work together, a
        weight of at most `max_weight`, and the graph of units stays acyclic. Small units merge first.
        Units an ordering connects stay apart: a unit runs its nodes in the order of
        their data, not of the orderings."""
        succ: dict[Unit, set[Unit]] = {u: set() for u in units}
        pred: dict[Unit, set[Unit]] = {u: set() for u in units}
        apart: dict[Unit, set[Unit]] = {u: set() for u in units}
        for u in units:
            for n in u.members:
                for i in n.inputs:
                    v = unit_of.get(i.owner)
                    if v is not None and v is not u:
                        succ[v].add(u)
                        pred[u].add(v)
        for n, befores in orderings.items():
            for m in befores:
                a, b = unit_of.get(m), unit_of.get(n)
                if a is not None and b is not None and a is not b:
                    succ[a].add(b)
                    pred[b].add(a)
                    apart[a].add(b)
                    apart[b].add(a)

        def key(u):
            return (u.weight, u.first)

        def merged(u, v):
            if (
                v in apart[u]
                or u.expensive + v.expensive > 1
                or u.cost + v.cost > self.max_cost
            ):
                return None
            members = u.members | v.members
            w = sum(weights[n] for n in members)
            if w > self.max_weight:
                return None
            a, b = (u, v) if v in succ[u] else (v, u)
            # with no other edge out of a or into b, no other path joins them
            if len(succ[a]) > 1 and len(pred[b]) > 1 and _reaches(succ, a, b):
                return None
            owns = u.owns | v.owns
            if _shares_memory(owns, members, clients):
                return None
            return Unit(
                members,
                owns,
                min(u.first, v.first),
                w,
                u.expensive + v.expensive,
                u.cost + v.cost,
            )

        def replace(old, new):
            for edges, back in ((succ, pred), (pred, succ)):
                for w in edges.pop(old):
                    back[w].discard(old)
                    if w is not new:
                        back[w].add(new)
                        edges[new].add(w)
            for w in apart.pop(old):
                apart[w].discard(old)
                apart[w].add(new)
                apart[new].add(w)

        heap = [(*key(u), k, u) for k, u in enumerate(units)]
        heapq.heapify(heap)
        counter = len(heap)
        while heap:
            *_, u = heapq.heappop(heap)
            if u not in succ:
                continue  # merged into another
            for v in sorted(succ[u] | pred[u], key=key):
                m = merged(u, v)
                if m is None:
                    continue
                for e in (succ, pred, apart):
                    e[m] = set()
                replace(u, m)
                replace(v, m)
                for n in m.owns:
                    unit_of[n] = m
                heapq.heappush(heap, (*key(m), counter, m))
                counter += 1
                break

    def apply(self, fgraph):
        # Imported here: the LLVM backend imports pytensor.tensor, which imports this.
        from pytensor.link.llvm.linker import EXTERNAL_CONSTANT_BYTES
        from pytensor.link.llvm.types import is_external

        # the option of the LLVM linker compiling the graph
        min_bytes = getattr(
            get_active_mode(fgraph).linker,
            "external_constant_bytes",
            EXTERNAL_CONSTANT_BYTES,
        )
        self.lift_external_constants(fgraph, min_bytes)
        self.box_scalar_arguments(fgraph)
        self.box_scalar_outputs(fgraph)
        clients = fgraph.clients
        order = fgraph.toposort()
        for unit in self.units(fgraph):
            members = unit.members
            if len(members) == 1:
                continue  # the node itself is what the backend compiles
            group = [n for n in order if n in members]
            produced = {o for n in group for o in n.outputs}
            inputs = []
            for n in group:
                for i in n.inputs:
                    if (
                        i not in produced
                        and (not isinstance(i, Constant) or is_external(i, min_bytes))
                        and i not in inputs
                    ):
                        inputs.append(i)
            outs = [
                o
                for n in group
                if n in unit.owns
                for o in n.outputs
                if _leaves(o, unit.owns, members, clients)
            ]
            if not outs:
                continue
            # what overwrites an input of the unit is an output of it, which says so
            destroyed = _destroyed_inputs(group, inputs)
            if destroyed is None:
                continue
            # by the output holding the memory, which is the overwriting output if
            # nothing that leaves the unit views it
            members = set(group)
            destroyed = {
                (h if (h := _holder(o, outs, members)) is not None else o): var
                for o, var in destroyed.items()
            }
            outs += [o for o in destroyed if o not in outs]
            view_map = _unit_views(fgraph, group, inputs, outs)
            if view_map is None:
                continue
            op = CompilationUnit(
                inputs,
                outs,
                inline=False,
                name="unit",
                view_map=view_map,
                destroy_map=_unit_destroys(inputs, outs, destroyed),
            )
            new = op(*inputs, return_list=True)
            fgraph.replace_all(
                [(o, n) for o, n in zip(outs, new, strict=True) if fgraph.clients[o]],
                reason="llvm_units",
            )

    @staticmethod
    def lift_external_constants(fgraph, min_bytes):
        """The external constants (`is_external` for `min_bytes`) of the inner graphs
        of Scans and OpFromGraphs become inputs of their nodes: non-sequences of a Scan,
        inputs after the others of an OpFromGraph. The code of a node then doesn't
        depend on their values. External constants of nested inner graphs move out
        level by level. It runs after the inner graphs are compiled (`scan_inner_graph`,
        `ofg_inner_graph`), so that they stay as compiled."""
        for node in fgraph.toposort():
            op, lifted = _lift_external_constants(node.op, min_bytes)
            if lifted:
                new = op.make_node(*node.inputs, *lifted)
                fgraph.replace_all(
                    list(zip(node.outputs, new.outputs, strict=True)),
                    reason="llvm_units",
                )

    @staticmethod
    def box_scalar_arguments(fgraph):
        """Scalar arguments of the function are read as `TensorFromScalar` of them, the
        0-d array they arrive in, so their readers can be units."""
        for s in fgraph.inputs:
            if not isinstance(s.type, ScalarType):
                continue
            uses = list(fgraph.clients[s])
            if not uses:
                continue
            box = tensor_from_scalar(s)
            back = scalar_from_tensor(box)
            for c, k in uses:
                if isinstance(c.op, TensorFromScalar):
                    fgraph.replace(c.outputs[0], box, reason="llvm_units")
                else:
                    fgraph.change_node_input(c, k, back, reason="llvm_units")

    @staticmethod
    def box_scalar_outputs(fgraph):
        """Scalar outputs of the function leave as `ScalarFromTensor` of a 0-d array:
        the `TensorFromScalar` joins the unit making the scalar, and the planner
        returns the array."""
        for i, o in enumerate(fgraph.outputs):
            if isinstance(o.type, ScalarType) and not unboxed_output(fgraph, o):
                fgraph.change_node_input(
                    fgraph.get_output_client(i)[0],
                    0,
                    scalar_from_tensor(tensor_from_scalar(o)),
                    reason="llvm_units",
                )


def _lift_external_constants(op: Op, min_bytes: int) -> tuple[Op, list[Variable]]:
    """`op` with the external constants (`is_external` for `min_bytes`) its inner
    graph reads as inputs after its others, and these constants, the inputs to add to
    its node. `op` itself and no constants if it has none, or isn't a Scan or an
    OpFromGraph.

    The new inner graph keeps the order of the nodes of the old one: it may be
    compiled for a backend already, with ops that destroy their inputs, where only
    that order is right. A constant that is an output of the inner graph stays a
    constant there."""
    from pytensor.link.llvm.types import is_external
    from pytensor.scan.op import Scan

    if not isinstance(op, Scan | OpFromGraph) or isinstance(op, SymbolicOp):
        return op, []
    graph = op.fgraph
    inputs = [var.type() for var in graph.inputs]
    memo: dict[Variable, Variable] = dict(zip(graph.inputs, inputs, strict=True))
    lifted: dict[Variable, Variable] = {}
    nodes = []
    for node in graph.toposort():
        # what a nested inner graph lifts are external constants of this one
        inner_op, extra = _lift_external_constants(node.op, min_bytes)
        node_inputs = []
        for var in [*node.inputs, *extra]:
            if var in memo:
                node_inputs.append(memo[var])
            elif is_external(var, min_bytes):
                if var not in lifted:
                    lifted[var] = var.type()
                node_inputs.append(lifted[var])
            else:
                node_inputs.append(var)
        new = Apply(inner_op, node_inputs, [var.type() for var in node.outputs])
        memo.update(zip(node.outputs, new.outputs, strict=True))
        nodes.append(new)
    if not lifted:
        return op, []
    new_graph = FrozenFunctionGraph.from_toposort(
        [*inputs, *lifted.values()], [memo.get(o, o) for o in graph.outputs], nodes
    )
    new_op: Op = (
        op.clone_with_inner_graph(new_graph, n_appended_non_seqs=len(lifted))
        if isinstance(op, Scan)
        else op.clone_with_inner_graph(new_graph)
    )
    return new_op, list(lifted)


# opt-in by name (the LLVM linker requires it)
optdb.register("llvm_units", GroupIntoUnits(), position=200)
