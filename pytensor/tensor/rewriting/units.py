"""Split a graph into compiled units (for the LLVM backend).

A late rewrite that wraps parts of the graph in
``OpFromGraph(execution=Execution.ONE_MODULE)``: the backend compiles each node of the
program in a module of its own (in parallel with the others), and a unit's nodes in
its module.

Nodes are *heavy* or *light*. A light node does almost no work: it returns views of its
inputs (DimShuffle, basic Subtensor, Reshape, ...), or all its inputs and outputs are
tiny (scalars, 0-d arrays, shapes). Every other node is heavy, whatever its op.

Each heavy node is the *root* of a unit, which also holds its *light cone*: the light
nodes it depends on through light nodes only. A light node several units need is copied
into each of them. Data then only leaves a unit through its root, so the units are
convex (no path leaves a unit and comes back into it) without any check, and a profile
has one entry per heavy node. A few light nodes are roots of units too: those whose
value is needed where no unit can copy it (a graph output), those the graph's
orderings constrain (they read what a node overwrites), and shared ones too big to
copy.
A unit whose nodes are all light is merged into a unit next to it, while that keeps at
most one heavy node, a bounded size, and the graph of units acyclic.

A unit declares the inputs its nodes overwrite in its `destroy_map`, where a node
overwrites one directly: the backend lets that node overwrite it, as it would outside
the unit. A unit of one node isn't wrapped, the node itself is what the backend
compiles.

Scalar nodes are light, so they are copied into the units that read them; a ScalarType
value may still go from one unit to another. Only the function's own boundary is the
kernel ABI, which has no scalars: a scalar argument of the function enters as
``TensorFromScalar`` of it, which the backend passes as the 0-d array the argument
arrives in; a scalar output leaves as ``ScalarFromTensor`` of a 0-d array, which the
backend returns.
"""

from __future__ import annotations

import typing
from math import prod

from pytensor.compile import optdb
from pytensor.compile.builders import Execution, OpFromGraph
from pytensor.graph.basic import Constant
from pytensor.graph.fg import Output
from pytensor.graph.rewriting.basic import GraphRewriter
from pytensor.graph.traversal import toposort_with_orderings
from pytensor.scalar.basic import ScalarType
from pytensor.tensor.basic import (
    ScalarFromTensor,
    TensorFromScalar,
    scalar_from_tensor,
    tensor_from_scalar,
)
from pytensor.tensor.type import TensorType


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


def _size(v) -> int | None:
    """The number of elements of `v`, if its type says (1 for a scalar)."""
    if isinstance(v.type, ScalarType):
        return 1
    if isinstance(v.type, TensorType):
        shape = v.type.shape
        return None if None in shape else prod(typing.cast(tuple[int, ...], shape))
    return None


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
    the outputs of owned nodes leave a unit."""

    def __init__(self, root, cone):
        self.members = {root, *cone}
        self.owns = {root}

    def heavy(self, heavy) -> int:
        return sum(1 for n in self.owns if n in heavy)

    def weight(self) -> int:
        return sum(weight(n.op) for n in self.members)

    def shares_memory(self) -> bool:
        """Would two of its outputs (those of the nodes it owns) be in the same memory,
        made inside it (a value and a view of it)? A `view_map` can't say that, so no
        unit may be made so."""
        seen = set()
        for n in self.owns:
            for o in n.outputs:
                root = o
                while root.owner in self.members:
                    node = root.owner
                    viewed = node.op.view_map.get(node.outputs.index(root), ())
                    if len(viewed) != 1:
                        break
                    root = node.inputs[viewed[0]]
                if root.owner in self.members:
                    if root in seen:
                        return True
                    seen.add(root)
        return False


class GroupIntoUnits(GraphRewriter):
    """See the module. `tiny`: the most elements the inputs and outputs of a light node
    that isn't a view may have; `max_copy`: the largest light cone (by `weight`) copied
    into several units; `max_weight`: the largest unit a merge may make."""

    def __init__(self, tiny=16, max_copy=32, max_weight=512):
        super().__init__()
        self.tiny = tiny
        self.max_copy = max_copy
        self.max_weight = max_weight

    def light(self, node) -> bool:
        """Does `node` do almost no work? It overwrites nothing, and it only returns
        views of its inputs, or all its inputs and outputs are tiny and it has no inner
        graph it could run any number of times (a Scan's)."""
        op = node.op
        if op.destroy_map:
            return False
        if all(k in op.view_map for k in range(len(node.outputs))):
            return True
        if hasattr(op, "fgraph"):
            return False
        sizes = [_size(v) for v in (*node.inputs, *node.outputs)]
        return all(s is not None and s <= self.tiny for s in sizes)

    def units(self, fgraph) -> list[Unit]:
        """The units of the graph (see the module), in topological order of their
        roots."""
        orderings = fgraph.orderings()
        order = [
            n
            for n in toposort_with_orderings(fgraph.outputs, orderings=orderings)
            if not _outside(fgraph, n)
        ]
        pos = {n: k for k, n in enumerate(order)}
        ordered = set(orderings) | {m for ms in orderings.values() for m in ms}
        light = {n for n in order if self.light(n)}
        heavy = set(order) - light
        clients = fgraph.clients

        def readers(n):
            return [c for o in n.outputs for c, _ in clients[o]]

        # light nodes that must be roots: needed where no unit can copy them
        roots = set(heavy)
        for n in light:
            if n in ordered or any(
                isinstance(c.op, Output) or c not in pos for c in readers(n)
            ):
                roots.add(n)

        def cone(root):
            found, stack = set(), [root]
            while stack:
                for i in stack.pop().inputs:
                    m = i.owner
                    if m in pos and m in light and m not in roots and m not in found:
                        found.add(m)
                        stack.append(m)
            return found

        # shared light nodes too big to copy are roots too
        while True:
            cones = {r: cone(r) for r in roots}
            copies: dict = {}
            for c in cones.values():
                for m in c:
                    copies[m] = copies.get(m, 0) + 1
            big = {
                m
                for m, k in copies.items()
                if k > 1
                and weight(m.op) + sum(weight(a.op) for a in cone(m)) > self.max_copy
            }
            if not big:
                break
            roots |= big

        unit_of = {}
        units = []
        for r in sorted(roots, key=pos.__getitem__):
            u = Unit(r, cones[r])
            unit_of[r] = u
            units.append(u)
        self._merge(units, unit_of, heavy, orderings)
        return sorted(
            {id(u): u for u in unit_of.values()}.values(),
            key=lambda u: min(pos[n] for n in u.owns),
        )

    def _merge(self, units, unit_of, heavy, orderings):
        """Merge each unit whose nodes are all light into a unit next to it (that it
        reads or that reads it), while that keeps at most one heavy node, `max_weight`,
        and the graph of units acyclic. Units an ordering connects stay apart: a unit
        runs its nodes in the order of their data, not of the orderings."""

        def owner(n):
            return unit_of.get(n)

        def edges():
            succ = {id(u): set() for u in units}
            pred = {id(u): set() for u in units}
            ordered_pairs = set()
            for u in units:
                for n in u.members:
                    for i in n.inputs:
                        v = owner(i.owner)
                        if v is not None and v is not u:
                            succ[id(v)].add(id(u))
                            pred[id(u)].add(id(v))
            for n, befores in orderings.items():
                for m in befores:
                    u, v = owner(m), owner(n)
                    if u is not None and v is not None and u is not v:
                        succ[id(u)].add(id(v))
                        pred[id(v)].add(id(u))
                        ordered_pairs.add(frozenset((id(u), id(v))))
            return succ, pred, ordered_pairs

        def reaches(succ, a, b):
            """Is there a path from a to b, not through the direct edge a -> b?"""
            stack = [s for s in succ[a] if s != b]
            seen = set(stack)
            while stack:
                s = stack.pop()
                if s == b:
                    return True
                for t in succ[s] - seen:
                    seen.add(t)
                    stack.append(t)
            return False

        by_id = {id(u): u for u in units}
        changed = True
        while changed:
            changed = False
            succ, pred, ordered_pairs = edges()
            for u in sorted(units, key=Unit.weight):
                if u.heavy(heavy):
                    continue
                for vid in sorted(
                    succ[id(u)] | pred[id(u)], key=lambda v: by_id[v].weight()
                ):
                    v = by_id[vid]
                    if (
                        frozenset((id(u), vid)) in ordered_pairs
                        or v.heavy(heavy) > 1
                        or u.weight() + v.weight() > self.max_weight
                        or reaches(succ, id(u), vid)
                        or reaches(succ, vid, id(u))
                    ):
                        continue
                    merged = Unit.__new__(Unit)
                    merged.members = v.members | u.members
                    merged.owns = v.owns | u.owns
                    if merged.shares_memory():
                        continue
                    v.members, v.owns = merged.members, merged.owns
                    for n in u.owns:
                        unit_of[n] = v
                    units.remove(u)
                    del by_id[id(u)]
                    changed = True
                    break
                if changed:
                    break

    def apply(self, fgraph):
        self.box_scalar_arguments(fgraph)
        self.box_scalar_outputs(fgraph)
        clients = fgraph.clients
        graph_outputs = set(fgraph.outputs)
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
                        and not isinstance(i, Constant)
                        and i not in inputs
                    ):
                        inputs.append(i)
            outs = [
                o
                for n in group
                if n in unit.owns
                for o in n.outputs
                if o in graph_outputs or any(c not in members for c, _ in clients[o])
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
                execution=Execution.ONE_MODULE,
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


# opt-in by name (the LLVM linker requires it)
optdb.register("llvm_units", GroupIntoUnits(), position=200)
