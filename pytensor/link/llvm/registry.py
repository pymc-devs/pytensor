"""What ops register with the LLVM backend, and what planning and codegen ask about it.

An op registers:

* `llvm_emit(op, node, codegen, inputs, outputs)`, which emits the node's code
  (codegen/interface.py says what an emitter gets);
* optionally `llvm_layout(op, node, input_layouts, ctx)`, which says the layout of
  each output given the inputs' layouts. That is the only thing about its outputs that
  the op doesn't already say;
* optionally `llvm_supports(op, node)`, for an emitter that handles only some nodes of
  its op;
* optionally `llvm_views(op, node)`, for outputs the emitter always makes a view of an
  input, which their callers then know while generating code (`Passing.VIEW`);
* instead of the last two, `llvm_plan(op, node, input_layouts, ctx)` if its code runs
  inner graphs (Scan, OpFromGraph, Blockwise, random variables): everything planning
  decides about the node, with the plans of those graphs (`NodePlan`).

For example, `dispatch/elemwise.py` registers `llvm_emit` and `llvm_layout` for
Elemwise. A node runs its op's emitter if that supports it (`can_generate`), else the
fallback emitter (dispatch/fallback.py), which calls an implementation that exists
already; `node_plan` asks the one that runs it. `planning/signature.py` combines
those layouts with the op's `view_map` and `destroy_map` into the outputs of the
node's function.

Importing this module registers the ops' implementations (`dispatch/`), so that what it
answers never depends on what else happens to be imported.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import singledispatch
from hashlib import sha256
from typing import TYPE_CHECKING

import numpy as np

from pytensor.link.llvm.layout import Layout
from pytensor.link.llvm.types import is_absent, repr_of


if TYPE_CHECKING:
    from pytensor.graph.basic import Apply
    from pytensor.graph.fg import AbstractFunctionGraph
    from pytensor.graph.op import Op
    from pytensor.graph.type import Type
    from pytensor.link.llvm.codegen.context import Codegen
    from pytensor.link.llvm.codegen.interface import EmitterInput, EmitterOutput
    from pytensor.link.llvm.codegen.kernel_module import CodegenOptions
    from pytensor.link.llvm.planning.plan import PlannedGraph, Step
    from pytensor.link.llvm.planning.planner import Planner


@dataclass(frozen=True)
class LayoutContext:
    """What `llvm_layout` and `llvm_plan` may use besides the node and its inputs'
    layouts."""

    #: plans inner graphs for the layouts of their inputs (`Planner.graph`,
    #: `Planner.core_op`)
    planner: Planner
    #: the options of code generation
    options: CodegenOptions


@singledispatch
def llvm_layout(
    op: Op, node: Apply, input_layouts: list[Layout | None], ctx: LayoutContext
) -> list[Layout | None]:
    """Return the layout of each output of `node`, given its inputs' layouts (None for
    an output without one: not a tensor). `ctx` has what else it may need (the
    options of code generation).

    This default (`default_layouts`): C for new memory, nothing known for an output
    the `view_map` lists. An emitter may write an output into an input it destroys
    (`TensorOutput.overwrite`) only where the input's layout implies the one declared
    here: one that does declares the input's (`overwritten_layout`).

    New memory is allocated exactly in the layout declared, which must be packed. An
    output that may be a view can declare less (some strides unknown); where it is a
    copy, the copy is packed in a layout that implies it (`Layout.allocation`). A view's
    layout must be true of the view the emitter builds: `TensorOutput.set_view` relies
    on it."""
    return default_layouts(node)


def default_layouts(node: Apply) -> list[Layout | None]:
    """The default layout of each output of `node`: C for new memory, nothing known for
    an output the `view_map` lists, None for an output that isn't a tensor."""
    layouts: list[Layout | None] = []
    for k, var in enumerate(node.outputs):
        ndim = getattr(var.type, "ndim", None)
        if ndim is None:
            layouts.append(None)
        elif node.op.view_map.get(k):
            # view_map redesign: unknown because the output may be a view or a copy, and
            # the layout must cover both. An output that is always a view could declare
            # what the view is (from its input's layout) and never need a copy's.
            layouts.append(Layout.dynamic(ndim))
        else:
            layouts.append(Layout.c(ndim))
    return layouts


@singledispatch
def llvm_emit(
    op: Op,
    node: Apply,
    cg: Codegen,
    inputs: list[EmitterInput],
    outputs: list[EmitterOutput | None],
) -> None:
    """Emit the code of `node` (see codegen/interface.py for what it gets).

    Raise NotImplementedError for a node it can't handle: something else runs it
    then."""
    raise NotImplementedError(f"No LLVM backend implementation for {op}")


@singledispatch
def llvm_views(op: Op, node: Apply, planner: Planner) -> list[int | None]:
    """Return, per output of `node`, the input the emitter always makes it a view of,
    or None. Such an output is passed as a view (`Passing.VIEW`): it never holds memory
    of its own, so nothing allocates or frees memory for it, and the code reading it
    knows it is in the input's memory. The input must be in the output's `view_map`,
    and the emitter must produce it with `set_view` (anything else fails while
    generating code).

    For example, DimShuffle's emitter returns `[0]`: its output is always a view of its
    input. Reshape's doesn't declare one, since it copies an input that isn't
    contiguous.

    Default: no output is always a view."""
    return [None] * len(node.outputs)


@dataclass(frozen=True)
class NodePlan:
    """What planning decides about a node's code (`llvm_plan`): the layout of each
    output, the input each output is always a view of (or None), and the plans of the
    inner graphs its code runs, by role. For example, a Scan's plan has its loop body
    under "body"; its emitter generates the body from that plan (`Codegen.step`)."""

    outputs: list[Layout | None]
    views: list[int | None]
    inner: dict[str, PlannedGraph] = field(default_factory=dict)


@singledispatch
def llvm_plan(
    op: Op, node: Apply, input_layouts: list[Layout | None], ctx: LayoutContext
) -> NodePlan:
    """Plan `node`'s code for its inputs' layouts. Ops whose code runs inner graphs
    register this, and plan those graphs with `ctx.planner`; they register neither
    `llvm_layout` nor `llvm_views`, which are never called for them.

    This default is for every other op: its layouts are `llvm_layout`'s, its views
    `llvm_views`', and it has no inner graphs."""
    return NodePlan(
        llvm_layout(op, node, input_layouts, ctx),
        llvm_views(op, node, ctx.planner),
    )


def has_emitter(op: Op) -> bool:
    """Is an emitter registered for the type of `op`?"""
    return llvm_emit.dispatch(type(op)) is not llvm_emit.dispatch(object)


@singledispatch
def llvm_supports(op: Op, node: Apply) -> bool:
    """Can `llvm_emit` generate `node`? Asked before the node's code is generated
    (when the planner chooses how it runs), so an emitter never refuses: one that
    handles only some nodes of its op registers a check here. A check depends on the
    node alone, not on layouts.

    Default: every input and output has a representation (`supported_types`)."""
    return supported_types(node)


@singledispatch
def llvm_cache_key(op: Op, node: Apply | None) -> str | None:
    """Return a key for the code generated for `op` (of `node`, None for an op inside
    another, such as an Elemwise's scalar op): equal keys must mean the same code, given
    the same node signature, types, constant inputs and options, which the compile
    cache (cache.py) adds. None: the op can't be cached.

    The key is asked before any code is generated: a cache hit skips generating it.
    So it can't come from `llvm_emit`, which writes into a module and returns nothing.

    This default (`op_cache_key`): the op's type and `__props__`, with the ops and
    graphs among them replaced by their keys (an Elemwise of a Composite gets the
    Composite's key, from its graph). An op whose code depends on anything else, for
    example an inner graph that isn't a prop, registers its own key; an op without
    `__props__` (compared by identity) can't be cached.

    Code depending on global state (config, environment variables) must put that into
    the key, or into the options."""
    props = getattr(op, "_props_dict", None)
    if props is None:
        return None
    return op_cache_key(op, **props())


def op_cache_key(op: Op, **fields) -> str | None:
    """A key of `op` from its type, `fields` (the values its code depends on) and its
    `destroy_map` and `view_map`; None if a field has no key (`value_cache_key`). For
    example, Scan's:

        op_cache_key(op, fgraph=op.fgraph, info=op.info)
    """
    parts = []
    for name, value in sorted(fields.items()):
        key = value_cache_key(value)
        if key is None:
            return None
        parts.append((name, key))
    maps = (
        sorted((k, tuple(v)) for k, v in op.destroy_map.items()),
        sorted((k, tuple(v)) for k, v in op.view_map.items()),
    )
    return _digest((_qualname(type(op)), tuple(parts), maps))


def value_cache_key(value: object) -> str | None:
    """A key of a value an op's code depends on: plain values by their repr, ops by
    `llvm_cache_key`, graphs by `fgraph_cache_key`, types by `type_cache_key`, arrays by
    their contents, classes by name, anything else by its pickle (None if it doesn't
    pickle)."""
    from pytensor.graph.fg import AbstractFunctionGraph
    from pytensor.graph.op import Op
    from pytensor.graph.type import Type
    from pytensor.link.utils import cache_key_for_constant, hash_from_pickle_dump

    if value is None or isinstance(value, str | bool | int | float):
        return repr(value)
    if isinstance(value, Op):
        return llvm_cache_key(value, None)
    if isinstance(value, AbstractFunctionGraph):
        return fgraph_cache_key(value)
    if isinstance(value, Type):
        return type_cache_key(value)
    if isinstance(value, type):
        return _qualname(value)
    if isinstance(value, np.ndarray | np.generic):
        return str(cache_key_for_constant(value))
    if isinstance(value, tuple | list | frozenset | set | dict):
        items: Iterable = value
        if isinstance(value, dict):
            items = sorted(value.items(), key=repr)
        elif isinstance(value, frozenset | set):
            items = sorted(value, key=repr)
        keys = []
        for item in items:
            key = value_cache_key(item)
            if key is None:
                return None
            keys.append(key)
        return f"{type(value).__name__}({', '.join(keys)})"
    try:
        return hash_from_pickle_dump(value)
    except Exception:
        return None


def type_cache_key(t: Type) -> str | None:
    """A key of the type `t`: dtype and static shape for tensors and scalars, else its
    pickle."""
    from pytensor.link.utils import hash_from_pickle_dump
    from pytensor.scalar.basic import ScalarType
    from pytensor.tensor.type import TensorType

    if type(t) is TensorType:
        return f"TensorType({t.dtype}, {t.shape})"
    if type(t) is ScalarType:
        return f"ScalarType({t.dtype})"
    try:
        return hash_from_pickle_dump(t)
    except Exception:
        return None


def fgraph_cache_key(fgraph: AbstractFunctionGraph) -> str | None:
    """A key of an inner graph (a Composite's, Scan's or OpFromGraph's): the types of
    its inputs, and per node in order its op's key, where its inputs come from (an
    input, a constant by its value, an output of an earlier node) and its output
    types. None if a node can't be cached. Names don't count, so the same graph built
    again has the same key."""
    from pytensor.graph.basic import Constant
    from pytensor.link.utils import cache_key_for_constant

    origin: dict = {}
    inputs = []
    for i, var in enumerate(fgraph.inputs):
        origin[var] = f"in{i}"
        inputs.append(type_cache_key(var.type))

    def where(var):
        if var not in origin:
            if not isinstance(var, Constant):
                return None
            origin[var] = _digest(
                (type_cache_key(var.type), cache_key_for_constant(var.data))
            )
        return origin[var]

    nodes = []
    for n, node in enumerate(fgraph.toposort()):
        key = llvm_cache_key(node.op, node)
        sources = tuple(where(var) for var in node.inputs)
        types = tuple(type_cache_key(var.type) for var in node.outputs)
        if key is None or None in sources or None in types:
            return None
        nodes.append((key, sources, types))
        for j, var in enumerate(node.outputs):
            origin[var] = f"n{n}.{j}"
    outputs = tuple(where(var) for var in fgraph.outputs)
    if None in inputs or None in outputs:
        return None
    return _digest(("fgraph", tuple(inputs), tuple(nodes), outputs))


def _qualname(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def _digest(parts: object) -> str:
    return sha256(repr(parts).encode()).hexdigest()


def supported_types(node: Apply) -> bool:
    """Do the node's inputs and outputs all have a representation, with element types
    the backend supports?"""
    for var in (*node.inputs, *node.outputs):
        t = var.type
        if is_absent(t):
            continue
        try:
            # This also checks the element type.
            repr_of(t)
        except NotImplementedError:
            return False
    return True


def can_generate(node: Apply) -> bool:
    """Has `node` an emitter that supports it? The planner asks once per step and
    records it (`Step.generated`); code generation runs what it recorded."""
    return has_emitter(node.op) and llvm_supports(node.op, node)


def node_plan(
    node: Apply,
    input_layouts: Sequence[Layout | None],
    ctx: LayoutContext,
    generated: bool,
) -> NodePlan:
    """What planning decides about `node`'s code for its inputs' layouts: its emitter's
    `llvm_plan` if it is `generated`, else the fallback's (dispatch/fallback.py): the
    layouts of its outputs, no views and no inner graphs.

    An op class with an `llvm_plan` of its own may not have an `llvm_layout` or
    `llvm_views` registered for the same class or a subclass of it, since those would
    never be called. This is checked once per class. For example, FusedElemwise
    registers `llvm_layout`, while OpFromGraph, a base of it, registers `llvm_plan`.
    Its `llvm_layout` is called because its `FinalizedOpFromGraph` base registers the
    default `llvm_plan` again."""
    if not generated:
        from pytensor.link.llvm.dispatch import fallback

        layouts = fallback.layout(node.op, node, list(input_layouts), ctx)
        return NodePlan(layouts, [None] * len(node.outputs))
    cls = type(node.op)
    if cls not in _plan_hooks_checked:

        def registered_at(hook) -> type:
            # the class `hook`'s implementation for `cls` is registered for; `object`
            # for the default, also where a class registers it again
            implementation = hook.dispatch(cls)
            if implementation is hook.dispatch(object):
                return object
            return next(
                c for c in cls.__mro__ if hook.registry.get(c) is implementation
            )

        planned_at = registered_at(llvm_plan)
        for name, hook in (("llvm_layout", llvm_layout), ("llvm_views", llvm_views)):
            at = registered_at(hook)
            if planned_at is not object and issubclass(at, planned_at):
                raise TypeError(
                    f"{_qualname(cls)}: its `{name}` for {_qualname(at)} is "
                    f"never called, since it has an `llvm_plan` for "
                    f"{_qualname(planned_at)}"
                )
        _plan_hooks_checked.add(cls)
    return llvm_plan(node.op, node, list(input_layouts), ctx)


#: the op classes `node_plan` checked the hooks of
_plan_hooks_checked: set[type] = set()


def node_emit(
    step: Step,
    cg: Codegen,
    inputs: list[EmitterInput],
    outputs: list[EmitterOutput | None],
) -> None:
    """Emit the code of the node of `step`: its emitter's if the planner decided so
    (`Step.generated`), else the fallback's."""
    node = step.node
    if step.generated:
        llvm_emit(node.op, node, cg, inputs, outputs)
        return
    from pytensor.link.llvm.dispatch import fallback

    fallback.emit(node.op, node, cg, inputs, outputs)


__all__ = [
    "LayoutContext",
    "NodePlan",
    "can_generate",
    "default_layouts",
    "fgraph_cache_key",
    "has_emitter",
    "llvm_cache_key",
    "llvm_emit",
    "llvm_layout",
    "llvm_plan",
    "llvm_supports",
    "llvm_views",
    "node_emit",
    "node_plan",
    "op_cache_key",
    "supported_types",
    "type_cache_key",
    "value_cache_key",
]


# The ops' implementations register themselves when imported. They import this module,
# which is complete by now.
import pytensor.link.llvm.dispatch  # noqa: E402, F401
