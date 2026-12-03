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
  input, which their callers then know while generating code (`Passing.VIEW`).

For example, `dispatch/elemwise.py` registers `llvm_emit` and `llvm_layout` for
Elemwise. A node runs its op's emitter if that supports it (`can_generate`), else the
fallback emitter (dispatch/fallback.py), which calls an implementation that exists
already; `node_layouts` asks the one that runs it. `planning/signature.py` combines
those layouts with the op's `view_map` and `destroy_map` into the outputs of the
node's function.

Importing this module registers the ops' implementations (`dispatch/`), so that what it
answers never depends on what else happens to be imported.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import singledispatch
from typing import TYPE_CHECKING

from pytensor.link.llvm.codegen.kernel_module import CodegenOptions
from pytensor.link.llvm.layout import Layout
from pytensor.link.llvm.types import is_absent, repr_of


if TYPE_CHECKING:
    from pytensor.graph.basic import Apply
    from pytensor.graph.op import Op
    from pytensor.link.llvm.codegen.context import Codegen
    from pytensor.link.llvm.codegen.interface import EmitterInput, EmitterOutput
    from pytensor.link.llvm.planning.planner import Planner


@dataclass(frozen=True)
class LayoutContext:
    """What `llvm_layout` may use besides the node and its inputs' layouts."""

    #: plans inner graphs for the layouts of their inputs, as codegen will run them
    #: (`Planner`)
    planner: Planner
    #: the options of code generation
    options: CodegenOptions = field(default_factory=CodegenOptions)


@singledispatch
def llvm_layout(
    op: Op, node: Apply, input_layouts: list[Layout | None], ctx: LayoutContext
) -> list[Layout | None]:
    """Return the layout of each output of `node`, given its inputs' layouts (None for
    an output without one: not a tensor). `ctx` has what else it may need: an
    OpFromGraph's emitter plans its graph (`ctx.planner`), and the layouts are the
    plan's.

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
    or None. `planner` decides how the nodes of inner graphs run, for an op whose views
    depend on them (OpFromGraph's). Such an output is passed as a view (`Passing.VIEW`): it never holds memory
    of its own, so nothing allocates or frees memory for it, and the code reading it
    knows it is in the input's memory. The input must be in the output's `view_map`,
    and the emitter must produce it with `set_view` (anything else fails while
    generating code).

    For example, DimShuffle's emitter returns `[0]`: its output is always a view of its
    input. Reshape's doesn't declare one, since it copies an input that isn't
    contiguous.

    Default: no output is always a view."""
    return [None] * len(node.outputs)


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
    """Has `node` an emitter that supports it? The planner decides this once per node
    and records it (`Planner.generates`), which is what the functions below ask."""
    return has_emitter(node.op) and llvm_supports(node.op, node)


def node_layouts(
    node: Apply, input_layouts: Sequence[Layout | None], ctx: LayoutContext
) -> list[Layout | None]:
    """The layout of each output of `node`: what the code running it says
    (`llvm_layout` of its emitter if it supports the node, else of the fallback that
    runs it: dispatch/fallback.py)."""
    if ctx.planner.generates(node):
        return llvm_layout(node.op, node, list(input_layouts), ctx)
    from pytensor.link.llvm.dispatch import fallback

    return fallback.layout(node.op, node, list(input_layouts), ctx)


def node_views(node: Apply, planner: Planner) -> list[int | None]:
    """Per output of `node`, the input it is always a view of, or None: what the
    emitter running it declares (`llvm_views`), if `planner` runs it with its emitter.
    The fallback declares none."""
    if planner.generates(node):
        return llvm_views(node.op, node, planner)
    return [None] * len(node.outputs)


def node_emit(
    node: Apply,
    cg: Codegen,
    inputs: list[EmitterInput],
    outputs: list[EmitterOutput | None],
) -> None:
    """Emit the code of `node`: its emitter's if it supports the node, else the
    fallback's (the same choice as `node_layouts`)."""
    if cg.unit.planner.generates(node):
        llvm_emit(node.op, node, cg, inputs, outputs)
        return
    from pytensor.link.llvm.dispatch import fallback

    fallback.emit(node.op, node, cg, inputs, outputs)


__all__ = [
    "LayoutContext",
    "can_generate",
    "default_layouts",
    "has_emitter",
    "llvm_emit",
    "llvm_layout",
    "llvm_supports",
    "llvm_views",
    "node_emit",
    "node_layouts",
    "node_views",
    "supported_types",
]


# The ops' implementations register themselves when imported. They import this module,
# which is complete by now.
import pytensor.link.llvm.dispatch  # noqa: E402, F401
