"""The fallback emitter: the code of a node no emitter supports is a call of an
implementation that exists already. The registry runs it for those nodes
(`registry.node_layouts`, `emit_node`), and it is the emitter of a
`FinalizedOpFromGraph` (whose graph is how it is implemented, not code to run).

That implementation is the node's Rust kernel (kernels/rust.py), made for its inputs'
layouts (it chooses its outputs': `layout`), else its numba implementation
(kernels/numba.py), whose outputs are new memory, C-contiguous. Either writes an output
of a static shape into memory it is given, and allocates one of a shape only known
when it runs into the output's slot. A Rust kernel writes an output into the input it
overwrites where the signature lets it; numba overwrites the inputs its op destroys
and gets copies of those it may not. How a kernel is called is codegen's
(`call_node_kernel`, codegen/call.py).

An emitter can call an existing implementation the same way for some of its nodes (Dot
calls faer for large products).
"""

from __future__ import annotations

import time
from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING, Any

from pytensor.compile.builders import FinalizedOpFromGraph
from pytensor.link.llvm.codegen.array import Array
from pytensor.link.llvm.codegen.call import Kernel, call_node_kernel
from pytensor.link.llvm.codegen.interface import TensorOutput
from pytensor.link.llvm.kernels.rust import rust_kernel
from pytensor.link.llvm.layout import Layout
from pytensor.link.llvm.registry import (
    default_layouts,
    has_emitter,
    llvm_emit,
    llvm_layout,
)
from pytensor.link.llvm.types import is_absent


if TYPE_CHECKING:
    from pytensor.graph.basic import Apply
    from pytensor.graph.op import Op
    from pytensor.link.llvm.codegen.context import Codegen
    from pytensor.link.llvm.codegen.interface import EmitterInput, EmitterOutput
    from pytensor.link.llvm.registry import LayoutContext


def layout(
    op: Op, node: Apply, input_layouts: list[Layout | None], ctx: LayoutContext
) -> list[Layout | None]:
    """The layouts of the outputs of the call: what the Rust kernel chooses for these
    input layouts, else numba's (the default, C)."""
    kernel = _rust(node, input_layouts, ctx.options.linalg_parallel)
    if kernel is None:
        return default_layouts(node)
    return _rust_layouts(kernel, node)


def emit(
    op: Op,
    node: Apply,
    cg: Codegen,
    inputs: list[EmitterInput],
    outputs: list[EmitterOutput | None],
) -> None:
    """Generate the call of `node`'s existing implementation."""
    in_layouts = [a.layout if isinstance(a, Array) else None for a in inputs]
    options = cg.unit.options
    stats = cg.unit.stats
    # the outputs the signature lets go into an input the op destroys
    into_inputs = {
        k: output.destroyed_inputs
        for k, output in enumerate(outputs)
        if isinstance(output, TensorOutput) and output.destroyed_inputs
    }
    rust = _rust(node, in_layouts, options.linalg_parallel, into_inputs)
    if rust is not None:
        # (the kernel's arguments: the inputs with data)
        argument: dict[int, int] = {}
        for position, value in enumerate(inputs):
            if value is not None and not is_absent(node.inputs[position].type):
                argument[position] = len(argument)
        overwritten = sorted(
            {argument[i] for positions in into_inputs.values() for i in positions}
        )
        # (with the config that lets it overwrite them)
        kernel = Kernel.rust(
            rust, rust.config_for(overwritten) if overwritten else None
        )
        if overwritten:
            for k in into_inputs:
                outputs[k].overwrote = True  # type: ignore[union-attr]
        if stats is not None and stats.first(node, "kernel"):
            stats.n_rust_kernels += 1
    else:
        if not options.numba_fallback:
            raise _no_implementation(node)
        from pytensor.link.llvm.kernels.numba import numba_kernel

        t0 = time.perf_counter()
        cfunc = numba_kernel(node, None)
        if stats is not None:
            stats.numba_s += time.perf_counter() - t0
        kernel = Kernel.numba(cfunc, f"numba: {node.op}")
        # it overwrites the inputs its op destroys: copies of those it may not
        destroyed = {i for ins in node.op.destroy_map.values() for i in ins}
        for position in sorted(destroyed):
            original = inputs[position]
            if isinstance(original, Array) and not original.writable:
                mine = cg.temporary(original.scalar_type, original.shape)
                mine.copy_from(cg, original)
                inputs[position] = mine
        if stats is not None and stats.first(node, "kernel"):
            stats.n_numba += 1
            stats.numba.append(str(op))
    call_node_kernel(cg, kernel, node, inputs, outputs)


def _rust(
    node: Apply,
    in_layouts: Sequence[Layout | None],
    linalg_parallel: bool,
    into_inputs: Collection[int] = frozenset(),
) -> Any:
    """The node's Rust kernel (a `pytensor_llvm.runtime` kernel), made for its inputs'
    layouts, or None. The outputs `into_inputs` are passed in a slot, which the kernel
    fills with the input they may be written into or new memory."""
    return rust_kernel(
        node.op, node, in_layouts, linalg_parallel, frozenset(into_inputs)
    )


def _rust_layouts(kernel: Any, node: Apply) -> list[Layout | None]:
    """The layouts a Rust kernel chose for the outputs of `node` when it was made for
    its inputs' layouts."""
    layouts: list[Layout | None] = []
    for var, (_, spec) in zip(node.outputs, kernel.outputs(), strict=True):
        shape = tuple(None if s is None else int(s) for s in var.type.shape)
        layouts.append(Layout.from_spec(spec, shape))
    return layouts


def _no_implementation(node: Apply) -> NotImplementedError:
    """The error for a node nothing can run (no Rust kernel, the numba fallback off)."""
    if has_emitter(node.op) and not isinstance(node.op, FinalizedOpFromGraph):
        why = "its emitter doesn't handle this node (`llvm_supports`)"
    else:
        why = "it has no emitter"
    return NotImplementedError(
        f"No LLVM backend implementation for {node.op}: {why}, it has no Rust "
        "kernel, and the numba fallback is off"
    )


# (a FinalizedOpFromGraph is run as what it is, not as its graph)
llvm_layout.register(FinalizedOpFromGraph, layout)
llvm_emit.register(FinalizedOpFromGraph, emit)


__all__ = ["emit", "layout"]
