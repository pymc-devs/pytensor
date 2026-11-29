"""How a node runs: its emitter, or, where it has none that supports the node, an
implementation that already exists, called through the kernel ABI.

`implementation_of` is the one place this is decided, for every node of every graph:

* generated code, if the op's emitter supports the node (`can_generate`);
* else the op's Rust kernel, made for the inputs' layouts (it chooses its outputs');
* else the op's numba implementation (the numba fallback), which allocates its
  outputs C-contiguous.

A kernel is called like generated code calls one (`call_kernel`): the kernel ABI is only
how generated code calls an implementation that exists already. An emitter can do the
same for some of its nodes (Dot calls faer for large products).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pytensor.link.llvm.codegen.call import Kernel
from pytensor.link.llvm.kernels.rust import runtime, rust_implementation
from pytensor.link.llvm.planning.implementation import (
    GENERATED,
    Implementation,
    NumbaKernel,
    OutputDeclaration,
)
from pytensor.link.llvm.registry import can_generate, has_emitter


if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from pytensor.graph.basic import Apply
    from pytensor.link.llvm.layout import Layout
    from pytensor.link.llvm.program import Options, Stats


def implementation_of(
    node: Apply,
    in_layouts: Sequence[Layout | None],
    writable: Collection[int],
    options: Options,
    stats: Stats,
) -> Implementation:
    """How `node` runs, for its inputs' layouts (see the module). `writable`: the inputs
    it may overwrite (a Rust kernel is made knowing them)."""
    if can_generate(node):
        return GENERATED
    rust = rust_implementation(
        node, in_layouts, options.linalg_parallel, frozenset(writable)
    )
    if rust is not None:
        stats.n_rust_kernels += 1
        return rust
    if not options.numba_fallback:
        raise _no_implementation(node)
    return _numba(node, stats)


def _numba(node: Apply, stats: Stats) -> NumbaKernel:
    """The node's numba implementation as a kernel. It allocates its outputs,
    C-contiguous, and overwrites the inputs its op destroys (copies of those it may
    not)."""
    from pytensor.link.llvm.kernels.numba import numba_kernel

    kernel = numba_kernel(node, None)
    stats.n_numba += 1
    stats.numba.append(str(node.op))
    destroyed = node.op.destroy_map
    return NumbaKernel(
        Kernel(runtime().numba_entry(), kernel.address, f"numba: {node.op}", kernel),
        tuple(OutputDeclaration(None, False) for _ in node.outputs),
        destroys=frozenset(i for ins in destroyed.values() for i in ins),
    )


def _no_implementation(node: Apply) -> NotImplementedError:
    """The error for a node nothing can run (no Rust kernel, the numba fallback off)."""
    if has_emitter(node.op):
        why = "its emitter doesn't handle this node (`llvm_supports`)"
    else:
        why = "it has no emitter"
    return NotImplementedError(
        f"No LLVM backend implementation for {node.op}: {why}, it has no Rust "
        "kernel, and the numba fallback is off"
    )


__all__ = ["implementation_of"]
