"""Running a node no emitter supports: generated code calls an implementation that
exists already, through the kernel ABI (`call_kernel`), as `GraphFunction` runs a graph.

That is the node's Rust kernel (kernels/rust.py), made for its inputs' layouts (it
chooses its outputs'), else its numba implementation (kernels/numba.py), which
allocates its outputs C-contiguous and overwrites the inputs its op destroys (it gets
copies of those it may not). `declare` says what the call declares, for planning;
`emit` generates it. An emitter can call an existing implementation the same way for
some of its nodes (Dot calls faer for large products).
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from pytensor.link.llvm.codegen.array import Array
from pytensor.link.llvm.codegen.call import Kernel, KernelInput, call_kernel
from pytensor.link.llvm.kernels.rust import runtime, rust_kernel
from pytensor.link.llvm.layout import Layout
from pytensor.link.llvm.registry import Declaration, OutputDeclaration, has_emitter
from pytensor.link.llvm.types import TensorRepr, element_type, is_absent


if TYPE_CHECKING:
    from pytensor.graph.basic import Apply
    from pytensor.link.llvm.codegen.context import Codegen
    from pytensor.link.llvm.codegen.destination import OutputDestination
    from pytensor.link.llvm.codegen.interface import EmitterInput
    from pytensor.link.llvm.planning.signature import Signature


def declare(
    node: Apply,
    in_layouts: Sequence[Layout | None],
    writable: Collection[int],
    planner: Any,
) -> Declaration:
    """What calling `node`'s existing implementation declares (`planner`: the
    `Planner`, which counts them; None outside planning)."""
    parallel = planner is not None and planner.opts.linalg_parallel
    kernel = _rust(node, in_layouts, writable, parallel)
    if kernel is not None:
        if planner is not None:
            planner.stats.n_rust_kernels += 1
        return Declaration(_rust_outputs(kernel, node), repr(kernel), "rust")
    if planner is not None:
        if not planner.opts.numba_fallback:
            raise _no_implementation(node)
        planner.stats.n_numba += 1
        planner.stats.numba.append(str(node.op))
    outputs = tuple(
        OutputDeclaration(None, allocates=True, overwrites=False) for _ in node.outputs
    )
    return Declaration(outputs, f"numba: {node.op}", "numba")


def emit(
    cg: Codegen,
    node: Apply,
    signature: Signature,
    inputs: list[EmitterInput],
    outputs: Sequence[OutputDestination | None],
) -> None:
    """Generate the call of `node`'s existing implementation, as `declare` declared
    it for the signature's input layouts and writable inputs."""
    arguments = signature.argument_of_input
    in_layouts: list[Layout | None] = []
    for position in range(len(node.inputs)):
        argument = position if arguments is None else arguments[position]
        representation = None if argument is None else signature.inputs[argument]
        in_layouts.append(
            representation.layout if isinstance(representation, TensorRepr) else None
        )
    rust = _rust(node, in_layouts, signature.writable, cg.unit.options.linalg_parallel)
    if rust is not None:
        kernel = Kernel(
            rust.address, rust.config, repr(rust), rust, uses_pool=rust.uses_pool
        )
        # (with the config that lets it overwrite the inputs its outputs may alias)
        overwritten = sorted(
            {
                a
                for output in signature.outputs
                for a in signature.alias_arguments(output)
            }
        )
        if overwritten:
            kernel = replace(kernel, config=rust.config_for(overwritten))
    else:
        from pytensor.link.llvm.kernels.numba import numba_kernel

        made = numba_kernel(node, None)
        kernel = Kernel(
            runtime().numba_entry(), made.address, f"numba: {node.op}", made
        )
        # it overwrites the inputs its op destroys: copies of those it may not
        destroyed = {i for ins in node.op.destroy_map.values() for i in ins}
        for position in sorted(destroyed - signature.writable):
            original = inputs[position]
            if isinstance(original, Array):
                mine = cg.temporary(original.scalar_type, original.shape)
                mine.copy_from(cg, original)
                inputs[position] = mine
    values: list[KernelInput] = []
    for position, (value, var) in enumerate(zip(inputs, node.inputs, strict=True)):
        if arguments is not None and arguments[position] is None:
            continue  # folded into the code, or without data
        values.append((value, None if is_absent(var.type) else element_type(var.type)))
    call_kernel(cg, kernel, values, outputs)


def _rust(
    node: Apply,
    in_layouts: Sequence[Layout | None],
    writable: Collection[int],
    linalg_parallel: bool,
) -> Any:
    """The node's Rust kernel (a `pytensor_llvm.runtime` kernel), made for its inputs'
    layouts, or None. An output it may write into a `writable` input is passed in a
    slot, which the kernel fills with that input (it is called knowing that it may) or
    new memory."""
    from pytensor.link.llvm.planning.signature import destroyed_inputs, known_layouts

    kernel = rust_kernel(node.op, node, in_layouts, linalg_parallel, frozenset())
    if kernel is None or not writable:
        return kernel
    layouts = known_layouts(node, in_layouts)
    slots = set()
    for k, declaration in enumerate(_rust_outputs(kernel, node)):
        var = node.outputs[k]
        for i in destroyed_inputs(node, k):
            given = layouts[i]
            if (
                i in writable
                and given is not None
                and declaration.layout is not None
                and given.implies(
                    declaration.layout, var.type.shape, var.type.numpy_dtype.itemsize
                )
            ):
                slots.add(k)
    if not slots:
        return kernel
    return rust_kernel(node.op, node, in_layouts, linalg_parallel, frozenset(slots))


def _rust_outputs(kernel: Any, node: Apply) -> tuple[OutputDeclaration, ...]:
    """What a Rust kernel declares about the outputs of `node`: it chose their layouts
    when it was made for its inputs' layouts, and whether it writes them into memory the
    caller provides (else it allocates them)."""
    declarations = []
    for var, (mode, spec) in zip(node.outputs, kernel.outputs(), strict=True):
        shape = tuple(None if s is None else int(s) for s in var.type.shape)
        declarations.append(
            OutputDeclaration(Layout.from_spec(spec, shape), mode != "provided")
        )
    return tuple(declarations)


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


__all__ = ["declare", "emit"]
