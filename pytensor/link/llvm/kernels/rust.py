"""Precompiled Rust kernels: what generated code calls for nodes it doesn't generate.

`rust_kernel(op, node, in_layouts, linalg_parallel)` returns a
`pytensor_llvm.runtime.RustKernel` (function address + config) or None when the node has
no Rust kernel; `in_layouts` are the inputs' layouts (layout.py; None where
unknown). Each kernel is made for its inputs' layouts and the number of axes of its
outputs (`made_for`), and chooses the layouts of its outputs then
(`Kernel::output_layouts`, in Rust next to the kernel; the counterpart of
`llvm_layout` for generated code). Whether an output is provided or allocated is
decided here (`fresh_modes`): an output that may be written into an input the node
overwrites is passed in a slot, which the kernel fills with that input or new memory.
`rust_kernel_declarations` reads both back.
"""

from __future__ import annotations

from functools import singledispatch
from typing import Any

import numpy as np

from pytensor.link.llvm.codegen.call import Kernel
from pytensor.link.llvm.layout import Layout
from pytensor.link.llvm.planning.implementation import OutputDeclaration, RustKernel
from pytensor.link.llvm.registry import llvm_layout
from pytensor.tensor.math import Dot


def runtime():
    from pytensor_llvm import runtime

    return runtime


def made_for(node, in_layouts) -> tuple[list, list[int]]:
    """What every kernel is made for, its last two arguments: the layouts of the
    inputs (`Layout.to_spec`, None where unknown) and the number of axes of each
    output. It chooses the layouts of its outputs from them."""
    from pytensor.link.llvm.planning.signature import known_layouts

    ins = [
        None if layout is None else layout.to_spec()
        for layout in known_layouts(node, in_layouts)
    ]
    return ins, [var.type.ndim for var in node.outputs]


def fresh_modes(node, slots=frozenset()):
    """The mode of each output of `node`: provided for a static shape, else allocated
    by the kernel, and allocated for those in `slots` (they may be written into an
    input: the kernel takes the input or allocates)."""
    m = runtime().OutputMode
    return [
        m.Provided
        if k not in slots and all(s is not None for s in var.type.shape)
        else m.Allocated
        for k, var in enumerate(node.outputs)
    ]


@singledispatch
def rust_kernel(
    op, node, in_layouts=None, linalg_parallel=False, slots=frozenset()
) -> Any:
    """A Rust kernel for `node`, or None. It is made for the inputs' layouts, and
    chooses the layouts of its outputs then (`Kernel::output_layouts`, next to the
    kernel in Rust).

    `linalg_parallel`: may the linear algebra kernels (faer) use the thread pool? The
    linker's option of that name. `slots`: the outputs passed in a slot whatever their
    shape (`fresh_modes`)."""
    return None


def rust_implementation(
    node, in_layouts, linalg_parallel=False, writable=frozenset()
) -> RustKernel | None:
    """The node's Rust kernel as its implementation (made for `in_layouts`), or None if
    it has none. `writable`: the inputs the planner lets the node overwrite. An output
    its op may write into one of them (`node_outputs`) is passed in a slot, which the
    kernel fills with the input (it is called knowing that it may: `RustKernel.callee`)
    or new memory."""
    from pytensor.link.llvm.planning.signature import node_outputs

    def made(slots: frozenset[int]) -> RustKernel | None:
        k = rust_kernel(node.op, node, in_layouts, linalg_parallel, slots)
        if k is None:
            return None
        return RustKernel(
            Kernel(k.address, k.config, repr(k), k, uses_pool=k.uses_pool),
            rust_kernel_declarations(k, node),
        )

    implementation = made(frozenset())
    if implementation is None or not writable:
        return implementation
    outputs = node_outputs(node, in_layouts, writable, implementation)
    slots = frozenset(k for k, output in enumerate(outputs) if output.aliased_inputs)
    return made(slots) if slots else implementation


def rust_kernel_declarations(kernel, node) -> tuple[OutputDeclaration, ...]:
    """What `kernel` declares about the outputs of `node`: it chose their layouts when it
    was made for its inputs' layouts, and whether it writes them into memory the caller
    provides (else it allocates them)."""
    declarations = []
    for var, (mode, spec) in zip(node.outputs, kernel.outputs(), strict=True):
        shape = tuple(None if s is None else int(s) for s in var.type.shape)
        declarations.append(
            OutputDeclaration(Layout.from_spec(spec, shape), mode == "provided")
        )
    return tuple(declarations)


@rust_kernel.register(Dot)
def _(op, node, in_layouts=None, linalg_parallel=False, slots=frozenset()):
    """faer, for products its lengths make large (`dispatch.dot.faer_is_better`). The
    others are generated, and so are those only the run time knows are large: their
    code calls faer then. Either way the result has the layout generated code gives it
    (`dot_layout`)."""
    from pytensor.link.llvm.dispatch.dot import dot_layout, faer_decision

    a, b = node.inputs
    out = node.outputs[0]
    if not (1 <= a.type.ndim <= 2 and 1 <= b.type.ndim <= 2):
        return None
    if not (a.type.dtype == b.type.dtype == out.type.dtype in ("float64", "float32")):
        return None
    if not faer_decision(node):
        return None
    dt = np.dtype(out.type.dtype)
    layouts = [None, None] if in_layouts is None else list(in_layouts)
    return runtime().Dot(
        fresh_modes(node, slots)[0],
        dt,
        linalg_parallel,
        *made_for(node, in_layouts),
        dot_layout(node, layouts).to_spec(),
    )


def _linalg_dtype(node, int_outputs=()):
    """The inputs' dtype if they all have the same float dtype, and so do the outputs
    (except those at `int_outputs`, which are int32), else None."""
    dt = node.inputs[0].type.dtype
    if dt not in ("float64", "float32") or any(i.type.dtype != dt for i in node.inputs):
        return None
    for k, var in enumerate(node.outputs):
        if var.type.dtype != ("int32" if k in int_outputs else dt):
            return None
    return np.dtype(dt)


def _float_dtype(node):
    """The output's dtype if all inputs have it and it is a float, else None."""
    out = node.outputs[0]
    if out.type.dtype not in ("float64", "float32") or any(
        i.type.dtype != out.type.dtype for i in node.inputs
    ):
        return None
    return np.dtype(out.type.dtype)


def _register_more():
    from pytensor.tensor.linalg.decomposition.cholesky import Cholesky
    from pytensor.tensor.linalg.decomposition.eigen import Eigh, Eigvalsh
    from pytensor.tensor.linalg.decomposition.lu import (
        LU,
        LUFactor,
        PivotToPermutations,
    )
    from pytensor.tensor.linalg.decomposition.qr import QR
    from pytensor.tensor.linalg.decomposition.svd import SVD
    from pytensor.tensor.linalg.inverse import MatrixInverse, MatrixPinv
    from pytensor.tensor.linalg.solvers.general import Solve
    from pytensor.tensor.linalg.solvers.psd import CholeskySolve
    from pytensor.tensor.linalg.solvers.triangular import SolveTriangular
    from pytensor.tensor.linalg.summary import Det, SLogDet
    from pytensor.tensor.sort import SortOp

    @rust_kernel.register(SortOp)
    def _(op, node, in_layouts=None, linalg_parallel=False, slots=frozenset()):
        x = node.inputs[0]
        if x.type.ndim == 0 or x.type.dtype not in ("float64", "float32", "int64"):
            return None
        axis = int(op.axis) % x.type.ndim
        return runtime().Sort(
            fresh_modes(node, slots)[0],
            np.dtype(x.type.dtype),
            axis,
            op.kind in ("mergesort", "stable"),
            *made_for(node, in_layouts),
        )

    @rust_kernel.register(Cholesky)
    def _(op, node, in_layouts=None, linalg_parallel=False, slots=frozenset()):
        dt = _float_dtype(node)
        if dt is None or node.inputs[0].type.ndim != 2:
            return None
        return runtime().Cholesky(
            fresh_modes(node, slots)[0],
            dt,
            bool(op.lower),
            linalg_parallel,
            *made_for(node, in_layouts),
        )

    @rust_kernel.register(SolveTriangular)
    def _(op, node, in_layouts=None, linalg_parallel=False, slots=frozenset()):
        dt = _float_dtype(node)
        if (
            dt is None
            or node.inputs[0].type.ndim != 2
            or node.inputs[1].type.ndim not in (1, 2)
        ):
            return None
        return runtime().SolveTriangular(
            fresh_modes(node, slots)[0],
            dt,
            bool(op.lower),
            bool(op.unit_diagonal),
            linalg_parallel,
            *made_for(node, in_layouts),
        )

    @rust_kernel.register(Solve)
    def _(op, node, in_layouts=None, linalg_parallel=False, slots=frozenset()):
        # For real matrices, hermitian is symmetric.
        assume_a = {"gen": "gen", "sym": "sym", "her": "sym", "pos": "pos"}.get(
            op.assume_a
        )
        dt = _linalg_dtype(node)
        if dt is None or assume_a is None:
            return None
        return runtime().Solve(
            fresh_modes(node, slots)[0],
            dt,
            assume_a,
            bool(op.lower),
            linalg_parallel,
            *made_for(node, in_layouts),
        )

    @rust_kernel.register(CholeskySolve)
    def _(op, node, in_layouts=None, linalg_parallel=False, slots=frozenset()):
        dt = _linalg_dtype(node)
        if dt is None:
            return None
        return runtime().CholeskySolve(
            fresh_modes(node, slots)[0],
            dt,
            bool(op.lower),
            linalg_parallel,
            *made_for(node, in_layouts),
        )

    @rust_kernel.register(MatrixInverse)
    def _(op, node, in_layouts=None, linalg_parallel=False, slots=frozenset()):
        dt = _linalg_dtype(node)
        return (
            None
            if dt is None
            else runtime().MatrixInverse(
                fresh_modes(node, slots)[0],
                dt,
                linalg_parallel,
                *made_for(node, in_layouts),
            )
        )

    @rust_kernel.register(Det)
    def _(op, node, in_layouts=None, linalg_parallel=False, slots=frozenset()):
        dt = _linalg_dtype(node)
        return (
            None
            if dt is None
            else runtime().Det(
                fresh_modes(node, slots)[0],
                dt,
                linalg_parallel,
                *made_for(node, in_layouts),
            )
        )

    @rust_kernel.register(SLogDet)
    def _(op, node, in_layouts=None, linalg_parallel=False, slots=frozenset()):
        dt = _linalg_dtype(node)
        return (
            None
            if dt is None
            else runtime().SLogDet(
                fresh_modes(node, slots),
                dt,
                linalg_parallel,
                *made_for(node, in_layouts),
            )
        )

    @rust_kernel.register(LUFactor)
    def _(op, node, in_layouts=None, linalg_parallel=False, slots=frozenset()):
        dt = _linalg_dtype(node, int_outputs=(1,))
        return (
            None
            if dt is None
            else runtime().LUFactor(
                fresh_modes(node, slots),
                dt,
                linalg_parallel,
                *made_for(node, in_layouts),
            )
        )

    @rust_kernel.register(LU)
    def _(op, node, in_layouts=None, linalg_parallel=False, slots=frozenset()):
        if op.permute_l:
            form, ints = "permute_l", ()
        elif op.p_indices:
            form, ints = "indices", (0,)
        else:
            form, ints = "matrix", ()
        dt = _linalg_dtype(node, int_outputs=ints)
        return (
            None
            if dt is None
            else runtime().LU(
                fresh_modes(node, slots),
                dt,
                form,
                linalg_parallel,
                *made_for(node, in_layouts),
            )
        )

    @rust_kernel.register(PivotToPermutations)
    def _(op, node, in_layouts=None, linalg_parallel=False, slots=frozenset()):
        dt = node.inputs[0].type.dtype
        if dt not in ("int32", "int64") or node.outputs[0].type.dtype != "int64":
            return None
        return runtime().PivotToPermutations(
            fresh_modes(node, slots)[0],
            np.dtype(dt),
            bool(op.inverse),
            *made_for(node, in_layouts),
        )

    @rust_kernel.register(Eigh)
    @rust_kernel.register(Eigvalsh)
    def _(op, node, in_layouts=None, linalg_parallel=False, slots=frozenset()):
        dt = _linalg_dtype(node)
        if dt is None or len(node.inputs) != 1:
            return None  # the generalized problem (b): numba
        return runtime().Eigh(
            fresh_modes(node, slots),
            dt,
            bool(op.lower),
            isinstance(op, Eigh),
            linalg_parallel,
            *made_for(node, in_layouts),
        )

    @rust_kernel.register(SVD)
    def _(op, node, in_layouts=None, linalg_parallel=False, slots=frozenset()):
        dt = _linalg_dtype(node)
        if dt is None:
            return None
        return runtime().SVD(
            fresh_modes(node, slots),
            dt,
            bool(op.full_matrices),
            bool(op.compute_uv),
            linalg_parallel,
            *made_for(node, in_layouts),
        )

    @rust_kernel.register(QR)
    def _(op, node, in_layouts=None, linalg_parallel=False, slots=frozenset()):
        dt = _linalg_dtype(node)
        if dt is None or op.pivoting or op.mode not in ("full", "economic", "r"):
            return None
        return runtime().QR(
            fresh_modes(node, slots),
            dt,
            op.mode,
            linalg_parallel,
            *made_for(node, in_layouts),
        )

    @rust_kernel.register(MatrixPinv)
    def _(op, node, in_layouts=None, linalg_parallel=False, slots=frozenset()):
        dt = _linalg_dtype(node)
        if dt is None:
            return None
        return runtime().MatrixPinv(
            fresh_modes(node, slots)[0],
            dt,
            bool(op.hermitian),
            linalg_parallel,
            *made_for(node, in_layouts),
        )


_register_more()


def _declare_layouts():
    """The layouts of the outputs of an op with a Rust kernel are the kernel's choice:
    `llvm_layout` says what the kernel chooses for the inputs' layouts, so that the
    planner binds the outputs to them. (Where no kernel applies, e.g. for another
    dtype, the default: what a numba kernel then allocates.)"""

    def declared(op, node, input_layouts):
        kernel = rust_kernel(op, node, input_layouts)
        if kernel is None:
            return [None] * len(node.outputs)
        return [
            Layout.from_spec(spec, var.type.shape)
            for var, (_, spec) in zip(node.outputs, kernel.outputs(), strict=True)
        ]

    for cls in rust_kernel.registry:
        # Dot declares its own (dispatch/dot.py): generated code computes the
        # products faer doesn't, in the same layout
        if cls is not object and cls is not Dot:
            llvm_layout.register(cls, declared)


_declare_layouts()
