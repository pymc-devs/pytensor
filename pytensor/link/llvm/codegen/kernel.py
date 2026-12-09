"""The kernel ABI around a node's function (or a unit's): `int32 kernel(PtCtx*, PtArray*
args, int32 n_inputs, int32 n_outputs, const void* config)`, what Rust code, the
runtime and other generated code call."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pytensor.graph.basic import Apply
from pytensor.link.llvm.codegen.array import Array, Slot
from pytensor.link.llvm.codegen.context import Codegen
from pytensor.link.llvm.codegen.errors import ExceptionClasses
from pytensor.link.llvm.codegen.kernel_module import (
    KERNEL,
    NODE,
    CodegenOptions,
    KernelModule,
    link,
)
from pytensor.link.llvm.codegen.node import (
    NodeFunction,
    build_node_function,
    node_function,
)
from pytensor.link.llvm.codegen.types import (
    dtype_code,
    ir,
    ir_type,
    kernel_params,
    ptarray_field,
    runtime,
)
from pytensor.link.llvm.layout import Layout
from pytensor.link.llvm.planning.signature import Output, Passing, Signature
from pytensor.link.llvm.types import ScalarRepr, TensorRepr


if TYPE_CHECKING:
    from pytensor.link.llvm.planning.plan import Step
    from pytensor.link.llvm.planning.planner import Planner
    from pytensor.link.llvm.program import Stats


def build_kernel_wrapper(
    unit: KernelModule,
    node_function: NodeFunction,
    name: str = KERNEL,
) -> ir.Function:
    """`int32 name(PtCtx*, PtArray* args, int32 n_inputs, int32 n_outputs, const void*
    config)` around `node_function`: the kernel ABI.

    The generated code knows its arguments from the signature, and doesn't look at
    their number, or at the `ndim` and `dtype` of the `PtArray`s.

    With `check_layouts` in `unit`'s options it verifies what the caller promises and
    can be looked at: the number of arguments, their `ndim` and `dtype`, and that the
    arrays passed have the layouts the signature claims (for testing the planner and
    the layout inference; costs a few compares per call)."""
    signature = node_function.signature
    # (outputs without a value have no argument)
    present = [output for output in signature.outputs if not output.is_absent]
    if signature.has_scalars:
        raise ValueError(
            "functions with ScalarType inputs or outputs have no kernel ABI"
        )
    # (without scalars, every input argument is a tensor)
    input_tensors = [
        representation
        for representation in signature.inputs
        if isinstance(representation, TensorRepr)
    ]
    fn = unit.module.function(name, kernel_params(), ir.i32, exported=True)
    check_layouts = unit.options.check_layouts
    b = fn.builder()
    # (generated code has no config: what it links to is in its module)
    ctx, args, n_inputs, n_outputs, _ = fn.params
    ptarray_size = b.target.ptarray_size

    def arg(k: int) -> ir.Value:
        return b.gep_bytes(args, k * ptarray_size)

    def field(p: ir.Value, name: str) -> ir.Value:
        return b.load(ir.ptr, ptarray_field(b, p, name))

    def read(k: int, representation: TensorRepr) -> ir.Value:
        p = arg(k)
        data = field(p, "data")
        if representation.ndim == 0:
            return data
        shape_p, strides_p = field(p, "shape"), field(p, "strides")
        lengths = [
            b.load(ir.i64, b.gep(ir.i64, shape_p, a))
            for a in representation.dynamic_axes
        ]
        strides = [
            b.load(ir.i64, b.gep(ir.i64, strides_p, a))
            for a in representation.stride_axes
        ]
        return b.aggregate(
            ir_type(representation),
            [
                data,
                b.aggregate(ir.Type.array(ir.i64, len(lengths)), lengths),
                b.aggregate(ir.Type.array(ir.i64, len(strides)), strides),
            ],
        )

    if check_layouts:
        cg = Codegen(b, ctx, unit, name=name, origin="call")
        cg.check(
            b.and_(
                b.eq(n_inputs, b.i32(len(signature.inputs))),
                b.eq(n_outputs, b.i32(len(present))),
            ),
            f"argument check: the kernel takes {len(signature.inputs)} inputs and "
            f"{len(present)} outputs",
        )
        for k, representation in enumerate(
            [*input_tensors, *(output.tensor for output in present)]
        ):
            p = arg(k)
            ok = b.and_(
                b.eq(
                    b.load(ir.i32, ptarray_field(b, p, "ndim")),
                    b.i32(representation.ndim),
                ),
                b.eq(
                    b.load(ir.i32, ptarray_field(b, p, "dtype")),
                    b.i32(dtype_code(representation.scalar_type)),
                ),
            )
            cg.check(
                ok,
                f"argument check: argument {k} isn't a {representation.ndim}-d array of {representation.scalar_type}",
            )
        reprs = [
            *input_tensors,
            *(
                output.tensor
                for output in present
                if output.passing is Passing.CALLER_BUFFER
            ),
        ]
        positions = [
            *range(len(signature.inputs)),
            *(
                len(signature.inputs) + k
                for k, output in enumerate(present)
                if output.passing is Passing.CALLER_BUFFER
            ),
        ]
        for k, representation in zip(positions, reprs, strict=True):
            ndim = representation.ndim
            if ndim > 0 and len(representation.stride_axes) < ndim:
                _check_layout(cg, arg(k), representation, k)

    n_in = len(signature.inputs)
    call_args: list[ir.Value] = [ctx]
    call_args += [
        read(k, representation) for k, representation in enumerate(input_tensors)
    ]
    slots: list[tuple[int, Output, Slot]] = []
    for k, output in enumerate(present):
        if output.passing is Passing.CALLER_BUFFER:
            call_args.append(read(n_in + k, output.tensor))
        else:
            slot = Slot.alloca(b, output.tensor.ndim)
            if output.passing is Passing.CALLEE_SLOT:
                # the kind of memory the caller asks for (`rt_alloc_result`)
                p = ptarray_field(b, arg(n_in + k), "flags")
                asked = b.and_(b.load(ir.i32, p), runtime.PT_WANT_SCRATCH)
                b.store(asked, slot.field(b, Slot.FLAGS))
            call_args.append(slot.pointer)
            slots.append((k, output, slot))
    rc = b.call(node_function.function, call_args)
    # copy the slots back, also on failure (the caller frees what they hold)
    for k, output, slot in slots:
        p = arg(n_in + k)
        b.store(
            slot.data(b),
            ptarray_field(b, p, "data"),
        )
        shape_p, strides_p = field(p, "shape"), field(p, "strides")
        lp, sp = slot.field(b, Slot.LENGTHS), slot.field(b, Slot.STRIDES)
        for a in range(output.tensor.ndim):
            b.store(b.load(ir.i64, b.gep(ir.i64, lp, a)), b.gep(ir.i64, shape_p, a))
            b.store(b.load(ir.i64, b.gep(ir.i64, sp, a)), b.gep(ir.i64, strides_p, a))
        # the owner of the kernel ABI: the buffer the data is in. New memory has its
        # own (or none, for scratch). A view lies in the input's buffer and borrows its
        # owner. (With several inputs it may alias, a view's owner stays null: the
        # caller keeps all of them alive.)
        owner = slot.owner(b)
        alias_arguments = signature.alias_arguments(output)
        if len(alias_arguments) == 1:
            input_owner = field(arg(alias_arguments[0]), "owner")
            owner = b.select(slot.owns(b), owner, input_owner)
        b.store(owner, ptarray_field(b, p, "owner"))
        b.store(slot.flags(b), ptarray_field(b, p, "flags"))
    assert rc is not None  # (it returns an i32)
    b.ret(rc)
    return fn


def _check_layout(
    cg: Codegen, pointer: ir.Value, representation: TensorRepr, k: int
) -> None:
    """Fail unless the PtArray at `pointer` has layout `representation.layout`."""
    b = cg.b
    shape_pointer = b.load(ir.ptr, ptarray_field(b, pointer, "shape"))
    strides_pointer = b.load(ir.ptr, ptarray_field(b, pointer, "strides"))
    axes = range(representation.ndim)
    shape = [b.load(ir.i64, b.gep(ir.i64, shape_pointer, a)) for a in axes]
    strides = [b.load(ir.i64, b.gep(ir.i64, strides_pointer, a)) for a in axes]
    data = b.load(ir.ptr, ptarray_field(b, pointer, "data"))
    array = Array(
        representation.scalar_type, data, shape, strides, representation.layout
    )
    array.check_strides(cg, representation.layout, f"argument {k}")


@dataclass
class CompiledNode:
    """A node compiled as a kernel (`compile_node`)."""

    unit: KernelModule
    signature: Signature

    @property
    def compiled(self) -> ir.CompiledModule:
        assert self.unit.compiled is not None
        return self.unit.compiled

    @property
    def address(self) -> int:
        return self.unit.address


def build_own_module(
    step: Step,
    planner: Planner,
    options: CodegenOptions,
    exceptions: ExceptionClasses,
    stats: Stats | None = None,
    symbol_prefix: str | None = None,
) -> KernelModule:
    """Build the module of a step the planner compiles on its own (`Step.own_module`): its
    node function, from the step's signature, exported as `NODE` and wrapped as a
    kernel.

    The program builds these before its own function, which calls their node
    functions directly, with the parameters of the step's signature, and links them
    with it. The kernel is for callers outside generated code; a node function with
    ScalarType inputs or outputs has none (they don't cross the kernel ABI). For example, an Elemwise of the program without a Rust kernel becomes a
    module `node_Elemwise` specialized for its inputs' layouts. The exception classes
    of their error sites go into the program's `exceptions`, what their code
    generation counts into `stats`. `symbol_prefix`: what its symbols are named from,
    the hash of its key if the disk cache stores it (cache.py)."""
    if not step.own_module:
        raise TypeError(f"{step.description} isn't compiled on its own")
    node = step.node
    unit = KernelModule.new(
        f"node_{type(node.op).__name__}",
        planner,
        options,
        exceptions,
        stats,
        symbol_prefix,
    )
    function = node_function(unit, NODE, node, step.signature, exported=True)
    unit.signature = step.signature
    unit.description = step.description
    unit.module.label = "ptl:" + " ".join(step.description.split())[:160]
    scalars = any(isinstance(r, ScalarRepr) for r in step.signature.inputs) or any(
        isinstance(o.representation, ScalarRepr) for o in step.signature.outputs
    )
    if not scalars:
        build_kernel_wrapper(unit, function)
    return unit


def compile_node(
    node: Apply,
    *,
    fastmath: bool = True,
    opt_level: int = 3,
    provided: Sequence[Layout | None] | None = None,
) -> CompiledNode:
    """Compile one node as a kernel (for tests and one-node units).
    `provided`: layouts of the memory the caller will provide (default: as declared)."""
    from pytensor.link.llvm.planning.planner import Planner
    from pytensor.link.llvm.program import Options, Stats

    options = Options(fastmath=fastmath)
    unit = KernelModule.new(
        f"node_{type(node.op).__name__}", Planner(options, Stats()), options.codegen
    )
    node_function = build_node_function(unit, node, "node", provided=provided)
    build_kernel_wrapper(unit, node_function)
    link([unit], opt_level)
    return CompiledNode(unit, node_function.signature)


__all__ = [
    "CompiledNode",
    "build_kernel_wrapper",
    "build_own_module",
    "compile_node",
]
