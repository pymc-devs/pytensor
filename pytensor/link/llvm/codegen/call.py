"""Calls from generated code to kernels, and the link table.

Rust and numba kernels have the kernel ABI. Generated code calls them all the same way
(`call_kernel`): it packs the arguments into `PtArray`s (with the number of axes and
the dtype of each), calls the kernel through its entry in the link table and reads back
what the kernel wrote. A node no emitter supports has a node function like any other,
whose body is the call (`call_node_kernel`, from the fallback emitter:
dispatch/fallback.py), so units, programs and generated loops can contain it.

Generated code of another module (a step's own module) is called directly instead,
with the parameters of its node function (`LinkTable.link_function`).

The addresses (of a kernel or function, and of its config) aren't part of the IR: they
are entries of the calling code's link table, which is its config.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from pytensor.link.llvm.codegen.types import (
    dtype_code,
    ir,
    memory_type,
    ptarray_field,
    runtime,
)
from pytensor.scalar.basic import ScalarType


if TYPE_CHECKING:
    from pytensor.graph.basic import Apply
    from pytensor.link.llvm.codegen.array import Array
    from pytensor.link.llvm.codegen.context import Codegen
    from pytensor.link.llvm.codegen.destination import (
        OutputDestination,
        ScalarDestination,
        SlotDestination,
    )
    from pytensor.link.llvm.codegen.interface import EmitterInput, EmitterOutput
    from pytensor.link.llvm.codegen.kernel_module import KernelModule


#: An input of a kernel call: the value (None for one without data) and its type.
type KernelInput = tuple[Array | ir.Value | None, ScalarType | None]


@dataclass(frozen=True)
class Kernel:
    """A kernel generated code can call through the kernel ABI, available now: a Rust
    kernel or a numba kernel."""

    address: int
    #: the kernel's config (`const void* config` of the kernel ABI)
    config: int
    description: str = ""
    keepalive: object = None
    #: may it run work on the runtime's thread pool?
    uses_pool: bool = False

    @classmethod
    def rust(cls, kernel: Any, config: int | None = None) -> Kernel:
        """A Rust kernel (a `pytensor_llvm.runtime` kernel), with its config or
        `config` (one of its `config_for`)."""
        return cls(
            kernel.address,
            kernel.config if config is None else config,
            repr(kernel),
            kernel,
            uses_pool=kernel.uses_pool,
        )

    @classmethod
    def numba(cls, cfunc: Any, description: str) -> Kernel:
        """A numba kernel (`kernels.numba.numba_kernel`): the runtime's numba entry,
        with the cfunc as its config."""
        from pytensor.link.llvm.kernels.rust import runtime

        return cls(runtime().numba_entry(), cfunc.address, description, cfunc)


@dataclass
class LinkTable:
    """The config of a generated kernel: pointer-sized entries holding the kernels it
    calls (address, then their config: two entries) and the contents of its array
    constants (one entry). The IR only refers to entry positions.

    It is filled while code is generated, then fixed when its module is linked
    (`kernel_module.link`): its address is known from then on, and the entries of
    modules it calls are written then."""

    entries: list[int] = field(default_factory=list)
    _keep: list[object] = field(default_factory=list)
    _table: np.ndarray | None = None
    #: (entry, module, function) of the module functions linked, whose entries `link`
    #: writes
    _modules: list[tuple[int, KernelModule, str]] = field(default_factory=list)
    #: (itemsize, contents) -> entry of the arrays linked (equal ones share one)
    _arrays: dict[tuple[int, bytes], int] = field(default_factory=dict)

    def link_kernel(self, callee: Kernel) -> int:
        """The entry of `callee`'s address (its config is in the next entry)."""
        self._check_open()
        k = len(self.entries)
        self.entries += [callee.address, callee.config]
        self._keep.append(callee)
        return k

    def link_function(self, module: KernelModule, symbol: str) -> int:
        """The entry of the address of `module`'s exported function `symbol` (the
        module's config is in the next entry), written when the modules are linked.
        For calls into generated code of another module, such as its node function
        (`NODE`), with that function's own parameters."""
        self._check_open()
        k = len(self.entries)
        self.entries += [0, 0]
        self._modules.append((k, module, symbol))
        self._keep.append(module)
        return k

    def link_array(self, array: np.ndarray, share: bool = True) -> int:
        """The entry holding the address of the contents of `array`, a C-contiguous
        buffer (kept alive with the table). With `share`, equal buffers (read only)
        share an entry (e.g. a matrix and its transpose, each packed in its own order)."""
        self._check_open()
        if not array.flags.c_contiguous:
            raise ValueError("link_array takes C-contiguous arrays")
        key = (array.dtype.itemsize, array.tobytes()) if share else None
        if key is not None and key in self._arrays:
            return self._arrays[key]
        self.entries.append(array.ctypes.data)
        self._keep.append(array)
        if key is not None:
            self._arrays[key] = len(self.entries) - 1
        return len(self.entries) - 1

    def fix(self) -> None:
        """Fix the table (`link`): no entries can be added, its address is final."""
        if self._table is None:
            self._table = np.array(self.entries or [0], dtype=np.uint64)

    def write_module_entries(self) -> None:
        """Write the address and config of every module function linked (once all
        modules are fixed and compiled: `link`)."""
        table = self._fixed()
        for k, module, symbol in self._modules:
            entries = [module.address_of(symbol), module.config]
            table[k : k + 2] = entries
            self.entries[k : k + 2] = entries

    @property
    def address(self) -> int:
        """The table's address: the config of the kernel it belongs to."""
        return int(self._fixed().ctypes.data)

    @property
    def keepalive(self) -> tuple[np.ndarray, list[object]]:
        return (self._fixed(), self._keep)

    def _fixed(self) -> np.ndarray:
        if self._table is None:
            raise ValueError("the link table isn't fixed yet (its module isn't linked)")
        return self._table

    def _check_open(self) -> None:
        if self._table is not None:
            raise ValueError("the link table is fixed: its module is linked")


def linked(cg: Codegen, index: int) -> ir.Value:
    """The pointer in entry `index` of the link table."""
    b = cg.b
    return b.load(ir.ptr, b.gep_bytes(cg.config, 8 * index))


class _Argument(NamedTuple):
    """One `PtArray` of a kernel call: what goes into its fields, and the slot to copy
    an output back into, or the ScalarType output to load it into (None for inputs and
    provided memory)."""

    data: ir.Value
    shape: ir.Value
    strides: ir.Value
    ndim: int
    scalar_type: ScalarType
    slot_destination: SlotDestination | None = None
    scalar_destination: ScalarDestination | None = None


def call_kernel(
    cg: Codegen,
    kernel: Kernel,
    inputs: Sequence[KernelInput],
    outputs: Sequence[OutputDestination | None],
) -> None:
    """Call `kernel` (linked into the module's link table, `LinkTable.link_kernel`)
    with `inputs` ((Array, scalar value or None for absent ones, `ScalarType`) pairs) and
    `outputs` (`ProvidedDestination`, `SlotDestination`, `ScalarDestination`, or None).
    A ScalarType output is a 0-d array the kernel allocates (as numba kernels do): its
    value is loaded into the destination, and the array freed.

    Allocated and view outputs land in their output slots, owner and flags included,
    also when the call fails (the caller frees them); a failure returns its code (the
    kernel set the message). The kernel's scratch is released after the call."""
    from pytensor.link.llvm.codegen.array import Array, Slot, release
    from pytensor.link.llvm.codegen.destination import (
        ProvidedDestination,
        ScalarDestination,
        SlotDestination,
    )
    from pytensor.link.llvm.codegen.num import load, store

    b = cg.b
    i64 = ir.i64
    args_of: list[_Argument] = []
    n_inputs = 0

    def storage(values: Sequence[ir.Value], read_only: bool = False) -> ir.Value:
        """Memory holding `values` (a shape or strides). Constant ones that the kernel
        only reads are a constant table of the module: storing them one by one in
        every call is most of the code of a call with many arguments."""
        constants = [v.const_int for v in values]
        if (
            read_only
            and values
            and all(
                # exact through `const_array`, which takes floats
                c is not None and abs(c) < 2**53
                for c in constants
            )
        ):
            return cg.unit.int_table(b, constants)  # type: ignore[arg-type]
        p = b.alloca(ir.Type.array(i64, max(len(values), 1)))
        for k, v in enumerate(values):
            b.store(v, b.gep(i64, p, k))
        return p

    for a, scalar_type in inputs:
        if a is None or scalar_type is None:
            continue
        n_inputs += 1
        if isinstance(a, Array):
            args_of.append(
                _Argument(
                    a.data,
                    storage(a.shape, read_only=True),
                    storage(a.strides, read_only=True),
                    len(a.shape),
                    scalar_type,
                )
            )
        else:  # a scalar: a 0-d array
            p = b.alloca(memory_type(scalar_type))
            store(b, scalar_type, a, p)
            args_of.append(_Argument(p, storage([]), storage([]), 0, scalar_type))
    for destination in outputs:
        if destination is None:
            continue
        if isinstance(destination, ProvidedDestination):
            array = destination.array
            args_of.append(
                _Argument(
                    array.data,
                    storage(array.shape, read_only=True),
                    storage(array.strides, read_only=True),
                    len(array.shape),
                    array.scalar_type,
                )
            )
        elif isinstance(destination, SlotDestination):
            args_of.append(
                _Argument(
                    b.null(),
                    destination.slot.field(b, Slot.LENGTHS),
                    destination.slot.field(b, Slot.STRIDES),
                    destination.ndim,
                    destination.scalar_type,
                    destination,
                )
            )
        elif isinstance(destination, ScalarDestination):
            args_of.append(
                _Argument(
                    b.null(),
                    storage([]),
                    storage([]),
                    0,
                    destination.scalar_type,
                    scalar_destination=destination,
                )
            )
        else:
            raise NotImplementedError(
                f"{kernel.description}: a {type(destination).__name__} output"
            )

    # (as i64s: the arrays hold pointers, so they are 8-byte aligned)
    size = runtime.PTARRAY_SIZE
    args = b.alloca(ir.Type.array(i64, size // 8 * max(len(args_of), 1)))
    ptrs: list[ir.Value] = []
    for k, argument in enumerate(args_of):
        data, shape, strides, nd, scalar_type, *_ = argument
        p = b.gep_bytes(args, k * size)
        b.store(data, ptarray_field(b, p, "data"))
        b.store(shape, ptarray_field(b, p, "shape"))
        b.store(strides, ptarray_field(b, p, "strides"))
        b.store(b.null(), ptarray_field(b, p, "owner"))
        b.store(b.i32(nd), ptarray_field(b, p, "ndim"))
        b.store(b.i32(dtype_code(scalar_type)), ptarray_field(b, p, "dtype"))
        # an output the kernel allocates gets the kind of memory its slot asks for
        # (`rt_alloc_result`); inputs pass no flags
        slot_destination = argument.slot_destination
        flags = (
            b.i32(0)
            if slot_destination is None
            else b.and_(slot_destination.slot.flags(b), runtime.PT_WANT_SCRATCH)
        )
        b.store(flags, ptarray_field(b, p, "flags"))
        ptrs.append(p)

    index = cg.links.link_kernel(kernel)
    if kernel.uses_pool:
        cg.unit.uses_pool = True
    fn = linked(cg, index)
    config = linked(cg, index + 1)
    mark = b.rt_scratch_mark(cg.ctx)
    counts = [b.i32(n_inputs), b.i32(len(args_of) - n_inputs)]
    rc = b.call_ptr(fn, [cg.ctx, args, *counts, config], ir.i32)
    assert rc is not None  # (it returns an i32)
    b.rt_scratch_release(cg.ctx, mark)

    # (destination, data, owner, flags) of the ScalarType outputs
    scalars = []
    for p, argument in zip(ptrs, args_of, strict=True):
        data = b.load(ir.ptr, ptarray_field(b, p, "data"))
        owner = b.load(ir.ptr, ptarray_field(b, p, "owner"))
        flags = b.load(ir.i32, ptarray_field(b, p, "flags"))
        if argument.scalar_destination is not None:
            scalars.append((argument.scalar_destination, data, owner, flags))
        destination = argument.slot_destination
        if destination is None:
            continue
        slot = destination.slot
        b.store(data, slot.field(b, Slot.DATA))
        b.store(owner, slot.field(b, Slot.OWNER))
        b.store(flags, slot.field(b, Slot.FLAGS))
        destination.done = True
    with b.if_(b.ne(rc, 0)):
        for _, data, owner, flags in scalars:
            release(b, cg.ctx, data, owner, flags)
        b.ret(rc)
    for destination, data, owner, flags in scalars:
        destination.set(load(b, destination.scalar_type, data))
        release(b, cg.ctx, data, owner, flags)


def call_node_kernel(
    cg: Codegen,
    kernel: Kernel,
    node: Apply,
    inputs: Sequence[EmitterInput],
    outputs: Sequence[EmitterOutput | None],
) -> None:
    """Call `kernel` as the code of `node`, from its emitter: with the node's inputs
    that have data, in order, and its outputs' destinations (`call_kernel`)."""
    from pytensor.link.llvm.types import element_type, is_absent

    values: list[KernelInput] = [
        (value, element_type(var.type))
        for value, var in zip(inputs, node.inputs, strict=True)
        if value is not None and not is_absent(var.type)
    ]
    call_kernel(
        cg, kernel, values, [None if o is None else o.destination for o in outputs]
    )


__all__ = [
    "Kernel",
    "LinkTable",
    "call_kernel",
    "call_node_kernel",
]
