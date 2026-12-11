"""Calls from generated code to kernels, and the link table.

Rust and numba kernels have the kernel ABI. Generated code calls them all the same way
(`call_kernel`): it packs the arguments into `PtArray`s (with the number of axes and
the dtype of each), calls the kernel through its entry in the link table and reads back
what the kernel wrote. A node no emitter supports has a node function like any other,
whose body is the call (`call_node_kernel`, from the fallback emitter:
dispatch/fallback.py), so units, programs and generated loops can contain it.

Generated code of another module (a step's own module) is called directly instead,
with the parameters of its node function, by its symbol (`kernel.call_own_module`).

A Rust kernel is called by its symbol in the runtime (`ptl_kernel_<kernel>_<dtype>`),
with a config its module loads from the kernel's saved bytes when it is set up. A numba
kernel only exists in this process: its address and cfunc are entries of the link
table, which Python writes once the module is linked.
"""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from pytensor.link.llvm.codegen.types import (
    dtype_code,
    ir,
    kernel_params,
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
    """A kernel generated code can call through the kernel ABI: a Rust kernel of the
    runtime, called by its symbol, or a numba kernel, called at its address."""

    description: str = ""
    #: may it run work on the runtime's thread pool?
    uses_pool: bool = False
    #: of a numba kernel: its address, its config and what keeps both alive
    address: int = 0
    config: int = 0
    keepalive: object = None
    #: of a Rust kernel: the symbols of its entry and its loader, and the kernel saved
    #: for the loader (`RustKernel.serialized`)
    entry_symbol: str = ""
    load_symbol: str = ""
    saved: bytes = b""

    @classmethod
    def rust(cls, kernel: Any, writable: Sequence[int] = ()) -> Kernel:
        """A Rust kernel (a `pytensor_llvm.runtime` kernel), for calls that let it
        overwrite the inputs at `writable` (argument positions)."""
        return cls(
            repr(kernel),
            kernel.uses_pool,
            entry_symbol=kernel.entry_symbol,
            load_symbol=kernel.load_symbol,
            saved=bytes(kernel.serialized(list(writable))),
        )

    @classmethod
    def numba(cls, cfunc: Any, description: str) -> Kernel:
        """A numba kernel (`kernels.numba.numba_kernel`): the runtime's numba entry,
        with the cfunc as its config."""
        from pytensor.link.llvm.kernels.rust import runtime

        return cls(
            description,
            address=runtime().numba_entry(),
            config=cfunc.address,
            keepalive=cfunc,
        )


@dataclass
class LinkTable:
    """A module's link table: the pointers its code loads that aren't part of the IR,
    each a global of the module (`Builder.global_ptr`):

    * entries Python writes once the module is linked (`write`): the address and cfunc
      of each numba kernel it calls. They are exported, so that their addresses can be
      looked up;
    * the config of each Rust kernel it calls, which the module's setup function loads
      from the kernel's saved bytes when it is set up, and its release function frees
      (`finish`);
    * the address of the data of each external constant it reads (`external`), also
      written by Python. In an exported package the data is in the package instead,
      in a module of its own (`data_module`).

    Other array constants are constant globals instead (`array`), and calls into other
    modules calls by symbol."""

    #: (name, value) of the entries Python writes
    _written: list[tuple[str, int]] = field(default_factory=list)
    _keep: list[object] = field(default_factory=list)
    #: (loader, saved kernel) -> the entry of its config
    _rust: dict[tuple[str, bytes], ir.Value] = field(default_factory=dict)
    #: (itemsize, contents) -> the constant global of the arrays linked
    _arrays: dict[tuple[int, bytes], ir.Value] = field(default_factory=dict)
    _n: int = 0
    #: the module holding the data of the external constants the module reads, for an
    #: exported package (`CodegenOptions.embed_external_constants`); linked with the
    #: package's other modules. None if there are none.
    data_module: ir.Module | None = None

    def _entry(self, cg: Codegen, exported: bool) -> tuple[str, ir.Value]:
        name = f"link{self._n}"
        self._n += 1
        return name, cg.b.global_ptr(name, exported=exported)

    def _written_entry(self, cg: Codegen, value: int) -> ir.Value:
        name, entry = self._entry(cg, exported=True)
        self._written.append((name, value))
        return entry

    def kernel(
        self, cg: Codegen, kernel: Kernel
    ) -> tuple[ir.Value | ir.Function, ir.Value]:
        """What calls `kernel`: its function (a Rust kernel's symbol) or its address
        (loaded from the table), and its config, loaded from the table."""
        b = cg.b
        if kernel.entry_symbol:
            key = (kernel.load_symbol, kernel.saved)
            entry = self._rust.get(key)
            if entry is None:
                entry = self._rust[key] = self._entry(cg, exported=False)[1]
            function = cg.module.external(kernel.entry_symbol, kernel_params(), ir.i32)
            return function, b.load(ir.ptr, entry)
        self._keep.append(kernel.keepalive)
        address = self._written_entry(cg, kernel.address)
        config = self._written_entry(cg, kernel.config)
        return b.load(ir.ptr, address), b.load(ir.ptr, config)

    def array(self, cg: Codegen, array: np.ndarray) -> ir.Value:
        """A pointer to the contents of `array`, a C-contiguous array that code only
        reads, as a constant of the module. Equal contents share one (e.g. a matrix and
        its transpose, each packed in its own order)."""
        if not array.flags.c_contiguous:
            raise ValueError("LinkTable.array takes C-contiguous arrays")
        key = (array.dtype.itemsize, array.tobytes())
        value = self._arrays.get(key)
        if value is None:
            value = cg.b.const_bytes(key[1], align=max(array.dtype.itemsize, 16))
            self._arrays[key] = value
        return value

    def external(self, cg: Codegen, array: np.ndarray) -> ir.Value:
        """A pointer to the contents of `array`, the data of an external constant,
        which code only reads: its address, loaded from an entry Python writes. The
        array isn't copied; the module keeps it alive (`keepalive`).

        For an exported package (`CodegenOptions.embed_external_constants`), the data
        is a constant of `data_module` instead, and the code gets its address from a
        function of that module. The data doesn't go through the code's module, so
        that module's code stays the same; once the package's modules are linked, the
        call is just the address."""
        if not cg.unit.options.embed_external_constants:
            self._keep.append(array)
            return cg.b.load(ir.ptr, self._written_entry(cg, array.ctypes.data))
        if self.data_module is None:
            self.data_module = ir.Module("data", target=cg.module.target)
        name = f"data{self._n}"
        self._n += 1
        function = self.data_module.function(name, [], ir.ptr, exported=True)
        b = function.builder()
        # its memory as it is: the array is dense in its own order, which the code
        # reads it in
        order = sorted(range(array.ndim), key=lambda a: -array.strides[a])
        memory = array.transpose(order).tobytes()
        b.ret(b.const_bytes(memory, align=max(array.dtype.itemsize, 16)))
        address = cg.module.external(self.data_module.symbol(name), [], ir.ptr)
        result = cg.b.call(address, [])
        assert result is not None
        return result

    def finish(self, unit: KernelModule) -> None:
        """Before the module is compiled: its setup and release functions (`SETUP`,
        `RELEASE`) if it calls Rust kernels. Setup loads each kernel's config into its
        entry, and fails with the loader's message if one can't be loaded; release
        frees them."""
        if not self._rust:
            return
        module = unit.module
        size_t = module.target.size_t
        load_type = [ir.ptr, size_t, ir.ptr, size_t]
        setup = module.function(SETUP, [ir.ptr, size_t], ir.i32, exported=True)
        b = setup.builder()
        error, error_len = setup.params
        for (load_symbol, saved), entry in self._rust.items():
            load = module.external(load_symbol, load_type, ir.ptr)
            data = b.const_bytes(saved)
            length = b.const_int(size_t, len(saved))
            config = b.call(load, [data, length, error, error_len])
            assert config is not None
            b.store(config, entry)
            with b.if_(b.eq(config, b.null())):
                b.ret(1)
        b.ret(0)
        release = module.function(RELEASE, [], ir.void, exported=True)
        b = release.builder()
        free = module.external("ptl_kernel_free", [ir.ptr], ir.void)
        for entry in self._rust.values():
            b.call(free, [b.load(ir.ptr, entry)])
            b.store(b.null(), entry)
        b.ret()

    def write(self, compiled: ir.CompiledModule) -> None:
        """Write the entries Python writes, once the module is linked."""
        for name, value in self._written:
            ctypes.c_uint64.from_address(compiled.address(name)).value = value

    @property
    def keepalive(self) -> list[object]:
        """What the entries Python wrote point into."""
        return self._keep

    @property
    def has_setup(self) -> bool:
        """Does the module get setup and release functions (`finish`)? It does if it
        calls Rust kernels, whose configs they load and free."""
        return bool(self._rust)

    @property
    def written_by_python(self) -> bool:
        """Does Python write entries of the table once the module is linked, for the
        numba kernels it calls or the external constants it reads? Such a module can't
        be stored in the disk cache: another process would have to write them again."""
        return bool(self._written)


#: The module's setup and release functions (`LinkTable.finish`), which the package
#: runs when it is linked and before its code goes (`ir::module::SETUP`, `RELEASE`).
SETUP = "setup"
RELEASE = "release"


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
    #: an output whose memory the caller provides (`PT_PROVIDED`)
    provided: bool = False


def call_kernel(
    cg: Codegen,
    kernel: Kernel,
    inputs: Sequence[KernelInput],
    outputs: Sequence[OutputDestination | None],
) -> None:
    """Call `kernel` (through the module's link table, `LinkTable.kernel`)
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
                    provided=True,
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

    # As pointer-sized integers: the arrays hold pointers, which need their alignment.
    target = b.target
    size = target.ptarray_size
    words = size * 8 // target.pointer_bits
    args = b.alloca(ir.Type.array(target.size_t, words * max(len(args_of), 1)))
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
        # (`rt_alloc_result`); provided memory says so; inputs pass no flags
        slot_destination = argument.slot_destination
        if slot_destination is not None:
            flags = b.and_(slot_destination.slot.flags(b), runtime.PT_WANT_SCRATCH)
        else:
            flags = b.i32(runtime.PT_PROVIDED if argument.provided else 0)
        b.store(flags, ptarray_field(b, p, "flags"))
        ptrs.append(p)

    fn, config = cg.links.kernel(cg, kernel)
    if kernel.uses_pool:
        cg.unit.uses_pool = True
    mark = b.rt_scratch_mark(cg.ctx)
    counts = [b.i32(n_inputs), b.i32(len(args_of) - n_inputs)]
    call_args = [cg.ctx, args, *counts, config]
    if isinstance(fn, ir.Function):
        rc = b.call(fn, call_args)
    else:
        rc = b.call_ptr(fn, call_args, ir.i32)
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
    "RELEASE",
    "SETUP",
    "Kernel",
    "LinkTable",
    "call_kernel",
    "call_node_kernel",
]
