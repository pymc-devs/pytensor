"""Types of `pytensor_llvm.ir`, the IR builder (generated from the extension's signatures)."""

import builtins
from collections.abc import Callable, Sequence
from enum import Enum
from typing import Any

import numpy as np

#: an operand: a value, or a Python literal that takes the type the operation needs
type Operand = "Value | bool | int | float"

class ICmp(Enum):
    EQ = ...
    NE = ...
    SGE = ...
    SGT = ...
    SLE = ...
    SLT = ...
    UGE = ...
    UGT = ...
    ULE = ...
    ULT = ...

class FCmp(Enum):
    OEQ = ...
    OGE = ...
    OGT = ...
    OLE = ...
    OLT = ...
    ONE = ...
    ORD = ...
    UEQ = ...
    UGE = ...
    UGT = ...
    ULE = ...
    ULT = ...
    UNE = ...
    UNO = ...

class Inline(Enum):
    Always = ...
    Default = ...
    Never = ...

class Intrinsic(Enum):
    Ceil = ...
    Copysign = ...
    Fabs = ...
    Floor = ...
    Fma = ...
    FmulAdd = ...
    Maximum = ...
    Minimum = ...
    Round = ...
    RoundEven = ...
    Sqrt = ...
    Trunc = ...

class Libm(Enum):
    Acos = ...
    Acosh = ...
    Asin = ...
    Asinh = ...
    Atan = ...
    Atan2 = ...
    Atanh = ...
    Cos = ...
    Cosh = ...
    Erf = ...
    Erfc = ...
    Exp = ...
    Exp2 = ...
    Expm1 = ...
    Log = ...
    Log10 = ...
    Log1p = ...
    Log2 = ...
    Pow = ...
    Sin = ...
    Sinh = ...
    Tan = ...
    Tanh = ...

class Rng(Enum):
    Beta = ...
    Binomial = ...
    FillNormal = ...
    FillUniform = ...
    Gamma = ...
    Normal = ...
    Poisson = ...
    U64 = ...
    Uniform = ...

class RustMath(Enum):
    Gamma = ...
    GammaLn = ...
    Psi = ...

class Type:
    """An LLVM type: `ir.i64`, `ir.ptr`, `ir.Type.array(ir.i64, 3)`, ..."""

    @property
    def bits(self) -> int | None: ...
    @property
    def fields(self) -> list[Type] | None: ...
    @property
    def is_float(self) -> bool: ...
    @property
    def is_int(self) -> bool: ...
    @property
    def lanes(self) -> builtins.int | None:
        """The number of elements of a vector type."""
    @property
    def element(self) -> Type:
        """The element type of a vector type; other types are their own."""
    @staticmethod
    def int(bits: int) -> Type: ...
    @staticmethod
    def vector(elem: Type, n: builtins.int) -> Type:
        """`<n x elem>`: `ir.Type.vector(ir.f64, 4)` is one AVX register."""
    @staticmethod
    def array(elem: Type, n: builtins.int) -> Type: ...
    @staticmethod
    def struct_(fields: Sequence[Type]) -> Type: ...

void: Type
i1: Type
i8: Type
i16: Type
i32: Type
i64: Type
f32: Type
f64: Type
ptr: Type

class Value:
    """A value of a module: an instruction's result, a parameter or a constant."""

    @property
    def type(self) -> Type: ...
    @property
    def const_int(self) -> int | None:
        """The value if this is an integer constant (booleans: 0 or 1)."""
    @property
    def const_float(self) -> float | None:
        """The value if this is a float constant."""
    def named(self, name: str) -> Value:
        """Name the value in the IR text (`%name` instead of `%7`). Returns the value."""

class Function:
    @property
    def name(self) -> str: ...
    @property
    def params(self) -> list[Value]: ...
    @property
    def ret(self) -> Type: ...
    def builder(self) -> Builder:
        """A builder for the body. A function has one."""

class CompiledModule:
    def address(self, name: str) -> int: ...
    @property
    def ir(self) -> str:
        """The module's LLVM IR as compiled, before optimization."""
    @property
    def symbols(self) -> list[tuple[str, str]]:
        """(name, symbol) of its exported functions and globals, a function first: what
        an `ObjectFile` of it needs."""
    def take_object(self) -> bytes | None:
        """The object file generated for it, once: None if it wasn't kept
        (`compile_many(..., keep_objects=True)`), was taken already, or the module came
        from an object file."""
    def optimized_ir(self, opt_level: int | None = None, remarks: bool = False) -> str:
        """The IR after optimization (by default at the level the module was compiled
        with), computed on demand from `ir`. `remarks`: start with LLVM's optimization
        remarks, as comments."""
    @property
    def compile_s(self) -> float: ...
    @property
    def total_s(self) -> float: ...

class Target:
    """What code is generated for: triple, CPU, features, and what the IR depends on
    (pointer width, SIMD registers, libmvec variants). Equal targets generate the same
    code."""

    def __init__(
        self,
        triple: str | None = None,
        cpu: str | None = None,
        features: str | None = None,
        vector_variants: Sequence[tuple[str, int]] | None = None,
    ) -> None: ...
    @staticmethod
    def host() -> Target:
        """The host, with its CPU and features: the default target."""
    @staticmethod
    def wasm32() -> Target:
        """WebAssembly with 32-bit pointers (`wasm32-unknown-unknown`, with SIMD), for
        packages that run in a browser. Code for it can only be exported."""
    @property
    def size_t(self) -> Type:
        """The integer type of C's `size_t` (Rust's `usize`): i64 or i32, by the
        pointer width. Lengths passed to the runtime have it, e.g. those of a kernel
        loader."""
    @property
    def ptarray_offsets(self) -> dict[str, int]:
        """The byte offset of each field of the kernel ABI's array (`PtArray`) on this
        target: `data`, `shape`, `strides`, `owner` (pointers), `ndim`, `dtype`,
        `flags` (i32), e.g. `{"data": 0, "shape": 8, ...}` with 64-bit pointers."""
    @property
    def ptarray_size(self) -> int:
        """The size in bytes of the kernel ABI's array on this target: 48 with 64-bit
        pointers, 28 with 32-bit ones."""
    @property
    def triple(self) -> str: ...
    @property
    def cpu(self) -> str: ...
    @property
    def features(self) -> str: ...
    @property
    def pointer_bits(self) -> int: ...
    @property
    def simd(self) -> tuple[int, int]:
        """The SIMD registers: (width in bits, number of registers)."""
    @property
    def vector_variants(self) -> list[tuple[str, int]]: ...
    @property
    def runs_here(self) -> bool:
        """Can code for it be linked into this process?"""

class Module:
    def __init__(
        self,
        name: str,
        fastmath: bool = True,
        debug_info: bool = False,
        target: Target | None = None,
        symbol_prefix: str | None = None,
    ) -> None:
        """`symbol_prefix`: what its symbols are named from (`symbol`), letters, digits
        and underscores; default a process-wide id. A module stored in the disk cache
        needs symbols that are the same in every process, so it is named from its
        key."""
    @property
    def name(self) -> str: ...
    @property
    def target(self) -> Target: ...
    label: str
    def function(
        self,
        name: str,
        params: Sequence[Type],
        ret: Type,
        exported: bool = False,
        inline: Inline = ...,
        debug_name: str | None = None,
    ) -> Function: ...
    def symbol(self, name: str) -> str:
        """The symbol the exported function or global `name` has once the module is
        compiled, for code of other modules of its package to call (`external`)."""
    def external(self, name: str, params: Sequence[Type], ret: Type) -> Function:
        """A function defined outside the module under the symbol `name`: of another
        module of the package (`symbol`) or of the runtime (`ptl_kernel_*`). Resolved
        when the package is linked; it has no body."""
    def ir(self) -> str:
        """The module as LLVM IR text."""
    def verify(self) -> None: ...
    def compile(self, opt_level: int = 3) -> CompiledModule: ...

class ObjectFile:
    """A module compiled before, as an object file: for example one the disk cache
    (`pytensor/link/llvm/cache.py`) stored in an earlier process. `compile_many` links
    it with the modules it compiles, without LLVM.

    `symbols`: (name, symbol) of its exported functions and globals, as the module had
    them (`CompiledModule.symbols`), a function first. `label`: what it is called in
    perf maps. `ir`: a function returning its IR before optimization, called when
    something asks for it (`CompiledModule.ir`). `target`: what it was compiled for,
    default the host."""

    def __init__(
        self,
        data: bytes,
        symbols: Sequence[tuple[str, str]],
        label: str,
        ir: Callable[[], str],
        target: Target | None = None,
    ) -> None: ...

def compile_many(
    units: Sequence[Module | ObjectFile],
    opt_level: int = 3,
    keep_objects: bool = False,
) -> list[CompiledModule]:
    """Compile the modules among `units` in parallel and link everything as one
    package; a compiled module per unit, in order. `keep_objects`: keep the object
    file generated for each module (`CompiledModule.take_object`)."""

def export_object(
    modules: Sequence[Module],
    exports: Sequence[tuple[str, str]],
    opt_level: int = 3,
) -> bytes:
    """Link `modules`, all generated for one target, into one object file for it: an
    exported package, which a program linked with the runtime crate calls without
    Python or the JIT. The modules are linked into one LLVM module, so code is
    inlined across them; everything but `exports` becomes internal, then the module
    is optimized at `opt_level` and compiled once. `exports`: (symbol, name) of what
    stays visible, by the symbol it has in its module (`Module.symbol`), under `name`,
    e.g. a package's entry function. Afterwards the modules can't change."""

def call_kernel(
    address: int, inputs: Sequence[np.ndarray], outputs: Sequence[Any], config: int = 0
) -> list[np.ndarray]: ...

class Loop:
    def __enter__(self) -> Value: ...
    def __exit__(self, *exc: object) -> bool: ...

class If:
    def __enter__(self) -> None: ...
    def __exit__(self, *exc: object) -> bool: ...

class Else:
    def __enter__(self) -> None: ...
    def __exit__(self, *exc: object) -> bool: ...

class Parallel:
    """`with b.parallel(ctx, n, grain) as r:` runs the body for chunks `r.start .. r.end`."""

    def __enter__(self) -> Parallel: ...
    def __exit__(self, *exc: object) -> bool: ...
    @property
    def start(self) -> Value: ...
    @property
    def end(self) -> Value: ...
    @property
    def result(self) -> Value: ...

class Builder:
    """Builds the body of one function. Every method checks its operands and raises."""

    @property
    def target(self) -> Target:
        """What the module's code is generated for (`Module.target`): code that
        depends on it reads it here, such as the layout of the kernel ABI's array
        (`Target.ptarray_offsets`)."""

    @property
    def terminated(self) -> bool:
        """The current block has ended (with `ret`)."""
    def add(self, a: Operand, b: Operand, nsw: bool = False) -> Value:
        """`nsw`: the result doesn't overflow as a signed integer (lets LLVM simplify)."""
    def aggregate(self, ty: Type, members: Sequence[Value]) -> Value:
        """A struct or array value from its members."""
    def alias_domain(self, name: str) -> None:
        """Start alias information for this function: a scope domain and a TBAA root named
        after `name` (unique in the module).
        """
    def alloca(self, ty: Type, count: int = 1) -> Value:
        """Stack memory for `count` values of `ty`, in the entry block (64-byte aligned)."""
    def and_(self, a: Operand, b: Operand) -> Value: ...
    def ashr(self, a: Operand, b: Operand) -> Value: ...
    def function_ptr(self, f: Function) -> Value:
        """The address of the function `f` of this module (one it defines or
        declares), as a ptr value: for code that hands a function on, such as a
        package's entry giving the runtime its kernel and its release function."""
    def call(self, f: Function, args: Sequence[Operand]) -> Value | None:
        """Call a function of this module."""
    def call_ptr(
        self, f: Value, args: Sequence[Value], ret: Type | None = None
    ) -> Value | None:
        """Call the function at address `f` (a ptr value) with `args`, returning `ret`
        (None: void). For functions outside the module (kernels), whose address is only
        known at run time (loaded from the link table, not part of the IR).
        """
    def const_bool(self, value: bool) -> Value: ...
    def const_float(self, ty: Type, value: float) -> Value: ...
    def const_int(self, ty: Type, value: int) -> Value: ...
    def const_bytes(self, data: bytes, align: int = 1) -> Value:
        """Pointer to private constant bytes `data`, aligned to `align` bytes: the
        contents of an array constant, or a kernel saved to be loaded at run time."""
    def global_ptr(self, name: str, exported: bool = False) -> Value:
        """Pointer to a new global `name` holding a pointer, NULL at first: an entry of
        the module's link table. An `exported` one keeps a symbol, so its address can be
        looked up once compiled (`CompiledModule.address(name)`)."""
    def global_zeros(
        self, name: str, size: int, align: int = 8, exported: bool = False
    ) -> Value:
        """Pointer to a new global `name`: `size` writable bytes, zero at first,
        aligned to `align` bytes. An `exported` one keeps a symbol, so its address can
        be looked up once compiled (`CompiledModule.address(name)`) and read from
        outside, as the program's profile counters are."""
    def const_array(self, ty: Type, values: Sequence[float]) -> Value:
        """Pointer to a private constant array of `ty` (a float or integer type) holding
        `values`."""
    def cstr(self, s: str) -> Value:
        """Pointer to a constant NUL-terminated string."""
    def else_(self) -> Else:
        """`with b.else_():` right after a `with b.if_(cond):` block runs the body if `cond`
        was false.
        """
    def eq(self, a: Operand, b: Operand) -> Value:
        """`a == b` (integers or pointers)."""
    def extract(self, agg: Value, index: int) -> Value: ...
    def f32(self, value: float) -> Value:
        """A float constant."""
    def f64(self, value: float) -> Value:
        """A double constant."""
    def fadd(self, a: Operand, b: Operand) -> Value: ...
    def fcmp(self, pred: FCmp, a: Operand, b: Operand) -> Value: ...
    def fdiv(self, a: Operand, b: Operand) -> Value: ...
    def field_ptr(self, ty: Type, ptr: Value, index: int) -> Value:
        """Address of field `index` of a struct of type `ty` at `ptr`."""
    def fmul(self, a: Operand, b: Operand) -> Value: ...
    def fneg(self, a: Value) -> Value: ...
    def splat(self, value: Value, n: int) -> Value:
        """A vector of `n` copies of `value`."""
    def extract_element(self, vector: Value, index: Operand) -> Value: ...
    def insert_element(
        self, vector: Value, value: Operand, index: Operand
    ) -> Value: ...
    def shuffle(self, a: Value, mask: list[int], b: Value | None = None) -> Value:
        """LLVM's shufflevector: the elements of `a` (then `b`) at `mask`'s indices."""
    def reduce_fadd(self, vector: Value) -> Value:
        """The sum of the elements of a float vector."""
    def fold(
        self,
        n: Operand,
        init: Sequence[Value],
        body: Callable[..., Value | Sequence[Value] | None],
        until: bool = False,
    ) -> list[Value]:
        """Loop with carried values: `acc = init; for i in 0..n: acc = body(i, *acc)`;
        returns the final values (a list). `body` returns the new values: a sequence of
        the init types, or the value itself if there is one.

        With `until=True` the body returns one more value, an i1 stop flag; the loop
        ends after the first step that sets it, and the flag is returned last (false
        when no step ran).
        """
    def fpext(self, v: Value, to: Type) -> Value: ...
    def fptosi(self, v: Value, to: Type) -> Value:
        """Float to signed integer. Out-of-range values give poison: clamp first if needed."""
    def fptoui(self, v: Value, to: Type) -> Value: ...
    def fptrunc(self, v: Value, to: Type) -> Value: ...
    def frem(self, a: Operand, b: Operand) -> Value: ...
    def fsub(self, a: Operand, b: Operand) -> Value: ...
    def gep(self, elem: Type, ptr: Value, index: Operand) -> Value:
        """Address of element `index` of an array of `elem` starting at `ptr` (inbounds)."""
    def gep_bytes(self, ptr: Value, offset: Operand) -> Value:
        """`ptr + offset` bytes (inbounds)."""
    def i32(self, value: int) -> Value:
        """An i32 constant."""
    def i64(self, value: int) -> Value:
        """An i64 constant."""
    def i8(self, value: int) -> Value:
        """An i8 constant."""
    def icmp(self, pred: ICmp, a: Operand, b: Operand) -> Value: ...
    def if_(self, cond: Value) -> If:
        """`with b.if_(cond):` runs the body if `cond` (i1) is true."""
    def if_else(
        self,
        cond: Value,
        then: Callable[..., Value | Sequence[Value] | None],
        else_: Callable[..., Value | Sequence[Value] | None],
    ) -> list[Value]:
        """`then()` if `cond` else `else_()`; both return values of the same types (a
        sequence, one value, or None for none), which are merged and returned as a list.
        For branches without values, `with b.if_(cond): ...` and `with b.else_(): ...`
        read better.
        """
    def insert(self, agg: Value, value: Value, index: int) -> Value: ...
    def intrinsic(self, which: Intrinsic, args: Sequence[Operand]) -> Value:
        """A float intrinsic, overloaded on the operands' type."""
    def libm(self, which: Libm, args: Sequence[Operand]) -> Value:
        """A libm function (`f`-suffixed for float). Advertises libmvec SIMD variants so the
        loop vectorizer can use them."""
    def load(self, ty: Type, ptr: Value, align: int | None = None) -> Value:
        """Load a value of type `ty`. `align` in bytes (default: the type's ABI alignment)."""
    def loop(self, n: Operand) -> Loop:
        """`with b.loop(n) as i:` runs the body for i = 0 .. n-1 (i64)."""
    def lshr(self, a: Operand, b: Operand) -> Value: ...
    def mark_array(self, ptr: Value, scope: str, noalias: Sequence[str]) -> None:
        """`ptr` points into an array in scope `scope` that doesn't overlap the arrays of
        scopes `noalias`. Loads and stores through it (and through pointers derived from
        it) get scoped-alias and type-based alias metadata. The caller guarantees the
        claim (written outputs of a task never overlap its inputs or each other).
        """
    def mul(self, a: Operand, b: Operand, nsw: bool = False) -> Value: ...
    def ne(self, a: Operand, b: Operand) -> Value:
        """`a != b` (integers or pointers)."""
    def neg(self, a: Value) -> Value: ...
    def not_(self, a: Value) -> Value: ...
    def null(self) -> Value:
        """The null pointer."""
    def or_(self, a: Operand, b: Operand) -> Value: ...
    def parallel(self, ctx: Value, n: Operand, grain: Operand) -> Parallel:
        """`with b.parallel(ctx, n, grain) as r:` a loop over `0..n` split into chunks of
        `grain` (i64s) that may run in parallel (the runtime's `parallel_for`). Inside the
        block, code goes into an outlined body function, called per chunk with its own
        context; `r.start`, `r.end` are the chunk's bounds. Values of the enclosing
        function used inside are captured automatically, and `ctx` stands for the
        chunk's context there. After the block, `r.result` (i32) is the runtime's result:
        nonzero if a chunk failed (the error is set on `ctx`).

        Chunks must not write memory another chunk reads or writes. Captured values must
        be scalars or pointers.
        """
    def ret(self, value: Operand | None = None) -> None:
        """Return from the function. Ends the current block."""
    def rng(self, which: Rng, ctx: Value, args: Sequence[Value] = ...) -> Value | None:
        """Draw from the call context's random state: `b.rng(ir.Rng.Normal, ctx)`,
        `b.rng(ir.Rng.Gamma, ctx, [shape])`, ... Returns the value (None for the fills).
        """
    def rt_alloc(self, ctx: Value, nbytes: Operand, owner_slot: Value) -> Value:
        """A new buffer of `nbytes` (i64), 64-byte aligned. Writes the owning reference to
        `owner_slot` and returns the data pointer (null on failure, with the error set).
        """
    def rt_decref(self, ctx: Value, buffer: Value) -> None:
        """Give up a buffer reference (`buffer`: a PtBuffer pointer, may be null)."""
    def rt_alloc_result(
        self, ctx: Value, nbytes: Operand, flags: Value, owner: Value
    ) -> Value:
        """The memory of an output of `nbytes` (i64), 64-byte aligned, of the kind the
        output's flags at `flags` (an i32) ask for: scratch memory for
        `PT_WANT_SCRATCH`, else a new buffer, whose reference goes to `owner`. The
        flags then say which (`PT_SCRATCH` or `PT_OWNED`). Returns the data pointer
        (null on failure, with the error set).
        """
    def rt_release(self, ctx: Value, data: Value, owner: Value, flags: Value) -> None:
        """Free what an output holds, by its `data`, `owner` and `flags` (an i32): the
        reference to `owner` for `PT_OWNED`, the scratch memory at `data` for
        `PT_SCRATCH`."""
    def rt_error_frame(self, ctx: Value, step: int) -> None:
        """The error reported on `ctx` passes up through a level of the program, which
        failed at its step `step`: record it in the error's path."""
    def rt_error_iteration(
        self, ctx: Value, iteration: Operand, drop_frames: bool = False
    ) -> None:
        """The error reported on `ctx` passes out of iteration `iteration` (i64) of a
        loop; the next frame takes it. With `drop_frames`, the frames recorded so far
        are dropped: they are steps of a graph that isn't one of the user's, such as a
        Blockwise's core."""
    def rt_clock_ns(self) -> Value:
        """Nanoseconds on a monotonic clock (i64), for profiling."""
    def rt_counter_add(self, counter: Value, n: Operand) -> None:
        """Add `n` (i64) to the u64 at `counter`, atomically (profiling counters)."""
    def error_site(
        self, kind: int, flags: int, exception: str, message: str, origin: str
    ) -> Value:
        """A pointer to a constant `PtErrorSite` of the module: a place that can fail,
        of the error kind `kind` (`pytensor_llvm.runtime.ERR_VALUE` etc.) with `flags`
        (`PT_RECOVERABLE`), the qualified name of its exception class, its message, and
        the node it belongs to. The strings must not contain NUL. Make one per site and
        module, and fail at it with `rt_fail`:

            site = b.error_site(ERR_VALUE, 0, "ValueError", "shapes don't match", "Add")
        """
    def rt_fail(self, ctx: Value, site: Value) -> None:
        """Report a failure at the error site `site` on `ctx`; the function should then
        return nonzero. The call is cold: the code around it is laid out for not
        failing."""
    def rt_scratch(self, ctx: Value, nbytes: Operand, at_entry: bool = False) -> Value:
        """Scratch memory: `nbytes` (i64), 64-byte aligned, valid until `rt_scratch_free`
        or the release of an earlier mark. Null on failure, with the error set.
        `at_entry`: taken in the entry block of the function (or parallel body) being
        built, once per call, wherever this is asked; `nbytes` must be a constant.
        """
    def rt_scratch_free(self, ctx: Value, p: Value) -> None:
        """Give up the scratch memory `p` (a result of `rt_scratch`; anything else is
        ignored). LLVM sees that it may touch `p`'s memory, so nothing that uses `p` moves
        past it.
        """
    def rt_scratch_mark(self, ctx: Value) -> Value:
        """Mark the scratch position (an i64 token for `rt_scratch_release`)."""
    def rt_scratch_release(self, ctx: Value, mark: Value) -> None:
        """Release the scratch handed out since `mark`."""
    def rust_math(self, which: RustMath, x: Value) -> Value:
        """A scalar function precompiled in Rust."""
    def strict_fp(self, on: bool) -> bool:
        """Give float instructions built from now on only `contract` (`on`), or the
        module's flags again; returns the previous setting. For code whose accuracy
        depends on evaluation order, like split constants."""
    def sdiv(self, a: Operand, b: Operand) -> Value:
        """Signed division. Division by zero (or MIN / -1) is undefined: check first."""
    def select(self, cond: Value, a: Operand, b: Operand) -> Value:
        """`a` if `cond` else `b`. A constant condition picks its operand."""
    def sext(self, v: Value, to: Type) -> Value: ...
    def sge(self, a: Operand, b: Operand) -> Value:
        """`a >= b`, signed."""
    def sgt(self, a: Operand, b: Operand) -> Value:
        """`a > b`, signed."""
    def shl(self, a: Operand, b: Operand) -> Value: ...
    def sitofp(self, v: Value, to: Type) -> Value: ...
    def sle(self, a: Operand, b: Operand) -> Value:
        """`a <= b`, signed."""
    def slt(self, a: Operand, b: Operand) -> Value:
        """`a < b`, signed."""
    def smax(self, a: Operand, b: Operand) -> Value:
        """The larger of two signed integers."""
    def smin(self, a: Operand, b: Operand) -> Value:
        """The smaller of two signed integers."""
    def srem(self, a: Operand, b: Operand) -> Value: ...
    def store(self, value: Value, ptr: Value, align: int | None = None) -> None: ...
    def sub(self, a: Operand, b: Operand, nsw: bool = False) -> Value: ...
    def trunc(self, v: Value, to: Type) -> Value: ...
    def udiv(self, a: Operand, b: Operand) -> Value: ...
    def uge(self, a: Operand, b: Operand) -> Value:
        """`a >= b`, unsigned."""
    def ugt(self, a: Operand, b: Operand) -> Value:
        """`a > b`, unsigned."""
    def uitofp(self, v: Value, to: Type) -> Value: ...
    def ule(self, a: Operand, b: Operand) -> Value:
        """`a <= b`, unsigned."""
    def ult(self, a: Operand, b: Operand) -> Value:
        """`a < b`, unsigned."""
    def umax(self, a: Operand, b: Operand) -> Value:
        """The larger of two unsigned integers."""
    def umin(self, a: Operand, b: Operand) -> Value:
        """The smaller of two unsigned integers."""
    def undef(self, ty: Type) -> Value: ...
    def urem(self, a: Operand, b: Operand) -> Value: ...
    def xor(self, a: Operand, b: Operand) -> Value: ...
    def zero(self, ty: Type) -> Value:
        """The all-zero value of a type (also structs and arrays)."""
    def zext(self, v: Value, to: Type) -> Value: ...
