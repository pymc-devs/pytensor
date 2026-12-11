"""What everything generated into one LLVM module shares (`KernelModule`), and the
options of code generation (`CodegenOptions`).

Every generated module ends up as one kernel: the program, a step of it compiled on its
own, a node compiled for a test. The functions built in it share the module, the
options, the link table (call.py) through which they reach the kernels they call and
their array constants, and the way inner graphs are planned.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pytensor.link.llvm.codegen.call import LinkTable
from pytensor.link.llvm.codegen.errors import (
    ExceptionClasses,
    error_kind,
    site_text,
)
from pytensor.link.llvm.codegen.types import ir
from pytensor.link.llvm.linker import EXTERNAL_CONSTANT_BYTES


if TYPE_CHECKING:
    from pytensor.link.llvm.cache import CachedModule
    from pytensor.link.llvm.planning.plan import Step
    from pytensor.link.llvm.planning.signature import Signature
    from pytensor.link.llvm.program import Stats


@dataclass(frozen=True)
class CodegenOptions:
    """The options of code generation (the code-generation part of the program's
    `Options`)."""

    #: may generated loops run in parallel (`Codegen.for_each`, `for_range`)?
    parallel: bool = True
    #: verify at run time that views and arguments have the layouts the planner relies
    #: on (`Codegen.check_layouts`, the kernel wrapper's argument check)
    check_layouts: bool = False
    #: LLVM's fast-math flags on float arithmetic
    fastmath: bool = True
    #: locate every instruction at the Python code that emitted it
    debug_info: bool = False
    #: what code is generated for (`ir.Target`); None: the host
    target: ir.Target | None = None
    #: may the faer kernels generated code calls (Dot's, for large products) use the
    #: runtime's thread pool (the program's `linalg_parallel`)?
    linalg_parallel: bool = False
    #: may a node nothing else runs be run by its numba implementation
    #: (dispatch/fallback.py)? Else that is an error.
    numba_fallback: bool = True
    #: the exception classes, with their subclasses, after which the caller may reject
    #: the point it evaluated and go on (`PT_RECOVERABLE`), such as PyMC's
    #: `ParameterValueError` for a sampler. Linear algebra failures always are.
    recoverable_exceptions: tuple[type[BaseException], ...] = ()
    #: the size from which tensor constants are external (`is_external`)
    external_constant_bytes: int = EXTERNAL_CONSTANT_BYTES
    #: are the external constants part of the code (`LinkTable.external`), as in an
    #: exported package, instead of read where numpy keeps them?
    embed_external_constants: bool = False


@dataclass(eq=False)
class KernelModule:
    """One LLVM module that becomes one kernel: what everything generated into it
    shares."""

    module: ir.Module
    options: CodegenOptions
    #: the module's link table: the kernels its code calls (call.py)
    links: LinkTable = field(default_factory=LinkTable)
    #: what it runs, for stats and perf maps
    description: str = ""
    #: the compiled module, once linked (`link`)
    compiled: ir.CompiledModule | None = None
    #: may its code run work on the runtime's thread pool (a parallel loop, a kernel
    #: that does)?
    uses_pool: bool = False
    #: the exception classes its error sites name that aren't builtins: one table for
    #: every module of a program (built in `program._build`)
    exceptions: ExceptionClasses = field(default_factory=ExceptionClasses)
    #: its error sites by (exception class, message, origin) (`error_site`)
    error_sites: dict[tuple[type[BaseException], str, str], ir.Value] = field(
        default_factory=dict
    )
    #: the modules of the steps compiled on their own that its code calls, built
    #: before it (`kernel.build_own_module`) or loaded from the disk cache (cache.py)
    own_modules: dict[Step, KernelModule | CachedModule] = field(default_factory=dict)
    #: of a step's own module: the signature of its exported node function (`NODE`),
    #: which the program calls with that function's parameters
    signature: Signature | None = None
    #: what code generation counts (the program's `Stats`; None: nothing counts)
    stats: Stats | None = None
    #: constant i64 arrays of the module by their values (`int_table`)
    int_tables: dict[tuple[int, ...], ir.Value] = field(default_factory=dict)

    def int_table(self, b: ir.Builder, values: Sequence[int]) -> ir.Value:
        """A pointer to constant i64s holding `values`, one array per distinct values
        in the module. For data the code passes on but never writes, such as the shape
        of a kernel's input:

            shape = unit.int_table(b, [3, 4])
        """
        key = tuple(values)
        table = self.int_tables.get(key)
        if table is None:
            table = b.const_array(ir.i64, [float(v) for v in key])
            self.int_tables[key] = table
        return table

    def error_site(
        self, b: ir.Builder, exc: type[BaseException], message: str, origin: str
    ) -> ir.Value:
        """A pointer to the module's error site for failing with `message` and the
        exception `exc` in the node `origin` (errors.py), one per distinct site:

            b.rt_fail(ctx, unit.error_site(b, ValueError, "shapes differ", "Add"))
        """
        key = (exc, message, origin)
        site = self.error_sites.get(key)
        if site is None:
            from pytensor_llvm import runtime as rt

            kind = error_kind(exc)
            recoverable = kind == rt.ERR_LINALG or issubclass(
                exc, self.options.recoverable_exceptions
            )
            site = b.error_site(
                kind,
                rt.PT_RECOVERABLE if recoverable else 0,
                self.exceptions.name(exc),
                site_text(message),
                site_text(origin),
            )
            self.error_sites[key] = site
        return site

    @classmethod
    def new(
        cls,
        name: str,
        options: CodegenOptions | None = None,
        exceptions: ExceptionClasses | None = None,
        stats: Stats | None = None,
        symbol_prefix: str | None = None,
    ) -> KernelModule:
        """A new, empty module named `name`, its code generated with `options`; the
        exception classes of its error sites in `exceptions` (default: a table of its
        own), what its code generation counts in `stats`. `symbol_prefix`: what its
        symbols are named from (`ir.Module`), the hash of its key for a module the
        disk cache stores (cache.py); default a process-wide id."""
        options = CodegenOptions() if options is None else options
        module = ir.Module(
            name,
            fastmath=options.fastmath,
            debug_info=options.debug_info,
            target=options.target,
            symbol_prefix=symbol_prefix,
        )
        return cls(
            module,
            options,
            description=name,
            exceptions=ExceptionClasses() if exceptions is None else exceptions,
            stats=stats,
        )

    def symbol(self, name: str) -> str:
        """The symbol of its exported function or global `name`, for code of other
        modules of its package to call, e.g. `unit.symbol(NODE)`."""
        return self.module.symbol(name)

    @property
    def keepalive(self) -> list[object]:
        """What its code points into that Python must keep alive (`LinkTable`)."""
        return self.links.keepalive

    @property
    def address(self) -> int:
        """The address of its kernel (the function `kernel`), once linked."""
        return self.address_of(KERNEL)

    def address_of(self, symbol: str) -> int:
        """The address of its exported function `symbol`, once linked: `KERNEL`, or
        `NODE` for a module of a step compiled on its own."""
        if self.compiled is None:
            raise ValueError(f"{self.module.name} isn't linked yet")
        return self.compiled.address(symbol)


#: The name of a module's kernel (`kernel.build_kernel_wrapper`).
KERNEL = "kernel"
#: The name of the exported node function of a step's own module
#: (`kernel.build_own_module`), which code of other modules calls directly.
NODE = "node"


def link(
    units: Sequence[KernelModule | CachedModule],
    opt_level: int = 3,
    keep_objects: bool = False,
) -> None:
    """Compile the modules `units` together and link them, as one package which no
    other code sees (`ir.compile_many`): the modules they call by symbol must be among
    `units`. Modules loaded from the disk cache (`CachedModule`) are linked as they
    are. Each is set up (its setup function: `LinkTable.finish`), and the entries of
    its link table that Python writes are written. Their kernels can be called from
    then on (`address`). `keep_objects`: the generated modules keep their object
    files, for the disk cache to store (`CompiledModule.take_object`)."""
    for unit in units:
        if isinstance(unit, KernelModule):
            unit.links.finish(unit)
    compiled = ir.compile_many(
        [u.module if isinstance(u, KernelModule) else u.object_file for u in units],
        opt_level=opt_level,
        keep_objects=keep_objects,
    )
    for unit, c in zip(units, compiled, strict=True):
        unit.compiled = c
        if isinstance(unit, KernelModule):
            unit.links.write(c)


__all__ = ["KERNEL", "NODE", "CodegenOptions", "KernelModule", "link"]
