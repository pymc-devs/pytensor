"""Exporting a compiled function as a package: an object file and a C header, which a
program links with the `pytensor-llvm-runtime` crate to call the function without
Python, for example a sampler written in Rust (`export`).

The package is the program's modules linked into one LLVM module, compiled once for
the chosen target, with one entry function, `ptl_package_<name>`. The entry sets the
modules up, makes the function from the program's kernel and its saved
`FunctionSignature` (`ptl_function_new`), and hands it out; the host calls it through
the C API (`pytensor_llvm.h`, `ptl_function_api()`). The design: the note
`pytensor/link/llvm/notes/2026-12-09-cache-and-export-remaining-steps.md`.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, cast

from pytensor.link.llvm.codegen.call import RELEASE, SETUP
from pytensor.link.llvm.codegen.kernel_module import KERNEL, KernelModule
from pytensor.link.llvm.codegen.types import ir, kernel_params
from pytensor.link.llvm.program import (
    Options,
    Stats,
    function_signature,
    generate,
)
from pytensor.link.llvm.types import is_absent


if TYPE_CHECKING:
    from pytensor.compile.function.types import Function


def baseline_target() -> ir.Target:
    """What packages are compiled for by default: the host's triple with a CPU every
    machine of that architecture has (x86-64-v2 on x86-64, "generic" elsewhere), and
    no libmvec variants, so that the object needs only libm. Code for the host's own CPU
    (`ir.Target.host()`) may not run on the machines a package is meant for."""
    host = ir.Target.host()
    cpu = "x86-64-v2" if host.triple.startswith("x86_64") else "generic"
    return ir.Target(cpu=cpu, vector_variants=[])


def export(
    fn: Function,
    name: str,
    directory: str | Path,
    target: ir.Target | None = None,
) -> tuple[Path, Path]:
    """Export `fn`, a function compiled with mode "LLVM", as the package `name`: the
    object file `<name>.o` and the header `<name>.h` in `directory` (with
    `pytensor_llvm.h`, which it includes). Returns their paths.

    The package has one function, `const PtFunction *ptl_package_<name>(char *error,
    size_t error_len)`, which returns a new reference to the function, or NULL with a
    message in `error`. The host calls it through the C API (`ptl_function_api()`),
    with the function's inputs in the order of `fn`'s, shared variables after the
    explicit ones; random generators aren't arguments. It links the object with the
    runtime crate at the extension's version (`pytensor_llvm.__version__`) and libm.
    From a Cargo build script, as a library of the crate, so that the linker sees it
    before the runtime's code (`rust/pytensor-llvm/run-package` does this):

        export(f, "model", "out")
        # build.rs:
        #   println!("cargo:rustc-link-search=native=out");
        #   println!("cargo:rustc-link-lib=static:+verbatim=model.o");

    `target`: what the package is compiled for, default `baseline_target()`. The graph
    is generated again for it, with the options `fn` was compiled with, without the
    disk cache. Nodes the LLVM backend runs with numba can't be exported: that is an
    error naming them. External constants (`types.is_external`) are part of the
    package, in a module of their own (`LinkTable.data_module`)."""
    import pytensor_llvm

    from pytensor.link.llvm.linker import LLVMLinker
    from pytensor.link.llvm.planning.planner import Planner

    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError(f"the package name {name!r} isn't a C identifier")
    linker = fn.maker.linker
    if not isinstance(linker, LLVMLinker):
        raise TypeError("only functions compiled with mode 'LLVM' can be exported")
    opts = Options(**{k: getattr(linker, k) for k in LLVMLinker.OPTIONS})
    opts.target = baseline_target() if target is None else target
    opts.cache = opts.cache_verify = False
    opts.numba_fallback = False
    # A package has no Python to write the addresses of external constants.
    opts.embed_external_constants = True
    if opts.target.triple.startswith("wasm"):
        # The runtime has no thread pool there (its feature `parallel` is off).
        opts.parallel = opts.linalg_parallel = False
    fgraph = fn.maker.fgraph
    planned = Planner(opts.codegen, opts.input_layout).program(fgraph)
    contiguous = [
        opts.input_layout == "c" and hasattr(v.type, "ndim")
        for v in fgraph.inputs
        if not is_absent(v.type)
    ]
    generated = generate(planned, opts, Stats())
    # The cache is off: every module is generated.
    units = cast(list[KernelModule], [*generated.own_modules, generated.unit])
    for unit in units:
        unit.links.finish(unit)
    data = [u.links.data_module for u in units if u.links.data_module is not None]
    signature = function_signature(
        planned,
        contiguous,
        generated.modes,
        generated.uses_pool,
    )

    # The entry: set every module up, then make the function, which undoes the setups
    # (`release`) when its last reference goes.
    entry_module = ir.Module("package", fastmath=opts.fastmath, target=opts.target)
    set_up = [u for u in units if u.links.has_setup]
    release = entry_module.function("release", [], ir.void)
    b = release.builder()
    for u in set_up:
        b.call(entry_module.external(u.symbol(RELEASE), [], ir.void), [])
    b.ret()
    size_t = opts.target.size_t
    entry = entry_module.function("package", [ir.ptr, size_t], ir.ptr, exported=True)
    b = entry.builder()
    error, error_len = entry.params
    b.call(entry_module.external(pytensor_llvm.RUNTIME_SYMBOL, [], ir.void), [])
    for u in set_up:
        setup = entry_module.external(u.symbol(SETUP), [ir.ptr, size_t], ir.i32)
        rc = b.call(setup, [error, error_len])
        assert rc is not None
        with b.if_(b.ne(rc, b.i32(0))):
            # A release undoes a setup that failed part way, and one that didn't run.
            b.call(release, [])
            b.ret(b.null())
    kernel = entry_module.external(
        generated.unit.symbol(KERNEL), kernel_params(), ir.i32
    )
    function_new = entry_module.external(
        "ptl_function_new",
        [ir.ptr, ir.ptr, size_t, ir.ptr, ir.ptr, size_t],
        ir.ptr,
    )
    made = b.call(
        function_new,
        [
            b.function_ptr(kernel),
            b.const_bytes(signature),
            b.const_int(size_t, len(signature)),
            b.function_ptr(release),
            error,
            error_len,
        ],
    )
    assert made is not None
    b.ret(made)

    entry_name = f"ptl_package_{name}"
    obj = ir.export_object(
        [*(u.module for u in units), *data, entry_module],
        [(entry_module.symbol("package"), entry_name)],
        opts.opt_level,
    )
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    obj_path = directory / f"{name}.o"
    obj_path.write_bytes(obj)
    (directory / "pytensor_llvm.h").write_text(pytensor_llvm.c_header())
    header_path = directory / f"{name}.h"
    guard = f"PTL_PACKAGE_{name.upper()}_H"
    header_path.write_text(
        f"""/* The package {name}, exported by PyTensor's LLVM backend for {opts.target.triple}
 * ({opts.target.cpu}). Link {name}.o with the pytensor-llvm-runtime crate, version
 * {pytensor_llvm.__version__}, and libm. */
#ifndef {guard}
#define {guard}

#include "pytensor_llvm.h"

#ifdef __cplusplus
extern "C" {{
#endif

/* The package's function: a new reference, or NULL with a message in `error`
 * (`error_len` bytes, with the NUL). Call it through ptl_function_api(); release it
 * with function_decref. */
const PtFunction *{entry_name}(char *error, size_t error_len);

#ifdef __cplusplus
}}
#endif

#endif /* {guard} */
"""
    )
    return obj_path, header_path


__all__ = ["baseline_target", "export"]
