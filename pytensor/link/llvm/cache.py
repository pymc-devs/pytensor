"""The keys of node modules (`Step.own_module`), and the disk cache that keeps them
between processes.

Equal keys mean equal code (`module_key`). Within a program, the steps with the same key
share one module (`program._build`): each module is generated for its key alone, from
the step and the plans of its inner graphs, with statistics and exception classes of
its own, so it is right for every step with that key. Each program is linked as a package of its own
(`pytensor_llvm.ir.compile_many`).

Across processes, a module with a key is stored on disk once compiled (`store`), and
the next process that needs it loads its object file instead of generating and
compiling it again (`load`). Its symbols are named from the key's hash (`key_hash`), so
that they are the same in every process. The design: the note
`pytensor/link/llvm/notes/2026-12-09-cache-and-export-remaining-steps.md`.

The cache lives in `directory()`, one directory per code version (`code_version`).
Each entry is a zip file holding the object file, its metadata and its IR. Entries are
written to a temporary file and renamed into place, so concurrent processes need no
lock: a reader sees no entry or a whole one, and two processes storing the same key
store equivalent entries.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import os
import secrets
import shutil
import time
import warnings
import zipfile
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from pytensor.configdefaults import config
from pytensor.graph.basic import Constant
from pytensor.link.llvm.codegen.errors import ExceptionClasses
from pytensor.link.llvm.types import is_external
from pytensor.link.utils import cache_key_for_constant


if TYPE_CHECKING:
    from pytensor_llvm import ir

    from pytensor.link.llvm.codegen.kernel_module import CodegenOptions, KernelModule
    from pytensor.link.llvm.planning.plan import Step
    from pytensor.link.llvm.planning.signature import Signature
    from pytensor.link.llvm.program import Stats


#: Bump for a change of the generated code that isn't committed yet: of an emitter, of
#: the code around it, of the runtime or of the kernels' saved format. A commit changes
#: PyTensor's version, which invalidates the cache by itself (`code_version`).
EMITTER_VERSION = 1

#: The version of the entries' layout (`store`).
FORMAT = 1

#: How long the entries of other code versions are kept since their last use.
KEEP_OTHER_VERSIONS_S = 30 * 24 * 3600
#: How old a temporary file must be to count as left by a process that died.
STALE_TEMPORARY_S = 3600


def module_key(step: Step, options: CodegenOptions, opt_level: int) -> tuple | None:
    """The key of the module of `step`, a step compiled on its own: what its code
    depends on. That is the op's key (`llvm_cache_key`), the types of the node's inputs
    and outputs, the values of its constant inputs but external constants
    (`is_external`), the step's signature (layouts, folded constants, writable
    inputs, how outputs are passed), the options of code
    generation with the target they resolve to (`target_key`), and the optimization
    level. None if the op can't be cached."""
    # Imported here: the registry and codegen import each other, codegen first.
    from pytensor.link.llvm.registry import llvm_cache_key, type_cache_key

    node = step.node
    op_key = llvm_cache_key(node.op, node)
    if op_key is None:
        return None
    types = tuple(type_cache_key(var.type) for var in (*node.inputs, *node.outputs))
    if None in types:
        return None
    # An external constant is an argument of the node's function like any other array:
    # its type and layout are in the key, its values aren't.
    constants = tuple(
        cache_key_for_constant(var.data)
        if isinstance(var, Constant)
        and not is_external(var, options.external_constant_bytes)
        else None
        for var in node.inputs
    )
    return (
        op_key,
        types,
        constants,
        step.signature,
        dataclasses.replace(options, target=None),
        target_key(options.target),
        opt_level,
        # numba kernels of nodes without an emitter are compiled with it
        config.numba__fastmath,
        # frame pointers in every function, for profilers (`jit/perf.rs`)
        _perf_enabled(),
    )


def target_key(target: ir.Target | None) -> tuple:
    """What code generated for `target` (None: the host) depends on: its triple, CPU,
    features and the libmvec variants loops may call, and with those, the glibc version,
    which decides what libmvec has. For example, code for an AVX-512 host has another
    key than code for an AVX2 one, so a cache shared by both never mixes them up."""
    from pytensor_llvm import ir

    t = ir.Target.host() if target is None else target
    variants = tuple(tuple(v) for v in t.vector_variants)
    glibc = os.confstr("CS_GNU_LIBC_VERSION") if variants else None
    return (t.triple, t.cpu, t.features, variants, glibc)


@cache
def _perf_enabled() -> bool:
    return os.environ.get("PYTENSOR_LLVM_PERF", "") not in ("", "0")


def key_hash(key: tuple) -> str:
    """The hash of `key` in every process: 128 bits of the sha256 of its text, as 32
    hexadecimal digits. It names the key's entry and its module's symbols
    (`pt_<hash>_<name>`).

    The text is `str(key)`, as for the numba backend's cache keys: everything in a key
    (strings, numbers, enums, classes, frozen dataclasses of those) prints the same in
    every process. A type whose repr leaves out a field its code depends on would make
    two keys collide; `Options.cache_verify` finds that."""
    return hashlib.sha256(str(key).encode()).hexdigest()[:32]


@cache
def code_version() -> str:
    """What every entry depends on besides its key: PyTensor's version (which names
    the commit of a development install), the extension's, LLVM's, and
    `EMITTER_VERSION`, as 16 hexadecimal digits. Entries of each code version are kept
    apart (`version_directory`)."""
    import pytensor_llvm

    import pytensor

    parts = (
        pytensor.__version__,
        pytensor_llvm.__version__,
        pytensor_llvm.llvm_version(),
        EMITTER_VERSION,
        FORMAT,
    )
    return hashlib.sha256(str(parts).encode()).hexdigest()[:16]


def directory() -> Path:
    """The cache's directory: `$PYTENSOR_LLVM_CACHE_DIR` if set (tests use one of their
    own), else `llvm` in PyTensor's compile directory."""
    path = os.environ.get("PYTENSOR_LLVM_CACHE_DIR")
    return Path(path) if path else config.base_compiledir / "llvm"


def version_directory() -> Path:
    """The directory of this code version's entries (`code_version`)."""
    return directory() / code_version()


def entry_path(key_hash: str) -> Path:
    """Where the entry of the key with hash `key_hash` is."""
    return version_directory() / key_hash[:2] / f"{key_hash}.zip"


def clear() -> None:
    """Remove every entry, of every code version. Files other processes have open may
    stay (on Windows); they go next time."""
    shutil.rmtree(directory(), ignore_errors=True)


@dataclasses.dataclass(eq=False)
class CachedModule:
    """The module of a step compiled on its own, loaded from its entry (`load`): what
    the program needs of a node module, as `KernelModule` has it, without generating
    it. `link` links its object file with the generated modules."""

    #: the object file and how to link it
    object_file: ir.ObjectFile
    #: what it runs, for stats and perf maps
    description: str
    #: of its exported node function, the step's signature, which its key holds
    signature: Signature
    #: may its code run work on the runtime's thread pool?
    uses_pool: bool
    #: the exception classes its error sites name that aren't builtins
    exceptions: ExceptionClasses
    #: (name, symbol) of its exported functions and globals
    symbols: dict[str, str]
    #: what generating it counted, as stored
    stats: Stats
    #: the compiled module, once linked
    compiled: ir.CompiledModule | None = None

    def symbol(self, name: str) -> str:
        """The symbol of its exported function or global `name`."""
        return self.symbols[name]

    @property
    def keepalive(self) -> list[object]:
        """Nothing: a stored module has no link-table entry Python writes."""
        return []


def load(
    key_hash: str, signature: Signature, target: ir.Target | None
) -> CachedModule | None:
    """The module stored under `key_hash`, for a step with `signature`, compiled for
    `target` (None: the host); None if there is none. An entry that can't be read, is
    damaged (zip checks each member's CRC), has another format or names an exception
    class that can't be imported is a miss too: the module generated for it then
    replaces it."""
    from pytensor_llvm import ir

    from pytensor.link.llvm.program import Stats

    path = entry_path(key_hash)
    try:
        with zipfile.ZipFile(path) as z:
            meta = json.loads(z.read("meta.json"))
            if meta.get("format") != FORMAT:
                return None
            data = z.read("module.o")
    except (OSError, zipfile.BadZipFile, KeyError, ValueError):
        return None
    exceptions = ExceptionClasses()
    for name in meta["exceptions"]:
        exc = _find_class(name)
        if exc is None:
            return None
        exceptions.name(exc)
    symbols = [tuple(pair) for pair in meta["symbols"]]
    _touch(path.parent.parent)
    return CachedModule(
        object_file=ir.ObjectFile(
            data, symbols, meta["label"], lambda: _read_ir(path), target
        ),
        description=meta["description"],
        signature=signature,
        uses_pool=meta["uses_pool"],
        exceptions=exceptions,
        symbols=dict(symbols),
        stats=Stats(**meta["stats"]),
    )


def stored_ir(key_hash: str) -> str | None:
    """The IR of the entry of `key_hash`, None if there is no readable entry: what
    `program._build` compares a regenerated module with when verifying the keys."""
    try:
        return _read_ir(entry_path(key_hash))
    except RuntimeError:
        return None


def _read_ir(path: Path) -> str:
    try:
        with zipfile.ZipFile(path) as z:
            return z.read("module.ll").decode()
    except (OSError, zipfile.BadZipFile, KeyError) as e:
        raise RuntimeError(f"the IR of {path} can't be read: {e}") from e


def _find_class(name: str) -> type[BaseException] | None:
    """The class the qualified name `name` names (`exception_name`), e.g.
    "pymc.logprob.utils.ParameterValueError", or None if importing it fails. Nested
    classes ("module.Outer.Inner") are found too."""
    parts = name.split(".")
    for split in range(len(parts) - 1, 0, -1):
        try:
            found: object = importlib.import_module(".".join(parts[:split]))
        except ImportError:
            continue
        for attr in parts[split:]:
            found = getattr(found, attr, None)
        if isinstance(found, type) and issubclass(found, BaseException):
            return found
        return None
    return None


def store(key_hash: str, unit: KernelModule) -> None:
    """Store `unit`, the module of a step compiled on its own, linked with
    `compile_many(..., keep_objects=True)` and named from `key_hash`, so that later
    processes load it (`load`). Modules whose link tables Python writes (numba kernels)
    aren't stored, nor those with an exception class that can't be found again by its
    name (a class defined in a function, or in `__main__`).

    The entry is written to a temporary file and renamed into place. Storing is best
    effort: a failure to write (a full disk, a read-only directory) warns and leaves
    the cache as it was."""
    assert unit.compiled is not None
    data = unit.compiled.take_object()
    assert data is not None, "the module was linked without keep_objects"
    if unit.links.written_by_python:
        return
    for name, exc in unit.exceptions.classes.items():
        if _find_class(name) is not exc:
            return
    stats = unit.stats
    assert stats is not None
    meta = {
        "format": FORMAT,
        "description": unit.description,
        "label": unit.module.label,
        "uses_pool": unit.uses_pool,
        "exceptions": sorted(unit.exceptions.classes),
        "symbols": unit.compiled.symbols,
        "stats": {
            "n_rust_kernels": stats.n_rust_kernels,
            "n_units": stats.n_units,
            "inplace": stats.inplace,
        },
    }
    path = entry_path(key_hash)
    temporary = path.parent / f".{key_hash}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        _first_store()
        with zipfile.ZipFile(temporary, "w") as z:
            z.writestr("meta.json", json.dumps(meta))
            z.writestr("module.o", data)
            z.writestr(
                "module.ll",
                unit.compiled.ir,
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=1,
            )
        try:
            temporary.replace(path)
        except PermissionError:
            # On Windows, while another process reads the entry: it is stored already.
            pass
    except OSError as e:
        warnings.warn(f"the LLVM cache can't store {path}: {e}", stacklevel=2)
    finally:
        temporary.unlink(missing_ok=True)


def _touch(path: Path) -> None:
    """Mark the directory of a code version used now, once per process: eviction keeps
    what was used recently."""
    if path in _touched:
        return
    _touched.add(path)
    try:
        os.utime(path)
    except OSError:
        pass


_touched: set[Path] = set()


@cache
def _first_store() -> None:
    """Before a process first stores an entry: evict the code versions not used for
    `KEEP_OTHER_VERSIONS_S`, and the temporary files of processes that died between
    writing an entry and renaming it."""
    current = version_directory()
    _touch(current)
    now = time.time()
    for version in directory().iterdir():
        if version == current or not version.is_dir():
            continue
        try:
            if now - version.stat().st_mtime > KEEP_OTHER_VERSIONS_S:
                shutil.rmtree(version, ignore_errors=True)
        except OSError:
            pass
    for temporary in current.glob("*/.*.tmp"):
        try:
            if now - temporary.stat().st_mtime > STALE_TEMPORARY_S:
                temporary.unlink()
        except OSError:
            pass


__all__ = [
    "EMITTER_VERSION",
    "CachedModule",
    "clear",
    "code_version",
    "directory",
    "key_hash",
    "load",
    "module_key",
    "store",
    "target_key",
]
