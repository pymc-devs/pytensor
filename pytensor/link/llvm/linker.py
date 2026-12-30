from __future__ import annotations

import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import pytensor
from pytensor.link.basic import JITLinker


if TYPE_CHECKING:
    from pytensor.link.llvm.program import Program, Stats


EXPERIMENTAL_WARNING = (
    "The LLVM backend (mode='LLVM') is experimental: it may compute wrong results, "
    "crash, or change incompatibly without notice. Do not rely on it for real work."
)
_warned = False

RNG_WARNING = (
    "The LLVM backend's handling of random generators is unfinished: how random "
    "numbers are drawn and seeded will change, so draws aren't reproducible across "
    "versions."
)

#: The default of the option `external_constant_bytes`: tensor constants of at least
#: this many bytes are external (`types.is_external`).
EXTERNAL_CONSTANT_BYTES = 4096


class LLVMLinker(JITLinker):
    """Compile a FunctionGraph with the LLVM backend.

    .. warning:: The LLVM backend is experimental: it may compute wrong results,
       crash, or change incompatibly without notice.

    The graph is planned in Python (`program.py`) into items that run Rust kernels,
    code generated from Python, or numba implementations; a generated function, the
    program's, runs them.
    """

    # llvm_units splits the graph into compiled units, and keeps ScalarType values
    # inside them: they don't cross the kernel ABI; Blockwise and RandomVariable run
    # with their core shapes computed by the graph (`BlockwiseWithCoreShape`,
    # `RandomVariableWithCoreShape`)
    required_rewrites = (
        "minimum_compile",
        "llvm_units",
        "introduce_explicit_core_shape_blockwise",
        "introduce_explicit_core_shape_rv",
    )
    incompatible_rewrites = (
        "cxx_only",
        "BlasOpt",
        # Numba-only: scalar-typed ops neither group into units nor plan
        "scalarize",
        "remove_scalar_tensor_boundaries",
        "local_careduce_fusion",
        "scan_reduce_trace_prealloc",
    )

    #: options passed on to the planner (program.Options)
    OPTIONS = (
        "fastmath",
        "opt_level",
        "numba_fallback",
        "input_layout",
        "check_layouts",
        "check_memory",
        "parallel",
        "linalg_parallel",
        "debug_info",
        "recoverable_exceptions",
        "target",
        "cache",
        "cache_verify",
        "external_constant_bytes",
    )

    #: the program compiled last, and its statistics (None before compiling)
    program: Program | None
    stats: Stats | None

    def __init__(
        self,
        fastmath=True,
        opt_level=3,
        numba_fallback=True,
        input_layout="any",
        check_layouts=False,
        check_memory=False,
        parallel=False,
        linalg_parallel=None,
        debug_info=False,
        recoverable_exceptions=(),
        target=None,
        cache=None,
        cache_verify=None,
        external_constant_bytes=EXTERNAL_CONSTANT_BYTES,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.fastmath = fastmath
        self.opt_level = opt_level
        self.numba_fallback = numba_fallback
        self.input_layout = input_layout
        self.check_layouts = check_layouts
        self.check_memory = check_memory
        self.parallel = parallel
        if linalg_parallel is None:
            linalg_parallel = parallel
        self.linalg_parallel = linalg_parallel
        self.debug_info = debug_info
        self.recoverable_exceptions = tuple(recoverable_exceptions)
        self.target = target
        self.cache = cache
        self.cache_verify = cache_verify
        self.external_constant_bytes = external_constant_bytes
        self.program = None
        self.stats = None

    def clone(self, allow_gc=None, **options):
        """A copy with some options replaced, e.g.
        `mode.clone(link_kwargs={"numba_fallback": False})`."""
        new = super().clone(allow_gc=allow_gc)
        for k, v in options.items():
            if k not in self.OPTIONS:
                raise TypeError(f"Unknown LLVMLinker option {k!r}")
            setattr(new, k, v)
        new.program = new.stats = None
        return new

    def fgraph_convert(
        self, fgraph, order, input_storage, output_storage, storage_map, **kwargs
    ):
        from pytensor.link.llvm.program import Options, compile_program
        from pytensor.tensor.random.type import RandomType

        global _warned
        if not _warned:
            _warned = True
            warnings.warn(
                EXPERIMENTAL_WARNING,
                UserWarning,
                skip_file_prefixes=(str(Path(pytensor.__file__).parent),),
            )
        if any(isinstance(v.type, RandomType) for v in fgraph.variables):
            warnings.warn(
                RNG_WARNING,
                UserWarning,
                skip_file_prefixes=(str(Path(pytensor.__file__).parent),),
            )

        opts = Options(**{k: getattr(self, k) for k in self.OPTIONS})
        self.program, fn, self.stats = compile_program(fgraph, opts)
        if self.rewrite_time is not None:
            self.stats.rewrite_s = self.rewrite_time
            self.stats.total_s += self.rewrite_time
        return fn

    def jit_compile(self, fn):
        return fn

    def failing_node(self, exc, default):
        """The node a failed call failed in, from the path its error carries
        (`Program.path_nodes`), for `raise_with_op`. A failure inside a Scan or an
        OpFromGraph names the inner node. A note on the exception says through which
        nodes, and at which iterations, the error came, even when `raise_with_op` shows
        nothing more."""
        info = getattr(exc, "llvm_error", None)
        if info is None or self.program is None:
            return default
        nodes = self.program.path_nodes(info.path)
        if nodes is None:
            return default
        levels = [
            str(node.op) + (f" at iteration {iteration}" if iteration >= 0 else "")
            for node, (_, iteration) in zip(nodes, info.path, strict=True)
        ]
        exc.add_note("LLVM backend: the error happened in " + " > ".join(levels))
        return nodes[-1]

    def ir(
        self, optimized=False, opt_level=None, remarks=False, locations=False
    ) -> str:
        """The LLVM IR of the code generated for the compiled graph: the module of
        every item compiled on its own and the program's function, each under a comment
        naming it (see `program.dump()`).
        With `optimized`, the IR after the optimization pipeline, i.e. what the machine
        code is generated from (at `opt_level`, default the one compiled with); with
        `remarks` too, LLVM's optimization remarks first (what the loop vectorizer did
        or why not, inlining, unrolling...). `locations`: with the `debug_info` option,
        the Python code and node every instruction comes from, as comments.

        Ops that run Rust or numba kernels have no module here."""
        if self.stats is None:
            raise RuntimeError("nothing compiled yet")
        return self.stats.ir(optimized, opt_level, remarks, locations)

    def create_thunk_inputs(self, storage_map):
        assert self.fgraph is not None
        return [storage_map[n] for n in self.fgraph.inputs]
