"""Programs: a FunctionGraph becomes one generated function, and that function compiled.

`compile_program` does this:

1. The planner decides how every node of the graph runs (`Planner.program`): a Rust
   kernel, a numba kernel, or code generated for it, compiled in a module of its own.
   Each value gets the layout what makes it declares.
2. The program's function runs the planned graph (`build_graph_function`,
   codegen/graph.py): it calls the steps in order, with its temporaries of a fixed size
   in the frames the plan lays out (`planning/memory.py`). What is decided here is its
   boundary with the caller: values without data (random generators) aren't passed,
   and each output is written into memory the caller provides or handed over in a
   buffer (`_output_modes`).
3. All generated modules are compiled in one parallel batch, and the function becomes
   a `Program`.
"""

from __future__ import annotations

import copy
import ctypes
import re
import textwrap
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import numpy as np

from pytensor.graph.basic import Constant
from pytensor.link.llvm import cache
from pytensor.link.llvm.codegen.context import STACK_TEMPORARY_BYTES
from pytensor.link.llvm.codegen.errors import ExceptionClasses
from pytensor.link.llvm.codegen.graph import (
    PROFILE,
    PROFILE_CALLS,
    PROFILE_ITEMS,
    PROFILE_ON,
    build_graph_function,
)
from pytensor.link.llvm.codegen.kernel import build_kernel_wrapper, build_own_module
from pytensor.link.llvm.codegen.kernel_module import (
    CodegenOptions,
    KernelModule,
    link,
)
from pytensor.link.llvm.layout import Layout
from pytensor.link.llvm.planning.memory import Frame, fixed_bytes
from pytensor.link.llvm.planning.plan import PlannedGraph, ValueId
from pytensor.link.llvm.planning.planner import Planner
from pytensor.link.llvm.planning.signature import Output, Passing
from pytensor.link.llvm.types import TensorRepr, is_absent, repr_of
from pytensor.scalar.basic import ScalarType


if TYPE_CHECKING:
    from collections.abc import Sequence

    from pytensor_llvm.ir import CompiledModule, Target
    from pytensor_llvm.runtime import Function

    from pytensor.graph.basic import Apply
    from pytensor.link.llvm.cache import CachedModule
    from pytensor.link.llvm.codegen.node import NodeFunction
    from pytensor.tensor.type import TensorType


def _runtime():
    from pytensor_llvm import runtime

    return runtime


@dataclass
class Options:
    fastmath: bool = True
    opt_level: int = 3
    numba_fallback: bool = True
    #: what generated code may assume about the graph inputs: "any" strides, or "c"
    #: (C-contiguous: Python calls copy other arrays, the C API rejects them)
    input_layout: str = "any"
    #: may generated loops run in parallel (chunks on the runtime's thread pool, when
    #: there is enough work; see analysis/work.py)
    parallel: bool = True
    #: may Dot and the linear algebra kernels use faer's parallelism, on the runtime's
    #: thread pool (for large enough inputs, when the session allows parallelism; see
    #: `faer_kernels!` in kernels/linalg.rs). Results can differ from the sequential
    #: ones in the last bits.
    linalg_parallel: bool = False
    #: generated code verifies the layouts its signatures claim (for testing; also
    #: turned on by PYTENSOR_LLVM_CHECK_LAYOUTS=1)
    check_layouts: bool = False
    #: after every successful call, check that the call released all memory it took
    #: but the outputs it returns, and fail if not (for testing; also turned on by
    #: PYTENSOR_LLVM_CHECK_MEMORY=1)
    check_memory: bool = False
    #: give the generated code debug information: every instruction is located at the
    #: Python code that emitted it, in a function named after its node (for remarks,
    #: perf, debuggers; also turned on by PYTENSOR_LLVM_DEBUG_INFO=1)
    debug_info: bool = False
    #: the exception classes of `CheckAndRaise` nodes, with their subclasses, after
    #: which the caller may reject the point it evaluated and go on: a sampler counts
    #: a divergence. PyMC's logp sets `(ParameterValueError,)`. The error says so
    #: (`PT_RECOVERABLE`, `llvm_error.recoverable`); linear algebra failures always do.
    recoverable_exceptions: tuple[type[BaseException], ...] = ()
    #: what code is generated for (`pytensor_llvm.ir.Target`); None: the host, with
    #: its CPU and features. Compiled functions run in this process, so the target
    #: must run here (`Target.runs_here`), e.g. `Target(cpu="x86-64-v3")` to generate
    #: the code a machine of that level would get.
    target: Target | None = None
    #: load the modules of steps compiled on their own from the disk cache, and store
    #: those generated (cache.py). None: as PYTENSOR_LLVM_CACHE says, on if it isn't
    #: set; `PYTENSOR_LLVM_CACHE=0` turns it off.
    cache: bool | None = None
    #: generate the modules found in the disk cache too, and fail if their IR differs
    #: from the stored one: a key that misses something the code depends on (for
    #: testing). None: as PYTENSOR_LLVM_CACHE_VERIFY says, off if it isn't set.
    cache_verify: bool | None = None

    @property
    def codegen(self) -> CodegenOptions:
        """The options of code generation."""
        return CodegenOptions(
            parallel=self.parallel,
            check_layouts=self.check_layouts,
            fastmath=self.fastmath,
            debug_info=self.debug_info,
            linalg_parallel=self.linalg_parallel,
            numba_fallback=self.numba_fallback,
            recoverable_exceptions=tuple(self.recoverable_exceptions),
            target=self.target,
        )

    def __post_init__(self):
        import os

        if os.environ.get("PYTENSOR_LLVM_CHECK_LAYOUTS", "0") not in ("", "0"):
            self.check_layouts = True
        if os.environ.get("PYTENSOR_LLVM_CHECK_MEMORY", "0") not in ("", "0"):
            self.check_memory = True
        if os.environ.get("PYTENSOR_LLVM_DEBUG_INFO", "0") not in ("", "0"):
            self.debug_info = True
        if self.cache is None:
            self.cache = os.environ.get("PYTENSOR_LLVM_CACHE", "1") not in ("", "0")
        if self.cache_verify is None:
            self.cache_verify = os.environ.get(
                "PYTENSOR_LLVM_CACHE_VERIFY", "0"
            ) not in ("", "0")


_DEBUG_METADATA = re.compile(r"^!(\d+) = (?:distinct )?!(DI\w+)\((.*)\)$")
_FIELD = re.compile(r'(\w+): ("(?:[^"\\]|\\.)*"|[^,]+)')
_DBG = re.compile(r", !dbg !(\d+)")


def with_locations(text: str) -> str:
    """LLVM IR `text` of a module with debug information (`Options.debug_info`), with
    where every instruction comes from as a comment above it (once for a run of
    instructions from the same place): the Python frames that emitted it, innermost
    first ("file:line function"), then the function (node) it was emitted for. The
    debug metadata itself is left out."""
    md = {}
    for line in text.splitlines():
        if m := _DEBUG_METADATA.match(line):
            md[m[1]] = dict(_FIELD.findall(m[3]))

    def node(ref, field):
        """`field` of the metadata node `ref` ("!12"), unquoted."""
        return md.get(ref.lstrip("!"), {}).get(field, "").strip('"')

    cache: dict[str, str] = {}

    def where(ref):
        if ref not in cache:
            parts = []
            loc = md.get(ref)
            while loc is not None:
                scope = loc.get("scope", "")
                at = loc.get("inlinedAt")
                if at is None:  # the function the code is in
                    parts.append(node(scope, "name"))
                    break
                if node(scope, "line"):  # a Python function
                    file = node(
                        md.get(scope.lstrip("!"), {}).get("file", ""), "filename"
                    )
                    line = loc.get("line", "0")
                    parts.append(f"{file}:{line} {node(scope, 'name')}")
                else:  # a generated function, inlined: its node
                    parts.append(node(scope, "name"))
                loc = md.get(at.lstrip("!"))
            cache[ref] = " < ".join(parts)
        return cache[ref]

    out = []
    last = None
    for line in text.splitlines():
        if _DEBUG_METADATA.match(line) or line.startswith("!llvm.dbg.cu"):
            continue
        if m := _DBG.search(line):
            here = where(m[1])
            if here != last:
                out.append(f"  ; {here}")
                last = here
            line = line[: m.start()] + line[m.end() :]
        elif not line.startswith("  "):
            last = None
            line = re.sub(r" !dbg !\d+", "", line)
        out.append(line)
    return "\n".join(out)


@dataclass
class GeneratedModule:
    """A generated module (for a step compiled on its own, or the program's
    function), compiled."""

    description: str
    compiled: CompiledModule

    @property
    def ir(self) -> str:
        """The LLVM IR as generated."""
        return self.compiled.ir

    def optimized_ir(
        self,
        opt_level: int | None = None,
        remarks: bool = False,
        locations: bool = False,
    ) -> str:
        """The LLVM IR after optimization. `remarks`: start with LLVM's optimization
        remarks (what the loop vectorizer did or why not, inlining, unrolling...), as
        comments, each after the instruction of `ir` it is about. `locations`: with
        debug information (`debug_info`), the Python code and node every instruction
        comes from, as comments (`with_locations`)."""
        text = self.compiled.optimized_ir(opt_level, remarks)
        return with_locations(text) if locations else text


@dataclass
class Stats:
    # Compile times in seconds. The parts don't quite add up to `total_s`: small Python
    # steps in between are not timed on their own.
    #: everything, from the start of the graph rewrites to the finished callable
    total_s: float = 0.0
    #: the PyTensor graph rewrites (0 when the graph was not rewritten by
    #: `FunctionMaker`, e.g. with `compile_program` called directly)
    rewrite_s: float = 0.0
    #: Python generating the LLVM modules: planning and dispatch, without `numba_s`
    ir_gen_s: float = 0.0
    #: compiling the numba kernels of ops without an LLVM implementation
    numba_s: float = 0.0
    #: wall time of compiling and linking the LLVM modules, which compile in parallel
    llvm_wall_s: float = 0.0
    #: the sum of each LLVM module's optimization and code generation time: about
    #: what compiling them one after another would take (a bit more, as modules
    #: compiling in parallel slow each other down). `llvm_cpu_s / llvm_wall_s` is the
    #: parallelism the compile got.
    llvm_cpu_s: float = 0.0
    #: the node modules: one per distinct key of the steps compiled on their own
    n_modules: int = 0
    #: the steps compiled on their own that call another step's module, which has
    #: their key (cache.py)
    n_shared: int = 0
    #: the node modules loaded from the disk cache (cache.py) instead of generated
    n_cached: int = 0
    n_rust_kernels: int = 0
    n_numba: int = 0
    n_units: int = 0
    numba: list = field(default_factory=list)
    #: the ops whose code writes an output into an input it overwrites
    inplace: list = field(default_factory=list)
    #: the generated modules (GeneratedModule)
    modules: list = field(default_factory=list)
    #: what was counted, by (node, what): a node's code may be generated more than once
    _counted: set = field(default_factory=set, repr=False)

    def first(self, node, what: str) -> bool:
        """Is this the first time `what` is counted for `node`? (Code generation
        counts what it generates: the same node's code can be generated twice, in
        another branch.)"""
        key = (node, what)
        if key in self._counted:
            return False
        self._counted.add(key)
        return True

    def add(self, other: Stats) -> None:
        """Add what generating a node module counted (`other`, the module's own
        statistics)."""
        self.n_rust_kernels += other.n_rust_kernels
        self.n_numba += other.n_numba
        self.n_units += other.n_units
        self.numba += other.numba
        self.inplace += other.inplace
        self.numba_s += other.numba_s

    def ir(
        self,
        optimized: bool = False,
        opt_level: int | None = None,
        remarks=False,
        locations=False,
    ) -> str:
        """The LLVM IR of all generated modules, each under a comment naming its step.
        `optimized`: after the optimization pipeline instead of as generated, with the
        optimization remarks first if `remarks` (`GeneratedModule.optimized_ir`).
        `locations`: with the location of every instruction (`with_locations`)."""
        parts = []
        for m in self.modules:
            text = m.optimized_ir(opt_level, remarks) if optimized else m.ir
            if locations:
                text = with_locations(text)
            parts.append(f"; ===== {' '.join(m.description.split())}\n{text}")
        return "\n".join(parts)


def _output_modes(steps, out_ids, types) -> list:
    """How the program produces each output: in memory the caller provides if its step
    writes provided memory (or it has a static shape and no step makes it: an input, a
    constant), else handed over in a buffer, so that nothing is copied that needn't
    be."""
    declared = {}
    for step in steps:
        for k, output in zip(step.outputs, step.signature.outputs, strict=True):
            declared[k] = output.passing
    modes = []
    for k in out_ids:
        representation = repr_of(types[k])
        static = isinstance(representation, TensorRepr) and representation.static
        default = Passing.CALLER_BUFFER if static else Passing.CALLEE_SLOT
        passing = declared.get(k, default)
        modes.append(
            Passing.CALLER_BUFFER
            if static and passing is Passing.CALLER_BUFFER
            else Passing.CALLEE_SLOT
        )
    return modes


class Program:
    """A planned and compiled program: its function, callable from Python
    (`function`, or the program itself) and from C (`c_function`), and the plan it
    was made from (`planned`)."""

    #: the planned graph the program's function runs: its steps, the layouts of its
    #: values and where they live (`PlannedGraph.memory`)
    planned: PlannedGraph
    #: what each step runs
    descriptions: list[str]
    #: the size in bytes of the frames of the program's function, which hold its
    #: temporary values of a fixed size (planning/memory.py)
    frame_bytes: int
    #: the profiling cells, the program module's global `PROFILE`: on/off, calls,
    #: then nanoseconds per step (`PROFILE_*`)
    profile_cells: np.ndarray
    #: the program's `FunctionSignature`, saved: what its function is made from, in
    #: Python and in an exported package
    function_signature: bytes
    #: the address of the program's kernel (its config is unused: 0)
    address: int
    #: may it run work on the runtime's thread pool? Calls then run on the pool.
    uses_pool: bool
    #: the compiled function, callable from Python
    function: Function
    #: the positions in `fgraph.inputs` / `fgraph.outputs` of the function's inputs
    #: and outputs, in order: random generators (values without data) aren't
    #: arguments of the function, from Python or C (set by `compile_program`)
    input_positions: tuple[int, ...] = ()
    output_positions: tuple[int, ...] = ()
    _dump: str

    def __init__(
        self,
        types,
        unit,
        node_function,
        planned,
        layout_of,
        contiguous,
        modes,
        uses_pool,
        check_memory=False,
    ):
        steps, in_ids, out_ids = planned.steps, planned.in_ids, planned.out_ids
        self.planned = planned
        self.descriptions = [step.description for step in steps]
        self.frame_bytes = sum(planned.memory.frame_bytes.values())
        # Read through the address of the global: the function keeps its code alive.
        n_cells = PROFILE_ITEMS + len(steps)
        self.profile_cells = np.ctypeslib.as_array(
            (ctypes.c_uint64 * n_cells).from_address(unit.compiled.address(PROFILE))
        )
        self.address = unit.address
        self.uses_pool = uses_pool

        self.function_signature = function_signature(
            types, planned, contiguous, modes, uses_pool
        )
        self.function = _runtime().Function.from_function_signature(
            self.address,
            self.function_signature,
            # The package's code, and what the link tables point into.
            [
                unit.compiled,
                unit.keepalive,
                *(m.keepalive for m in unit.own_modules.values()),
            ],
            # The table of exception classes is complete: everything is generated.
            unit.exceptions.classes,
        )
        self.function.set_check_memory(check_memory)
        self._dump = _dump(
            types,
            node_function,
            planned.memory,
            layout_of,
            steps,
            in_ids,
            out_ids,
            modes,
        )

    def __call__(self, *args):
        return self.function(*args)

    @property
    def steps(self) -> list[str]:
        """What each step of the program's function runs."""
        return self.descriptions

    @property
    def n_steps(self) -> int:
        return len(self.descriptions)

    def path_nodes(self, path: Sequence[tuple[int, int]]) -> list[Apply] | None:
        """The node of each level of the path of a failed call's error
        (`llvm_error.path`: per level, the failing step and the iteration of its loop);
        the last is the node it failed in. The first step is one of the program's, each
        further one a step of the inner graph of the node before, a Scan's or an
        OpFromGraph's, whose steps are its nodes in the order of `fgraph.toposort()`.
        None if the path is empty or doesn't lead to a node:

            nodes = program.path_nodes(exc.llvm_error.path)
        """
        nodes: list[Apply] = []
        steps = [s.node for s in self.planned.steps]
        for step, _ in path:
            if nodes:
                fgraph = getattr(nodes[-1].op, "fgraph", None)
                if fgraph is None:
                    return None
                steps = fgraph.toposort()
            if not 0 <= step < len(steps):
                return None
            nodes.append(steps[step])
        return nodes or None

    def dump(self) -> str:
        """The program as text: tables of its values, with their types, memory and
        layouts, of its frames and of its steps, each with a short note on what it
        shows, then its outputs."""
        return self._dump

    __str__ = dump

    def seed(self, seed: int):
        """Restart the random state of Python calls from `seed` (draws are then
        reproducible). The C API seeds each of its sessions."""
        self.function.seed(seed)

    def set_parallel(self, on: bool):
        """Allow or forbid parallel loops for Python calls (results are the same either
        way)."""
        self.function.set_parallel(on)

    def c_function(self) -> int:
        """A new `PtFunction` reference for the C API (`pytensor_llvm.c_header()`)."""
        return self.function.c_function()

    @staticmethod
    def c_api_table() -> int:
        from pytensor_llvm import runtime

        return runtime.c_api_table()

    # ------------------------------------------------------------ profiling

    def set_profiling(self, on: bool):
        """Turn per-step timing on or off (two clock reads per step)."""
        # TODO: Should profiling be disabled in codegen if not required?
        # TODO: Maybe a sampling profiler would be better anyway?
        self.profile_cells[PROFILE_ON] = int(on)

    def reset_profile(self):
        self.profile_cells[PROFILE_CALLS:] = 0

    def profile(self) -> list[tuple[str, int, float]]:
        """Rows `(description, calls, seconds)`: each step with its total time over
        `calls` runs of the program."""
        calls = int(self.profile_cells[PROFILE_CALLS])
        secs = [int(n) * 1e-9 for n in self.profile_cells[PROFILE_ITEMS:]]
        return [(d, calls, t) for d, t in zip(self.descriptions, secs, strict=True)]

    def profile_report(self) -> str:
        """The profile as a table, slowest first."""
        rows = self.profile()
        calls = int(self.profile_cells[PROFILE_CALLS])
        total = sum(t for *_, t in rows)
        per_call = total / calls * 1e6 if calls else 0.0
        lines = [
            f"{calls} calls, {total * 1e3:.3f} ms in steps ({per_call:.2f} us per call)",
            f"{'%':>7} {'total ms':>10} {'us/call':>10}  step",
        ]
        for desc, _, t in sorted(rows, key=lambda row: -row[2]):
            pct = 100 * t / total if total > 0 else 0.0
            per = t / calls * 1e6 if calls else 0.0
            lines.append(f"{pct:>6.1f}% {t * 1e3:>10.3f} {per:>10.2f}  {desc[:100]}")
        return "\n".join(lines) + "\n"


def _dump(
    types, node_function, memory, layout_of, steps, in_ids, out_ids, modes
) -> str:
    """`Program.dump`'s text. `layout_of(value id)` is the layout of a value, None if it
    isn't known."""
    ids: dict[ValueId, int] = {}  # value id -> its number in the dump
    for k in [*in_ids, *node_function.constants]:
        ids.setdefault(k, len(ids))
    for step in steps:
        for k in [*step.arguments, *step.outputs]:
            ids.setdefault(k, len(ids))
    for k in out_ids:
        ids.setdefault(k, len(ids))
    produced = {}  # value id -> (step, its Output)
    for step in steps:
        for k, output in zip(step.outputs, step.signature.outputs, strict=True):
            produced[k] = (step, output)
    # The values whose memory is a function output, as `GraphFunction.emit_call`
    # decides: written into the memory the caller provides (C-contiguous) if that has
    # the layout the step needs, or allocated straight into the output's slot if it is
    # new memory. A value that is several outputs is in the first one's.
    direct: dict[ValueId, int] = {}  # value id -> the output its memory is
    for position, (k, mode) in enumerate(zip(out_ids, modes, strict=True)):
        if k not in produced or k in direct:
            continue
        output = produced[k][1]
        if output.passing is Passing.CALLER_BUFFER:
            tensor = output.tensor
            itemsize = np.dtype(tensor.scalar_type.dtype).itemsize
            if Layout.c(tensor.ndim).implies(tensor.layout, tensor.shape, itemsize):
                direct[k] = position
        elif output.passing is Passing.CALLEE_SLOT and not output.aliased_inputs:
            direct[k] = position

    def ty(k):
        shape = ", ".join("?" if n is None else str(n) for n in types[k].shape)
        return f"{np.dtype(types[k].dtype).name}[{shape}]"

    lines = [
        f"program: {len(in_ids)} inputs, {len(out_ids)} outputs, {len(steps)} steps",
        "values:",
        _VALUES_NOTE,
    ]
    rows = [["", "type", "memory", "layout", "may view"]]
    # Values are listed in the order of their numbers.
    for k in ids:
        if is_absent(types[k]):
            continue
        may_view = ""
        if k in in_ids:
            where = f"input {in_ids.index(k)}"
        elif k not in produced:
            where = "constant"
        else:
            step, output = produced[k]
            place = memory.place_in_frame(k)
            if place is not None:
                frame, offset = place
                where = f"{frame.value} +{offset}"
            elif k in direct:
                where = f"output {direct[k]}"
            elif output.passing is Passing.VIEW:
                where = "view"
            elif output.passing is Passing.CALLER_BUFFER:
                # a temporary of its own (`Codegen.temporary`), like a frame: on the
                # stack if small
                nbytes = fixed_bytes(output)
                small = nbytes is not None and nbytes <= STACK_TEMPORARY_BYTES
                where = "stack" if small else "scratch"
            elif output.aliased_inputs:
                # a slot of our own that may get a view: scratch if it is new memory
                where = "scratch/view"
            else:
                # new memory a step allocates into a slot of our own
                where = "scratch"
            if output.aliased_inputs:
                may_view = ", ".join(
                    f"%{ids[step.arguments[a]]}"
                    for a in step.signature.alias_arguments(output)
                )
        layout = layout_of(k)
        shown = "?" if layout is None else str(layout)
        rows.append([f"%{ids[k]}", ty(k), where, shown, may_view])
    lines += _columns(rows)
    lines += _frames_section(memory, ids)
    # The buffers each step is the last to need: their frame space is free again, and
    # memory kernels allocated is released.
    done: dict[int, list[int]] = {}
    for buffer in memory.buffers:
        if buffer.created_by is not None and buffer.free_after is not None:
            done.setdefault(buffer.free_after, []).append(ids[buffer.values[0]])
    lines += ["steps:", _STEPS_NOTE]
    number_width = len(str(len(steps) - 1))
    for i, step in enumerate(steps):
        makes = [
            ids[k]
            for k, output in zip(step.outputs, step.signature.outputs, strict=True)
            if not output.is_absent
        ]
        facts = [
            ("kind", _kind(step)),
            ("reads", _id_list([ids[k] for k in step.arguments])),
            ("makes", _id_list(makes)),
            ("done", _id_list(sorted(done.get(i, [])))),
        ]
        lines += _step_block(i, number_width, step.description, facts)
    outs = ", ".join(
        f"%{ids[k]} ({'provided' if m is Passing.CALLER_BUFFER else 'returned'})"
        for k, m in zip(out_ids, modes, strict=True)
    )
    lines.append(f"outputs: {outs}")
    return "\n".join(lines) + "\n"


#: What the sections of `Program.dump` show, printed under their headings.
_VALUES_NOTE = (
    "  # Every value: its type, where its memory is, its layout, and the values it may"
    "\n  # be a view of."
)
_FRAMES_NOTE = (
    "  # Memory for the values of a fixed size, shared by values that are never needed"
    "\n  # at the same time."
)
_STEPS_NOTE = (
    "  # The steps in the order they run: what each runs and how, the values it reads"
    "\n  # and makes, and those it is the last to need."
)


#: The width the dump wraps the blocks of its steps at.
_WIDTH = 88


def _kind(step) -> str:
    """For the dump: where a step's code is, an LLVM module of its own or inlined into
    the code around it."""
    return "LLVM module" if step.own_module else "LLVM, inlined"


def _id_list(numbers: list[int]) -> str:
    """For the dump: values by their numbers, as `%3, %5-%8`. Runs of three or more
    consecutive numbers, in the order given, become ranges."""
    runs: list[list[int]] = []
    for n in numbers:
        if runs and n == runs[-1][-1] + 1:
            runs[-1].append(n)
        else:
            runs.append([n])
    parts = []
    for run in runs:
        if len(run) >= 3:
            parts.append(f"%{run[0]}-%{run[-1]}")
        else:
            parts += [f"%{n}" for n in run]
    return ", ".join(parts)


def _step_block(
    number: int, number_width: int, description: str, facts: list[tuple[str, str]]
) -> list[str]:
    """For the dump: the lines of one step. First what it runs, cut off after two
    lines, then a line for each of `facts` that isn't empty, each a label and a text,
    wrapped with an indent."""
    head = f"  {number:<{number_width}}  "
    indent = " " * len(head)
    lines = textwrap.wrap(
        " ".join(description.split()),
        _WIDTH,
        initial_indent=head,
        subsequent_indent=indent + "  ",
        max_lines=2,
        placeholder=" …",
        break_on_hyphens=False,
    )
    for label, values in facts:
        if values:
            lines += textwrap.wrap(
                values,
                _WIDTH,
                initial_indent=f"{indent}{label:<6} ",
                subsequent_indent=indent + " " * 7,
                break_on_hyphens=False,
            )
    return lines


def _columns(rows: list[list[str]]) -> list[str]:
    """For the dump: `rows` as lines with aligned columns."""
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    lines = []
    for row in rows:
        cells = [cell.ljust(width) for cell, width in zip(row, widths, strict=True)]
        lines.append(("  " + "  ".join(cells)).rstrip())
    return lines


def _frames_section(memory, ids) -> list[str]:
    """For the dump: the frames, with one line per place in a frame, listing the values
    whose buffers are there and the steps from their creation to their last use. Values
    at the same place share its memory, one after the other."""
    places: dict[tuple[Frame, int], list] = {}
    for buffer in memory.buffers:
        if buffer.frame is not None:
            places.setdefault((buffer.frame, buffer.offset), []).append(buffer)
    if not places:
        return []
    sizes = ", ".join(
        f"{frame.value} {memory.frame_bytes[frame]} bytes"
        for frame in Frame
        if memory.frame_bytes[frame]
    )
    rows = [["frame", "offset", "bytes", "values"]]
    for (frame, offset), buffers in sorted(
        places.items(), key=lambda item: (list(Frame).index(item[0][0]), item[0][1])
    ):
        users = ", ".join(
            f"%{ids[buffer.values[0]]} (steps {buffer.created_by}-"
            + ("end" if buffer.free_after is None else str(buffer.free_after))
            + ")"
            for buffer in buffers
        )
        nbytes = max(buffer.nbytes for buffer in buffers)
        rows.append([frame.value, f"+{offset}", str(nbytes), users])
    return [f"frames: {sizes}", _FRAMES_NOTE, *_columns(rows)]


def build_program(fgraph, options: Options | None = None):
    """Plan and compile `fgraph`; returns (callable, stats) (see `compile_program`)."""
    _, fn, stats = compile_program(fgraph, options)
    return fn, stats


def compile_program(fgraph, options: Options | None = None):
    """Plan and compile `fgraph`; returns (program, callable, stats). The callable is
    the program's function, or, when the graph has random generator inputs or outputs
    (values without data, see `is_absent`) or scalar outputs, a wrapper that leaves the
    generators out of the call and returns each generator output as the generator it
    came from (a copy of a constant one; draws come from the program's own random
    state), and each scalar output
    as a numpy scalar; also, for a graph without outputs, a wrapper returning None."""
    t0 = time.perf_counter()
    opts = options or Options()
    stats = Stats()
    planner = Planner(opts, stats)
    planned = planner.program(fgraph)
    stats.ir_gen_s = time.perf_counter() - t0
    # values without data (random generators) aren't inputs or outputs of the function
    ins = [pos for pos, v in enumerate(fgraph.inputs) if not is_absent(v.type)]
    outs = [pos for pos, v in enumerate(fgraph.outputs) if not is_absent(v.type)]
    contiguous = [
        opts.input_layout == "c" and hasattr(fgraph.inputs[pos].type, "ndim")
        for pos in ins
    ]
    prog = _build(planner, planned, contiguous)
    prog.input_positions = tuple(ins)
    prog.output_positions = tuple(outs)
    fn = prog.function
    # a scalar output comes back as the 0-d array it leaves in
    scalars = {pos for pos in outs if isinstance(fgraph.outputs[pos].type, ScalarType)}
    if (
        not scalars
        and fgraph.outputs
        and ins == list(range(len(fgraph.inputs)))
        and outs == list(range(len(fgraph.outputs)))
    ):
        stats.total_s = time.perf_counter() - t0
        return prog, fn, stats
    sources = {
        pos: _generator_source(fgraph, var)
        for pos, var in enumerate(fgraph.outputs)
        if pos not in outs
    }

    # TODO: Horrible little wrapper that needs to go.
    # We need to do boxing and unboxing better
    def call(*args):
        res = fn(*[args[k] for k in ins])
        full = [None] * len(fgraph.outputs)
        for k, result in zip(outs, res, strict=True):
            full[k] = result[()] if k in scalars else result
        for pos, src in sources.items():
            # A constant generator is copied on each call, as `DeepCopyOp` does.
            full[pos] = args[src] if isinstance(src, int) else copy.deepcopy(src)
        # A function without outputs returns None, as the JIT linker expects.
        return full or None

    stats.total_s = time.perf_counter() - t0
    return prog, call, stats


@dataclass(eq=False)
class Generated:
    """The modules of a planned program, generated but not compiled (`generate`): the
    program's module and the modules of its steps compiled on their own. `_build`
    links them into this process; an export links them into an object file
    (export.py)."""

    #: the program's module, whose kernel runs the program
    unit: KernelModule
    #: the function of `unit` its kernel wraps
    node_function: NodeFunction
    #: how each output of the program's function is passed (`_output_modes`)
    modes: list[Passing]
    #: the distinct modules of the steps compiled on their own, generated or loaded
    #: from the disk cache
    own_modules: list[KernelModule | CachedModule]
    #: generated modules the disk cache stores once linked, or compares with what it
    #: stored (`cache_verify`), by their key's hash
    to_store: dict[KernelModule, str]
    to_verify: dict[KernelModule, str]

    @property
    def uses_pool(self) -> bool:
        """May the program's function run work on the runtime's thread pool?"""
        return any(m.uses_pool for m in (*self.own_modules, self.unit))


def generate(planner: Planner, planned: PlannedGraph) -> Generated:
    """Generate the modules of the steps compiled on their own and the program's
    function around the planned graph `planned`, without compiling them.

    A step's module with a key is loaded from the disk cache if it is there, else
    generated and named from its key's hash, to be stored once linked (cache.py). With
    `cache_verify`, modules found in the cache are generated anyway, to compare their
    IR with the stored one."""
    opts, stats = planner.opts, planner.stats
    types = planner.values.types
    steps, in_ids, out_ids = planned.steps, planned.in_ids, planned.out_ids
    modes = _output_modes(steps, out_ids, types)
    t0 = time.perf_counter()
    exceptions = ExceptionClasses()
    # The modules of the steps compiled on their own, one per distinct key: steps with
    # the same key share one. Each is generated for its key alone (with a planner,
    # statistics and exception classes of its own), so that it is right for every step
    # with that key.
    modules: dict = {}
    by_key: dict = {}
    to_store: dict[KernelModule, str] = {}
    to_verify: dict[KernelModule, str] = {}
    for step in steps:
        if not step.own_module:
            continue
        key = cache.module_key(step, opts.codegen, opts.opt_level)
        module = None if key is None else by_key.get(key)
        if module is None:
            hashed = None if key is None or not opts.cache else cache.key_hash(key)
            loaded = (
                None
                if hashed is None
                else cache.load(hashed, step.signature, opts.target)
            )
            if loaded is not None and not opts.cache_verify:
                module = loaded
                stats.add(loaded.stats)
                stats.n_cached += 1
            else:
                module_stats = Stats()
                module = build_own_module(
                    step,
                    Planner(opts, module_stats),
                    opts.codegen,
                    ExceptionClasses(),
                    module_stats,
                    hashed,
                )
                stats.add(module_stats)
                if hashed is not None:
                    (to_verify if loaded is not None else to_store)[module] = hashed
            exceptions.update(module.exceptions)
            if key is not None:
                by_key[key] = module
        modules[step] = module
    distinct = list({id(m): m for m in modules.values()}.values())
    unit = KernelModule.new("program", planner, opts.codegen, exceptions, stats)
    unit.own_modules = modules
    # Returned outputs are handed over in any layout.
    outputs = []
    for k, passing in zip(out_ids, modes, strict=True):
        # Outputs with data are always tensors: scalar outputs are returned as
        # 0-d arrays.
        ndim = cast("TensorType", types[k]).ndim
        if passing is Passing.CALLER_BUFFER:
            layout = Layout.c(ndim)
        else:
            layout = Layout.dynamic(ndim)
        outputs.append(Output(repr_of(types[k], layout), passing))
    node_function = build_graph_function(
        unit,
        "program",
        planned,
        [types[k] for k in in_ids],
        [planner.layout(k, planned.layouts) for k in in_ids],
        outputs,
        profile=True,
    )
    build_kernel_wrapper(unit, node_function)
    unit.module.label = f"ptl:program[{len(steps)}]"
    stats.n_modules = len(distinct)
    stats.n_shared = len(modules) - len(distinct)
    stats.ir_gen_s += time.perf_counter() - t0 - stats.numba_s
    return Generated(unit, node_function, modes, distinct, to_store, to_verify)


def function_signature(
    types, planned: PlannedGraph, contiguous, modes, uses_pool: bool
) -> bytes:
    """The program's `FunctionSignature`, saved: the dtype and static shape of each
    input and output of its function, which inputs are C-contiguous (`contiguous`),
    which outputs go into memory the caller provides (`modes`), and whether it uses the
    thread pool. Its function is made from it, in Python (`Program`) and in an
    exported package (export.py)."""

    def shape(k):
        return [None if n is None else int(n) for n in types[k].shape]

    saved: bytes = _runtime().save_function_signature(
        [
            (np.dtype(types[k].dtype), shape(k), c)
            for k, c in zip(planned.in_ids, contiguous, strict=True)
        ],
        [
            (np.dtype(types[k].dtype), shape(k), m is Passing.CALLER_BUFFER)
            for k, m in zip(planned.out_ids, modes, strict=True)
        ],
        uses_pool,
    )
    return saved


def _build(planner: Planner, planned: PlannedGraph, contiguous) -> Program:
    """Generate the modules of the planned graph `planned` (`generate`), compile and
    link them into this process, and wrap them in a `Program`. Modules generated with a
    key are stored in the disk cache.
    `contiguous`: per input of the function, is it guaranteed C-contiguous?"""
    opts, stats = planner.opts, planner.stats
    generated = generate(planner, planned)
    unit, distinct = generated.unit, generated.own_modules
    to_store, to_verify = generated.to_store, generated.to_verify
    t1 = time.perf_counter()
    link([*distinct, unit], opts.opt_level, keep_objects=bool(to_store))
    for m, hashed in to_store.items():
        cache.store(hashed, m)
    if to_store:
        # The objects of modules that aren't stored would stay in memory.
        for linked in (*distinct, unit):
            if linked.compiled is not None:
                linked.compiled.take_object()
    for m, hashed in to_verify.items():
        assert m.compiled is not None
        if m.compiled.ir != cache.stored_ir(hashed):
            raise AssertionError(
                f"{m.description}: the IR generated for its key differs from the one "
                f"stored under it ({cache.entry_path(hashed)}): the key misses "
                "something the code depends on"
            )
    for own in distinct:
        assert own.compiled is not None
        stats.modules.append(GeneratedModule(own.description, own.compiled))
    assert unit.compiled is not None
    stats.modules.append(GeneratedModule("program", unit.compiled))
    stats.llvm_wall_s = time.perf_counter() - t1
    stats.llvm_cpu_s = sum(m.compiled.compile_s for m in stats.modules)
    return Program(
        planner.values.types,
        unit,
        generated.node_function,
        planned,
        lambda k: planner.layout(k, planned.layouts),
        contiguous,
        generated.modes,
        generated.uses_pool,
        opts.check_memory,
    )


def _generator_source(fgraph, var):
    """What a generator output passes on (through random variables and copies): the
    position of the graph input it comes from (an int), else the generator of the
    constant it comes from, else None."""
    seen = set()
    while var.owner is not None and var not in seen:
        seen.add(var)
        node = var.owner
        rng_inputs = [
            i for i in node.inputs if is_absent(i.type) and not _is_none_type(i.type)
        ]
        if not rng_inputs:
            return None
        var = rng_inputs[0]
    if var in fgraph.inputs:
        return fgraph.inputs.index(var)
    return var.data if isinstance(var, Constant) else None


def _is_none_type(t):
    from pytensor.tensor.type_other import NoneTypeT

    return isinstance(t, NoneTypeT)
