"""Running a whole graph from generated code.

Some nodes contain a graph of their own: a Scan has its loop body, a Blockwise has its
core, a compiled unit (an OpFromGraph) has its inner graph. The program itself is also
just a graph of steps. All of them are run the same way:

1. The planner decides how every node of the graph runs (generated code, or a call of
   a kernel), in the order of `fgraph.toposort()`. It plans an inner graph with the
   step of the node that runs it (`Step.inner`), for the layouts that node's code will
   pass it.
   `cg.graph_function("body")` prepares the plan to be run and returns a
   `GraphFunction`.
2. `GraphFunction.emit_call(cg, inputs, outputs)` emits the code that runs the graph.
   It gets the values of the inputs and one `OutputDestination` per output, which
   decides where the output's memory comes from (see destination.py).

`build_graph_function` wraps this into a function of its own: the program's top level.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from pytensor.graph.basic import Apply
from pytensor.link.llvm.codegen.array import Array, Slot
from pytensor.link.llvm.codegen.context import Codegen
from pytensor.link.llvm.codegen.destination import (
    ScalarDestination,
)
from pytensor.link.llvm.codegen.interface import (
    EmitterOutput,
    ScalarOutput,
    TensorOutput,
)
from pytensor.link.llvm.codegen.node import NodeFunction, function_of, node_function
from pytensor.link.llvm.codegen.num import constant, store
from pytensor.link.llvm.codegen.types import ir, ir_type, memory_type
from pytensor.link.llvm.layout import Layout
from pytensor.link.llvm.planning.memory import BufferKind, Frame
from pytensor.link.llvm.planning.signature import Output, Passing, Signature
from pytensor.link.llvm.types import ScalarRepr, TensorRepr, element_type, repr_of


if TYPE_CHECKING:
    from pytensor.graph.type import Type
    from pytensor.link.llvm.codegen.destination import OutputDestination
    from pytensor.link.llvm.codegen.interface import EmitterInput
    from pytensor.link.llvm.codegen.kernel_module import KernelModule
    from pytensor.link.llvm.planning.plan import PlannedGraph, Step, ValueId
    from pytensor.scalar.basic import ScalarType
    from pytensor.tensor.type import TensorType


@dataclass
class GraphFunction:
    """A graph, ready to be run from the function being generated.

    Get one from `Codegen.graph_function`, then call `emit_call` to emit the code that
    runs it."""

    #: the graph, with the decision for each of its nodes (`planner.PlannedGraph`)
    planned: PlannedGraph
    #: prefix for the names of the LLVM functions made for its nodes
    name: str
    #: the values of the graph's constants (value id -> Array or IR value)
    constants: dict[ValueId, Array | ir.Value]
    #: for each value a node produces, how the node produces it (value id -> `Output`)
    produced_by: dict[ValueId, Output] = field(default_factory=dict)
    #: the contents of each array constant, a constant of the module (value id ->
    #: pointer)
    entries: dict[ValueId, ir.Value] = field(default_factory=dict)
    #: does a failure record the failing step in the error's path? Only for graphs the
    #: user built, whose steps are their nodes in the order of `fgraph.toposort()`: the
    #: program, a Scan's body, an OpFromGraph's graph. A failure in the others, such as
    #: a Blockwise's core, is one of the node running them.
    error_frames: bool = True
    _calls: int = 0

    @classmethod
    def bind(
        cls, cg: Codegen, planned: PlannedGraph, name: str, error_frames: bool = True
    ) -> GraphFunction:
        """Prepare the graph `planned` to be run from the function `cg` is building;
        `error_frames` as the field says.

        This emits code for the graph's constants at the current point, so call it
        before a loop that runs the graph, not inside the loop."""
        constants: dict[ValueId, Array | ir.Value] = {}
        entries = _bind_constants(
            cg, planned.constants, constants, planned.external_constants
        )
        produced_by = {
            value_id: output
            for step in planned.steps
            for value_id, output in zip(
                step.outputs, step.signature.outputs, strict=True
            )
        }
        return cls(planned, name, constants, produced_by, entries, error_frames)

    @property
    def nodes(self) -> list[Apply | None]:
        """The nodes of the graph, in the order they run."""
        return [step.node for step in self.planned.steps]

    def emit_call(
        self,
        cg: Codegen,
        inputs: Sequence[Array | ir.Value | None],
        outputs: Sequence[EmitterOutput | OutputDestination | None],
        profile: ir.Value | None = None,
        iteration: ir.Value | None = None,
    ) -> None:
        """Emit the code that runs the graph, into the function `cg` is building.

        Nodes with generated code are inlined; the others become calls of their
        kernels.

        * `inputs`: one value per graph input: an `Array` for a tensor (its layout must
          imply the layout the graph was prepared for), an IR value for a ScalarType,
          or None for a value without data. Inputs that are constants may be None.
        * `outputs`: per graph output, where it goes: an output handle of the op
          running the graph (its `TensorOutput` or `ScalarOutput`), an
          `OutputDestination` of the op's own, or None for a value without data.

        How each output gets its memory:

        * If the node computing it writes into memory it is given, the output's
          `allocate` is called before the graph runs. The node writes the result there
          directly if that memory has the layout it needs, else the result is copied
          there afterwards.
        * If the node allocates the memory itself, it allocates directly into the
          output's slot where the output takes that (`slot_for_new_memory`).
        * Otherwise the output's `assign` (or `set`, for a scalar) is called with the
          result after the graph has run.

        Every output's `finish` is called last, after all outputs were produced. Until
        then the graph's inputs may still be read, so outputs must not overwrite them
        before `finish`.

        Memory that kernels allocate inside the graph is released right after the last
        step that may read it (`Buffer.free_after`). Memory a graph output may be in is
        released when the innermost `scratch_scope` ends: use the results before
        that.

        The graph's buffers of a fixed size are in its frames, which get their memory
        here (`Codegen.frame`). Where in the frames each buffer is, the plan says
        (`PlannedGraph.memory`).

        `profile`: a pointer to the profile counters, if profiling.

        `iteration`: the iteration (i64) of the loop that runs the graph, if one does,
        such as a Scan's: the frame of the node running the loop takes it when a step
        fails. A loop of a Blockwise over its core passes the batch index:

            core.emit_call(cg, args, rows, iteration=batch_index)
        """
        planned = self.planned
        b = cg.b
        destinations = [
            out.destination if isinstance(out, TensorOutput | ScalarOutput) else out
            for out in outputs
        ]
        values: dict[ValueId, Array | ir.Value] = dict(self.constants)
        for value_id, v in zip(planned.in_ids, inputs, strict=True):
            if v is not None and value_id not in values:
                values[value_id] = v

        # Where the steps produce graph outputs directly: into memory the output
        # provides, if it has the layout the step needs, or into the output's slot, if
        # it takes new memory of the step's layout. A value that is several outputs
        # is produced directly into the first one's. The others are copied or assigned
        # to their outputs after the graph ran.
        targets: dict[ValueId, Array | Slot] = {}
        target_of: dict[ValueId, int] = {}  # value id -> the output whose target it is
        given: dict[int, Array] = {}  # output -> the memory it provides
        for k, (value_id, out) in enumerate(
            zip(planned.out_ids, destinations, strict=True)
        ):
            produced = self.produced_by.get(value_id)
            if out is None or produced is None or value_id in target_of:
                continue
            target: Array | Slot | None = None
            if produced.passing is Passing.CALLER_BUFFER:
                shape = [b.i64(n) for n in produced.tensor.fixed_shape]
                given[k] = out.allocate(shape)
                if _writes_into(given[k], produced):
                    target = given[k]
            elif (
                produced.passing is Passing.CALLEE_SLOT and not produced.aliased_inputs
            ):
                target = out.slot_for_new_memory(produced.tensor)
            if target is not None:
                targets[value_id] = target
                target_of[value_id] = k

        frames = {
            frame: cg.frame(nbytes, stack=frame is Frame.STACK)
            for frame, nbytes in planned.memory.frame_bytes.items()
            if nbytes
        }
        memory: dict[ValueId, ir.Value] = {}
        for value_id in planned.memory.created_for:
            place = planned.memory.place_in_frame(value_id)
            if place is not None:
                frame, offset = place
                memory[value_id] = b.gep_bytes(frames[frame], offset)
        # The buffers kernels allocate are released after the last step that may read
        # them; those a graph output may be in, when the scope ends.
        release_after: dict[int, list[ValueId]] = {}
        for value_id, buffer_id in planned.memory.created_for.items():
            buffer = planned.memory.buffers[buffer_id]
            if buffer.kind is BufferKind.ALLOCATED and buffer.free_after is not None:
                release_after.setdefault(buffer.free_after, []).append(value_id)

        name = self.name if self._calls == 0 else f"{self.name}{self._calls}"
        self._calls += 1
        _emit_steps(
            cg,
            name,
            planned.steps,
            values,
            targets,
            memory=memory,
            release_after=release_after,
            profile=profile,
            error_frames=self.error_frames,
            iteration=iteration,
        )

        for k, (value_id, out) in enumerate(
            zip(planned.out_ids, destinations, strict=True)
        ):
            if out is None:
                continue
            if target_of.get(value_id) == k:
                continue  # produced directly in the output
            value = values[value_id]
            if not isinstance(value, Array):
                if isinstance(out, ScalarDestination):
                    out.set(value)
                else:
                    # a ScalarType result into a 0-d array (a Blockwise core's, whose
                    # op makes a ScalarType where the Blockwise makes a tensor)
                    out.allocate([]).store(b, value)
            elif k in given:
                given[k].copy_from(cg, value)
            else:
                out.assign(value)
        for out in destinations:
            if out is not None:
                out.finish()


def build_graph_function(
    unit: KernelModule,
    name: str,
    planned: PlannedGraph,
    in_types: Sequence[Type],
    in_layouts: Sequence[Layout | None],
    outputs: Sequence[Output],
    profile: bool = False,
) -> NodeFunction:
    """Build an LLVM function in `unit` that runs the graph `planned` (the program's
    top level). The kernels it calls and its array constants go into `unit`'s link
    table.

    The function has the same kind of signature as a node's function, but is not
    inlined: the program's kernel wrapper calls it.

    * `in_types`, `in_layouts`: the type of each graph input (tensors only), and the
      layout the graph was prepared for;
    * `outputs`: one `Output` per graph output: memory the caller provides
      (`CALLER_BUFFER`), or new memory the function returns (`CALLEE_SLOT`);
    * `profile`: give the module the profile counters, an exported global `PROFILE`
      of `PROFILE_ITEMS + len(planned.steps)` uint64 values, zero at first, which the
      code adds the time of each step to while profiling is on (`PROFILE_ON`);

    The returned `NodeFunction` also says where the array constants are in the link
    table (`constants`)."""
    in_reprs: list[TensorRepr] = []
    for t, layout in zip(in_types, in_layouts, strict=True):
        representation = repr_of(t, layout)
        if not isinstance(representation, TensorRepr):
            raise NotImplementedError(f"function inputs can't be {representation}")
        in_reprs.append(representation)
    for output in outputs:
        if not output.is_tensor or output.aliased_inputs:
            raise NotImplementedError(f"function outputs can't be {output}")
    signature = Signature(tuple(in_reprs), tuple(outputs))
    bound: list[GraphFunction] = []

    def body(
        cg: Codegen,
        inputs: list[EmitterInput],
        destinations: list[OutputDestination | None],
    ) -> None:
        graph = GraphFunction.bind(cg, planned, name)
        cells = (
            cg.b.global_zeros(
                PROFILE, 8 * (PROFILE_ITEMS + len(planned.steps)), exported=True
            )
            if profile
            else None
        )
        graph.emit_call(cg, inputs, destinations, profile=cells)
        bound.append(graph)

    # (not inlined: the program's kernel wrapper calls it)
    function = function_of(unit, name, in_types, signature, body, inline=False)
    function.constants = bound[0].entries
    return function


# ------------------------------------------------------------------ emitting the steps
#
# The machinery `GraphFunction.emit_call` uses: it emits the steps of a graph one after
# the other (`_emit_steps`). For each step it calls the step's function, which is
# inlined: either the node's generated code, or a call of the step's kernel. Where the
# steps' results go:
#
# * a result the step writes into memory it is given goes into memory a graph output
#   provides (its target, e.g. a row of a Scan's buffer) if that memory has the layout
#   the step needs, else into its buffer in one of the graph's frames
#   (planning/memory.py), or, for a buffer of a graph output or of a size only known
#   when running, into a temporary of its own;
# * a result the step allocates itself goes straight into a graph output's slot if the
#   output takes it (its target, `OutputDestination.slot_for_new_memory`), else into
#   a slot of our own, whose memory the `ReleaseTable` frees;
# * views and scalars are read back from the step's output slots;
# * 0-d constants are written into the code.


#: the cells of a profile (`_emit_steps`'s `profile`): profiling on (nonzero),
#: number of calls, then nanoseconds per step
PROFILE_ON, PROFILE_CALLS, PROFILE_ITEMS = 0, 1, 2
#: the program module's global of profile counters (`build_graph_function`)
PROFILE = "profile"


def _writes_into(memory: Array, output: Output) -> bool:
    """Can a step write its output `output`, passed in a caller buffer, straight into
    `memory`? If `memory`'s layout implies the one the step needs."""
    tensor = output.tensor
    return memory.layout.implies(tensor.layout, tensor.shape, memory.itemsize)


@dataclass
class _SlotRead:
    """A result to read back from a step's output slot after the step ran."""

    value_id: ValueId
    slot: Slot
    output: Output


class ReleaseTable:
    """The memory that the steps of one run of a graph allocate, until it is freed.

    `_emit_steps` makes one per run of a graph. A result that a step allocates into a
    slot of our own (not a graph output's) gets an entry before the step runs: a pointer
    to the slot (`hold`). The step writes the slot's owner and flags also when it fails,
    so an entry always says what to free. The memory is freed after the last step that
    may read it (`release`, at the plan's `Buffer.free_after`). If a step fails, one
    loop over the table frees every entry (`release_all`); freeing them one by one there
    would emit, at every step, the release of every entry held at that point. What is
    still held after the last step, memory a graph output may be in, is freed when the
    enclosing `scratch_scope` ends (`release_later`).

    For example, if step 0 allocates `y` and step 2 is the last to read it: `hold(y,
    slot)` before step 0, `release(y)` after step 2."""

    cg: Codegen
    #: the table: one slot pointer per entry, null once released; None without entries
    table: ir.Value | None
    #: the slot of each value held, and its entry in the table
    held: dict[ValueId, tuple[int, Slot]]
    #: entries given out so far
    used: int

    def __init__(self, cg: Codegen, capacity: int):
        b = cg.b
        self.cg, self.held, self.used = cg, {}, 0
        self.table = None
        if capacity:
            t = ir.Type.array(ir.ptr, capacity)
            self.table = b.alloca(t)
            b.store(b.zero(t), self.table)

    def hold(self, value_id: ValueId, slot: Slot) -> None:
        """Free what `slot` holds when `value_id` is released, or the run fails."""
        assert self.table is not None
        b = self.cg.b
        b.store(slot.pointer, b.gep(ir.ptr, self.table, self.used))
        self.held[value_id] = (self.used, slot)
        self.used += 1

    def release(self, value_id: ValueId) -> None:
        """Free what the slot of `value_id` holds, if it is held."""
        entry = self.held.pop(value_id, None)
        if entry is None:
            return
        assert self.table is not None
        b = self.cg.b
        k, slot = entry
        slot.release(b, self.cg.ctx)
        b.store(b.null(), b.gep(ir.ptr, self.table, k))

    def release_all(self) -> None:
        """Free every entry still held, for a run that fails here."""
        if not self.used:
            return
        assert self.table is not None
        b = self.cg.b
        with b.loop(b.i64(self.used)) as i:
            p = b.load(ir.ptr, b.gep(ir.ptr, self.table, i))
            with b.if_(b.ne(p, b.null())):
                # (owner and flags come first: any slot reads like a 0-d one)
                Slot(p, 0).release(b, self.cg.ctx)

    def release_later(self) -> None:
        """Free what is still held when the innermost `scratch_scope` ends."""
        for _, slot in self.held.values():
            self.cg.release_later(slot)
        self.held.clear()


def _bind_constants(
    cg: Codegen,
    constants: Mapping[ValueId, tuple[TensorType | ScalarType, Any]],
    values: dict[ValueId, Array | ir.Value],
    external: Collection[ValueId] = (),
) -> dict[ValueId, ir.Value]:
    """Values of `constants` ({value id: (type, ndarray)}): 0-d ones folded into the
    code, arrays constants of the module (`LinkTable.array`), in their memory order
    (`Layout.of_const`; equal ones share their memory). The arrays `external`
    (`PlannedGraph.external_constants`) aren't copied into the module: the code reads
    numpy's memory, whose address it loads from the link table (`LinkTable.external`).
    Returns {value id: pointer to the contents} of the arrays."""
    b = cg.b
    entries: dict[ValueId, ir.Value] = {}
    for value_id, (t, data) in constants.items():
        representation = repr_of(t)
        data = np.asarray(data, dtype=t.dtype)
        scalar_type = element_type(t)
        if isinstance(representation, ScalarRepr) or data.ndim == 0:
            value = constant(b, scalar_type, data.item())
            if isinstance(representation, ScalarRepr):
                values[value_id] = value
            else:
                slot = b.alloca(memory_type(scalar_type))
                store(b, scalar_type, value, slot)
                values[value_id] = Array.c(scalar_type, slot, [], [])
        else:
            layout = Layout.of_const(data)
            if value_id in external:
                arr = data
                entries[value_id] = cg.links.external(cg, data)
            else:
                order = list(layout.order)
                memory = np.ascontiguousarray(data.transpose(order))
                arr = memory.transpose(np.argsort(order))
                entries[value_id] = cg.links.array(cg, memory)
            values[value_id] = Array(
                scalar_type,
                entries[value_id],
                [b.i64(n) for n in arr.shape],
                [b.i64(st) for st in arr.strides],
                layout,
            )
    return entries


def _emit_steps(
    cg: Codegen,
    name: str,
    steps: Sequence[Step],
    values: dict[ValueId, Array | ir.Value],
    targets: Mapping[ValueId, Array | Slot],
    memory: Mapping[ValueId, ir.Value] | None = None,
    release_after: Mapping[int, Sequence[ValueId]] | None = None,
    profile: ir.Value | None = None,
    error_frames: bool = True,
    iteration: ir.Value | None = None,
) -> None:
    """Emit the steps `steps` (`planner.Step`, in order) into the function
    being built in `cg`: each node's function is called (and inlined), or its kernel.

    * `values`: value id -> Array (tensors) or value (scalars); must hold every value
      the steps read but don't produce, with the layouts they were planned for; filled
      with what they produce;
    * `targets`: value id -> where a step produces the value directly: memory (an
      Array) for a value written into given memory, a slot for one the step allocates;
    * `memory`: {value id: pointer}: where the other values written into given memory
      go, their buffers in the graph's frames; others get temporary memory of their
      own;
    * `release_after`: {step: value ids}: the values whose memory the steps allocate,
      to free right after that step, because no later step reads them;
    * `profile`: a pointer to the profile cells (`PROFILE_*`): while profiling is
      on, each step's wall time is added to its cell;
    * `error_frames`, `iteration`: what a failing step records in the error's path
      (`GraphFunction.error_frames`, `GraphFunction.emit_call`).

    The memory steps allocate into slots of our own that isn't freed after a step is
    freed when the enclosing `scratch_scope` ends, or here if a step fails
    (`ReleaseTable`)."""
    b = cg.b
    ctx = cg.ctx
    release_after = release_after or {}
    layouts: dict[ValueId, Layout] = {}  # of what the steps produced
    releases = ReleaseTable(
        cg,
        sum(
            1
            for step in steps
            for value_id, output in zip(
                step.outputs, step.signature.outputs, strict=True
            )
            if output.passing is Passing.CALLEE_SLOT and value_id not in targets
        ),
    )
    if profile is not None:
        cells = profile
        profiling = b.ne(b.load(ir.i64, cells), b.i64(0))
        with b.if_(profiling):
            b.rt_counter_add(b.gep(ir.i64, cells, PROFILE_CALLS), b.i64(1))
        start = b.alloca(ir.i64)
    for n, step in enumerate(steps):
        signature = step.signature
        results = list(zip(step.outputs, signature.outputs, strict=True))
        for value_id, output in results:
            if output.layout is not None:
                layouts[value_id] = output.layout
        function = node_function(
            cg.unit,
            f"{name}_n{n}",
            step,
            parallel=cg.parallel,
            module=cg.unit.own_modules[step] if step.own_module else None,
        )
        args: list[ir.Value] = [ctx]
        for value_id, representation in zip(
            step.arguments, signature.inputs, strict=True
        ):
            if value_id not in values:
                raise ValueError(
                    f"{name}: {step.description} reads a value that isn't computed yet"
                )
            value = values[value_id]
            if not isinstance(value, Array):
                args.append(value)
                continue
            if not isinstance(representation, TensorRepr):
                raise TypeError(f"{step.description}: an array for {representation}")
            if not value.layout.implies(
                representation.layout, representation.shape, value.itemsize
            ):
                raise AssertionError(
                    f"{name}: {step.description} was planned for an input with layout "
                    f"{representation.layout}, got {value.layout}"
                )
            args.append(value.pack(b, representation))

        scalar_reads: list[tuple[ValueId, ir.Value, ir.Type]] = []
        slot_reads: list[_SlotRead] = []
        for value_id, output in results:
            if output.is_absent:
                continue
            target = targets.get(value_id)
            if output.passing is Passing.CALLER_BUFFER:
                tensor = output.tensor
                if isinstance(target, Array):
                    array = target
                else:
                    # a temporary, packed in the declared layout (C implies any)
                    layout = (
                        tensor.layout
                        if tensor.layout.fully_packed(tensor.shape)
                        else None
                    )
                    if memory is not None and value_id in memory:
                        lengths = [b.i64(m) for m in tensor.fixed_shape]
                        array = Array.packed(
                            b, tensor.scalar_type, memory[value_id], lengths, layout
                        )
                    else:
                        array = cg.temporary(
                            tensor.scalar_type, list(tensor.fixed_shape), layout
                        )
                values[value_id] = array
                args.append(array.pack(b, tensor))
            elif isinstance(output.representation, ScalarRepr):
                scalar_ir_type = ir_type(output.representation)
                pointer = b.alloca(scalar_ir_type)
                args.append(pointer)
                scalar_reads.append((value_id, pointer, scalar_ir_type))
            else:
                if isinstance(target, Slot):
                    slot = target
                else:
                    slot = Slot.alloca(b, output.tensor.ndim)
                    if output.passing is Passing.CALLEE_SLOT:
                        # a result that goes nowhere else is a temporary: if new
                        # memory, it is scratch memory (a view holds nothing)
                        slot.want_scratch(b)
                        releases.hold(value_id, slot)
                args.append(slot.pointer)
                slot_reads.append(_SlotRead(value_id, slot, output))

        if profile is not None:
            with b.if_(profiling):
                b.store(b.rt_clock_ns(), start)
        rc = b.call(function.function, args)
        assert rc is not None  # (it returns an i32)
        if profile is not None:
            with b.if_(profiling):
                b.rt_counter_add(
                    b.gep(ir.i64, cells, PROFILE_ITEMS + n),
                    b.sub(b.rt_clock_ns(), b.load(ir.i64, start)),
                )
        with b.if_(b.ne(rc, 0)):
            if error_frames:
                b.rt_error_frame(ctx, n)
            if iteration is not None or not error_frames:
                b.rt_error_iteration(
                    ctx, b.i64(-1) if iteration is None else iteration, not error_frames
                )
            releases.release_all()
            b.ret(rc)

        for value_id, pointer, scalar_ir_type in scalar_reads:
            values[value_id] = b.load(scalar_ir_type, pointer)
        for read in slot_reads:
            tensor = read.output.tensor
            array = read.slot.read(
                b, tensor.scalar_type, list(tensor.shape), layouts.get(read.value_id)
            )
            values[read.value_id] = array
            if read.output.aliased_inputs:
                sources = [
                    values[step.arguments[a]]
                    for a in signature.alias_arguments(read.output)
                ]
                sure = read.output.passing is Passing.VIEW
                _maybe_view(b, array, sources, None if sure else read.slot)
        for value_id in release_after.get(n, ()):
            releases.release(value_id)
    releases.release_later()


def _maybe_view(
    b: ir.Builder, a: Array, sources: Sequence[Array | ir.Value], slot: Slot | None
) -> None:
    """Remember that `a` may be a view of an input of the graph.

    `a` was returned through `slot` by a node that may return a view of `sources`
    (some of its inputs). If all of `sources` lie in the memory of the same graph input,
    `a` may too: `a.base` is set to that input. `a.base_if` is set to whether it really
    is, which only the run time may know: when the slot holds nothing to free (a view
    sets no out-bit in the slot's flags, new memory does). `slot` is None for a result
    that is always a view (`Passing.VIEW`): then `a` is in that input's memory
    wherever its sources are, and code that hands it on needs no copy."""
    bases = {s.base if isinstance(s, Array) else None for s in sources}
    if len(bases) != 1 or None in bases:
        return
    really = None if slot is None else b.not_(slot.owns(b))
    for s in sources:
        if isinstance(s, Array) and s.base_if is not None:
            really = s.base_if if really is None else b.and_(really, s.base_if)
    a.base, a.writable, a.base_if = bases.pop(), False, really


__all__ = [
    "PROFILE_CALLS",
    "PROFILE_ITEMS",
    "PROFILE_ON",
    "GraphFunction",
    "build_graph_function",
]
