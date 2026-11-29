"""The function of one node: unpacks its arguments into what its emitter gets
(interface.py), and calls the emitter, or the existing implementation it calls
instead (dispatch/fallback.py), or the module of its own the node is compiled in."""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pytensor.graph.basic import Apply
from pytensor.link.llvm.codegen.array import Array
from pytensor.link.llvm.codegen.context import Codegen
from pytensor.link.llvm.codegen.destination import (
    OutputDestination,
    ProvidedDestination,
    ScalarDestination,
    SlotDestination,
)
from pytensor.link.llvm.codegen.interface import (
    EmitterInput,
)
from pytensor.link.llvm.codegen.num import constant, store
from pytensor.link.llvm.codegen.types import ir, ir_type, memory_type
from pytensor.link.llvm.layout import Layout
from pytensor.link.llvm.planning.signature import (
    Output,
    Passing,
    Signature,
    destroyed_inputs,
    node_signature,
    skipped_inputs,
    view_inputs,
)
from pytensor.link.llvm.registry import node_emit
from pytensor.link.llvm.types import (
    NoneRepr,
    ScalarRepr,
    TensorRepr,
    element_type,
    is_absent,
    repr_of,
)


if TYPE_CHECKING:
    from pytensor.link.llvm.codegen.call import LinkTable
    from pytensor.link.llvm.codegen.kernel_module import KernelModule
    from pytensor.link.llvm.planning.plan import ValueId


@dataclass
class NodeFunction:
    function: ir.Function
    signature: Signature
    #: its link table (call.py): the config to call it with, or None
    links: LinkTable | None = None
    #: of a graph's function: where its array constants are in the link table
    #: ({value id: entry})
    constants: dict[ValueId, int] = field(default_factory=dict)
    #: of a node's function: the outputs it puts into scratch memory of the code around
    #: it (the rest of its new outputs are runtime buffers)
    in_scratch: frozenset[int] = frozenset()


def param_types(signature: Signature) -> list[ir.Type]:
    """The LLVM parameter types of a function with `signature`: the call context and
    the config, then one per input and output with data.

    Used to declare node functions and the functions of whole graphs. A caller buffer
    is passed as the array itself, for example `{ptr, [1 x i64], [0 x i64]}`; other
    outputs as a pointer to their slot or scalar."""
    inputs = [ir_type(r) for r in signature.inputs if not isinstance(r, NoneRepr)]
    outputs = [_output_type(o) for o in signature.outputs if not o.is_absent]
    return [ir.ptr, ir.ptr, *inputs, *outputs]


def _output_type(output: Output) -> ir.Type:
    if output.passing is Passing.CALLER_BUFFER:
        return ir_type(output.tensor)
    return ir.ptr


def _debug_name(node: Apply) -> str:
    """The name of the function of `node` in debug information: the node with the names
    of its inputs (shortened). An OpFromGraph is named after the nodes inside it."""
    from pytensor.compile.builders import FinalizedOpFromGraph, OpFromGraph

    if isinstance(node.op, OpFromGraph) and not isinstance(
        node.op, FinalizedOpFromGraph
    ):
        text = "unit: " + ", ".join(str(n) for n in node.op.fgraph.toposort())
    else:
        text = str(node)
    return text if len(text) <= 200 else text[:197] + "..."


def node_function(
    unit: KernelModule,
    name: str,
    node: Apply,
    signature: Signature,
    scratch_outputs: Collection[int] = frozenset(),
    parallel: bool | None = None,
    exported: bool = False,
    module: KernelModule | None = None,
) -> NodeFunction:
    """Build the LLVM function of `node` in `unit`, always inlined unless `exported`:
    its parameters from `signature` (`node_signature`), its body the node's code (its
    emitter's, or a call of an existing implementation: `emit_node`).

    * `scratch_outputs`: positions of the outputs that are temporaries of the code
      around it: they go into its scratch memory instead of runtime buffers, unless a
      kernel allocates them into their slot (`NodeFunction.in_scratch` says which do);
    * `parallel`: may its loops run in parallel? (None: as `unit`'s options say; the
      code around it passes False inside a parallel loop);
    * `exported`: the function is exported instead, for the code of other modules to
      call (`kernel.build_own_module`), and not forced inline;
    * `module`: the module the node's code is compiled in, if it is one of its own:
      the function calls that module's exported node function with its own
      parameters.
    """
    function = unit.module.function(
        name,
        param_types(signature),
        ir.i32,
        exported=exported,
        inline=ir.Inline.Default if exported else ir.Inline.Always,
        debug_name=_debug_name(node),
    )
    b = function.builder()
    params = iter(function.params)
    ctx, config = next(params), next(params)
    cg = Codegen(b, ctx, config, unit, name=name, parallel=parallel)
    if module is not None:
        _call_own_module(cg, module, signature, list(params))
        return NodeFunction(function, signature, unit.links)
    folded, writable = signature.folded_values, signature.writable
    scopes = _AliasScopes(b, name, node, signature, folded, writable)
    inputs = _inputs(cg, node, signature, folded, writable, params, scopes)
    destinations = _destinations(cg, signature, scratch_outputs, params, scopes)
    # (the scratch memory taken inside is freed before the function returns)
    with cg.scratch_scope(function=True):
        emit_node(cg, node, signature, inputs, destinations)
    if not b.terminated:
        b.ret(0)
    # (a kernel that allocates an output into its slot makes it a runtime buffer)
    in_scratch = frozenset(
        j
        for j, destination in enumerate(destinations)
        if isinstance(destination, SlotDestination) and destination.in_scratch_memory
    )
    return NodeFunction(function, signature, unit.links, in_scratch=in_scratch)


def emit_node(
    cg: Codegen,
    node: Apply,
    signature: Signature,
    inputs: list[EmitterInput],
    outputs: list[OutputDestination | None],
) -> None:
    """Generate `node`'s code, given output handles (interface.py): its emitter's, if
    it supports the node, else the fallback emitter's (dispatch/fallback.py)."""
    from pytensor.link.llvm.codegen.interface import ScalarOutput, TensorOutput

    handles: list[TensorOutput | ScalarOutput | None] = []
    for k, (destination, output) in enumerate(
        zip(outputs, signature.outputs, strict=True)
    ):
        if destination is None:
            handles.append(None)
        elif isinstance(destination, ScalarDestination):
            handles.append(ScalarOutput(destination))
        else:
            # (the inputs it may overwrite: those the signature lets it, with layouts
            # that give the output its own)
            aliased = output.aliased_inputs
            destroyed = tuple(i for i in destroyed_inputs(node, k) if i in aliased)
            handles.append(
                TensorOutput(
                    destination, output.tensor.layout, view_inputs(node, k), destroyed
                )
            )
    node_emit(node, cg, inputs, handles)
    stats = cg.unit.stats
    if (
        stats is not None
        and any(isinstance(h, TensorOutput) and h.overwrote for h in handles)
        and stats.first(node, "inplace")
    ):
        stats.inplace.append(str(node.op))
    if cg.b.terminated:
        return
    for k, destination in enumerate(outputs):
        if destination is not None:
            try:
                destination.finish()
            except ValueError as e:
                raise ValueError(f"{node.op}: output {k}: {e}") from None


def _call_own_module(
    cg: Codegen,
    module: KernelModule,
    signature: Signature,
    params: Sequence[ir.Value],
) -> None:
    """The body of the function of a step compiled in a module of its own: a call of
    that module's node function (`NODE`), which has the same parameters, through the
    link table. Its scratch memory is released after the call, also when it fails, as
    around a kernel."""
    from pytensor.link.llvm.codegen.call import linked
    from pytensor.link.llvm.codegen.kernel_module import NODE

    b = cg.b
    if module.signature != signature:
        raise AssertionError(
            f"{module.description}: its module was built for another signature"
        )
    index = cg.links.link_function(module, NODE)
    mark = b.rt_scratch_mark(cg.ctx)
    rc = b.call_ptr(linked(cg, index), [cg.ctx, linked(cg, index + 1), *params], ir.i32)
    assert rc is not None
    b.rt_scratch_release(cg.ctx, mark)
    b.ret(rc)


def build_node_function(
    unit: KernelModule,
    node: Apply,
    name: str,
    *,
    input_layouts: Sequence[Layout | None] | None = None,
    folded: Mapping[int, float] | None = None,
    writable: Collection[int] = frozenset(),
    provided: Sequence[Layout | None] | None = None,
) -> NodeFunction:
    """Build the function of `node` in `unit`, with the signature `node_signature`
    gives for these arguments (see there)."""
    signature = node_signature(
        node, input_layouts, folded=folded, writable=writable, provided=provided
    )
    return node_function(unit, name, node, signature)


class _AliasScopes:
    """What LLVM is told about aliasing. Every array the function writes (an output's
    new memory, an input it may overwrite) overlaps no other array of the function;
    inputs that are only read may overlap each other."""

    def __init__(
        self,
        b: ir.Builder,
        name: str,
        node: Apply,
        signature: Signature,
        folded: Collection[int],
        writable: Collection[int],
    ):
        self.b = b
        b.alias_domain(name)
        arguments = _argument_positions(node, folded)
        tensors = [
            position
            for position, representation in zip(
                arguments, signature.inputs, strict=True
            )
            if isinstance(representation, TensorRepr)
        ]
        self.read_only: list[str] = [f"i{k}" for k in tensors if k not in writable]
        self.written: list[str] = [f"i{k}" for k in tensors if k in writable] + [
            f"o{j}" for j, output in enumerate(signature.outputs) if output.is_tensor
        ]

    def mark(self, data: ir.Value, scope: str) -> None:
        """Mark the memory at `data` as the array `scope`."""
        if scope in self.read_only:
            self.b.mark_array(data, scope, self.written)
        else:
            self.b.mark_array(data, scope, self.others(scope))

    def others(self, scope: str) -> list[str]:
        return self.read_only + [w for w in self.written if w != scope]


def _argument_positions(node: Apply, folded: Collection[int]) -> list[int]:
    """Return the node input position of each argument."""
    skipped = skipped_inputs(node, folded)
    return [k for k in range(len(node.inputs)) if k not in skipped]


def _inputs(
    cg: Codegen,
    node: Apply,
    signature: Signature,
    folded: Mapping[int, float],
    writable: Collection[int],
    params: Iterator[ir.Value],
    scopes: _AliasScopes,
) -> list[EmitterInput]:
    """Return what the emitter gets for each input (interface.py)."""
    b = cg.b
    representations = iter(signature.inputs)
    inputs: list[EmitterInput] = []
    for position, var in enumerate(node.inputs):
        if is_absent(var.type):
            inputs.append(None)
        elif position in folded:
            scalar_type = element_type(var.type)
            value = constant(b, scalar_type, folded[position])
            if isinstance(repr_of(var.type), ScalarRepr):
                inputs.append(value)
            else:
                memory = b.alloca(memory_type(scalar_type))
                store(b, scalar_type, value, memory)
                inputs.append(Array.c(scalar_type, memory, [], []))
        else:
            representation, param = next(representations), next(params)
            if not isinstance(representation, TensorRepr):  # a ScalarType value
                inputs.append(param)
                continue
            array = Array.unpack(b, representation, param)
            array.base, array.writable = position, position in writable
            scopes.mark(array.data, f"i{position}")
            inputs.append(array)
    return inputs


def _destinations(
    cg: Codegen,
    signature: Signature,
    scratch_outputs: Collection[int],
    params: Iterator[ir.Value],
    scopes: _AliasScopes,
) -> list[OutputDestination | None]:
    """Return where each output goes, from its parameter."""
    destinations: list[OutputDestination | None] = []
    for j, output in enumerate(signature.outputs):
        if output.is_absent:
            destinations.append(None)
            continue
        param = next(params)
        representation = output.representation
        if isinstance(representation, ScalarRepr):
            destinations.append(
                ScalarDestination(cg, param, representation.scalar_type)
            )
        elif output.passing is Passing.CALLER_BUFFER:
            array = Array.unpack(cg.b, output.tensor, param)
            scopes.mark(array.data, f"o{j}")
            destinations.append(ProvidedDestination(cg, array))
        else:
            destinations.append(
                SlotDestination.for_output(
                    cg,
                    param,
                    output,
                    aliased_inputs=output.aliased_inputs,
                    in_scratch_memory=j in scratch_outputs,
                    alias_scopes=(f"o{j}", scopes.others(f"o{j}")),
                )
            )
    return destinations


__all__ = [
    "NodeFunction",
    "build_node_function",
    "node_function",
]
