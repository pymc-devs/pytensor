"""The function of one node: unpacks its arguments into what its emitter gets
(interface.py), and calls the emitter, or the existing implementation it calls
instead (dispatch/fallback.py), or the module of its own the node is compiled in."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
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
    from pytensor.graph.type import Type
    from pytensor.link.llvm.cache import CachedModule
    from pytensor.link.llvm.codegen.kernel_module import KernelModule
    from pytensor.link.llvm.planning.plan import Step, ValueId


@dataclass
class NodeFunction:
    function: ir.Function
    signature: Signature
    #: of a graph's function: its array constants ({value id: pointer to the contents})
    constants: dict[ValueId, ir.Value] = field(default_factory=dict)


def param_types(signature: Signature) -> list[ir.Type]:
    """The LLVM parameter types of a function with `signature`: the call context, then
    one per input and output with data.

    Used to declare node functions and the functions of whole graphs. A caller buffer
    is passed as the array itself, for example `{ptr, [1 x i64], [0 x i64]}`; other
    outputs as a pointer to their slot or scalar."""
    inputs = [ir_type(r) for r in signature.inputs if not isinstance(r, NoneRepr)]
    outputs = [_output_type(o) for o in signature.outputs if not o.is_absent]
    return [ir.ptr, *inputs, *outputs]


def _output_type(output: Output) -> ir.Type:
    if output.passing is Passing.CALLER_BUFFER:
        return ir_type(output.tensor)
    return ir.ptr


def _debug_name(unit: KernelModule, node: Apply) -> str | None:
    """The name of the function of `node` in debug information: the node with the names
    of its inputs (shortened). An OpFromGraph is named after the nodes inside it. None
    without debug information (`CodegenOptions.debug_info`), where nothing uses it."""
    from pytensor.compile.builders import FinalizedOpFromGraph, OpFromGraph

    if not unit.options.debug_info:
        return None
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
    step: Step,
    parallel: bool | None = None,
    exported: bool = False,
    module: KernelModule | CachedModule | None = None,
) -> NodeFunction:
    """Build the LLVM function of the node of `step` in `unit`, always inlined unless
    `exported`: its parameters from the step's signature, its body the node's code (its
    emitter's, or a call of an existing implementation: `emit_node`), generated as
    the step says.

    * `parallel`: may its loops run in parallel? (None: as `unit`'s options say; the
      code around it passes False inside a parallel loop);
    * `exported`: the function is exported instead, for the code of other modules to
      call (`kernel.build_own_module`), and not forced inline;
    * `module`: the module the node's code is compiled in, if it is one of its own:
      the function calls that module's exported node function with its own
      parameters.
    """
    node, signature = step.node, step.signature
    if module is not None:
        function = _declare(
            unit, name, signature, exported, _debug_name(unit, node) or name
        )
        params = function.params
        cg = Codegen(
            function.builder(), params[0], unit, name=name, origin=str(node.op)
        )
        _call_own_module(cg, module, signature, params[1:])
        return NodeFunction(function, signature)

    def body(
        cg: Codegen,
        inputs: list[EmitterInput],
        destinations: list[OutputDestination | None],
    ) -> None:
        emit_node(cg, step, inputs, destinations)

    return function_of(
        unit,
        name,
        [var.type for var in node.inputs],
        signature,
        body,
        parallel=parallel,
        exported=exported,
        debug_name=_debug_name(unit, node),
        origin=str(node.op),
        step=step,
    )


def function_of(
    unit: KernelModule,
    name: str,
    input_types: Sequence[Type],
    signature: Signature,
    body: Callable[[Codegen, list[EmitterInput], list[OutputDestination | None]], None],
    *,
    parallel: bool | None = None,
    exported: bool = False,
    inline: bool = True,
    debug_name: str | None = None,
    origin: str = "",
    step: Step | None = None,
) -> NodeFunction:
    """Build an LLVM function with `signature` in `unit` (a node's, or a whole graph's:
    graph.build_graph_function), for inputs of `input_types`, whose code `body(cg,
    inputs, destinations)` generates, given the inputs as emitters get them and where
    each output goes. The arguments are as for `node_function`; `inline`: always
    inlined unless exported; `origin`: the node its error sites name; `step`: the step
    whose node's code `body` generates (`Codegen.step`)."""
    function = _declare(unit, name, signature, exported, debug_name or name, inline)
    b = function.builder()
    params = iter(function.params)
    cg = Codegen(
        b, next(params), unit, name=name, parallel=parallel, origin=origin, step=step
    )
    folded, writable = signature.folded_values, signature.writable
    scopes = _AliasScopes(b, name, input_types, signature, folded, writable)
    inputs = _inputs(cg, input_types, signature, folded, writable, params, scopes)
    destinations = _destinations(cg, signature, params, scopes)
    # (the scratch memory taken inside is freed before the function returns)
    with cg.scratch_scope(function=True):
        body(cg, inputs, destinations)
    if not b.terminated:
        b.ret(0)
    return NodeFunction(function, signature)


def _declare(
    unit: KernelModule,
    name: str,
    signature: Signature,
    exported: bool,
    debug_name: str,
    inline: bool = True,
) -> ir.Function:
    """The function with `signature`, always inlined if `inline` and not `exported`."""
    always = inline and not exported
    return unit.module.function(
        name,
        param_types(signature),
        ir.i32,
        exported=exported,
        inline=ir.Inline.Always if always else ir.Inline.Default,
        debug_name=debug_name,
    )


def emit_node(
    cg: Codegen,
    step: Step,
    inputs: list[EmitterInput],
    outputs: list[OutputDestination | None],
) -> None:
    """Generate the code of the node of `step`, given output handles (interface.py):
    its emitter's, or the fallback emitter's (dispatch/fallback.py), as the step says
    (`Step.generated`)."""
    from pytensor.link.llvm.codegen.interface import ScalarOutput, TensorOutput

    node, signature = step.node, step.signature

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
    node_emit(step, cg, inputs, handles)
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
    module: KernelModule | CachedModule,
    signature: Signature,
    params: Sequence[ir.Value],
) -> None:
    """The body of the function of a step compiled in a module of its own: a call of
    that module's node function (`NODE`), which has the same parameters, by its
    symbol (the two modules are linked into one package)."""
    from pytensor.link.llvm.codegen.kernel_module import NODE

    b = cg.b
    if module.signature != signature:
        raise AssertionError(
            f"{module.description}: its module was built for another signature"
        )
    callee = cg.module.external(module.symbol(NODE), param_types(signature), ir.i32)
    rc = b.call(callee, [cg.ctx, *params])
    assert rc is not None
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
    """Build the function of `node` in `unit`, outside a graph: for tests, and for
    compiling one node (`kernel.compile_node`). A planner of its own makes its step
    for `unit`'s options (`Planner.step`, see `node_signature` for the arguments),
    and plans its inner graphs."""
    from pytensor.link.llvm.planning.planner import Planner

    planner = Planner(unit.options)
    values = planner.values
    step = planner.step(
        node,
        [values.new(var.type) for var in node.inputs],
        [values.new(var.type) for var in node.outputs],
        input_layouts or [None] * len(node.inputs),
        folded=folded,
        writable=writable,
        provided=provided,
    )
    return node_function(unit, name, step)


class _AliasScopes:
    """What LLVM is told about aliasing. Every array the function writes (an output's
    new memory, an input it may overwrite) overlaps no other array of the function;
    inputs that are only read may overlap each other.

    view_map redesign: views an op declares disjoint (the pieces of a Split) could be
    put in scopes of their own, so a node reading several pieces, or writing into one
    while reading another, would know they don't overlap."""

    def __init__(
        self,
        b: ir.Builder,
        name: str,
        input_types: Sequence[Type],
        signature: Signature,
        folded: Collection[int],
        writable: Collection[int],
    ):
        self.b = b
        b.alias_domain(name)
        arguments = _argument_positions(input_types, folded)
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


def _argument_positions(
    input_types: Sequence[Type], folded: Collection[int]
) -> list[int]:
    """Return the input position of each argument: not the folded constants, not the
    values without data."""
    return [
        k for k, t in enumerate(input_types) if k not in folded and not is_absent(t)
    ]


def _inputs(
    cg: Codegen,
    input_types: Sequence[Type],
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
    for position, t in enumerate(input_types):
        if is_absent(t):
            inputs.append(None)
        elif position in folded:
            scalar_type = element_type(t)  # type: ignore[arg-type]
            value = constant(b, scalar_type, folded[position])
            if isinstance(repr_of(t), ScalarRepr):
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
                    alias_scopes=(f"o{j}", scopes.others(f"o{j}")),
                    always_view=output.passing is Passing.VIEW,
                )
            )
    return destinations


__all__ = [
    "NodeFunction",
    "build_node_function",
    "node_function",
]
