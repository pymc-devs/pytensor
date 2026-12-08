"""The keys of node modules (`Step.own_module`): what the code of a step compiled on
its own depends on (`module_key`).

Equal keys mean equal code. Within a program, the steps with the same key share one
module (`program._build`): each module is generated for its key alone, with a planner,
statistics and exception classes of its own, so it is right for every step with that
key. Across programs nothing is shared: each program is linked as a package of its own
(`pytensor_llvm.ir.compile_many`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pytensor.configdefaults import config
from pytensor.graph.basic import Constant
from pytensor.link.utils import cache_key_for_constant


if TYPE_CHECKING:
    from pytensor.link.llvm.codegen.kernel_module import CodegenOptions
    from pytensor.link.llvm.planning.plan import Step


#: Raise when the generated code changes in a way the keys don't see: a change of an
#: emitter, of the code around it, of the runtime.
EMITTER_VERSION = 1


def module_key(
    step: Step, options: CodegenOptions, opt_level: int
) -> tuple | None:
    """The key of the module of `step`, a step compiled on its own: what its code
    depends on. That is the op's key (`llvm_cache_key`), the types of the node's inputs
    and outputs, the values of its constant inputs, the step's signature (layouts,
    folded constants, writable inputs, how outputs are passed), the options of code
    generation (the target among them) and the optimization level. None if the op
    can't be cached."""
    # Imported here: the registry and codegen import each other, codegen first.
    from pytensor.link.llvm.registry import llvm_cache_key, type_cache_key

    node = step.node
    op_key = llvm_cache_key(node.op, node)
    if op_key is None:
        return None
    types = tuple(type_cache_key(var.type) for var in (*node.inputs, *node.outputs))
    if None in types:
        return None
    constants = tuple(
        cache_key_for_constant(var.data) if isinstance(var, Constant) else None
        for var in node.inputs
    )
    return (
        EMITTER_VERSION,
        op_key,
        types,
        constants,
        step.signature,
        options,
        opt_level,
        # numba kernels of nodes without an emitter are compiled with it
        config.numba__fastmath,
    )


__all__ = ["EMITTER_VERSION", "module_key"]
