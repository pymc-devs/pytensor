"""Scalar ops: one emitter per PyTensor scalar op class.

An emitter gets the builder, the arguments as (value, ScalarType) pairs and the output
types PyTensor computed, and returns the output values. Most ops compute in the output
type: `nums(b, args, out)` gives the arguments as `Num`s of that type, whose operators pick
the instructions.

* `registry`: `llvm_scalar`, `scalar_supported`, `register` and the helpers emitters
  are written with;
* `basic`: arithmetic, comparisons, logic and conversions;
* `math`: math functions (`gamma`: GammaLn and Psi);
* `composite`: Composite and ScalarLoop;
* `node`: a scalar op as a node of its own, outside an Elemwise.
"""

from pytensor.link.llvm.dispatch.scalar import basic, composite, math, node
from pytensor.link.llvm.dispatch.scalar.registry import (
    conv,
    emit_scalar,
    floats_only,
    graph_supported,
    llvm_scalar,
    nums,
    register,
    scalar_supported,
)


__all__ = [
    "conv",
    "emit_scalar",
    "floats_only",
    "graph_supported",
    "llvm_scalar",
    "nums",
    "register",
    "scalar_supported",
]
