"""The LLVM implementations of ops: what each op registers (`llvm_emit`, `llvm_layout`,
see registry.py). Importing this package registers them all; importing the registry
imports it.

* `scalar`: scalar ops (`gamma`: GammaLn and Psi);
* `elemwise`: Elemwise, scalar-op nodes, CAReduce;
* `fused`: FusedElemwise (indexed reads/writes and reductions in one loop);
* `subtensor`: Subtensor and IncSubtensor;
* `advanced`: gathers and scatters with integer index arrays;
* `basic`: Shape, Shape_i, MakeVector, Alloc, AllocEmpty, ARange, Reshape, Join,
  CheckAndRaise;
* `shape`: views (DimShuffle, type casts like ViewOp, SpecifyShape) and DeepCopyOp;
* `extra`: CumOp, ExtractDiag, Split;
* `dot`: Dot, generated for small products, by faer for large ones;
* `random`: random variables (draws from the call context's random state);
* `scan`: Scan as a generated loop;
* `blockwise`: Blockwise as a generated loop over the batch, running the core graph;
* `fallback`: how a node runs, where its emitter doesn't support it (`implementation_of`).

An OpFromGraph has no emitter: the planner plans its inner graph, and that plan is how
it runs (`planning.implementation.Graph`).
"""

from pytensor.link.llvm.dispatch import (
    advanced,
    basic,
    blockwise,
    dot,
    elemwise,
    extra,
    fused,
    random,
    scalar,
    scan,
    shape,
    subtensor,
)


scan.register()
