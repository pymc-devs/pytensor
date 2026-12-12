"""Tensor optimizations addressing the ops in basic.py.

Notes
-----
There are two ways of broadcasting arrays:
second(x, y) == alloc(y, broadcast_shapes(x.shape, y.shape))

The second can be more efficient because x doesn't usually need to be computed when we only want its shape.
It may also allow other rewrites that don't try to modify x when it has multiple clients (for fear of duplicating computation).

However, the first one is easier to reason about.
Knowing we have such a graph allows to do certain rewrites such as "sinking" broadcasting operations below Elemwise.
The same rewrites with alloc would be more complicated as we would need to symbolically combine the shapes of each one.

As an example contrast rewriting the following two equivalent graphs

alloc(x, broadcast_shapes(x.shape, y.shape)) + alloc(y, broadcast_shapes(x.shape, y.shape)) -> x + y
second(y, x) + second(x, y) -> x + y

Theano developers (mostly) preferred to use the first form during canonicalization and introduce the second form later,
via rewrites like `local_second_to_alloc`, and using the `broadcast_like_elemwise` helper inside rewrites.
Many stabilize and stabilization rewrites refuse to be applied when a variable has multiple clients, so this is important.
"""

import logging
from collections.abc import Sequence

import numpy as np

from pytensor import compile, config
from pytensor.compile.aliasing import view_tree_set
from pytensor.compile.ops import ViewOp
from pytensor.graph import FunctionGraph, Op
from pytensor.graph.basic import Apply, Constant
from pytensor.graph.fg import Output
from pytensor.graph.rewriting.basic import (
    NodeProcessingGraphRewriter,
    NodeRewriter,
    Rewriter,
    copy_stack_trace,
    dfs_rewriter,
    in2out,
    node_rewriter,
    out2in,
)
from pytensor.graph.rewriting.db import RewriteDatabase
from pytensor.graph.rewriting.unify import OpPattern, OpPatternOpTypeType
from pytensor.raise_op import Assert, CheckAndRaise, assert_op
from pytensor.scalar import (
    AND,
    EQ,
    LE,
    NEQ,
    OR,
    XOR,
    Add,
    BinaryScalarOp,
    Cast,
    Identity,
    Mul,
    Second,
    Switch,
)
from pytensor.tensor import TensorLike
from pytensor.tensor.basic import (
    Alloc,
    AllocEmpty,
    ExtractDiag,
    Join,
    MakeVector,
    ScalarFromTensor,
    Split,
    TensorFromScalar,
    alloc,
    as_tensor_variable,
    atleast_Nd,
    cast,
    diagonal,
    get_scalar_constant_value,
    join,
    register_infer_shape,
    second,
    switch,
    tensor_copy,
    tile,
    zeros,
)
from pytensor.tensor.blas import Gemm, Gemv
from pytensor.tensor.elemwise import DimShuffle, Elemwise
from pytensor.tensor.exceptions import NotScalarConstantError
from pytensor.tensor.extra_ops import broadcast_arrays
from pytensor.tensor.math import Sum, add, eq, variadic_add
from pytensor.tensor.shape import Shape_i, shape_padleft, shape_tuple
from pytensor.tensor.subtensor import AdvancedIncSubtensor, IncSubtensor
from pytensor.tensor.type import DenseTensorType, TensorType
from pytensor.tensor.variable import TensorConstant, TensorVariable
from pytensor.utils import NoDuplicateOptWarningFilter


_logger = logging.getLogger("pytensor.tensor.rewriting.basic")
_logger.addFilter(NoDuplicateOptWarningFilter())


def broadcasted_by(x: TensorVariable, y: TensorVariable) -> bool:
    """Check whether x would be broadcasted by y in an Elemwise operation

    Parameters
    ----------
    x: TensorVariable
        The variable that may be broadcasted by y
    y: TensorVariable
        The variable that may broadcast x

    Returns
    -------
    broadcasted_by: bool
    """
    bx = x.type.broadcastable
    by = y.type.broadcastable
    bx_len = len(bx)
    by_len = len(by)
    if bx_len < by_len:
        return True
    bx = bx[bx_len - by_len :]
    return any(bx_dim and not by_dim for bx_dim, by_dim in zip(bx, by, strict=True))


def get_simplified_shape(x: TensorVariable, *, fgraph) -> tuple:
    """Return a simplified shape tuple for ``x``: shape_feature → static → ``x.shape``."""
    try:
        return fgraph.shape_feature.shape_tuple(x)
    except AttributeError:
        pass

    static_shape = x.type.shape
    if not any(d is None for d in static_shape):
        return static_shape

    return shape_tuple(x)


def get_simplified_broadcast_shape(first, *others, fgraph, batch_ndim=None) -> list:
    """Fold the shapes of ``first`` and ``others`` one axis at a time.

    On each axis, use the first constant nonbroadcastable length, if available.
    Otherwise use the first symbolic nonbroadcastable length, or one if all
    inputs broadcast on that axis. The fold assumes that nonbroadcastable lengths
    agree on each axis.

    Input order determines which expression supplies an extent when several
    inputs have the same priority. Pass the preferred shape source first to
    favor its symbolic nonbroadcastable lengths when no constant is available.

    With ``batch_ndim`` only the leading ``batch_ndim`` dimensions are folded and
    returned, so inputs may differ on their trailing (core) dimensions, as with
    ``Blockwise``. Otherwise all inputs must share ndim (the Elemwise contract).
    """
    if batch_ndim is None:
        batch_ndim = first.type.ndim

    inputs = (first, *others)
    shapes = {}
    broadcast_shape = []
    constant_types = Constant | int | np.integer
    for axis in range(batch_ndim):
        length = None
        for inp in inputs:
            if inp.type.broadcastable[axis]:
                continue
            if inp not in shapes:
                shapes[inp] = get_simplified_shape(inp, fgraph=fgraph)
            extent = shapes[inp][axis]
            if isinstance(extent, constant_types):
                length = extent
                break
            if length is None:
                length = extent
        broadcast_shape.append(1 if length is None else length)
    return broadcast_shape


def broadcast_like(
    value: TensorVariable | TensorLike | Sequence[TensorVariable | TensorLike],
    node: Apply,
    *,
    fgraph: FunctionGraph,
    batch_ndim: int,
    ref_input_idx: int | None = None,
    stack_trace: bool = False,
) -> TensorVariable | list[TensorVariable]:
    """Match replacement values to a node's output dtypes and batch shape.

    Each value is cast to match its corresponding output dtype. Missing leading
    batch axes are inserted as singleton axes. An ``Alloc`` expands batch axes
    where needed. The output type identifies possible expansions. The current
    inputs determine which expansions are needed and supply their lengths.
    This assumes compatible input shapes ("shape_unsafe").

    Parameters
    ----------
    value
        A single replacement for a single-output node, or one replacement per
        output in order. Replacements may be variables or constants.
    node
        The Elemwise or Blockwise node whose outputs the values replace.
    fgraph
        The function graph containing the node (used to simplify shapes).
    batch_ndim
        The number of leading axes to broadcast. Elemwise broadcasts all axes.
        Each Blockwise replacement supplies its own trailing core shape.
    ref_input_idx
        If given, ``node.inputs[ref_input_idx]`` is moved to the front when
        computing the broadcast shape. Its nonbroadcastable axes supply the
        symbolic lengths when no input supplies a constant length on those
        axes. Use this when the rewrite keeps a specific input, as in
        ``second(a, b) -> b`` with ``ref_input_idx=1``.
    stack_trace
        If ``True``, copy the stack trace from each corresponding output.
    """
    is_seq = isinstance(value, list | tuple)
    values = value if is_seq else (value,)

    batch_shape = None
    results = []

    for new, old in zip(values, node.outputs, strict=True):
        if not isinstance(new, TensorVariable):
            new = as_tensor_variable(new)
        old_type = old.type
        new_type = new.type
        if new_type.dtype != old_type.dtype:
            new = cast(new, old_type.dtype)
            new_type = new.type

        old_ndim = old_type.ndim
        core_ndim = old_ndim - batch_ndim
        missing_ndim = old_ndim - new_type.ndim
        new_batch_bcast = new_type.broadcastable
        old_batch_bcast = old_type.broadcastable
        if core_ndim:
            new_batch_bcast = new_batch_bcast[:-core_ndim]
            old_batch_bcast = old_batch_bcast[:batch_ndim]
        if missing_ndim:
            new_batch_bcast = (True,) * missing_ndim + new_batch_bcast

        # A length-one replacement axis needs an Alloc if a current input is
        # nonbroadcastable there. If the original output type guarantees
        # length one, we can skip that check.
        if new_batch_bcast != old_batch_bcast and any(
            new_bcast
            and not old_bcast
            # Check whether the difference comes from stale output shape info.
            and any(not inp.type.broadcastable[axis] for inp in node.inputs)
            for axis, (new_bcast, old_bcast) in enumerate(
                zip(new_batch_bcast, old_batch_bcast, strict=True)
            )
        ):
            if batch_shape is None:
                inputs = node.inputs
                if ref_input_idx is not None:
                    inputs = list(inputs)
                    inputs.insert(0, inputs.pop(ref_input_idx))
                batch_shape = get_simplified_broadcast_shape(
                    *inputs, fgraph=fgraph, batch_ndim=batch_ndim
                )
            if core_ndim:
                core_shape = get_simplified_shape(new, fgraph=fgraph)[-core_ndim:]
            else:
                core_shape = ()
            # Alloc also inserts any missing leading batch axes.
            new = alloc(new, *batch_shape, *core_shape)
        elif missing_ndim:
            # Missing batch axes are singleton, so a view is enough.
            new = shape_padleft(new, missing_ndim)

        if stack_trace:
            copy_stack_trace(old, new)
        results.append(new)

    return results if is_seq else results[0]


def broadcast_like_elemwise(
    value: TensorVariable | TensorLike | Sequence[TensorVariable | TensorLike],
    node: Apply,
    *,
    fgraph: FunctionGraph,
    ref_input_idx: int | None = None,
    stack_trace: bool = False,
) -> TensorVariable | list[TensorVariable]:
    """Match Elemwise outputs by broadcasting all axes of each replacement."""
    return broadcast_like(
        value,
        node,
        fgraph=fgraph,
        batch_ndim=node.outputs[0].type.ndim,
        ref_input_idx=ref_input_idx,
        stack_trace=stack_trace,
    )


def register_useless(
    node_rewriter: RewriteDatabase | NodeRewriter | str, *tags, **kwargs
):
    if isinstance(node_rewriter, str):

        def register(inner_rewriter: RewriteDatabase | Rewriter):
            return register_useless(inner_rewriter, node_rewriter, *tags, **kwargs)

        return register
    else:
        name = kwargs.pop("name", None) or node_rewriter.__name__

        compile.mode.local_useless.register(
            name, node_rewriter, "fast_run", *tags, position="last", **kwargs
        )
        return node_rewriter


def register_canonicalize(
    node_rewriter: RewriteDatabase | NodeRewriter | str, *tags: str, **kwargs
):
    if isinstance(node_rewriter, str):

        def register(inner_rewriter: RewriteDatabase | Rewriter):
            return register_canonicalize(inner_rewriter, node_rewriter, *tags, **kwargs)

        return register
    else:
        name = kwargs.pop("name", None) or node_rewriter.__name__
        compile.optdb["canonicalize"].register(
            name, node_rewriter, "fast_run", "fast_compile", *tags, **kwargs
        )
        return node_rewriter


def register_stabilize(
    node_rewriter: RewriteDatabase | NodeRewriter | str, *tags: str, **kwargs
):
    if isinstance(node_rewriter, str):

        def register(inner_rewriter: RewriteDatabase | Rewriter):
            return register_stabilize(inner_rewriter, node_rewriter, *tags, **kwargs)

        return register
    else:
        name = kwargs.pop("name", None) or node_rewriter.__name__
        compile.optdb["stabilize"].register(
            name, node_rewriter, "fast_run", *tags, **kwargs
        )
        return node_rewriter


def register_specialize(
    node_rewriter: RewriteDatabase | NodeRewriter | str, *tags: str, **kwargs
):
    if isinstance(node_rewriter, str):

        def register(inner_rewriter: RewriteDatabase | Rewriter):
            return register_specialize(inner_rewriter, node_rewriter, *tags, **kwargs)

        return register
    else:
        name = kwargs.pop("name", None) or node_rewriter.__name__
        compile.optdb["specialize"].register(
            name, node_rewriter, "fast_run", *tags, **kwargs
        )
        return node_rewriter


def register_uncanonicalize(
    node_rewriter: RewriteDatabase | NodeRewriter | str, *tags: str, **kwargs
):
    if isinstance(node_rewriter, str):

        def register(inner_rewriter: RewriteDatabase | Rewriter):
            return register_uncanonicalize(
                inner_rewriter, node_rewriter, *tags, **kwargs
            )

        return register
    else:
        name = (kwargs and kwargs.pop("name", None)) or node_rewriter.__name__
        compile.optdb["uncanonicalize"].register(
            name, node_rewriter, "fast_run", *tags, **kwargs
        )
        return node_rewriter


def elemwise_of(scalar_op: OpPatternOpTypeType | OpPattern) -> OpPattern:
    if not isinstance(scalar_op, Op | OpPattern):
        scalar_op = OpPattern(scalar_op)
    return OpPattern(Elemwise, scalar_op=scalar_op)


@register_canonicalize
@register_specialize
@node_rewriter([TensorFromScalar])
def local_tensor_scalar_tensor(fgraph, node):
    """tensor_from_scalar(scalar_from_tensor(x)) -> x"""
    s = node.inputs[0]
    if s.owner and isinstance(s.owner.op, ScalarFromTensor):
        t = s.owner.inputs[0]

        # We don't need to copy over any stack traces here
        return [t]


@register_canonicalize
@register_specialize
@node_rewriter([ScalarFromTensor])
def local_scalar_tensor_scalar(fgraph, node):
    """scalar_from_tensor(tensor_from_scalar(x)) -> x"""
    t = node.inputs[0]
    if t.owner and isinstance(t.owner.op, TensorFromScalar):
        s = t.owner.inputs[0]

        # We don't need to copy over any stack traces here
        return [s]


@register_specialize("shape_unsafe")
@node_rewriter([Elemwise])
def local_elemwise_alloc(fgraph, node):
    r"""Remove unnecessary `Alloc`\s that occur as inputs of `Elemwise` `Op`\s.

    The rewrite essentially performs the following replacement:
    ``Elemwise{op}(..., Alloc(x, s), ..., y, ...) -> Elemwise{op}(..., x, ..., y, ...)``
    """
    # This is handled by local_alloc_unary
    if len(node.inputs) == 1:
        return None

    alloc_idxs = [
        idx
        for idx, i in enumerate(node.inputs)
        if i.owner is not None and isinstance(i.owner.op, Alloc)
    ]
    if not alloc_idxs:
        return False

    new_inputs = list(node.inputs)
    for idx in alloc_idxs:
        alloc_inp = node.inputs[idx]
        new_inp = alloc_inp.owner.inputs[0]
        copy_stack_trace(alloc_inp, new_inp)
        new_inputs[idx] = new_inp

    new_outs = node.op(*new_inputs, return_list=True)
    new_outs = broadcast_like_elemwise(new_outs, node, fgraph=fgraph, stack_trace=True)
    return new_outs


@node_rewriter([Elemwise])
def local_second_sink(fgraph, node):
    """
    f(second(a, b), second(c, d), e) -> second(c, second(a, f(b, d, e)))
    f need to be an elemwise that isn't a second.
    """
    if isinstance(node.op.scalar_op, Second):
        return False

    models = []
    inputs = []
    for inp in node.inputs:
        if inp.owner and inp.owner.op == second:
            a, b = inp.owner.inputs
            if b.type.dtype != inp.dtype:
                # The input was implicitly casted by the second operation
                b = b.cast(inp.dtype)
            models.append(a)
            inputs.append(b)
        else:
            inputs.append(inp)

    if not models:
        return False

    outputs = node.op.make_node(*inputs).outputs

    # Check if we need to propagate the second to the new outputs
    # It's enough to check the first output, as Elemwise outputs must all have the same shapes
    # Note: There are orderings that may require fewer seconds.
    for model in models:
        # Only apply this model if it would actually do anything
        if broadcasted_by(outputs[0], model):
            outputs = [second(model, output) for output in outputs]

    return outputs


# The rewrite is wrapped in an in2out GraphRewriter
# so that second can be sinked until the terminal nodes in a single pass through the graph
# without triggering other rewrites after each local substitution
topological_second_sink = in2out(local_second_sink)
register_canonicalize(topological_second_sink, "shape_unsafe")


@register_specialize("shape_unsafe")
@register_stabilize("shape_unsafe")
@node_rewriter([second])
def local_second_to_alloc(fgraph, node):
    r"""Replace ``second(a, b)`` with ``b`` (or ``alloc(b, ...)``) when safe.

    `Alloc`\s are preferable because they replace explicit tensor dependencies
    with their dependencies on those tensors' shapes, and sometimes those
    shapes can be computed without needing to compute the tensors themselves.

    This rewrite assumes non-broadcastable shapes are equivalent, which could
    mask shape errors.
    """
    _first, second_inp = node.inputs

    new_out = broadcast_like_elemwise(
        second_inp, node, fgraph=fgraph, ref_input_idx=1, stack_trace=True
    )
    return [new_out]


# Register this after stabilize at 1.5 to make sure stabilize don't
# get affected by less canonicalized graph due to alloc.
compile.optdb.register(
    "local_second_to_alloc",
    in2out(local_second_to_alloc),
    "fast_run",
    "shape_unsafe",
    position=1.51,
)
# Needed to clean some extra alloc added by local_second_to_alloc
compile.optdb.register(
    "local_elemwise_alloc", in2out(local_elemwise_alloc), "fast_run", position=1.52
)


@register_infer_shape
@register_canonicalize("fast_compile", "shape_unsafe")
@register_useless("shape_unsafe")
@node_rewriter([second])
def local_useless_fill(fgraph, node):
    """second(s, v) -> v

    This rewrite is only needed in FAST_COMPILE mode to make the code
    more readable. Normally, it is done by the `local_second_to_alloc`
    rewrite.

    """
    _r, v = node.inputs
    out_type = node.outputs[0].type

    if (
        v.type.dtype == out_type.dtype
        and v.type.broadcastable == out_type.broadcastable
    ):
        return [v]


@register_infer_shape
@register_specialize("shape_unsafe")
@register_stabilize("shape_unsafe")
@register_canonicalize("shape_unsafe")
@register_useless("shape_unsafe")
@node_rewriter([Alloc])
def local_useless_alloc(fgraph, node):
    """
    If the input type is the same as the output type (dtype and broadcast)
    there is no change in the shape of the input. So this is just a simple copy
    of the input. This is not needed.
    """
    inp = node.inputs[0]
    output = node.outputs[0]

    if (
        inp.type.dtype == output.type.dtype
        and inp.type.broadcastable == output.type.broadcastable
    ):
        return [inp]


@register_specialize
@register_stabilize
@register_canonicalize
@node_rewriter([Alloc])
def local_alloc_sink_dimshuffle(fgraph, node):
    r"""Convert broadcastable leading dimensions in an `Alloc` to `DimShuffle`\s."""
    op = node.op
    inp = node.inputs[0]
    output = node.outputs[0]

    # Check if alloc adds a broadcastable dimension with shape 1.
    output_shape = node.inputs[1:]
    num_dims_with_size_1_added_to_left = 0
    for i in range(len(output_shape) - inp.ndim):
        if (
            get_scalar_constant_value(
                output_shape[i], only_process_constants=True, raise_not_constant=False
            )
            == 1
        ):
            num_dims_with_size_1_added_to_left += 1
        else:
            break

    new_output_shape = output_shape[num_dims_with_size_1_added_to_left:]
    if num_dims_with_size_1_added_to_left > 0 and len(new_output_shape) >= inp.ndim:
        if (
            output.broadcastable[num_dims_with_size_1_added_to_left:]
            == inp.broadcastable
        ):
            inner = inp
        else:
            inner = op(*([inp, *new_output_shape]))
        dimshuffle_new_order = ["x"] * num_dims_with_size_1_added_to_left + list(
            range(len(new_output_shape))
        )
        return [inner.dimshuffle(dimshuffle_new_order)]


@node_rewriter([AllocEmpty])
def local_alloc_empty_to_zeros(fgraph, node):
    """This convert AllocEmpty to Alloc of 0.

    This helps one investigate NaNs in `NanGuardMode`.  Not registered by
    default. To activate it, use the setting
    ``optimizer_including == alloc_empty_to_zeros``.
    """
    return [zeros(node.inputs, dtype=node.outputs[0].dtype)]


compile.optdb.register(
    "local_alloc_empty_to_zeros",
    dfs_rewriter(local_alloc_empty_to_zeros),
    # After move to gpu and merge2, before inplace.
    "alloc_empty_to_zeros",
    position=49.3,
)


@register_infer_shape
@register_useless
@register_canonicalize("fast_compile")
@register_specialize
@node_rewriter([Elemwise])
def local_useless_elemwise(fgraph, node):
    """
        eq(x, x) -> 1
        neq(x, x) -> 0
        mul(x) -> x
        add(x) -> x
        identity(x) -> x
        and(x, 1) -> x  (if x.dtype == 'bool')
        and(x, 0) -> zeros_like(x)
        or(x, 0) -> x
        or(x, 1) -> ones_like(x)  (if x.dtype == 'bool')
        xor(x, x) -> zeros_like(x)

    TODO: This implementation is painfully redundant.
    """
    dtype = node.outputs[0].type.dtype
    scalar_op = node.op.scalar_op

    if isinstance(node.op.scalar_op, Mul | Add | Identity) and len(node.inputs) == 1:
        # No need to copy over any stack trace
        return [node.inputs[0]]

    if len(node.inputs) != 2:
        # All other rewrites expect 2 inputs
        return None

    if isinstance(scalar_op, EQ) and node.inputs[0] is node.inputs[1]:
        return [
            broadcast_like_elemwise(
                np.array(1, dtype=dtype),
                node,
                fgraph=fgraph,
                stack_trace=True,
            )
        ]
    elif isinstance(scalar_op, NEQ | XOR) and node.inputs[0] is node.inputs[1]:
        return [
            broadcast_like_elemwise(
                np.array(0, dtype=dtype),
                node,
                fgraph=fgraph,
                stack_trace=True,
            )
        ]

    elif isinstance(node.op.scalar_op, AND | OR):
        for const_idx in (0, 1):
            other_idx = 1 - const_idx
            if not (
                isinstance((const_inp := node.inputs[const_idx]), TensorConstant)
                and (const_val := const_inp.unique_value) is not None
            ):
                continue
            other = node.inputs[other_idx]
            if (not all(const_inp.type.broadcastable)) and any(
                d is None for d in other.type.shape
            ):
                # Get out if there's any risk the constant may broadcast explicit dimensions of other
                # (otherwise this rewrite would be `shape_unsafe`, and wouldn't belong in `infer_static_shape`)
                return None

            old_out_dtype = node.outputs[0].type.dtype

            if const_val == 0:
                if isinstance(node.op.scalar_op, AND):
                    # x & 0 = 0
                    return [
                        broadcast_like_elemwise(
                            np.array(0, dtype=old_out_dtype), node, fgraph=fgraph
                        )
                    ]
                else:
                    # x | 0 = x
                    return [
                        broadcast_like_elemwise(
                            other, node, fgraph=fgraph, ref_input_idx=other_idx
                        )
                    ]

            elif old_out_dtype == "bool":
                # If the output is not Boolean, it is the bitwise AND,
                # and this rewrite would be wrong
                if isinstance(node.op.scalar_op, AND):
                    # x & 1 = x
                    return [
                        broadcast_like_elemwise(
                            other, node, fgraph=fgraph, ref_input_idx=other_idx
                        )
                    ]
                else:
                    # x | 1 = 1
                    return [
                        broadcast_like_elemwise(
                            np.array(1, dtype=old_out_dtype), node, fgraph=fgraph
                        )
                    ]


@register_specialize
@node_rewriter([Elemwise])
def local_alloc_unary(fgraph, node):
    """unary(alloc(x, shp)) -> alloc(unary(x), shp)"""
    if len(node.inputs) != 1:
        return None
    a = node.inputs[0]
    if a.owner and isinstance(a.owner.op, Alloc):
        x = a.owner.inputs[0]
        shp = a.owner.inputs[1:]
        v = node.op(x)
        # at.alloc does not preserve the stacktrace of v,
        # so we need to copy it over from x.
        copy_stack_trace(node.outputs[0], v)
        ret = alloc(cast(v, node.outputs[0].dtype), *shp)

        # at.cast does not preserve the stacktrace of x,
        # so we need to copy it over to the output.
        copy_stack_trace([node.outputs[0], a], ret)
        return [ret]


@register_canonicalize
@register_specialize
@node_rewriter([elemwise_of(Cast)])
def local_cast_cast(fgraph, node):
    """cast(cast(x, dtype1), dtype2)

    when those constrain:
    dtype1 == dtype2
    OR the base dtype is the same (int, uint, float, complex)
          and the first cast cause an upcast.

    """
    x = node.inputs[0]
    if not (
        x.owner
        and isinstance(x.owner.op, Elemwise)
        and isinstance(x.owner.op.scalar_op, Cast)
    ):
        return

    type1 = x.owner.op.scalar_op.o_type
    type2 = node.op.scalar_op.o_type
    base = x.owner.inputs[0]

    if type1 == type2:
        # We don't need to copy over any stack traces here
        return [x]

    if is_an_upcast(base.dtype, type1.dtype):
        # Checking for further redundancy. Eg: int8 -> int32 -> int8
        if type2.dtype == base.dtype:
            return x.owner.inputs
        else:
            # Apply the second cast only
            v = node.op(base)
            # Copy stack trace from the output of the original cast
            copy_stack_trace(node.outputs[0], v)
            return [v]


def is_an_upcast(type1, type2):
    """Given two data types (as strings), check if converting to
    type2 from type1 constitutes an upcast.
    Differs from pytensor.scalar.upcast

    """
    category = {
        # The first number in the pair is the dtype (bool, uint, int, float,
        # complex). Conversion from higher to lower is never an upcast.
        # The second number roughly indicates the precision. Again, conversion
        # from higher to lower is never an upcast.
        "bool": (0, 0),
        "uint8": (1, 1),
        "uint16": (1, 2),
        "uint32": (1, 3),
        "uint64": (1, 4),
        "int8": (2, 1),
        "int16": (2, 2),
        "int32": (2, 3),
        "int64": (2, 4),
        "float16": (3, 1.5),
        "float32": (3, 2.5),
        "float64": (3, 3.5),
        "complex64": (4, 3),
        "complex128": (4, 4),
    }

    cat1 = category[type1]
    cat2 = category[type2]

    if cat2[0] >= cat1[0] and cat2[1] > cat1[1]:
        return True
    else:
        return False


@register_useless("fast_compile")
@register_canonicalize
@register_specialize("fast_compile")
@node_rewriter([CheckAndRaise])
def local_remove_useless_assert(fgraph, node):
    new_conds = []
    n_conds = len(node.inputs[1:])
    for c in node.inputs[1:]:
        try:
            const = get_scalar_constant_value(c)

            if not const:
                new_conds.append(c)
        except NotScalarConstantError:
            new_conds.append(c)

    if len(new_conds) == 0:
        return [node.inputs[0]]

    if len(new_conds) < n_conds:
        new_var = node.op(*(node.inputs[:1] + new_conds))
        copy_stack_trace(node.outputs[0], new_var)
        return [new_var]


@register_infer_shape
@node_rewriter([Assert])
def local_remove_all_assert(fgraph, node):
    r"""A rewrite that removes all `Assert`\s from a graph.

    Notes
    -----
    See the :ref:`unsafe` section.

    """
    return [node.inputs[0]]


compile.optdb["canonicalize"].register(
    "local_remove_all_assert",
    local_remove_all_assert,
    "unsafe",
    use_db_name_as_tag=False,
)
compile.optdb["stabilize"].register(
    "local_remove_all_assert",
    local_remove_all_assert,
    "unsafe",
    use_db_name_as_tag=False,
)
compile.optdb["specialize"].register(
    "local_remove_all_assert",
    local_remove_all_assert,
    "unsafe",
    use_db_name_as_tag=False,
)
compile.optdb["useless"].register(
    "local_remove_all_assert",
    local_remove_all_assert,
    "unsafe",
    use_db_name_as_tag=False,
)


@register_infer_shape
@register_specialize
@register_canonicalize
@register_useless
@node_rewriter([Join])
def local_join_1(fgraph, node):
    """Join(i, x) => x

    Remove Join() when only one element is joined.

    """
    tensors = node.inputs
    if len(tensors) == 1:
        # We don't need to copy over any stacktrace here, because the
        # input variable should already have its own stacktrace.
        return [tensors[0]]


@register_useless
@register_canonicalize
@register_specialize
@node_rewriter([Join])
def local_join_empty(fgraph, node):
    """Join(i, x, y, empty) => Join(i, x, y)

    Remove empty inputs to joins. The empty inputs can be anywhere.
    """
    tensors = node.inputs
    axis = node.op.axis

    new_tensors = [tensor for tensor in tensors if tensor.type.shape[axis] != 0]

    # If there are zero tensors, the join is useless but so is any other operation
    # Another rewrite will (one day) handle all those cases
    if 0 < len(new_tensors) < len(tensors):
        # join eagerly returns a tensor when there is only one, no need for us to check
        ret = join(axis, *new_tensors)

        [old_output] = node.outputs

        if ret.dtype != old_output.dtype:
            ret = ret.astype(old_output.dtype)

        copy_stack_trace(old_output, ret)
        return [ret]


@register_specialize
@register_canonicalize
@register_useless
@node_rewriter([Join])
def local_join_make_vector(fgraph, node):
    r"""Merge `MakeVector` inputs within a `Join`.

    For example:

        Join(0, make_vector1, make_vector2, ...) => Join(0, make_vector12, ...)

    This, in combination with the `local_join_1` rewrite, can make `Join`\s
    completely disappear.
    """
    if node.outputs[0].ndim != 1:
        return
    new_inputs = [node.inputs[0]]
    for idx in range(1, len(node.inputs)):
        inp = node.inputs[idx]
        if (
            inp.owner
            and isinstance(inp.owner.op, MakeVector)
            and new_inputs[-1].owner
            and isinstance(new_inputs[-1].owner.op, MakeVector)
            and
            # MakeVector have a dtype parameter
            inp.owner.op == new_inputs[-1].owner.op
        ):
            inps = new_inputs[-1].owner.inputs + inp.owner.inputs
            new_inputs[-1] = inp.owner.op(*inps)

            # Copy over stacktrace from previous output (after join op)
            # to new intermediate output, because an error in the intermediate
            # op must be caused by an error in the old join op.
            copy_stack_trace(node.outputs, new_inputs[-1])
        else:
            new_inputs.append(inp)
    if len(new_inputs) < len(node.inputs):
        ret = join(node.op.axis, *new_inputs)

        # Copy over stacktrace from previous output (after join op)
        # to new output, because an error in the new op must be caused
        # by an error in the old join op.
        copy_stack_trace(node.outputs, ret)
        return [ret]


@register_canonicalize
@node_rewriter([Join])
def local_join_to_repeat(fgraph, node):
    """Join(axis, x, x, x, ...) -> tile(x, reps)

    When the same tensor is concatenated multiple times along an axis,
    replace with a single tile operation which is more efficient.

    Examples
    --------
    join(0, x, x, x) -> tile(x, (3, 1, 1, ...))
    join(1, x, x) -> tile(x, (1, 2, 1, ...))
    """
    # Extract the tensors being joined
    tensors = node.inputs
    axis_val = node.op.axis

    # Need at least 2 tensors to consider optimization
    if len(tensors) <= 1:
        return

    # Check if all tensors are identical
    if not all(t == tensors[0] for t in tensors[1:]):
        return

    n_reps = len(tensors)
    first_tensor = tensors[0]
    ndim = first_tensor.ndim

    # Build reps tuple to repeat only along the join axis
    # For shape (a, b, c) joining at axis 1: reps = (1, n_reps, 1)
    # This directly concatenates n_reps copies along axis_val
    reps = tuple(n_reps if i == axis_val else 1 for i in range(ndim))

    result = tile(first_tensor, reps)

    # Preserve debugging information
    copy_stack_trace(node.outputs[0], result)
    return [result]


@register_specialize
@register_canonicalize
@register_useless
@node_rewriter([Sum])
def local_sum_make_vector(fgraph, node):
    """A sum of a MakeVector node is just the sum of the elements."""
    (array,) = node.inputs

    if array.owner is None:
        return

    if not isinstance(array.owner.op, MakeVector):
        return

    if node.op.axis == ():
        return [array]

    # If this is not the case the sum is invalid
    assert node.op.axis is None or node.op.axis == (0,) or node.op.axis == (-1,)

    elements = array.owner.inputs
    acc_dtype = node.op.acc_dtype
    out_dtype = node.op.dtype

    # Skip rewrite if it would add unnecessary float64 to the graph
    if acc_dtype == "float64" and out_dtype != "float64" and config.floatX != "float64":
        return

    element_sum = cast(
        variadic_add(*[cast(value, acc_dtype) for value in elements]), out_dtype
    )

    return [element_sum]


def equivalent_up_to_constant_casting(a, b) -> bool:
    """Return True if a and b are equivalent up to constant casting."""
    if a == b:
        return True
    # Return equivalence based on data values, ignoring dtype
    if (
        isinstance(a, TensorConstant)
        and isinstance(b, TensorConstant)
        and a.type.shape == b.type.shape
        # We don't want to spend a lot of time comparing large constant arrays
        # First, check if dtype matches, otherwise a == b would be true if they hold the same values
        and a.type.dtype != b.type.dtype
        # Check property sum() that is cached for TensorConstants, to filter down candidates even more
        and a.signature().sum == b.signature().sum
    ):
        return np.array_equal(a.data, b.data)
    return False


@register_infer_shape
@register_useless("shape_unsafe")
@register_canonicalize("fast_compile", "shape_unsafe")
@register_stabilize("shape_unsafe")
@register_specialize("shape_unsafe")
@node_rewriter([switch])
def local_useless_switch(fgraph, node):
    """Select the surviving branch of a redundant switch.

    switch(cond, left, right) -> right when cond is uniformly zero
    switch(cond, left, right) -> left when cond is uniformly nonzero
    switch(cond, left, left) -> left
    switch(le(shape_i{id}(X), 0), 0, shape_i{id}(X)) -> shape_i{id}(X)

    The constant-condition cases also apply to an Alloc of a uniform constant.
    The selected branch is broadcast to the original output shape.
    """

    left = node.inputs[1]
    right = node.inputs[2]
    cond_var = node.inputs[0]
    out_bcast = node.outputs[0].type.broadcastable

    cond_fill = (
        cond_var.owner.inputs[0] if isinstance(cond_var.owner_op, Alloc) else cond_var
    )
    if isinstance(cond_fill, TensorConstant) and cond_fill.unique_value is not None:
        if cond_fill.unique_value == 0:
            correct_out = right
        else:
            correct_out = left

        if correct_out.dtype != node.outputs[0].dtype:
            out = cast(correct_out, node.outputs[0].dtype)
        else:
            out = correct_out

        if out.type.broadcastable != out_bcast:
            out = broadcast_arrays(out, *node.inputs)[0]

        # Copy over stacktrace from selected output to new output
        copy_stack_trace(node.outputs + correct_out, out)
        return [out]

    # if left is right -> left
    if equivalent_up_to_constant_casting(left, right):
        if left.type.broadcastable != out_bcast:
            left, _ = broadcast_arrays(left, cond_var)

        out_dtype = node.outputs[0].type.dtype
        if left.type.dtype != out_dtype:
            left = cast(left, out_dtype)

        copy_stack_trace(node.outputs + node.inputs, left)
        return [left]

    # This case happens with scan.
    # Elemwise{switch}(le(shape_i{id}(X), 0), 0, shape_i{id}(X)) -> shape_i{id}(X)
    if (
        node.outputs[0].type.ndim == 0
        and cond_var.owner
        and isinstance(cond_var.owner.op, Elemwise)
        and isinstance(cond_var.owner.op.scalar_op, LE)
        and cond_var.owner.inputs[0].owner
        and isinstance(cond_var.owner.inputs[0].owner.op, Shape_i)
        and get_scalar_constant_value(
            cond_var.owner.inputs[1],
            only_process_constants=True,
            raise_not_constant=False,
        )
        == 0
        and get_scalar_constant_value(
            left, only_process_constants=True, raise_not_constant=False
        )
        == 0
        and right == cond_var.owner.inputs[0]
    ):
        assert node.outputs[0].type.is_super(right.type)
        # No need to copy over stacktrace, because the right input node
        # already has its own stacktrace
        return [right]


@register_canonicalize
@node_rewriter([elemwise_of(BinaryScalarOp | Add | Mul)])
def local_merge_switch_same_cond(fgraph, node):
    """
    Merge add/sub/mul/div/minimum/maximum/... of switches sharing the same
    condition, to enable further simplification of their branches
    Example: switch(c, a, b) + switch(c, x, y) -> switch(c, a+x, b+y)
    """
    # all inputs must be switch
    if not all(
        s.owner
        and isinstance(s.owner.op, Elemwise)
        and isinstance(s.owner.op.scalar_op, Switch)
        for s in node.inputs
    ):
        return
    # all switch conditions must be the same
    cond = node.inputs[0].owner.inputs[0]
    if not all(s.owner.inputs[0] is cond for s in node.inputs[1:]):
        return
    # pull out switch
    return [
        switch(
            cond,
            node.op(*[s.owner.inputs[1] for s in node.inputs]),
            node.op(*[s.owner.inputs[2] for s in node.inputs]),
        )
    ]


@node_rewriter([switch])
def local_switch_factor_elemwise(fgraph, node):
    """Share the arms' elementwise operation when exactly one argument differs.

    switch(c, f(x, z), f(y, z)) -> f(switch(c, x, y), z)

    Switches typically select between complete expressions. Run after
    specialization so those expressions can simplify and stabilize first,
    as they did before factoring was introduced.

    For a Bernoulli log-probability with ``p = sigmoid(logit)``, stabilization
    turns ``switch(c, log(p), log(1 - p))`` into
    ``switch(c, -softplus(-logit), -softplus(logit))``. Factoring shares the
    negation first and then the softplus.

    This could also factor shared ``Blockwise`` operations when the condition
    broadcasts across the output core dimensions and the switched inputs have
    matching core shapes. The benchmark catalogue yielded no candidates for
    this extension.
    """
    condition, left, right = node.inputs
    op = left.owner_op
    if not (
        isinstance(op, Elemwise)
        and len(fgraph.clients[left]) == 1
        and len(fgraph.clients[right]) == 1
        and op == right.owner_op
        and op.scalar_op.nout == 1
    ):
        return None

    left_inputs = left.owner.inputs
    right_inputs = right.owner.inputs
    if len(left_inputs) != len(right_inputs):
        return None

    # Both branch ops run on smaller shapes than the factored op would.
    if broadcasted_by(left, node.out) and broadcasted_by(right, node.out):
        return None

    differing_inputs = [
        index
        for index, (x, y) in enumerate(zip(left_inputs, right_inputs, strict=True))
        if x is not y
    ]
    if len(differing_inputs) != 1:
        return None

    [index] = differing_inputs
    x, y = left_inputs[index], right_inputs[index]
    if x.dtype != y.dtype:
        return None

    inputs = list(left_inputs)
    inputs[index] = switch(condition, x, y)
    result = op(*inputs)
    copy_stack_trace(node.out, result)
    return [result]


compile.optdb.register(
    "local_switch_factor_elemwise",
    out2in(local_switch_factor_elemwise),
    "fast_run",
    position=2.1,
)


@register_infer_shape
@register_useless
@register_canonicalize
@register_specialize
@node_rewriter([Split])
def local_useless_split(fgraph, node):
    """Split{n_splits=1}(x, y) -> x

    Remove Split with only 1 split.

    """
    if node.op.len_splits == 1:
        x, splits = node.inputs
        out = assert_op(x, eq(splits.shape[0], 1))
        # Copy over stacktrace from previous output node.
        copy_stack_trace(node.outputs, out)
        out2 = assert_op(out, eq(x.shape[node.op.axis], splits[0]))
        # Copy over stacktrace from previous output node.
        copy_stack_trace(out, out2)

        return [out2]


@node_rewriter(None)
def unconditional_constant_folding(fgraph, node):
    if not all(isinstance(inp, Constant) for inp in node.inputs):
        return False

    storage_map = {i: [i.data] for i in node.inputs}
    compute_map = {i: [True] for i in node.inputs}
    for o in node.outputs:
        storage_map[o] = [None]
        compute_map[o] = [False]

    try:
        thunk = node.op.make_thunk(
            node, storage_map, compute_map, no_recycling=[], impl="py"
        )
        required = thunk()
    except NotImplementedError:
        try:
            # Not all Ops have a python implementation
            thunk = node.op.make_thunk(node, storage_map, compute_map, no_recycling=[])
            required = thunk()
        except NotImplementedError:
            # And some Ops (like dummy Ops) can never be evaluated
            return None

    # A node whose inputs are all provided should always return successfully
    assert not required

    rval = []
    for output in node.outputs:
        data = storage_map[output][0]
        assert compute_map[output][0], (output, data)

        # TODO: `Type` itself should provide an interface for constructing
        # instances appropriate for a given constant.
        # TODO: Add handling for sparse types.
        if isinstance(output.type, DenseTensorType):
            output_type = TensorType(
                output.type.dtype,
                shape=data.shape,
                name=output.type.name,
            )
        else:
            output_type = output.type

        v = output_type.make_constant(data)

        # We need to "narrow" types when we have additional information,
        # and not "broaden" them.  This is a case in which types are
        # unnecessarily "broadened"
        # assert not hasattr(output.type, "broadcastable") or output.type.broadcastable == tuple(s == 1 for s in data.shape)

        copy_stack_trace(output, v)

        rval.append(v)

    return rval


topo_unconditional_constant_folding = in2out(
    unconditional_constant_folding,
    ignore_newtrees=True,
    name="topo_unconditional_constant_folding",
    # Not all Ops have a perform method, so we ignore failures to constant_fold
    failure_callback=NodeProcessingGraphRewriter.warn_ignore,
)


@node_rewriter(None)
def constant_folding(fgraph, node):
    if not node.op.do_constant_folding(fgraph, node):
        return False

    return unconditional_constant_folding.transform(fgraph, node)


topo_constant_folding = in2out(
    constant_folding, ignore_newtrees=True, name="topo_constant_folding"
)
register_canonicalize(
    topo_constant_folding, "fast_compile", "constant_folding", final_rewriter=True
)
register_stabilize(
    topo_constant_folding, "fast_compile", "constant_folding", final_rewriter=True
)
register_specialize(
    topo_constant_folding, "fast_compile", "constant_folding", final_rewriter=True
)


@node_rewriter([Alloc])
def local_alloc_constant_folding(fgraph, node):
    """Delay materializing Alloc until structural rewrites have had a chance to simplify it.

    Alloc exposes repeated-value and shape information that a dense constant hides.
    Running late gives the selected structural rewrites time to remove or simplify
    it, without listing every consumer that might benefit from keeping that form.
    Retain runtime buffers where a constant would require a copy, but fold independent
    constant consumers even when the allocation is shared.
    """
    if not all(isinstance(inp, Constant) for inp in node.inputs):
        return False

    from pytensor.scan.op import Scan

    def is_scan_buffer(client, index):
        pending = [(client, index)]
        seen = set()
        while pending:
            client, index = pending.pop()
            if (client, index) in seen:
                continue
            seen.add((client, index))
            op = client.op
            if isinstance(op, Scan):
                buffers = (
                    op.outer_mitmot(client.inputs)
                    + op.outer_mitsot(client.inputs)
                    + op.outer_sitsot(client.inputs)
                    + op.outer_untraced_sit_sot(client.inputs)
                )
                if client.inputs[index] in buffers:
                    return True
                continue
            if index == 0 and isinstance(op, IncSubtensor | AdvancedIncSubtensor):
                outputs = client.outputs
            else:
                outputs = [
                    client.outputs[output_index]
                    for output_index, input_indices in op.view_map.items()
                    if index in input_indices
                ]
            for output in outputs:
                pending.extend(fgraph.clients[output])
        return False

    [allocated] = node.outputs
    keep_alloc = False
    constant_clients = {}
    for client, idx in fgraph.clients[allocated]:
        client_op = client.op
        if isinstance(client_op, Output):
            # A constant output would need a deep copy on every function call.
            keep_alloc = True
            continue
        elif client_op.view_map and any(
            idx in input_idxs for input_idxs in client_op.view_map.values()
        ):
            views = set()
            for output_idx, input_idxs in client_op.view_map.items():
                if idx in input_idxs:
                    view_tree_set(fgraph, client.outputs[output_idx], views)
            # Returning a view of a constant also requires an output copy.
            if not views.isdisjoint(fgraph.outputs):
                keep_alloc = True
                continue
            if is_scan_buffer(client, idx):
                keep_alloc = True
                continue
        elif isinstance(client_op, Scan):
            if is_scan_buffer(client, idx):
                keep_alloc = True
                continue
        elif idx == 0 and isinstance(
            client_op, IncSubtensor | AdvancedIncSubtensor | Gemv | Gemm
        ):
            # These Ops must copy input 0 into a new buffer when they cannot
            # write inplace. Keep Alloc to initialize that buffer directly.
            if not all(isinstance(inp, Constant) for inp in client.inputs[1:]) or (
                isinstance(client_op, IncSubtensor | AdvancedIncSubtensor)
                and is_scan_buffer(client, idx)
            ):
                keep_alloc = True
                continue
        if all(inp is allocated or isinstance(inp, Constant) for inp in client.inputs):
            constant_clients[client] = None

    if not keep_alloc:
        return unconditional_constant_folding.transform(fgraph, node)
    if constant_clients:
        # Keep the live Alloc for outputs/runtime consumers and give constant
        # consumers a folded allocation; ordinary constant folding handles them.
        [folded_alloc] = unconditional_constant_folding.transform(fgraph, node)
        replacements = {}
        for client in constant_clients:
            constant_client = client.clone_with_new_inputs(
                [folded_alloc if inp is allocated else inp for inp in client.inputs]
            )
            replacements.update(
                zip(client.outputs, constant_client.outputs, strict=True)
            )

        return replacements

    return None


topo_alloc_constant_folding = in2out(
    local_alloc_constant_folding,
    constant_folding,
    ignore_newtrees=True,
    name="topo_constant_folding",
)
register_uncanonicalize(
    topo_alloc_constant_folding,
    "fast_compile",
    "constant_folding",
    "local_alloc_constant_folding",
    final_rewriter=True,
)


@register_infer_shape
@register_canonicalize("fast_compile")
@register_useless("fast_compile")
@node_rewriter([ViewOp])
def local_view_op(fgraph, node):
    return node.inputs


@register_infer_shape
@register_useless
@register_canonicalize
@register_stabilize
@register_specialize
@node_rewriter([Alloc])
def local_merge_alloc(fgraph, node):
    """Merge nested Allocs, preserving shape checks for non-broadcastable axes::

    Alloc(Alloc(m, x, 1, 1, 1), x, y, z, w) -> Alloc(m, x, y, z, w)
    Alloc(Alloc(m, y, 1, 1), x, y, z, w) -> Alloc(m, x, y, z, w)
    Alloc(Alloc(m, y1, 1, 1), x, y2, z, w)
        -> Alloc(m, x, Assert(y2, y1 == y2), z, w)
    """
    inner_alloc, *dims_outer = node.inputs
    match inner_alloc.owner_op_and_inputs:
        case (Alloc(), value, *dims_inner):
            pass
        case _:
            return False

    # Align dimensions from the right because the outer Alloc can add leading axes.
    aligned_dims = zip(
        reversed(dims_inner),
        reversed(inner_alloc.type.shape),
        reversed(dims_outer),
        strict=False,
    )
    for offset, (dim_inner, static_size, dim_outer) in enumerate(aligned_dims):
        if static_size == 1:
            # The outer Alloc can broadcast a statically size-one axis.
            continue
        if dim_inner == dim_outer:
            continue
        dims_outer[-1 - offset] = Assert(
            f"Shape mismatch on axis {-1 - offset} of nested Allocs."
        )(dim_outer, eq(dim_outer, dim_inner))
    return [alloc(value, *dims_outer)]


@register_canonicalize
@node_rewriter(tracks=[tensor_copy])
def remove_tensor_copy(fgraph, node):
    return node.inputs


@register_specialize
@node_rewriter([DimShuffle])
def local_dimshuffle_alloc(fgraph, node):
    """
    Lift DimShuffle through Alloc

    dimshuffle{x, 0, 1}(alloc([3 4], 3, 2) => alloc([3 4], 1, 3, 2)
    """
    alloc_out = node.inputs[0]
    alloc_node = alloc_out.owner
    if not (alloc_node and isinstance(alloc_node.op, Alloc)):
        return

    ds_op = node.op
    value, *alloc_shape = alloc_node.inputs

    # Add implicit dimensions of value
    value = atleast_Nd(value, n=len(alloc_shape))

    # Dimshuffle value and alloc_shape
    ds_value = value.dimshuffle(ds_op.new_order)
    ds_alloc_shape = [alloc_shape[i] for i in ds_op.shuffle]
    for dim in ds_op.augment:
        ds_alloc_shape.insert(dim, 1)

    return [alloc(ds_value, *ds_alloc_shape)]


@register_specialize("shape_unsafe")
@node_rewriter([Join])
def local_join_of_alloc(fgraph, node):
    """Rewrite a Join of Alloc nodes to an Alloc of the Join nodes."""
    tensors = node.inputs

    if len(tensors) < 2:
        # Let other rewrite handle the useless Join
        return

    core_tensors = []
    alloc_shapes = []
    for tensor in tensors:
        if tensor.owner is None:
            return

        # tensor = expand_dims_to_alloc(tensor)
        if not isinstance(tensor.owner.op, Alloc):
            return

        value, *shape = tensor.owner.inputs
        # Introduce explicit batch dims
        value = atleast_Nd(value, n=len(shape))
        core_tensors.append(value)
        alloc_shapes.append(shape)

    # Find which allocated dimensions can be lifted
    # Axis can never be lifted
    # Non-axis allocated dimensions can be lifted if they are all broadcastable
    [out] = node.outputs
    axis = node.op.axis

    broadcasted_dims = list(
        zip(
            *(
                [
                    bef and not aft
                    for bef, aft in zip(
                        core_tensor.type.broadcastable,
                        tensor.type.broadcastable,
                        strict=True,
                    )
                ]
                for core_tensor, tensor in zip(core_tensors, tensors, strict=True)
            ),
            strict=True,
        )
    )

    lifteable_alloc_dims = {
        dim
        for dim in range(out.type.ndim)
        if dim != axis and all(broadcasted_dims[dim])
    }

    if not lifteable_alloc_dims:
        return

    # Lift the allocated dimensions
    new_tensors = []
    for core_tensor, alloc_shape in zip(core_tensors, alloc_shapes, strict=True):
        pre_join_shape = [
            1 if i in lifteable_alloc_dims else alloc_dim
            for i, alloc_dim in enumerate(alloc_shape)
        ]
        new_tensor = alloc(core_tensor, *pre_join_shape)
        copy_stack_trace(tensor, new_tensor)
        new_tensors.append(new_tensor)

    new_join = join(axis, *new_tensors)
    copy_stack_trace(node.outputs[0], new_join)

    # Reintroduce the lifted dims
    post_join_shape = []
    for i, alloc_dims in enumerate(zip(*alloc_shapes, strict=True)):
        if i == axis:
            # The alloc dim along the axis is the sum of all the pre-join alloc dims
            post_join_shape.append(add(*alloc_dims))
        else:
            # Otherwise the shapes should all match. We prioritize constants if any
            for best_alloc_dim in alloc_dims:
                if isinstance(best_alloc_dim, Constant):
                    break
            post_join_shape.append(best_alloc_dim)

    new_out = alloc(new_join, *post_join_shape)
    copy_stack_trace(node.outputs[0], new_out)
    return [new_out]


@register_canonicalize
@register_stabilize
@register_specialize
@node_rewriter([ExtractDiag])
def extract_diag_of_transpose(fgraph, node):
    """ExtractDiag(X.T, offset=k) -> ExtractDiag(X, offset=-k)

    Strip a matrix transpose so it cannot block other ExtractDiag rewrites.
    """
    op = node.op
    [inp] = node.inputs
    ndim = inp.type.ndim
    if op.axis1 != ndim - 2 or op.axis2 != ndim - 1:
        return None

    match inp.owner_op_and_inputs:
        case (DimShuffle(is_matrix_transpose=True), inner):
            return [diagonal(inner, offset=-op.offset, axis1=op.axis1, axis2=op.axis2)]
        case _:
            return None
