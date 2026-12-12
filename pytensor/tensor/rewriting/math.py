r"""Rewrites for the `Op`\s in :mod:`pytensor.tensor.math`."""

import itertools
from collections import defaultdict
from functools import partial, reduce

import numpy as np

import pytensor.scalar.basic as ps
import pytensor.scalar.math as ps_math
from pytensor.assumptions import DIAGONAL, UNIT_MAGNITUDE, check_assumption
from pytensor.graph.basic import Constant, Variable
from pytensor.graph.rewriting.basic import (
    NodeRewriter,
    PatternNodeRewriter,
    SequentialNodeRewriter,
    copy_stack_trace,
    in2out,
    node_rewriter,
)
from pytensor.graph.rewriting.db import PrioritizedDB
from pytensor.graph.rewriting.utils import get_clients_at_depth
from pytensor.tensor.basic import (
    Alloc,
    Join,
    MakeVector,
    alloc,
    alloc_diag,
    as_tensor_variable,
    atleast_Nd,
    cast,
    constant,
    diagonal,
    expand_dims,
    get_underlying_scalar_constant_value,
    moveaxis,
    ones_like,
    register_infer_shape,
    second,
    split,
    switch,
    zeros,
    zeros_like,
)
from pytensor.tensor.elemwise import CAReduce, DimShuffle, Elemwise
from pytensor.tensor.exceptions import NotScalarConstantError
from pytensor.tensor.extra_ops import broadcast_arrays, concat_with_broadcast
from pytensor.tensor.linalg.constructors import BlockDiagonal
from pytensor.tensor.math import (
    All,
    Any,
    Dot,
    Max,
    Min,
    Prod,
    ProdWithoutZeros,
    Sum,
    _conj,
    _dot,
    _matmul,
    add,
    arccosh,
    arcsinh,
    arctanh,
    cosh,
    digamma,
    dot,
    eq,
    erf,
    erfc,
    exp,
    expm1,
    ge,
    gt,
    int_div,
    isnan,
    ive,
    le,
    log,
    log1mexp,
    log1p,
    log1pexp,
    lt,
    mul,
    neg,
    polygamma,
    prod,
    reciprocal,
    sigmoid,
    sign,
    sinh,
    softplus,
    sqr,
    sqrt,
    sub,
    tanh,
    tri_gamma,
    true_div,
    variadic_add,
    variadic_mul,
)
from pytensor.tensor.math import abs as pt_abs
from pytensor.tensor.math import pow as pt_pow
from pytensor.tensor.rewriting.basic import (
    broadcast_like_elemwise,
    constant_folding,
    local_second_sink,
    register_canonicalize,
    register_specialize,
    register_stabilize,
    register_uncanonicalize,
    register_useless,
)
from pytensor.tensor.rewriting.blockwise import blockwise_of
from pytensor.tensor.rewriting.elemwise import apply_local_dimshuffle_merge
from pytensor.tensor.rewriting.special import (
    local_log_add_exp,
    local_log_sum_exp,
    local_softmax_stabilize,
)
from pytensor.tensor.shape import Shape, Shape_i, specify_shape
from pytensor.tensor.subtensor import (
    Subtensor,
    _is_provably_non_negative,
    _is_provably_positive,
)
from pytensor.tensor.type import (
    complex_dtypes,
    discrete_dtypes,
    uint_dtypes,
    values_eq_approx_remove_inf,
    values_eq_approx_remove_inf_nan,
    values_eq_approx_remove_nan,
)
from pytensor.tensor.variable import (
    TensorConstant,
    TensorVariable,
)


def scalarconsts_rest(inputs, elemwise=True, only_process_constants=False):
    """Partition a list of variables into two kinds:
    scalar constants, and the rest."""
    consts = []
    origconsts = []
    nonconsts = []
    for i in inputs:
        try:
            v = get_underlying_scalar_constant_value(
                i, elemwise=elemwise, only_process_constants=only_process_constants
            )
            consts.append(v)
            origconsts.append(i)
        except NotScalarConstantError:
            nonconsts.append(i)
    return consts, origconsts, nonconsts


@register_canonicalize("shape_unsafe")
@register_stabilize("shape_unsafe")
@node_rewriter([Dot])
def local_0_dot_x(fgraph, node):
    x, y = node.inputs
    if (
        get_underlying_scalar_constant_value(
            x, only_process_constants=False, raise_not_constant=False
        )
        == 0
        or get_underlying_scalar_constant_value(
            y, only_process_constants=False, raise_not_constant=False
        )
        == 0
    ):
        return [zeros((x.shape[0], y.shape[1]), dtype=node.outputs[0].type.dtype)]


@register_stabilize
@node_rewriter([blockwise_of(BlockDiagonal)])
def local_block_diag_dot_to_dot_block_diag(fgraph, node):
    r"""
    Perform the rewrite ``dot(block_diag(A, B), C) -> concat(dot(A, C), dot(B, C))``

    BlockDiag results in the creation of a matrix of shape ``(n1 * n2, m1 * m2)``. Because dot has complexity
    of approximately O(n^3), it's always better to perform two dot products on the smaller matrices, rather than
    a single dot on the larger matrix.
    """
    # Check that the BlockDiagonal is an input to a Dot node:
    for client in itertools.chain.from_iterable(
        get_clients_at_depth(fgraph, node, depth=i) for i in [1, 2]
    ):
        if client.op not in (_dot, _matmul):
            continue

        [blockdiag_result] = node.outputs
        blockdiag_inputs = node.inputs

        dot_op = client.op

        try:
            client_idx = client.inputs.index(blockdiag_result)
        except ValueError:
            # If the blockdiag result is not an input to the dot, there is at least one Op between them.
            # We allow left expand_dims (DimShuffle), which is introduced automatically by Blockwise to equalize number of batch dims,
            # But does not change the semantics of the graph
            for ancestor in client.inputs:
                if (
                    ancestor.owner is not None
                    and (
                        isinstance(ancestor.owner.op, DimShuffle)
                        and ancestor.owner.op.is_left_expand_dims
                    )
                    and blockdiag_result in ancestor.owner.inputs
                ):
                    client_idx = client.inputs.index(ancestor)
                    break
            else:  # no-break
                # Not a simple left expand_dims between dot and block_diag
                return None

        other_input = client.inputs[1 - client_idx]

        split_axis = -2 if client_idx == 0 else -1
        split_size_axis = -1 if client_idx == 0 else -2

        other_dot_input_split = split(
            other_input,
            splits_size=[
                component.shape[split_size_axis] for component in blockdiag_inputs
            ],
            n_splits=len(blockdiag_inputs),
            axis=split_axis,
        )

        split_dot_results = [
            dot_op(component, other_split)
            if client_idx == 0
            else dot_op(other_split, component)
            for component, other_split in zip(blockdiag_inputs, other_dot_input_split)
        ]
        new_output = concat_with_broadcast(split_dot_results, axis=split_axis)

        copy_stack_trace(node.outputs[0], new_output)
        return {client.outputs[0]: new_output}


@register_canonicalize
@node_rewriter([Dot, _matmul])
def local_lift_transpose_through_dot(fgraph, node):
    r"""Perform the rewrite ``dot(x,y).T -> dot(y.T, x.T)``.

    These rewrites "lift" (propagate towards the inputs) `DimShuffle`
    through dot product.  It allows to put the graph in a more standard shape,
    and to later merge consecutive `DimShuffle`\s.
    """

    clients = fgraph.clients[node.out]

    if len(clients) != 1:
        # If the dot is used in more than one place, we don't want to duplicate it
        return None

    [(client, _)] = clients

    if not (
        isinstance(client.op, DimShuffle)
        and client.op.is_left_expanded_matrix_transpose
    ):
        return None

    x, y = node.inputs
    # Output is dot product of transposed inputs in reverse order
    ret = node.op(y.mT, x.mT)

    # Copy over stack trace to output from result of dot-product
    copy_stack_trace(node.out, ret)

    replaced_client = client.out
    ret = atleast_Nd(ret, n=replaced_client.type.ndim)

    return {replaced_client: ret}


@register_canonicalize
@register_stabilize
@node_rewriter([_matmul, Dot])
def dot_diag_to_elemwise(fgraph, node):
    """Replace matmul with a diagonal operand by elementwise scaling.

    dot(D1, D2) -> alloc_diag(diagonal(D1) * diagonal(D2))   (both diagonal)
    dot(D, X) -> diagonal(D)[..., :, None] * X   (row scaling)
    dot(X, D) -> X * diagonal(D)[..., None, :]   (column scaling)
    """
    a, b = node.inputs
    old_out = node.outputs[0]

    def is_diagonal(var):
        if var.ndim < 2:
            return False
        rows, cols = var.type.shape[-2:]
        if rows is not None and cols is not None and rows != cols:
            return False
        return check_assumption(fgraph, var, DIAGONAL)

    a_is_diag = is_diagonal(a)
    b_is_diag = is_diagonal(b)

    if a_is_diag and b_is_diag:
        a_diag = diagonal(a, axis1=-2, axis2=-1)
        b_diag = diagonal(b, axis1=-2, axis2=-1)
        new_out = alloc_diag(a_diag * b_diag, axis1=-2, axis2=-1)
        copy_stack_trace(old_out, new_out)
        return [new_out]

    if a_is_diag:
        a_diag = diagonal(a, axis1=-2, axis2=-1)
        new_out = a_diag[..., :, None] * b
        copy_stack_trace(old_out, new_out)
        return [new_out]

    if b_is_diag:
        b_diag = diagonal(b, axis1=-2, axis2=-1)
        new_out = a * b_diag[..., None, :]
        copy_stack_trace(old_out, new_out)
        return [new_out]


def _batched_matmul_to_core_matmul(fgraph, node, allow_reshape: bool):
    """Move batch dimensions of matmul operands to core matmul

    Example, if x has batch dimensions that don't overlap with batch dimensions of y
    x @ y -> (x.reshape(-1, x.shape[-1]) @ y).reshape(*x.shape[:-1], y.shape[-1])

    It also works for batch dimensions of y that don't overlap with batch dimensions of x

    The rewrite only uses reshape when mixing dimensions, and it can refuse to apply if `allow_reshape=False`
    """

    x, y = node.inputs
    batch_ndim = node.op.batch_ndim(node)

    x_axis_to_merge = [
        i
        for i, (bcast_x, bcast_y) in enumerate(
            zip(x.type.broadcastable[:-2], y.type.broadcastable[:-2])
        )
        if bcast_y and not bcast_x
    ]

    y_axis_to_merge = [
        i
        for i, (bcast_x, bcast_y) in enumerate(
            zip(x.type.broadcastable[:-2], y.type.broadcastable[:-2])
        )
        if bcast_x and not bcast_y
    ]

    if not (x_axis_to_merge or y_axis_to_merge):
        return None

    x_shape = tuple(x.shape)
    y_shape = tuple(y.shape)
    x_is_row = x.type.broadcastable[-2]
    y_is_col = y.type.broadcastable[-1]
    n_x_axis_to_merge = len(x_axis_to_merge)
    n_y_axis_to_merge = len(y_axis_to_merge)
    n_axis_to_merge = n_x_axis_to_merge + n_y_axis_to_merge

    x_stacked, y_stacked = x, y
    dims_were_merged = False

    if n_x_axis_to_merge:
        # ravel batch dimensions of x on the core (m) axis
        x_axis_destination = tuple(range(-n_x_axis_to_merge - 2, -2))
        x_stacked = moveaxis(x, x_axis_to_merge, x_axis_destination)
        if x_is_row:
            # x was a row matrix, squeeze it to clean up the graph
            x_stacked = x_stacked.squeeze(-2)
        if n_x_axis_to_merge > 1 or not x_is_row:
            if not allow_reshape:
                # TODO: We could allow the y rewrite to go on
                # Or just move one axis (the largest) if x is row
                return None

            # Ravel moved batch dims together with (m) if needed
            x_stacked_shape = tuple(x_stacked.shape)
            x_stacked = x_stacked.reshape(
                (*x_stacked_shape[: batch_ndim - n_x_axis_to_merge], -1, x_shape[-1])
            )
            dims_were_merged = True

    if n_y_axis_to_merge:
        # ravel batch dimensions of y on the core (n) axis
        y_axis_destination = tuple(range(-n_y_axis_to_merge - 1, -1))
        y_stacked = moveaxis(y, y_axis_to_merge, y_axis_destination)
        if y_is_col:
            # y was a column matrix, squeeze it to clean up the graph
            y_stacked = y_stacked.squeeze(-1)
        if n_y_axis_to_merge > 1 or not y_is_col:
            if not allow_reshape:
                # TODO: We could allow the x rewrite to go on
                # Or just move one axis (the largest) if y is col
                return None
            # Ravel moved batch dims together with (n) if needed
            y_stacked_shape = tuple(y_stacked.shape)
            y_stacked = y_stacked.reshape(
                (*y_stacked_shape[: batch_ndim - n_y_axis_to_merge], y_shape[-2], -1)
            )
            dims_were_merged = True

    # Squeeze x_dims corresponding to merged dimensions of y
    x_axis_to_squeeze = np.array(y_axis_to_merge)
    for i in reversed(x_axis_to_merge):
        # The corresponding dimensions of y may have shifted when we merged dimensions of x
        x_axis_to_squeeze[x_axis_to_squeeze > i] -= 1
    x_stacked = x_stacked.squeeze(tuple(x_axis_to_squeeze))

    # Same for y
    y_axis_to_squeeze = np.array(x_axis_to_merge)
    for i in reversed(y_axis_to_merge):
        y_axis_to_squeeze[y_axis_to_squeeze > i] -= 1
    y_stacked = y_stacked.squeeze(tuple(y_axis_to_squeeze))

    out_stacked = x_stacked @ y_stacked

    # Split back any merged dimensions
    if dims_were_merged:
        x_merged_shapes = [x_shape[i] for i in x_axis_to_merge]
        if not x_is_row:
            # Otherwise we handle that later with expand_dims, which is cleaner
            x_merged_shapes.append(x_shape[-2])
        y_merged_shapes = [y_shape[i] for i in y_axis_to_merge]
        if not y_is_col:
            # Otherwise we handle that later with expand_dims, which is cleaner
            y_merged_shapes.append(y_shape[-1])
        out_stacked_shape = tuple(out_stacked.shape)
        out_unstacked = out_stacked.reshape(
            (
                *out_stacked_shape[: batch_ndim - n_axis_to_merge],
                *x_merged_shapes,
                *y_merged_shapes,
            )
        )
    else:
        out_unstacked = out_stacked

    # Add back dummy row, col axis
    # We do this separately to avoid the reshape as much as we can
    if y_is_col and (n_y_axis_to_merge or dims_were_merged):
        out_unstacked = expand_dims(out_unstacked, -1)
    if x_is_row and (n_x_axis_to_merge or dims_were_merged):
        out_unstacked = expand_dims(out_unstacked, -n_y_axis_to_merge - 2)

    # Move batch axis back to their original location
    source = range(-n_axis_to_merge - 2, 0)
    destination = (*x_axis_to_merge, -2, *y_axis_to_merge, -1)
    out = moveaxis(out_unstacked, source, destination)
    return [out]


@register_canonicalize
@node_rewriter(tracks=[_matmul])
def local_batched_matmul_to_core_matmul(fgraph, node):
    # Allow passing batch dimensions of matmul to core vector / column matrices
    return _batched_matmul_to_core_matmul(fgraph, node, allow_reshape=False)


@register_specialize
@node_rewriter(tracks=[_matmul])
def local_batched_matmul_to_core_matmul_with_reshape(fgraph, node):
    # Allow stacking batch dimensions of matmul with core dimensions, with a reshape operation
    # We only apply this in specialize, because grahs with reshape are hard to work with
    return _batched_matmul_to_core_matmul(fgraph, node, allow_reshape=True)


@register_canonicalize
@register_specialize
@node_rewriter([_matmul, Dot])
def local_dot_to_mul(fgraph, node):
    """Rewrite dots that correspond to multiplication without summation."""
    a, b = node.inputs

    # Check if we have matrix-matrix product: (..., m, 1) * (..., 1, n) -> (..., m, n)
    if not (a.type.shape[-1] == 1 or b.type.shape[-2] == 1):
        return None

    # Add specify_shape for unknown dimensions that must be 1
    # To avoid runtime broadcast error by multiply
    if a.type.shape[-1] != 1:
        a = specify_shape(a, (..., None, 1))
    if b.type.shape[-2] != 1:
        b = specify_shape(b, (..., 1, None))

    new_out = mul(a, b)
    copy_stack_trace(node.out, new_out)
    return [new_out]


for pair in (
    (cosh, arccosh),
    (tanh, arctanh),
    (sinh, arcsinh),
    (_conj, _conj),
    (neg, neg),
    (reciprocal, reciprocal),
):
    # Create a simple PatternNodeRewriter for each pair of opposite ops
    # instead of a general Op that is called to often for very few hits
    for op, inv_op in (pair, reversed(pair)):
        rewrite = PatternNodeRewriter(
            (op, (inv_op, "x")),
            "x",
            allow_multiple_clients=True,
            allow_cast=True,
            name=f"useless_{op}_of_{inv_op}",
        )
        if op is not neg:
            # `local_neg_to_mul` already cancels neg(neg(x)) during
            # canonicalize, so matching the pattern there as well is wasted
            # work in the equilibrium loop. It is still needed in specialize,
            # where `local_neg_to_mul` does not run.
            register_canonicalize(rewrite)
        register_specialize(rewrite)

        if op is inv_op:
            break  # Same Op, no need to define two rewrites


def rewrite_unary_inverse_through_switch(fgraph, node, simplify):
    """Apply a unary inverse directly or through one switch.

    f(switch(c, g(x), k)) -> switch(c, simplify(f(g(x))), fold(f(k)))

    Lift only when at least one arm matches an inverse simplification and both
    arms can be reduced immediately. The other arm can simplify or fold to a
    constant.

    Moving a unary operation across the switch can hide a simplification with
    its consumer. Keeping ``exp`` outside the switch in
    ``log1p(exp(switch(c, x, k)))`` lets the composition stabilize to
    ``softplus(switch(c, x, k))``.
    """
    [value] = node.inputs
    inner_op = value.owner_op
    if not isinstance(inner_op, Elemwise):
        return None

    outer_op = node.op.scalar_op
    dtype = node.out.dtype

    if isinstance(inner_op.scalar_op, ps.Switch):
        if value.type.numpy_dtype.kind == "c":
            return None

        condition, *branches = value.owner.inputs
        # A promoted inner result may have rounded at its original dtype.
        replacements = [
            simplify(outer_op, branch, dtype) if branch.dtype == value.dtype else None
            for branch in branches
        ]
        if all(replacement is None for replacement in replacements):
            return None

        for index, (branch, replacement) in enumerate(
            zip(branches, replacements, strict=True)
        ):
            if replacement is not None:
                continue
            if not (
                isinstance(branch, TensorConstant) and all(branch.type.broadcastable)
            ):
                return None
            # Fold the constant arm after the original switch's dtype promotion.
            argument = constant(branch.data, dtype=value.dtype)
            folded = constant_folding.transform(fgraph, node.op(argument).owner)
            if not folded:
                return None
            [replacements[index]] = folded

        result = switch(condition, *replacements)
    else:
        result = simplify(outer_op, value, dtype)
        if result is None:
            return None

    copy_stack_trace(node.out, result)
    return [result]


def exp_log_replacement(outer_op, value, dtype):
    inner_op = value.owner_op
    if not isinstance(inner_op, Elemwise):
        return None

    match outer_op, inner_op.scalar_op:
        case (ps.Log(), ps.Exp()) | (ps.Log1p(), ps.Expm1()):
            # log(exp(x)) -> x and log1p(expm1(x)) -> x
            [x] = value.owner.inputs
            return cast(x, dtype)
        case ps.Log(), ps.Mul() if (
            len(value.owner.inputs) == 2 and value.type.numpy_dtype.kind != "c"
        ):
            # log(c * exp(x)) -> log(c) + x, retaining c's log domain.
            left, right = value.owner.inputs
            for factor, coefficient in ((left, right), (right, left)):
                match factor.owner_op_and_inputs:
                    case Elemwise(ps.Exp()), x:
                        return add(log(cast(coefficient, dtype)), cast(x, dtype))
        case ps.Log(), ps.TrueDiv() if value.type.numpy_dtype.kind != "c":
            numerator, denominator = value.owner.inputs
            match numerator.owner_op_and_inputs:
                case Elemwise(ps.Exp()), x:
                    # log(exp(x) / c) -> x - log(c)
                    return sub(cast(x, dtype), log(cast(denominator, dtype)))
                case Elemwise(ps.Mul()), left, right:
                    # log(c * exp(x) / d) -> x + log(c / d)
                    # Keep the quotient together since c and d can both be negative.
                    for factor, coefficient in ((left, right), (right, left)):
                        match factor.owner_op_and_inputs:
                            case Elemwise(ps.Exp()), x:
                                ratio = true_div(
                                    cast(coefficient, dtype), cast(denominator, dtype)
                                )
                                return add(cast(x, dtype), log(ratio))
            match denominator.owner_op_and_inputs:
                case Elemwise(ps.Exp()), x:
                    return sub(log(cast(numerator, dtype)), cast(x, dtype))
        case ps.Exp(), ps_math.Softplus():
            # exp(softplus(x)) -> 1 + exp(x)
            [x] = value.owner.inputs
            return add(np.asarray(1, dtype=dtype), exp(x))
        case ps.Expm1(), ps_math.Softplus():
            # expm1(softplus(x)) -> exp(x)
            [x] = value.owner.inputs
            return exp(x)
    return None


@register_canonicalize
@register_specialize
@node_rewriter([log, log1p, exp, expm1])
def local_exp_log(fgraph, node):
    """Simplify exp and log compositions that need no new domain guard.

    Through a switch, at least one arm must match a pair below and the other
    must simplify or fold immediately.

    log(exp(x)) -> x
    log(c * exp(x)) -> log(c) + x
    log(exp(x) / c) -> x - log(c)
    log(c / exp(x)) -> log(c) - x
    log(c * exp(x) / d) -> x + log(c / d)
    log1p(expm1(x)) -> x
    exp(softplus(x)) -> 1 + exp(x)
    expm1(softplus(x)) -> exp(x)
    """
    return rewrite_unary_inverse_through_switch(fgraph, node, exp_log_replacement)


@register_stabilize
@node_rewriter([log])
def local_log_expm1(fgraph, node):
    """``log(expm1(x)) -> x + log1mexp(-x)`` to avoid overflow."""
    [value] = node.inputs
    match value.owner_op_and_inputs:
        case Elemwise(ps.Expm1()), x if value.type.numpy_dtype.kind == "f":
            x = cast(x, value.dtype)
            result = x + log1mexp(-x)
            result.tag.values_eq_approx = values_eq_approx_remove_inf
            copy_stack_trace(node.out, result)
            return [result]


def negated_float_argument(value):
    """Return the argument of an exact, type-preserving floating-point negation."""
    if value.type.numpy_dtype.kind != "f":
        return None

    match value.owner_op_and_inputs:
        case (
            (Elemwise(ps.Neg()), x)
            | (
                Elemwise(ps.Mul()),
                TensorConstant(unique_value=-1),
                x,
            )
            | (Elemwise(ps.Mul()), x, TensorConstant(unique_value=-1))
        ) if x.type == value.type:
            return x
    return None


def neg_softplus_replacement(outer_op, value, dtype):
    positive = negated_float_argument(value)
    if positive is None or positive.owner_op != softplus:
        return None

    [x] = positive.owner.inputs
    x = cast(x, dtype)
    match outer_op:
        case ps_math.Log1mexp():
            return -softplus(-x)
        case ps.Exp():
            return sigmoid(-x)
        case ps.Expm1():
            return -sigmoid(x)


@register_stabilize
@node_rewriter([log1mexp])
def local_log1mexp_neg_softplus(fgraph, node):
    """``log1mexp(-softplus(x)) -> -softplus(-x)``."""
    replacements = rewrite_unary_inverse_through_switch(
        fgraph, node, neg_softplus_replacement
    )
    if replacements is not None:
        replacements[0].tag.values_eq_approx = values_eq_approx_remove_inf
    return replacements


@register_specialize
@node_rewriter([exp, expm1])
def local_exp_neg_softplus(fgraph, node):
    """exp(-softplus(x)) -> sigmoid(-x); expm1(-softplus(x)) -> -sigmoid(x).

    Run after stabilization. The sigmoid pullback can round to zero while the
    derivative of the original expression is still representable.
    """
    return rewrite_unary_inverse_through_switch(fgraph, node, neg_softplus_replacement)


@register_canonicalize
@register_specialize
@node_rewriter([sqrt, sqr])
def local_sqrt_sqr(fgraph, node):
    x = node.inputs[0]

    if not (x.owner and isinstance(x.owner.op, Elemwise)):
        return

    prev_op = x.owner.op.scalar_op
    node_op = node.op.scalar_op

    # Case for sqrt(sqr(x)) -> |x|
    if isinstance(prev_op, ps.Sqr) and isinstance(node_op, ps.Sqrt):
        new_out = pt_abs(x.owner.inputs[0])
        old_out = node.outputs[0]

        # Handle potential integer to float cast by sqr
        if new_out.dtype != old_out.dtype:
            new_out = cast(new_out, old_out.dtype)
        return [new_out]

    # Case for sqr(sqrt(x)) -> switch(x >= 0, x, nan)
    if isinstance(prev_op, ps.Sqrt) and isinstance(node_op, ps.Sqr):
        x = x.owner.inputs[0]
        old_out = node.outputs[0]
        new_out = switch(ge(x, 0), x, np.asarray(np.nan, old_out.dtype))

        return [new_out]


@register_canonicalize
@register_stabilize
@register_specialize
@node_rewriter([pt_abs])
def local_useless_abs(fgraph, node):
    # Case for abs(x) -> x, when x is already non-negative
    [x] = node.inputs

    if x.dtype.startswith("complex") or not _is_provably_non_negative(x):
        return

    return [x]


@register_stabilize("shape_unsafe")
@register_specialize("shape_unsafe")
@node_rewriter([pt_abs])
def local_abs_mul_unit(fgraph, node):
    """abs(u * x) -> abs(x), when every element of u has unit magnitude."""
    [inp] = node.inputs
    match inp.owner_op_and_inputs:
        case (Elemwise(ps.Mul()), *factors):
            rest = [
                x for x in factors if not check_assumption(fgraph, x, UNIT_MAGNITUDE)
            ]
            if len(rest) == len(factors):
                return
            magnitude = pt_abs(variadic_mul(*rest).astype(inp.dtype))
            return [broadcast_like_elemwise(magnitude, node, fgraph=fgraph)]


@register_stabilize
@register_specialize
@node_rewriter([sign])
def local_sign_unit(fgraph, node):
    """sign(u) -> u and sign(u * x) -> u * sign(x), when abs(u) == 1."""
    [inp] = node.inputs
    if check_assumption(fgraph, inp, UNIT_MAGNITUDE):
        return [inp]
    if inp.type.numpy_dtype.kind not in "fc":
        return
    match inp.owner_op_and_inputs:
        case (Elemwise(ps.Mul()), *factors):
            unit = [x for x in factors if check_assumption(fgraph, x, UNIT_MAGNITUDE)]
            if not unit:
                return
            rest = [x for x in factors if x not in unit]
            return [variadic_mul(*unit) * sign(variadic_mul(*rest).astype(inp.dtype))]


@register_stabilize
@register_specialize
@node_rewriter([log])
def local_log_sqrt_sqr(fgraph, node):
    """log(sqrt(x)) -> 0.5 * log(x); log(abs(sqr(x))) -> 2 * log(abs(x))."""
    [x] = node.inputs
    with_abs = False
    match x.owner_op_and_inputs:
        case (Elemwise(ps.Abs()), inner):
            x = inner
            with_abs = True

    match x.owner_op_and_inputs:
        case (Elemwise(ps.Sqrt()), inner) if not with_abs:
            factor, inner_out = 0.5, log(inner)
        case (Elemwise(ps.Sqr()), inner):
            if not with_abs and inner.type.numpy_dtype.kind == "c":
                if isinstance(inner.owner_op, Prod):
                    return [log(sign(x)) + 2 * log(pt_abs(inner))]
                return
            factor, inner_out = 2.0, log(pt_abs(inner))
        case _:
            return

    old_out = node.outputs[0]
    new_out = mul(as_tensor_variable(factor, dtype=old_out.dtype), inner_out)
    if new_out.dtype != old_out.dtype:
        new_out = cast(new_out, old_out.dtype)

    copy_stack_trace(node.out, new_out)
    return [new_out]


def exp_log_with_domain_replacement(outer_op, value, dtype):
    inner_op = value.owner_op
    if not (isinstance(inner_op, Elemwise) and value.type.numpy_dtype.kind != "c"):
        return None

    match outer_op, inner_op.scalar_op:
        case ps.Exp(), ps.Log():
            # exp(log(x)) -> x
            [x] = value.owner.inputs
            valid, result = ge(x, 0), x
        case ps.Exp(), ps.Log1p():
            # exp(log1p(x)) -> 1 + x
            [x] = value.owner.inputs
            one = np.asarray(1, dtype=dtype)
            # For x = -p, use p <= 1 instead of -p >= -1 so the sigmoid
            # upper-bound rewrite can see p directly.
            match x.owner_op_and_inputs:
                case (Elemwise(ps.Neg()), p) | (
                    Elemwise(ps.Mul()),
                    TensorConstant(unique_value=-1),
                    p,
                ) if p.type == x.type and p.type.numpy_dtype.kind == "f":
                    valid, result = le(p, 1), sub(one, p)
                case _:
                    valid, result = ge(x, -1), add(one, x)
        case ps.Expm1(), ps.Log():
            # expm1(log(x)) -> x - 1
            [x] = value.owner.inputs
            valid, result = ge(x, 0), sub(x, np.asarray(1, dtype=dtype))
        case ps.Expm1(), ps.Log1p():
            # expm1(log1p(x)) -> x
            [x] = value.owner.inputs
            valid, result = ge(x, -1), x
        case ps.Exp(), ps_math.Log1mexp():
            # exp(log1mexp(x)) -> -expm1(x)
            [x] = value.owner.inputs
            valid, result = le(x, 0), neg(expm1(x))
        case ps.Expm1(), ps_math.Log1mexp():
            # expm1(log1mexp(x)) -> -exp(x)
            [x] = value.owner.inputs
            valid, result = le(x, 0), neg(exp(x))
        case ps_math.Softplus(), ps.Log():
            # softplus(log(x)) -> log1p(x)
            [x] = value.owner.inputs
            valid, result = ge(x, 0), log1p(x)
        case ps_math.Log1mexp(), ps.Log():
            # log1mexp(log(x)) -> log1p(-x)
            [x] = value.owner.inputs
            valid, result = ge(x, 0), log1p(-x)
        case ps_math.Log1mexp(), ps.Log1p():
            # log1mexp(log1p(-p)) -> log(p), retaining the upper bound on p.
            [x] = value.owner.inputs
            p = negated_float_argument(x)
            if p is None:
                valid, result = ge(x, -1), log(-cast(x, dtype))
            else:
                valid, result = le(p, 1), log(p)
        case ps_math.Log1mexp(), ps_math.Log1mexp():
            # log1mexp(log1mexp(x)) -> x
            [x] = value.owner.inputs
            valid, result = le(x, 0), x
        case _:
            return None

    return switch(valid, result, np.asarray(np.nan, dtype=dtype))


@register_specialize
@node_rewriter([exp, expm1, log1pexp, log1mexp])
def local_exp_log_nan_switch(fgraph, node):
    """Simplify exp and log compositions while preserving their real domains.

    Computing log survival from a support-masked log CDF can produce two log
    complements when the log CDF is itself written as a complement. Cancel the
    two complements on the valid arm before differentiation to preserve
    far-tail gradients.

    exp(log(x)) -> switch(x >= 0, x, nan)
    exp(switch(c, log(x), -inf)) -> switch(c, switch(x >= 0, x, nan), 0)
    exp(log1p(-p)) -> switch(p <= 1, 1 - p, nan)
    log1mexp(log1p(-p)) -> switch(p <= 1, log(p), nan)
    log1mexp(log1mexp(x)) -> switch(x <= 0, x, nan)
    log1mexp(switch(c, log1mexp(x), -inf)) -> switch(c, switch(x <= 0, x, nan), -0.0)
    """
    return rewrite_unary_inverse_through_switch(
        fgraph, node, exp_log_with_domain_replacement
    )


@register_canonicalize
@register_stabilize
@register_specialize
@node_rewriter([log])
def local_log_div(fgraph, node):
    """Rewrite log(reciprocal(x)) -> -log(x) and log(a / b) -> log(a) - log(b).

    A reciprocal is just ``1 / x``; log(a / b) only splits when a positive
    constant operand is involved, so its log folds and the op count stays flat.
    """
    (inp,) = node.inputs
    if inp.type.numpy_dtype.kind == "c":
        return None
    if not (inp.owner and isinstance(inp.owner.op, Elemwise)):
        return None
    scalar_op = inp.owner.op.scalar_op

    if isinstance(scalar_op, ps.Reciprocal):
        return [neg(log(inp.owner.inputs[0]))]

    if isinstance(scalar_op, ps.TrueDiv):
        num, den = inp.owner.inputs
        if (isinstance(num, Constant) and _is_provably_positive(num, strict=True)) or (
            isinstance(den, Constant) and _is_provably_positive(den, strict=True)
        ):
            out_dtype = node.outputs[0].dtype
            return [log(num.astype(out_dtype)) - log(den.astype(out_dtype))]


@register_canonicalize
@register_stabilize
@register_specialize
@node_rewriter([sign])
def local_sign_div(fgraph, node):
    """Rewrite sign of a reciprocal or division from a known-sign operand.

    sign(reciprocal(x)) -> sign(x). For sign(a / b): a provably positive side ->
    ``sign(other)``; a negative constant side -> ``-sign(other)``. Bails out
    otherwise.
    """
    (inp,) = node.inputs
    if inp.type.numpy_dtype.kind == "c":
        return
    if not (inp.owner and isinstance(inp.owner.op, Elemwise)):
        return None
    scalar_op = inp.owner.op.scalar_op

    if isinstance(scalar_op, ps.Reciprocal):
        return [sign(inp.owner.inputs[0])]

    if not isinstance(scalar_op, ps.TrueDiv):
        return None

    num, den = inp.owner.inputs

    if _is_provably_positive(num, strict=True):
        return [sign(den)]
    if _is_provably_positive(den, strict=True):
        return [sign(num)]

    for side, other in ((num, den), (den, num)):
        if isinstance(side, Constant) and np.all(np.asarray(side.data) < 0):
            return [neg(sign(other))]


@register_canonicalize
@register_stabilize
@register_specialize
@node_rewriter([sign])
def local_useless_sign(fgraph, node):
    """sign(x) -> ones_like(x), when x is provably strictly positive.

    A failed Cholesky factorization yields NaN, which this rewrite replaces
    with 1 when the proof runs through a Cholesky diagonal; the
    log-determinant path still propagates the NaN.
    """
    [x] = node.inputs
    if _is_provably_positive(x, strict=True):
        new = ones_like(x, dtype=node.outputs[0].dtype)
        copy_stack_trace(node.outputs[0], new)
        return [new]


@register_canonicalize
@register_stabilize
@register_specialize
@node_rewriter([sign])
def local_sign_prod(fgraph, node):
    """sign(prod(x)) -> prod(sign(x)); sign(sqr(x)) -> sqr(sign(x)).

    Stabilize floating-point signs/phases without forming the magnitude first.
    Look through one DimShuffle, preserving accumulation and output dtype guards.
    """
    [arg] = node.inputs
    dimshuffle = None
    match arg.owner_op_and_inputs:
        case (DimShuffle() as dimshuffle, inner):
            arg = inner
    if arg.type.numpy_dtype.kind not in "fc":
        return
    match arg.owner_op_and_inputs:
        case (Prod(axis=axis, acc_dtype=acc_dtype), inner) if (
            np.dtype(acc_dtype).kind in "fc" and inner.type.numpy_dtype.kind != "b"
        ):
            if inner.type.numpy_dtype.kind == "c" and arg.type.numpy_dtype.kind == "f":
                return
            new = prod(sign(inner), axis=axis, dtype=arg.dtype)
        case (Elemwise(ps.Sqr()), inner):
            if inner.type.numpy_dtype.kind not in "fc":
                return
            new = sqr(sign(inner))
        case _:
            return
    if dimshuffle is not None:
        new = dimshuffle(new)
    if new.dtype != node.out.dtype:
        new = cast(new, dtype=node.out.dtype)
    copy_stack_trace(node.out, new)
    return [new]


@register_canonicalize
@register_specialize
@node_rewriter([Sum])
def local_sumsqr2dot(fgraph, node):
    """
    This rewrite detects
    ``pt.sqr(W.dimshuffle("x", 0, 1) * G.dimshuffle(0, "x", 1) ).sum(axis=(1, 2))``
    and converts it to ``pt.dot(pt.sqr(G), pt.sqr(W).sum(axis=0))``.
    """
    if node.op.axis == (1, 2):
        in1 = node.inputs[0]
        out = node.outputs[0]

        if (
            in1.owner
            and isinstance(in1.owner.op, Elemwise)
            and isinstance(in1.owner.op.scalar_op, ps.Sqr)
        ):
            in_sqr = in1.owner.inputs[0]
            if (
                in_sqr.owner
                and isinstance(in_sqr.owner.op, Elemwise)
                and isinstance(in_sqr.owner.op.scalar_op, ps.Mul)
                and len(in_sqr.owner.inputs) == 2
            ):
                in_mul1, in_mul2 = in_sqr.owner.inputs

                if (
                    isinstance(in_mul1.owner.op, DimShuffle)
                    and in_mul1.owner.op.new_order == ("x", 0, 1)
                    and isinstance(in_mul2.owner.op, DimShuffle)
                    and in_mul2.owner.op.new_order == (0, "x", 1)
                ):
                    W = in_mul1.owner.inputs[0]
                    G = in_mul2.owner.inputs[0]

                    new_out = dot(sqr(G), sqr(W).sum(axis=0))
                    if new_out.dtype != out.dtype:
                        new_out = cast(new_out, dtype=out.dtype)
                    return [new_out]


@register_specialize
@node_rewriter([mul, true_div])
def local_mul_exp_to_exp_add(fgraph, node):
    """Combine exponentials when at least one original evaluation disappears.

    exp(x) * exp(y) -> exp(x + y)
    exp(x) / exp(y) -> exp(x - y)
    """
    exp_inputs = [
        n
        for n in node.inputs
        if n.owner
        and isinstance(n.owner.op, Elemwise)
        and isinstance(n.owner.op.scalar_op, ps.Exp)
    ]
    # At least one exponential must be exclusive to this node. Repeated input
    # edges count as the same consumer.
    if len(exp_inputs) >= 2 and any(
        all(client is node for client, _ in fgraph.clients[n]) for n in exp_inputs
    ):
        # Mul -> add; TrueDiv -> sub
        orig_op, new_op = mul, add
        if isinstance(node.op.scalar_op, ps.TrueDiv):
            orig_op, new_op = true_div, sub
        new_out = exp(new_op(*(n.owner.inputs[0] for n in exp_inputs)))
        if new_out.dtype != node.outputs[0].dtype:
            new_out = cast(new_out, dtype=node.outputs[0].dtype)
        # The original Mul may have more than two factors, some of which may not be exp nodes.
        # If so, we keep multiplying them with the new exp(sum) node.
        # E.g.: e^x * y * e^z * w --> e^(x+z) * y * w
        rest = [
            n
            for n in node.inputs
            if not (
                n.owner
                and isinstance(n.owner.op, Elemwise)
                and isinstance(n.owner.op.scalar_op, ps.Exp)
            )
        ]
        if len(rest) > 0:
            new_out = orig_op(new_out, *rest)
            if new_out.dtype != node.outputs[0].dtype:
                new_out = cast(new_out, dtype=node.outputs[0].dtype)
        return [new_out]
    return None


@register_specialize
@node_rewriter([true_div])
def local_div_exp_to_mul_exp(fgraph, node):
    """Replace division by an exponential when it is the only consumer.

    a / exp(x) -> a * exp(-x)

    The client check avoids adding an exponential when the denominator is
    shared. The new exponential can combine with others if the numerator
    contains them.
    """
    num, denom = node.inputs

    if not (
        denom.owner
        and isinstance(denom.owner.op, Elemwise)
        and isinstance(denom.owner.op.scalar_op, ps.Exp)
        # A shared denominator would leave both exponentials in the graph.
        and all(client is node for client, _ in fgraph.clients[denom])
    ):
        return None

    exp_arg = denom.owner.inputs[0]
    new_out = num * exp(neg(exp_arg))
    if new_out.dtype != node.outputs[0].dtype:
        new_out = cast(new_out, dtype=node.outputs[0].dtype)
    copy_stack_trace(node.outputs[0], new_out)
    return [new_out]


@register_specialize
@node_rewriter([mul, true_div])
def local_mul_pow_to_pow_add(fgraph, node):
    """
    This rewrite detects a^x * a^y and converts it to a^(x+y).
    Similarly, a^x / a^y becomes a^(x-y).
    """
    # search for pow-s and group them by their bases
    pow_nodes = defaultdict(list)
    rest = []
    for n in node.inputs:
        if (
            n.owner
            and isinstance(n.owner.op, Elemwise)
            and isinstance(n.owner.op.scalar_op, ps.Pow)
        ):
            base_node = n.owner.inputs[0]
            # exponent is at n.owner.inputs[1], but we need to store the full node
            # in case this particular power node remains alone and can't be rewritten
            pow_nodes[base_node].append(n)
        else:
            rest.append(n)

    # Can only do any rewrite if there are at least two pow-s with the same base
    can_rewrite = [k for k, v in pow_nodes.items() if len(v) >= 2]
    if len(can_rewrite) >= 1:
        # Mul -> add; TrueDiv -> sub
        orig_op, new_op = mul, add
        if isinstance(node.op.scalar_op, ps.TrueDiv):
            orig_op, new_op = true_div, sub
        pow_factors = []
        # Rewrite pow-s having the same base for each different base
        # E.g.: a^x * a^y --> a^(x+y)
        for base in can_rewrite:
            exponents = [n.owner.inputs[1] for n in pow_nodes[base]]
            new_node = base ** new_op(*exponents)
            if new_node.dtype != node.outputs[0].dtype:
                new_node = cast(new_node, dtype=node.outputs[0].dtype)
            pow_factors.append(new_node)
        # Don't forget about those sole pow-s that couldn't be rewriten
        sole_pows = [v[0] for k, v in pow_nodes.items() if k not in can_rewrite]
        # Combine the rewritten pow-s and other, non-pow factors of the original Mul
        # E.g.: a^x * y * b^z * a^w * v * b^t --> a^(x+z) * b^(z+t) * y * v
        if len(pow_factors) > 1 or len(sole_pows) > 0 or len(rest) > 0:
            new_out = orig_op(*pow_factors, *sole_pows, *rest)
            if new_out.dtype != node.outputs[0].dtype:
                new_out = cast(new_out, dtype=node.outputs[0].dtype)
        else:
            # if all factors of the original mul were pows-s with the same base,
            # we can get rid of the mul completely.
            new_out = pow_factors[0]
        return [new_out]


@register_stabilize
@register_specialize
@register_canonicalize
@node_rewriter([add, sub])
def local_expm1(fgraph, node):
    """Use expm1 to preserve small differences between an exponential and one.

    exp(x) - 1 -> expm1(x)
    -1 + exp(x) -> expm1(x)
    1 - exp(x) -> -expm1(x)
    """
    if len(node.inputs) != 2:
        # TODO: handle more than two inputs in add
        return None

    subtraction = isinstance(node.op.scalar_op, ps.Sub)
    # The operand opposite exp(x) is 1 for subtraction and -1 for addition.
    offset = 1 if subtraction else -1
    # Try exp(x) - 1 first for subtraction and -1 + exp(x) first for addition.
    exp_indices = (0, 1) if subtraction else (1, 0)
    for index in exp_indices:
        match node.inputs[index].owner_op_and_inputs:
            case Elemwise(ps.Exp()), x if (
                get_underlying_scalar_constant_value(
                    node.inputs[1 - index], raise_not_constant=False
                )
                == offset
            ):
                result = expm1(x)
                if subtraction and index == 1:
                    result = neg(result)
                return [
                    broadcast_like_elemwise(
                        result, node, fgraph=fgraph, stack_trace=True
                    )
                ]
    return None


@register_specialize
@register_stabilize
@register_canonicalize
@node_rewriter([mul])
def local_mul_switch_sink(fgraph, node):
    """
    This rewrite makes the following changes in the graph:

        pt.mul(A, pt.switch(cond, 0, iff), B) -> pt.switch(cond, 0, pt.mul(A, B, iff))
        pt.mul(A, pt.switch(cond, ift, 0), B) -> pt.switch(cond, pt.mul(A, B, ift), 0)

    ``A`` and ``B`` being several (or none) symbolic variables.
    This is useful because ``A`` and ``B`` may not be numerically stable and give
    NaN or inf values for cases where the switch returns 0.
    With this rewrite ``pt.grad(pt.switch(...))`` has the right behavior.

    Examples
    --------

        x -> f(x)
        x -> g(x)
        y = pt.switch(cond, f(x), g(x))

    without the rewrite:

        pt.grad(y, x) -> grad(f(x), x) * grad(y, f(x)) + grad(g(x), x) * grad(y, g(x))

    with the rewrite

        pt.grad(y, x) -> switch(cond, grad(f(x), x), 0) + switch(cond, 0, grad(g(x), x))

    This will be particularly useful for the lazy ``if`` because we skip an entire
    part of the graph.

    """
    for mul_inp_idx, mul_inp in enumerate(node.inputs):
        if mul_inp.owner and mul_inp.owner.op == switch:
            switch_node = mul_inp.owner
            # Look for a zero as the first or second branch of the switch
            for branch in range(2):
                zero_inp = underlying_zero = switch_node.inputs[1 + branch]

                # Allow zero inside a DimShuffle or Alloc
                if zero_inp.owner is not None and isinstance(
                    zero_inp.owner.op, DimShuffle | Alloc
                ):
                    underlying_zero = zero_inp.owner.inputs[0]

                if not (
                    isinstance(underlying_zero, TensorConstant)
                    and underlying_zero.unique_value == 0
                ):
                    continue

                switch_cond = switch_node.inputs[0]
                other_switch_input = switch_node.inputs[1 + (1 - branch)]

                listmul = list(node.inputs)
                listmul[mul_inp_idx] = other_switch_input
                fmul = mul(*listmul)

                # Copy over stacktrace for elementwise multiplication op
                # from previous elementwise multiplication op.
                # An error in the multiplication (e.g. errors due to
                # inconsistent shapes), will point to the
                # multiplication op.
                copy_stack_trace(node.outputs, fmul)

                if branch == 0:
                    fct = switch(switch_cond, zero_inp, fmul)
                else:
                    fct = switch(switch_cond, fmul, zero_inp)

                # Tell debug_mode than the output is correct, even if nan disappear
                fct.tag.values_eq_approx = values_eq_approx_remove_nan

                # Copy over stacktrace for switch op from both previous
                #  elementwise multiplication op and previous switch op,
                # because an error in this part can be caused by either
                # of the two previous ops.
                copy_stack_trace(node.outputs + switch_node.outputs, fct)
                return [fct]


@register_canonicalize
@node_rewriter([true_div, int_div])
def local_div_switch_sink(fgraph, node):
    """
    This rewrite makes the following changes in the graph:

        pt.div(pt.switch(cond, 0, iff), A) -> pt.switch(cond, 0, pt.div(iff, A))
        pt.div(pt.switch(cond, ift, 0), A) -> pt.switch(cond, pt.div(ift, A), 0)

    where ``A`` is a symbolic variable.

    This is useful because ``A`` may not be numerically stable and give
    ``nan`` or ``inf`` values for cases where the switch returns 0.

    See `local_mul_switch_sink` for more details.

    """
    num, denom = node.inputs

    if num.owner and num.owner.op == switch:
        switch_node = num.owner
        # Look for a zero as the first or second branch of the switch
        for branch in range(2):
            zero_inp = underlying_zero = switch_node.inputs[1 + branch]

            # Allow zero inside a DimShuffle or Alloc
            if zero_inp.owner is not None and isinstance(
                zero_inp.owner.op, DimShuffle | Alloc
            ):
                underlying_zero = zero_inp.owner.inputs[0]

            if not (
                isinstance(underlying_zero, TensorConstant)
                and underlying_zero.unique_value == 0
            ):
                continue

            switch_cond = switch_node.inputs[0]
            other_switch_input = switch_node.inputs[1 + (1 - branch)]

            fdiv = node.op(other_switch_input, denom)

            # Copy over stacktrace for elementwise division op
            # from previous elementwise multiplication op.
            # An error in the division (e.g. errors due to
            # inconsistent shapes or division by zero),
            # will point to the new division op.
            copy_stack_trace(node.outputs, fdiv)

            if branch == 0:
                fct = switch(switch_cond, zero_inp, fdiv)
            else:
                fct = switch(switch_cond, fdiv, zero_inp)

            # Tell debug_mode than the output is correct, even if nan disappear
            fct.tag.values_eq_approx = values_eq_approx_remove_nan

            # Copy over stacktrace for switch op from both previous
            # elementwise division op and previous switch op,
            # because an error in this part can be caused by either
            # of the two previous ops.
            copy_stack_trace(node.outputs + switch_node.outputs, fct)
            return [fct]


class AlgebraicCanonizer(NodeRewriter):
    r"""A `Rewriter` that rewrites algebraic expressions.

    The variable is a `node_rewriter`. It is best used
    with a `WalkingGraphRewriter` in in-to-out order.

    Usage: ``AlgebraicCanonizer(main, inverse, reciprocal, calculate)``

    Parameters
    ----------
    main
        A suitable `Op` class that is commutative, associative and
        takes one to an arbitrary number of inputs, e.g. add or
        mul
    inverse
        An `Op` class such that ``inverse(main(x, y), y) == x``
        (e.g. `sub` or `true_div`).
    reciprocal
        A function such that ``main(x, reciprocal(y)) == inverse(x, y)``
        (e.g. `neg` or `reciprocal`).
    calculate
        Function that takes a list of `numpy.ndarray` instances
        for the numerator, another list for the denumerator,
        and calculates ``inverse(main(\*num), main(\*denum))``. It
        takes a keyword argument, `aslist`. If ``True``, the value
        should be returned as a list of one element, unless
        the value is such that ``value = main()``. In that case,
        the return value should be an empty list.
    absorbing_element
        The absorbing (annihilating) element of `main`, if it has one, such
        that ``main(absorbing_element, x) == absorbing_element`` for every
        ``x`` (e.g. ``0`` for mul). When given, any `main` node with a
        constant `absorbing_element` among its factors folds to that element
        directly, and constants folding to it in `simplify_constants` drop
        the surviving non-constant terms. `add` has no absorbing element, so
        `local_add_canonizer` leaves this as ``None``.

    Examples
    --------
    >>> import pytensor.tensor as pt
    >>> from pytensor.tensor.rewriting.math import AlgebraicCanonizer
    >>> add_canonizer = AlgebraicCanonizer(add, sub, neg, \
    ...                                    lambda n, d: sum(n) - sum(d))
    >>> mul_canonizer = AlgebraicCanonizer(mul, true_div, reciprocal, \
    ...                                    lambda n, d: prod(n) / prod(d))

    Examples of rewrites `mul_canonizer` can perform:

        | x / x -> 1
        | (x * y) / x -> y
        | x / y / x -> 1 / y
        | x / y / z -> x / (y * z)
        | x / (y / z) -> (x * z) / y
        | (a / b) * (b / c) * (c / d) -> a / d
        | (2.0 * x) / (4.0 * y) -> (0.5 * x) / y
        | 2 * x / 2 -> x
        | x * y * z -> Elemwise(mul){x,y,z} #only one pass over the memory.
        |           !-> Elemwise(mul){x,Elemwise(mul){y,z}}

    """

    def __init__(
        self,
        main,
        inverse_fn,
        reciprocal_fn,
        calculate,
        use_reciprocal=True,
        absorbing_element=None,
    ):
        self.main = main
        self.inverse = inverse_fn
        self.reciprocal = reciprocal_fn
        self.calculate = calculate
        self.use_reciprocal = use_reciprocal
        self.absorbing_element = absorbing_element

        self.external_simplifiers = []

    def add_simplifier(self, simplifier, reason):
        self.external_simplifiers.append((reason, simplifier))

    def tracks(self):
        return [self.main, self.inverse, self.reciprocal]

    @staticmethod
    def _strip_left_padding(var):
        # Elemwise can recreate leading broadcast dimensions when rebuilding
        # the expression.
        while isinstance(op := var.owner_op, DimShuffle) and (
            op.is_left_expand_dims or op.new_order == tuple(range(op.input_ndim))
        ):
            var = var.owner.inputs[0]
        return var

    def get_num_denum(self, inp):
        r"""
        This extract two lists, ``num`` and ``denum``, such that the input is:
        ``self.inverse(self.main(\*num), self.main(\*denum))``. It returns
        the two lists in a ``(num, denum)`` pair.

        For example, for main, inverse and ``reciprocal = \*, / and inv()``,

        | input -> returned value (num, denum)

        | x*y -> ([x, y], [])
        | inv(x) -> ([], [x])
        | inv(x) * inv(y) -> ([], [x, y])
        | x*y/z -> ([x, y], [z])
        | log(x) / y * (z + x) / y -> ([log(x), z + x], [y, y])
        | (((a / b) * c) / d) -> ([a, c], [b, d])
        | a / (b / c) -> ([a, c], [b])
        | log(x) -> ([log(x)], [])
        | x**y -> ([x**y], [])
        | x * y * z -> ([x, y, z], [])

        """
        # The graph is walked with an explicit stack of (variable, inverted)
        # pairs, where inverted variables accumulate into denum. Children are
        # pushed in reverse so elements land in left-to-right traversal order.
        # Op dispatch checks identity before (the much slower) equality, since
        # graphs are almost always built from the singleton mul/div/... ops.
        main, inverse, reciprocal = self.main, self.inverse, self.reciprocal
        num, denum = [], []
        stack = [(inp, False)]
        while stack:
            v, inverted = stack.pop()
            apply = v.owner
            if apply is None:
                (denum if inverted else num).append(v)
                continue
            op = apply.op
            if op is main or op == main:
                # main(x, y, ...) contributes each argument's num/denum as is
                stack.extend((i, inverted) for i in reversed(apply.inputs))
            elif op is inverse or op == inverse:
                # inverse(x, y) contributes y with num/denum flipped
                x, y = apply.inputs
                stack.append((y, not inverted))
                stack.append((x, inverted))
            elif op is reciprocal or op == reciprocal:
                # reciprocal(x) contributes x with num/denum flipped
                stack.append((apply.inputs[0], not inverted))
            elif (
                isinstance(op, DimShuffle)
                and (unpadded := self._strip_left_padding(v)) is not v
            ):
                stack.append((unpadded, inverted))
            else:
                (denum if inverted else num).append(v)
        return num, denum

    def merge_num_denum(self, num, denum):
        r"""
        Utility function which takes two lists, num and denum, and
        returns something which is equivalent to inverse(main(\*num),
        main(\*denum)), but depends on the length of num and the length
        of denum (in order to minimize the number of operations).

        Let n = len(num) and d = len(denum):

        | n=0, d=0: neutral element (given by self.calculate([], []))
        |           (for example, this would be 0 if main is addition
        |           and 1 if main is multiplication)
        | n=1, d=0: num[0]
        | n=0, d=1: reciprocal(denum[0])
        | n=1, d=1: inverse(num[0], denum[0])
        | n=0, d>1: reciprocal(main(\*denum))
        | n>1, d=0: main(\*num)
        | n=1, d>1: inverse(num[0], main(\*denum))
        | n>1, d=1: inverse(main(\*num), denum[0])
        | n>1, d>1: inverse(main(\*num), main(\*denum))

        Given the values of n and d to which they are associated, all
        of the above are equivalent to:
        inverse(main(\*num), main(\*denum))

        """

        ln, ld = len(num), len(denum)
        if not ln and not ld:
            return as_tensor_variable(self.calculate([], []))
        if not ln:
            if self.use_reciprocal:
                return self.reciprocal(self.merge_num_denum(denum, []))
            else:
                ln = [self.calculate([], [], aslist=False)]
        if not ld:
            if ln == 1:
                # num[0] should always be a variable
                assert isinstance(num[0], Variable)
                return num[0]
            else:
                return self.main(*num)
        return self.inverse(
            self.merge_num_denum(num, []), self.merge_num_denum(denum, [])
        )

    def simplify(self, num, denum, out_type):
        """
        Shorthand for:

        .. code-block:: python

            self.simplify_constants(*self.simplify_factors(num, denum))

        """
        rval = self.simplify_constants(
            *self.simplify_factors(num, denum), out_type=out_type
        )
        for reason, simplifier in self.external_simplifiers:
            # TODO: document that 'reason' is associated with this
            #       simplification to help auditing when things go
            #       wrong
            rval = simplifier(*rval)
        return rval

    def simplify_factors(self, num, denum):
        """
        For any Variable r which is both in num and denum, removes it
        from both lists. Modifies the lists inplace. Returns the
        modified lists. For example:

        | [x], [x] -> [], []
        | [x, y], [x] -> [y], []
        | [a, b], [c, d] -> [a, b], [c, d]

        """
        ln = len(num)
        ld = len(denum)
        if not (ln and ld):
            return num, denum
        if ld > 2 and ln > 2:
            # Faster version for "big" inputs.
            while True:
                s = set(num)
                # Inputs can appear multiple times
                redo = len(s) != len(num)
                inter = s.intersection(denum)
                for v in inter:
                    num.remove(v)
                    denum.remove(v)
                if not (redo and inter):
                    break
        else:
            for v in list(num):
                if v in denum:
                    num.remove(v)
                    denum.remove(v)
        return num, denum

    def simplify_constants(self, orig_num, orig_denum, out_type=None):
        """
        Find all constants and put them together into a single constant.

        Finds all constants in orig_num and orig_denum
        and puts them together into a single
        constant. The constant is inserted as the first element of the
        numerator. If the constant is the neutral element, it is
        removed from the numerator.

        Examples
        --------
        Let main be multiplication:

        | [2, 3, x], [] -> [6, x], []
        | [x, y, 2], [4, z] -> [0.5, x, y], [z]
        | [x, 2, y], [z, 2] -> [x, y], [z]

        """
        # Lists representing the numerator and denumerator
        num, denum = [], []

        # Lists representing the *constant* elements of num and denum
        numct, denumct = [], []

        for v in orig_num:
            if isinstance(v, TensorConstant) and v.unique_value is not None:
                # We found a constant in the numerator!
                # We add it to numct
                numct.append(v.unique_value)
            else:
                num.append(v)
        for v in orig_denum:
            if isinstance(v, TensorConstant) and v.unique_value is not None:
                denumct.append(v.unique_value)
            else:
                denum.append(v)

        if not numct and not denumct and (self.use_reciprocal or num):
            # No constants to fold; `calculate` would return the neutral
            # element and everything below would be a no-op.
            return num, denum

        if self.use_reciprocal or num:
            # This will calculate either:
            # [inverse(main(*numct), main(*denumct))]
            # [] - if inverse(main(*numct), main(*denumct)) is the
            # neutral element
            ct = self.calculate(numct, denumct, aslist=True, out_type=out_type)
        else:
            # This happens if we don't allow the reciprocal and the
            # numerator is empty. That means we will need to represent
            # reciprocal(x) like inverse(neutral_element, x) so
            # we can't allow ct == []
            # TODO: why is this branch needed when merge_num_denum
            # does it for us?
            ct = [self.calculate(numct, denumct, aslist=False, out_type=out_type)]

        # Wrapping ct in a Constant with the right dtype
        ct = [constant(c, dtype=out_type.dtype) for c in ct]

        if (
            self.absorbing_element is not None
            and len(ct) == 1
            and (num or denum)
            and np.all(ct[0].data == self.absorbing_element)
        ):
            # The constants folded to the absorbing element of `main`, so every
            # surviving factor is irrelevant: main(0, x, y) == 0. This has to
            # come before the single-constant shortcut below, which would
            # otherwise hand back `orig_num` untouched and leave the factors in
            # place.
            return ct, []

        if orig_num and len(numct) == 1 and len(denumct) == 0 and ct:
            # In that case we should only have one constant in `ct`.
            [var_ct] = ct
            first_num_var = orig_num[0]
            first_num_ct = (
                first_num_var.unique_value
                if isinstance(first_num_var, TensorConstant)
                else None
            )
            if first_num_ct is not None and var_ct.type.values_eq(
                var_ct.data, first_num_ct
            ):
                # This is an important trick :( if it so happens that:
                # * there's exactly one constant on the numerator and none on
                #   the denominator
                # * it's not the neutral element (ct is an empty list in that
                #   case)
                # * the constant is the same as the first argument in the
                #   numerator (we only check the first argument because the
                #   canonizer puts the computed constants first)
                # -> then we return very exactly the original num/denum.
                # If we don't do that the rewrite will just loop
                # infinitely because it will not catch on that there are
                # no changes to be made and every time it will want to
                # replace something by the same thing...
                # Note that it is important to use `values_eq` instead of
                # the == operator, to handle NaN values correctly.
                return orig_num, orig_denum

        return ct + num, denum

    def _broadcast_like_output(self, new, node):
        # Equivalent to broadcast_arrays(new, *node.inputs)[0], without
        # building the n-1 chains whose results would be discarded.
        for inp in node.inputs:
            new = second(inp, new)
        return new

    def transform(self, fgraph, node, enforce_tracks=True):
        # Op checks test identity before (the much slower) equality, since
        # graphs are almost always built from the singleton mul/div/... ops.
        op = node.op
        main, inverse, reciprocal = self.main, self.inverse, self.reciprocal
        if enforce_tracks and not (
            op is main
            or op is inverse
            or op is reciprocal
            or op == main
            or op == inverse
            or op == reciprocal
        ):
            return False

        assert len(node.outputs) == 1
        out = node.outputs[0]

        clients = fgraph.clients
        out_clients = clients.get(out)

        if not out_clients:
            return False

        # check if any of the clients of this node would be part of
        # this canonized graph...  if so, we do nothing and wait for
        # them to be transformed.
        for c, _ in out_clients:
            c_op = c.op
            while isinstance(c_op, DimShuffle):
                c_out_clients = clients[c.outputs[0]]
                if len(c_out_clients) > 1:
                    break
                c = c_out_clients[0][0]
                c_op = c.op
            if (
                c_op is main
                or c_op is inverse
                or c_op is reciprocal
                or c_op == main
                or c_op == inverse
                or c_op == reciprocal
            ):
                return False

        absorbing = self.absorbing_element
        if absorbing is not None and (op is main or op == main):
            # main(0, x, y) == 0. Checking the direct inputs lets us skip the
            # whole get_num_denum walk for what is by far the common case.
            # Restricted to `main`: for `inverse` the element only absorbs in
            # the numerator position (0 / x == 0, but x / 0 != 0).
            for inp in node.inputs:
                if isinstance(inp, TensorConstant):
                    # The cached unique_value avoids the exception-driven
                    # constant walk for the direct constant case.
                    value = inp.unique_value
                    if value is None or value != absorbing:
                        continue
                elif (inp_node := inp.owner) is not None:
                    # Inputs produced by main/inverse/reciprocal need no walk:
                    # any absorbing constant they hide is recovered by the
                    # get_num_denum flatten and folded in simplify_constants.
                    inp_op = inp_node.op
                    if (
                        inp_op is main
                        or inp_op is inverse
                        or inp_op is reciprocal
                        or inp_op == main
                        or inp_op == inverse
                        or inp_op == reciprocal
                    ):
                        continue
                    try:
                        value = get_underlying_scalar_constant_value(inp)
                    except NotScalarConstantError:
                        continue
                    if value != absorbing:
                        continue
                else:
                    continue
                out_type = out.type
                # Matching the output ndim up front spares Elemwise from
                # wrapping the constant in a DimShuffle.
                new = constant(
                    np.full((1,) * out_type.ndim, absorbing, dtype=out_type.dtype)
                )
                if new.type.broadcastable != out_type.broadcastable:
                    new = self._broadcast_like_output(new, node)
                copy_stack_trace(out, new)
                return [new]

        # Here we make the canonical version of the graph around this node
        # See the documentation of get_num_denum and simplify
        orig_num, orig_denum = self.get_num_denum(out)
        num, denum = self.simplify(list(orig_num), list(orig_denum), out.type)

        # With the same terms, only rebuild to combine more inputs in one main Op.
        if orig_num == num and orig_denum == denum:
            if not orig_denum:
                term_count = len(orig_num)
                existing_node = node
            elif (
                not orig_num
                and self.use_reciprocal
                and (op is reciprocal or op == reciprocal)
            ):
                term_count = len(orig_denum)
                existing_node = self._strip_left_padding(node.inputs[0]).owner
            else:
                return False
            if (
                term_count < 2
                or existing_node is None
                or term_count <= len(existing_node.inputs)
            ):
                return False

        new = self.merge_num_denum(num, denum)
        if new.type.dtype != out.type.dtype:
            new = cast(new, out.type.dtype)

        if new.type.broadcastable != out.type.broadcastable:
            new = self._broadcast_like_output(new, node)

        if (new.type.dtype == out.type.dtype) and (
            new.type.broadcastable == out.type.broadcastable
        ):
            new.tag.values_eq_approx = values_eq_approx_remove_inf_nan
            copy_stack_trace(out, new)
            return [new]
        else:
            return False

    def __str__(self):
        return getattr(
            self,
            "name",
            f"AlgebraicCanonizer({self.main}, {self.inverse}, {self.reciprocal})",
        )


def mul_calculate(num, denum, aslist=False, out_type=None):
    if not num and not denum:
        # Smallest 1 possible.
        if aslist:
            return []
        else:
            return np.int8(1)

    # Make sure we do not accidentally upcast data types.
    if out_type is None:
        out_dtype = ps.upcast(*[v.dtype for v in (num + denum)])
    else:
        out_dtype = out_type.dtype
    one = np.asarray(1, dtype=out_dtype)

    v = reduce(np.multiply, num, one) / reduce(np.multiply, denum, one)
    if aslist:
        if np.all(v == 1):
            return []
        else:
            return [v]
    return v


local_mul_canonizer = AlgebraicCanonizer(
    mul, true_div, reciprocal, mul_calculate, False, absorbing_element=0
)
register_canonicalize(local_mul_canonizer, "shape_unsafe", name="local_mul_canonizer")


@register_canonicalize
@node_rewriter([neg])
def local_neg_to_mul(fgraph, node):
    """Rewrite neg(x) as a multiplication by -1.

    The naive emission `mul(-1, x)` hands `local_mul_canonizer` a fresh `Mul`
    to flatten and re-fold on the next canonicalize iteration. The cases below
    emit the already-canonical form directly, so that hand-off never happens.
    """
    [x] = node.inputs

    match x.owner_op_and_inputs:
        case Elemwise(ps.Neg()), y:
            # neg(neg(y)) -> y
            return [y]

        case Elemwise(ps.Mul()), *factors:
            for i, factor in enumerate(factors):
                # neg(mul(c, *rest)) -> mul(-c, *rest): fold the sign into the
                # constant rather than adding a factor. Only valid when negating the
                # constant in its own dtype is exact under the output dtype:
                # floats/complex always are; matching integer dtypes wrap
                # consistently (-(c*x) == (-c)*x mod 2^n), but a narrow int constant
                # in a wider mul is not (e.g. uint8 2 must become -2.0, not 254).
                if isinstance(factor, TensorConstant) and (
                    factor.type.numpy_dtype.kind in "fc" or factor.dtype == x.dtype
                ):
                    new_factors = list(factors)
                    new_factors[i] = constant(-factor.data, dtype=factor.dtype)
                    return [mul(*new_factors)]
            # neg(mul(*xs)) -> mul(-1, *xs), flat rather than mul(-1, mul(*xs)).
            return [mul(np.array(-1, dtype=x.dtype), *factors)]

        case (None,) if isinstance(x, TensorConstant) and x.dtype != "bool":
            # neg(c) -> -c
            return [constant(-x.data, dtype=x.dtype)]

        case _:
            return [mul(np.array(-1, dtype=x.dtype), x)]


@register_specialize
@node_rewriter([Sum, Prod])
def local_sum_prod_of_mul_or_div(fgraph, node):
    """
    sum(a * X) -> a * sum(X), when a is broadcasted along the sum dimensions

    or

    prod(a * X) -> (a ** size(X)) * prod(X)

    It also applies to reduction of X / a,
    but not a / X, as that would still require inverting every value in X before the reduction

    TODO: In the case where not all axis overlap with broadcast dimensions,
     consider introducing an outer reduction after factoring out the compatible reduced dimensions
     E.g. sum(arange(5) * X, axis=(0, 2)) -> sum(sum(X, axis=0) * arange(5), axis=1)
    """

    [node_inps] = node.inputs
    if node_inps.owner is None:
        return None

    inner_op = node_inps.owner.op
    if not (inner_op == mul or inner_op == true_div):
        return None

    reduced_axes = node.op.axis
    if reduced_axes is None:
        reduced_axes = tuple(range(node_inps.type.ndim))

    # Separate terms that can be moved out of the Sum/Prod and those that cannot
    if inner_op == mul:
        # Mul accepts arbitrary inputs, so we need to separate into two groups
        outer_terms = []
        inner_terms = []
        for term in node_inps.owner.inputs:
            term_bcast = term.type.broadcastable
            if all(term_bcast[i] for i in reduced_axes):
                outer_terms.append(term.squeeze(reduced_axes))
            else:
                inner_terms.append(term)

        if not outer_terms:
            return None
        else:
            outer_term = variadic_mul(*outer_terms)

        if not inner_terms:
            inner_term = None
        else:
            inner_term = variadic_mul(*inner_terms)

    else:  # true_div
        # We only care about removing the denominator out of the reduction
        numerator, denominator = node_inps.owner.inputs
        denominator_bcast = denominator.type.broadcastable
        if all(denominator_bcast[i] for i in reduced_axes):
            outer_term = denominator.squeeze(reduced_axes)
            inner_term = numerator
        else:
            return None

    # If we have a `Prod`, then the outside terms need to be raised to the power of the number of elements
    # that were contracted in the input
    if isinstance(node.op, Prod) and inner_term is not None:
        dtype = inner_term.dtype
        n_reduced_elements = prod(
            [inner_term.shape[i].astype(dtype) for i in reduced_axes]
        )
        outer_term = outer_term**n_reduced_elements

    if inner_term is None:
        # Sum/Prod is useless, just return the outer_term
        # (This can only happen for mul, not division)
        new_out = outer_term
    else:
        reduced_inner_term = node.op(inner_term)
        if inner_op == mul:
            new_out = outer_term * reduced_inner_term
        else:
            new_out = reduced_inner_term / outer_term
        copy_stack_trace(node.outputs, [inner_term, reduced_inner_term, outer_term])

    copy_stack_trace(node.outputs, new_out)
    return [new_out]


@register_specialize
@node_rewriter([Sum])
def local_sum_of_neg_to_neg_of_sum(fgraph, node):
    """Rewrite sum(-X) -> -sum(X)."""
    [node_inps] = node.inputs
    if node_inps.owner and node_inps.owner.op == neg:
        s = node.op(node_inps.owner.inputs[0])
        ret = neg(s)
        # There are never errors in the negative op, thus
        # we need only to copy over stacktrace from previous output node to
        # the two new ops.
        copy_stack_trace(node.outputs, [s, ret])

        return [ret]


@register_specialize
@node_rewriter([sub])
def local_elemwise_sub_zeros(fgraph, node):
    """
    Elemwise{sub}(X,X) -> zeros_like(X)
    """
    if node.inputs[0] == node.inputs[1]:
        res = zeros_like(node.inputs[0])
        # Copy over stacktrace from previous output.
        # This could help for failures due to out-of-memory.
        copy_stack_trace(node.outputs, res)
        return [res]


@register_canonicalize("nan_unsafe")
@register_stabilize("nan_unsafe")
@register_specialize("nan_unsafe")
@node_rewriter([ge, gt, le, lt])
def non_negative_comparison(fgraph, node):
    """``x >= c -> True`` for non-negative ``x`` and constant ``c <= 0``."""
    scalar_op = node.op.scalar_op
    inclusive = isinstance(scalar_op, ps.GE | ps.LE)
    for reverse in (False, True):
        value, bound = node.inputs[::-1] if reverse else node.inputs
        if isinstance(bound.owner_op, DimShuffle):
            [bound] = bound.owner.inputs
        if not isinstance(bound, TensorConstant):
            continue
        bound_value = bound.unique_value
        if bound_value is None:
            continue

        lower_bound = isinstance(scalar_op, ps.GE | ps.GT) != reverse
        # At zero, the non-negative expression can still equal the bound.
        resolved = bound_value <= 0 if lower_bound == inclusive else bound_value < 0
        if resolved and _is_provably_non_negative(value):
            return [
                broadcast_like_elemwise(
                    np.array(lower_bound), node, fgraph=fgraph, stack_trace=True
                )
            ]
    return None


@register_stabilize
@register_specialize
@node_rewriter([sigmoid])
def local_sigmoid_upper_bound(fgraph, node):
    """Simplify direct comparisons with a real sigmoid while preserving NaNs.

    sigmoid(x) <= c -> ~isnan(x)   when c >= 1
    sigmoid(x) > c  -> False       when c >= 1
    sigmoid(x) < c  -> ~isnan(x)   when c > 1
    sigmoid(x) >= c -> False       when c > 1

    The same rules apply with the operands reversed. Using the logit keeps
    the comparison from sharing the sigmoid with ``1 - sigmoid(x)``.
    """
    [value] = node.outputs
    if value.type.numpy_dtype.kind != "f":
        return None

    [logit] = node.inputs
    replacements = {}
    for comparison, value_index in fgraph.clients[value]:
        if comparison.op not in (le, ge, lt, gt):
            continue
        bound = comparison.inputs[1 - value_index]
        if not all(bound.type.broadcastable):
            continue
        if isinstance(bound.owner_op, DimShuffle):
            [bound] = bound.owner.inputs
        if not isinstance(bound, TensorConstant):
            continue
        bound_value = bound.unique_value
        if bound_value is None:
            continue

        scalar_op = comparison.op.scalar_op
        upper_bound = isinstance(scalar_op, ps.LE | ps.LT) != bool(value_index)
        inclusive = isinstance(scalar_op, ps.LE | ps.GE)
        resolved = bound_value >= 1 if upper_bound == inclusive else bound_value > 1
        if resolved:
            result = ~isnan(logit) if upper_bound else np.array(False)
            replacements[comparison.out] = broadcast_like_elemwise(
                result, comparison, fgraph=fgraph, stack_trace=True
            )
    return replacements or None


@register_useless
@register_specialize
@register_stabilize
@register_canonicalize
@node_rewriter([Elemwise])
def local_useless_elemwise_comparison(fgraph, node):
    """...

    # Comparing to itself is constant
    Elemwise[{LT,GT}](X, X) -> Elemwise[zeros](X)
    Elemwise[{LE,GE}](X, X) -> Elemwise[ones](X)
    Elemwise[{minimum,maximum}](X, X) -> X

    # Comparing shape to 0 can be constant
    Elemwise[LT](X.shape[i], 0) -> Elemwise[zeros](X)
    Elemwise[GE](X.shape[i], 0) -> Elemwise[ones](X)
    Elemwise[maximum](X.shape[i], 0) -> X.shape[i]
    Elemwise[maximum](0, X.shape[i]) -> X.shape[i]
    Elemwise[minimum](X.shape[i], 0) -> 0
    Elemwise[minimum](0, X.shape[i]) -> 0

    # The shape can be replaced with sum of shapes
    Elemwise[LT](add([anything that is shapes]), 0) -> Elemwise[zeros](X)
    Elemwise[GE](add([anything that is shapes]), 0) -> Elemwise[ones](X)

    # Shapes are never negative
    # Needed by Reshape.infer_shape
    Elemwise[EQ](Subtensor(Shape(x)), -N) -> Elemwise[zeros](X)

    Notes
    -----
    These cases appear in the graph generated by scan. These rewrites will make
    the graph easier to read.

    """
    # TODO: Refactor this function. So much repeated code!

    if node.op.scalar_op.nin != 2:
        return

    dtype = node.outputs[0].type.dtype

    # Elemwise[{LT,GT}](X, X) -> Elemwise[zeros](X)
    if (
        isinstance(node.op.scalar_op, ps.LT | ps.GT)
        and node.inputs[0] is node.inputs[1]
    ):
        res = zeros_like(node.inputs[0], dtype=dtype, opt=True)
        # Copy over stacktrace from previous output.
        copy_stack_trace(node.outputs, res)
        return [res]

    # Elemwise[{LE,GE}](X, X) -> Elemwise[ones](X)
    if (
        isinstance(node.op.scalar_op, ps.LE | ps.GE)
        and node.inputs[0] is node.inputs[1]
    ):
        res = ones_like(node.inputs[0], dtype=dtype, opt=True)

        # Copy over stacktrace from previous output.
        copy_stack_trace(node.outputs, res)
        return [res]

    # Elemwise[{minimum,maximum}](X, X) -> X
    if (
        isinstance(node.op.scalar_op, ps.ScalarMinimum | ps.ScalarMaximum)
        and node.inputs[0] is node.inputs[1]
    ):
        res = node.inputs[0]
        # Copy over stacktrace from previous output.
        copy_stack_trace(node.outputs, res)
        return [res]

    # Elemwise[LT](X.shape[i], 0) -> Elemwise[zeros](X)
    if (
        isinstance(node.op.scalar_op, ps.LT)
        and node.inputs[0].owner
        and isinstance(node.inputs[0].owner.op, Shape_i)
        and get_underlying_scalar_constant_value(
            node.inputs[1], only_process_constants=True, raise_not_constant=False
        )
        == 0
    ):
        return [
            broadcast_like_elemwise(
                np.array(0, dtype=dtype),
                node,
                fgraph=fgraph,
                stack_trace=True,
            )
        ]

    # Elemwise[GE](X.shape[i], 0) -> Elemwise[ones](X)
    if (
        isinstance(node.op.scalar_op, ps.GE)
        and node.inputs[0].owner
        and isinstance(node.inputs[0].owner.op, Shape_i)
        and get_underlying_scalar_constant_value(
            node.inputs[1], only_process_constants=True, raise_not_constant=False
        )
        == 0
    ):
        return [
            broadcast_like_elemwise(
                np.array(1, dtype=dtype),
                node,
                fgraph=fgraph,
                stack_trace=True,
            )
        ]

    # Elemwise[maximum](X.shape[i], 0) -> X.shape[i]
    if isinstance(node.op.scalar_op, ps.ScalarMaximum):
        for idx in range(2):
            if (
                node.inputs[idx].owner
                and isinstance(node.inputs[idx].owner.op, Shape_i)
                and get_underlying_scalar_constant_value(
                    node.inputs[1 - idx],
                    only_process_constants=True,
                    raise_not_constant=False,
                )
                == 0
            ):
                return [
                    broadcast_like_elemwise(
                        node.inputs[idx], node, fgraph=fgraph, ref_input_idx=idx
                    )
                ]

    # Elemwise[minimum](X.shape[i], 0) -> 0
    if isinstance(node.op.scalar_op, ps.ScalarMinimum):
        for idx in range(2):
            if (
                node.inputs[idx].owner
                and isinstance(node.inputs[idx].owner.op, Shape_i)
                and get_underlying_scalar_constant_value(
                    node.inputs[1 - idx],
                    only_process_constants=True,
                    raise_not_constant=False,
                )
                == 0
            ):
                return [
                    broadcast_like_elemwise(
                        np.array(0, dtype=dtype), node, fgraph=fgraph
                    )
                ]

    # Elemwise[LT](add([anything that is shapes]), 0) -> Elemwise[zeros](X)
    if (
        isinstance(node.op.scalar_op, ps.LT)
        and node.inputs[0].owner
        and isinstance(node.inputs[0].owner.op, Elemwise)
        and isinstance(node.inputs[0].owner.op.scalar_op, ps.Add)
        and all(
            isinstance(var.owner and var.owner.op, Shape_i)
            for var in node.inputs[0].owner.inputs
        )
        and get_underlying_scalar_constant_value(
            node.inputs[1], only_process_constants=True, raise_not_constant=False
        )
        == 0
    ):
        return [
            broadcast_like_elemwise(
                np.array(0, dtype=dtype),
                node,
                fgraph=fgraph,
                stack_trace=True,
            )
        ]

    # Elemwise[GE](add([anything that is shapes]), 0) -> Elemwise[ones](X)
    if (
        isinstance(node.op.scalar_op, ps.GE)
        and node.inputs[0].owner
        and isinstance(node.inputs[0].owner.op, Elemwise)
        and isinstance(node.inputs[0].owner.op.scalar_op, ps.Add)
        and all(
            isinstance(var.owner and var.owner.op, Shape_i)
            for var in node.inputs[0].owner.inputs
        )
        and get_underlying_scalar_constant_value(
            node.inputs[1], only_process_constants=True, raise_not_constant=False
        )
        == 0
    ):
        return [
            broadcast_like_elemwise(
                np.array(1, dtype=dtype),
                node,
                fgraph=fgraph,
                stack_trace=True,
            )
        ]

    # Elemwise[EQ](Subtensor(Shape(x)), -N)
    # Elemwise[EQ](somegraph that only depend of shape, -N)
    # TODO: handle the case where the -N is on either side
    """
|Elemwise{eq,no_inplace} [id B] ''
| |Subtensor{int64} [id C] ''
| | |Join [id D] ''
| | | |TensorConstant{0} [id E]
| | | |Subtensor{int64:int64:} [id F] ''
| | | | |Shape [id G] ''
    """

    def investigate_if_shape(node) -> bool:
        "Return True if values will be shapes, so >= 0"
        if isinstance(node.op, Shape | Shape_i):
            return True
        elif isinstance(node.op, Subtensor) and node.inputs[0].owner:
            return investigate_if_shape(node.inputs[0].owner)
        elif isinstance(node.op, Join):
            return all(v.owner and investigate_if_shape(v.owner) for v in node.inputs)
        elif isinstance(node.op, MakeVector):
            return all(v.owner and investigate_if_shape(v.owner) for v in node.inputs)
        return False

    if (
        isinstance(node.op.scalar_op, ps.EQ)
        and node.inputs[0].owner
        and investigate_if_shape(node.inputs[0].owner)
        and (
            isinstance(node.inputs[1], TensorConstant)
            and node.inputs[1].unique_value is not None
            and node.inputs[1].unique_value < 0
        )
    ):
        return [
            broadcast_like_elemwise(
                np.array(0, dtype=dtype),
                node,
                fgraph=fgraph,
                stack_trace=True,
            )
        ]

    return


@register_canonicalize
@node_rewriter([CAReduce])
def local_reduce_chain(fgraph, node) -> list[TensorVariable] | None:
    """
    Sum(Sum()) -> single Sum()
    or any CAReduce(Careduce(x)) of the same type

    """
    [inner_reduce] = node.inputs
    if not (inner_reduce.owner and isinstance(inner_reduce.owner.op, CAReduce)):
        return None

    # Don't apply rewrite if inner_reduce is used elsewhere
    if len(fgraph.clients[inner_reduce]) > 1:
        return None

    # Check if CAReduces have the same scalar op
    outer_op: CAReduce = node.op
    inner_op = inner_reduce.owner.op

    if outer_op.scalar_op != inner_op.scalar_op:
        return None

    # Keeping `initial` from either side only turns an empty-axis error into it
    clone_kwargs = {}
    if getattr(inner_op, "initial", False):
        if not hasattr(outer_op, "initial"):
            return None
        clone_kwargs["initial"] = True

    outer_axis = outer_op.axis
    inner_axis = inner_op.axis
    [x] = inner_reduce.owner.inputs
    # check to see either the inner or outer prod is doing a
    # product over all axis, in which case we can remove it
    if outer_axis is None or inner_axis is None:
        return [outer_op.clone(axis=None, **clone_kwargs)(x)]

    # Merge axis
    newaxis = list(inner_axis)
    for i in outer_axis:
        new_i = i
        for ii in inner_axis:
            if new_i >= ii:
                new_i += 1
        assert new_i not in newaxis
        newaxis.append(new_i)

    assert len(newaxis) == len(inner_axis) + len(outer_axis)
    return [outer_op.clone(axis=sorted(newaxis), **clone_kwargs)(x)]


@register_canonicalize
@register_uncanonicalize  # Needed for MaxAndArgmax -> CAReduce
@node_rewriter([CAReduce])
def local_reduce_join(fgraph, node):
    """
    CAReduce{scalar.op}(Join(axis=x, a, b), axis=x) -> Elemwise{scalar.op}(a, b)

    When a, b have a dim length of 1 along the join axis

    """
    if not (node.inputs[0].owner and isinstance(node.inputs[0].owner.op, Join)):
        return None

    [joined_out] = node.inputs
    joined_node = joined_out.owner
    joined_inputs = joined_node.inputs

    n_joined_inputs = len(joined_inputs)
    if n_joined_inputs < 2:
        # Let some other rewrite get rid of this useless Join
        return None
    if n_joined_inputs > 2 and not isinstance(node.op.scalar_op, ps.Add | ps.Mul):
        # We don't rewrite if a single Elemwise cannot take all inputs at once
        return None

    join_axis = joined_node.op.axis

    # Check whether reduction happens on joined axis
    reduce_op = node.op
    reduce_axis = reduce_op.axis
    if reduce_axis is None:
        if joined_out.type.ndim > 1:
            return None
    elif reduce_axis != (join_axis,):
        return None

    # Check all inputs are broadcastable along the join axis and squeeze those dims away
    new_inputs = []
    for inp in joined_inputs:
        if not inp.type.broadcastable[join_axis]:
            return None
        # Most times inputs to join have an expand_dims, we eagerly clean up those here
        new_input = apply_local_dimshuffle_merge(fgraph, inp.squeeze(join_axis))
        new_inputs.append(new_input)

    ret = Elemwise(node.op.scalar_op)(*new_inputs)

    if ret.dtype != node.outputs[0].dtype:
        # The reduction do something about the dtype.
        return None

    return [ret]


@register_infer_shape
@register_canonicalize("fast_compile", "local_cut_useless_reduce")
@register_useless("local_cut_useless_reduce")
@node_rewriter([CAReduce])
def local_useless_reduce(fgraph, node):
    """Sum(a, axis=[]) -> a"""
    (summed,) = node.inputs
    # if reduce were doing anything, the output ndim would be reduced
    if summed.type == node.outputs[0].type:
        return [summed]


@register_canonicalize
@register_uncanonicalize
@register_specialize
@node_rewriter([CAReduce])
def local_reduce_broadcastable(fgraph, node):
    """Remove reduction over broadcastable dimensions."""
    (reduced,) = node.inputs
    odtype = node.outputs[0].dtype
    axis = node.op.axis
    if axis is None:
        if all(reduced.broadcastable):
            return [reduced.dimshuffle().astype(odtype)]
        axis = range(reduced.ndim)
    cuttable = [a for a in axis if reduced.broadcastable[a]]
    if cuttable:
        # -- we can remove some axes of summation.
        new_axis = []
        pattern = []
        ii = 0
        for p in range(reduced.ndim):
            if p not in cuttable:
                if p in axis:
                    new_axis.append(ii)
                pattern.append(p)
                ii += 1
        new_reduced = reduced.dimshuffle(*pattern)
        if new_axis:
            # `clone` keeps the other props of the reduction, like `initial`
            return [node.op.clone(axis=new_axis)(new_reduced)]
        else:
            # -- in this case we can remove the reduction completely
            return [new_reduced.astype(odtype)]


@register_canonicalize
@register_specialize
@node_rewriter([CAReduce])
def local_careduce_of_dimshuffle(fgraph, node):
    """Remove a `DimShuffle` feeding a reduction, when it does nothing to the output.

    ``CAReduce{axis}(DimShuffle(x)) -> CAReduce{new_axis}(x)``

    The reduced dimensions can be in any order, and `DimShuffle` can add
    broadcastable dimensions among them, because the reduction combines all their
    elements anyway. The dimensions that are kept must reach the output in the same
    relative order as in ``x``, and must not be new broadcastable dimensions.
    """
    x_ds = node.inputs[0]
    # Reject dropped dimensions to avoid undoing `local_reduce_broadcastable`
    # and creating a rewrite loop.
    match x_ds.owner_op_and_inputs:
        case (DimShuffle(drop=()) as dimshuffle, x):
            pass
        case _:
            return None

    axis = node.op.axis
    reduced = set(range(x_ds.ndim)) if axis is None else set(axis)
    # Remap reduced axes; kept axes must be original dimensions in their original order.
    new_axis = []
    kept = []
    for out_dim, in_dim in enumerate(dimshuffle.new_order):
        if out_dim in reduced:
            if in_dim != "x":
                new_axis.append(in_dim)
        elif in_dim == "x":
            # TODO: Keep required expansions while removing permutations of reduced axes.
            return None
        else:
            kept.append(in_dim)

    if kept != sorted(kept):
        return None

    return [node.op.clone(axis=new_axis)(x)]


@register_canonicalize("shape_unsafe")
@node_rewriter([All, Any])
def local_all_any_alloc_identity(fgraph, node):
    """Fold total Boolean reductions when the fill also equals the empty result.

    all(alloc(True, n, m)) -> True
    any(alloc(False, n, m)) -> False
    """
    [allocated] = node.inputs
    if node.out.ndim != 0 or not isinstance(allocated.owner_op, Alloc):
        return None

    fill = allocated.owner.inputs[0]
    if (
        isinstance(fill, TensorConstant)
        and fill.ndim == 0
        and fill.data == bool(node.op.scalar_op.identity)
    ):
        return [fill]
    return None


@register_specialize("shape_unsafe")
@node_rewriter([Sum, Prod, ProdWithoutZeros, Max, Min, All, Any])
def local_careduce_of_alloc(fgraph, node):
    """
    Push a reduction through the alloc it reduces, factoring out the broadcast
    axes::

        sum(alloc(x, shapes))   => sum(x) * prod(broadcast shapes)
        prod(alloc(x, shapes))  => prod(x) ** prod(broadcast shapes)
        max(alloc(x, shapes))   => max(x)        # and min/all/any

    A reduced axis that the alloc merely broadcasts (a new dimension, or one
    where ``x`` is broadcastable) repeats the same value. Reducing such an axis
    is a multiplication (``Sum``) or power (``Prod``/``ProdWithoutZeros``) by the
    axis size, and a no-op for idempotent reductions (``Max``/``Min``/``All``/
    ``Any``) on nonempty axes. Axes where ``x`` holds real data are reduced on
    ``x`` itself. Kept axes - including broadcast ones that aren't reduced - are
    re-materialized by an alloc on the output.
    """
    match node.inputs[0].owner_op_and_inputs:
        case (Alloc(), value, *shapes):
            pass
        case _:
            return None

    # A total Boolean identity fold can skip the empty-size check below.
    if (
        isinstance(value, TensorConstant)
        and isinstance(node.op, All | Any)
        and (folded := local_all_any_alloc_identity.transform(fgraph, node))
    ):
        return folded

    ndim = len(shapes)
    axis = node.op.axis
    axis = tuple(range(ndim)) if axis is None else axis

    # ``value`` is right-aligned against the alloc output dimensions.
    offset = ndim - value.type.ndim
    value_bcast = value.type.broadcastable

    # Split the value's reduced dimensions: the ones it broadcasts (size-1) are
    # just squeezed out (their repeat count is folded into ``size`` below), the
    # rest are genuinely reduced.
    squeeze_axes, reduce_axes = [], []
    for a in axis:
        if (j := a - offset) >= 0:
            if value_bcast[j]:
                squeeze_axes.append(j)
            else:
                reduce_axes.append(j)
    if squeeze_axes:
        value = value.squeeze(squeeze_axes)
        # squeezing shifts each remaining axis left past the dropped ones
        reduce_axes = [j - sum(s < j for s in squeeze_axes) for j in reduce_axes]
    if reduce_axes:
        value = node.op.clone(axis=tuple(reduce_axes))(value)

    # The remaining reduced axes are pure broadcasts of ``value``. ``Sum`` turns
    # them into a multiplication by their size, ``Prod``/``ProdWithoutZeros``
    # into a power. A positive repeat count leaves max/min/all/any unchanged.
    size_shapes = [shapes[a] for a in axis if a < offset or value_bcast[a - offset]]
    if size_shapes and isinstance(node.op, Sum | Prod | ProdWithoutZeros):
        size = variadic_mul(*size_shapes)
        if value.dtype in ("float16", "float32"):
            # Avoid a float64 upcast from the int64 shapes (or a float16
            # downcast); either would be amplified by the mul/pow below.
            size = size.astype("float32")
        if isinstance(node.op, Sum):
            value = value * size
        elif isinstance(node.op, Prod):
            value = value**size
        else:
            # An empty ProdWithoutZeros reduction is 0, not 1
            value = switch(eq(size, 0), 0, value**size)

    # Empty max/min without initial raise, so dropping their axes is shape_unsafe.
    has_initial = getattr(node.op, "initial", False)
    if size_shapes and (has_initial or isinstance(node.op, All | Any)):
        dtype = node.outputs[0].dtype
        empty_value = (
            node.op.initial_value(dtype) if has_initial else node.op.scalar_op.identity
        )
        value = switch(
            eq(variadic_mul(*size_shapes), 0),
            np.asarray(empty_value, dtype=dtype),
            value,
        )

    # The reduction may change the dtype; a single elemwise has no accumulation
    # error, so ignore acc_dtype and just cast to the reduction's output dtype.
    value = value.astype(node.outputs[0].dtype)

    kept_shapes = [shapes[a] for a in range(ndim) if a not in axis]
    out = alloc(value, *kept_shapes) if kept_shapes else value
    copy_stack_trace(node.outputs[0], out)
    return [out]


@register_specialize
@node_rewriter([neg])
def local_neg_div_neg(fgraph, node):
    """
    - (-a / b) -> a / b

    Also performs - (c / b) -> ((-c) / b) when c is a scalar constant.

    """
    if node.inputs[0].owner and node.inputs[0].owner.op == true_div:
        frac = node.inputs[0]
        num, denom = frac.owner.inputs
        if num.owner and num.owner.op == neg:
            if len(fgraph.clients[frac]) == 1:
                # No other clients of the original division
                new_num = num.owner.inputs[0]
                return [true_div(new_num, denom)]
        elif all(num.broadcastable) and isinstance(num, Constant):
            if len(fgraph.clients[frac]) == 1:
                new_num = -num.data
                return [true_div(new_num, denom)]


@register_canonicalize
@register_specialize
@node_rewriter([sub])
def local_sub_neg_to_add(fgraph, node):
    """
    x - (-y) -> x + y

    """
    minuend, subtrahend = node.inputs

    if subtrahend.owner:
        if subtrahend.owner.op == neg:
            pre_neg = subtrahend.owner.inputs[0]
            new_out = add(minuend, pre_neg)
            return [new_out]


@register_specialize
@node_rewriter([add])
def local_add_neg_to_sub(fgraph, node):
    """
    -x + y -> y - x
    x + (-y) -> x - y

    """
    # This rewrite is only registered during specialization, because the
    # `local_neg_to_mul` rewrite modifies the relevant pattern during canonicalization

    # Rewrite is only applicable when there are two inputs to add
    if len(node.inputs) == 2:
        # Look for pattern with either input order
        for first, second in (node.inputs, reversed(node.inputs)):
            if second.owner:
                if second.owner.op == neg:
                    pre_neg = second.owner.inputs[0]
                    new_out = sub(first, pre_neg)
                    return [new_out]


@node_rewriter([mul])
def local_mul_zero(fgraph, node):
    """
    Replace multiplication by zero with zero.

    Not registered in canonicalize: `local_mul_canonizer` handles the
    absorbing element itself (`absorbing_element=0`), and does so in strictly
    more cases -- it also folds `mul(2, x, 0.5, 0)`, where the zero only shows
    up after the constants are folded together, which the direct-input scan
    below misses. Kept for use in rewrite databases that run without the
    canonizer.

    """
    otype = node.outputs[0].type

    for i in node.inputs:
        try:
            value = get_underlying_scalar_constant_value(i)
        except NotScalarConstantError:
            continue
        # print 'MUL by value', value, node.inputs
        if value == 0:
            # print '... returning zeros'
            return [broadcast_arrays(np.asarray(0, dtype=otype.dtype), *node.inputs)[0]]


# TODO: Add this to the canonicalization to reduce redundancy.
@register_specialize
@node_rewriter([true_div])
def local_div_to_reciprocal(fgraph, node):
    numerator, denominator = node.inputs
    if isinstance(numerator, TensorConstant) and numerator.unique_value == 1.0:
        # All-discrete division can compute in double before casting to floatX.
        all_discrete = (
            numerator.dtype in discrete_dtypes and denominator.dtype in discrete_dtypes
        )
        if not all_discrete:
            denominator = denominator.astype(node.outputs[0].dtype)
        new_out = reciprocal(denominator)
        return [
            broadcast_like_elemwise(
                new_out,
                node,
                fgraph=fgraph,
                ref_input_idx=1,
                stack_trace=True,
            )
        ]


@register_canonicalize
@node_rewriter([reciprocal])
def local_reciprocal_canon(fgraph, node):
    return [pt_pow(node.inputs[0], -1.0)]


@register_canonicalize
@node_rewriter([pt_pow])
def local_pow_canonicalize(fgraph, node):
    """
    Rewrites for exponential functions with straight-forward simplifications:
    1. x ** 0 -> 1
    2. x ** 1 -> x
    3. 1 ** x -> 1

    In all cases, the shape of the output is the result of broadcasting the shapes of the inputs.
    """
    cst_base = get_underlying_scalar_constant_value(
        node.inputs[0], only_process_constants=True, raise_not_constant=False
    )
    cst_exponent = get_underlying_scalar_constant_value(
        node.inputs[1], only_process_constants=True, raise_not_constant=False
    )

    new_out = None

    if cst_base == 1:
        # 1 ** x = 1
        new_out = broadcast_arrays(*node.inputs)[0]
    elif cst_exponent == 0:
        # x ** 0 = 1
        new_out = broadcast_arrays(ones_like(node.inputs[0]), node.inputs[1])[0]
    elif cst_exponent == 1:
        # x ** 1 = x
        new_out = broadcast_arrays(*node.inputs)[0]

    if new_out is None:
        return

    if new_out.dtype != node.out.dtype:
        new_out = cast(new_out, dtype=node.out.dtype)

    return [new_out]


@register_specialize
@node_rewriter([mul])
def local_mul_to_sqr(fgraph, node):
    """
    x*x -> sqr(x)
    """
    if len(node.inputs) == 2:
        if node.inputs[0] is node.inputs[1]:
            return [sqr(node.inputs[0])]


@register_canonicalize
@node_rewriter([true_div, int_div])
def local_div_by_one(fgraph, node):
    """Simplify x / 1 and discrete x // 1 to x."""
    numerator, denominator = node.inputs
    if isinstance(denominator, TensorConstant) and denominator.unique_value == 1:
        if node.op == int_div and node.outputs[0].dtype not in discrete_dtypes:
            return None
        new_out = broadcast_like_elemwise(
            numerator, node, fgraph=fgraph, stack_trace=True
        )
        return [new_out]


@register_canonicalize
@register_specialize
@node_rewriter([true_div, int_div])
def local_zero_div(fgraph, node):
    """0 / x -> 0"""
    numerator, _denominator = node.inputs
    if isinstance(numerator, TensorConstant) and numerator.unique_value == 0:
        new_out = broadcast_like_elemwise(
            np.array(0, dtype=node.outputs[0].dtype), node, fgraph=fgraph
        )
        new_out.tag.values_eq_approx = values_eq_approx_remove_nan
        return [new_out]


@register_specialize
@node_rewriter([pt_pow])
def local_pow_specialize(fgraph, node):
    xsym, ysym = node.inputs
    if isinstance(ysym, TensorConstant) and (y := ysym.unique_value) is not None:
        old_out = node.outputs[0]
        match y:
            case 2:
                rval = sqr(xsym)
            case 1:
                rval = xsym
            case 0:
                rval = np.array(1.0, dtype=old_out.dtype)
            case 0.5:
                rval = sqrt(xsym)
            case -0.5:
                rval = reciprocal(sqrt(xsym))
            case -1:
                rval = reciprocal(xsym)
            case -2:
                rval = reciprocal(sqr(xsym))
            case _:
                return None

        return [broadcast_like_elemwise(rval, node, fgraph=fgraph, stack_trace=True)]


@register_specialize
@node_rewriter([pt_pow])
def local_pow_to_nested_squaring(fgraph, node):
    """Convert a large power exponent to multiple squaring operations.

    Note: This sounds like the kind of thing any half-decent compiler can do by itself?
    """

    # the idea here is that we have pow(x, y)
    xsym, ysym = node.inputs

    try:
        y = get_underlying_scalar_constant_value(ysym, only_process_constants=True)
    except NotScalarConstantError:
        return

    # the next line is needed to fix a strange case that I don't
    # know how to make a separate test.
    # That happen in the `test_log_erfc` test.
    # y is a ndarray with dtype int8 and value 2,4 or 6. This make
    # the abs(y) <= 512 fail!
    # taking the value outside ndarray solve the problem.
    # it could be that in that case, numpy make the comparison
    # into the wrong type(do in int8 that overflow.)
    if isinstance(y, np.ndarray):
        assert y.size == 1
        try:
            y = y[0]
        except IndexError:
            pass

    rval = None
    # 512 is too small for the cpu and too big for some gpu!
    if abs(y) == int(abs(y)) and abs(y) <= 512:
        pow2 = [xsym]
        pow2_scal = [ps.get_scalar_type(xsym.dtype)()]
        y_to_do = abs(y)
        for i in range(int(np.log2(y_to_do))):
            pow2.append(sqr(pow2[i]))
            pow2_scal.append(ps.sqr(pow2_scal[i]))
        rval1 = None
        rval1_scal = None
        while y_to_do > 0:
            log_to_do = int(np.log2(y_to_do))
            if rval1 is not None:
                rval1 *= pow2[log_to_do]
                rval1_scal *= pow2_scal[log_to_do]
            else:
                rval1 = pow2[log_to_do]
                rval1_scal = pow2_scal[log_to_do]
            y_to_do -= 2**log_to_do

        if abs(y) > 2:
            # We fuse all the pow together here to make
            # compilation faster
            rval1 = (
                Elemwise(ps.Composite([pow2_scal[0]], [rval1_scal]))
                .make_node(xsym)
                .outputs[0]
            )
        if y < 0:
            rval = reciprocal(rval1)
        else:
            rval = rval1

    if rval is not None:
        return [broadcast_like_elemwise(rval, node, fgraph=fgraph)]


@register_specialize
@node_rewriter([mul])
def local_mul_specialize(fgraph, node):
    """
    Remove special-case constants from mul arguments and useless neg in inputs.

    mul(-1, x) -> neg(x)
    mul(1, x, y) -> mul(x, y)
    mul(0, ...) -> alloc(0, shapes...)

    This is not done if we would add more nodes in the graph, like with:

    mul(-1, x, y) -/-> neg(mul(x, y))

    """

    has_neg = False
    new_inputs = []
    nb_neg_node = 0
    nb_cst = 0
    has_zero = False
    for inp in node.inputs:
        # remove any neg arguments
        while inp.owner is not None and inp.owner.op == neg:
            has_neg ^= True
            [inp] = inp.owner.inputs
            nb_neg_node += 1

        # remove special case arguments of 1, -1 or 0
        match get_underlying_scalar_constant_value(
            inp, only_process_constants=True, raise_not_constant=False
        ):
            case 1.0:
                nb_cst += 1
            case -1.0:
                nb_cst += 1
                has_neg ^= True  # toggles
            case 0.0:
                # if we find any zero, there's nothing else to do
                has_zero = True
                break
            case _:
                new_inputs.append(inp)

    if new_inputs != node.inputs:
        [old_out] = node.outputs
        if has_zero:
            new_out = np.array(0, dtype=old_out.type.dtype)
        elif len(new_inputs) == 0:
            new_out = np.array(-1 if has_neg else 1, dtype=old_out.type.dtype)
        else:
            if len(new_inputs) == 1:
                if has_neg:
                    if new_inputs[0].dtype in (*uint_dtypes, "bool"):
                        return None
                    new_out = -new_inputs[0]
                else:
                    new_out = new_inputs[0]
            else:
                # The next case would cause a replace by an equivalent case.
                if has_neg and nb_neg_node == 0 and nb_cst == 1:
                    return None
                elif has_neg:
                    # Don't add an extra neg node as we can't fully replace this mul by a neg.
                    m1 = np.array(-1, dtype=old_out.type.dtype)
                    new_inputs = [m1, *new_inputs]
                new_out = mul(*new_inputs)

        return [broadcast_like_elemwise(new_out, node, fgraph=fgraph, stack_trace=True)]


@register_specialize
@node_rewriter([add])
def local_add_remove_zeros(fgraph, node):
    new_inputs = []
    for inp in node.inputs:
        try:
            not_zero = get_underlying_scalar_constant_value(inp) != 0.0
        except NotScalarConstantError:
            not_zero = True
        if not_zero:
            new_inputs.append(inp)

    if len(new_inputs) == len(node.inputs):
        return None

    if not new_inputs:
        new_out = np.array(0, dtype=node.outputs[0].type.dtype)
    else:
        new_out = variadic_add(*new_inputs)
    return [broadcast_like_elemwise(new_out, node, fgraph=fgraph, stack_trace=True)]


mul_canonizer = in2out(
    SequentialNodeRewriter(
        local_mul_canonizer, local_second_sink, apply_all_rewrites=True
    ),
    name="mul_canonizer_groups",
)


def check_for_x_over_absX(numerators, denominators):
    """Convert x/abs(x) into sign(x)."""
    # TODO: this function should dig/search through dimshuffles
    # This won't catch a dimshuffled absolute value
    for den in list(denominators):
        # Identity/scalar_op checks reject non-abs ops without paying for the
        # props-based Elemwise equality.
        if (
            den.owner
            and (
                (den_op := den.owner.op) is pt_abs
                or (
                    isinstance(den_op, Elemwise)
                    and isinstance(den_op.scalar_op, ps.Abs)
                    and den_op == pt_abs
                )
            )
            and den.owner.inputs[0] in numerators
        ):
            if den.owner.inputs[0].type.dtype.startswith("complex"):
                # TODO: Make an Op that projects a complex number to
                #      have unit length but projects 0 to 0.  That
                #      would be a weird Op, but consistent with the
                #      special case below.  I heard there's some
                #      convention in Matlab that is similar to
                #      this... but not sure.
                pass
            else:
                denominators.remove(den)
                numerators.remove(den.owner.inputs[0])
                numerators.append(sign(den.owner.inputs[0]))
    return numerators, denominators


local_mul_canonizer.add_simplifier(check_for_x_over_absX, "X_over_absX")


@register_canonicalize
@node_rewriter([pt_abs])
def local_abs_lift(fgraph, node):
    """
    Move the abs toward the input.

    This is needed for check_for_x_over_absX to apply in more case.

    """
    if node.inputs[0].owner:
        assert node.nin == 1
        if node.inputs[0].owner.op == mul:
            return [mul(*[pt_abs(i) for i in node.inputs[0].owner.inputs])]
        if node.inputs[0].owner.op == true_div:
            i = node.inputs[0].owner.inputs
            return [true_div(pt_abs(i[0]), pt_abs(i[1]))]


@register_specialize
@node_rewriter([mul, true_div])
def local_abs_merge(fgraph, node):
    """
    Merge abs generated by local_abs_lift when the canonizer don't
    need it anymore

    """
    if node.op == mul and sum(i.owner.op == pt_abs for i in node.inputs if i.owner) > 1:
        inputs = []
        for i in node.inputs:
            if i.owner and i.owner.op == pt_abs:
                inputs.append(i.owner.inputs[0])
            elif isinstance(i, Constant):
                try:
                    const = get_underlying_scalar_constant_value(
                        i, only_process_constants=True
                    )
                except NotScalarConstantError:
                    return False
                if not const >= 0:
                    return False
                inputs.append(i)
            else:
                return False
        return [pt_abs(mul(*inputs))]
    if (
        node.op == true_div
        and sum(i.owner.op == pt_abs for i in node.inputs if i.owner) == 2
    ):
        return [
            pt_abs(
                true_div(node.inputs[0].owner.inputs[0], node.inputs[1].owner.inputs[0])
            )
        ]


@register_canonicalize
@register_stabilize
@register_specialize
@node_rewriter([log])
def local_log1p(fgraph, node):
    """Use log1p when the constant offset is exactly one.

    log(1 + x) -> log1p(x)
    log(1 - x) -> log1p(-x)
    """
    (log_arg,) = node.inputs
    log_arg_op = log_arg.owner_op
    if log_arg_op == add:
        scalars, _scalar_inputs, nonconsts = scalarconsts_rest(
            log_arg.owner.inputs, only_process_constants=True
        )
        # scalar_inputs are potentially dimshuffled and second'd scalars
        if nonconsts and scalars and np.sum(scalars) == 1:
            new_out = log1p(variadic_add(*nonconsts))
            return [
                broadcast_like_elemwise(new_out, node, fgraph=fgraph, stack_trace=True)
            ]

    elif log_arg_op == sub:
        one, other = log_arg.owner.inputs
        try:
            one = get_underlying_scalar_constant_value(one, only_process_constants=True)
        except NotScalarConstantError:
            return None

        if one != 1:
            return None

        new_out = log1p(neg(other))
        return [broadcast_like_elemwise(new_out, node, fgraph=fgraph, stack_trace=True)]
    return None


def add_calculate(num, denum, aslist=False, out_type=None):
    # TODO: make sure that this function and mul_calculate are similar
    if out_type is None:
        zero = 0.0
    else:
        zero = np.asarray(0, dtype=out_type.dtype)
    # zero = 0.0 if out_type is None else np.asarray(0,
    # dtype=out_type.dtype)
    if out_type and out_type.dtype == "bool":
        if len(denum) == 0:
            # NumPy 1.14 do not accept to do "bool - bool"
            v = reduce(np.add, num, zero)
        else:
            raise Exception(
                "bool subtraction not supported. This should not happen as"
                " an earlier error should have been raised"
            )
    else:
        v = reduce(np.add, num, zero) - reduce(np.add, denum, zero)
    if aslist:
        if np.all(v == 0):
            return []
        else:
            return [v]
    return v


local_add_canonizer = AlgebraicCanonizer(add, sub, neg, add_calculate)
add_canonizer = in2out(
    SequentialNodeRewriter(
        local_add_canonizer, local_second_sink, apply_all_rewrites=True
    ),
    name="add_canonizer_group",
)

register_canonicalize(local_add_canonizer, "shape_unsafe", name="local_add_canonizer")


def distribute_greedy(pos_pairs, neg_pairs, num, denum, out_type, minscore=0):
    # each pair in pos_pairs and neg_pairs is a num/denum pair. this
    # function attempts to add num and denum to the corresponding parts
    # of each pair, and counts how many multiplications/divisions can
    # be saved in that way.

    # each division is counted like div_cost multiplications
    # (typically, division costs more so we are willing to multiply more
    # in order to divide less)
    # 1.5 was obtained through an informal test and may very well be
    # platform dependent
    div_cost = 1.5

    # score is number of operations saved, higher is better
    score = len(num) + div_cost * len(denum)
    new_pos_pairs = list(
        itertools.starmap(
            local_mul_canonizer.simplify,
            [(n + num, d + denum, out_type) for (n, d) in pos_pairs],
        )
    )
    new_neg_pairs = list(
        itertools.starmap(
            local_mul_canonizer.simplify,
            [(n + num, d + denum, out_type) for (n, d) in neg_pairs],
        )
    )
    for (n, d), (nn, dd) in zip(
        pos_pairs + neg_pairs, new_pos_pairs + new_neg_pairs, strict=True
    ):
        # We calculate how many operations we are saving with the new
        # num and denum
        score += len(n) + div_cost * len(d) - len(nn) - div_cost * len(dd)
    if score <= minscore:
        # the change is not applied because it adds too many operations
        return False, pos_pairs, neg_pairs
    return True, new_pos_pairs, new_neg_pairs


def attempt_distribution(factor, num, denum, out_type):
    """Try to insert each `num` and each `denum` in the factor?

    Returns
    -------
    changes?, new_factor, new_num, new_denum
        If there are changes, `new_num` and `new_denum` contain all the
        numerators and denominators that could not be distributed in the factor

    """
    pos_terms, neg_terms = local_add_canonizer.get_num_denum(factor)
    if len(pos_terms) == 1 and not neg_terms:
        return False, factor, num, denum
    pos_pairs = list(map(local_mul_canonizer.get_num_denum, pos_terms))
    neg_pairs = list(map(local_mul_canonizer.get_num_denum, neg_terms))
    change = False
    for n in list(num):
        success, pos_pairs, neg_pairs = distribute_greedy(
            pos_pairs, neg_pairs, [n], [], out_type
        )
        if success:
            change = True
            num.remove(n)
    for d in list(denum):
        success, pos_pairs, neg_pairs = distribute_greedy(
            pos_pairs, neg_pairs, [], [d], out_type
        )
        if success:
            change = True
            denum.remove(d)
    if not change:
        return change, factor, num, denum
    else:
        return (
            change,
            local_add_canonizer.merge_num_denum(
                list(itertools.starmap(local_mul_canonizer.merge_num_denum, pos_pairs)),
                list(itertools.starmap(local_mul_canonizer.merge_num_denum, neg_pairs)),
            ),
            num,
            denum,
        )


@register_canonicalize
@register_stabilize
@node_rewriter([mul, true_div, reciprocal])
def local_greedy_distributor(fgraph, node):
    """Reduce the number of multiplications and/or divisions.

    This rewrite tries to apply distributivity of multiplication
    to addition in order to reduce the number of multiplications
    and/or divisions that must be done. The algorithm weighs division
    more than multiplication to account for the former's slightly
    greater computational cost.

    The following expressions are simplified:
    1. ``((a/x + b/y) * x * y) -> a*y + b*x``
    2. ``((a/x + b) * x) -> a + b*x``
    3. There are other forms too where node is a true_div.

    The following expressions are not simplified:
    4. ``((a + b) * x) /> a*x + b*x``

    This rewrite aims to reduce computational cost. It may also
    increase numerical stability, e.g. when ``x`` and/or ``y`` tend to ``0`` in
    Example 1.

    """

    out = node.outputs[0]
    num, denum = local_mul_canonizer.get_num_denum(out)
    if len(num) == 1 and not denum:
        return False

    new_num, new_denum = [], []

    change = False

    out_type = out.type
    for candidate in list(num):
        if candidate not in num:
            continue
        num.remove(candidate)
        _change, candidate, num, denum = attempt_distribution(
            candidate,
            num,
            denum,
            out_type,
        )

        change |= _change
        new_num.append(candidate)

    for candidate in list(denum):
        if candidate not in denum:
            continue
        denum.remove(candidate)
        _change, candidate, denum, num = attempt_distribution(
            candidate, denum, num, out_type
        )
        change |= _change
        new_denum.append(candidate)
    if not change:
        return False

    new_num += num
    new_denum += denum

    rval = local_mul_canonizer.merge_num_denum(new_num, new_denum)

    if rval.type != out.type:
        # WHY DOES THIS HAPPEN?
        return False

    return [rval]


get_clients_at_depth1 = partial(get_clients_at_depth, depth=1)
get_clients_at_depth2 = partial(get_clients_at_depth, depth=2)

# 1+erf(x)=>erfc(-x)
local_one_plus_erf = PatternNodeRewriter(
    (add, 1, (erf, "x")),
    (erfc, (neg, "x")),
    allow_multiple_clients=True,
    name="local_one_plus_erf",
    tracks=[erf],
    get_nodes=get_clients_at_depth1,
)
register_canonicalize(local_one_plus_erf)
register_stabilize(local_one_plus_erf)
register_specialize(local_one_plus_erf)

# 1-erf(x)=>erfc(x)
local_one_minus_erf = PatternNodeRewriter(
    (sub, 1, (erf, "x")),
    (erfc, "x"),
    allow_multiple_clients=True,
    name="local_one_minus_erf",
    tracks=[erf],
    get_nodes=get_clients_at_depth1,
)
register_canonicalize(local_one_minus_erf)
register_stabilize(local_one_minus_erf)
register_specialize(local_one_minus_erf)

# (-1)+erf(x) => -erfc(x)
# There is no need for erf(x)+(-1) nor erf(x) - 1, as the `local_add_mul`
# canonicalize will convert those to the matched pattern
local_erf_minus_one = PatternNodeRewriter(
    (add, -1, (erf, "x")),
    (neg, (erfc, "x")),
    allow_multiple_clients=True,
    name="local_erf_minus_one",
    tracks=[erf],
    get_nodes=get_clients_at_depth1,
)
register_canonicalize(local_erf_minus_one)
register_stabilize(local_erf_minus_one)
register_specialize(local_erf_minus_one)

# 1-erfc(x) => erf(x)
local_one_minus_erfc = PatternNodeRewriter(
    (sub, 1, (erfc, "x")),
    (erf, "x"),
    allow_multiple_clients=True,
    name="local_one_minus_erfc",
    tracks=[erfc],
    get_nodes=get_clients_at_depth1,
)
register_canonicalize(local_one_minus_erfc)
register_stabilize(local_one_minus_erfc)
register_specialize(local_one_minus_erfc)

# -1 + erfc(-x)=>erf(x)
local_erf_neg_minus_one = PatternNodeRewriter(
    (add, -1, (erfc, (neg, "x"))),
    (erf, "x"),
    allow_multiple_clients=True,
    name="local_erf_neg_minus_one",
    tracks=[erfc],
    get_nodes=get_clients_at_depth1,
)
register_canonicalize(local_erf_neg_minus_one)
register_stabilize(local_erf_neg_minus_one)
register_specialize(local_erf_neg_minus_one)


@register_stabilize
@register_specialize
@node_rewriter([log])
def local_log_erfc(fgraph, node):
    """Stability rewrite for ``log(erfc(x))``.

    Notes
    -----
        log(erfc(x)) => when x>threshold,
                    -x**2-log(x)-.5*log(pi)+log(1-1/(2*x**2)+3/(4*x**4)-15/(8*x**6))
        for float64: threshold=26.641747557 was chosen with:
        [(i,numpy.log(scipy.special.erfc(numpy.asarray([i],dtype='float64'))))
        for i in numpy.arange(26.641747557,26.6417475571,.00000000001)]
        for float32: threshold=10.0541949, [(i,numpy.log(scipy.special.erfc(
            numpy.asarray([i],dtype='float32')))) for i in numpy.arange(
            10.0541948,10.0541951,.0000001)]
    """

    if not (node.inputs[0].owner and node.inputs[0].owner.op == erfc):
        return False

    if hasattr(node.tag, "local_log_erfc_applied"):
        # We use that flag to don't apply the rewrite recursively
        # TODO FIXME: We shouldn't need to use tags for this.
        return False

    node.tag.local_log_erfc_applied = True

    x = node.inputs[0].owner.inputs[0]
    stab_value = (
        -(x**2)
        - log(x)
        - 0.5 * log(np.pi)
        + log(1 - 1 / (2 * x**2) + 3 / (4 * x**4) - 15 / (8 * x**6))
    )

    if node.outputs[0].dtype == "float32" or node.outputs[0].dtype == "float16":
        threshold = 10.0541949
    elif node.outputs[0].dtype == "float64":
        threshold = 26.641747557

    ret = switch(x < threshold, node.outputs[0], stab_value)
    ret.tag.values_eq_approx = values_eq_approx_remove_inf
    return [ret]


@register_stabilize
@register_specialize
@node_rewriter([true_div])
def local_grad_log_erfc_neg(fgraph, node):
    """Stability rewrite for the grad of ``log(erfc(x))``.

    Notes
    -----
        ([y*]exp(-(x**2)))/erfc(x)  # The y* is optional
        ([y*]exp(x**2))/erfc(-x) => [y*](when x > threshold,
                                sqrt(pi)*-x/(1-1/(2*x**2)+3/(4*x**4)-15/(8*x**6)))

        for float64: threshold=26.63 see at the end of the fct for the explanation
        for float32: threshold=9.3 see at the end of the fct for the explanation

    TODO: remove the constraint that there are only 2 inputs to exp(x**2)
    is the second.

    TODO: at the test point 10 in float32, there is instability in the original
    value. The original gives -30.0, the stab -20.1 and in float64 -18.1.
    Make it so that the test does not generate an error in that case!

    """
    if not (node.inputs[1].owner and node.inputs[1].owner.op == erfc):
        return False

    erfc_in = node.inputs[1]
    erfc_x = erfc_in.owner.inputs[0]

    if node.inputs[0].owner is None:
        return False

    # TODO: All of this should be replaced with a single, simple unification
    # The mul is optional.
    if node.inputs[0].owner.op != mul:
        mul_in = None
        y = []
        if not (node.inputs[0].owner and node.inputs[0].owner.op == exp):
            return False
        exp_in = node.inputs[0]
    else:
        mul_in = node.inputs[0]
        exp_in = None
        for idx, inp in enumerate(mul_in.owner.inputs):
            if inp.owner and inp.owner.op == exp:
                exp_in = inp
                break
        else:
            return False

        if len(mul_in.owner.inputs) == 2:
            y = [mul_in.owner.inputs[1 - idx]]
        else:
            y = mul_in.owner.inputs[:]
            del y[idx]

    if exp_in.owner.inputs[0].owner is None:
        return False

    if exp_in.owner.inputs[0].owner.op == neg:
        neg_in = exp_in.owner.inputs[0]
        if not (
            neg_in.owner.inputs[0].owner and neg_in.owner.inputs[0].owner.op == sqr
        ):
            return False
        sqr_in = neg_in.owner.inputs[0]
        x = sqr_in.owner.inputs[0]
    elif exp_in.owner.inputs[0].owner.op == mul:
        # We should compare that -(erfc_x**2) is equivalent to mul_neg.
        # There is currently no easy way to do this in the general case,
        # so we implement some common case for now.

        # In many cases the neg are replaced by mul in the graph.
        # This also allows to stabilize log(erfc(cst*x)).
        mul_neg = exp_in.owner.inputs[0]

        # In case that multiple mul are not fused together, we do it here.
        def check_input(inputs):
            new_inputs = []
            for i in inputs:
                if i.owner and i.owner.op == mul:
                    new_inputs.extend(check_input(i.owner.inputs))
                else:
                    new_inputs.append(i)
            return new_inputs

        mul_inputs = check_input(mul_neg.owner.inputs)

        # Put the constant first.
        for i in range(len(mul_inputs)):
            if isinstance(i, Constant):
                if i == 0:
                    break
                else:
                    tmp = mul_inputs[0]
                    mul_inputs[0] = mul_inputs[i]
                    mul_inputs[i] = tmp
                    break
        mul_neg = mul(*mul_inputs)

        try:
            cst2 = get_underlying_scalar_constant_value(
                mul_neg.owner.inputs[0], only_process_constants=True
            )
        except NotScalarConstantError:
            return False

        if len(mul_neg.owner.inputs) == 2:
            if not (
                mul_neg.owner.inputs[1].owner
                and mul_neg.owner.inputs[1].owner.op == sqr
            ):
                return False
            sqr_in = mul_neg.owner.inputs[1]
            x = sqr_in.owner.inputs[0]
        elif len(mul_neg.owner.inputs) == 3:
            if mul_neg.owner.inputs[1] is not mul_neg.owner.inputs[2]:
                return False
            x = mul_neg.owner.inputs[1]
        else:
            return False

        if cst2 != -1:
            if not (
                erfc_x.owner
                and erfc_x.owner.op == mul
                and len(erfc_x.owner.inputs) == 2
            ):
                # todo implement that case
                return False
            if erfc_x.owner.inputs[1] is not mul_neg.owner.inputs[1]:
                return False

            x = erfc_x
            try:
                cst = get_underlying_scalar_constant_value(
                    erfc_x.owner.inputs[0], only_process_constants=True
                )
            except NotScalarConstantError:
                return False
            if cst2 != -cst * 2:
                return False

            # The constant is valid. Must check that the
        elif erfc_x is not x:
            return False

    else:
        return False

    if hasattr(node.tag, "local_grad_log_erfc_neg"):
        # We use that flag to don't apply the rewrite recursively
        # TODO FIXME: We shouldn't need to use tags for this.
        return False

    if erfc_x is not x:
        return None

    # we move the y outside the div.
    true_div_no_mul = true_div(exp_in, erfc_in)
    true_div_no_mul.owner.tag.local_grad_log_erfc_neg = True

    # aaron value
    stab_value = (
        x
        * pt_pow(1 - 1 / (2 * (x**2)) + 3 / (4 * (x**4)) - 15 / (8 * (x**6)), -1)
        * cast(sqrt(np.pi), dtype=x.dtype)
    )

    if x.dtype == "float32" or x.dtype == "float16":
        threshold = 9.3
        # threshold = 10.1
    elif x.dtype == "float64":
        threshold = 26.641747557

    ret = switch(x < threshold, true_div_no_mul, stab_value)

    if y:
        ret = mul(ret, *y)

    ret.tag.values_eq_approx = values_eq_approx_remove_inf_nan

    return [ret]


def isclose(x, ref, rtol=0, atol=0, num_ulps=10):
    """

    Returns
    -------
    bool
        True iff x is a constant close to ref (by default 10 ULPs).

    """
    x = np.asarray(x)
    if np.issubdtype(x.dtype, np.floating):
        atol = atol + num_ulps * np.abs(np.spacing(x.dtype.type(ref)))
    return np.allclose(x, ref, rtol=rtol, atol=atol)


def _is_1(expr):
    """Return whether expr is a scalar constant equal to 1."""
    try:
        return bool(get_underlying_scalar_constant_value(expr) == 1)
    except NotScalarConstantError:
        return False


logsigm_to_softplus = PatternNodeRewriter(
    (log, (sigmoid, "x")),
    (neg, (softplus, (neg, "x"))),
    allow_multiple_clients=True,
    values_eq_approx=values_eq_approx_remove_inf,
    tracks=[sigmoid],
    get_nodes=get_clients_at_depth1,
)
log1p_neg_sigmoid = PatternNodeRewriter(
    (log1p, (neg, (sigmoid, "x"))),
    (neg, (softplus, "x")),
    values_eq_approx=values_eq_approx_remove_inf,
    allow_multiple_clients=True,
    tracks=[sigmoid],
    get_nodes=get_clients_at_depth2,
    name="log1p_neg_sigmoid",
)
# Canonicalize can write the negation as multiplication by -1.
log1p_mul_neg_sigmoid = PatternNodeRewriter(
    (log1p, (mul, -1, (sigmoid, "x"))),
    (neg, (softplus, "x")),
    values_eq_approx=values_eq_approx_remove_inf,
    allow_multiple_clients=True,
    tracks=[sigmoid],
    get_nodes=get_clients_at_depth2,
    name="log1p_mul_neg_sigmoid",
)

register_stabilize(logsigm_to_softplus, name="logsigm_to_softplus")
register_specialize(log1p_neg_sigmoid)
register_specialize(log1p_mul_neg_sigmoid)


@register_stabilize
@node_rewriter([softplus])
def local_softplus_log_odds(fgraph, node):
    """Cancel complementary softpluses, including those from sigmoid log odds.

    softplus(x) - softplus(-x) -> x
    -softplus(-x) - (-softplus(x)) -> x
    -softplus(x) - (-softplus(-x)) -> -x
    """
    clients = itertools.chain(
        get_clients_at_depth1(fgraph, node), get_clients_at_depth2(fgraph, node)
    )
    for client in clients:
        if client.op != sub:
            continue

        left, right = client.inputs
        match left.owner_op_and_inputs, right.owner_op_and_inputs:
            case (Elemwise(ps_math.Softplus()), x), (Elemwise(ps_math.Softplus()), y):
                pass
            case (Elemwise(ps.Neg()), left_arg), (Elemwise(ps.Neg()), right_arg):
                # Subtracting two negations reverses the order of the softpluses.
                if left_arg.owner_op != softplus or right_arg.owner_op != softplus:
                    continue
                [x] = right_arg.owner.inputs
                [y] = left_arg.owner.inputs
            case _:
                continue

        for value, opposite in ((y, x), (x, y)):
            match value.owner_op_and_inputs:
                case (
                    (Elemwise(ps.Neg()), arg)
                    | (Elemwise(ps.Mul()), TensorConstant(unique_value=-1), arg)
                    | (Elemwise(ps.Mul()), arg, TensorConstant(unique_value=-1))
                ) if arg is opposite:
                    result = broadcast_like_elemwise(
                        x, client, fgraph=fgraph, stack_trace=True
                    )
                    if client.out.type.is_super(result.type):
                        return {client.out: result}
                    break
    return None


def is_1pexp(t, only_process_constants=True):
    """

    Returns
    -------
    object
        If 't' is of the form (1+exp(x)), return (False, x).
        Else return None.

    """
    if t.owner and t.owner.op == add:
        scalars, _scalar_inputs, nonconsts = scalarconsts_rest(
            t.owner.inputs, only_process_constants=only_process_constants
        )
        # scalar_inputs are potentially dimshuffled and filled with scalars
        if len(nonconsts) == 1:
            maybe_exp = nonconsts[0]
            if maybe_exp.owner and maybe_exp.owner.op == exp:
                # Verify that the constant terms sum to 1.
                if scalars:
                    scal_sum = scalars[0]
                    for s in scalars[1:]:
                        scal_sum = scal_sum + s
                    if isclose(scal_sum, 1):
                        return False, maybe_exp.owner.inputs[0]
    return None


def is_exp(var):
    """
    Match a variable with either of the `exp(x)` or `-exp(x)` patterns.

    Parameters
    ----------
    var
        The Variable to analyze.

    Returns
    -------
    tuple
        A pair (b, x) with `b` a boolean set to True if `var` is of the
        form `-exp(x)` and False if `var` is of the form `exp(x)`. If `var`
        cannot be cast into either form, then return `None`.

    """
    _neg = False
    neg_info = is_neg(var)
    if neg_info is not None:
        _neg = True
        var = neg_info
    if var.owner and var.owner.op == exp:
        return _neg, var.owner.inputs[0]


def is_mul(var):
    """
    Match a variable with `x * y * z * ...`.

    Parameters
    ----------
    var
        The Variable to analyze.

    Returns
    -------
    object
        A list [x, y, z, ...] if `var` is of the form `x * y * z * ...`,
        or None if `var` cannot be cast into this form.

    """
    if var.owner and var.owner.op == mul:
        return var.owner.inputs
    else:
        return None


def partition_num_or_denom(r, f):
    if r.owner and r.owner.op == mul:
        a = r.owner.inputs
    else:
        a = [r]

    # ugly 2.4-compatible thing
    f_terms = []
    _neg = False
    rest = []
    for t in a:
        f_t = f(t)
        if f_t is None:
            rest.append(t)
        else:
            neg_t, f_t = f_t
            f_terms.append(f_t)
            _neg ^= neg_t  # bit flip if neg_t is true
    return f_terms, rest, _neg


def is_neg(var):
    """
    Match a variable with the `-x` pattern.

    Parameters
    ----------
    var
        The Variable to analyze.

    Returns
    -------
    object
        `x` if `var` is of the form `-x`, or None otherwise.

    """
    var_node = var.owner
    if not var_node:
        return None
    # First match against `neg`.
    if var_node.op == neg:
        return var_node.inputs[0]
    # Then match against a multiplication by -1.
    if var_node.op == mul and len(var_node.inputs) >= 2:
        for idx, mul_input in enumerate(var_node.inputs):
            try:
                constant = get_underlying_scalar_constant_value(mul_input)
                is_minus_1 = isclose(constant, -1)
            except NotScalarConstantError:
                is_minus_1 = False
            if is_minus_1:
                # Found a multiplication by -1.
                if len(var_node.inputs) == 2:
                    # Only return the other input.
                    return var_node.inputs[1 - idx]
                else:
                    # Return the multiplication of all other inputs.
                    return mul(*(var_node.inputs[0:idx] + var_node.inputs[idx + 1 :]))
    # No match.
    return None


@register_stabilize
@node_rewriter([true_div])
def local_exp_over_1_plus_exp(fgraph, node):
    """

    exp(x)/(1+exp(x)) -> sigm(x)
    c/(1+exp(x)) -> c*sigm(-x)

    """
    # This rewrite should be done for numerical stability
    # so we don't care to check client counts
    # find all the exp() terms in the numerator
    num, denom = node.inputs
    num_exp_x, num_rest, num_neg = partition_num_or_denom(num, is_exp)
    denom_1pexp, denom_rest, denom_neg = partition_num_or_denom(denom, is_1pexp)

    sigmoids = []
    for t in denom_1pexp:
        if t in num_exp_x:
            # case: exp(x) /(1+exp(x))
            sigmoids.append(sigmoid(t))
            del num_exp_x[num_exp_x.index(t)]
        else:
            # case: 1/(1+exp(x))
            sigmoids.append(sigmoid(-t))
        copy_stack_trace(node.outputs[0], sigmoids[-1])

    if not sigmoids:  # we didn't find any.  abort
        return
    # put the new numerator together
    new_num = sigmoids + [exp(t) for t in num_exp_x] + num_rest
    new_num = variadic_mul(*new_num)

    if num_neg ^ denom_neg:
        new_num = -new_num

    copy_stack_trace(num, new_num)

    if len(denom_rest) == 0:
        out = new_num
    elif len(denom_rest) == 1:
        out = new_num / denom_rest[0]
    else:
        out = new_num / mul(*denom_rest)

    if out.dtype != node.outputs[0].dtype:
        out = cast(out, node.outputs[0].dtype)

    copy_stack_trace(node.outputs[0], out)
    return [out]


def parse_mul_tree(root):
    """
    Parse a tree of multiplications starting at the given root.

    Parameters
    ----------
    root
        The variable at the root of the tree.

    Returns
    -------
    object
        A tree where each non-leaf node corresponds to a multiplication
        in the computation of `root`, represented by the list of its inputs.
        Each input is a pair [n, x] with `n` a boolean value indicating whether
        sub-tree `x` should be negated.

    Examples
    --------

    .. code-block:: python

        x * y               -> [False, [[False, x], [False, y]]]
        -(x * y)            -> [True, [[False, x], [False, y]]]
        -x * y              -> [False, [[True, x], [False, y]]]
        -x                  -> [True, x]
        (x * y) * -z        -> [False, [[False, [[False, x], [False, y]]],
                                        [True, z]]]

    """
    # Is it a multiplication?
    mul_info = is_mul(root)
    if mul_info is None:
        # Is it a negation?
        neg_info = is_neg(root)
        if neg_info is None:
            # Keep the root "as is".
            return [False, root]
        else:
            # Recurse, inverting the negation.
            neg, sub_tree = parse_mul_tree(neg_info)
            return [not neg, sub_tree]
    else:
        # Recurse into inputs.
        return [False, list(map(parse_mul_tree, mul_info))]


def replace_leaf(arg, leaves, new_leaves, op, neg):
    """
    Attempt to replace a leaf of a multiplication tree.

    We search for a leaf in `leaves` whose argument is `arg`, and if we find
    one, we remove it from `leaves` and add to `new_leaves` a leaf with
    argument `arg` and variable `op(arg)`.

    Parameters
    ----------
    arg
        The argument of the leaf we are looking for.
    leaves
        List of leaves to look into. Each leaf should be a pair
        (x, l) with `x` the argument of the Op found in the leaf, and `l` the
        actual leaf as found in a multiplication tree output by `parse_mul_tree`
        (i.e. a pair [boolean, variable]).
    new_leaves
        If a replacement occurred, then the leaf is removed from `leaves`
        and added to the list `new_leaves` (after being modified by `op`).
    op
        A function that, when applied to `arg`, returns the Variable
        we want to replace the original leaf variable with.
    neg : bool
        If True, then the boolean value associated to the leaf should
        be swapped. If False, then this value should remain unchanged.

    Returns
    -------
    bool
        True if a replacement occurred, or False otherwise.

    """
    for idx, x in enumerate(leaves):
        if x[0] == arg:
            x[1][0] ^= neg
            x[1][1] = op(arg)
            leaves.pop(idx)
            new_leaves.append(x)
            return True
    return False


def simplify_mul(tree):
    """
    Simplify a multiplication tree.

    Parameters
    ----------
    tree
        A multiplication tree (as output by `parse_mul_tree`).

    Returns
    -------
    object
        A multiplication tree computing the same output as `tree` but without
        useless multiplications by 1 nor -1 (identified by leaves of the form
        [False, None] or [True, None] respectively). Useless multiplications
        (with less than two inputs) are also removed from the tree.

    """
    neg, inputs = tree
    if isinstance(inputs, list):
        # Recurse through inputs.
        s_inputs = []
        for s_i in map(simplify_mul, inputs):
            if s_i[1] is None:
                # Multiplication by +/-1.
                neg ^= s_i[0]
            else:
                s_inputs.append(s_i)
        if not s_inputs:
            # The multiplication is empty.
            rval = [neg, None]
        elif len(s_inputs) == 1:
            # The multiplication has a single input.
            s_inputs[0][0] ^= neg
            rval = s_inputs[0]
        else:
            rval = [neg, s_inputs]
    else:
        rval = tree
    # print(f"simplify_mul: {tree} -> {rval}")
    return rval


def compute_mul(tree):
    """
    Compute the Variable that is the output of a multiplication tree.

    This is the inverse of the operation performed by `parse_mul_tree`, i.e.
    compute_mul(parse_mul_tree(tree)) == tree.

    Parameters
    ----------
    tree
        A multiplication tree (as output by `parse_mul_tree`).

    Returns
    -------
    object
        A Variable that computes the multiplication represented by the tree.

    """
    neg, inputs = tree
    if inputs is None:
        raise AssertionError(
            "Function `compute_mul` found a missing leaf, did you forget to "
            "call `simplify_mul` on the tree first?"
        )
    elif isinstance(inputs, list):
        # Recurse through inputs.
        rval = mul(*map(compute_mul, inputs))
    else:
        rval = inputs
    if neg:
        rval = -rval
    return rval


def perform_sigm_times_exp(
    tree,
    exp_x=None,
    exp_minus_x=None,
    sigm_x=None,
    sigm_minus_x=None,
    parent=None,
    child_idx=None,
):
    """
    Core processing of the `local_sigm_times_exp` rewrite.

    This recursive function operates on a multiplication tree as output by
    `parse_mul_tree`. It walks through the tree and modifies it in-place
    by replacing matching pairs (exp, sigmoid) with the desired version.

    Parameters
    ----------
    tree
        The sub-tree to operate on.
    exp_x
        List of arguments ``x`` so that ``exp(x)`` exists somewhere in the whole
        multiplication tree. Each argument is a pair ``(x, leaf)`` with ``x`` the
        argument of the exponential, and ``leaf`` the corresponding leaf in the
        multiplication tree (of the form ``[n, exp(x)]`` -- see `parse_mul_tree`).
        If ``None``, this argument is initialized to an empty list.
    exp_minus_x
        Similar to `exp_x`, but for ``exp(-x)``.
    sigm_x
        Similar to `exp_x`, but for ``sigmoid(x)``.
    sigm_minus_x
        Similar to `exp_x`, but for ``sigmoid(-x)``.
    parent
        Parent of `tree` (``None`` if `tree` is the global root).
    child_idx
        Index of `tree` in its parent's inputs (``None`` if `tree` is the global
        root).

    Returns
    -------
    bool
        ``True`` if a modification was performed somewhere in the whole multiplication
        tree, or ``False`` otherwise.

    """
    if exp_x is None:
        exp_x = []
    if exp_minus_x is None:
        exp_minus_x = []
    if sigm_x is None:
        sigm_x = []
    if sigm_minus_x is None:
        sigm_minus_x = []
    neg, inputs = tree
    if isinstance(inputs, list):
        # Recurse through inputs of the multiplication.
        rval = False
        for sub_idx, sub_tree in enumerate(inputs):
            rval |= perform_sigm_times_exp(
                tree=sub_tree,
                parent=tree,
                child_idx=sub_idx,
                exp_x=exp_x,
                exp_minus_x=exp_minus_x,
                sigm_x=sigm_x,
                sigm_minus_x=sigm_minus_x,
            )
        return rval
    else:
        # Reached a leaf: if it is an exponential or a sigmoid, then we
        # first attempt to find a match in leaves already visited.
        # If there is such a match, we modify the already-visited leaf
        # accordingly: for instance if we visited a leaf sigmoid(x), then
        # find later a -exp(-x), we replace the previous leaf by
        # -sigmoid(-x) and remove the -exp(-x) from the tree.
        # If no match is found, then we register this leaf so that it can
        # be found later while walking the tree.
        var = inputs
        keep_it = False
        exp_info = is_exp(var)
        if exp_info is not None:
            exp_neg, exp_arg = exp_info
            neg ^= exp_neg
            neg_arg = is_neg(exp_arg)
            if neg_arg is None:
                if not replace_leaf(exp_arg, sigm_minus_x, sigm_x, sigmoid, neg):
                    exp_x.append((exp_arg, tree))
                    keep_it = True
            else:
                if not replace_leaf(
                    neg_arg, sigm_x, sigm_minus_x, lambda x: sigmoid(-x), neg
                ):
                    exp_minus_x.append((neg_arg, tree))
                    keep_it = True
        elif var.owner and var.owner.op == sigmoid:
            sigm_arg = var.owner.inputs[0]
            neg_arg = is_neg(sigm_arg)
            if neg_arg is None:
                if not replace_leaf(
                    sigm_arg, exp_minus_x, sigm_minus_x, lambda x: sigmoid(-x), neg
                ):
                    sigm_x.append((sigm_arg, tree))
                    keep_it = True
            else:
                if not replace_leaf(neg_arg, exp_x, sigm_x, sigmoid, neg):
                    sigm_minus_x.append((neg_arg, tree))
                    keep_it = True
        else:
            # It is not an exponential nor a sigmoid.
            keep_it = True
        if not keep_it:
            # Delete this leaf, i.e. replace it by [False, None] (corresponding
            # to a multiplication by 1).
            assert parent is not None
            parent[1][child_idx] = [False, None]
        return not keep_it


@register_stabilize
@node_rewriter([mul])
def local_sigm_times_exp(fgraph, node):
    """
    exp(x) * sigm(-x) -> sigm(x)
    exp(-x) * sigm(x) -> sigm(-x)

    todo: add stack traces to the intermediate variables
    """
    # Obtain tree of multiplications starting at this node.
    mul_tree = parse_mul_tree(node.outputs[0])
    did_something = perform_sigm_times_exp(mul_tree)
    if not did_something:
        # No change.
        return None
    # The rewrite may have introduced multiplications by 1 in the tree:
    # get rid of them.
    mul_tree = simplify_mul(mul_tree)
    # Recompute final output based on the updated tree.
    out = compute_mul(mul_tree)
    # keep the stack trace
    copy_stack_trace(node.outputs[0], out)
    return [out]


@register_stabilize
@node_rewriter([reciprocal])
def local_reciprocal_1_plus_exp(fgraph, node):
    """``reciprocal(1+exp(x)) -> sigm(-x)``

    TODO: This is redundant; we can just decided on *one* canonical form
    for division (e.g. either `true_div` or `reciprocal`) and have this
    taken care of with existing rewrites.
    """
    # This Rewrite should be done for numerical stability
    # so we don't care to check client counts
    reciprocal_arg = node.inputs[0]
    if reciprocal_arg.owner and reciprocal_arg.owner.op == add:
        scalars_, _scalar_inputs, nonconsts = scalarconsts_rest(
            reciprocal_arg.owner.inputs, only_process_constants=True
        )
        # scalar_inputs are potentially dimshuffled and second'd scalars
        if len(nonconsts) == 1:
            if nonconsts[0].owner and nonconsts[0].owner.op == exp:
                if scalars_ and isclose(np.sum(scalars_), 1):
                    new_out = sigmoid(neg(nonconsts[0].owner.inputs[0]))
                    new_out = broadcast_like_elemwise(new_out, node, fgraph=fgraph)
                    # keep combined stack traces of
                    #     exp(x):           nonconsts[0],
                    #     1 + exp(x):       reciprocal_arg,
                    #     1 / (1 + exp(x)): node.outputs[0]
                    copy_stack_trace(
                        [nonconsts[0], reciprocal_arg, node.outputs[0]], new_out
                    )
                    return [new_out]


# 1 - sigmoid(x) -> sigmoid(-x)
local_1msigmoid = PatternNodeRewriter(
    (sub, dict(pattern="y", constraint=_is_1), (sigmoid, "x")),
    (sigmoid, (neg, "x")),
    tracks=[sigmoid],
    get_nodes=get_clients_at_depth1,
    name="local_1msigmoid",
)
register_stabilize(local_1msigmoid)
register_specialize(local_1msigmoid)


@node_rewriter([log1p])
def local_log1p_plusminus_exp(fgraph, node):
    """Transforms log1p of ±exp(x) into log1pexp (aka softplus) / log1mexp
    ``log1p(exp(x))  -> log1pexp(x)``
    ``log1p(-exp(x)) -> log1mexp(x)``
    where "-" can be "neg" or any other expression detected by "is_neg"
    """
    (log1p_arg,) = node.inputs
    exp_info = is_exp(log1p_arg)
    if exp_info is not None:
        exp_neg, exp_arg = exp_info
        if exp_neg:
            return [log1mexp(exp_arg)]
        else:
            return [log1pexp(exp_arg)]  # aka softplus


@node_rewriter([expm1])
def logmexpm1_to_log1mexp(fgraph, node):
    """``log(-expm1(x)) -> log1mexp(x)``
    where "-" can be "neg" or any other expression detected by "is_neg"
    """
    rewrites = {}
    for node in get_clients_at_depth(fgraph, node, depth=2):
        if node.op == log:
            (log_arg,) = node.inputs
            neg_arg = is_neg(log_arg)
            if neg_arg is not None and neg_arg.owner and neg_arg.owner.op == expm1:
                (expm1_arg,) = neg_arg.owner.inputs
                rewrites[node.outputs[0]] = log1mexp(expm1_arg)
    return rewrites


# log(exp(a) - exp(b)) -> a + log1mexp(b - a)
# special care is taken for a == b == -inf, by wrapping -> switch(b == -inf, a, ...)
logdiffexp_to_log1mexpdiff = PatternNodeRewriter(
    (log, (sub, (exp, "x"), (exp, "y"))),
    (switch, (eq, "y", -np.inf), "x", (add, "x", (log1mexp, (sub, "y", "x")))),
    allow_multiple_clients=True,
    name="logdiffexp_to_log1mexpdiff",
)


def register_stabilize_exp_log():
    """Order exp/log rewrites around guarded cancellation.

    A domain switch can preserve the operands while hiding their original
    pattern. Running tier 1 first keeps these matchers simple:

    - ``local_exp_log`` cancels inverse pairs before a switch separates them.
    - ``local_log1p_plusminus_exp`` needs the exponential in complements such as
      ``log1p(-exp(log1p(x)))``.
    - The sigmoid complement rewrites run first because the current sigmoid
      pullback is numerically unstable. See `draft PR #2041
      <https://github.com/pymc-devs/pytensor/pull/2041>`_.
    - ``logmexpm1_to_log1mexp`` recognizes the complement before
      ``expm1(log(x))`` becomes a guarded subtraction.
    - ``logdiffexp_to_log1mexpdiff`` needs both exponents for the stable difference.
    - ``local_log_add_exp`` and ``local_log_sum_exp`` need the exponential
      arguments to form stable sums.
    - ``local_softmax_stabilize`` matches the exponential shared by the
      numerator and the denominator's sum.

    Tier 2 performs guarded inverses. The ordinary sweep folds provable
    comparisons and removes constant switches. A switch may need another
    sweep if its comparison folds after the switch was visited.

    Every successful tier 2 rewrite triggers another pass over tier 1
    candidates. Prefer specific Op tracks, especially in tier 1.
    """
    db = PrioritizedDB()
    register_stabilize(db, "fast_compile", name="stabilize_exp_log")
    symbolic_recognition_tags = ("fast_compile", "symbolic_op_recognition")
    for rewrite, *tags in (
        (local_exp_log,),
        (local_log1p_plusminus_exp,),
        (log1p_neg_sigmoid,),
        (log1p_mul_neg_sigmoid,),
        (logmexpm1_to_log1mexp,),
        (logdiffexp_to_log1mexpdiff,),
        (local_log_add_exp, *symbolic_recognition_tags),
        (local_log_sum_exp, *symbolic_recognition_tags),
        (local_softmax_stabilize, *symbolic_recognition_tags),
    ):
        db.register(
            rewrite.__name__, rewrite, "stabilize", "fast_run", *tags, priority=0
        )

    db.register(
        "local_exp_log_nan_switch",
        local_exp_log_nan_switch,
        "stabilize",
        "fast_run",
        priority=1,
    )


register_stabilize_exp_log()

# sigmoid(log(x / (1-x)) -> x
# i.e., sigmoid(logit(x)) -> x
local_sigmoid_logit = PatternNodeRewriter(
    (sigmoid, (log, (true_div, "x", (sub, 1, "x")))),
    "x",
    allow_multiple_clients=True,
    name="local_sigmoid_logit",
)
register_canonicalize(local_sigmoid_logit)
register_specialize(local_sigmoid_logit)

# sigmoid(x) / (1 - sigmoid(x)) -> exp(x)
# i.e. odds(sigmoid(x)) -> exp(x)
# 1 - sigmoid(x) cancels to exactly zero for x >~ 37, making the ratio inf where the
# true value stays representable up to x ~ 709.
# Composed with log(exp(x)) -> x this also covers logit(sigmoid(x)) -> x, so no
# separate rewrite is needed for the logged form.
local_odds_sigmoid = PatternNodeRewriter(
    (true_div, (sigmoid, "x"), (sub, 1, (sigmoid, "x"))),
    (exp, "x"),
    tracks=[sigmoid],
    get_nodes=get_clients_at_depth1,
    allow_multiple_clients=True,
    name="local_odds_sigmoid",
)
register_canonicalize(local_odds_sigmoid)
register_stabilize(local_odds_sigmoid)
register_specialize(local_odds_sigmoid)

# (1 - sigmoid(x)) / sigmoid(x) -> exp(-x)
local_inv_odds_sigmoid = PatternNodeRewriter(
    (true_div, (sub, 1, (sigmoid, "x")), (sigmoid, "x")),
    (exp, (neg, "x")),
    tracks=[sigmoid],
    get_nodes=get_clients_at_depth1,
    allow_multiple_clients=True,
    name="local_inv_odds_sigmoid",
)
register_canonicalize(local_inv_odds_sigmoid)
register_stabilize(local_inv_odds_sigmoid)
register_specialize(local_inv_odds_sigmoid)


@register_canonicalize
@register_useless
@node_rewriter([_conj])
def local_useless_conj(fgraph, node):
    r"""Remove `conj` `Op`\s applied to non-imaginary variable types."""
    x = node.inputs[0]
    if x.type.dtype not in complex_dtypes:
        return [x]


local_polygamma_to_digamma = PatternNodeRewriter(
    (polygamma, 0, "x"),
    (digamma, "x"),
    allow_multiple_clients=True,
    name="local_polygamma_to_digamma",
)

register_specialize(local_polygamma_to_digamma)

local_polygamma_to_tri_gamma = PatternNodeRewriter(
    (polygamma, 1, "x"),
    (tri_gamma, "x"),
    allow_multiple_clients=True,
    name="local_polygamma_to_tri_gamma",
)

register_specialize(local_polygamma_to_tri_gamma)

local_log_iv = PatternNodeRewriter(
    # Rewrite log(iv(v, x)) = log(ive(v, x) * exp(abs(x))) -> log(ive(v, x)) + abs(x)
    (log, (mul, (ive, "v", "x"), (exp, (pt_abs, "x")))),
    (add, (log, (ive, "v", "x")), (pt_abs, "x")),
    allow_multiple_clients=True,
    name="local_log_iv",
    # Start the rewrite from the less likely ive node
    tracks=[ive],
    get_nodes=get_clients_at_depth2,
)

register_stabilize(local_log_iv)
