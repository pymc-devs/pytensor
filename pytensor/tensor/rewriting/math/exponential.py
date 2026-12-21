"""Rewrites for exponentials, logarithms and their numerically stable variants."""

import numpy as np

import pytensor.scalar.basic as ps
import pytensor.scalar.math as ps_math
from pytensor.graph.basic import Constant
from pytensor.graph.rewriting.basic import (
    PatternNodeRewriter,
    copy_stack_trace,
    node_rewriter,
)
from pytensor.tensor.basic import (
    as_tensor_variable,
    cast,
    constant,
    switch,
)
from pytensor.tensor.elemwise import Elemwise
from pytensor.tensor.math import (
    Prod,
    add,
    eq,
    exp,
    expm1,
    ge,
    gt,
    invert,
    isnan_,
    le,
    log,
    log1mexp,
    log1p,
    log1pexp,
    lt,
    mul,
    neg,
    reciprocal,
    sigmoid,
    sign,
    softplus,
    sub,
    true_div,
    variadic_add,
    variadic_mul,
)
from pytensor.tensor.math import abs as pt_abs
from pytensor.tensor.rewriting.basic import (
    broadcast_like_elemwise,
    register_canonicalize,
    register_specialize,
    register_stabilize,
)
from pytensor.tensor.rewriting.math.basic import (
    get_clients_at_depth2,
    inclusive_scalar_bound,
    mul_div_factors,
    signed_real_var,
    unit_offset,
)
from pytensor.tensor.special import LogSoftmax, Softmax
from pytensor.tensor.subtensor import _is_provably_positive
from pytensor.tensor.type import values_eq_approx_remove_inf
from pytensor.tensor.variable import TensorConstant


@register_stabilize
@register_specialize
@node_rewriter([exp])
def local_exp_bounds(fgraph, node):
    """Compare the exponent directly before exp rounds to zero or one.

    exp(x) > 0 -> x > -inf
    exp(x) >= 1 -> x >= 0
    exp(x) <= 1 -> x <= 0

    ``non_negative_comparison`` handles exp(x) >= 0, exp(x) < 0 and
    comparisons with negative constants.
    """
    [x] = node.inputs
    if x.type.kind == "c":
        return None

    replacements = {}
    for client, index in fgraph.clients[node.out]:
        if client.op not in (ge, le, gt, lt):
            continue
        bound = client.inputs[1 - index]
        if not (isinstance(bound, TensorConstant) and bound.type.kind != "c"):
            continue
        comparison = client.op, index
        if client.op in (ge, le) and bound.unique_value == 1:
            compare = ge if comparison in ((ge, 0), (le, 1)) else le
            result = compare(x, constant(0, dtype=x.dtype))
        elif (
            comparison in ((gt, 0), (lt, 1))
            and bound.unique_value == 0
            and x.type.kind == "f"
        ):
            result = gt(x, constant(-np.inf, dtype=x.dtype))
        else:
            continue
        replacements[client.out] = broadcast_like_elemwise(
            result, client, fgraph=fgraph, stack_trace=True
        )
    return replacements or None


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
    match unit_offset(node.out):
        case arg, sign, offset if sign == -offset and arg.owner_op == exp:
            [x] = arg.owner.inputs
            result = expm1(x) if sign == 1 else -expm1(x)
            return [
                broadcast_like_elemwise(result, node, fgraph=fgraph, stack_trace=True)
            ]


@register_canonicalize
@register_stabilize
@register_specialize
@node_rewriter([log])
def local_log1p(fgraph, node):
    """Use log1p when the constant offset is exactly one.

    log(1 + x) -> log1p(x)
    log(1 - x) -> log1p(-x)
    log(-(x - 1)) -> log1p(-x)
    """
    [arg] = node.inputs
    op = arg.owner_op
    if not isinstance(op, Elemwise):
        return None

    match op.scalar_op, arg.owner.inputs:
        case ps.Add(), [TensorConstant(unique_value=1), *rest]:
            result = log1p(variadic_add(*rest))
        case ps.Sub(), [TensorConstant(unique_value=1), x]:
            result = log1p(-cast(x, arg.dtype))
        case ps.Neg(), _ if arg.type.kind == "f":
            match unit_offset(arg):
                case x, sign, 1:
                    x = cast(x, arg.dtype)
                    result = log1p(x if sign == 1 else -x)
                case _:
                    return None
        case _:
            return None
    return [broadcast_like_elemwise(result, node, fgraph=fgraph, stack_trace=True)]


@register_stabilize
@register_specialize
@node_rewriter([log1p])
def local_log1p_unit_offset(fgraph, node):
    """Cancel exact unit offsets introduced after canonicalization.

    log1p(x - 1) -> log(x)
    log1p(-1 - x) -> log(-x)
    """
    [value] = node.inputs
    match unit_offset(value):
        case x, sign, -1 if value.type.kind == "f":
            x = cast(x, value.dtype)
            result = log(x if sign == 1 else -x)
            return [
                broadcast_like_elemwise(result, node, fgraph=fgraph, stack_trace=True)
            ]


@register_stabilize
@register_specialize
@node_rewriter([expm1])
def local_expm1_unit_offset(fgraph, node):
    """Cancel exact unit offsets in clients of expm1.

    1 + expm1(x) -> exp(x)
    -1 - expm1(x) -> -exp(x)
    """
    [x] = node.inputs
    exp_x = None
    replacements = {}
    for client, _ in fgraph.clients[node.out]:
        if client.op not in (add, sub):
            continue
        match unit_offset(client.out):
            case _, sign, offset if sign == offset:
                if exp_x is None:
                    exp_x = exp(x)
                result = exp_x if sign == 1 else -exp_x
                replacements[client.out] = broadcast_like_elemwise(
                    result, client, fgraph=fgraph, stack_trace=True
                )
    return replacements or None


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
            if not with_abs and inner.type.kind == "c":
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
    if inp.type.kind == "c":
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


@register_specialize
@node_rewriter([mul, true_div])
def local_mul_exp_to_exp_add(fgraph, node):
    """Combine exponentials across a product or quotient.

    For example, ``a * exp(x) / (exp(y) * z)`` becomes ``a * exp(x - y) / z``.
    """
    # Canonicalization flattens each side. Collect exponents separately so
    # only those from the denominator are subtracted.
    num, den = mul_div_factors(node)
    positive, negative = [], []
    new_num, new_den = [], []
    for factors, args, rest in ((num, positive, new_num), (den, negative, new_den)):
        for factor in factors:
            if factor.owner_op == exp and factor.owner.inputs[0].type.kind not in "ub":
                args.append(factor.owner.inputs[0])
            else:
                rest.append(factor)

    if len(positive) + len(negative) < 2:
        return None

    # If all exponentials are in the denominator, keep exp(sum) there.
    exponent = variadic_add(*(positive or negative))
    if positive and negative:
        exponent -= variadic_add(*negative)
    (new_num if positive else new_den).append(exp(exponent))

    # Keep unmatched factors on their original side and drop empty denominators.
    out = variadic_mul(*new_num)
    if new_den:
        out = out / variadic_mul(*new_den)
    return [broadcast_like_elemwise(out, node, fgraph=fgraph, stack_trace=True)]


@register_specialize
@node_rewriter([true_div, reciprocal])
def local_div_exp_to_mul_exp(fgraph, node):
    """Replace ``A / exp(B)`` with ``A * exp(-B)``.

    Also simplify ``reciprocal(exp(B))`` to ``exp(-B)``.

    Multiplication is generally cheaper than division and the resulting
    ``exp(-B)`` may fuse with other exponentials via
    ``local_mul_exp_to_exp_add``.
    """
    denom = node.inputs[-1]
    # A reciprocal may have widened the exponential to the division's dtype.
    match denom.owner_op_and_inputs:
        case Elemwise(ps.Cast()), inner if np.can_cast(inner.dtype, denom.dtype):
            denom = inner
    if denom.owner_op != exp:
        return None

    [exp_arg] = denom.owner.inputs
    if exp_arg.type.kind in "ub":
        return None

    new_out = exp(neg(cast(exp_arg, node.out.dtype)))
    if node.op == true_div:
        new_out = node.inputs[0] * new_out
    copy_stack_trace(node.out, new_out)
    return [new_out]


@register_stabilize
@node_rewriter([log1p])
def local_log1p_plusminus_exp(fgraph, node):
    """Stabilize log1p of an exponential or its negation.

    ``log1p(exp(x)) -> log1pexp(x)``
    ``log1p(-exp(x)) -> log1mexp(x)``
    """
    [value] = node.inputs
    match value.owner_op_and_inputs:
        case Elemwise(ps.Exp()), x:
            result = log1pexp(x)
        case Elemwise(ps.Neg()), arg if arg.owner_op == exp:
            result = log1mexp(arg.owner.inputs[0])
        case _:
            return None
    copy_stack_trace(node.out, result)
    return [result]


# log(-expm1(x)) -> log1mexp(x)
logmexpm1_to_log1mexp = PatternNodeRewriter(
    (log, (neg, (expm1, "x"))),
    (log1mexp, "x"),
    allow_multiple_clients=True,
    tracks=[expm1],
    get_nodes=get_clients_at_depth2,
    name="logmexpm1_to_log1mexp",
)
register_stabilize(logmexpm1_to_log1mexp)


# log(exp(a) - exp(b)) -> a + log1mexp(b - a)
# special care is taken for a == b == -inf, by wrapping -> switch(b == -inf, a, ...)
logdiffexp_to_log1mexpdiff = PatternNodeRewriter(
    (log, (sub, (exp, signed_real_var("x")), (exp, signed_real_var("y")))),
    (switch, (eq, "y", -np.inf), "x", (add, "x", (log1mexp, (sub, "y", "x")))),
    allow_multiple_clients=True,
    name="logdiffexp_to_log1mexpdiff",
)
register_stabilize(logdiffexp_to_log1mexpdiff)


@register_canonicalize
@register_specialize
@node_rewriter([log, log1p, exp, expm1])
def local_exp_log(fgraph, node):
    x = node.inputs[0]

    if not (x.owner and isinstance(x.owner.op, Elemwise)):
        return

    prev_op = x.owner.op.scalar_op
    node_op = node.op.scalar_op

    # Case for log(exp(x)) -> x
    if isinstance(prev_op, ps.Exp) and isinstance(node_op, ps.Log):
        new_out = x.owner.inputs[0]
        old_out = node.outputs[0]
        # Exp may have cast integer input to float
        if new_out.dtype != old_out.dtype:
            new_out = cast(new_out, old_out.dtype)
        return [new_out]

    # Case for log1p(expm1(x)) -> x
    if isinstance(prev_op, ps.Expm1) and isinstance(node_op, ps.Log1p):
        new_out = x.owner.inputs[0]
        old_out = node.outputs[0]
        # Expm1 may have cast integer input to float
        if new_out.dtype != old_out.dtype:
            new_out = cast(new_out, old_out.dtype)
        return [new_out]

    # Case for exp(softplus(x)) aka exp(log1pexp) -> 1 + exp(x)
    if isinstance(prev_op, ps_math.Softplus) and isinstance(node_op, ps.Exp):
        x = x.owner.inputs[0]
        old_out = node.outputs[0]
        one = np.asarray(1, dtype=old_out.dtype)
        return [add(one, exp(x))]

    # Case for expm1(softplus(x)) aka expm1(log1pexp) -> exp(x)
    if isinstance(prev_op, ps_math.Softplus) and isinstance(node_op, ps.Expm1):
        x = x.owner.inputs[0]
        return [exp(x)]


@register_specialize
@node_rewriter([exp, expm1, log1pexp, log1mexp])
def local_exp_log_nan_switch(fgraph, node):
    # Rewrites of the kind exp(log...(x)) that require a `nan` switch
    x = node.inputs[0]

    if not (x.owner and isinstance(x.owner.op, Elemwise)):
        return

    prev_op = x.owner.op.scalar_op
    node_op = node.op.scalar_op

    # Case for exp(log(x)) -> x
    if isinstance(prev_op, ps.Log) and isinstance(node_op, ps.Exp):
        x = x.owner.inputs[0]
        old_out = node.outputs[0]
        new_out = switch(ge(x, 0), x, np.asarray(np.nan, old_out.dtype))
        return [new_out]

    # Case for exp(log1p(x)) -> x + 1
    if isinstance(prev_op, ps.Log1p) and isinstance(node_op, ps.Exp):
        x = x.owner.inputs[0]
        old_out = node.outputs[0]
        one = np.asarray(1, dtype=old_out.dtype)
        new_out = switch(ge(x, -1), add(one, x), np.asarray(np.nan, old_out.dtype))
        return [new_out]

    # Case for expm1(log(x)) -> x - 1
    if isinstance(prev_op, ps.Log) and isinstance(node_op, ps.Expm1):
        x = x.owner.inputs[0]
        old_out = node.outputs[0]
        one = np.asarray(1, dtype=old_out.dtype)
        new_out = switch(ge(x, 0), sub(x, one), np.asarray(np.nan, old_out.dtype))
        return [new_out]

    # Case for expm1(log1p(x)) -> x
    if isinstance(prev_op, ps.Log1p) and isinstance(node_op, ps.Expm1):
        x = x.owner.inputs[0]
        old_out = node.outputs[0]
        new_out = switch(ge(x, -1), x, np.asarray(np.nan, old_out.dtype))
        return [new_out]

    # Case for exp(log1mexp(x)) -> 1 - exp(x)
    if isinstance(prev_op, ps_math.Log1mexp) and isinstance(node_op, ps.Exp):
        x = x.owner.inputs[0]
        old_out = node.outputs[0]
        one = np.asarray(1, dtype=old_out.dtype)
        new_out = switch(le(x, 0), sub(one, exp(x)), np.asarray(np.nan, old_out.dtype))
        return [new_out]

    # Case for expm1(log1mexp(x)) -> -exp(x)
    if isinstance(prev_op, ps_math.Log1mexp) and isinstance(node_op, ps.Expm1):
        x = x.owner.inputs[0]
        old_out = node.outputs[0]
        new_out = switch(le(x, 0), neg(exp(x)), np.asarray(np.nan, old_out.dtype))
        return [new_out]

    # Case for log1pexp(log(x)) -> log1p(x)   (log1pexp aka softplus)
    if isinstance(prev_op, ps.Log) and isinstance(node_op, ps_math.Softplus):
        x = x.owner.inputs[0]
        old_out = node.outputs[0]
        new_out = switch(ge(x, 0), log1p(x), np.asarray(np.nan, old_out.dtype))
        return [new_out]

    # Case for log1mexp(log(x)) -> log1p(-x)
    if isinstance(prev_op, ps.Log) and isinstance(node_op, ps_math.Log1mexp):
        x = x.owner.inputs[0]
        old_out = node.outputs[0]
        new_out = switch(ge(x, 0), log1p(-x), np.asarray(np.nan, old_out.dtype))
        return [new_out]

    # Case for log1mexp(log1mexp(x)) -> x
    if isinstance(prev_op, ps_math.Log1mexp) and isinstance(node_op, ps_math.Log1mexp):
        x = x.owner.inputs[0]
        old_out = node.outputs[0]
        new_out = switch(le(x, 0), x, np.asarray(np.nan, old_out.dtype))
        return [new_out]


@register_stabilize
@node_rewriter([log1mexp, exp, expm1])
def local_exp_neg_softplus(fgraph, node):
    """Simplify exponentials and log complements of negative softplus.

    exp(-softplus(x)) -> sigmoid(-x)
    expm1(-softplus(x)) -> -sigmoid(x)
    log1mexp(-softplus(x)) -> -softplus(-x)
    """
    [value] = node.inputs
    if value.owner_op != neg:
        return None
    [positive] = value.owner.inputs
    if positive.owner_op != softplus:
        return None

    [x] = positive.owner.inputs
    x = cast(x, node.out.dtype)
    if node.op == log1mexp:
        result = -softplus(-x)
        result.tag.values_eq_approx = values_eq_approx_remove_inf
    elif node.op == exp:
        result = sigmoid(-x)
    else:
        result = -sigmoid(x)
    copy_stack_trace(node.out, result)
    return [result]


@register_stabilize
@register_specialize
@node_rewriter([switch])
def local_nan_safe_useless_switch(fgraph, node):
    """Drop a guard when the live branch already returns NaN outside its domain.

    switch(~isnan(x), exp(x), nan) -> exp(x)
    switch(~isnan(x), log(x), nan) -> log(x)
    switch(x >= 0, log(x), nan) -> log(x)
    switch(x >= -1, log1p(x), nan) -> log1p(x)
    switch(c, softmax(switch(c, x, nan)), nan) -> softmax(switch(c, x, nan))
    """
    condition, live_branch, nan = node.inputs
    if live_branch.type != node.out.type or live_branch.type.kind != "f":
        return None
    if not (isinstance(nan, TensorConstant) and nan.is_single_nan):
        return None

    checked = None
    if condition.owner_op == invert:
        [mask] = condition.owner.inputs
        if mask.owner_op == isnan_:
            [checked] = mask.owner.inputs
            if checked.type.kind == "c":
                return None

    inner = live_branch
    while inner is not checked:
        match inner.owner_op_and_inputs:
            case Elemwise(ps.Switch()), guard, value, TensorConstant(
                is_single_nan=True
            ):
                if guard is condition:
                    break
                # Sinking may have moved the same guard past f. Compare the live branches.
                if checked is None or checked.owner_op != switch:
                    return None
                other_guard, checked, fallback = checked.owner.inputs
                if not (
                    guard is other_guard
                    and isinstance(fallback, TensorConstant)
                    and fallback.is_single_nan
                ):
                    return None
                inner = value
            case Softmax() | LogSoftmax(), arg:
                # A NaN propagates to the entire slice, including its original position.
                inner = arg
            case Elemwise(ps.Log() | ps.Log1p()), arg if arg.type.kind == "f":
                # Logarithms also return NaN below their domain.
                cutoff = 0 if inner.owner_op == log else -1
                match inclusive_scalar_bound(condition):
                    case x, threshold, True if x is arg and threshold <= cutoff:
                        break
                inner = arg
            case Elemwise(
                ps.UnaryScalarOp(preserves_isnan=True) | ps.Neg() | ps_math.Log1mexp()
            ), arg if arg.type.kind == "f":
                inner = arg
            case _:
                return None

    copy_stack_trace(node.out, live_branch)
    return [live_branch]
