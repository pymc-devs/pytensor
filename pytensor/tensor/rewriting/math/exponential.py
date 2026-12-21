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
from pytensor.tensor.type import (
    values_eq_approx_remove_inf,
    values_eq_approx_remove_inf_nan,
)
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
    Combine only when at least one original exponential disappears.
    """
    # Canonicalization flattens each side. Collect exponents separately so
    # only those from the denominator are subtracted.
    num, den = mul_div_factors(node)
    positive, negative = [], []
    new_num, new_den = [], []
    for factors, args, rest in ((num, positive, new_num), (den, negative, new_den)):
        for factor in factors:
            if factor.owner_op == exp and factor.owner.inputs[0].type.kind not in "ub":
                args.append(factor)
            else:
                rest.append(factor)

    if len(positive) + len(negative) < 2:
        return None

    # A quotient can also remove unshared products on either side.
    removed_nodes = {node}
    if node.op == true_div:
        removed_nodes.update(
            side.owner
            for side in node.inputs
            if side.owner_op == mul and len(fgraph.clients[side]) == 1
        )

    # Repeated uses in the same product disappear together.
    if not any(
        all(client in removed_nodes for client, _ in fgraph.clients[factor])
        for factor in positive + negative
    ):
        return None

    # If all exponentials are in the denominator, keep exp(sum) there.
    exponent = variadic_add(*(f.owner.inputs[0] for f in positive or negative))
    if positive and negative:
        exponent -= variadic_add(*(f.owner.inputs[0] for f in negative))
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
    Keep the division if another client needs the original exponential.

    Multiplication is generally cheaper than division and the resulting
    ``exp(-B)`` may fuse with other exponentials via
    ``local_mul_exp_to_exp_add``.
    """
    denom = node.inputs[-1]
    # A reciprocal may have widened the exponential to the division's dtype.
    match denom.owner_op_and_inputs:
        case Elemwise(ps.Cast()), inner if np.can_cast(inner.dtype, denom.dtype):
            if len(fgraph.clients[denom]) > 1:
                return None
            denom = inner
    if not (denom.owner_op == exp and len(fgraph.clients[denom]) == 1):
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
@node_rewriter([true_div])
def local_exp_expm1_ratio(fgraph, node):
    """Avoid inf / inf in the gradient of log(expm1(x)).

    exp(x) / expm1(x) -> -1 / expm1(-x)
    g * exp(x) / expm1(x) -> -g / expm1(-x)
    """
    _, denominator = node.inputs
    if not (denominator.owner_op == expm1 and node.out.type.kind == "f"):
        return None

    [x] = denominator.owner.inputs
    factors, _ = mul_div_factors(node)
    for i, factor in enumerate(factors):
        if factor.owner_op == exp and factor.owner.inputs[0] is x:
            # Canonicalization folds the incoming gradient into the numerator.
            dtype = node.out.dtype
            rest = [cast(f, dtype) for j, f in enumerate(factors) if j != i]
            scale = variadic_mul(*rest) if rest else constant(1, dtype=dtype)
            result = -scale / expm1(-cast(x, dtype))
            result.tag.values_eq_approx = values_eq_approx_remove_inf_nan
            copy_stack_trace(node.out, result)
            return [result]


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


@register_specialize
@node_rewriter([log])
def local_log_expm1(fgraph, node):
    """Avoid overflow in log(expm1(x)) -> x + log1mexp(-x).

    Wait until specialization so stabilization can cancel expm1 with
    log1p or softplus, even when other rewrites expose them.
    """
    [value] = node.inputs
    match value.owner_op_and_inputs:
        case Elemwise(ps.Expm1()), x if value.type.kind == "f":
            x = cast(x, value.dtype)
            result = x + log1mexp(-x)
            result.tag.values_eq_approx = values_eq_approx_remove_inf
            copy_stack_trace(node.out, result)
            return [result]


def exp_product(value):
    """Return x and c for either order of the factors in c * exp(x)."""
    match value.owner_op_and_inputs:
        case Elemwise(ps.Mul()), left, right:
            if left.owner_op == exp:
                return left.owner.inputs[0], right
            if right.owner_op == exp:
                return right.owner.inputs[0], left
    return None


@register_canonicalize
@register_stabilize
@register_specialize
@node_rewriter([log, log1p, exp, expm1])
def local_exp_log(fgraph, node):
    """Simplify exp and log compositions that need no new domain guard.

    log(exp(x)) -> x
    log(c * exp(x)) -> log(c) + x
    log(exp(x) / c) -> x - log(c)
    log(c / exp(x)) -> log(c) - x
    log(c * exp(x) / d) -> x + log(c / d)
    log1p(expm1(x)) -> x
    exp(softplus(x)) -> 1 + exp(x)
    expm1(softplus(x)) -> exp(x)
    """
    [value] = node.inputs
    inner_op = value.owner_op
    # Complex logarithms return the principal branch.
    if not (isinstance(inner_op, Elemwise) and value.type.kind != "c"):
        return None

    dtype = node.out.dtype
    match node.op.scalar_op, inner_op.scalar_op:
        case (ps.Log(), ps.Exp()) | (ps.Log1p(), ps.Expm1()):
            # log(exp(x)) -> x and log1p(expm1(x)) -> x
            [x] = value.owner.inputs
            result = cast(x, dtype)
        case ps.Log(), ps.Mul() if factors := exp_product(value):
            x, c = factors
            result = log(cast(c, dtype)) + cast(x, dtype)
        case ps.Log(), ps.TrueDiv():
            num, den = value.owner.inputs
            if num.owner_op == exp:
                result = cast(num.owner.inputs[0], dtype) - log(cast(den, dtype))
            elif den.owner_op == exp:
                result = log(cast(num, dtype)) - cast(den.owner.inputs[0], dtype)
            elif factors := exp_product(num):
                # Keep the quotient together since c and den can both be negative.
                x, c = factors
                result = cast(x, dtype) + log(cast(c, dtype) / cast(den, dtype))
            else:
                return None
        case ps.Exp(), ps_math.Softplus():
            # exp(softplus(x)) -> 1 + exp(x)
            [x] = value.owner.inputs
            result = add(np.asarray(1, dtype=dtype), exp(x))
        case ps.Expm1(), ps_math.Softplus():
            # expm1(softplus(x)) -> exp(x)
            [x] = value.owner.inputs
            result = exp(x)
        case _:
            return None
    copy_stack_trace(node.out, result)
    return [result]


@register_stabilize
@register_specialize
@node_rewriter([exp, expm1, log1pexp, log1mexp])
def local_exp_log_nan_switch(fgraph, node):
    """Simplify exp and log compositions while preserving their real domains.

    exp(log(x)) -> switch(x >= 0, x, nan)
    exp(log1p(-p)) -> switch(1 - p >= 0, 1 - p, nan)
    log1mexp(log1p(-p)) -> switch(p <= 1, log(p), nan)
    log1mexp(log1mexp(x)) -> switch(x <= 0, x, nan)
    """
    [value] = node.inputs
    inner_op = value.owner_op
    if not (isinstance(inner_op, Elemwise) and value.type.kind != "c"):
        return None

    dtype = node.out.dtype
    zero = np.asarray(0, dtype=dtype)
    one = np.asarray(1, dtype=dtype)
    match node.op.scalar_op, inner_op.scalar_op:
        case ps.Exp(), ps.Log():
            # exp(log(x)) -> x
            [x] = value.owner.inputs
            result = cast(x, dtype)
            valid = ge(result, zero)
        case ps.Exp(), ps.Log1p():
            # Keep the guard attached to the result so expm1 can stabilize both.
            [x] = value.owner.inputs
            if x.owner_op == neg and x.type.kind == "f":
                result = sub(one, cast(x.owner.inputs[0], dtype))
            else:
                result = add(one, cast(x, dtype))
            valid = ge(result, zero)
        case ps.Expm1(), ps.Log():
            # expm1(log(x)) -> x - 1
            [x] = value.owner.inputs
            valid, result = ge(x, 0), sub(cast(x, dtype), one)
        case ps.Expm1(), ps.Log1p():
            # expm1(log1p(x)) -> x
            [x] = value.owner.inputs
            valid = ge(x, -1)
            result = cast(x, dtype)
        case ps.Exp(), ps_math.Log1mexp():
            # exp(log1mexp(x)) -> -expm1(x)
            [x] = value.owner.inputs
            valid, result = le(x, 0), neg(expm1(cast(x, dtype)))
        case ps.Expm1(), ps_math.Log1mexp():
            # expm1(log1mexp(x)) -> -exp(x)
            [x] = value.owner.inputs
            valid, result = le(x, 0), neg(exp(cast(x, dtype)))
        case ps_math.Softplus(), ps.Log():
            # softplus(log(x)) -> log1p(x)
            [x] = value.owner.inputs
            valid, result = ge(x, 0), log1p(cast(x, dtype))
        case ps_math.Log1mexp(), ps.Log():
            # Cast before negating so unsigned and minimum signed inputs work.
            [x] = value.owner.inputs
            valid, result = ge(x, 0), log1p(-cast(x, dtype))
        case ps_math.Log1mexp(), ps.Log1p():
            # The logarithm checks one end of the domain, the guard the other.
            [x] = value.owner.inputs
            valid = ge(x, -1)
            if x.owner_op == neg and x.type.kind == "f":
                result = log(cast(x.owner.inputs[0], dtype))
            else:
                result = log(-cast(x, dtype))
        case ps_math.Log1mexp(), ps_math.Log1mexp():
            # log1mexp(log1mexp(x)) -> x
            [x] = value.owner.inputs
            result = cast(x, dtype)
            valid = le(result, zero)
        case _:
            return None

    guarded = switch(valid, result, np.asarray(np.nan, dtype=dtype))
    copy_stack_trace(node.out, guarded)
    return [guarded]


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
    if not (isinstance(nan, TensorConstant) and nan.is_nan):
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
            case Elemwise(ps.Switch()), guard, value, TensorConstant(is_nan=True):
                if guard is condition:
                    break
                # Sinking may have moved the same guard past f. Compare the live branches.
                if checked is None or checked.owner_op != switch:
                    return None
                other_guard, checked, fallback = checked.owner.inputs
                if not (
                    guard is other_guard
                    and isinstance(fallback, TensorConstant)
                    and fallback.is_nan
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
