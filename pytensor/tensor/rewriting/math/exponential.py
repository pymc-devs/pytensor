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
    get_underlying_scalar_constant_value,
    switch,
)
from pytensor.tensor.elemwise import Elemwise
from pytensor.tensor.exceptions import NotScalarConstantError
from pytensor.tensor.math import (
    Prod,
    add,
    eq,
    exp,
    expm1,
    ge,
    le,
    log,
    log1mexp,
    log1p,
    log1pexp,
    mul,
    neg,
    reciprocal,
    sign,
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
    isclose,
    mul_div_factors,
    scalarconsts_rest,
    signed_real_var,
)
from pytensor.tensor.subtensor import _is_provably_positive


@register_stabilize
@register_specialize
@register_canonicalize
@node_rewriter([add, sub])
def local_expm1(fgraph, node):
    """Detect ``exp(a) - 1`` or ``-1 + exp(a)`` and convert them to ``expm1(a)``."""
    if len(node.inputs) != 2:
        # TODO: handle more than two inputs in add
        return None

    if isinstance(node.op.scalar_op, ps.Sub):
        exp_x, other_inp = node.inputs
        if not (
            exp_x.owner
            and isinstance(exp_x.owner.op, Elemwise)
            and isinstance(exp_x.owner.op.scalar_op, ps.Exp)
            and get_underlying_scalar_constant_value(
                other_inp, raise_not_constant=False
            )
            == 1
        ):
            return None
    else:
        # Try both orders
        other_inp, exp_x = node.inputs
        for i in range(2):
            if i == 1:
                other_inp, exp_x = exp_x, other_inp
            if (
                exp_x.owner
                and isinstance(exp_x.owner.op, Elemwise)
                and isinstance(exp_x.owner.op.scalar_op, ps.Exp)
                and get_underlying_scalar_constant_value(
                    other_inp, raise_not_constant=False
                )
                == -1
            ):
                break
        else:  # no break
            return None

    [x] = exp_x.owner.inputs
    new_out = expm1(x)
    return [broadcast_like_elemwise(new_out, node, fgraph=fgraph, stack_trace=True)]


@register_stabilize
@register_specialize
@node_rewriter([log])
def local_log1p(fgraph, node):
    # log(1+x) -> log1p(x)
    # log(1-x) -> log1p(-x)
    (log_arg,) = node.inputs
    if log_arg.owner and log_arg.owner.op == add:
        scalars, _scalar_inputs, nonconsts = scalarconsts_rest(
            log_arg.owner.inputs, only_process_constants=True
        )
        # scalar_inputs are potentially dimshuffled and second'd scalars
        if scalars and isclose(np.sum(scalars), 1):
            if nonconsts:
                new_out = log1p(variadic_add(*nonconsts))
                return [
                    broadcast_like_elemwise(
                        new_out, node, fgraph=fgraph, stack_trace=True
                    )
                ]

    elif log_arg.owner and log_arg.owner.op == sub:
        one, other = log_arg.owner.inputs
        try:
            one = get_underlying_scalar_constant_value(one, only_process_constants=True)
        except NotScalarConstantError:
            return

        if one != 1:
            return

        new_out = log1p(neg(other))
        return [broadcast_like_elemwise(new_out, node, fgraph=fgraph, stack_trace=True)]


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
    (log1p_arg,) = node.inputs
    if log1p_arg.owner_op == exp:
        return [log1pexp(log1p_arg.owner.inputs[0])]
    if log1p_arg.owner_op == neg:
        (exp_out,) = log1p_arg.owner.inputs
        if exp_out.owner_op == exp:
            return [log1mexp(exp_out.owner.inputs[0])]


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
