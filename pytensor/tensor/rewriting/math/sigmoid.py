"""Sigmoid rewrites.

Let p = sigmoid(x) and q = sigmoid(-x)

===================================  ====================================================  ===================================
Rewrite                              What it does                                          Phases
===================================  ====================================================  ===================================
local_sigmoid                        c * exp(x) / (d * (1 + exp(x))) -> c * p / d          Stabilize, specialize
local_sigmoid                        c / (d * (1 + exp(x))) -> c * q / d                   Stabilize, specialize
local_sigmoid_from_reciprocal        reciprocal(1 + exp(x)) -> q                           Stabilize, specialize
local_1msigmoid                      1 - p -> q                                            Canonicalize, stabilize, specialize
local_1msigmoid_add                  1 + (-p) -> q                                         Canonicalize, stabilize, specialize
local_sigmoid_bounds                 p > 0 -> x > -inf and p < 1 -> x < inf                Stabilize
local_sigmoid_logit                  sigmoid(logit(x)) -> x                                Canonicalize, stabilize
local_log_sigmoid_to_softplus        log(p) -> -softplus(-x)                               Stabilize, specialize
local_log1p_neg_sigmoid_to_softplus  log1p(-p) -> -softplus(x)                             Stabilize, specialize
local_exp_sigmoid                    c * exp(x) * q -> c * p and c * exp(-x) * p -> c * q  Canonicalize, stabilize, specialize
local_sigmoid_ratio                  p / q -> exp(x)                                       Stabilize, specialize
local_neg_sigmoid_ratio              q / p -> exp(-x)                                      Stabilize, specialize
===================================  ====================================================  ===================================

The factors c and d are optional. A quotient with a unit numerator and a
single denominator factor reduces directly to q.

The multiplication canonizer keeps Neg outside floating-point products
and quotients. For example, ``sigmoid(x * c)`` and ``sigmoid((-x) * c)``
become ``sigmoid(z)`` and ``sigmoid(-z)`` with ``z = x * c``. The ratio
and exponential rewrites can then match the same z on both sides.

The gradient of the log complement has the same sigmoid factor in the
numerator and denominator once the complement is rewritten. Canonicalizing
both spellings lets :obj:`local_mul_canonizer` cancel that factor before it
underflows.

For the same reason, :obj:`local_exp_sigmoid` runs in canonicalize.
``exp(x) * q / p`` becomes ``p / p`` and then ``1`` before ``p`` can underflow.

Stabilization can turn a sigmoid ratio inside a logarithm into an
exponential. In the same phase, :obj:`local_exp_log` can cancel the resulting
``log(exp(x))``, exposing an argument, a sigmoid, or a denominator to the
enclosing rewrite. For example,
``log(sigmoid(t) / sigmoid(-t)) -> log(exp(t)) -> t`` can expose
``t = 1 + exp(x)`` inside a reciprocal.
"""

import numpy as np

from pytensor.graph.rewriting.basic import PatternNodeRewriter, node_rewriter
from pytensor.tensor.basic import constant
from pytensor.tensor.math import (
    add,
    eq,
    exp,
    ge,
    gt,
    isnan,
    le,
    log,
    log1p,
    lt,
    mul,
    neg,
    reciprocal,
    sigmoid,
    softplus,
    sub,
    true_div,
    variadic_mul,
)
from pytensor.tensor.rewriting.basic import (
    broadcast_like_elemwise,
    register_canonicalize,
    register_specialize,
    register_stabilize,
)
from pytensor.tensor.rewriting.math.basic import (
    constant_bound,
    get_clients_at_depth1,
    get_clients_at_depth2,
    mul_div_factors,
    real_var,
    signed_real_var,
)
from pytensor.tensor.type import values_eq_approx_remove_inf
from pytensor.tensor.variable import TensorConstant


def is_1pexp(var):
    """Return the argument of an exponential added to an exact one."""
    if var.owner_op != add or var.owner.nin != 2:
        return None
    one, exponential = var.owner.inputs
    if one.owner_op == exp:
        one, exponential = exponential, one
    if (
        isinstance(one, TensorConstant)
        and one.unique_value == 1
        and exponential.owner_op == exp
    ):
        return exponential.owner.inputs[0]


@register_stabilize
@register_specialize
@node_rewriter([true_div])
def local_sigmoid(fgraph, node):
    """Stabilize division by ``1 + exp(x)`` with a sigmoid.

    Pair each denominator factor with at most one numerator exponential.

    ``c * exp(x) / (d * (1 + exp(x))) -> c * sigmoid(x) / d``
    ``c / (d * (1 + exp(x))) -> c * sigmoid(-x) / d``

    A negated exponential in the numerator contributes a negated sigmoid.
    """
    numerator, denominator = node.inputs
    if denominator.owner_op not in (add, mul):
        return None

    num, den = mul_div_factors(node)
    num = list(num)  # Replace matched factors without modifying the original Mul.

    # Index every occurrence so repeated exponentials can be paired one at a
    # time without losing their signs or scanning the numerator again.
    exponentials = {}
    for i, factor in enumerate(num):
        negative = factor.owner_op == neg
        if negative:
            (factor,) = factor.owner.inputs
        if factor.owner_op == exp:
            (arg,) = factor.owner.inputs
            exponentials.setdefault(arg, []).append((i, negative))

    # Each 1 + exp(x) consumes a matching exp(x) if available. Otherwise,
    # use the reciprocal identity 1 / (1 + exp(x)) = sigmoid(-x).
    remaining = []
    reciprocals = []
    for factor in den:
        arg = is_1pexp(factor)
        if arg is None or arg.type.kind == "c":
            remaining.append(factor)
        elif indices := exponentials.get(arg):
            i, negative = indices.pop()
            p = sigmoid(arg)
            num[i] = -p if negative else p
        elif arg.type.kind in "fi":
            reciprocals.append(sigmoid(-arg))
        else:
            remaining.append(factor)

    if len(remaining) == len(den):
        return None

    # Rebuild with the unmatched denominator factors. Drop the leading one
    # so a simple reciprocal reduces directly to a sigmoid.
    if isinstance(numerator, TensorConstant) and numerator.unique_value == 1:
        num.clear()
    out = variadic_mul(*reciprocals, *num)
    if remaining:
        out = out / variadic_mul(*remaining)
    return [broadcast_like_elemwise(out, node, fgraph=fgraph, stack_trace=True)]


# reciprocal(1 + exp(x)) -> sigmoid(-x)
local_sigmoid_from_reciprocal = PatternNodeRewriter(
    (reciprocal, (add, 1, (exp, signed_real_var("x")))),
    (sigmoid, (neg, "x")),
    allow_multiple_clients=True,
    name="local_sigmoid_from_reciprocal",
)
register_stabilize(local_sigmoid_from_reciprocal)
register_specialize(local_sigmoid_from_reciprocal)

# 1 - sigmoid(x) -> sigmoid(-x)
local_1msigmoid = PatternNodeRewriter(
    (sub, 1, (sigmoid, signed_real_var("x"))),
    (sigmoid, (neg, "x")),
    allow_multiple_clients=True,
    tracks=[sigmoid],
    get_nodes=get_clients_at_depth1,
    name="local_1msigmoid",
)
register_canonicalize(local_1msigmoid)
register_stabilize(local_1msigmoid)
register_specialize(local_1msigmoid)

# 1 + (-sigmoid(x)) -> sigmoid(-x)
local_1msigmoid_add = PatternNodeRewriter(
    (add, 1, (neg, (sigmoid, signed_real_var("x")))),
    (sigmoid, (neg, "x")),
    allow_multiple_clients=True,
    tracks=[sigmoid],
    get_nodes=get_clients_at_depth2,
    name="local_1msigmoid_add",
)
register_canonicalize(local_1msigmoid_add)
register_stabilize(local_1msigmoid_add)
register_specialize(local_1msigmoid_add)


@register_stabilize
@node_rewriter([sigmoid])
def local_sigmoid_bounds(fgraph, node):
    """Compare the logit directly before sigmoid rounds to zero or one.

    sigmoid(x) <= 1 -> ~isnan(x)
    sigmoid(x) > 1 -> False
    sigmoid(x) > 0 -> x > -inf
    sigmoid(x) >= 1 -> x == inf
    """
    [x] = node.inputs
    if x.type.kind == "c":
        return None

    replacements = {}
    for client, _ in fgraph.clients[node.out]:
        if client.op not in (le, ge, lt, gt):
            continue
        bound = constant_bound(client.out)
        if bound is None:
            continue
        _, threshold, compare, _ = bound
        if threshold == 0 and compare in (ge, lt):
            # Only NaN fails p >= 0, and p < 0 is always false.
            result = ~isnan(x) if compare == ge else np.array(False)
        elif threshold == 1 and compare in (le, gt):
            # Only NaN fails p <= 1, and p > 1 is always false.
            result = ~isnan(x) if compare == le else np.array(False)
        elif x.type.kind != "f":
            # The remaining comparisons need infinite bounds.
            continue
        elif threshold == 0:
            # p > 0 or p <= 0. Only -inf maps to zero.
            compare = eq if compare == le else gt
            result = compare(x, constant(-np.inf, dtype=x.dtype))
        elif threshold == 1:
            # p < 1 or p >= 1. Only +inf maps to one.
            compare = eq if compare == ge else lt
            result = compare(x, constant(np.inf, dtype=x.dtype))
        else:
            continue
        replacements[client.out] = broadcast_like_elemwise(
            result, client, fgraph=fgraph, stack_trace=True
        )
    return replacements or None


# sigmoid(logit(x)) -> x
local_sigmoid_logit = PatternNodeRewriter(
    (sigmoid, (log, (true_div, "x", (sub, 1, "x")))),
    "x",
    allow_multiple_clients=True,
    name="local_sigmoid_logit",
)
register_canonicalize(local_sigmoid_logit)
register_stabilize(local_sigmoid_logit)

# log(sigmoid(x)) -> -softplus(-x)
local_log_sigmoid_to_softplus = PatternNodeRewriter(
    (log, (sigmoid, signed_real_var("x"))),
    (neg, (softplus, (neg, "x"))),
    allow_multiple_clients=True,
    values_eq_approx=values_eq_approx_remove_inf,
    tracks=[sigmoid],
    get_nodes=get_clients_at_depth1,
    name="local_log_sigmoid_to_softplus",
)
register_stabilize(local_log_sigmoid_to_softplus)
register_specialize(local_log_sigmoid_to_softplus)

# log1p(-sigmoid(x)) -> -softplus(x)
local_log1p_neg_sigmoid_to_softplus = PatternNodeRewriter(
    (log1p, (neg, (sigmoid, real_var("x")))),
    (neg, (softplus, "x")),
    allow_multiple_clients=True,
    values_eq_approx=values_eq_approx_remove_inf,
    tracks=[sigmoid],
    get_nodes=get_clients_at_depth2,
    name="local_log1p_neg_sigmoid_to_softplus",
)
register_stabilize(local_log1p_neg_sigmoid_to_softplus)
register_specialize(local_log1p_neg_sigmoid_to_softplus)


@register_canonicalize
@register_stabilize
@register_specialize
@node_rewriter([mul])
def local_exp_sigmoid(fgraph, node):
    """Replace one exponential and complementary sigmoid in a flat product.

    ``exp(x) * sigmoid(-x) -> sigmoid(x)``
    ``exp(-x) * sigmoid(x) -> sigmoid(-x)``

    A Neg on either factor negates the result. A Neg on both cancels.

    See :obj:`local_mul_canonizer` for factor cancellation.
    """
    # Scan for exponentials and sigmoids, remembering any sign on each factor.
    seen = {}
    for i, factor in enumerate(node.inputs):
        op = factor.owner_op
        negative_factor = op == neg
        if negative_factor:
            factor = factor.owner.inputs[0]
            op = factor.owner_op
        if op == exp:
            other_op = sigmoid
        elif op == sigmoid:
            other_op = exp
        else:
            continue

        # A pair uses the same base argument with opposite signs.
        (arg,) = factor.owner.inputs
        if arg.type.kind not in "fi":
            continue
        negative_arg = arg.owner_op == neg
        base = arg.owner.inputs[0] if negative_arg else arg
        match = seen.get((other_op, base, not negative_arg))
        if match is None:
            seen[op, base, negative_arg] = i, negative_factor, arg
            continue

        # Use the exponential's argument and combine the signs of both factors.
        j, other_negative_factor, other_arg = match
        replacement = sigmoid(arg if op == exp else other_arg)
        if negative_factor != other_negative_factor:
            replacement = -replacement
        # Replace the pair while keeping the other factors in order.
        factors = list(node.inputs)
        factors[j] = replacement
        del factors[i]
        out = variadic_mul(*factors)
        return [broadcast_like_elemwise(out, node, fgraph=fgraph, stack_trace=True)]


# sigmoid(x) / sigmoid(-x) -> exp(x)
local_sigmoid_ratio = PatternNodeRewriter(
    (true_div, (sigmoid, "x"), (sigmoid, (neg, signed_real_var("x")))),
    (exp, "x"),
    allow_multiple_clients=True,
    tracks=[sigmoid],
    get_nodes=get_clients_at_depth1,
    name="local_sigmoid_ratio",
)
register_stabilize(local_sigmoid_ratio)
register_specialize(local_sigmoid_ratio)

# sigmoid(-x) / sigmoid(x) -> exp(-x)
local_neg_sigmoid_ratio = PatternNodeRewriter(
    (true_div, (sigmoid, (neg, signed_real_var("x"))), (sigmoid, "x")),
    (exp, (neg, "x")),
    allow_multiple_clients=True,
    tracks=[sigmoid],
    get_nodes=get_clients_at_depth1,
    name="local_neg_sigmoid_ratio",
)
register_stabilize(local_neg_sigmoid_ratio)
register_specialize(local_neg_sigmoid_ratio)
