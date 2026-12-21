import numpy as np

from pytensor.graph.rewriting.basic import (
    PatternNodeRewriter,
    copy_stack_trace,
    node_rewriter,
)
from pytensor.graph.rewriting.unify import OpPattern
from pytensor.tensor.basic import switch
from pytensor.tensor.elemwise import DimShuffle
from pytensor.tensor.math import Sum, add, exp, ge, isfinite, le, log, sub, true_div
from pytensor.tensor.rewriting.basic import broadcast_like_elemwise, register_stabilize
from pytensor.tensor.rewriting.math.basic import inclusive_scalar_bound
from pytensor.tensor.special import (
    LogSoftmax,
    LogSumExp,
    Softmax,
    log_softmax,
    logaddexp,
    logsumexp,
)
from pytensor.tensor.subtensor import (
    AdvancedSubtensor,
    Subtensor,
)
from pytensor.tensor.type import values_eq_approx_remove_inf
from pytensor.tensor.utils import normalize_reduce_axis
from pytensor.tensor.variable import TensorConstant


subtensor_ops = (
    Subtensor,
    AdvancedSubtensor,
)


@register_stabilize
@node_rewriter([log])
def local_logsoftmax(fgraph, node):
    """
    Detect Log(Softmax(x)) and replace it with LogSoftmax(x)

    This also lifts Subtensor or Dimshuffle operations that could be in between log and softmax

    Note: only forward pass is affected
    """

    def find_softmax_under_lifteable_ops(inp_node, ops_to_lift):
        if inp_node is None:
            return

        if isinstance(inp_node.op, Softmax):
            return inp_node

        if isinstance(inp_node.op, subtensor_ops):
            ops_to_lift.append((inp_node.op, inp_node.inputs[1:]))
            return find_softmax_under_lifteable_ops(
                inp_node.inputs[0].owner, ops_to_lift
            )

        if isinstance(inp_node.op, DimShuffle):
            ops_to_lift.append((inp_node.op, ()))
            return find_softmax_under_lifteable_ops(
                inp_node.inputs[0].owner, ops_to_lift
            )

    ops_to_lift = []
    softmax_node = find_softmax_under_lifteable_ops(node.inputs[0].owner, ops_to_lift)

    if softmax_node is None:
        return

    ret = log_softmax(softmax_node.inputs[0], axis=softmax_node.op.axis)
    ret.tag.values_eq_approx = values_eq_approx_remove_inf

    # Lift ops that used to be between log and softmax
    for op_to_lift, parameters in reversed(ops_to_lift):
        ret = op_to_lift(ret, *parameters)

    copy_stack_trace(node.outputs, ret)
    return [ret]


# Exp(LogSoftmax(x)) -> Softmax(x)
local_exp_log_softmax = PatternNodeRewriter(
    (exp, (OpPattern(LogSoftmax, axis="axis"), "x")),
    (OpPattern(Softmax, axis="axis"), "x"),
    name="local_exp_log_softmax",
)
register_stabilize(local_exp_log_softmax)


def nan_guarded_value(value):
    """Return the live input only if the guard neither promotes nor expands it."""
    if value.owner_op == switch:
        _, live, fallback = value.owner.inputs
        if (
            live.dtype == value.dtype
            and live.broadcastable == value.broadcastable
            and isinstance(fallback, TensorConstant)
            and fallback.is_single_nan
        ):
            return live
    return None


@register_stabilize
@node_rewriter([LogSumExp])
def local_log_softmax_from_logsumexp(fgraph, node):
    """Recognize log-softmax even after a NaN guard moves past subtraction.

    x - logsumexp(x) -> log_softmax(x)
    x - logsumexp(switch(c, x, nan)) -> log_softmax(switch(c, x, nan))

    The reduction must keep its dimensions and use the same axes as log-softmax.
    """
    # LogSoftmax would repeat the reduction if another client still needs it.
    clients = fgraph.clients[node.out]
    if len(clients) != 1:
        return None
    expand, _ = clients[0]
    if not (
        isinstance(expand.op, DimShuffle)
        and expand.op.is_expand_dims
        and expand.op.augment == node.op.axis
    ):
        return None

    clients = fgraph.clients[expand.out]
    if len(clients) != 1:
        return None
    client, index = clients[0]
    if not (index == 1 and client.op == sub):
        return None

    x = client.inputs[0]
    [scores] = node.inputs
    # A single NaN in the reduction already invalidates the whole slice.
    if not (x is scores or x is nan_guarded_value(scores)):
        return None

    result = log_softmax(scores, axis=node.op.axis)
    copy_stack_trace(client.out, result)
    return {client.out: result}


@register_stabilize
@node_rewriter([Softmax])
def local_softmax_bounds(fgraph, node):
    """Test both bounds using the softmax maximum.

    softmax(x) >= 0 -> isfinite(max(x))
    softmax(x) <= 1 -> isfinite(max(x))

    Take the maximum over the softmax axes with ``keepdims=True`` and
    broadcast the result to the original comparison shape.
    """
    [x] = node.inputs
    if x.type.kind != "f":
        return None

    valid = None
    replacements = {}
    for client, _ in fgraph.clients[node.out]:
        if client.op not in (ge, le):
            continue
        bound = inclusive_scalar_bound(client.out)
        if bound is None:
            continue
        _, threshold, lower = bound
        if threshold != (0 if lower else 1):
            continue
        if valid is None:
            # A finite maximum allows masked -inf logits. A NaN or infinite maximum
            # makes the entire slice NaN. Match Softmax's initial for empty slices.
            valid = isfinite(x.max(axis=node.op.axis, keepdims=True, initial=-np.inf))
        replacements[client.out] = broadcast_like_elemwise(
            valid, client, fgraph=fgraph, stack_trace=True
        )
    return replacements or None


def exp_argument(value):
    """Recover the logits for Softmax or LogSumExp from exp(x) or switch(c, exp(x), nan)."""
    if value.owner_op == exp:
        return value.owner.inputs[0]
    live = nan_guarded_value(value)
    if live is not None and live.owner_op == exp:
        condition, _, nan = value.owner.inputs
        [x] = live.owner.inputs
        return switch(condition, x.astype(live.dtype), nan)
    return None


@register_stabilize("symbolic_op_recognition", "fast_compile")
@node_rewriter([true_div])
def local_softmax_stabilize(fgraph, node):
    """exp(x) / sum(exp(x), keepdims=True) -> softmax(x).

    The sum may include a NaN guard even after it has moved past the division.
    """
    numerator, denominator = node.inputs

    if not (numerator.type.kind == "f" and numerator.owner_op in (exp, switch)):
        return

    match denominator.owner_op_and_inputs:
        case DimShuffle(is_expand_dims=True, augment=axes), sum_var:
            pass
        case _:
            return None

    if not isinstance(sum_var.owner_op, Sum):
        return None
    [exp_x] = sum_var.owner.inputs
    if not (numerator is exp_x or numerator is nan_guarded_value(exp_x)):
        return None
    axis = normalize_reduce_axis(sum_var.owner_op.axis, exp_x.ndim, normalize_none=True)
    if axes != axis or numerator.dtype != node.out.dtype:
        return None

    x = exp_argument(exp_x)
    if x is None:
        return None

    ret = Softmax(axis=axis)(x)
    copy_stack_trace(node.outputs, ret)
    return [ret]


@register_stabilize("symbolic_op_recognition", "fast_compile")
@node_rewriter([log])
def local_log_add_exp(fgraph, node):
    """``log(exp(x) + exp(y) + exp(z)) -> logaddexp(x, y, z)``.

    TODO: in canonicalize, change log10 and log2 -> log
    """
    z = node.inputs[0]
    if z.owner and z.owner.op == add:
        zi = z.owner.inputs
        pre_exp = [x.owner.inputs[0] for x in zi if x.owner and x.owner.op == exp]
        # all arguments to add are exp(<something>)
        if len(pre_exp) == len(zi):
            return [logaddexp(*pre_exp)]


@register_stabilize("symbolic_op_recognition", "fast_compile")
@node_rewriter([log])
def local_log_sum_exp(fgraph, node):
    """Recognize log-sum-exp before or after a NaN guard moves past exp.

    log(sum(exp(x))) -> logsumexp(x)
    log(sum(switch(c, exp(x), nan))) -> logsumexp(switch(c, x, nan))

    Preserve the reduction axes and any DimShuffle applied to the sum.
    """
    sum_node = node.inputs[0].owner
    # If the sum has keepdims=True, there might be a dimshuffle
    if sum_node and isinstance(sum_node.op, DimShuffle):
        dimshuffle_op = sum_node.op
        sum_node = sum_node.inputs[0].owner
    else:
        dimshuffle_op = None

    if not (sum_node and isinstance(sum_node.op, Sum)):
        return

    x = exp_argument(sum_node.inputs[0])
    if x is None:
        return

    ret = logsumexp(x, axis=sum_node.op.axis)

    # Restore the dimshuffle op, if any.
    if dimshuffle_op:
        ret = dimshuffle_op(ret)

    return [ret]
