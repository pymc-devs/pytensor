import pytensor.scalar.basic as ps
from pytensor.compile.mode import optdb
from pytensor.graph.rewriting.basic import (
    copy_stack_trace,
    graph_rewriter,
    node_rewriter,
)
from pytensor.graph.traversal import toposort
from pytensor.tensor.basic import Alloc, constant, switch
from pytensor.tensor.elemwise import DimShuffle, Elemwise
from pytensor.tensor.extra_ops import broadcast_arrays
from pytensor.tensor.math import (
    Sum,
    add,
    and_,
    exp,
    ge,
    int_div,
    invert,
    le,
    mul,
    neg,
    sub,
    true_div,
)
from pytensor.tensor.rewriting.basic import (
    broadcast_like_elemwise,
    constant_folding,
    register_canonicalize,
    register_specialize,
    register_stabilize,
)
from pytensor.tensor.rewriting.math.basic import inclusive_scalar_bound
from pytensor.tensor.type import values_eq_approx_remove_nan
from pytensor.tensor.variable import TensorConstant


def switch_with_zero(node):
    """Return the active input index of a switch with a zero branch, or None."""
    for zero_idx, active_idx in ((1, 2), (2, 1)):
        zero = node.inputs[zero_idx]
        if (op := zero.owner_op) is not None:
            if not isinstance(op, (DimShuffle, Alloc)):
                continue
            zero = zero.owner.inputs[0]
        if isinstance(zero, TensorConstant) and zero.unique_value == 0:
            return active_idx
    return None


@register_stabilize
@register_specialize
@node_rewriter([ge, le])
def local_nan_switch_bound(fgraph, node):
    """Compare the live branch of a NaN guard with a scalar bound.

    switch(c, x, nan) >= t -> c & (x >= t)
    switch(c, x, nan) <= t -> c & (x <= t)
    switch(x >= t, x, nan) >= t -> x >= t
    """
    left, right = node.inputs
    if left.owner_op != switch and right.owner_op != switch:
        return None

    bound = inclusive_scalar_bound(node.out)
    if bound is None:
        return None
    x, threshold, lower = bound
    mask, y, nan = x.owner.inputs
    if y.dtype != x.dtype:
        return None
    if not (isinstance(nan, TensorConstant) and nan.is_nan):
        return None

    # NaN fails either comparison. Reuse a repeated bound to avoid mask & mask.
    if inclusive_scalar_bound(mask) == (y, threshold, lower):
        result = mask
    elif mask.dtype == "bool":
        compare = ge if lower else le
        result = mask & compare(y, right if x is left else left)
    else:
        return None
    return [broadcast_like_elemwise(result, node, fgraph=fgraph, stack_trace=True)]


@register_stabilize
@register_specialize
@node_rewriter([switch])
def local_redundant_inner_switch(fgraph, node):
    """Drop an inner switch when the outer condition implies its condition.

    switch(c, switch(c, x, y), z) -> switch(c, x, z)
    switch(c & valid, switch(c, x, y), z) -> switch(c & valid, x, z)

    The inner fallback can be any value, including NaN.
    """
    outer, inner, other = node.inputs
    if inner.owner_op != switch:
        return None
    condition, live, _ = inner.owner.inputs
    if live.dtype != inner.dtype:
        return None
    if not (
        outer is condition
        or (outer.owner_op == and_ and condition in outer.owner.inputs)
    ):
        return None
    result = switch(outer, live, other)
    return [broadcast_like_elemwise(result, node, fgraph=fgraph, stack_trace=True)]


@register_stabilize
@register_specialize
@node_rewriter([Sum])
def local_sum_nan_switch(fgraph, node):
    """Expose a sum of exponentials for LogSumExp and Softmax.

    sum(switch(c, exp(x), nan)) -> switch(all(c), sum(exp(x)), nan)

    Broadcast c and exp(x) to the switch shape and reduce both over the same axes.
    """
    [value] = node.inputs
    if value.owner_op != switch or node.out.type.kind != "f":
        return None
    condition, live, nan = value.owner.inputs
    if not (
        live.owner_op == exp
        and isinstance(nan, TensorConstant)
        and nan.is_nan
        and live.dtype == value.dtype
    ):
        return None
    if condition.type.broadcastable != live.type.broadcastable:
        condition, live = broadcast_arrays(condition, live)
    total = node.op(live)
    valid = condition.all(axis=node.op.axis)
    result = switch(valid, total, constant(nan, dtype=total.dtype, ndim=total.ndim))
    copy_stack_trace(node.out, [valid, total, result])
    return [result]


def _fold_switch_fallback(fgraph, client, index, fallback):
    """Fold the consumer on one constant or both constants of a single switch."""
    inputs = list(client.inputs)
    if not all(
        isinstance(x, TensorConstant) and x.data.size == 1
        for i, x in enumerate(inputs)
        if i != index
    ):
        return None

    constants = (
        (fallback,)
        if isinstance(fallback, TensorConstant)
        else fallback.owner.inputs[1:]
    )
    folded = []
    for value in constants:
        # Apply the inner and outer switch promotions in their original order.
        value = constant(value, dtype=fallback.dtype)
        inputs[index] = constant(value, dtype=client.inputs[index].dtype)
        replacement = constant_folding.transform(fgraph, client.op.make_node(*inputs))
        if not replacement:
            return None
        folded.extend(replacement)

    if len(folded) == 1:
        return folded[0]
    return switch(fallback.owner.inputs[0], *folded)


@register_stabilize
@node_rewriter([switch])
def local_constant_switch_sink(fgraph, node):
    """Move a switch past an elementwise operation if the fallback folds.

    log1mexp(switch(c, log1mexp(x), -inf)) -> switch(c, log1mexp(log1mexp(x)), 0)
    log(switch(c, sigmoid(x), nan)) -> switch(c, log(sigmoid(x)), nan)
    exp(switch(c, switch(d, 0, -inf), log(x))) -> switch(c, switch(d, 1, 0), exp(log(x)))

    Stop before specialization, which can inline LogSumExp before its gradient.
    Moving a guard in just the forward pass prevents sharing their sum of exponentials.
    """
    if node.out.type.kind != "f":
        return None

    condition, left, right = node.inputs
    for live, fallback in ((left, right), (right, left)):
        if isinstance(fallback, TensorConstant) and fallback.data.size == 1:
            break
        if fallback.owner_op == switch and all(
            isinstance(k, TensorConstant) and k.data.size == 1
            for k in fallback.owner.inputs[1:]
        ):
            break
    else:
        return None

    if live.dtype != node.out.dtype:
        return None

    # An infinity guard can select between two constants opposite a support switch.
    is_nan = isinstance(fallback, TensorConstant) and fallback.is_nan
    if not is_nan and (
        not isinstance(live.owner_op, Elemwise)
        or (live.owner_op == switch and fallback.owner_op != switch)
    ):
        return None

    for client, index in fgraph.clients[node.out]:
        op = client.op
        # Two switches with constant conditions could keep swapping places.
        if not (
            isinstance(op, Elemwise)
            and op != switch
            and len(client.outputs) == 1
            and client.out.type.kind == "f"
        ):
            continue

        # These operations propagate NaN even when the other operands vary.
        if is_nan and op in (add, sub, mul, true_div):
            folded = fallback
        else:
            # Expose the next cancellation without waiting for the constant folding pass.
            folded = _fold_switch_fallback(fgraph, client, index, fallback)
            if folded is None:
                continue

        inputs = list(client.inputs)
        inputs[index] = live
        value = op(*inputs)
        if fallback is right:
            result = switch(condition, value, folded)
        elif (
            isinstance(folded, TensorConstant)
            and folded.is_nan
            and condition.dtype == "bool"
        ):
            # Keep a newly exposed NaN guard on the false branch.
            if condition.owner_op == invert:
                [mask] = condition.owner.inputs
            else:
                mask = ~condition
                copy_stack_trace(condition, mask)
            result = switch(mask, value, folded)
        else:
            result = switch(condition, folded, value)
        copy_stack_trace(client.out, [value, result])
        return {client.out: result}
    return None


@register_specialize("nan_unsafe")
@register_canonicalize("nan_unsafe")
@node_rewriter([mul])
def local_mul_switch_sink(fgraph, node):
    """Move a switch from any factor to the product to mask ``0 * inf``.

    - ``switch(c, x, 0) * y -> switch(c, x * y, 0)``
    - ``switch(c, 0, x) * y -> switch(c, 0, x * y)``
    """
    for i, factor in enumerate(node.inputs):
        if factor.owner_op == switch:
            switch_node = factor.owner
            branch = switch_with_zero(switch_node)
            if branch is None:
                continue

            inputs = list(node.inputs)
            inputs[i] = switch_node.inputs[branch]
            value = mul(*inputs)
            copy_stack_trace(node.outputs, value)

            switch_inputs = list(switch_node.inputs)
            switch_inputs[branch] = value
            out = switch(*switch_inputs)
            out.tag.values_eq_approx = values_eq_approx_remove_nan
            copy_stack_trace(node.outputs + switch_node.outputs, out)
            return [out]


@register_specialize("nan_unsafe")
@register_canonicalize("nan_unsafe")
@node_rewriter([true_div, int_div])
def local_div_switch_sink(fgraph, node):
    """Move a switch from the numerator to the quotient for true and integer division.

    - ``switch(c, x, 0) / y -> switch(c, x / y, 0)``
    - ``switch(c, 0, x) / y -> switch(c, 0, x / y)``
    """
    num, denom = node.inputs
    if num.owner_op == switch:
        switch_node = num.owner
        branch = switch_with_zero(switch_node)
        if branch is None:
            return

        value = node.op(switch_node.inputs[branch], denom)
        copy_stack_trace(node.outputs, value)

        switch_inputs = list(switch_node.inputs)
        switch_inputs[branch] = value
        out = switch(*switch_inputs)
        out.tag.values_eq_approx = values_eq_approx_remove_nan
        copy_stack_trace(node.outputs + switch_node.outputs, out)
        return [out]


def is_zero(x):
    # zeros_like(x) produces second(x, 0).
    if isinstance(x.owner_op, Elemwise) and x.owner_op.scalar_op == ps.second:
        x = x.owner.inputs[1]
    if isinstance(x.owner_op, DimShuffle | Alloc):
        x = x.owner.inputs[0]
    return isinstance(x, TensorConstant) and x.unique_value == 0


@graph_rewriter
def guard_switch_nans(fgraph):
    """Guard products and quotients of masked gradients against NaNs.

    The gradient of ``switch(c, log(x), 0)`` is ``switch(c, 1, 0) / x``.
    When ``c`` is false and ``x`` is zero, this gives ``0 / 0``.
    Moving the switch outside the division keeps the gradient zero.

    The four rules below use ``s = switch(c, x, 0)``.

    - ``s * y       -> switch(c, x * y, 0)``
    - ``s / y       -> switch(c, x / y, 0)``
    - ``(s + s) / y -> switch(c, (x + x) / y, 0)``
    - ``sum(s) / y  -> switch(any(c), sum(s) / y, 0)``

    Addition (including subtraction) requires all nonzero terms to share the
    same mask. Negation, casts and nested switches with a zero branch preserve it.

    A sum keeps the inner switch to select individual terms. It only needs an
    outer guard when it feeds a product or the numerator of a division.
    Reduce ``c`` over the same axes with ``any``, or with ``all`` for the
    opposite branch order ``switch(c, 0, x)``. Reduced masks also follow DimShuffle.

    This subsumes the product and true division rules of `local_mul_switch_sink`
    and `local_div_switch_sink` when the switch can move. Both still run in
    canonicalize and specialize to catch patterns exposed by later rewrites.

    Rewrite tradeoffs:
        - Can mask unintended nans (nan_unsafe)
        - Can change the sign of zero

    """
    if not any(node.op == switch for node in fgraph.apply_nodes):
        return

    # masks[var] = (condition, active branch, source switch output).
    # A reduced mask has source=None because its switch stays inside the sum.
    masks = {}

    # Masked variables that may carry a NaN from a product or quotient.
    needs_guard = set()

    # Track masks before changing the graph. Each arrow maps an expression to its mask.
    for node in toposort(fgraph.outputs):
        if len(node.outputs) != 1:
            continue

        op = node.op
        if op == switch:
            # switch(c, x, 0) -> c, unless x already carries a mask.
            branch = switch_with_zero(node)
            if branch is None:
                continue
            cond = node.inputs[0]
            # Skip conditions that may themselves be rewritten by this pass.
            if cond in masks:
                continue
            [out] = node.outputs
            x = node.inputs[branch]
            mask = masks.get(x)
            if mask is None:
                if x.type == out.type:
                    masks[out] = cond, branch, out
                continue

            mask_cond, active_branch, source = mask
            # After a Sum, a switch on the same Any/All mask already guards this value.
            if (
                source is None
                and active_branch == branch
                and mask_cond.owner_op_and_inputs == cond.owner_op_and_inputs
            ):
                masks[out] = mask
                continue

        elif isinstance(op, Sum):
            # sum(switch(c, x, 0), axis) -> any(c, axis)
            # sum(switch(c, 0, x), axis) -> all(c, axis), active when false
            x = node.inputs[0]
            if x.owner_op != switch:
                continue
            branch = switch_with_zero(x.owner)
            if branch is None:
                continue
            cond = x.owner.inputs[0]
            # Skip conditions that may themselves be rewritten by this pass.
            if cond in masks:
                continue
            [out] = node.outputs
            masks[out] = (
                (cond.any if branch == 1 else cond.all)(axis=op.axis),
                branch,
                None,
            )
            continue

        elif (
            op == neg
            or isinstance(op, DimShuffle)
            or (isinstance(op, Elemwise) and isinstance(op.scalar_op, ps.Cast))
        ):
            # -x or cast(x) -> mask(x)
            # dimshuffle(x) -> dimshuffle(mask(x)) for reduced masks only
            x = node.inputs[0]
            mask = masks.get(x)
            if mask is None:
                continue
            if isinstance(op, DimShuffle):
                cond, branch, source = mask
                # Moving a shared switch requires the same mask on all paths.
                if source is not None:
                    continue
                mask = op(cond), branch, None

        elif op == add or op == sub:
            # x + y -> the shared mask of all nonzero terms.
            # x - y follows the same rule since -y carries y's mask.
            inputs = node.inputs
            mask = next((masks[v] for v in inputs if v in masks), None)
            if mask is None or any(
                masks.get(v) is not mask and not is_zero(v) for v in inputs
            ):
                continue

        elif op == mul or op == true_div:
            # x * y -> mask(x) if x is masked, otherwise mask(y)
            # x / y -> mask(x) only
            x = (
                node.inputs[0]
                if op == true_div
                else next((v for v in node.inputs if v in masks), None)
            )
            mask = masks.get(x)
            if mask is None:
                continue
        else:
            continue

        [out] = node.outputs
        masks[out] = mask
        if op == mul or op == true_div or any(v in needs_guard for v in node.inputs):
            needs_guard.add(out)

    if not needs_guard:
        return

    # Collect clients that don't propagate the same mask.
    exits = {}
    for out, mask in masks.items():
        edges = [
            (node, i)
            for node, i in fgraph.clients[out]
            if len(node.outputs) != 1 or masks.get(node.out) is not mask
        ]
        if edges:
            exits.setdefault(mask, {})[out] = edges

    for mask, outputs in exits.items():
        if needs_guard.isdisjoint(outputs):
            continue

        cond, branch, source = mask
        # Keep the original zero branch so its shape is still checked.
        if source is not None:
            _, ift, iff = source.owner.inputs
            inactive = iff if branch == 1 else ift

        # Check every replacement before moving a switch shared by several outputs.
        replacements = []
        for out, edges in outputs.items():
            # A Sum keeps its inner switch, so only unsafe uses need an outer guard.
            if source is None and out not in needs_guard:
                continue
            zero = 0 if source is None else inactive.astype(out.dtype)
            guarded = (
                switch(cond, out, zero) if branch == 1 else switch(cond, zero, out)
            )
            if guarded.type != out.type:
                break
            copy_stack_trace(out, guarded)
            guarded.tag.values_eq_approx = values_eq_approx_remove_nan
            replacements.append((edges, guarded))
        else:
            # Guard external uses without changing inputs to the shared arithmetic.
            for edges, guarded in replacements:
                for node, i in edges:
                    fgraph.change_node_input(
                        node, i, guarded, reason="guard_switch_nans"
                    )
            # Remove the shared switch only after guarding every path out.
            if source is not None:
                fgraph.replace(
                    source, source.owner.inputs[branch], reason="guard_switch_nans"
                )


optdb.register(
    "guard_switch_nans",
    guard_switch_nans,
    "fast_run",
    "fast_compile",
    "nan_unsafe",
    # Run before canonicalize (1.0) can fold the masked sums.
    position=0.95,
)
