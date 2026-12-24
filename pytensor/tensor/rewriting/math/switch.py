from functools import reduce
from operator import and_

import pytensor.scalar.basic as ps
from pytensor.compile.mode import optdb
from pytensor.graph.rewriting.basic import (
    copy_stack_trace,
    graph_rewriter,
    node_rewriter,
)
from pytensor.graph.traversal import toposort
from pytensor.tensor.basic import Alloc, switch
from pytensor.tensor.elemwise import DimShuffle, Elemwise
from pytensor.tensor.extra_ops import broadcast_arrays
from pytensor.tensor.math import Sum, add, int_div, mul, sub, true_div
from pytensor.tensor.rewriting.basic import (
    register_canonicalize,
    register_specialize,
)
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

    The examples below use ``s = switch(c, x, 0)``.

    - ``s * y       -> switch(c, x * y, 0)``
    - ``s / y       -> switch(c, x / y, 0)``
    - ``(s + s) / y -> switch(c, (x + x) / y, 0)``
    - ``sum(s) / y  -> switch(any(c), sum(s) / y, 0)``
    - ``switch(b, s, 0) / y -> switch(c & b, x / y, 0)``

    Unary ops that map zero to zero preserve all masks. Addition and
    subtraction ignore known zeros and keep only the switches shared by
    the remaining terms.
    When several switches guard the same result, combine their Boolean
    conditions with ``&`` and broadcast their zero branches together.
    Repeated conditions appear once.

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
    # 1. Walk from inputs to outputs without changing the graph. For each value,
    #    record which switches can make it zero (masks). Mark products, quotients
    #    and values that inherit a possible NaN from them (needs_guard).
    #
    # 2. Compare each value's masks with those of each operation that consumes it.
    #    An input where we stop propagating a mask is an exit for that mask.
    #    For example, in the elementwise addition x + y, suppose a guards both
    #    terms and b guards only y. We propagate a through the addition because
    #    it can zero both terms. We stop b at y because x can still contribute
    #    when b sets y to zero.
    #
    # 3. If any exit needs a guard, plan to move the original switch.
    #    This means guarding every exit of that switch, even on paths without
    #    arithmetic. A switch inside a reduction stays put, so only the uses
    #    marked in needs_guard need an extra switch.
    #
    # 4. Build the new switches at the exits, combining Boolean masks that stop
    #    together. Replace an original switch with its active branch only
    #    after all its exits are guarded.

    if not any(node.op == switch for node in fgraph.apply_nodes):
        return

    # masks[var] = ((condition, active branch, source switch output), ...)
    # A reduced mask has source=None because its switch stays inside the sum.
    masks = {}

    # Masked variables that may carry a NaN from a product or quotient.
    needs_guard = set()

    # Track masks before changing the graph.
    for node in toposort(fgraph.outputs):
        if len(node.outputs) != 1:
            continue

        [out] = node.outputs
        op = node.op
        if op == switch:
            # switch(c, x, 0) keeps x's masks and adds c.
            # switch(c, 0, x) adds the opposite condition.
            branch = switch_with_zero(node)
            if branch is None:
                continue
            cond = node.inputs[0]
            # Skip conditions that may themselves be rewritten by this pass.
            if cond in masks:
                continue
            x = node.inputs[branch]
            active = masks.get(x, ())
            # Sum creates a single mask with no source switch to move.
            if len(active) == 1 and active[0][2] is None:
                reduced_cond, reduced_branch, _ = active[0]
                if (
                    reduced_branch == branch
                    and reduced_cond.owner_op_and_inputs == cond.owner_op_and_inputs
                ):
                    # This switch already guards the sum. Keep its reduced
                    # mask but stop propagating needs_guard.
                    masks[out] = active
                    continue
                # A different switch leaves the reduced mask and needs_guard
                # unchanged. We don't add its condition to the reduced mask.
            elif x.type == out.type:
                active = (*active, (cond, branch, out))

        elif isinstance(op, Sum):
            # We ignore inherited masks and reduce only the condition of a
            # switch directly feeding Sum. For sum(switch(b, switch(a, x, 0), 0))
            # this gives any(b), which can miss that a and b never overlap.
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
            reduced_cond = (cond.any if branch == 1 else cond.all)(axis=op.axis)
            masks[out] = ((reduced_cond, branch, None),)
            continue

        elif isinstance(op, DimShuffle):
            # Only reduced masks can change shape.
            active = masks.get(node.inputs[0], ())
            if not (len(active) == 1 and active[0][2] is None):
                continue
            cond, branch, _ = active[0]
            active = ((op(cond), branch, None),)

        elif (
            isinstance(op, Elemwise)
            and isinstance(op.scalar_op, ps.UnaryScalarOp)
            and op.scalar_op.preserves_zero
        ):
            # f(switch(c, x, 0)) -> switch(c, f(x), 0) when f(0) = 0.
            x = node.inputs[0]
            # We can't cast the switch's complex zero to a real dtype.
            if x.type.kind == "c" and out.type.kind != "c":
                continue
            active = masks.get(x)

        elif op == add or op == sub:
            # x + y or x - y -> masks(x) ∩ masks(y), ignoring known zeros.
            active = next((masks[v] for v in node.inputs if v in masks), ())
            for v in node.inputs:
                if not active:
                    break
                if (other := masks.get(v, ())) is not active and not is_zero(v):
                    active = tuple(mask for mask in active if mask in other)

        elif op == mul or op == true_div:
            # x * y -> masks(x) if x is masked, otherwise masks(y)
            # x / y -> masks(x) only
            x = (
                node.inputs[0]
                if op == true_div
                else next((v for v in node.inputs if v in masks), None)
            )
            active = masks.get(x)
        else:
            continue

        if not active:
            continue
        masks[out] = active
        if op == mul or op == true_div or any(v in needs_guard for v in node.inputs):
            needs_guard.add(out)

    if not needs_guard:
        return

    # Group uses of the same output where the same masks stop propagating.
    exits = {}
    for out, active in masks.items():
        for node, i in fgraph.clients[out]:
            following = masks.get(node.out, ()) if len(node.outputs) == 1 else ()
            # The consumer reused the same masks, so none stop here.
            if following is active:
                continue
            if ending := tuple(mask for mask in active if mask not in following):
                exits.setdefault((out, ending), []).append((node, i))

    # A shared switch must move on every path if any path needs a guard.
    switches_to_remove = {
        source: branch
        for out, ending in exits
        if out in needs_guard
        for _, branch, source in ending
        if source is not None
    }

    def guard_output(out, ending):
        """Apply the masks that stop at this use of out."""
        guards = []
        for cond, branch, source in ending:
            if source is None:
                zero = 0
            else:
                # Keep the original zero branch so its shape is still checked.
                zero = source.owner.inputs[2 if branch == 1 else 1].astype(out.dtype)
            guards.append((cond, branch, zero))

        # Combine Boolean guards that end at the same use of out.
        if len(guards) > 1 and all(cond.dtype == "bool" for cond, _, _ in guards):
            conditions = dict.fromkeys((cond, branch) for cond, branch, _ in guards)
            combined_cond = reduce(
                and_, (cond if branch == 1 else ~cond for cond, branch in conditions)
            )
            _, _, first_zero = guards[0]
            others = [z for _, _, z in guards[1:] if not all(z.broadcastable)]
            zero = broadcast_arrays(first_zero, *others)[0]
            return switch(combined_cond, out, zero)

        for cond, branch, zero in guards:
            out = switch(cond, out, zero) if branch == 1 else switch(cond, zero, out)
        return out

    replacements = []
    for (out, ending), edges in exits.items():
        if out not in needs_guard:
            ending = [mask for mask in ending if mask[2] in switches_to_remove]
            if not ending:
                continue
        guarded = guard_output(out, ending)
        if guarded.type != out.type:
            # Guarding this exit would change its dtype or shape. Keep the
            # original switches so they still protect this path.
            for _, _, source in ending:
                switches_to_remove.pop(source, None)
            continue
        copy_stack_trace(out, guarded)
        guarded.tag.values_eq_approx = values_eq_approx_remove_nan
        replacements.append((edges, guarded))

    for edges, guarded in replacements:
        for node, i in edges:
            fgraph.change_node_input(node, i, guarded, reason="guard_switch_nans")
    for source, branch in switches_to_remove.items():
        fgraph.replace(source, source.owner.inputs[branch], reason="guard_switch_nans")


optdb.register(
    "guard_switch_nans",
    guard_switch_nans,
    "fast_run",
    "fast_compile",
    "nan_unsafe",
    # Run before canonicalize (1.0) can fold the masked sums.
    position=0.95,
)
