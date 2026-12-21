"""Build symbolic loops with explicit carry state and structured inputs and outputs."""

from collections.abc import Sequence
from dataclasses import dataclass, fields, is_dataclass
from functools import reduce
from typing import Any, Self, cast

import numpy as np

from pytensor.graph.basic import Variable
from pytensor.graph.replace import graph_replace
from pytensor.graph.traversal import additional_graph_inputs
from pytensor.scan.op import Scan, ScanInfo
from pytensor.scan.utils import expand_empty
from pytensor.tensor import TensorVariable, as_tensor, concatenate, minimum, stack


@dataclass(frozen=True)
class ShiftedArg:
    """A tensor and the time offsets to expose within a :func:`loop` step.

    Indexing and unpacking expose one value per requested offset, in order.
    The full history is kept in ``x`` so the carry can be advanced or reused.
    """

    x: Any
    by: tuple[int, ...]

    def __len__(self):
        return len(self.by)

    def __getitem__(self, idx):
        offset = self.by[idx]
        if isinstance(idx, slice):
            offset = np.asarray(offset, dtype="int64")
        return self.x[offset - min(self.by[0], 0)]

    @property
    def readonly(self):
        return self.by[0] >= 0

    def push(self, x: Variable) -> Self:
        """Return a carry advanced by one value, preserving its offsets."""
        if self.readonly:
            raise ValueError(
                "Cannot push to a read-only ShiftedArg (xs shifts cannot be updated)"
            )
        return self._push(x)

    def _push(self, x: Variable) -> Self:
        value = self.x.type.clone(shape=self.x.type.shape[1:]).filter_variable(x)
        history = concatenate([self.x[1 : -self.by[0]], value[None]])
        return type(self)(history, self.by)


@dataclass(frozen=True)
class InnerShiftedArg(ShiftedArg):
    """Time slices of a shifted argument passed to a :func:`loop` step.

    Indexing and iteration follow the order of the offsets given to :func:`shift`.
    Return the result of :meth:`push` in the same position in the carry.
    Inside the step, use the pushed value directly instead of indexing the result.
    Sequence slices are read-only.
    """

    update: Variable | None = None

    def _push(self, x: Variable) -> Self:
        if self.update is not None:
            raise ValueError("ShiftedArg can only have a value pushed once")
        return type(self)(self.x, self.by, update=self.x[0].type.filter_variable(x))

    def __getitem__(self, idx):
        if self.update is not None:
            raise ValueError(
                "Cannot index a shifted carry after push() inside a loop step. "
                "Use the pushed value directly."
            )
        if isinstance(idx, slice):
            return stack(self.x)[idx]
        return self.x[idx]


def shift(x: Any, by: int | Sequence[int] = -1):
    """Expose selected time offsets of a tensor inside :func:`loop`.

    Parameters
    ----------
    x : tensor_like
        For a carry, the leading axis contains the initial history, from oldest
        to newest. For a sequence, it is the axis to iterate over.
    by : int or sequence of int, default -1
        Nonempty, strictly increasing offsets. Carry offsets must be negative;
        sequence offsets must be nonnegative. A carry with an oldest offset of
        ``-k`` needs at least ``k`` initial entries; extra entries are ignored.

    Returns
    -------
    ShiftedArg
        An argument to place in ``init`` or ``xs``. The step receives an
        :class:`InnerShiftedArg` exposing one slice per offset.
    """
    by = (by,) if isinstance(by, int | np.integer) else tuple(by)
    if not by or any(not isinstance(b, int | np.integer) for b in by):
        raise ValueError("by must contain one or more integer offsets")
    if by != tuple(sorted(by)):
        raise ValueError(f"by entries must be sorted, got {by}")
    if len(set(by)) != len(by):
        raise ValueError(f"by entries must be distinct, got {by}")
    if min(by) < 0 and max(by) >= 0:
        raise ValueError(
            f"by cannot contain both negative and non-negative entries, got {by}"
        )
    x = as_tensor(x)
    if x.ndim == 0:
        raise ValueError("shift requires a tensor with a leading time axis")
    if min(by) < 0 and x.type.shape[0] is not None and x.type.shape[0] < -min(by):
        raise ValueError(f"Shifted carry needs at least {-min(by)} initial entries")
    return ShiftedArg(x, by=by)


@dataclass(frozen=True)
class _NamedTupleSpec:
    tuple_type: type
    children: tuple


@dataclass(frozen=True)
class _DataclassSpec:
    cls: type
    children: dict


def flatten_tree(x, subsume_none: bool = False) -> tuple[tuple, Any]:
    """Flatten lists, tuples, namedtuples, dataclasses and dictionaries with sortable keys.

    Return the leaves and a specification accepted by :func:`unflatten_tree`.
    When ``subsume_none`` is true, ``None`` is preserved without becoming a leaf.
    Dictionary keys are sorted to align inputs and outputs independently of
    their insertion order.
    """

    def recurse(e, spec):
        match e:
            case tuple() | list():
                e_spec = []
                for e_i in e:
                    yield from recurse(e_i, e_spec)
                if isinstance(e, tuple):
                    e_spec = tuple(e_spec)
                    if hasattr(e, "_fields"):
                        e_spec = _NamedTupleSpec(type(e), e_spec)
                spec.append(e_spec)
            case dict():
                e_spec = {}
                for key in sorted(e):
                    child_spec = []
                    yield from recurse(e[key], child_spec)
                    e_spec[key] = child_spec[0]
                spec.append(e_spec)
            case None if subsume_none:
                spec.append(None)
            case _ if is_dataclass(e) and not isinstance(
                e, (Variable, ShiftedArg, type)
            ):
                children = {}
                for field in fields(e):
                    if not field.init:
                        raise TypeError(
                            f"Dataclass field {type(e).__name__}.{field.name} must have init=True"
                        )
                    child_spec = []
                    yield from recurse(getattr(e, field.name), child_spec)
                    children[field.name] = child_spec[0]
                spec.append(_DataclassSpec(type(e), children))
            case x:
                spec.append("x")
                yield x

    spec: list[Any] = []
    flat_inputs = tuple(recurse(x, spec=spec))
    return flat_inputs, spec[0]


def unflatten_tree(x, spec):
    """Rebuild a tree from its leaves and a :func:`flatten_tree` specification."""

    def recurse(x_iter, spec):
        match spec:
            case "x":
                return next(x_iter)
            case None:
                return None
            case _NamedTupleSpec(tuple_type, children):
                return tuple_type(*[recurse(x_iter, e_spec) for e_spec in children])
            case _DataclassSpec(cls, children):
                return cls(**recurse(x_iter, children))
            case tuple():
                return tuple([recurse(x_iter, e_spec) for e_spec in spec])
            case list():
                return [recurse(x_iter, e_spec) for e_spec in spec]
            case dict():
                return {key: recurse(x_iter, e_spec) for key, e_spec in spec.items()}
            case _:
                raise ValueError(f"Unrecognized spec: {spec}")

    iter_x = iter(x)
    try:
        res = recurse(iter_x, spec=spec)
    except StopIteration as exc:
        raise ValueError(
            f"x {x} has fewer entries than expected from the spec: {spec}"
        ) from exc
    # Check we consumed the whole iterable
    try:
        next(iter_x)
    except StopIteration:
        return res
    else:
        raise ValueError(f"x {x} has more entries than expected from the spec: {spec}")


def loop(
    f,
    init,
    xs=None,
    length=None,
    truncate_gradient=-1,
    *,
    name: str | None = None,
):
    """Apply a recurrence and return its final carry and stacked outputs.

    Parameters
    ----------
    f : callable
        Called once to build the symbolic step, as ``f(carry, x)``. Return
        ``(next_carry, y)`` or ``(next_carry, y, stop)``. ``next_carry`` must
        match the structure of ``init``; ``y`` contains tensors to stack along
        a new leading time axis, or ``None``. A scalar boolean ``stop`` ends
        the loop after the current step when true.
        External symbolic variables referenced by ``f`` are captured automatically.
        Shared variable updates must be carried explicitly in ``init``.
    init : tree
        Initial carry. Trees may contain tensors, RNG states, :func:`shift`
        arguments, ``None``, lists, tuples, namedtuples, dataclass instances
        and dictionaries with sortable keys. Dataclasses must accept all fields
        as keyword arguments. Tensor carry shapes and dtypes must remain fixed.
    xs : tree, optional
        Tensors to iterate over along their leading axes, optionally wrapped
        in :func:`shift`. The step receives the corresponding tree of slices.
        ``None`` is passed to the step when there are no sequences.
    length : scalar integer, optional
        Number of steps, or maximum steps when ``f`` returns a stop condition.
        Defaults to the shortest sequence length after applying offsets.
        Required when there are no sequences. Must be nonnegative and cannot
        exceed any sequence's available length.
    truncate_gradient : int, default -1
        Number of steps to backpropagate through. ``-1`` differentiates through
        the entire loop.
    name : str, optional
        Name used to identify the loop in graph displays and profiling output.

    Returns
    -------
    final : tree
        Final carry with the structure of ``init``, ready to pass to another
        loop. Each :class:`ShiftedArg` keeps its offsets and the last ``k``
        entries, where ``-k`` is its oldest offset. Indexing and unpacking
        expose the same offsets as inside the step.
    ys : tree
        Stacked step outputs with the structure of ``y``. The initial carry
        is excluded. RNG states can be carried but cannot be stacked.
    """
    # Flatten and process user init and xs
    init_leaves, init_tree = flatten_tree(init, subsume_none=True)
    init_flat = [
        i if isinstance(i, (Variable, ShiftedArg)) else as_tensor(i)
        for i in init_leaves
    ]

    # Convert to inner inputs, (also learn about how they map to Scan outputs_info semantics)
    mit_sot_idxs = []
    sit_sot_idxs = []
    tensor_carry_idxs = []
    untraced_sit_sot_idxs = []
    init_flat_inner_with_shifts: list[Variable | InnerShiftedArg] = []
    for i, init_i in enumerate(init_flat):
        if isinstance(init_i, ShiftedArg):
            if max(init_i.by) >= 0:
                raise ValueError(f"Init shifts must be negative, got by={init_i.by}")
            elem_type = init_i.x.type.clone(shape=init_i.x.type.shape[1:])
            init_inner = InnerShiftedArg(
                x=[elem_type() for _ in init_i.by], by=init_i.by
            )
            if min(init_i.by) < -1:
                mit_sot_idxs.append(i)
            else:
                sit_sot_idxs.append(i)
            init_flat_inner_with_shifts.append(init_inner)
        elif isinstance(init_i, TensorVariable):
            tensor_carry_idxs.append(i)
            init_flat_inner_with_shifts.append(init_i.type())
        else:
            untraced_sit_sot_idxs.append(i)
            init_flat_inner_with_shifts.append(init_i.type())

    # Do the same for sequences
    xs_leaves, x_tree = flatten_tree(xs, subsume_none=True)
    xs_flat = [
        x if isinstance(x, (Variable, ShiftedArg)) else as_tensor(x) for x in xs_leaves
    ]
    xs_flat_inner_with_shifts: list[Variable | InnerShiftedArg] = []
    for x in xs_flat:
        if isinstance(x, ShiftedArg):
            if min(x.by) < 0:
                raise ValueError(f"Sequence shifts must be non-negative, got by={x.by}")
            elem_type = x.x.type.clone(shape=x.x.type.shape[1:])
            xs_flat_inner_with_shifts.append(
                InnerShiftedArg(x=[elem_type() for _ in x.by], by=x.by)
            )
        elif isinstance(x, TensorVariable):
            xs_flat_inner_with_shifts.append(x.type.clone(shape=x.type.shape[1:])())
        else:
            raise ValueError(f"xs must be TensorVariable got {x} of type {type(x)}")

    # Obtain inner outputs
    res = f(
        unflatten_tree(init_flat_inner_with_shifts, init_tree),
        unflatten_tree(xs_flat_inner_with_shifts, x_tree),
    )
    match res:
        case (update_inner, ys_inner, break_cond_inner):
            pass
        case (update_inner, ys_inner):
            break_cond_inner = None
        case _:
            raise ValueError("Scan f must return a tuple with 2 or 3 outputs")

    # Validate outputs
    update_flat_inner_with_shifts, update_tree = flatten_tree(
        update_inner, subsume_none=True
    )
    if init_tree != update_tree:
        raise ValueError(
            "The update expression (first output of f) does not match the init expression (first input of f), "
            f"expected: {init_tree}, got: {update_tree}"
        )
    update_flat_inner = []
    for initial, u in zip(
        init_flat_inner_with_shifts, update_flat_inner_with_shifts, strict=True
    ):
        if isinstance(initial, InnerShiftedArg):
            # push() preserves the list of tap variables unique to this carry.
            if (
                not isinstance(u, InnerShiftedArg)
                or u.x is not initial.x
                or u.update is None
            ):
                raise ValueError(
                    "Each shifted carry must be updated by calling push() "
                    "on the corresponding input."
                )
            update_flat_inner.append(u.update)
        elif isinstance(u, ShiftedArg):
            raise ValueError("A shifted update requires a shifted initial carry.")
        else:
            update_flat_inner.append(u if isinstance(u, Variable) else as_tensor(u))

    ys_flat_inner, y_tree = flatten_tree(ys_inner, subsume_none=True)
    for y in ys_flat_inner:
        if not isinstance(y, TensorVariable):
            raise TypeError(
                f"ys outputs must be TensorVariables, got {y} of type {type(y)}. "
                "Non-traceable types like RNG states should be carried in init, not returned as ys."
            )

    if break_cond_inner is not None:
        break_cond_inner = as_tensor(break_cond_inner)
        if break_cond_inner.ndim != 0 or break_cond_inner.dtype != "bool":
            raise TypeError("The stop condition must be a scalar boolean tensor")

    # Truncated BPTT can cut the path to the initial carry even when its
    # update is the identity. A non-sequence would still receive gradients.
    implicit_sit_sot_idxs = []
    invariant_idxs = []
    for i in tensor_carry_idxs:
        if (
            truncate_gradient == -1
            and update_flat_inner[i] is init_flat_inner_with_shifts[i]
        ):
            invariant_idxs.append(i)
        else:
            implicit_sit_sot_idxs.append(i)

    # Keep the loop's input dependencies if it would otherwise have no outputs.
    if not ys_flat_inner and len(invariant_idxs) == len(init_flat):
        implicit_sit_sot_idxs, invariant_idxs = invariant_idxs, []

    # Get inputs aligned for Scan and unpack ShiftedArgs
    scan_inner_inputs, _ = flatten_tree(
        (
            [
                s.x if isinstance(s, InnerShiftedArg) else s
                for s in xs_flat_inner_with_shifts
            ],
            [
                cast(InnerShiftedArg, init_flat_inner_with_shifts[idx]).x
                for idx in mit_sot_idxs
            ],
            [
                cast(InnerShiftedArg, init_flat_inner_with_shifts[idx]).x
                for idx in sit_sot_idxs
            ],
            [init_flat_inner_with_shifts[idx] for idx in implicit_sit_sot_idxs],
            [init_flat_inner_with_shifts[idx] for idx in untraced_sit_sot_idxs],
            [init_flat_inner_with_shifts[idx] for idx in invariant_idxs],
        )
    )
    # For steps like `return x, x`, Scan already stores x in the carry trace.
    # Only request separate nit-sots for the remaining ys.
    traced_idxs = mit_sot_idxs + sit_sot_idxs + implicit_sit_sot_idxs
    traced_updates = [update_flat_inner[idx] for idx in traced_idxs]
    reused_updates = set(ys_flat_inner).intersection(traced_updates)
    nit_sots = [y for y in ys_flat_inner if y not in reused_updates]

    scan_inner_outputs: Sequence[Variable]
    scan_inner_outputs, _ = flatten_tree(
        (
            traced_updates,
            nit_sots,
            [update_flat_inner[idx] for idx in untraced_sit_sot_idxs],
            break_cond_inner,
        ),
        subsume_none=True,
    )

    constants = additional_graph_inputs(scan_inner_outputs, scan_inner_inputs)
    inner_constants = [c.type() for c in constants]
    if inner_constants:
        # These constants belong to the outer graph, we need to remake inner outputs using dummies
        scan_inner_inputs = (*scan_inner_inputs, *inner_constants)
        scan_inner_outputs = graph_replace(
            scan_inner_outputs,
            replace=tuple(zip(constants, inner_constants)),
            strict=True,
        )

    # Now build Scan Op
    mit_sot_inits = [cast(ShiftedArg, init_flat[idx]) for idx in mit_sot_idxs]
    info = ScanInfo(
        n_seqs=sum(
            len(x.by) if isinstance(x, InnerShiftedArg) else 1
            for x in xs_flat_inner_with_shifts
        ),
        mit_mot_in_slices=(),
        mit_mot_out_slices=(),
        mit_sot_in_slices=tuple(carry.by for carry in mit_sot_inits),
        sit_sot_in_slices=((-1,),) * (len(sit_sot_idxs) + len(implicit_sit_sot_idxs)),
        n_untraced_sit_sot=len(untraced_sit_sot_idxs),
        n_nit_sot=len(nit_sots),
        n_non_seqs=len(invariant_idxs) + len(inner_constants),
        as_while=break_cond_inner is not None,
    )

    scan_op = Scan(
        list(scan_inner_inputs),
        list(scan_inner_outputs),
        info,
        truncate_gradient=truncate_gradient,
        name=name,
        strict=True,
    )

    # Create outer sequences (learning about their length as we go)
    outer_sequences = []
    sequences_lengths = []
    for x in xs_flat:
        if isinstance(x, ShiftedArg):
            maxtap = max(x.by)
            sequences_lengths.append(x.x.shape[0] - maxtap)
            for start in x.by:
                end = None if start == maxtap else -(maxtap - start)
                outer_sequences.append(x.x[start:end])
        else:
            assert isinstance(x, TensorVariable)
            sequences_lengths.append(x.shape[0])
            outer_sequences.append(x)

    if length is not None:
        n_steps = as_tensor(length)
    elif sequences_lengths:
        n_steps = reduce(minimum, sequences_lengths)
    else:
        raise ValueError("length must be provided when there are no xs")
    if n_steps.ndim != 0 or not n_steps.dtype.startswith(("int", "uint")):
        raise TypeError("length must be a scalar integer")
    n_steps = n_steps.astype("int64")

    # Scan rewrites and the pullback assume each sequence has exactly n_steps rows.
    # All offsets of a single sequence already have the same inferred length.
    if length is not None or len(xs_flat) > 1:
        outer_sequences = [seq[:n_steps] for seq in outer_sequences]

    # Build outer input traces with as many entries as n_steps + lags
    mit_sot_outer_inputs = [
        expand_empty(carry.x[: -min(carry.by)], n_steps) for carry in mit_sot_inits
    ]
    sit_sot_outer_inputs = [
        expand_empty(cast(ShiftedArg, init_flat[idx]).x[:1], n_steps)
        for idx in sit_sot_idxs
    ]
    implicit_sit_sot_outer_inputs = [
        expand_empty(cast(TensorVariable, init_flat[idx])[None], n_steps)
        for idx in implicit_sit_sot_idxs
    ]
    untraced_sit_sot_outer_inputs = [init_flat[idx] for idx in untraced_sit_sot_idxs]

    scan_outer_inputs, _ = flatten_tree(
        (
            n_steps,
            outer_sequences,
            mit_sot_outer_inputs,
            sit_sot_outer_inputs,
            implicit_sit_sot_outer_inputs,
            untraced_sit_sot_outer_inputs,
            ((n_steps,) * info.n_nit_sot),
            [init_flat[idx] for idx in invariant_idxs],
            constants,
        )
    )
    scan_outputs = scan_op(*scan_outer_inputs, return_list=True)

    # Keep the entire history window, including gaps between requested offsets.
    final_flat = init_flat.copy()
    traces = scan_op.outer_mitsot_outs(scan_outputs) + scan_op.outer_sitsot_outs(
        scan_outputs
    )
    reused_ys = {}
    for idx, update, trace in zip(traced_idxs, traced_updates, traces, strict=True):
        init_i = init_flat[idx]
        if isinstance(init_i, ShiftedArg):
            final_flat[idx] = ShiftedArg(trace[init_i.by[0] :], init_i.by)
        else:
            final_flat[idx] = trace[-1]
        if update in reused_updates:
            history = -init_i.by[0] if isinstance(init_i, ShiftedArg) else 1
            reused_ys[update] = trace[history:]
    for idx, value in zip(
        untraced_sit_sot_idxs,
        scan_op.outer_untraced_sit_sot_outs(scan_outputs),
        strict=True,
    ):
        final_flat[idx] = value
    final = unflatten_tree(final_flat, init_tree)

    # Restore ys in leaf order. Repeated carry updates share the same slice
    # and only the other leaves consume a nit-sot output.
    stacked = iter(scan_op.outer_nitsot_outs(scan_outputs))
    ys = unflatten_tree(
        (reused_ys[y] if y in reused_ys else next(stacked) for y in ys_flat_inner),
        y_tree,
    )

    return final, ys


def map(f, xs, *, length=None, **kwargs):
    """Apply a function to independent slices and stack its results.

    Parameters
    ----------
    f : callable
        Called once with a symbolic slice of ``xs``. Return a tensor or a tree
        of tensors. External symbolic variables are captured as in :func:`loop`.
    xs : tree
        A sequence or tree of sequences, optionally using :func:`shift`.
        The function receives a single argument with the same structure.
    length : scalar integer, optional
        Number of slices to process. Defaults to the shortest available sequence.
    **kwargs
        Additional options passed to :func:`loop` (``name`` and ``truncate_gradient``).

    Returns
    -------
    ys : tree
        The structure returned by ``f``, with each tensor stacked along a new
        leading axis.
    """
    _, ys = loop(lambda _, x: (None, f(x)), init=None, xs=xs, length=length, **kwargs)
    return ys
