from __future__ import annotations

import base64
import operator
import pickle
from collections.abc import Sequence
from typing import Any

import numba
import numpy as np
from llvmlite import ir
from numba import TypingError, types
from numba.core import cgutils
from numba.core.base import BaseContext
from numba.core.cgutils import get_item_pointer2
from numba.core.types.misc import NoneType
from numba.np import arrayobj

from pytensor import config
from pytensor.link.numba.dispatch._llvmlite_self_ref import (
    ensure_self_ref_metadata_support,
)
from pytensor.tensor.variable import TensorConstant


ensure_self_ref_metadata_support()


def encode_literals(literals: Sequence) -> str:
    return base64.encodebytes(pickle.dumps(literals)).decode()


def static_output_shape(output, batch_ndim, size=None):
    """Return the output shape for code generation, with ``None`` for runtime lengths."""
    # For nonempty core shapes, keep both batch and core lengths dynamic.
    # Specializing these loops showed little speedup and reduced cache reuse.
    if output.ndim != batch_ndim:
        return (None,) * output.ndim

    shape = output.type.shape
    if size is None:
        return shape
    # An explicit draw size takes precedence over the inferred shape.
    if isinstance(size, TensorConstant):
        values = tuple(size.data.tolist())
        if all(
            dim is None or dim == value
            for dim, value in zip(shape, values, strict=True)
        ):
            return values
    return (None,) * output.ndim


def _jit_options() -> dict[str, Any]:
    """Jit options for the overloads that call `_vectorized`.

    A function, not a constant, so that `fastmath` follows `config.numba__fastmath`
    when the overload is defined, as in `numba_njit`.
    """
    return {
        "fastmath": {
            "arcp",  # Allow Reciprocal
            "contract",  # Allow floating-point contraction
            "afn",  # Approximate functions
            "reassoc",
            "nsz",  # TODO Do we want this one?
        }
        if config.numba__fastmath
        else False,
        "no_cpython_wrapper": True,
        "no_cfunc_wrapper": True,
    }


def _decode_literal(val, name):
    if not isinstance(val, types.Literal):
        raise TypingError(f"{name} must be literal.")
    return pickle.loads(base64.decodebytes(val.literal_value.encode()))


def _compute_idx_load_axes(indexed_inputs, indexed_outputs, idx_ndims):
    """Compute which loop dimensions load each index array.

    For a 1-D index on axis A this is ``(A,)``; for a 2-D index ``(A, A+1)``.
    Multi-index groups (``x[idx_a, idx_b]``) share the group's minimum axis.

    Parameters
    ----------
    indexed_inputs : tuple of ((tuple[int, ...], int) | None)
        Per-index: (source input positions, source axis) or None.
    indexed_outputs : tuple of ((tuple[int, ...], int, tuple[str, ...]) | None)
        Per-index: (output positions, axis, per-output modes) or None.
    idx_ndims : tuple of int
        Number of dimensions of each index array.
    """
    n_indices = len(indexed_inputs)
    if n_indices == 0:
        return ()

    src_to_indices: dict = {}
    for k, entry in enumerate(indexed_inputs):
        if entry is not None:
            for src in entry[0]:
                src_to_indices.setdefault(src, []).append(k)
    for k, entry in enumerate(indexed_outputs):
        if entry is not None:
            for out_idx in entry[0]:
                src_to_indices.setdefault(("w", out_idx), []).append(k)

    parent = list(range(n_indices))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for indices in src_to_indices.values():
        for i in range(1, len(indices)):
            a, b = find(indices[0]), find(indices[i])
            if a != b:
                parent[a] = b

    group_min_axis: dict[int, int] = {}
    for k, entry in enumerate(indexed_inputs):
        if entry is not None:
            _, axis = entry
            root = find(k)
            group_min_axis[root] = min(group_min_axis.get(root, axis), axis)
    for k, entry in enumerate(indexed_outputs):
        if entry is not None:
            root = find(k)
            _, out_axis, _ = entry
            group_min_axis[root] = min(group_min_axis.get(root, out_axis), out_axis)

    # Indices in a group broadcast together right-aligned (NumPy semantics), so
    # a lower-ndim index occupies the trailing loop dims of the group's span,
    # whose width is the max ndim across the group.
    group_max_ndim: dict[int, int] = {}
    for k in range(n_indices):
        root = find(k)
        group_max_ndim[root] = max(group_max_ndim.get(root, 0), idx_ndims[k])

    load_axes = []
    for k in range(n_indices):
        root = find(k)
        end = group_min_axis[root] + group_max_ndim[root]
        load_axes.append(tuple(range(end - idx_ndims[k], end)))
    return tuple(load_axes)


def _core_slice_layout(full_layout, batch_bc_pattern):
    """Layout of a core slice (the trailing core dims at a fixed batch index).

    The core slice keeps the full array's layout when the array is C-contiguous (its
    trailing dims are contiguous) or when every batch dim is broadcastable: a size-1
    dim contributes a stride multiplier of 1, so it cannot make the core slice
    strided (``all(())`` is True, so the no-batch-dims case is covered too). A real
    (size > 1) batch dim in front of an F-/non-contiguous array's core dims makes the
    slice strided, so we fall back to the "any" layout — declaring it contiguous
    makes numba emit a contiguous load over a strided buffer and silently read the
    wrong elements.
    """
    if full_layout == "C" or all(batch_bc_pattern):
        return full_layout
    return "A"


def _compute_vectorized_types(
    input_types,
    input_bc_patterns,
    output_bc_patterns,
    output_dtypes,
    inplace_pattern,
    allow_core_scalar,
    core_shapes,
):
    """Compute core input/output types and return type for vectorized intrinsics."""
    batch_ndim = len(input_bc_patterns[0])

    if not all(isinstance(t, types.Array) for t in input_types):
        raise TypingError("Vectorized inputs must be arrays.")
    if not all(len(p) == batch_ndim for p in input_bc_patterns + output_bc_patterns):
        raise TypingError(
            "Vectorized broadcastable patterns must have the same length."
        )

    core_input_types = []
    for input_type, bc_pattern in zip(input_types, input_bc_patterns, strict=True):
        core_ndim = input_type.ndim - len(bc_pattern)
        if allow_core_scalar and core_ndim == 0:
            core_input_types.append(input_type.dtype)
        else:
            core_input_types.append(
                types.Array(
                    dtype=input_type.dtype,
                    ndim=core_ndim,
                    layout=_core_slice_layout(input_type.layout, bc_pattern),
                )
            )

    core_out_types = [
        types.Array(numba.from_dtype(np.dtype(dtype)), len(output_core_shape), "C")
        for dtype, output_core_shape in zip(output_dtypes, core_shapes, strict=True)
    ]

    out_types = [
        types.Array(
            numba.from_dtype(np.dtype(dtype)), batch_ndim + len(output_core_shape), "C"
        )
        for dtype, output_core_shape in zip(output_dtypes, core_shapes, strict=True)
    ]

    for output_idx, inp_idx in inplace_pattern:
        output_type = input_types[inp_idx]
        core_out_types[output_idx] = types.Array(
            dtype=output_type.dtype,
            ndim=output_type.ndim - batch_ndim,
            layout=output_type.layout,
        )
        out_types[output_idx] = output_type

    ret_type = types.Tuple(out_types)
    if len(output_dtypes) == 1:
        ret_type = ret_type.types[0]

    return core_input_types, core_out_types, out_types, ret_type


def _codegen_return_outputs(
    ctx, builder, sig, outputs, inplace_pattern, extra_incref=frozenset()
):
    """Generate LLVM IR to return output arrays, handling incref for inplace.

    Parameters
    ----------
    extra_incref : frozenset
        Additional output indices (e.g. indexed-update outputs) that alias an input
        buffer and need an incref before returning, beyond inplace outputs.
    """
    incref_set = set(dict(inplace_pattern).keys()) | set(extra_incref)

    if len(outputs) == 1:
        if incref_set:
            ctx.nrt.incref(builder, sig.return_type, outputs[0]._getvalue())
        return outputs[0]._getvalue()

    for idx in sorted(incref_set):
        ctx.nrt.incref(
            builder,
            sig.return_type.types[idx],
            outputs[idx]._getvalue(),
        )
    return ctx.make_tuple(
        builder, sig.return_type, [out._getvalue() for out in outputs]
    )


NO_INDEXED_INPUTS = encode_literals(((), ()))
NO_INDEXED_OUTPUTS = encode_literals(())
NO_REDUCE_OUTPUTS = encode_literals(())
NO_SIZE = None


def compute_itershape(
    ctx: BaseContext,
    builder: ir.IRBuilder,
    in_shapes: list[list[ir.Instruction]],
    broadcast_pattern: tuple[tuple[bool, ...], ...],
    size: list[ir.Value | None] | None,
):
    """Infer unknown loop lengths from the inputs and validate all known lengths."""
    one = ctx.get_constant(types.intp, 1)
    batch_ndim = len(broadcast_pattern[0])
    shape = [None] * batch_ndim if size is None else size
    for i in range(batch_ndim):
        for j, (bc, in_shape) in enumerate(
            zip(broadcast_pattern, in_shapes, strict=True)
        ):
            length = in_shape[i]
            if bc[i]:
                with builder.if_then(
                    builder.icmp_unsigned("!=", length, one), likely=False
                ):
                    msg = (
                        f"Vectorized input {j} is expected to have shape 1 in axis {i}"
                    )
                    ctx.call_conv.return_user_exc(builder, ValueError, (msg,))
            elif shape[i] is not None:
                with builder.if_then(
                    builder.icmp_unsigned("!=", length, shape[i]), likely=False
                ):
                    with builder.if_else(builder.icmp_unsigned("==", length, one)) as (
                        then,
                        otherwise,
                    ):
                        with then:
                            msg = (
                                f"Incompatible vectorized shapes for input {j} and axis {i}. "
                                f"Input {j} has shape 1, but is not statically "
                                "known to have shape 1, and thus not broadcastable."
                            )
                            ctx.call_conv.return_user_exc(builder, ValueError, (msg,))
                        with otherwise:
                            msg = f"Vectorized input {j} has an incompatible shape in axis {i}."
                            ctx.call_conv.return_user_exc(builder, ValueError, (msg,))
            else:
                shape[i] = length
        if shape[i] is None:
            shape[i] = one
    return shape


def make_outputs(
    ctx: numba.core.base.BaseContext,
    builder: ir.IRBuilder,
    iter_shape: tuple[ir.Instruction, ...],
    out_bc: tuple[tuple[bool, ...], ...],
    dtypes: tuple[Any, ...],
    inplace: tuple[tuple[int, int], ...],
    inputs: tuple[Any, ...],
    input_types: tuple[Any, ...],
    output_core_shapes: tuple,
    update_outputs: dict | None = None,
    reduce_identities: dict | None = None,
    scalar_outputs: frozenset[int] = frozenset(),
) -> tuple[list[ir.Value], list[types.Array]]:
    """Allocate output arrays for vectorized loop.

    ``update_outputs`` maps ``{output_idx: (array, array_type)}`` for outputs
    that reuse an indexed-write target buffer instead of being freshly allocated.

    ``reduce_identities`` maps ``{output_idx: identity_value}`` for reduction
    outputs.  Such outputs are freshly allocated (size 1 on the reduced axes, via
    their ``bc=True`` pattern) and pre-filled with the reduction identity so the
    accumulating store in the loop reduces into them correctly.

    ``scalar_outputs`` holds the indices of those reduction outputs whose buffer
    is statically a single element and does not escape; they go on the stack
    rather than the heap.
    """
    output_arrays = []
    output_arry_types = []
    one = ctx.get_constant(types.intp, 1)
    inplace_dict = dict(inplace)
    for i, (core_shape, bc, dtype) in enumerate(
        zip(output_core_shapes, out_bc, dtypes, strict=True)
    ):
        if update_outputs is not None and i in update_outputs:
            output_arrays.append(update_outputs[i][0])
            output_arry_types.append(update_outputs[i][1])
            continue
        if i in inplace_dict:
            output_arrays.append(inputs[inplace_dict[i]])
            output_arry_types.append(input_types[inplace_dict[i]])
            # We need to incref once we return the inplace objects
            continue
        dtype = numba.from_dtype(np.dtype(dtype))
        output_ndim = len(iter_shape) + len(core_shape)
        arrtype = types.Array(dtype, output_ndim, "C")
        output_arry_types.append(arrtype)
        # This is actually an internal numba function, I guess we could
        # call `numba.nd.unsafe.ndarray` instead?
        batch_shape = [
            length if not bc_dim else one
            for length, bc_dim in zip(iter_shape, bc, strict=True)
        ]
        shape = batch_shape + core_shape
        if i in scalar_outputs:
            # The epilogue reads this size-one array before returning a scalar,
            # so its data never escapes. NULL meminfo needs no NRT allocation.
            ll_dtype = ctx.get_data_type(dtype)
            data = cgutils.alloca_once(builder, ll_dtype)
            itemsize = ctx.get_constant(types.intp, ctx.get_abi_sizeof(ll_dtype))
            array = arrayobj.make_array(arrtype)(ctx, builder)
            arrayobj.populate_array(
                array,
                data=data,
                shape=[one] * output_ndim,
                strides=[itemsize] * output_ndim,
                itemsize=itemsize,
                meminfo=None,
            )
        else:
            array = arrayobj._empty_nd_impl(ctx, builder, arrtype, shape)
        if reduce_identities is not None and i in reduce_identities:
            # Pre-fill the freshly allocated (C-contiguous) buffer with the
            # reduction identity.  A flat scan over every element is valid
            # regardless of which axes are reduced, and seeds each kept-axis
            # accumulator cell (size-1 reduced axes included).
            nitems = ctx.get_constant(types.intp, 1)
            for dim_len in shape:
                nitems = builder.mul(nitems, dim_len)
            ident = ctx.get_constant(dtype, reduce_identities[i])
            # bool is an i1 value but stored as i8 in arrays; widen to the
            # buffer's element type so the store types match.
            elem_ty = array.data.type.pointee
            if ident.type != elem_ty:
                ident = builder.zext(ident, elem_ty)
            with cgutils.for_range(builder, nitems) as loop:
                builder.store(ident, builder.gep(array.data, [loop.index]))
        output_arrays.append(array)

    # If there is no inplace operation, we know that all output arrays
    # don't alias. Informing llvm can make it easier to vectorize.
    if not inplace and not update_outputs:
        arg = builder.function.args[0]
        arg.add_attribute("noalias")
    return output_arrays, output_arry_types


class _OutputSlice:
    """Provide an array view for the current iteration.

    Handle ordinary outputs, indexed writes, and reductions that
    ``_ScalarReduction`` and ``_PartialReduction`` cannot handle directly.

    ``__init__`` selects this iteration's output cell or core slice. ``write``
    emits ``out[...] = value`` or an in-place accumulation after the core call.
    ``finish`` commits a scalar-core write to the output buffer with alias
    metadata. Array-core writes reach the output directly. A 0-d view uses a
    stack slot so a core that accepts an output can also read and update it.
    The view has no MemInfo and is used only during that iteration. This is a
    code-generation helper, not a runtime object.
    """

    def __init__(
        self,
        typingctx,
        context,
        builder,
        output_type,
        output_ptr,
        core_shape,
        core_strides,
        size_type,
        alias_scope,
        noalias,
        update_mode,
    ):
        self.typingctx = typingctx
        self.context = context
        self.builder = builder
        self.output_ptr = output_ptr
        self.alias_scope = alias_scope
        self.noalias = noalias
        self.update_mode = update_mode

        core_ndim = len(core_shape)
        view_type = types.Array(
            dtype=output_type.dtype, ndim=core_ndim, layout=output_type.layout
        )
        self.view_type = view_type
        view = context.make_array(view_type)(context, builder)
        if core_ndim == 0:
            self.scratch = cgutils.alloca_once(builder, output_ptr.type.pointee)
            initial = builder.load(output_ptr)
            initial.set_metadata("alias.scope", alias_scope)
            initial.set_metadata("noalias", noalias)
            builder.store(initial, self.scratch)
            view_ptr = self.scratch
        else:
            self.scratch = None
            view_ptr = output_ptr

        itemsize = context.get_abi_sizeof(context.get_data_type(output_type.dtype))
        context.populate_array(
            view,
            data=builder.bitcast(view_ptr, view.data.type),
            shape=cgutils.pack_array(builder, core_shape, ty=size_type),
            strides=cgutils.pack_array(builder, core_strides, ty=size_type),
            itemsize=context.get_constant(types.intp, itemsize),
            meminfo=None,
        )
        self.value = view._getvalue()

    def write(self, value, value_type):
        """Use Numba's typed array lowering to store or accumulate a core result."""
        view_type = self.view_type
        mode = self.update_mode
        if mode is None:
            op = operator.setitem
            arg_types = (view_type, types.ellipsis, value_type)
            args = (
                self.value,
                ir.Constant(self.context.get_value_type(types.ellipsis), None),
                value,
            )
        elif mode in {"Maximum", "Minimum"}:
            op = np.maximum if mode == "Maximum" else np.minimum
            arg_types = (view_type, value_type, view_type)
            args = (self.value, value, self.value)
        else:
            op = {
                "Add": operator.iadd,
                "Mul": operator.imul,
                "AND": operator.iand,
                "OR": operator.ior,
                "XOR": operator.ixor,
            }[mode]
            arg_types = (view_type, value_type)
            args = (self.value, value)

        fn_type = self.typingctx.resolve_value_type(op)
        call_sig = fn_type.get_call_type(self.typingctx, arg_types, {})
        result = self.context.get_function(fn_type, call_sig)(self.builder, args)
        if mode is not None:
            # In-place lowerings return an array value; its result reference is
            # no longer needed after the output view has been updated.
            self.context.nrt.decref(self.builder, call_sig.return_type, result)

    def finish(self):
        """Copy a scalar core's scratch value to the output after the core call."""
        if self.scratch is not None:
            value = self.builder.load(self.scratch)
            store = self.builder.store(value, self.output_ptr)
            store.set_metadata("alias.scope", self.alias_scope)
            store.set_metadata("noalias", self.noalias)


class _ScalarReduction:
    """Accumulate a single result across iterations and store it after the loop.

    The result can be a scalar or a size-one tensor. For reductions that
    update different output elements during the loop, see ``_PartialReduction``.

    Numba creates one helper per eligible output at compile time.
    ``__init__`` emits the identity initialization before the loop, ``write``
    emits the loop-body update, and ``finish`` emits the final store after
    the loop. The generated code is equivalent to::

        acc = identity
        for index in fused_iteration:
            value = core_scalar(inputs_at(index))
            acc = reduce(acc, cast(value, accumulator_dtype))
        output.data[0] = acc

    The accumulator is an LLVM stack slot, which optimization can promote to
    a loop-carried scalar value. It does not own an NRT allocation.
    """

    def __init__(
        self,
        context,
        builder,
        output,
        output_type,
        op_name,
        identity,
        alias_scope,
        noalias,
    ):
        """Emit the identity initialization before the fused loop."""
        self.context = context
        self.builder = builder
        self.output = output
        self.dtype = output_type.dtype
        self.op_name = op_name
        self.alias_scope = alias_scope
        self.noalias = noalias
        self.accumulator = cgutils.alloca_once(
            builder, context.get_value_type(self.dtype)
        )
        builder.store(context.get_constant(self.dtype, identity), self.accumulator)

    def write(self, value, value_type):
        """Emit one loop-body update from a scalar core result."""
        value = self.context.cast(self.builder, value, value_type, self.dtype)
        current = self.builder.load(self.accumulator)
        updated = combine_scalar_reduction(
            self.builder, self.op_name, self.dtype, current, value
        )
        self.builder.store(updated, self.accumulator)

    def finish(self):
        """Emit the single post-loop store into the output array."""
        value = self.builder.load(self.accumulator)
        data_value = self.context.data_model_manager[self.dtype].as_data(
            self.builder, value
        )
        store = self.builder.store(data_value, self.output.data)
        store.set_metadata("alias.scope", self.alias_scope)
        store.set_metadata("noalias", self.noalias)


class _PartialReduction:
    """Load, update, and store one output element per iteration.

    This shares scalar arithmetic with ``_ScalarReduction``. The output buffer
    holds the running totals and is prefilled with the identity. Indexed
    increments go through ``_OutputSlice``.

    Both methods emit code inside the loop::

        for index in fused_iteration:
            cell = output_index(index)
            acc = output[cell]
            value = core_scalar(inputs_at(index))
            output[cell] = reduce(acc, cast(value, accumulator_dtype))
    """

    def __init__(
        self, context, builder, output_ptr, dtype, op_name, alias_scope, noalias
    ):
        self.context = context
        self.builder = builder
        self.output_ptr = output_ptr
        self.dtype = dtype
        self.op_name = op_name
        self.alias_scope = alias_scope
        self.noalias = noalias
        self.model = context.data_model_manager[dtype]

        data = builder.load(output_ptr)
        data.set_metadata("alias.scope", alias_scope)
        data.set_metadata("noalias", noalias)
        if isinstance(dtype, types.Boolean):
            # Only the identity and our own 0/1 stores reach this buffer.
            # Truncating instead of comparing against zero lets LLVM keep
            # the reduction in i1. Arbitrary input bytes still need the comparison.
            self.current = builder.trunc(data, ir.IntType(1))
        else:
            self.current = self.model.from_data(builder, data)

    def write(self, value, value_type):
        """Combine the scalar core result with the loaded value and store it."""
        value = self.context.cast(self.builder, value, value_type, self.dtype)
        updated = combine_scalar_reduction(
            self.builder, self.op_name, self.dtype, self.current, value
        )
        data = self.model.as_data(self.builder, updated)
        store = self.builder.store(data, self.output_ptr)
        store.set_metadata("alias.scope", self.alias_scope)
        store.set_metadata("noalias", self.noalias)


class _CoreCall:
    """Emit one core call and route its results to the output handlers.

    This is a code-generation helper, so its methods run once while Numba
    builds the loop body. A core either writes into the supplied output views
    or returns values. For returned values, ``emit`` calls each handler's
    ``write`` method and releases the core's owned array results after their
    data has been stored. ``emit`` then commits any 0-d output scratch slots.
    The handlers emit LLVM into the surrounding loop.
    """

    def __init__(
        self,
        context,
        builder,
        core_func,
        core_signature,
        handles_out,
        output_handlers,
    ):
        self.context = context
        self.builder = builder
        self.core_signature = core_signature
        self.handles_out = handles_out
        self.codegen = context.get_function(core_func, core_signature)
        self.output_handlers = output_handlers
        if handles_out:
            if any(isinstance(out, _ScalarReduction) for out in output_handlers):
                raise TypingError("An output-handling core cannot return scalars")
        else:
            return_type = core_signature.return_type
            if isinstance(return_type, types.List | types.ListType):
                raise TypingError(
                    "Vectorized cores must return a tuple of outputs instead of a list"
                )
            self.value_types = (
                return_type.types
                if isinstance(return_type, types.BaseTuple)
                else (return_type,)
            )
            if len(self.value_types) != len(output_handlers):
                raise TypingError("Core result count does not match vectorized outputs")

    def emit(self, constant_inputs, input_vals):
        """Emit the core call and any output writes in the current iteration."""
        signature = self.core_signature
        args = [*constant_inputs, *input_vals]
        if self.handles_out:
            args.extend(out.value for out in self.output_handlers)
        for i, arg_type in enumerate(signature.args):
            if isinstance(arg_type, types.StarArgTuple | types.StarArgUniTuple):
                args[i:] = [self.context.make_tuple(self.builder, arg_type, args[i:])]
                break

        result = self.codegen(self.builder, args)
        if not self.handles_out:
            return_type = signature.return_type
            values = (
                cgutils.unpack_tuple(self.builder, result, len(self.value_types))
                if isinstance(return_type, types.BaseTuple)
                else (result,)
            )
            for writer, value, value_type in zip(
                self.output_handlers, values, self.value_types, strict=True
            ):
                writer.write(value, value_type)
            self.context.nrt.decref(self.builder, return_type, result)

        for output in self.output_handlers:
            if isinstance(output, _OutputSlice):
                output.finish()


def make_loop_call(
    typingctx,
    context: numba.core.base.BaseContext,
    builder: ir.IRBuilder,
    core_func: Any,
    core_signature: types.FunctionType,
    core_handles_out: bool,
    iter_shape: tuple[ir.Instruction, ...],
    constant_inputs: tuple[ir.Instruction, ...],
    inputs: tuple[ir.Instruction, ...],
    outputs: tuple[ir.Instruction, ...],
    input_bc: tuple[tuple[bool, ...], ...],
    output_bc: tuple[tuple[bool, ...], ...],
    input_types: tuple[Any, ...],
    output_types: tuple[Any, ...],
    core_scalar: bool = True,
    input_read_spec: tuple[tuple[tuple[int, int], ...] | None, ...] | None = None,
    idx_arrays: list | None = None,
    idx_arrays_type: tuple | None = None,
    idx_load_axes: tuple[tuple[int, ...], ...] | None = None,
    idx_bc: tuple[tuple[bool, ...], ...] | None = None,
    output_write_spec: tuple[tuple[tuple[int, int], ...] | None, ...] | None = None,
    inplace: tuple[tuple[int, int], ...] = (),
    *,
    scalar_reductions: dict[int, tuple[str, Any]],
    partial_reductions: dict[int, str],
    output_updates: dict[int, str],
):
    safe = (False, False)

    n_outputs = len(outputs)

    # Scoped noalias metadata: input loads and output stores are tagged with
    # alias scopes so LLVM can disambiguate them without runtime overlap checks
    # (and without loop versioning). Inputs share one scope (their loads never
    # conflict with each other) while each output gets its own, so that every
    # access can claim noalias against all buffers it is guaranteed not to
    # overlap: PyTensor guarantees distinct output buffers, and that inputs
    # don't alias outputs *except* for an input destroyed by an inplace output.
    # Loads of a destroyed input are tagged with its output's scope instead:
    # they stay MayAlias with that output's stores (LLVM resolves the exact
    # overlap through pointer identity, since the output reuses the input's
    # array struct) yet are still disambiguated from every other buffer.
    mod = builder.module
    domain = mod.add_metadata([], self_ref=True)
    input_scope = mod.add_metadata([domain], self_ref=True)
    output_scopes = [
        mod.add_metadata([domain], self_ref=True) for _ in range(n_outputs)
    ]
    input_scope_set = mod.add_metadata([input_scope])
    output_scope_set = mod.add_metadata(output_scopes)
    out_alias_sets = [mod.add_metadata([scope]) for scope in output_scopes]
    out_noalias_sets = [
        mod.add_metadata([input_scope, *(s for s in output_scopes if s is not scope)])
        for scope in output_scopes
    ]
    destroyed_inputs = {in_idx: out_idx for out_idx, in_idx in inplace}

    # The aliasing data only holds for a function call. Unless we say
    # otherwise, llvm would assume that this also holds inside a loop
    # where the code is inlined.
    scope_decl = cgutils.get_or_insert_function(
        mod,
        ir.FunctionType(ir.VoidType(), [ir.MetaDataType()]),
        "llvm.experimental.noalias.scope.decl",
    )
    for scope_set in (input_scope_set, *out_alias_sets):
        builder.call(scope_decl, [scope_set])

    zero = context.get_constant(types.intp, 0)

    # These accumulators carry reduced values in scalar slots while the common
    # loop below still handles input indexing and alias metadata.
    scalar_accumulators = {
        i: _ScalarReduction(
            context,
            builder,
            outputs[i],
            output_types[i],
            op_name,
            identity,
            out_alias_sets[i],
            out_noalias_sets[i],
        )
        for i, (op_name, identity) in scalar_reductions.items()
    }

    def _wrap_negative_index(idx_val, dim_size, signed):
        """Wrap a negative index by adding the dimension size: idx + size if idx < 0.

        Only emits the branch for signed index dtypes; unsigned indices are
        returned as-is since they cannot be negative.
        """
        if not signed:
            return idx_val
        is_neg = builder.icmp_signed("<", idx_val, zero)
        wrapped = builder.add(idx_val, dim_size)
        return builder.select(is_neg, wrapped, idx_val)

    # Open one loop per iteration dimension. In the array-output path,
    # reduction outputs carry ``bc=True`` on reduced axes, so all iterations
    # update the same output cell.
    loop_stack = []
    loops = []
    for length in iter_shape:
        loop = cgutils.for_range(builder, length)
        loop_stack.append(loop)
        loops.append(loop.__enter__())

    # Code in the inner most loop...
    loop_idxs = [loopval.index for loopval in loops]

    # Load indirect indices from all index arrays (1-D vectors).
    indirect_idxs = []
    if idx_arrays is not None:
        assert idx_arrays_type is not None
        assert idx_load_axes is not None
        for idx_counter, (idx_arr, idx_arr_type, load_axes) in enumerate(
            zip(idx_arrays, idx_arrays_type, idx_load_axes)
        ):
            read_idxs = []
            for d, ax in enumerate(load_axes):
                is_bc = (
                    idx_bc[idx_counter][d]
                    if idx_bc and len(idx_bc[idx_counter]) > d
                    else False
                )
                read_idxs.append(zero if is_bc else loop_idxs[ax])
            ptr = get_item_pointer2(
                context,
                builder,
                idx_arr.data,
                cgutils.unpack_tuple(builder, idx_arr.shape),
                cgutils.unpack_tuple(builder, idx_arr.strides),
                idx_arr_type.layout,
                read_idxs,
                False,
                False,
            )
            val = builder.load(ptr)
            val.set_metadata("alias.scope", input_scope_set)
            val.set_metadata("noalias", output_scope_set)
            val = context.cast(builder, val, idx_arr_type.dtype, types.intp)
            indirect_idxs.append(val)

    # Load values from input arrays
    input_vals = []
    for input_i, (inp, inp_type, inp_bc) in enumerate(
        zip(inputs, input_types, input_bc, strict=True)
    ):
        spec = input_read_spec[input_i] if input_read_spec is not None else None
        n_indexed = len(spec) if spec else 0
        # n_indexed source axes are replaced by the index arrays' broadcast
        # loop dims.  n_index_loop_dims = max ndim of the index arrays in the
        # group (1 for 1D vectors, 2 for 2D matrices, etc.).
        if spec:
            assert idx_arrays_type is not None
            n_index_loop_dims = max(
                (idx_arrays_type[idx_k].ndim for idx_k, _ in spec), default=0
            )
        else:
            n_index_loop_dims = 0
        core_ndim = inp_type.ndim - len(inp_bc) - n_indexed + n_index_loop_dims

        if spec is not None:
            assert idx_arrays_type is not None
            indexed_axes = {src_axis: idx_k for idx_k, src_axis in spec}
            inp_shape = cgutils.unpack_tuple(builder, inp.shape)
            read_idx = []
            # result_dim is a cursor into the output loop dimensions.  It
            # advances by 1 for regular source dims, but jumps by the index
            # ndim for indexed dims (1-D idx → +1, 2-D mat → +2).
            # idxs[result_dim] selects which loop counter loads each dim.
            #
            # Ex 1: z = x[idx] + y — x(5,3), idx(4,), y(4,3) → z(4,3)
            #   output loops: i over 4, j over 3
            #   x (indexed on axis 0):        result_dim
            #     src 0 → indexed, use idx[i]     0 (+1) → 1
            #     src 1 → loop counter j           1 (+1) → 2
            #     loads as: x[idx[i], j]
            #   y (not indexed):
            #     loads as: y[i, j]
            #
            # Ex 2: z = x[mat] — x(5,3), mat(2,4) → z(2,4,3)
            #   output loops: i over 2, j over 4, k over 3
            #   x (indexed on axis 0, 2-D index): result_dim
            #     src 0 → indexed, use mat[i,j]    0 (+2) → 2
            #     src 1 → loop counter k            2 (+1) → 3
            #     loads as: x[mat[i,j], k]
            #
            # Ex 3: z = x[:, idx] — x(3,5,2), idx(4,) on axis 1 → z(3,4,2)
            #   output loops: i over 3, j over 4, k over 2
            #   x (indexed on axis 1):            result_dim
            #     src 0 → loop counter i            0 (+1) → 1
            #     src 1 → indexed, use idx[j]      1 (+1) → 2
            #     src 2 → loop counter k            2 (+1) → 3
            #     loads as: x[i, idx[j], k]
            result_dim = 0
            for src_dim in range(inp_type.ndim):
                if src_dim in indexed_axes:
                    idx_k = indexed_axes[src_dim]
                    idx_val = _wrap_negative_index(
                        indirect_idxs[idx_k],
                        inp_shape[src_dim],
                        signed=idx_arrays_type[idx_k].dtype.signed,
                    )
                    read_idx.append(idx_val)
                    if src_dim == max(indexed_axes):
                        result_dim += n_index_loop_dims
                elif result_dim < len(inp_bc):
                    read_idx.append(
                        zero if inp_bc[result_dim] else loop_idxs[result_dim]
                    )
                    result_dim += 1
                else:
                    read_idx.append(zero)
                    result_dim += 1
        else:
            read_idx = [
                zero if bc else idx for idx, bc in zip(loop_idxs, inp_bc, strict=True)
            ] + [zero] * core_ndim

        read_ptr = get_item_pointer2(
            context,
            builder,
            inp.data,
            cgutils.unpack_tuple(builder, inp.shape),
            cgutils.unpack_tuple(builder, inp.strides),
            inp_type.layout,
            read_idx,
            *safe,
        )
        if core_scalar and core_ndim == 0:
            # Retrieve scalar item at index
            read_val = builder.load(read_ptr)
            destination = destroyed_inputs.get(input_i)
            if destination is None:
                read_val.set_metadata("alias.scope", input_scope_set)
                read_val.set_metadata("noalias", output_scope_set)
            else:
                read_val.set_metadata("alias.scope", out_alias_sets[destination])
                read_val.set_metadata("noalias", out_noalias_sets[destination])
        else:
            # Retrieve array item at index
            # This is a streamlined version of Numba's `GUArrayArg.load`.
            # Layout must match the core type resolved in `_compute_vectorized_types`
            # (see `_core_slice_layout`): the core slice of an F/non-contiguous array
            # is strided, so it cannot claim a contiguous layout.
            read_array_type = types.Array(
                dtype=inp_type.dtype,
                ndim=core_ndim,
                layout=_core_slice_layout(inp_type.layout, inp_bc),
            )
            read_array = context.make_array(read_array_type)(context, builder)
            core_shape = cgutils.unpack_tuple(builder, inp.shape)[
                inp_type.ndim - core_ndim :
            ]
            core_strides = cgutils.unpack_tuple(builder, inp.strides)[
                inp_type.ndim - core_ndim :
            ]
            itemsize = context.get_abi_sizeof(context.get_data_type(inp_type.dtype))
            context.populate_array(
                read_array,
                # TODO whey do we need to bitcast?
                data=builder.bitcast(read_ptr, read_array.data.type),
                shape=core_shape,
                strides=core_strides,
                itemsize=context.get_constant(types.intp, itemsize),
                # TODO what is meminfo about?
                meminfo=None,
            )
            read_val = read_array._getvalue()

        input_vals.append(read_val)

    # Only the remaining handlers need an output address for this iteration.
    output_handlers: list[
        _ScalarReduction | _PartialReduction | _OutputSlice | None
    ] = [scalar_accumulators.get(i) for i in range(n_outputs)]
    for output_i, (out, out_type, out_bc) in enumerate(
        zip(outputs, output_types, output_bc, strict=True)
    ):
        if output_handlers[output_i] is not None:
            continue
        core_ndim = out_type.ndim - len(out_bc)
        size_type = out.shape.type.element  # pyright: ignore[reportAttributeAccessIssue]
        output_shape = cgutils.unpack_tuple(builder, out.shape)  # pyright: ignore[reportAttributeAccessIssue]
        output_strides = cgutils.unpack_tuple(builder, out.strides)  # pyright: ignore[reportAttributeAccessIssue]

        # Same cursor logic as indexed reads (see read_idx above):
        # iterate over target dims, use indirect index for indexed axes,
        # loop counter for the rest.
        spec = output_write_spec[output_i] if output_write_spec is not None else None
        if spec is not None:
            assert idx_arrays_type is not None
            indexed_axes = {src_axis: idx_k for idx_k, src_axis in spec}
            n_indexed = len(indexed_axes)
            n_index_loop_dims = max(idx_arrays_type[idx_k].ndim for idx_k, _ in spec)
            # Multi-axis indexing: N indexed axes contribute max(idx.ndim)
            # loop dims, so the target can have more batch dims than the loop.
            n_target_batch = n_indexed + len(out_bc) - n_index_loop_dims
            target_core_ndim = out_type.ndim - n_target_batch
            write_idx = []
            result_dim = 0
            for tgt_dim in range(n_target_batch):
                if tgt_dim in indexed_axes:
                    idx_k = indexed_axes[tgt_dim]
                    idx_val = _wrap_negative_index(
                        indirect_idxs[idx_k],
                        output_shape[tgt_dim],
                        signed=idx_arrays_type[idx_k].dtype.signed,
                    )
                    write_idx.append(idx_val)
                    if tgt_dim == max(indexed_axes):
                        result_dim += n_index_loop_dims
                else:
                    write_idx.append(
                        zero if out_bc[result_dim] else loop_idxs[result_dim]
                    )
                    result_dim += 1
            write_idx += [zero] * target_core_ndim
        else:
            write_idx = [
                zero if bc else idx for idx, bc in zip(loop_idxs, out_bc, strict=True)
            ] + [zero] * core_ndim
        effective_core_ndim = target_core_ndim if spec is not None else core_ndim
        write_ptr = get_item_pointer2(
            context,
            builder,
            out.data,
            output_shape,
            output_strides,
            out_type.layout,
            write_idx,
            *safe,
        )
        if output_i in partial_reductions:
            output_handlers[output_i] = _PartialReduction(
                context,
                builder,
                write_ptr,
                out_type.dtype,
                partial_reductions[output_i],
                out_alias_sets[output_i],
                out_noalias_sets[output_i],
            )
            continue

        # Fall back to an array view for this output.
        core_shape = (
            output_shape[-effective_core_ndim:] if effective_core_ndim > 0 else []
        )
        core_strides = (
            output_strides[-effective_core_ndim:] if effective_core_ndim > 0 else []
        )
        output_handlers[output_i] = _OutputSlice(
            typingctx,
            context,
            builder,
            out_type,
            write_ptr,
            core_shape,
            core_strides,
            size_type,
            out_alias_sets[output_i],
            out_noalias_sets[output_i],
            output_updates.get(output_i),
        )

    _CoreCall(
        context,
        builder,
        core_func,
        core_signature,
        core_handles_out,
        output_handlers,
    ).emit(constant_inputs, input_vals)

    # Close the loops
    for loop in loop_stack[::-1]:
        loop.__exit__(None, None, None)

    for accumulator in scalar_accumulators.values():
        accumulator.finish()


def _supports_scalar_reduction(op_name: str, dtype: Any) -> bool:
    if op_name in {"AND", "OR", "XOR"}:
        return isinstance(dtype, types.Integer | types.Boolean)
    if op_name in {"Add", "Mul"}:
        return isinstance(dtype, types.Integer | types.Float)
    if op_name in {"Maximum", "Minimum"}:
        return isinstance(dtype, types.Integer | types.Float)
    return False


def combine_scalar_reduction(builder, op_name, dtype, left, right):
    if op_name == "Add":
        return (
            builder.fadd(left, right)
            if isinstance(dtype, types.Float)
            else builder.add(left, right)
        )
    elif op_name == "Mul":
        return (
            builder.fmul(left, right)
            if isinstance(dtype, types.Float)
            else builder.mul(left, right)
        )
    elif op_name == "AND":
        return builder.and_(left, right)
    elif op_name == "OR":
        return builder.or_(left, right)
    elif op_name == "XOR":
        return builder.xor(left, right)
    elif op_name in {"Maximum", "Minimum"}:
        if isinstance(dtype, types.Float):
            # Expose the NaN-propagating reduction to LLVM's loop vectorizer.
            name = "llvm.maximum" if op_name == "Maximum" else "llvm.minimum"
            ty = left.type
            fn = builder.module.declare_intrinsic(
                name, [ty], ir.FunctionType(ty, [ty, ty])
            )
            return builder.call(fn, [left, right])
        elif isinstance(dtype, types.Integer):
            comparison = "<" if op_name == "Maximum" else ">"
            if dtype.signed:
                choose_right = builder.icmp_signed(comparison, left, right)
            else:
                choose_right = builder.icmp_unsigned(comparison, left, right)
            return builder.select(choose_right, right, left)
        else:
            raise TypeError(f"Unsupported dtype {dtype} for {op_name} reduction")
    else:
        raise NotImplementedError(f"Unsupported scalar reduction {op_name}")


@numba.extending.intrinsic(prefer_literal=True)
def _vectorized(
    typingctx,
    core_func,
    input_bc_patterns,
    output_bc_patterns,
    output_dtypes,
    inplace_pattern,
    allow_core_scalar,
    constant_inputs_types,
    outer_input_types,
    output_shapes,
    core_shape_types,
    size_type,
    indexed_inputs,
    indexed_outputs,
    reduce_outputs,
    core_handles_out,
):
    """Vectorized intrinsic with optional indirect indexing for reads and writes.

    For indexed operations, outer inputs are ordered as
    ``[core_inputs..., idx_0, idx_1, ..., write_target_0, ...]``.

    ``output_shapes`` gives the static batch and core dimensions before reductions
    or indexed writes. Unknown batch dimensions come from an explicit random
    draw size or from broadcasting the inputs. Unknown core dimensions come
    from the corresponding output's core shape vector.

    ``indexed_inputs`` groups core input positions by which index they
    read through: e.g. ``((0, 2), (1,))`` means idx_0 reads inputs 0 and 2,
    idx_1 reads input 1.  ``None`` entries are update-only indices (no reads).

    ``indexed_outputs`` has one entry per index array (same length as
    ``indexed_inputs``).  ``None`` means that index is not used for updates.
    ``((out_0, out_1), source_axis, (mode_0, mode_1))`` means that index updates
    each output with its corresponding mode, ``"set"`` or ``"inc"``.

    ``reduce_outputs`` lists ``(output_idx, identity, reducer, scalar_output)``
    entries. Reduced axes have ``bc=True``. The scalar_output flag tells the
    epilogue to return a native scalar.

    For non-indexed/non-reducing calls, these are ``()``.

    ``core_handles_out`` selects between a core that writes to supplied output
    views and a core that returns values for the loop to store or accumulate.
    """
    arg_types = [
        core_func,
        input_bc_patterns,
        output_bc_patterns,
        output_dtypes,
        inplace_pattern,
        allow_core_scalar,
        constant_inputs_types,
        outer_input_types,
        output_shapes,
        core_shape_types,
        size_type,
        indexed_inputs,
        indexed_outputs,
        reduce_outputs,
        core_handles_out,
    ]

    input_bc_patterns = _decode_literal(input_bc_patterns, "input_bc_patterns")
    output_bc_patterns = _decode_literal(output_bc_patterns, "output_bc_patterns")
    output_shapes = _decode_literal(output_shapes, "output_shapes")
    batch_ndim = len(input_bc_patterns[0])
    loop_shape = output_shapes[0][:batch_ndim]
    core_shapes = tuple(shape[batch_ndim:] for shape in output_shapes)
    output_dtypes = _decode_literal(output_dtypes, "output_dtypes")
    inplace_pattern = _decode_literal(inplace_pattern, "inplace_pattern")
    reduce_entries = _decode_literal(reduce_outputs, "reduce_outputs")
    indexed_inputs, idx_broadcastable = _decode_literal(
        indexed_inputs, "indexed_inputs"
    )
    indexed_outputs = _decode_literal(indexed_outputs, "indexed_outputs")

    if not isinstance(core_handles_out, types.Literal):
        raise TypingError("core_handles_out must be literal")
    core_handles_out = core_handles_out.literal_value
    output_updates = {}
    for entry in indexed_outputs:
        if entry is None:
            continue
        sources, _source_axis, modes = entry
        for out_idx, mode in zip(sources, modes, strict=True):
            if mode == "inc":
                output_updates[out_idx] = "Add"

    if not isinstance(allow_core_scalar, types.Literal):
        raise TypingError("allow_core_scalar must be literal.")
    allow_core_scalar = allow_core_scalar.literal_value

    # Count write targets (one per unique output index)
    write_out_idxs = set()
    for entry in indexed_outputs:
        if entry is not None:
            write_out_idxs.update(entry[0])
    n_write_targets = len(write_out_idxs)

    inplace_pattern = tuple(
        (out_idx, inp_idx)
        for out_idx, inp_idx in inplace_pattern
        if out_idx not in write_out_idxs
    )

    n_indices = len(indexed_inputs)
    n_core_inputs = len(outer_input_types) - n_indices - n_write_targets
    source_input_types = tuple(outer_input_types[i] for i in range(n_core_inputs))
    idx_types = tuple(outer_input_types[n_core_inputs + k] for k in range(n_indices))
    write_target_types = tuple(
        outer_input_types[n_core_inputs + n_indices + j] for j in range(n_write_targets)
    )

    idx_ndims = tuple(idx_types[k].ndim for k in range(n_indices))
    idx_load_axes = _compute_idx_load_axes(indexed_inputs, indexed_outputs, idx_ndims)

    # Aggregate per-input: which (idx_k, source_axis) pairs apply.
    read_spec_dict: dict[int, list[tuple[int, int]]] = {}
    for k, entry in enumerate(indexed_inputs):
        if entry is not None:
            sources, source_axis = entry
            for src in sources:
                read_spec_dict.setdefault(src, []).append((k, source_axis))
    input_read_spec = tuple(
        tuple(read_spec_dict[p]) if p in read_spec_dict else None
        for p in range(n_core_inputs)
    )

    # Build effective input types that match input_bc_patterns ndim.
    # For ND indices, the source ndim differs from the result ndim:
    # a 2-D index on 1 axis expands 1 source axis into 2 loop dims.
    input_types = []
    for p, src_type in enumerate(source_input_types):
        spec = input_read_spec[p]
        if spec is not None:
            n_indexed_axes = len(spec)
            n_index_loop_dims = max(idx_types[idx_k].ndim for idx_k, _ in spec)
            if n_indexed_axes != n_index_loop_dims:
                effective_ndim = src_type.ndim - n_indexed_axes + n_index_loop_dims
                input_types.append(
                    types.Array(src_type.dtype, effective_ndim, src_type.layout)
                )
            else:
                input_types.append(src_type)
        else:
            input_types.append(src_type)
    input_types = tuple(input_types)

    # Per-output: tuple of (idx_k, source_axis) pairs, or None.
    # Same format as input_read_spec.
    # indexed_outputs entries are (sources, source_axis, modes) or None.
    write_spec_dict: dict[int, list[tuple[int, int]]] = {}
    for k, entry in enumerate(indexed_outputs):
        if entry is None:
            continue
        sources, source_axis, _modes = entry
        for out_idx in sources:
            write_spec_dict.setdefault(out_idx, []).append((k, source_axis))
    # Write target buffers are appended to the outer inputs in ascending output
    # index order (see the rewriter's sorted(write_targets.items())), so the
    # target buffer index of an output is its rank among the write outputs.
    out_idx_to_write_target = {
        out_idx: target_idx
        for target_idx, out_idx in enumerate(sorted(write_spec_dict))
    }
    output_write_spec = tuple(
        tuple(write_spec_dict[p]) if p in write_spec_dict else None
        for p in range(len(output_bc_patterns))
    )

    core_input_types, core_out_types, out_types, ret_type = _compute_vectorized_types(
        input_types,
        input_bc_patterns,
        output_bc_patterns,
        output_dtypes,
        inplace_pattern,
        allow_core_scalar,
        core_shapes,
    )

    if out_idx_to_write_target:
        core_out_types = list(core_out_types)
        out_types = list(out_types)
        for out_idx, target_idx in out_idx_to_write_target.items():
            target_type = write_target_types[target_idx]
            out_types[out_idx] = target_type
            # Multi-axis indexing: N indexed axes contribute max(idx.ndim)
            # loop dims, so the target can have more batch dims than the loop.
            spec = output_write_spec[out_idx]
            if spec is not None:
                n_indexed = len(spec)
                n_index_loop_dims = max(idx_types[idx_k].ndim for idx_k, _ in spec)
                n_target_batch = n_indexed + batch_ndim - n_index_loop_dims
            else:
                n_target_batch = batch_ndim
            core_out_types[out_idx] = types.Array(
                dtype=target_type.dtype,
                ndim=target_type.ndim - n_target_batch,
                layout=target_type.layout,
            )
        out_types = tuple(out_types)
        core_out_types = tuple(core_out_types)

        if len(out_types) == 1:
            ret_type = out_types[0]
        else:
            ret_type = types.Tuple(out_types)

    # Choose the handler and where to put the identity for each reduction.
    scalar_outputs = frozenset(i for i, _, _, scalar in reduce_entries if scalar)
    scalar_reductions = {}
    partial_reductions = {}
    reduce_identities = {}
    inplace_outputs = {i for i, _ in inplace_pattern}
    for i, identity, reducer, _ in reduce_entries:
        can_use_scalar_arithmetic = (
            not core_handles_out
            and core_out_types[i].ndim == 0
            and i not in write_out_idxs
            and i not in inplace_outputs
            and _supports_scalar_reduction(reducer, out_types[i].dtype)
        )
        if can_use_scalar_arithmetic and all(output_bc_patterns[i]):
            # Only the accumulator needs initialization. It writes the output once.
            scalar_reductions[i] = (reducer, identity)
            continue

        # Both remaining handlers read the output on the first update.
        reduce_identities[i] = identity
        if can_use_scalar_arithmetic:
            partial_reductions[i] = reducer
        else:
            output_updates[i] = reducer

    sig = ret_type(*arg_types)

    write_idx_set = frozenset(
        k for k, entry in enumerate(indexed_outputs) if entry is not None
    )

    def codegen(ctx, builder, sig, args):
        [
            _,
            _,
            _,
            _,
            _,
            _,
            constant_inputs,
            outer_inputs,
            _,
            core_shape_vectors,
            size,
            _,
            _,
            _,
            _,
        ] = args

        constant_inputs = cgutils.unpack_tuple(builder, constant_inputs)
        all_outer = cgutils.unpack_tuple(builder, outer_inputs)

        def load_shape(static_shape, vector_type, vector):
            shape = []
            for i, length in enumerate(static_shape):
                if length is not None:
                    shape.append(ctx.get_constant(types.intp, length))
                elif isinstance(vector_type, NoneType):
                    shape.append(None)  # Infer from the inputs in compute_itershape.
                else:
                    getitem = ctx.get_function(
                        operator.getitem, vector_type.dtype(vector_type, types.intp)
                    )
                    value = getitem(builder, [vector, ctx.get_constant(types.intp, i)])
                    shape.append(
                        ctx.cast(builder, value, vector_type.dtype, types.intp)
                    )
            return shape

        size = load_shape(loop_shape, size_type, size)
        if core_shape_types:
            output_core_shapes = [
                load_shape(shape, typ, vector)
                for shape, typ, vector in zip(
                    core_shapes,
                    core_shape_types,
                    cgutils.unpack_tuple(builder, core_shape_vectors),
                    strict=True,
                )
            ]
        else:
            output_core_shapes = [[] for _ in core_shapes]

        # First n_core_inputs outer inputs are source arrays
        inputs = [
            arrayobj.make_array(source_input_types[i])(ctx, builder, all_outer[i])
            for i in range(n_core_inputs)
        ]
        in_shapes = [cgutils.unpack_tuple(builder, obj.shape) for obj in inputs]

        # Next n_indices inputs are index arrays
        idx_arrs = [
            arrayobj.make_array(idx_types[k])(
                ctx, builder, all_outer[n_core_inputs + k]
            )
            for k in range(n_indices)
        ]

        # Remaining inputs are write target buffers
        write_target_arrs = [
            arrayobj.make_array(write_target_types[j])(
                ctx, builder, all_outer[n_core_inputs + n_indices + j]
            )
            for j in range(len(write_target_types))
        ]

        idx_shapes = [
            cgutils.unpack_tuple(builder, idx_arrs[k].shape) for k in range(n_indices)
        ]

        one = ctx.get_constant(types.intp, 1)
        iter_shapes = list(in_shapes)
        iter_bc = list(input_bc_patterns)

        for p, spec in enumerate(input_read_spec):
            if spec is None:
                continue
            indexed_axes = {src_axis: idx_k for idx_k, src_axis in spec}
            n_index_loop_dims = max(idx_types[idx_k].ndim for idx_k, _ in spec)
            # An indexed input imposes no constraint on the loop dims produced by
            # its indices: those are pinned by the index arrays' own iter_shape
            # entries below.  Mark each such loop dim broadcastable and copy the
            # source shape for the non-indexed dims.
            max_axis = max(a for _, a in spec)
            new_shape = []
            new_bc = []
            src_d = 0
            idx_d = 0
            for loop_d in range(batch_ndim):
                if src_d in indexed_axes and idx_d < n_index_loop_dims:
                    new_shape.append(one)
                    new_bc.append(True)
                    idx_d += 1
                    if idx_d >= n_index_loop_dims:
                        src_d = max_axis + 1
                else:
                    new_shape.append(in_shapes[p][src_d])
                    new_bc.append(iter_bc[p][loop_d])
                    src_d += 1
            iter_shapes[p] = new_shape
            iter_bc[p] = tuple(new_bc)

        # Each index array participates in iter_shape validation.
        # Write indices can broadcast against each other, but if ALL write
        # indices on a given loop dim are bc=True, none constrains the loop
        # size.  Force bc=False in that case so compute_itershape requires
        # the index length to match the loop.
        write_all_bc = [True] * batch_ndim
        for k in range(n_indices):
            if k not in write_idx_set:
                continue
            for d, ax in enumerate(idx_load_axes[k]):
                if ax < batch_ndim:
                    idx_bc_on_d = (
                        idx_broadcastable[k][d]
                        if d < len(idx_broadcastable[k])
                        else False
                    )
                    if not idx_bc_on_d:
                        write_all_bc[ax] = False

        for k in range(n_indices):
            is_write = k in write_idx_set
            idx_shape_entry = [one] * batch_ndim
            bc_entry = [True] * batch_ndim
            for d, ax in enumerate(idx_load_axes[k]):
                if ax < batch_ndim and d < len(idx_shapes[k]):
                    idx_shape_entry[ax] = idx_shapes[k][d]
                idx_bc_on_d = (
                    idx_broadcastable[k][d] if d < len(idx_broadcastable[k]) else False
                )
                if is_write and idx_bc_on_d and write_all_bc[ax]:
                    idx_bc_on_d = False
                if ax < batch_ndim:
                    bc_entry[ax] = idx_bc_on_d
            iter_shapes.append(idx_shape_entry)
            iter_bc.append(tuple(bc_entry))

        iter_shape = compute_itershape(ctx, builder, iter_shapes, tuple(iter_bc), size)

        # Build update_outputs dict for make_outputs: out_idx -> (array, type)
        update_outputs_dict = (
            {
                out_idx: (
                    write_target_arrs[target_idx],
                    write_target_types[target_idx],
                )
                for out_idx, target_idx in out_idx_to_write_target.items()
            }
            if out_idx_to_write_target
            else None
        )

        outputs, output_types = make_outputs(
            ctx,
            builder,
            iter_shape,
            output_bc_patterns,
            output_dtypes,
            inplace_pattern,
            inputs,
            source_input_types,
            output_core_shapes,
            update_outputs=update_outputs_dict,
            reduce_identities=reduce_identities or None,
            scalar_outputs=scalar_outputs,
        )

        core_arg_types = [*constant_inputs_types, *core_input_types]
        if core_handles_out:
            core_arg_types.extend(core_out_types)
        core_signature = typingctx.resolve_function_type(core_func, core_arg_types, {})

        make_loop_call(
            typingctx,
            ctx,
            builder,
            core_func,
            core_signature,
            core_handles_out,
            iter_shape,
            constant_inputs,
            inputs,
            outputs,
            input_bc_patterns,
            output_bc_patterns,
            source_input_types,
            output_types,
            core_scalar=allow_core_scalar,
            input_read_spec=input_read_spec,
            idx_arrays=idx_arrs,
            idx_arrays_type=idx_types,
            idx_load_axes=idx_load_axes,
            idx_bc=idx_broadcastable,
            output_write_spec=output_write_spec,
            inplace=inplace_pattern,
            scalar_reductions=scalar_reductions,
            partial_reductions=partial_reductions,
            output_updates=output_updates,
        )

        return _codegen_return_outputs(
            ctx,
            builder,
            sig,
            outputs,
            inplace_pattern,
            extra_incref=frozenset(out_idx_to_write_target),
        )

    return sig, codegen
