# HERE LIE DRAGONS
# Useful links to make sense of all the numpy/xarray complexity
# https://numpy.org/devdocs//user/basics.indexing.html
# https://numpy.org/neps/nep-0021-advanced-indexing.html
# https://docs.xarray.dev/en/latest/user-guide/indexing.html
# https://tutorial.xarray.dev/intermediate/indexing/advanced-indexing.html
from itertools import chain
from typing import Literal

from pytensor.graph.basic import Apply, Variable
from pytensor.scalar.basic import discrete_dtypes
from pytensor.tensor.basic import as_tensor
from pytensor.tensor.subtensor import (
    BaseSubtensor,
    as_scalar_index_variable,
    flatten_index_variables,
    indices_from_subtensor,
    slice_static_length,
)
from pytensor.tensor.type_other import NoneTypeT
from pytensor.xtensor.basic import XOp, xtensor_from_tensor
from pytensor.xtensor.shape import broadcast
from pytensor.xtensor.type import XTensorType, as_xtensor, xtensor


def normalize_index(idx, indexed_dim: str):
    if idx is None or (isinstance(idx, Variable) and isinstance(idx.type, NoneTypeT)):
        raise TypeError(
            "XTensors do not support indexing with None (np.newaxis), use expand_dims instead"
        )
    if isinstance(idx, slice):
        return idx
    if (
        isinstance(idx, tuple)
        and len(idx) == 2
        and (
            isinstance(idx[0], str)
            or (
                isinstance(idx[0], tuple | list)
                and all(isinstance(d, str) for d in idx[0])
            )
        )
    ):
        # Special case for ("x", array) that xarray supports
        dim, idx = idx
        if isinstance(idx, Variable) and isinstance(idx.type, XTensorType):
            raise IndexError(
                f"Giving a dimension name to an XTensorVariable indexer is not supported: {(dim, idx)}. "
                "Use .rename() instead."
            )
        if isinstance(dim, str):
            dims = (dim,)
        else:
            dims = tuple(dim)
        idx = as_xtensor(as_tensor(idx), dims=dims)
    else:
        # Must be integer / boolean indices, we already counted for None and slices
        try:
            idx = as_xtensor(idx)
        except TypeError:
            idx = as_tensor(idx)
            if idx.type.ndim > 1:
                # Same error that xarray raises
                raise IndexError(
                    "Unlabeled multi-dimensional array cannot be used for indexing"
                )
            # This is implicitly an XTensorVariable with dim matching the indexed one
            idx = xtensor_from_tensor(idx, dims=(indexed_dim,)[: idx.type.ndim])

        if idx.type.dtype == "bool":
            if idx.type.ndim != 1:
                # xarray allaws `x[True]`, but I think it is a bug: https://github.com/pydata/xarray/issues/10379
                # Otherwise, it is always restricted to 1d boolean indexing arrays
                raise NotImplementedError(
                    "Only 1d boolean indexing arrays are supported"
                )
            if idx.type.dims != (indexed_dim,):
                raise IndexError(
                    "Boolean indexer should be unlabeled or on the same dimension to the indexed array. "
                    f"Indexer is on {idx.type.dims} but the target dimension is {indexed_dim}."
                )

            # Convert to nonzero indices
            idx = as_xtensor(idx.values.nonzero()[0], dims=idx.type.dims)

        elif idx.type.dtype not in discrete_dtypes:
            raise TypeError("Numerical indices must be integers or boolean")
    return idx


class Index(BaseSubtensor, XOp):
    __props__ = ("idx_list",)

    def make_node(self, x, *idxs):
        x = as_xtensor(x)
        idxs = list(idxs)
        for idx in self.idx_list:
            if isinstance(idx, slice):
                for position in (idx.start, idx.stop, idx.step):
                    if position is not None:
                        idxs[position] = as_scalar_index_variable(idxs[position])
        indices = indices_from_subtensor(idxs, self.idx_list)

        x_dims = x.type.dims
        x_shape = x.type.shape
        out_dims = []
        out_shape = []

        def combine_dim_info(idx_dim, idx_dim_shape):
            if idx_dim not in out_dims:
                # First information about the dimension length
                out_dims.append(idx_dim)
                out_shape.append(idx_dim_shape)
            else:
                # Dim already introduced in output by a previous index
                # Update static shape or raise if incompatible
                out_dim_pos = out_dims.index(idx_dim)
                out_dim_shape = out_shape[out_dim_pos]
                if out_dim_shape is None:
                    # We don't know the size of the dimension yet
                    out_shape[out_dim_pos] = idx_dim_shape
                elif idx_dim_shape is not None and idx_dim_shape != out_dim_shape:
                    raise IndexError(
                        f"Dimension of indexers mismatch for dim {idx_dim}"
                    )

        for i, idx in enumerate(indices):
            if isinstance(idx, slice):
                idx_dim = x_dims[i]
                idx_dim_shape = slice_static_length(idx, x_shape[i])
                combine_dim_info(idx_dim, idx_dim_shape)
            else:
                if idx.type.ndim == 0:
                    # Scalar index, dimension is dropped
                    continue

                assert isinstance(idx.type, XTensorType)

                idx_dims = idx.type.dims
                for idx_dim in idx_dims:
                    idx_dim_shape = idx.type.shape[idx_dims.index(idx_dim)]
                    combine_dim_info(idx_dim, idx_dim_shape)

        for dim_i, shape_i in zip(x_dims[len(indices) :], x_shape[len(indices) :]):
            # Add back any unindexed dimensions
            if dim_i not in out_dims:
                # If the dimension was not indexed, we keep it as is
                combine_dim_info(dim_i, shape_i)

        output = xtensor(dtype=x.type.dtype, shape=out_shape, dims=out_dims)
        return Apply(self, [x, *idxs], [output])

    def vectorize_node(self, node, new_x, *new_idxs, new_dim):
        # new_x may have dims in different order
        # we pair each pre-existing dim to the respective index
        # with new dims having simply a slice(None)
        old_x, *_ = node.inputs
        indices = indices_from_subtensor(new_idxs, self.idx_list)
        dims_to_idxs = dict(zip(old_x.dims, indices, strict=False))
        new_idxs = tuple(dims_to_idxs.get(dim, slice(None)) for dim in new_x.dims)
        return [index(new_x, *new_idxs)]


def index(x, *idxs):
    x = as_xtensor(x)
    if ellipses := [i for i, idx in enumerate(idxs) if idx is Ellipsis]:
        if len(ellipses) > 1:
            raise IndexError("an index can only have a single ellipsis ('...')")
        [i] = ellipses
        idxs = (*idxs[:i], *((slice(None),) * (x.ndim - len(idxs) + 1)), *idxs[i + 1 :])

    if len(idxs) > x.ndim:
        raise IndexError("Too many indices")

    # Remove trailing full slices. Starting at -1 gives idxs[:0] when all are full slices.
    last_useful_index = -1
    for i, idx in enumerate(idxs):
        if isinstance(idx, slice) and idx == slice(None):
            continue
        last_useful_index = i

    # Normalize the retained indices against their corresponding dimension names.
    indices = [
        normalize_index(idx, dim)
        for idx, dim in zip(idxs[: last_useful_index + 1], x.dims, strict=False)
    ]
    idx_list, idx_inputs = flatten_index_variables(indices)
    return Index(idx_list)(x, *idx_inputs)


class IndexUpdate(BaseSubtensor, XOp):
    __props__ = ("mode", "idx_list")

    def __init__(self, mode: Literal["set", "inc"], idx_list):
        if mode not in ("set", "inc"):
            raise ValueError("mode must be 'set' or 'inc'")
        self.mode = mode
        super().__init__(idx_list)

    def make_node(self, x, y, *idxs):
        # Call Index on (x, *idxs) to process inputs and infer output type
        x_view_node = Index(self.idx_list).make_node(x, *idxs)
        x, *idxs = x_view_node.inputs
        [x_view] = x_view_node.outputs

        try:
            y = as_xtensor(y)
        except TypeError:
            y = as_xtensor(as_tensor(y), dims=x_view.type.dims)

        if not set(y.type.dims).issubset(x_view.type.dims):
            raise ValueError(
                f"Value dimensions {y.type.dims} must be a subset of the indexed dimensions {x_view.type.dims}"
            )

        out = x.type()
        return Apply(self, [x, y, *idxs], [out])

    def vectorize_node(self, node, *new_inputs, new_dim):
        # If y or the indices have new dimensions we need to broadcast_x
        exclude: set[str] = set(
            chain.from_iterable(
                old_inp.dims
                for old_inp in node.inputs
                if isinstance(old_inp.type, XTensorType)
            )
        )
        old_x, *_ = node.inputs
        new_x, *_ = broadcast(
            *[
                new_inp
                for new_inp in new_inputs
                if isinstance(new_inp.type, XTensorType)
            ],
            exclude=tuple(exclude),
        )
        # New batch dimensions must go on the right since indices map to indexed dimensions positionally in the Op
        new_x = new_x.transpose(*old_x.dims, ...)
        _, new_y, *new_idxs = new_inputs
        return [self(new_x, new_y, *new_idxs)]
