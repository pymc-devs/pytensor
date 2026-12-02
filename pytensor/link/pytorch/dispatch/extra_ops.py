import torch

from pytensor.link.pytorch.dispatch.basic import pytorch_funcify
from pytensor.tensor.extra_ops import CumOp, Repeat, Unique


@pytorch_funcify.register(CumOp)
def pytorch_funcify_Cumop(op, node, **kwargs):
    axis = op.axis
    accumulate = torch.cumsum if op.mode == "add" else torch.cumprod

    if node.outputs[0].dtype == "uint64":

        def cumop_uint64(x):
            # PyTorch's signed scan gives the same bits modulo 2**64.
            return accumulate(x, dim=axis, dtype=torch.int64).to(torch.uint64)

        return cumop_uint64

    def cumop(x):
        return accumulate(x, dim=axis)

    return cumop


@pytorch_funcify.register(Repeat)
def pytorch_funcify_Repeat(op, **kwargs):
    axis = op.axis

    def repeat(x, repeats):
        return x.repeat_interleave(repeats, dim=axis)

    return repeat


@pytorch_funcify.register(Unique)
def pytorch_funcify_Unique(op, **kwargs):
    return_index = op.return_index

    if return_index:
        # TODO: evaluate whether is worth implementing this param
        # (see https://github.com/pytorch/pytorch/issues/36748)
        raise NotImplementedError("return_index is not implemented for pytorch")

    axis = op.axis
    return_inverse = op.return_inverse
    return_counts = op.return_counts

    def unique(x):
        return torch.unique(
            x,
            sorted=True,
            return_inverse=return_inverse,
            return_counts=return_counts,
            dim=axis,
        )

    return unique
