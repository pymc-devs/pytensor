from functools import partial

import numpy as np

from pytensor.graph.basic import Apply
from pytensor.graph.op import Op
from pytensor.tensor.basic import as_tensor_variable, moveaxis
from pytensor.tensor.linalg.solvers.general import solve
from pytensor.tensor.reshape import join_dims, split_dims
from pytensor.tensor.type import discrete_dtypes, iscalar, matrix, vector


class Lstsq(Op):
    """Find the least-squares solution to ``A @ x = b``.

    Returns the solution, residual sums of squares, numerical rank, and singular
    values. The solution is a vector or matrix according to the rank of `b`.
    For just the solution with the pseudoinverse's default cutoff, you can use
    ``pt.linalg.pinv(A) @ b``.
    """

    __props__ = ()

    def make_node(self, x, y, rcond):
        x = as_tensor_variable(x)
        y = as_tensor_variable(y)
        rcond = as_tensor_variable(rcond)

        # NumPy's linalg promotion treats discrete operands as float64.
        solution_dtype = np.result_type(
            "float64" if x.dtype in discrete_dtypes else x.dtype,
            "float64" if y.dtype in discrete_dtypes else y.dtype,
        ).name
        real_dtype = np.finfo(solution_dtype).dtype.name
        solution = (vector if y.ndim == 1 else matrix)(dtype=solution_dtype)

        return Apply(
            self,
            [x, y, rcond],
            [
                solution,
                vector(dtype=real_dtype),
                iscalar(),
                vector(dtype=real_dtype),
            ],
        )

    def perform(self, node, inputs, outputs):
        zz = np.linalg.lstsq(inputs[0], inputs[1], inputs[2])
        outputs[0][0] = zz[0]
        outputs[1][0] = zz[1]
        outputs[2][0] = np.asarray(zz[2])
        outputs[3][0] = zz[3]


lstsq = Lstsq()


def tensorsolve(a, b, axes=None):
    """Solve the tensor equation ``a x = b``.

    The trailing axes of `a` contract with all axes of the solution `x`,
    as in ``tensordot(a, x, axes=x.ndim)``.

    Parameters
    ----------
    a : TensorLike
        Coefficient tensor with shape ``b.shape + Q`` after axis reordering,
        where ``prod(Q) == prod(b.shape)``.
    b : TensorLike
        Right-hand side of the equation.
    axes : tuple of int, optional
        Distinct axes to move to the end of `a` in the given order.
        By default, the axes keep their original order.

    Returns
    -------
    x : TensorVariable
        Solution with shape ``Q``.
    """

    a = as_tensor_variable(a)
    b = as_tensor_variable(b)
    if axes is not None:
        axes = tuple(axes)
        a = moveaxis(a, axes, range(-len(axes), 0))

    # Match NumPy's suffix rule, including when both inputs have the same rank.
    solution_axes = range(a.ndim)[b.ndim - a.ndim :]
    n_equation_axes = a.ndim - len(solution_axes)
    solution_shape = tuple(a.shape[axis] for axis in solution_axes)

    coefficients = join_dims(a, start_axis=n_equation_axes)
    coefficients = join_dims(coefficients, n_axes=n_equation_axes)
    solution = solve(coefficients, join_dims(b), b_ndim=1)
    return split_dims(solution, solution_shape)


def TensorSolve(axes=None):
    """Return a tensor solve callable with preset axes."""
    return partial(tensorsolve, axes=None if axes is None else tuple(axes))
