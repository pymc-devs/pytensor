from collections.abc import Sequence

from pytensor.tensor.linalg.decomposition.cholesky import Cholesky
from pytensor.tensor.linalg.solvers.general import Solve
from pytensor.xtensor.type import as_xtensor
from pytensor.xtensor.vectorization import XBlockwise


def cholesky(
    x,
    lower: bool = True,
    *,
    check_finite: bool = True,
    dims: Sequence[str],
):
    """Compute the Cholesky decomposition of an XTensorVariable.

    Parameters
    ----------
    x : XTensorVariable
        The input variable to decompose.
    lower : bool, optional
        Whether to return the lower triangular matrix. Default is True.
    check_finite : bool
        Unused by PyTensor. PyTensor will return nan if the operation fails.
    dims : Sequence[str]
        The two core dimensions of the input variable, over which the Cholesky decomposition is computed.
    """
    if isinstance(dims, str):
        dims = (dims,)
    if len(dims) != 2:
        raise ValueError(f"Cholesky needs two dims, got {len(dims)}")

    core_op = Cholesky(lower=lower)
    core_dims = (
        ((dims[0], dims[1]),),
        ((dims[0], dims[1]),),
    )
    x_op = XBlockwise(core_op, core_dims=core_dims)
    return x_op(x)


def solve(
    a,
    b,
    dims: Sequence[str],
    assume_a="gen",
    lower: bool = False,
    check_finite: bool = True,
):
    """Solve a system of linear equations using XTensorVariables.

    Parameters
    ----------
    a : XTensorVariable
        The left hand-side xtensor.
    b : XTensorVariable
        The right-hand side xtensor.
    dims : Sequence[str]
        The distinct core dimensions over which to solve the linear equations.
        If length is 2, we are solving a matrix-vector equation,
        and the two dimensions should be present in `a`, but only one in `b`.
        If length is 3, we are solving a matrix-matrix equation,
        and two dimensions should be present in `a`, two in `b`, and only one should be shared.
        In both cases the shared dimension indexes the equations and the other
        core dimension of `a` indexes the solution. For a matrix right-hand
        side, the core dimension unique to `b` also appears in the output.
    assume_a : str, optional
        The type of matrix `a` is assumed to be. Default is 'gen' (general).
        Options are ["gen", "sym", "her", "pos", "tridiagonal", "banded"].
        Long form options can also be used ["general", "symmetric", "hermitian", "positive_definite"].
    lower : bool, optional
        Whether `a` is lower triangular. Default is False. Only relevant if `assume_a` is "sym", "her", or "pos".
    check_finite : bool
        Unused by PyTensor. PyTensor will return nan if the operation fails.
    """
    a, b = as_xtensor(a), as_xtensor(b)
    dims = (dims,) if isinstance(dims, str) else tuple(dims)
    if len(dims) not in (2, 3):
        raise ValueError(f"Solve dims must have length 2 or 3, got {dims!r}")
    if len(set(dims)) != len(dims):
        raise ValueError(f"Solve dims must be distinct, got {dims!r}")

    matrix_dims = tuple(dim for dim in dims if dim in a.dims)
    if len(matrix_dims) != 2:
        raise ValueError(
            f"Solve requires exactly two of {dims!r} in a.dims={a.dims!r}, "
            f"found {matrix_dims!r}"
        )

    equation_dims = tuple(dim for dim in matrix_dims if dim in b.dims)
    if len(equation_dims) != 1:
        raise ValueError(
            f"Solve requires exactly one of a's core dims {matrix_dims!r} "
            f"in b.dims={b.dims!r}, found {equation_dims!r}"
        )
    [equation_dim] = equation_dims
    [solution_dim] = [dim for dim in matrix_dims if dim != equation_dim]

    rhs_only_dims = tuple(dim for dim in dims if dim not in a.dims)
    if rhs_only_dims and rhs_only_dims[0] not in b.dims:
        raise ValueError(
            f"Solve requires the right-hand-side core dim {rhs_only_dims[0]!r} "
            f"in b.dims={b.dims!r}"
        )

    # Tensor Solve matches b to the first axis of a and x to the second.
    a_core_dims = (equation_dim, solution_dim)
    b_core_dims = (equation_dim, *rhs_only_dims)
    x_core_dims = (solution_dim, *rhs_only_dims)

    core_op = Solve(b_ndim=len(b_core_dims), assume_a=assume_a, lower=lower)
    x_op = XBlockwise(
        core_op,
        core_dims=((a_core_dims, b_core_dims), (x_core_dims,)),
    )
    return x_op(a, b)
