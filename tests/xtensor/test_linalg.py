import pytest


pytest.importorskip("xarray")
pytest.importorskip("xarray_einstats")
pytestmark = pytest.mark.filterwarnings("error")

import numpy as np
from xarray import DataArray
from xarray_einstats.linalg import (
    cholesky as xr_cholesky,
)

from pytensor.xtensor.linalg import cholesky, solve
from pytensor.xtensor.math import dot
from pytensor.xtensor.type import xtensor
from tests.xtensor.util import check_vectorization, xr_assert_allclose, xr_function


def test_cholesky():
    x = xtensor("x", dims=("a", "batch", "b"), shape=(4, 3, 4))
    y = cholesky(x, dims=["b", "a"])
    assert y.type.dims == ("batch", "b", "a")
    assert y.type.shape == (3, 4, 4)

    fn = xr_function([x], y)
    rng = np.random.default_rng(25)
    x_ = rng.random(size=(3, 4, 4))
    x_ = x_ @ x_.mT
    x_test = DataArray(x_.transpose(1, 0, 2), dims=x.type.dims)
    xr_assert_allclose(
        fn(x_test),
        xr_cholesky(x_test, dims=["b", "a"]),
    )


@pytest.mark.parametrize("b_ndim", [1, 2])
@pytest.mark.parametrize("reverse_order", [False, True])
def test_solve(b_ndim, reverse_order):
    a = xtensor("a", dims=("recipes", "ingredients", "book"), shape=(None, 4, 1))
    matrix_dims = ("ingredients", "recipes")
    if reverse_order:
        matrix_dims = matrix_dims[::-1]

    if b_ndim == 1:
        b = xtensor("b", dims=("recipes", "week"), shape=(None, 2))
        x = solve(a, b, dims=matrix_dims)
        assert x.type.dims == ("book", "week", "ingredients")
        assert x.type.shape == (1, 2, None)
        b_test_shape = (4, 2)
    else:
        b = xtensor("b", dims=("menu", "recipes", "week"), shape=(5, None, 2))
        x = solve(a, b, dims=(*matrix_dims, "menu"))
        assert x.type.dims == ("book", "week", "ingredients", "menu")
        assert x.type.shape == (1, 2, None, 5)
        b_test_shape = (5, 4, 2)

    fn = xr_function([a, b], dot(a, x, dim="ingredients"))

    rng = np.random.default_rng(25)
    a_test = DataArray(rng.random(size=(4, 4, 1)), dims=a.type.dims)
    b_test = DataArray(rng.random(size=b_test_shape), dims=b.type.dims)

    recovered = fn(a_test, b_test)
    expected = b_test.expand_dims(book=1).transpose(*recovered.dims)
    xr_assert_allclose(recovered, expected)


def test_cholesky_string_dims():
    x = xtensor("x", dims=("a", "batch", "b"), shape=(4, 3, 4))
    with pytest.raises(ValueError, match="Cholesky needs two dims"):
        cholesky(x, dims="ab")


def test_solve_string_dims():
    a = xtensor("a", dims=("city", "country"), shape=(None, 4))
    with pytest.raises(ValueError, match="Solve dims must have length 2 or 3"):
        solve(a, a, dims="abc")


def test_linalg_vectorize():
    # Note: We only need to test a couple Ops, since the vectorization logic is not Op specific
    a = xtensor("b", dims=("a",), shape=(3,))
    ab = xtensor("a", dims=("a", "b"), shape=(3, 3))
    test_spd = np.random.randn(3, 3)
    test_spd = test_spd @ test_spd.T

    check_vectorization(
        [ab],
        [cholesky(ab, dims=("b", "a"))],
        input_vals=[DataArray(test_spd, dims=("a", "b"))],
    )

    check_vectorization(
        [ab, a],
        [solve(ab, a, dims=("a", "b"))],
    )
