import numpy as np
import pytest

import pytensor.tensor as pt
from pytensor.assumptions import DIAGONAL, LOWER_TRIANGULAR, UPPER_TRIANGULAR, FactState
from tests.assumptions.conftest import make_fgraph


@pytest.mark.parametrize("key", [DIAGONAL, LOWER_TRIANGULAR, UPPER_TRIANGULAR])
def test_add_broadcast_nonzero_scalar_breaks_zero_pattern(key):
    diag_like = pt.alloc(np.float64(0), 5, 5)
    add_with_nonzero = pt.constant(np.array([[1.0]])) + diag_like
    add_with_zero = pt.constant(np.array([[0.0]])) + diag_like

    _, af = make_fgraph(add_with_nonzero, add_with_zero)
    assert af.get(add_with_nonzero, key) == FactState.UNKNOWN
    assert af.check(add_with_zero, key)


def test_mul_broadcast_matrix_axis_breaks_triangularity():
    column = pt.eye(2, 1)
    expanded = pt.matrix("matrix", shape=(2, 2)) * column
    batched = pt.tensor3("batch", shape=(3, 2, 1)) * column

    _, af = make_fgraph(expanded, batched)
    assert af.get(expanded, LOWER_TRIANGULAR) is FactState.UNKNOWN
    assert af.check(batched, LOWER_TRIANGULAR)
