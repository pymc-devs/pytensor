import pytest

import pytensor.tensor as pt
from pytensor.assumptions import (
    DIAGONAL,
    LOWER_TRIANGULAR,
    ORTHOGONAL,
    SYMMETRIC,
    UPPER_TRIANGULAR,
    FactState,
)
from pytensor.assumptions.specify import assume
from pytensor.graph.replace import vectorize_graph
from pytensor.tensor.basic import Eye, alloc_diag
from pytensor.tensor.blockwise import Blockwise
from tests.assumptions.conftest import make_fgraph


def test_blockwise_cholesky_is_lower_triangular():
    x = pt.tensor("x", shape=(5, 3, 3))
    L = pt.linalg.cholesky(x, lower=True)
    _, af = make_fgraph(L)
    assert af.check(L, LOWER_TRIANGULAR)


def test_blockwise_diagonal_propagation():
    x = pt.tensor("x", shape=(5, 3, 3))
    x_diag = assume(x, diagonal=True)
    L = pt.linalg.cholesky(x_diag, lower=True)
    _, af = make_fgraph(L)
    assert af.check(L, DIAGONAL)


@pytest.mark.parametrize(
    "key", [DIAGONAL, SYMMETRIC, LOWER_TRIANGULAR, UPPER_TRIANGULAR]
)
def test_blockwise_alloc_diag_properties(key):
    v_core = pt.vector("v", shape=(3,))
    d_core = alloc_diag(v_core, offset=0, axis1=0, axis2=1)

    bw = Blockwise(d_core.owner.op, signature="(n)->(n,n)")
    v_batch = pt.matrix("v_batch", shape=(5, 3))
    result = bw(v_batch)

    _, af = make_fgraph(result)

    assert af.check(result, key)


def test_blockwise_eye_assumptions():
    eye = Blockwise(Eye(), signature="(),(),()->(m,n)")
    n = pt.constant([3, 3])
    m = pt.constant([3, 3])
    for k, expected in (
        ([2], ORTHOGONAL.unknown),
        ([0, 2], ORTHOGONAL.unknown),
        ([0], ORTHOGONAL.true_value),
    ):
        result = eye(n, m, pt.constant(k))
        _, af = make_fgraph(result)
        assert af.get(result, ORTHOGONAL) == expected


def test_blockwise_subtensor_indexes_matrix_axes():
    x = pt.matrix(shape=(3, 3))
    start = pt.lscalar()
    rows = x[start:]
    updated = pt.set_subtensor(rows, pt.ones((1, 1)))
    x_batch = assume(pt.tensor(shape=(2, 3, 3)), lower_triangular=True)
    start_batch = pt.lvector(shape=(2,))
    outputs = vectorize_graph([rows, updated], {x: x_batch, start: start_batch})
    _, af = make_fgraph(*outputs)

    for result in outputs:
        assert af.get(result, LOWER_TRIANGULAR) is FactState.UNKNOWN
