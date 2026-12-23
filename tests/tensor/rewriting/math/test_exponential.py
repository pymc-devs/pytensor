"""Tests for exponential and logarithmic rewrites."""

import numpy as np
import pytest

import pytensor
import pytensor.scalar as ps
import pytensor.tensor as pt
from pytensor.compile.maker import function
from pytensor.compile.mode import Mode, get_default_mode, get_mode
from pytensor.configdefaults import config
from pytensor.graph.basic import equal_computations
from pytensor.graph.rewriting.utils import rewrite_graph
from pytensor.graph.traversal import ancestors
from pytensor.tensor.basic import constant, switch
from pytensor.tensor.elemwise import Elemwise
from pytensor.tensor.math import abs as pt_abs
from pytensor.tensor.math import (
    add,
    exp,
    expm1,
    log,
    log1mexp,
    log1p,
    log1pexp,
    mul,
    sigmoid,
    softplus,
    sqr,
    sqrt,
    true_div,
)
from pytensor.tensor.rewriting.math.exponential import local_log_sqrt_sqr
from pytensor.tensor.type import (
    dvector,
    fmatrix,
    fvector,
    imatrix,
    ivector,
    matrix,
    scalar,
    vector,
)
from pytensor.tensor.variable import TensorConstant
from tests import unittest_tools as utt
from tests.tensor.rewriting.math import _elemwise_int_dtype
from tests.unittest_tools import RewriteTester, assert_equal_computations


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_exp_bounds(dtype):
    x = pt.vector("x", dtype=dtype)
    y = exp(x)
    zero = np.zeros(1, dtype=dtype)
    outputs = [y > zero, pt.lt(zero, y), pt.le(1, y), -y >= -1]

    result = RewriteTester([x], outputs, include="stabilize")
    positive = x > np.array([-np.inf], dtype=dtype)
    result.assert_graph(positive, positive, x >= zero, x <= zero, strict_dtype=True)

    data = np.array([-np.inf, -1000, -1e-20, 0, 1e-20, np.inf, np.nan], dtype=dtype)
    result.assert_allclose([data], [data > -np.inf] * 2 + [data >= 0, data <= 0])


def test_log_sqrt():
    x = pt.tensor("x", shape=(None, None))
    result = RewriteTester(
        [x], [log(sqrt(x))], include=None, custom_rewrite=local_log_sqrt_sqr
    )

    result.assert_graph(0.5 * log(x))
    result.assert_eval(np.array([[1.0, 2.0], [3.0, 4.0]]))


def test_log_sqrt_integer_input():
    # A 0.5 factor typed from the integer input would truncate to 0
    x = ivector("x")
    result = RewriteTester(
        [x], [log(sqrt(x))], include=None, custom_rewrite=local_log_sqrt_sqr
    )

    result.assert_graph(0.5 * log(x))
    result.assert_eval(np.array([2, 3, 4], dtype="int32"))


@pytest.mark.parametrize(
    "dtype, with_abs",
    [(config.floatX, False), (config.floatX, True), ("complex128", True)],
    ids=["real", "real_abs", "complex_abs"],
)
def test_log_sqr(dtype, with_abs):
    x = pt.matrix("x", dtype=dtype)
    squared = pt_abs(sqr(x)) if with_abs else sqr(x)
    result = RewriteTester(
        [x], [log(squared)], include=None, custom_rewrite=local_log_sqrt_sqr
    )

    result.assert_graph(2.0 * log(pt_abs(x)))
    values = np.array([[1.0, -2.0], [3.0, -4.0]], dtype=dtype)
    if dtype.startswith("complex"):
        values += 2j
    result.assert_eval(values)


def test_log_sqr_extreme_magnitudes():
    # sqr() saturates to inf above ~1e154 and to zero below ~1e-162 in float64, so the
    # rewritten graph is deliberately not equivalent to the original one here
    x = pt.vector("x")
    result = RewriteTester(
        [x], [log(sqr(x))], include=None, custom_rewrite=local_log_sqrt_sqr
    )

    x_test = np.array([1e200, 1e-200, 3.0])
    [orig_out] = result.orig_fn(x_test)
    [rewr_out] = result.rewr_fn(x_test)
    assert np.isinf(orig_out).sum() == 2
    np.testing.assert_allclose(rewr_out, 2 * np.log(np.abs(x_test)))


def test_log_reciprocal():
    x = pt.dscalar("x")
    out = pt.log(pt.reciprocal(x))
    expected = -pt.log(x)
    rewritten = rewrite_graph(out, include=["stabilize", "specialize"])
    assert_equal_computations([rewritten], [expected])


@pytest.mark.parametrize(
    "build, expected_fn",
    [
        (lambda x: pt.log(3.0 / x), lambda x: pt.log(np.float64(3.0)) - pt.log(x)),
        (lambda x: pt.log(x / 3.0), lambda x: pt.log(x) - pt.log(np.float64(3.0))),
        (lambda x: pt.log(1.0 / x), lambda x: -pt.log(x)),
    ],
    ids=["pos_const_num", "pos_const_den", "one_over_x"],
)
def test_log_div_positive_constant(build, expected_fn):
    x = pt.dscalar("x")
    rewritten = rewrite_graph(
        build(x), include=["canonicalize", "stabilize", "specialize"]
    )
    expected = rewrite_graph(
        expected_fn(x), include=["canonicalize", "stabilize", "specialize"]
    )
    assert_equal_computations([rewritten], [expected])


def test_log_div_non_constant_not_rewritten():
    x = pt.dscalar("x")
    y = pt.dscalar("y")
    out = pt.log(x / y)
    rewritten = rewrite_graph(out, include=["canonicalize", "stabilize", "specialize"])
    # No constant to peel off — graph should still contain a true_div.
    nodes = [v.owner for v in ancestors([rewritten]) if v.owner]
    assert any(
        isinstance(getattr(node.op, "scalar_op", None), ps.TrueDiv) for node in nodes
    )


def test_log_div_constant_keeps_precision():
    # log(k / 2) must keep full precision, not fold log(2) at float32 (#2244).
    k = pt.dscalar("k")
    np.testing.assert_array_equal(function([k], pt.log(k / 2))(np.array(2.0)), 0.0)


def test_local_mul_exp_to_exp_add():
    # Default and FAST_RUN modes put a Composite op into the final graph,
    # whereas FAST_COMPILE doesn't.  To unify the graph the test cases analyze across runs,
    # we'll avoid the insertion of Composite ops in each mode by skipping Fusion rewrites
    mode = (
        get_default_mode()
        .excluding("fusion", "scalarize")
        .including("local_mul_exp_to_exp_add")
    )

    x = scalar("x")
    y = scalar("y")
    z = scalar("z")
    w = scalar("w")
    expx = exp(x)
    expy = exp(y)
    expz = exp(z)
    expw = exp(w)

    # e^x * e^y * e^z * e^w = e^(x+y+z+w)
    op = expx * expy * expz * expw
    f = function([x, y, z, w], op, mode)
    utt.assert_allclose(f(3, 4, 5, 6), np.exp(3 + 4 + 5 + 6))
    graph = f.maker.fgraph.toposort()
    assert all(isinstance(n.op, Elemwise) for n in graph)
    assert any(isinstance(n.op.scalar_op, ps.Add) for n in graph)
    assert not any(isinstance(n.op.scalar_op, ps.Mul) for n in graph)

    # e^x * e^y * e^z / e^w = e^(x+y+z-w)
    op = expx * expy * expz / expw
    f = function([x, y, z, w], op, mode)
    utt.assert_allclose(f(3, 4, 5, 6), np.exp(3 + 4 + 5 - 6))
    graph = f.maker.fgraph.toposort()
    assert all(isinstance(n.op, Elemwise) for n in graph)
    assert any(isinstance(n.op.scalar_op, ps.Add) for n in graph)
    assert any(isinstance(n.op.scalar_op, ps.Sub) for n in graph)
    assert not any(isinstance(n.op.scalar_op, ps.Mul) for n in graph)
    assert not any(isinstance(n.op.scalar_op, ps.TrueDiv) for n in graph)

    # e^x * e^y / e^z * e^w = e^(x+y-z+w)
    op = expx * expy / expz * expw
    f = function([x, y, z, w], op, mode)
    utt.assert_allclose(f(3, 4, 5, 6), np.exp(3 + 4 - 5 + 6))
    graph = f.maker.fgraph.toposort()
    assert all(isinstance(n.op, Elemwise) for n in graph)
    assert any(isinstance(n.op.scalar_op, ps.Add) for n in graph)
    assert any(isinstance(n.op.scalar_op, ps.Sub) for n in graph)
    assert not any(isinstance(n.op.scalar_op, ps.Mul) for n in graph)
    assert not any(isinstance(n.op.scalar_op, ps.TrueDiv) for n in graph)

    # e^x / e^y / e^z = (e^x / e^y) / e^z = e^(x-y-z)
    op = expx / expy / expz
    f = function([x, y, z], op, mode)
    utt.assert_allclose(f(3, 4, 5), np.exp(3 - 4 - 5))
    graph = f.maker.fgraph.toposort()
    assert all(isinstance(n.op, Elemwise) for n in graph)
    assert any(isinstance(n.op.scalar_op, ps.Sub) for n in graph)
    assert not any(isinstance(n.op.scalar_op, ps.TrueDiv) for n in graph)

    # e^x * y * e^z * w = e^(x+z) * y * w
    op = expx * y * expz * w
    f = function([x, y, z, w], op, mode)
    utt.assert_allclose(f(3, 4, 5, 6), np.exp(3 + 5) * 4 * 6)
    graph = f.maker.fgraph.toposort()
    assert all(isinstance(n.op, Elemwise) for n in graph)
    assert any(isinstance(n.op.scalar_op, ps.Add) for n in graph)
    assert any(isinstance(n.op.scalar_op, ps.Mul) for n in graph)

    # expect same for matrices as well
    mx = matrix("mx")
    my = matrix("my")
    f = function([mx, my], exp(mx) * exp(my), mode, allow_input_downcast=True)
    M1 = np.array([[1.0, 2.0], [3.0, 4.0]])
    M2 = np.array([[5.0, 6.0], [7.0, 8.0]])
    utt.assert_allclose(f(M1, M2), np.exp(M1 + M2))
    graph = f.maker.fgraph.toposort()
    assert all(isinstance(n.op, Elemwise) for n in graph)
    assert any(isinstance(n.op.scalar_op, ps.Add) for n in graph)
    assert not any(isinstance(n.op.scalar_op, ps.Mul) for n in graph)

    # Specialization simplifies the sum of opposite exponents.
    result = RewriteTester(
        [x], [expx * exp(-x)], include=("canonicalize", "specialize")
    )
    result.assert_graph(constant(1.0, dtype=x.dtype), strict_dtype=True)
    result.assert_eval(42.0)

    # e^x / e^x = e^(x-x) = e^0 = 1
    f = function([x], expx / expx, mode)
    utt.assert_allclose(f(42), 1)
    graph = f.maker.fgraph.toposort()
    assert isinstance(graph[0].inputs[0], TensorConstant)


def test_shared_exponentials():
    x, y, z, w = pt.dscalars("x", "y", "z", "w")
    a, b = exp(x), exp(y)
    product = y * exp(w)
    shared = [a * b, a / b, y / a, pt.reciprocal(a), product / b, product, a, b]
    outputs = [*shared, a * exp(z)]

    result = RewriteTester([x, y, z, w], outputs, include="specialize")
    result.assert_graph(*shared, exp(x + z))


def test_local_div_exp_to_mul_exp():
    x, y = pt.dscalars("x", "y")
    z = pt.fscalar("z")
    one = np.float64(1.0)
    narrowed = pt.reciprocal(exp(x).astype("float32"))
    outputs = [
        y / exp(x),
        true_div(one, exp(x)),
        pt.reciprocal(exp(x)),
        y / exp(z),
        true_div(one, exp(z)),
        pt.reciprocal(exp(z).astype("float64")),
        narrowed,
    ]
    result = RewriteTester([x, y, z], outputs, include="specialize")
    wide = exp(-z.astype("float64"))
    result.assert_graph(
        y * exp(-x),
        exp(-x),
        exp(-x),
        y * wide,
        wide,
        wide,
        narrowed,
        strict_dtype=True,
    )
    tail = np.exp(90.0)
    result.assert_allclose([0.0, 2.0, -90.0], [2, 1, 1, 2 * tail, tail, tail, 1])


@pytest.mark.parametrize(
    "op_name",
    ["log_1_minus_exp", "log1p_minus_exp", "log_minus_expm1", "log_minus_exp_minus_1"],
)
def test_log1mexp_stabilization(op_name):
    mode = Mode("py").including("stabilize")

    x = vector()
    if op_name == "log_1_minus_exp":
        f = function([x], log(1 - exp(x)), mode=mode)
    elif op_name == "log1p_minus_exp":
        f = function([x], log1p(-exp(x)), mode=mode)
    elif op_name == "log_minus_expm1":
        f = function([x], log(-expm1(x)), mode=mode)
    elif op_name == "log_minus_exp_minus_1":
        f = function([x], log(-(exp(x) - 1)), mode=mode)

    nodes = [node.op for node in f.maker.fgraph.toposort()]
    assert nodes == [pt.log1mexp]

    # Check values that would under or overflow without rewriting
    assert f([-(2.0**-55)]) != -np.inf
    overflow_value = -500.0 if config.floatX == "float64" else -100.0
    assert f([overflow_value]) < 0

    # Check values around the switch point np.log(0.5)
    assert np.allclose(
        f(np.array([-0.8, -0.6], dtype=config.floatX)),
        np.log(1 - np.exp([-0.8, -0.6])),
    )


def test_logdiffexp_stabilization():
    rng = np.random.default_rng(3559)
    mode = Mode("py").including("stabilize").excluding("fusion")

    x = fmatrix("x")
    y = fmatrix("y")
    f = function([x, y], log(exp(x) - exp(y)), mode=mode)

    graph = f.maker.fgraph.toposort()
    assert (
        len(
            [
                node
                for node in graph
                if isinstance(node.op, Elemwise)
                and isinstance(node.op.scalar_op, ps.Exp | ps.Log)
            ]
        )
        == 0
    )
    assert (
        len(
            [
                node
                for node in graph
                if isinstance(node.op, Elemwise)
                and isinstance(node.op.scalar_op, ps.Log1mexp)
            ]
        )
        == 1
    )

    y_test = rng.normal(size=(3, 2)).astype("float32")
    x_test = rng.normal(size=(3, 2)).astype("float32") + y_test.max()
    np.testing.assert_almost_equal(
        f(x_test, y_test), np.log(np.exp(x_test) - np.exp(y_test))
    )
    # Test edge cases
    np.testing.assert_array_equal(
        f([[-np.inf, -np.inf, -1]], [[-1, -np.inf, -np.inf]]),
        [[np.nan, -np.inf, -1]],
    )

    # The difference y - x would wrap in uint8.
    x = scalar("x", dtype="uint8")
    y = scalar("y", dtype="uint8")
    out = log(exp(x) - exp(y))
    result = RewriteTester([x, y], [out], include="stabilize")
    result.assert_graph(out)


@pytest.fixture
def exp_log_mode():
    return (
        get_default_mode()
        .including(
            "local_exp_log",
            "local_exp_log_nan_switch",
        )
        .excluding("fusion")
    )


class TestUnitOffsets:
    def test_local_expm1(self):
        x = matrix("x")
        u = scalar("u")

        y = exp(x) - 1.0
        z = exp(x) - 2.0
        t = exp(x) - x
        s = exp(u) - np.ones((4, 3)).astype(config.floatX)
        MODE = get_default_mode().including("local_expm1")
        f = function([x], y, mode=MODE)
        g = function([x], z, mode=MODE)
        h = function([x], t, mode=MODE)
        r = function([u], s, mode=MODE)
        x_val = np.random.random((4, 3)).astype(config.floatX)
        f_val = f(x_val)
        f_test = function([x], expm1(x), mode=MODE)

        utt.assert_allclose(f_val, f_test(x_val))

        assert any(
            isinstance(n.op, Elemwise) and isinstance(n.op.scalar_op, ps.basic.Expm1)
            for n in f.maker.fgraph.toposort()
        )

        assert not any(
            isinstance(n.op, Elemwise) and isinstance(n.op.scalar_op, ps.basic.Expm1)
            for n in g.maker.fgraph.toposort()
        )

        assert not any(
            isinstance(n.op, Elemwise) and isinstance(n.op.scalar_op, ps.basic.Expm1)
            for n in h.maker.fgraph.toposort()
        )

        assert any(
            isinstance(n.op, Elemwise) and isinstance(n.op.scalar_op, ps.basic.Expm1)
            for n in r.maker.fgraph.toposort()
        )

    @utt.assertFailure_fast
    def test_log1p(self):
        m = config.mode
        if m == "FAST_COMPILE":
            m = "FAST_RUN"
        m = get_mode(m)
        m = m.excluding("fusion")
        # check some basic cases
        x = dvector()
        f = function([x], log(1 + (x)), mode=m)
        assert [node.op for node in f.maker.fgraph.toposort()] == [log1p]
        f = function([x], log(1 + (-x)), mode=m)
        assert [node.op.scalar_op for node in f.maker.fgraph.toposort()] == [
            ps.neg,
            ps.log1p,
        ]
        f = function([x], -log(1 + (-x)), mode=m)
        assert [node.op.scalar_op for node in f.maker.fgraph.toposort()] == [
            ps.neg,
            ps.log1p,
            ps.neg,
        ]

        # check trickier cases (and use different dtype)
        y = fmatrix()
        f = function([x, y], log(pt.fill(y, 1) + (x)), mode=m)
        # the first three ops are Shape_i, Shape_i, and Dimshuffle
        topo = f.maker.fgraph.toposort()
        assert topo[-1].op == pt.alloc
        assert log1p in [node.op for node in topo]

        f = function([x, y], log(0 + (x) + pt.fill(y, 1.0)), mode=m)
        topo = f.maker.fgraph.toposort()
        assert topo[-1].op == pt.alloc
        assert log1p in [node.op for node in topo]

        f = function([x, y], log(2 + (x) - pt.fill(y, 1.0)), mode=m)
        topo = f.maker.fgraph.toposort()
        assert topo[-1].op == pt.alloc
        assert log1p in [node.op for node in topo]

        f([1e-7, 10], [[0, 0], [0, 0]])  # debugmode will verify values

        # should work for int
        z = imatrix()
        f = function([z], log(1 + (z)), mode=m)
        assert [node.op for node in f.maker.fgraph.toposort()] == [log1p]

    def test_promoted_unit_offsets(self):
        x = pt.fvector("x", shape=(1,))
        ones = np.ones(3, dtype="float64")
        outputs = [ones - exp(x), ones + expm1(x), log1p(x - ones)]

        result = RewriteTester([x], outputs, include="stabilize")
        result.assert_graph(
            pt.alloc((-expm1(x)).astype("float64"), 3),
            pt.alloc(exp(x).astype("float64"), 3),
            pt.alloc(log(x.astype("float64")), 3),
            strict_dtype=True,
        )

    def test_expm1_unit_offset(self):
        x = pt.dvector("x")
        one = np.array([1.0])
        nearby = np.nextafter(one, 2.0)
        y = expm1(x)
        outputs = [one + y, -one - y, nearby + y, y]
        result = RewriteTester([x], outputs, include="stabilize")
        result.assert_graph(exp(x), -exp(x), nearby + y, y, strict_dtype=True)
        data = np.array([-40, -1e-20, 0, 1e-20])
        result.assert_allclose(
            [data],
            [np.exp(data), -np.exp(data), np.expm1(data) + nearby, np.expm1(data)],
        )

    def test_log1p_unit_offset(self):
        x = pt.dvector("x")
        one = np.array([1.0])
        outputs = [log1p(x - one), log1p(-(one + x))]
        result = RewriteTester([x], outputs, include="stabilize")
        result.assert_graph(log(x), log(-x))
        result.assert_allclose(
            [[-40, -1e-20, 0, 1e-20]],
            [
                [np.nan, np.nan, -np.inf, np.log(1e-20)],
                [np.log(40), np.log(1e-20), -np.inf, np.nan],
            ],
        )

    def test_unit_offset_stabilization(self):
        x = pt.dvector("x")
        zero = np.array([0.0])
        one = np.array([1.0])
        nan = np.array([np.nan])
        outputs = [exp(log1p(x - 1)), exp(log1p(-exp(log1p(x))))]

        result = RewriteTester([x], outputs, include=("canonicalize", "stabilize"))
        result.assert_graph(
            switch(x >= zero, x, nan),
            switch((one + x >= zero) & (-x >= zero), -x, nan),
            strict_dtype=True,
        )

        result.assert_allclose([[-1e-20, 1e-20]], [[np.nan, 1e-20], [1e-20, np.nan]])


class TestSoftplusRewrites:
    def test_log1pexp_to_softplus(self):
        mode = (
            get_mode("FAST_RUN")
            if config.mode == "FAST_COMPILE"
            else get_default_mode()
        )
        mode = mode.excluding("local_elemwise_fusion")

        x = vector()

        out = log(1 + exp(x))
        f = pytensor.function([x], out, mode=mode)

        # Fix ticket #4581 first
        # assert check_stack_trace(f, ops_to_check='all')
        topo = f.maker.fgraph.toposort()
        assert len(topo) == 1
        assert isinstance(topo[0].op.scalar_op, pytensor.scalar.Softplus)
        f(np.random.random(54).astype(config.floatX))

    @pytest.mark.parametrize("cast_policy", ["custom", "numpy+floatX"])
    @pytest.mark.parametrize("exp_op", [exp, expm1])
    def test_exp_softplus(self, exp_log_mode, exp_op, cast_policy):
        # exp(softplus(x)) -> 1 + exp(x)
        # expm1(softplus(x)) -> exp(x)
        data_valid = np.random.random((4, 3)).astype("float32") * 2 - 1

        x = fmatrix()
        with config.change_flags(cast_policy=cast_policy):
            f = function([x], exp_op(softplus(x)), mode=exp_log_mode)
        graph = f.maker.fgraph.toposort()
        ops_graph = [
            node
            for node in graph
            if isinstance(node.op, Elemwise)
            and isinstance(
                node.op.scalar_op,
                ps.Log | ps.Log1p | ps.Softplus | ps.Expm1 | ps.Switch,
            )
        ]
        assert len(ops_graph) == 0

        if exp_op == exp:
            expected = 1 + np.exp(data_valid)
        else:
            expected = np.exp(data_valid)
        np.testing.assert_almost_equal(
            f(data_valid),
            expected,
            decimal=6,
        )

    @pytest.mark.parametrize("dtype, tail", [("float32", 100), ("float64", 720)])
    def test_exp_neg_softplus_stabilizes(self, dtype, tail):
        x = pt.vector("x", dtype=dtype)
        positive = softplus(x)
        outputs = [exp(-positive), expm1(-positive)]

        # SciPy's expit in the Python linker rounds these subnormal tails to zero.
        result = RewriteTester([x], outputs, include="stabilize", linker="numba")
        result.assert_graph(sigmoid(-x), -sigmoid(x), strict_dtype=True)
        result.assert_eval(
            np.array([-np.inf, -tail, -40, 0, 40, tail, np.inf, np.nan], dtype=dtype)
        )

    def test_log1mexp_neg_softplus(self):
        x = pt.dvector("x")
        result = RewriteTester([x], [log1mexp(-softplus(x))], include="stabilize")
        result.assert_graph(-softplus(-x))
        # softplus(-1000) underflows to zero before taking the log complement.
        result.assert_allclose([[-1000.0]], [[-1000.0]])

    def test_log1pexp_log(self, exp_log_mode):
        # log1pexp(log(x)) -> log1p(x)
        data_valid = np.random.random((4, 3)).astype("float32") * 2
        data_valid[0, 0] = 0  # edge case
        data_invalid = data_valid - 2

        x = fmatrix()
        f = function([x], log1pexp(log(x)), mode=exp_log_mode.excluding("inplace"))
        assert equal_computations(
            f.maker.fgraph.outputs,
            [
                pt.switch(
                    x >= np.zeros((1, 1), dtype=_elemwise_int_dtype(x)),
                    pt.log1p(x),
                    np.array([[np.nan]], dtype=np.float32),
                )
            ],
        )

        expected = np.log1p(data_valid)
        np.testing.assert_almost_equal(f(data_valid), expected)
        assert np.all(np.isnan(f(data_invalid)))


class TestExpLog:
    def test_log_exp(self, exp_log_mode):
        # log(exp(x)) -> x
        data = np.random.random((4, 3)).astype("float32")
        x = fmatrix()
        f = function([x], log(exp(x)), mode=exp_log_mode)
        graph = f.maker.fgraph.toposort()
        ops_graph = [
            node
            for node in graph
            if isinstance(node.op, Elemwise)
            and isinstance(node.op.scalar_op, ps.Log | ps.Exp)
        ]
        assert len(ops_graph) == 0
        np.testing.assert_array_equal(f(data), data)

    def test_log_exp_integer_upcast(self, exp_log_mode):
        x = ivector("x")
        f = function([x], log(exp(x)), mode=exp_log_mode)
        ops_graph = [
            node
            for node in f.maker.fgraph.toposort()
            if isinstance(node.op, Elemwise)
            and isinstance(node.op.scalar_op, ps.Log | ps.Exp)
        ]
        assert len(ops_graph) == 0

    def test_log_exp_product_and_division(self):
        x = pt.dvector("x")
        c = pt.dscalar("c")
        outputs = [log(c * exp(x)), log(exp(x) * c), log(exp(x) / c)]

        result = RewriteTester([x, c], outputs, include=("canonicalize", "stabilize"))
        expected = log(c[None]) + x
        result.assert_graph(expected, expected, x - log(c[None]))

        data = np.array([-1000.0, 0.0, 1000.0])
        expected = np.log(2.0) + data
        result.assert_allclose([data, 2.0], [expected, expected, data - np.log(2.0)])
        result.assert_allclose([data, 0.0], [-np.inf, -np.inf, np.inf])
        result.assert_allclose([data, -2.0], [np.nan, np.nan, np.nan])

    def test_log_shared_exp_denominator(self):
        x = pt.dvector("x")
        c = pt.dscalar("c")
        scale = exp(x)
        outputs = [log(c / scale), scale]

        result = RewriteTester([x, c], outputs, include=("canonicalize", "stabilize"))
        result.assert_graph(log(c[None]) - x, scale)

        values = np.array([-1000.0, 0.0, 1000.0])
        expected_scale = [0.0, 1.0, np.inf]
        result.assert_allclose([values, 2.0], [np.log(2.0) - values, expected_scale])
        result.assert_allclose([values, 0.0], [-np.inf, expected_scale])
        result.assert_allclose([values, -2.0], [np.nan, expected_scale])

    def test_log_exp_product_over_divisor(self):
        x = pt.dscalar("x")
        a, d = pt.dvectors("a", "d")
        outputs = [log(a * exp(x) / d), log(exp(x) * a / d)]

        result = RewriteTester(
            [x, a, d], outputs, include=("canonicalize", "stabilize")
        )
        expected = x[None] + log(a / d)
        result.assert_graph(expected, expected)

        with np.errstate(invalid="ignore"):
            result.assert_eval(0.5, [2.0, -2.0, 2.0, -2.0], [3.0, -3.0, -3.0, 3.0])

    @pytest.mark.parametrize("dtype", ["float32", "int32"])
    def test_log1p_expm1(self, exp_log_mode, dtype):
        # log1p(expm1(x)) -> x
        data = (np.random.random((4, 3)) * 100).astype(dtype)
        x = matrix(dtype=dtype)
        f = function([x], log1p(expm1(x)), mode=exp_log_mode, allow_input_downcast=True)
        graph = f.maker.fgraph.toposort()
        ops_graph = [
            node
            for node in graph
            if isinstance(node.op, Elemwise)
            and isinstance(node.op.scalar_op, ps.Log | ps.Exp | ps.Log1p | ps.Expm1)
        ]
        assert len(ops_graph) == 0
        np.testing.assert_array_equal(f(data), data)

    def test_log_expm1_gradient(self):
        x, g = pt.dvectors("x", "g")
        y = log(expm1(x))
        outputs = [pt.grad(y.sum(), x), pt.grad((g * y).sum(), x)]

        result = RewriteTester([x, g], outputs, include=("canonicalize", "stabilize"))
        result.assert_graph(np.array([-1.0]) / expm1(-x), -g / expm1(-x))

        data = [1e-20, 1000.0, np.inf, np.nan]
        weights = [2.0, -3.0, 0.0, 1.0]
        expected = np.array([1e20, 1.0, 1.0, np.nan])
        result.assert_allclose([data, weights], [expected, weights * expected])

    def test_log_expm1_inverses(self):
        x = pt.dvector("x")
        outputs = [
            log(expm1(softplus(x))),
            log(expm1(log1p(x))),
            log(expm1(-log(sigmoid(-x)))),
        ]

        result = RewriteTester([x], outputs, include="stabilize")
        result.assert_graph(x, log(x), x)

        values = [-1000.0, 0.0, 1e-20, 1000.0, np.inf, np.nan]
        log_values = [np.nan, -np.inf, np.log(1e-20), np.log(1000.0), np.inf, np.nan]
        result.assert_allclose([values], [values, log_values, values])

    def test_log_expm1_specialization(self):
        x = pt.dvector("x")
        out = log(expm1(x))

        result = RewriteTester([x], [out], include=("specialize",))
        result.assert_graph(x + log1mexp(-x))

        values = [-1.0, 0.0, 1e-20, 1000.0, np.inf, np.nan]
        expected = [np.nan, -np.inf, np.log(1e-20), 1000.0, np.inf, np.nan]
        result.assert_allclose([values], [expected])

    @pytest.mark.parametrize("exp_op", [exp, expm1])
    def test_exp_log(self, exp_log_mode, exp_op):
        # exp(log(x)) -> switch(x >= 0, x, nan)
        # expm1(log(x)) -> switch(x >= 0, x - 1, nan)
        data_valid = np.random.random((4, 3)).astype("float32")
        data_valid[0, 0] = 0  # edge case
        data_invalid = data_valid - 1

        x = fmatrix()
        f = function([x], exp_op(log(x)), mode=exp_log_mode)
        graph = f.maker.fgraph.toposort()
        ops_graph = [
            node
            for node in graph
            if isinstance(node.op, Elemwise)
            and isinstance(node.op.scalar_op, ps.Log | ps.Log1p | ps.Exp | ps.Expm1)
        ]
        assert len(ops_graph) == 0

        if exp_op == exp:
            expected = data_valid
        else:
            expected = data_valid - 1
        np.testing.assert_almost_equal(f(data_valid), expected)
        assert np.all(np.isnan(f(data_invalid)))

    @pytest.mark.parametrize("exp_op", [exp, expm1])
    def test_exp_log1p(self, exp_log_mode, exp_op):
        # exp(log1p(x)) -> switch(x >= -1, x + 1, nan)
        # expm1(log1p(x)) -> switch(x >= -1, x, nan)
        data_valid = np.random.random((4, 3)).astype("float32") * 2 - 1
        data_valid[0, 0] = -1  # edge case
        data_invalid = data_valid - 2

        x = fmatrix()
        f = function([x], exp_op(log1p(x)), mode=exp_log_mode)
        graph = f.maker.fgraph.toposort()
        ops_graph = [
            node
            for node in graph
            if isinstance(node.op, Elemwise)
            and isinstance(node.op.scalar_op, ps.Log | ps.Log1p | ps.Exp | ps.Expm1)
        ]
        assert len(ops_graph) == 0

        if exp_op == exp:
            expected = data_valid + 1
        else:
            expected = data_valid
        np.testing.assert_almost_equal(f(data_valid), expected)
        assert np.all(np.isnan(f(data_invalid)))

    def test_exp_log1mexp(self):
        x = fvector("x")
        outputs = [exp(log1mexp(x)), expm1(log1mexp(x))]

        result = RewriteTester([x], outputs, include="stabilize")
        valid = x <= np.array([0.0], dtype=np.float32)
        nan = np.array([np.nan], dtype=np.float32)
        result.assert_graph(
            switch(valid, -expm1(x), nan),
            switch(valid, -exp(x), nan),
            strict_dtype=True,
        )

        data_valid = np.array([-0.5, -1e-18, 0.0], dtype=np.float32)
        data_invalid = data_valid + 1
        expected = [-np.expm1(data_valid), -np.exp(data_valid)]
        result.assert_allclose([data_valid], expected, rtol=1e-06)
        result.assert_allclose([data_invalid], np.full((2, 3), np.nan))

    def test_log1mexp_log(self, exp_log_mode):
        # log1mexp(log(x)) -> log1p(-x)
        rng = np.random.default_rng(1996)
        data_valid = rng.random((4, 3)).astype("float32")
        data_valid[0, 0] = 0  # edge case
        data_valid[0, 1] = 1  # another edge case
        data_invalid = np.concatenate([data_valid + 1.1, data_valid - 1.1])

        x = fmatrix()
        f = function([x], log1mexp(log(x)), mode=exp_log_mode.excluding("inplace"))
        assert equal_computations(
            f.maker.fgraph.outputs,
            [
                pt.switch(
                    x >= np.zeros((1, 1), dtype=_elemwise_int_dtype(x)),
                    pt.log1p(-x),
                    np.array([[np.nan]], dtype=np.float32),
                )
            ],
        )

        expected = np.log1p(-data_valid)
        np.testing.assert_almost_equal(f(data_valid), expected)
        assert np.all(np.isnan(f(data_invalid)))

    def test_log1mexp_log1mexp(self, exp_log_mode):
        # log1mexp(log1mexp(x)) -> x
        data_valid = -np.random.random((4, 3)).astype("float32")
        data_valid[0, 0] = 0  # edge case
        data_invalid = data_valid + 1.1

        x = fmatrix()
        f = function([x], log1mexp(log1mexp(x)), mode=exp_log_mode.excluding("inplace"))
        assert equal_computations(
            f.maker.fgraph.outputs,
            [
                pt.switch(
                    x <= np.zeros((1, 1), dtype=_elemwise_int_dtype(x)),
                    x,
                    np.array([[np.nan]], dtype=np.float32),
                )
            ],
        )

        expected = data_valid
        np.testing.assert_almost_equal(f(data_valid), expected)
        assert np.all(np.isnan(f(data_invalid)))

    def test_exp_log_nested_stabilize(self):
        x = pt.dscalar("x")
        guarded = switch(x >= 0.0, x, np.nan)
        outputs = [
            exp(log(exp(log(exp(x))))),
            exp(log(exp(log(x)))),
            exp(log(guarded)),
            softplus(log(guarded)),
            log(sigmoid(x) / sigmoid(-x)),
        ]

        result = RewriteTester([x], outputs, include="stabilize")
        result.assert_graph(
            exp(x), guarded, guarded, switch(x >= 0.0, log1p(x), np.nan), x
        )

        with np.errstate(invalid="ignore"):
            for value in (0.5, 0.0, -0.5, np.nan):
                result.assert_eval(value)

    def test_log_exp_complement_stabilization(self):
        p = pt.dvector("p")
        guarded = switch(p >= 0.0, p - 1.0, np.nan)
        outputs = [log(1 - exp(log(p))), log(-expm1(log(p))), log(-guarded)]

        result = RewriteTester([p], outputs, include=("canonicalize", "stabilize"))
        complement = switch(p >= np.array([0.0]), log1p(-p), np.array([np.nan]))
        result.assert_graph(complement, complement, complement)

        data = [1e-20, -1e-20, 1, 1.1, np.nan]
        log_complement = [-1e-20, np.nan, -np.inf, np.nan, np.nan]
        result.assert_allclose([data], [log_complement] * 3)

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    def test_log1p_inverse_domain_near_rounding_boundaries(self, dtype):
        x = pt.vector("x", dtype=dtype)
        one = np.array([1.0], dtype=dtype)
        zero = np.array([0.0], dtype=dtype)
        nan = np.array([np.nan], dtype=dtype)
        mask = pt.vector("mask", dtype="bool")
        negative_exp = mul(-one, exp(x))
        rounded_offset = add(-one, x)
        outputs = [
            exp(log1p(negative_exp)),
            expm1(log1p(negative_exp)),
            expm1(log1p(x - one)),
            expm1(log1p(-one - x)),
            expm1(log1p(switch(mask, rounded_offset, nan))),
        ]

        result = RewriteTester([x, mask], outputs, include="stabilize")
        complement = -expm1(x)
        result.assert_graph(
            switch(complement >= zero, complement, nan),
            switch(x <= zero, -exp(x), nan),
            switch(x >= zero, rounded_offset, nan),
            switch(x <= zero, -one - x, nan),
            switch(mask & (x >= zero), rounded_offset, nan),
            strict_dtype=True,
        )

        tiny = np.array(1e-20, dtype=dtype)
        data = np.array([-tiny, 0, tiny, np.nan], dtype=dtype)
        result.assert_allclose(
            [data, [True, True, False, True]],
            [
                [tiny, 0, np.nan, np.nan],
                [-1, -1, np.nan, np.nan],
                [np.nan, -1, -1, np.nan],
                [-1, -1, np.nan, np.nan],
                [np.nan, -1, np.nan, np.nan],
            ],
        )

    def test_log1p_nested_complement(self):
        p = pt.dvector("p")
        # Construct the intermediate that guarded cancellation can expose first.
        offset = switch(p >= 0.0, p - 1.0, np.nan)
        outputs = [
            log1p(log1mexp(log1mexp(expm1(log(p))))),
            log1p(log1mexp(log1mexp(offset))),
        ]

        result = RewriteTester([p], outputs, include=("canonicalize", "stabilize"))

        data = [-0.1, -1e-20, 0, 1e-20, 1, 1.1, np.nan]
        expected = [np.nan, np.nan, -np.inf, np.log(1e-20), 0, np.nan, np.nan]
        result.assert_allclose([data], [expected] * 2)

    def test_exp_log_preserves_stable_consumers(self):
        p, y = pt.dscalars("p", "y")
        v = pt.dvector("v")
        exp_log_p = exp(log(p))
        exp_log_v = exp(log(v))
        outputs = [
            log(exp_log_p - exp(y)),
            log(exp_log_p + exp(y)),
            log(exp_log_v.sum()),
            exp_log_v / exp_log_v.sum(),
            exp_log_v,
        ]

        result = RewriteTester(
            [p, y, v],
            outputs,
            include=("canonicalize", "stabilize"),
        )
        result.assert_graph(
            switch(pt.eq(y, -np.inf), log(p), log(p) + log1mexp(y - log(p))),
            pt.logaddexp(log(p), y),
            pt.logsumexp(log(v)),
            pt.special.softmax(log(v)),
            switch(v >= np.array([0.0]), v, np.array([np.nan])),
        )

        expected = [
            np.log(1e-20),
            np.log(2.0),
            np.log(1e308) + np.log(2.0),
            [0.5, 0.5],
            [1e308, 1e308],
        ]
        result.assert_allclose([1.0, -1e-20, np.array([1e308, 1e308])], expected)


class TestNanGuards:
    def test_nan_safe_useless_switch(self):
        x = pt.dvector("x")
        guard = exp(x) >= 0
        guarded_log1p = switch(x >= np.array([0.0]), log1p(x), np.array([np.nan]))
        outputs = [
            switch(guard, exp(x), np.nan),
            switch(guard, -softplus(-x), np.nan),
            switch(x >= -1, log(x), np.nan),
            switch(x >= -1, log1p(x), np.nan),
            guarded_log1p,
            switch(guard, np.array([3.0]), np.array([-np.inf])),
        ]
        result = RewriteTester([x], outputs, include="stabilize")
        result.assert_graph(
            exp(x),
            -softplus(-x),
            log(x),
            log1p(x),
            guarded_log1p,
            switch(~pt.isnan(x), np.array([3.0]), np.array([-np.inf])),
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            result.assert_eval(
                np.array([np.nan, -np.inf, -1000.0, -1.0, -0.5, 0, 1.0, np.inf])
            )


class TestExpLogSwitch:
    def test_log1mexp_log1p_neg(self):
        p = pt.dvector("p")
        in_support = pt.vector("in_support", dtype="bool")
        log_cdf = log1p(-p)
        outputs = [log1mexp(log_cdf), log1mexp(switch(in_support, log_cdf, -np.inf))]

        result = RewriteTester(
            [p, in_support], outputs, include=("canonicalize", "stabilize")
        )
        expected = switch(p <= np.array([1.0]), log(p), np.array([np.nan]))
        result.assert_graph(
            expected, switch(in_support, expected, np.array([-0.0])), strict_dtype=True
        )

        probabilities = np.array([-0.1, 0.0, 1e-20, 1.0, 1.1, np.nan])
        support = np.array([True, False, True, True, True, False])
        expected = [np.nan, -np.inf, np.log(1e-20), 0.0, np.nan, np.nan]
        result.assert_allclose(
            [probabilities, support],
            [expected, np.where(support, expected, -0.0)],
        )

    def test_log_exp_switch_nan_fallback(self):
        x = pt.dvector("x")
        c = pt.vector("c", dtype="bool")
        # Folding log(-1) exposes a NaN guard before log(sigmoid(x)).
        out = log(log(switch(c, -1.0, exp(sigmoid(x)))))

        result = RewriteTester([x, c], [out], include=("canonicalize", "stabilize"))
        result.assert_graph(switch(~c, -softplus(-x), np.array([np.nan])))

    def test_log1p_exp_through_switch(self):
        x = pt.dvector("x")
        c = pt.vector("c", dtype="bool")
        selected = switch(c, x, np.array([-np.inf]))
        outputs = [
            log1p(exp(selected)),
            log1p(switch(c, exp(x), 0.0)),
            log1p(switch(c, -exp(-x), 0.0)),
        ]

        result = RewriteTester([x, c], outputs, include=("canonicalize", "stabilize"))
        result.assert_graph(
            softplus(selected),
            switch(c, softplus(x), np.array([0.0])),
            switch(c, log1mexp(-x), np.array([0.0])),
            strict_dtype=True,
        )

        result.assert_allclose(
            [[1000.0, np.nan], [True, False]],
            [[1000.0, 0.0], [1000.0, 0.0], [0.0, 0.0]],
        )

    def test_guarded_inverse_through_switch(self):
        c = pt.vector("c", dtype="bool")
        x = pt.dvector("x")
        outputs = [exp(switch(c, log(x), -np.inf)), exp(switch(c, -np.inf, log(x)))]

        result = RewriteTester([c, x], outputs, include=("stabilize", "specialize"))
        zero = np.array([0.0])
        guarded = switch(x >= zero, x, np.array([np.nan]))
        result.assert_graph(switch(c, guarded, zero), switch(c, zero, guarded))

        result.assert_eval([True, False, True], [0.0, 0.5, 2.0])

    def test_log1mexp_log1mexp_switch_gradient(self):
        condition = pt.vector("condition", dtype="bool")
        x = pt.dvector("x")
        out = log1mexp(switch(condition, log1mexp(x), -np.inf))

        result = RewriteTester(
            [condition, x], [out], include=("canonicalize", "stabilize")
        )
        expected = switch(
            condition,
            switch(x <= np.array([0.0]), x, np.array([np.nan])),
            np.array([-0.0]),
        )
        result.assert_graph(expected, strict_dtype=True)

        condition, x = result.rewr_fg.inputs
        [out] = result.rewr_fg.outputs
        gradient = function(
            [condition, x], pytensor.grad(out.sum(), x), mode=Mode(linker="py")
        )
        np.testing.assert_array_equal(
            gradient([True, False], [-1000.0, -1.0]), [1.0, 0.0]
        )
        np.testing.assert_array_equal(
            gradient([False, True], [-1000.0, -1.0]), [0.0, 1.0]
        )
