import numpy as np
import pytest

import pytensor
import pytensor.tensor as pt
from pytensor.compile.mode import Mode
from pytensor.graph.rewriting.basic import check_stack_trace
from pytensor.tensor.rewriting.math.sigmoid import local_sigmoid_from_reciprocal
from tests.unittest_tools import RewriteTester


# Canonicalize the inputs before stabilization.
STABILIZATION_PASSES = ("canonicalize", "stabilize")
SPECIALIZATION_PASSES = (*STABILIZATION_PASSES, "specialize")


def test_sigmoid_quotients():
    """Stabilize exponential quotients and preserve unmatched factors."""
    x = pt.dvector("x")
    exp_x, exp_neg_x = pt.exp(x), pt.exp(-x)
    denom, neg_denom = 1 + exp_x, 1 + exp_neg_x
    p = pt.sigmoid(x)
    outputs = [
        exp_x / denom,
        1.0 / neg_denom,
        pt.fill(x, -1.0) / neg_denom,
        (pt.fill(x, -1.0) * exp_x) / (denom * neg_denom),
    ]
    result = RewriteTester([x], outputs, include=SPECIALIZATION_PASSES)
    result.assert_graph(p, p, -p, -(p * p))
    result.assert_eval(np.array([-2.0, 0.5, 2.0]))

    p_tail = np.array([0.0, 1.0])
    result.assert_allclose(
        [np.array([-800.0, 800.0])],
        [p_tail, p_tail, -p_tail, -(p_tail**2)],
    )

    x, c, d = pt.dscalars("x", "c", "d")
    exp_x, exp_neg_x = pt.exp(x), pt.exp(-x)
    p = pt.sigmoid(x)
    almost_one = np.nextafter(1.0, 0.0)
    outputs = [
        exp_x / (2 + exp_x),
        exp_x / (1 - exp_x),
        pt.exp(1 + x) / (1 + exp_x),
        1.1 / (1 + exp_neg_x),
        -1.0 / (1 - exp_neg_x),
        -exp_x / ((1 + exp_x) * (2 + exp_neg_x)),
        -exp_x / ((2 + exp_x) * (1 + exp_neg_x)),
        2 / (2 + exp_x),
        (c * exp_x) * d / (1 + exp_x),
        (c * exp_x) / ((1 + exp_neg_x) * (1 + exp_x) * d),
        exp_x / (almost_one + exp_x),
    ]
    result = RewriteTester([x, c, d], outputs, include=SPECIALIZATION_PASSES)
    result.assert_graph(
        outputs[0],
        pt.reciprocal(pt.expm1(-x)),
        pt.sigmoid(-x) * pt.exp(1 + x),
        p * 1.1,
        pt.reciprocal(pt.expm1(-x)),
        -(p / (2 + exp_neg_x)),
        -(p * exp_x / (2 + exp_x)),
        outputs[7],
        pt.mul(c, p, d),
        pt.mul(p, c, p) / d,
        outputs[-1],
    )
    result.assert_eval(0.5, -2.0, 3.0)


def test_nested_sigmoid_quotients():
    """Match both exponentials before the outer quotient can overflow."""
    x, y = pt.fscalars("x", "y")
    wide = pt.dscalar("wide")
    u, v = pt.exp(x), pt.exp(y)
    inner = (u * v) / (1 + u)
    outputs = [
        inner / (1 + v),
        wide * inner / (1 + v),
    ]
    result = RewriteTester([x, y, wide], outputs, include=STABILIZATION_PASSES)
    p, q = pt.sigmoid(x), pt.sigmoid(y)
    result.assert_graph(p * q, pt.mul(wide, p, q), strict_dtype=True)
    result.assert_eval(1, 2, 2, rtol=1e-6)
    result.assert_allclose([1, 90, 2], [0.7310586, 1.4621172])


def test_sigmoid_from_reciprocal():
    """Stabilize a reciprocal of one plus an exponential."""
    x = pt.dscalar("x")
    result = RewriteTester(
        [x],
        [pt.reciprocal(1 + pt.exp(x))],
        include=None,
        custom_rewrite=local_sigmoid_from_reciprocal,
    )
    result.assert_graph(pt.sigmoid(-x))
    result.assert_eval(0.5)
    result.assert_allclose([-800.0], [1.0])


def test_sigmoid_complements():
    """Recognize both complement forms and preserve the promoted output dtype."""
    x = pt.fscalar("x")
    y = pt.dscalar("y")
    one32, one64 = np.float32(1), np.float64(1)
    almost_one = np.nextafter(one64, 0) - pt.sigmoid(y)
    result = RewriteTester(
        [x, y],
        [
            one32 - pt.sigmoid(x),
            one64 - pt.sigmoid(x),
            one32 - pt.sigmoid(y),
            almost_one,
        ],
    )
    result.assert_graph(
        pt.sigmoid(-x),
        pt.cast(pt.sigmoid(-x), "float64"),
        pt.sigmoid(-y),
        almost_one,
        strict_dtype=True,
    )
    result.assert_eval(np.float32(0.25), -0.5, rtol=1e-6)

    x = pt.dscalar("x")
    p = pt.sigmoid(x)
    q = pt.sigmoid(-x)
    result = RewriteTester([x], [1 - p, 1 + (-p)], include=STABILIZATION_PASSES)
    result.assert_graph(q, q)
    result.assert_eval(0.5)


def test_sigmoid_complement_signed_integer_wraparound():
    """We allow signed integer negation even though the minimum wraps to itself."""
    x = pt.vector("x", dtype="int8")
    result = RewriteTester([x], [1 - pt.sigmoid(x)], include=STABILIZATION_PASSES)
    result.assert_graph(pt.sigmoid(-x))

    # The original gives [1, 1], but negating -128 wraps to -128 in int8.
    values = np.array([-127, -128], dtype="int8")
    result.assert_allclose([values], [[1.0, 0.0]])


def test_sigmoid_upper_bound():
    x = pt.dvector("x")
    p = pt.sigmoid(x)
    one = np.array([1.0])
    almost_one = np.nextafter(one, 0)
    outputs = [p >= 0, p <= 1, pt.ge(one, p), p < almost_one, p > one]

    result = RewriteTester([x], outputs, include=STABILIZATION_PASSES)
    valid = ~pt.isnan(x)
    result.assert_graph(
        valid, valid, valid, p < almost_one, pt.alloc(np.array(False), p.shape[0])
    )

    result.assert_eval(np.array([-np.inf, 0, 1000, np.inf, np.nan]))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_sigmoid_strict_bounds(dtype):
    x = pt.vector("x", dtype=dtype)
    p = pt.sigmoid(x)
    outputs = [p > 0, pt.lt(0, p), p < 1, pt.gt(1, p), p <= 0, p >= 1]

    result = RewriteTester([x], outputs, include=STABILIZATION_PASSES)
    inf = np.array([np.inf], dtype=dtype)
    lower = x > -inf
    upper = x < inf
    result.assert_graph(
        lower, lower, upper, upper, pt.eq(x, -inf), pt.eq(x, inf), strict_dtype=True
    )

    data = np.array([-np.inf, -1000, 0, 1000, np.inf, np.nan], dtype=dtype)
    result.assert_allclose(
        [data],
        [data > -np.inf] * 2 + [data < np.inf] * 2 + [data == -np.inf, data == np.inf],
    )


def test_sigmoid_logit():
    """Cancel a sigmoid applied to a logit."""
    x = pt.fmatrix("x")
    result = RewriteTester(
        [x], [pt.sigmoid(pt.log(x / (1 - x)))], include=STABILIZATION_PASSES
    )
    result.assert_graph(x)
    result.assert_eval(np.array([[0.25, 0.5, 0.75]], dtype="float32"))


def test_log_sigmoid_to_softplus():
    """Rewrite log sigmoids and their complements through reshapes."""
    x = pt.dmatrix("x")
    p = pt.sigmoid(x)
    almost_one = pt.constant([[np.nextafter(1.0, 2.0)]])
    outputs = [
        pt.log(p),
        pt.log(1 - p),
        pt.log(1 - p.flatten()),
        pt.log(1 - p.reshape([x.size])),
        pt.log(almost_one - p),
    ]
    result = RewriteTester([x], outputs, include=SPECIALIZATION_PASSES)
    result.assert_graph(
        -pt.softplus(-x),
        -pt.softplus(x),
        -pt.softplus(x.flatten()),
        -pt.softplus(x.reshape([x.size])),
        outputs[-1],
    )
    result.assert_eval(np.array([[-0.5, 0.25], [0.75, -1.0]]))


def test_log1p_neg_sigmoid_to_softplus():
    """Use softplus to keep the log of a sigmoid complement finite."""
    x = pt.dscalar("x")
    p = pt.sigmoid(x)
    stable = -pt.softplus(x)
    result = RewriteTester(
        [x], [pt.log1p(-p), pt.log1p(-1.0 * p)], include=STABILIZATION_PASSES
    )
    result.assert_graph(stable, stable)
    result.assert_eval(0.5)
    result.assert_allclose([37.0], [-37.0, -37.0])


def test_exp_sigmoid_products():
    """Simplify exponential and sigmoid pairs and preserve other factors and signs."""
    x, y = pt.dvectors("x", "y")
    p, q = pt.sigmoid(x), pt.sigmoid(-x)
    exp_x, exp_neg_x = pt.exp(x), pt.exp(-x)
    almost_negative = pt.constant([np.nextafter(-1.0, 0.0)]) * x
    nonmatch = p * pt.exp(almost_negative)
    outputs = [
        q * exp_x,
        p * exp_neg_x,
        -(-(-p)) * exp_neg_x,
        (q * y) * (exp_x * pt.sigmoid(y)) * pt.exp(-y),
        p * pt.sigmoid(-y) * -exp_neg_x * pt.exp(x * y) * pt.exp(y),
        exp_neg_x * -exp_neg_x * (-p * -p),
        -exp_x * -q * -exp_neg_x,
        nonmatch,
    ]
    result = RewriteTester([x, y], outputs, include=SPECIALIZATION_PASSES)
    result.assert_graph(
        p,
        q,
        -q,
        pt.mul(p, y, pt.sigmoid(-y)),
        -pt.mul(q, pt.sigmoid(y), pt.exp(x * y)),
        -pt.sqr(q),
        -q,
        p * pt.exp(-(pt.constant([np.nextafter(1.0, 0.0)]) * x)),
    )
    assert check_stack_trace(result.rewr_fg, ops_to_check=pt.sigmoid)
    result.assert_eval(np.array([-0.5, 0.25]), np.array([0.75, -1.0]))


def test_sigmoid_ratios():
    """Stabilize both odds ratios and require exactly opposing arguments."""
    x = pt.dscalar("x")
    p, q = pt.sigmoid(x), pt.sigmoid(-x)
    exp_x, exp_neg_x = pt.exp(x), pt.exp(-x)
    result = RewriteTester(
        [x],
        [p / (1 - p), (1 - p) / p, p / q, q / p, exp_x * q / p],
        include=STABILIZATION_PASSES,
    )
    result.assert_graph(
        exp_x, exp_neg_x, exp_x, exp_neg_x, pt.constant(1.0, dtype=x.dtype)
    )
    result.assert_eval(np.array(0.5))

    ratio = p / pt.sigmoid(np.nextafter(-1.0, 0.0) * x)
    expected = p / pt.sigmoid(-(np.nextafter(1.0, 0.0) * x))
    RewriteTester([x], [ratio], include=STABILIZATION_PASSES).assert_graph(expected)


def test_sigmoid_complements_after_exp_quotients():
    """Compose quotient stabilization with sigmoid complements and their logarithms."""
    x = pt.fscalar("x")
    exp_x = pt.exp(x)
    q = pt.sigmoid(-x)
    complement = 1 - exp_x / (1 + exp_x)
    inverse = 1 / (1 + exp_x)
    outputs = [complement, 1 - 1 / (1 + pt.exp(-x)), inverse, -x]
    result = RewriteTester([x], outputs, include=SPECIALIZATION_PASSES)
    result.assert_graph(q, q, q, -x)
    result.assert_eval(np.float32(0.5))

    result = RewriteTester([x], [pt.log(complement)], include=STABILIZATION_PASSES)
    result.assert_graph(-pt.softplus(x))
    result.assert_eval(np.float32(0.5), rtol=1e-6)


def test_sigmoid_rewrites_after_exp_log_cancellation():
    """Stabilize forms exposed by exp/log cancellation during specialization."""

    def log_odds_of_sigmoid(x):
        return pt.log(pt.sigmoid(x) / pt.sigmoid(-x))

    x = pt.dscalar("x")
    p = pt.sigmoid(x)
    delayed_p = log_odds_of_sigmoid(p)
    delayed_denominator = log_odds_of_sigmoid(1 + pt.exp(x))
    outputs = [
        pt.log(p / (1 - p)),
        1 - delayed_p,
        pt.log(delayed_p),
        pt.log1p(-delayed_p),
        pt.exp(x) * pt.sigmoid(log_odds_of_sigmoid(-x)),
        pt.exp(x) / delayed_denominator,
        pt.reciprocal(delayed_denominator),
    ]
    result = RewriteTester([x], outputs, include=SPECIALIZATION_PASSES)
    result.assert_graph(
        x, pt.sigmoid(-x), -pt.softplus(-x), -pt.softplus(x), p, p, pt.sigmoid(-x)
    )
    result.assert_eval(0.5)


@pytest.mark.parametrize("additive", [False, True], ids=["subtract", "add"])
def test_log_sigmoid_complement_gradient(additive):
    """Keep the gradient of the log complement finite in the positive tail."""
    x, rate = pt.dmatrix("x"), pt.dscalar("rate")
    p = pt.sigmoid(x)
    complement = 1 + (-p) if additive else 1 - p
    loss = pt.log(complement).mean()
    update = x - rate * pytensor.grad(loss, x)
    f = pytensor.function(
        [x, rate], update, mode=Mode(linker="py", optimizer="fast_run")
    )
    values = np.array([[50.0, 800.0]])
    np.testing.assert_allclose(f(values, 0.1), values + 0.05)
