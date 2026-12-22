import copy

import numpy as np
import pytest

import pytensor
import pytensor.tensor as pt
from pytensor.compile.maker import function
from pytensor.compile.mode import get_default_mode
from pytensor.graph.basic import equal_computations
from pytensor.graph.fg import FunctionGraph
from pytensor.tensor.basic import constant, switch
from pytensor.tensor.math import exp, log, mul, sqrt, true_div
from pytensor.tensor.rewriting.math.switch import (
    local_div_switch_sink,
    local_mul_switch_sink,
)
from pytensor.tensor.type import (
    TensorType,
    dmatrix,
    dscalar,
    dvector,
    scalar,
    values_eq_approx_remove_nan,
)
from tests.unittest_tools import RewriteTester


class TestGuardSwitchNaNs:
    def test_unary_mask(self):
        """The mask can move through abs(0) = 0 but must stop before exp(0) = 1."""
        mask = pt.vector("mask", dtype="bool")
        x, y = dvector("x"), dvector("y")
        masked = switch(mask, x, 0)
        unchanged = exp(masked) / y
        result = RewriteTester(
            [mask, x, y], [abs(masked) / y, unchanged], include="guard_switch_nans"
        )
        result.assert_graph(switch(mask, abs(x) / y, 0), unchanged)
        result.assert_allclose(
            ([True, False], [-2, 3], [2, 0]), [[1, 0], [np.exp(-2) / 2, np.inf]]
        )

    def test_sum_guard_through_mul_and_div(self):
        """A single guard must cover both the scaling and the division."""
        mask = pt.matrix("mask", dtype="bool")
        x = dvector("x")
        counts = switch(mask, 1.0, 0.0).sum(axis=0)
        grad = 0.5 * counts / sqrt(x)
        result = RewriteTester([mask, x], [grad], include="guard_switch_nans")
        result.assert_graph(switch(mask.any(axis=0), grad, 0))
        result.assert_eval([[True, False], [True, False]], [1, 4])

    def test_sum_guard(self):
        """The guard reduces the mask with any or all over the summed axes."""
        mask = pt.matrix("mask", dtype="bool")
        x = pt.dmatrix("x")
        left = pt.switch(mask, x, 0).sum(axis=0)
        right = pt.switch(mask, 0, x).sum(axis=1)
        scale = pt.dscalar("scale")
        cast_left = left.astype("float32")[None, :] / scale
        cast_right = scale * right[:, None].astype("float32")
        unchanged = [
            left,
            scale / left,
            # A switch with a literal zero would promote this result to int.
            (left / scale).astype("bool"),
            pt.switch(mask, x, 1).sum() * scale,
            pt.switch(mask.any(axis=0), left.astype("float32") / scale, 0),
        ]
        result = RewriteTester(
            [mask, x, scale],
            [
                left / scale,
                scale * right,
                cast_left,
                cast_right,
                left * 2,
                right / 2,
                *unchanged,
            ],
            include="guard_switch_nans",
        )
        result.assert_graph(
            pt.switch(mask.any(axis=0), left / scale, 0),
            pt.switch(mask.all(axis=1), 0, scale * right),
            pt.switch(mask.any(axis=0, keepdims=True), cast_left, 0),
            pt.switch(mask.all(axis=1, keepdims=True), 0, cast_right),
            pt.switch(mask.any(axis=0), left * 2, 0),
            pt.switch(mask.all(axis=1), 0, right / 2),
            *unchanged,
        )
        result.assert_eval([[True, True], [False, True]], [[1, 2], [3, 4]], 2.0)

    def test_shared_guard(self):
        """Each result gets the shared guard and retains its inner switches."""
        mask, cond = (pt.vector(name, dtype="bool") for name in ("mask", "cond"))
        x, y = dvector("x"), dvector("y")
        masked = switch(mask, x, 0)
        left = switch(cond, masked, 0)
        right = switch(cond, 0, -masked)
        # The second term can contribute even when the mask is false.
        unchanged = [
            masked + switch(mask, 0, y),
            masked + switch(cond, 0, exp(switch(mask, y, 0))),
        ]
        result = RewriteTester(
            [mask, cond, x, y],
            [left - right, (left + right) * y, *unchanged],
            include="guard_switch_nans",
        )
        a, b = switch(cond, x, 0), switch(cond, 0, -x)
        result.assert_graph(
            switch(mask, a - b, 0), switch(mask, (a + b) * y, 0), *unchanged
        )
        result.assert_eval(
            [True, True, False], [True, False, False], [1, 2, 3], [4, 5, 6]
        )

    def test_nested_guards(self):
        """Only the quotient uses both guards. The sum shares just a."""
        a, b = (pt.vector(name, dtype="bool") for name in ("a", "b"))
        x, y = dvector("x"), dvector("y")
        masked = switch(a, x, 0)
        quotient = switch(b, masked, 0) / y
        result = RewriteTester(
            [a, b, x, y], [quotient, masked + quotient], include="guard_switch_nans"
        )
        result.assert_graph(
            switch(a & b, x / y, 0),
            switch(a, x + switch(b, x / y, 0), 0),
        )
        result.assert_allclose(
            ([True, True, False], [True, False, True], [2, 3, 4], [2, 0, 0]),
            [[1, 0, 0], [3, 3, 0]],
        )

    def test_repeated_guard(self):
        """A repeated condition needs one switch, but both zero shapes matter."""
        mask = pt.vector("mask", dtype="bool")
        x, y = dvector("x"), dvector("y")
        m, n = pt.iscalars("m", "n")
        left, right = pt.zeros(m, dtype=x.dtype), pt.zeros(n, dtype=x.dtype)
        masked = switch(mask, switch(mask, x, left), right)
        result = RewriteTester(
            [mask, x, y, m, n], [masked / y], include="guard_switch_nans"
        )
        result.assert_graph(switch(mask, x / y, pt.broadcast_arrays(left, right)[0]))
        result.assert_eval([True, False], [2, 3], [1, 2], 2, 2)
        for lengths in [(2, 3), (3, 2)]:
            with pytest.raises(ValueError, match="broadcast"):
                result.rewr_fn([True, False], [2, 3], [1, 2], *lengths)

    def test_masked_condition(self):
        """A downstream switch must use the rewritten condition."""
        mask = pt.vector("mask", dtype="bool")
        x, y = dvector("x"), dvector("y")
        cond = switch(mask, x, 0) * y
        masked = switch(cond, 0, x)
        result = RewriteTester(
            [mask, x, y], [masked * y, masked.sum() * y], include="guard_switch_nans"
        )
        expected = switch(switch(mask, x * y, 0), 0, x)
        result.assert_graph(expected * y, expected.sum() * y)
        result.assert_eval([False, True], [1, 2], [3, 4])


class TestSwitchGradients:
    @pytest.mark.parametrize("dtype", ["float64", "float32"])
    def test_broadcasted_by_mask(self, dtype):
        """Each true entry in the vector mask contributes 1/x to the gradient."""
        x = scalar("x", dtype=dtype)
        loss = switch(x > [1.0, 2.0], pt.log(x), np.float64(0)).sum()
        fn = function([x], [loss, pytensor.grad(loss, x)])

        np.testing.assert_array_equal(fn(0.0), [0.0, 0.0])
        np.testing.assert_allclose(fn(1.5), [np.log(1.5), 1 / 1.5])
        np.testing.assert_allclose(fn(4.0), [2 * np.log(4.0), 0.5])

    def test_constant_mask(self):
        """Folding the mask must preserve zero gradients in inactive columns."""
        mask = constant([[1, 0], [1, 0]]) > 0
        x = dvector("x")
        # For sqrt the guard must propagate through a factor of 0.5 before folding.
        grads = [pytensor.grad(switch(mask, op(x), 0.0).sum(), x) for op in (log, sqrt)]
        fn = function([x], grads)
        np.testing.assert_array_equal(fn([1, 0]), [[2, 0], [1, 0]])
        np.testing.assert_array_equal(fn([0, 1]), [[np.inf, 0], [np.inf, 0]])

    def test_shared_masked_sum(self):
        """The gradient of z + z**2 must vanish when no entry selects it."""
        mask = pt.vector("mask", dtype="bool")
        x = dscalar("x")
        z = log(x)
        # The linear term contributes a bare masked sum to the gradient of z.
        cost = switch(mask, z + z**2, 0).sum()
        fn = function([mask, x], pytensor.grad(cost, x))
        assert fn([False, False], 0) == 0
        np.testing.assert_allclose(fn([True, False], 2), 0.5 + np.log(2))

    def test_broadcasted_by_other_branch(self):
        """The vector branch determines how many times log(x) contributes."""
        mask = scalar("mask", dtype="bool")
        x, y = dscalar("x"), dvector("y")
        cost = switch(mask, pt.log(x), y).sum()
        fn = function([mask, x, y], pytensor.grad(cost, x))

        assert fn(False, 0, [1, 2, 3]) == 0
        assert fn(True, 2, [1, 2, 3]) == 1.5

    def test_matrix_mask(self):
        """Only columns that select a singular branch get infinite gradients."""
        mask = pt.matrix("mask", dtype="bool")
        x, y = dvector("x"), dvector("y")
        # Broadcast one branch implicitly and the other through an explicit Alloc.
        cost = switch(mask, pt.sqrt(x), pt.alloc(pt.log1mexp(-y), *mask.shape)).sum()
        fn = function([mask, x, y], pytensor.grad(cost, [x, y]))

        # Each branch has a singular derivative in a column where it is never used.
        dx, dy = fn([[False, True, True], [False, False, True]], [0, 4, 4], [1, 2, 0])
        np.testing.assert_allclose(dx, [0, 0.25, 0.5])
        np.testing.assert_allclose(dy, [2 / np.expm1(1), 1 / np.expm1(2), 0])

        # Selecting those same singularities must still give infinite derivatives.
        dx, dy = fn([[True, False]], [0, 1], [1, 0])
        np.testing.assert_array_equal(dx, [np.inf, 0])
        np.testing.assert_array_equal(dy, [0, np.inf])

    @pytest.mark.parametrize("linear_fallback", [False, True], ids=["zero", "linear"])
    def test_nested_masks(self, linear_fallback):
        """At x=1 only the fallback contributes to the gradient."""
        x = dvector("x")
        z = pt.special.logit(x)
        fallback = x if linear_fallback else 0
        loss = switch(x > 0, switch(x < 1, z - z**2, fallback), 0).sum()
        grad = function([x], pytensor.grad(loss, x))
        expected = [0, 4, 1 if linear_fallback else 0]
        np.testing.assert_array_equal(grad([0, 0.5, 1]), expected)

    def test_nested_complementary_masks(self):
        """Both branches use z, so autodiff adds their contributions to dL/dz.

        The left branch contributes -1 at x = 0.25 and the right contributes
        +1 at x = 0.75. At either endpoint the sum is zero. Differentiating
        the logit divides that sum by x * (1 - x), so both endpoint checks
        must guard the division to avoid 0/0.
        """
        x = dvector("x")
        z = pt.special.logit(x)
        below_half = x < 0.5
        left = switch(below_half, -z, 0)
        right = switch(~below_half, z, 0)
        loss = switch(x <= 0, 0, switch(x >= 1, 0, left + right)).sum()
        grad = function([x], pytensor.grad(loss, x))
        np.testing.assert_allclose(grad([0, 0.25, 0.75, 1]), [0, -16 / 3, 16 / 3, 0])

    def test_shared_intermediate(self):
        """An unused infinite censoring bound must contribute zero to the gradient."""
        bounds = pt.constant(np.array([-1.0, 1.0, np.inf]))
        values = pt.dmatrix("values")
        scale = pt.dscalar("scale")
        z = bounds / scale
        tail = pt.switch(z < 0, -z, -(z**2))
        loss = pt.switch(pt.eq(values, bounds), tail, 0).sum()
        grad = function([values, scale], pytensor.grad(loss, scale))

        # The two pieces contribute -1 and 2. The unused column must avoid 0 * inf.
        assert grad([[-1, 1, 0.5], [0, 0, 0]], 1) == 1
        assert grad([[0, 0, 0.5], [0, 0, 0]], 1) == 0


class TestLocalSwitchSink:
    def setup_method(self):
        # condition values
        self.condm = np.asarray([[0.1, 0, 1, -1], [0.0, 0.0, 0.0, 0.0], [1, 1, 1, 1]])
        self.condv = np.asarray([0.1, 0, 1, -1])
        self.conds = [0.1, 0, 1, -1]

        # x values
        self.xm = np.ones((3, 4))
        self.xv = np.ones((4,))
        self.xs = 1.0

        # expected results
        self.resm = (
            [np.asarray([[1, 0, 1, 0], [0, 0, 0, 0], [1, 1, 1, 1]])] * 3
            + [np.asarray([[1, 0, 1, 0], [1, 0, 1, 0], [1, 0, 1, 0]])]
            + 2 * [np.asarray([[1, 0, 1, 0]])]
            + [[np.ones((3, 4)), np.zeros((3, 4)), np.ones((3, 4)), np.zeros((3, 4))]]
            + [[np.ones((4,)), np.zeros((4,)), np.ones((4,)), np.zeros((4,))]]
            + [[np.asarray(1.0), np.asarray(0.0), np.asarray(1.0), np.asarray(0.0)]]
        )

        self.mode = (
            get_default_mode()
            .including("canonicalize", "fast_run")
            .excluding("gpu", "fusion")
        )
        self.mode = copy.copy(self.mode)
        self.mode.check_isfinite = False

    def function_remove_nan(self, *args, **kwargs):
        """Wrapper around function for this test.

        It disables checking for NaNs removed by rewrites in `DebugMode`
        (it has false positives in that case).
        """
        f = function(*args, **kwargs)

        def wrapped_f(*args, **kwargs):
            # This is a bit ugly since it changes the global value of
            # TensorType.values_eq_approx.
            old_values_eq_approx = staticmethod(TensorType.values_eq_approx)
            TensorType.values_eq_approx = staticmethod(values_eq_approx_remove_nan)
            try:
                out = f(*args, **kwargs)
            finally:
                TensorType.values_eq_approx = old_values_eq_approx
            return out

        return wrapped_f

    def test_local_mul_switch_sink(self):
        """A switch selecting zero must mask a NaN in the other factor."""
        c = dscalar()
        idx = 0
        for condition in [
            (dmatrix("cond"), self.condm),
            (dvector("cond"), self.condv),
            (dscalar("cond"), self.conds),
        ]:
            for x in [
                (dmatrix("x"), self.xm),
                (dvector("x"), self.xv),
                (dscalar("x"), self.xs),
            ]:
                y = mul(
                    pt.switch(condition[0] > 0, 1.0 * x[0], 0.0 * x[0]),
                    pt.switch(condition[0] > 0, 1.0 * x[0], log(c) * x[0]),
                )
                f = self.function_remove_nan(
                    [condition[0], x[0], c], [y], mode=self.mode
                )
                if isinstance(condition[1], list):
                    for i in range(len(condition[1])):
                        res = f(condition[1][i], x[1], -1)
                        assert (
                            res == np.asarray(self.resm[idx][i])
                        ).sum() == self.resm[idx][i].size
                else:
                    res = f(condition[1], x[1], -1)
                    assert (res == np.asarray(self.resm[idx])).sum() == self.resm[
                        idx
                    ].size
                idx += 1

        # This case prevented a rewrite from being applied in the past
        x = dscalar("x")
        y = pt.switch(x < 7, x, sqrt(x - 7))
        f = self.function_remove_nan([x], pytensor.gradient.grad(y, x), self.mode)
        assert f(5) == 1, f(5)

    def test_local_div_switch_sink(self):
        """A switch selecting a zero numerator must mask a NaN denominator."""
        c = dscalar()
        idx = 0
        for condition in [
            (dmatrix("cond"), self.condm),
            (dvector("cond"), self.condv),
            (dscalar("cond"), self.conds),
        ]:
            for x in [
                (dmatrix("x"), self.xm),
                (dvector("x"), self.xv),
                (dscalar("x"), self.xs),
            ]:
                y = true_div(
                    pt.switch(condition[0] > 0, 1.0 * x[0], 0.0 * x[0]),
                    pt.switch(condition[0] > 0, 1.0 * x[0], log(c) * x[0]),
                )
                f = self.function_remove_nan(
                    [condition[0], x[0], c], [y], mode=self.mode
                )
                if isinstance(condition[1], list):
                    for i in range(len(condition[1])):
                        res = f(condition[1][i], x[1], -1)
                        assert (
                            res == np.asarray(self.resm[idx][i])
                        ).sum() == self.resm[idx][i].size
                else:
                    res = f(condition[1], x[1], -1)
                    assert (res == np.asarray(self.resm[idx])).sum() == self.resm[
                        idx
                    ].size
                idx += 1

    @pytest.mark.parametrize(
        "op, rewrite", [(mul, local_mul_switch_sink), (true_div, local_div_switch_sink)]
    )
    def test_local_mul_div_switch_sink_cast(self, op, rewrite):
        """The zero branch still determines the wider dtype after rewriting."""
        # Regression for https://github.com/pymc-devs/pytensor/issues/1037
        cond = scalar("cond", dtype="bool")
        zero_branch = constant(np.array(0, dtype="float64"), name="zero_branch")
        other_branch = scalar("other_branch", dtype="float32")
        outer_var = scalar("outer_var", dtype="bool")

        out = op(switch(cond, zero_branch, other_branch), outer_var)
        fgraph = FunctionGraph(outputs=[out], clone=False)
        [new_out] = rewrite.transform(fgraph, out.owner)
        assert new_out.type.dtype == out.type.dtype

        expected_out = switch(cond, zero_branch, op(other_branch, outer_var))
        assert equal_computations([new_out], [expected_out])

    @pytest.mark.parametrize(
        "op, rewrite", [(mul, local_mul_switch_sink), (true_div, local_div_switch_sink)]
    )
    def test_local_mul_div_switch_sink_branch_order(self, op, rewrite):
        """The zero stays on its original side of the switch."""
        cond = scalar("cond", dtype="bool")
        zero_branch = constant(np.array(0.0, dtype="float64"), "zero_branch")
        other_branch = scalar("other_branch", dtype="float64")
        outer_var = scalar("outer_var", dtype="float64")

        left = op(switch(cond, zero_branch, other_branch), outer_var)
        right = op(switch(cond, other_branch, zero_branch), outer_var)
        fgraph = FunctionGraph(outputs=[left, right], clone=False)
        [new_left] = rewrite.transform(fgraph, left.owner)
        [new_right] = rewrite.transform(fgraph, right.owner)

        expected_left = switch(cond, zero_branch, op(other_branch, outer_var))
        expected_right = switch(cond, op(other_branch, outer_var), zero_branch)
        assert equal_computations(
            [new_left, new_right], [expected_left, expected_right]
        )

    def test_safe_constant_fold(self):
        """The masked product stays zero after constant folding, even with -inf."""
        inner_mul = [1.5, 0, 1]
        outer_mul = [1.5, -np.inf, -np.inf]
        valid = [True, False, True]

        for inner_zero in (
            pt.expand_dims(np.array(0), 0),
            pt.zeros((3,)),
        ):
            out = (
                switch(
                    valid,
                    inner_mul,
                    inner_zero,
                )
                * outer_mul
            )

            np.testing.assert_allclose(out.eval(), [1.5**2, 0, -np.inf])
