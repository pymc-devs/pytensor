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
from pytensor.tensor.math import log, mul, sqrt, true_div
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
        """Check that we don't downcast during the rewrite.

        Regression test for: https://github.com/pymc-devs/pytensor/issues/1037
        """
        cond = scalar("cond", dtype="bool")
        # The zero branch upcasts the output, so we can't ignore its dtype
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

            # If the rewrite doesn't happen before constant_folding, the middle term will be nan
            np.testing.assert_allclose(out.eval(), [1.5**2, 0, -np.inf])
