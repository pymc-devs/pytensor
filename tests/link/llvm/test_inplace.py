"""Tasks that overwrite an input: what the op destroys (`destroy_map`), where the
planner sees that nothing else reads the memory (the input is `writable`), and what the
emitter does with it (`TensorOutput.may_overwrite`, `overwrite`)."""

import numpy as np
import pytest

import pytensor
import pytensor.tensor as pt
from pytensor import In
from pytensor.compile.builders import OpFromGraph
from pytensor.compile.mode import get_mode
from pytensor.graph.basic import Apply
from pytensor.graph.destroyhandler import DestroyHandler
from pytensor.graph.fg import FunctionGraph
from pytensor.graph.op import Op
from pytensor.tensor.blockwise import Blockwise


pytest.importorskip("pytensor_llvm.ir")


from pytensor.link.llvm.codegen.kernel_module import KernelModule
from pytensor.link.llvm.codegen.node import build_node_function
from pytensor.link.llvm.codegen.num import load, store
from pytensor.link.llvm.planning.memory import plan_memory
from pytensor.link.llvm.planning.signature import (
    Passing,
    can_update_in_place,
    node_outputs,
)
from pytensor.link.llvm.program import Options, build_program
from pytensor.link.llvm.registry import llvm_emit
from pytensor.link.numba.dispatch.basic import numba_funcify, numba_njit
from tests.link.llvm.test_aliasing import (
    check_memory_plan,
    created,
    layout_ctx,
    planner,
    step,
)


# (fused, a chain of Elemwise is one loop and has nothing to overwrite)
MODE = get_mode("LLVM").excluding("fusion")
P, R = Passing.CALLER_BUFFER, Passing.CALLEE_SLOT


def compiled(inputs, outputs, mode=MODE):
    f = pytensor.function(inputs, outputs, mode=mode)
    return f, f.maker.linker.stats


def expected(inputs, outputs, *args):
    inputs = [getattr(i, "variable", i) for i in inputs]
    return pytensor.function(inputs, outputs, mode="FAST_COMPILE")(*args)


def validated(inputs, outputs):
    """The program of a graph that already has ops that destroy inputs (`function`
    doesn't take those), with the DestroyHandler that makes its order safe."""
    fgraph = FunctionGraph(inputs, outputs, clone=False)
    fgraph.attach_feature(DestroyHandler())
    program, stats = build_program(fgraph, Options())
    return (lambda *args: program(*args)[0]), stats


X = np.arange(12.0).reshape(3, 4)


def test_elemwise_overwrites_temporaries_but_not_inputs():
    x = pt.matrix("x")
    out = pt.exp(pt.sin(x) * 2) + 1
    f, stats = compiled([x], out)
    # sin reads the caller's array; the others overwrite what came before
    assert stats.inplace == ["Mul", "Exp", "Add"]
    xv = X.copy()
    np.testing.assert_allclose(f(xv), np.exp(np.sin(X) * 2) + 1)
    np.testing.assert_array_equal(xv, X)
    np.testing.assert_allclose(f(xv), np.exp(np.sin(X) * 2) + 1)  # and again


def test_an_input_is_overwritten_when_the_caller_allows_it():
    x = pt.matrix("x")
    f, stats = compiled([In(x, mutable=True)], pt.exp(x))
    assert stats.inplace == ["Exp"]
    xv = X.copy()
    r = f(xv)
    np.testing.assert_allclose(r, np.exp(X))
    np.testing.assert_allclose(xv, np.exp(X))


def test_set_subtensor_overwrites():
    x, y = pt.matrix("x"), pt.matrix("y")
    out = pt.set_subtensor((x * 2)[1:], y[1:])
    f, stats = compiled([x, y], out)
    assert len(stats.inplace) == 1 and "SetSubtensor" in stats.inplace[0]
    np.testing.assert_allclose(f(X, -X), expected([x, y], out, X, -X))

    out = pt.inc_subtensor((x * 2)[[0, 2, 0]], y[0])
    f, stats = compiled([x, y], out)
    assert stats.inplace == ["AdvancedIncSubtensor"]
    np.testing.assert_allclose(f(X, -X), expected([x, y], out, X, -X))


def test_kernels_write_in_place_of_an_input():
    """Like generated code, a Rust kernel may write an output into an input its op
    destroys where the planner lets the node overwrite it: a solve's x into b, a
    Cholesky factor into its matrix. With dynamic shapes and static ones; the results
    keep b's layout, and the caller's arrays aren't touched."""
    L, b, a = pt.matrix("L"), pt.matrix("b"), pt.matrix("a")
    s = pt.tensor("s", shape=(3, 4))
    outs = [
        pt.linalg.solve_triangular(L, b * 2, lower=True),
        pt.linalg.solve_triangular(L, s * 2, lower=True),
        pt.linalg.solve(L, b * 2),
        pt.linalg.cholesky(a @ a.T),
    ]
    f, stats = compiled([L, b, a, s], outs)
    assert sorted(name.split("{")[0] for name in stats.inplace) == [
        "Cholesky",
        "Solve",
        "SolveTriangular",
    ]
    Lv = np.tril(np.arange(9.0).reshape(3, 3)) + 3 * np.eye(3)
    bv, sv = -X, X[::-1].copy()
    av = np.eye(3) + np.arange(9.0).reshape(3, 3) / 10
    got = f(Lv, bv, av, sv)
    for g, w in zip(got, expected([L, b, a, s], outs, Lv, bv, av, sv), strict=True):
        np.testing.assert_allclose(g, w, rtol=1e-10, atol=1e-12)
    assert all(g.flags.c_contiguous for g in got)
    np.testing.assert_array_equal(bv, -X)


def test_no_overwriting_what_another_input_may_share_memory_with():
    x = pt.matrix("x")
    z = x * 2
    out = pt.set_subtensor(z[1:], z[:-1])  # the rows written are also read
    f, stats = compiled([x], out)
    assert stats.inplace == []
    np.testing.assert_allclose(f(X), expected([x], out, X))


def test_views_can_be_overwritten():
    x = pt.matrix("x")
    out = pt.exp((x * 2).T[1:])
    f, stats = compiled([x], out)
    assert stats.inplace == ["Exp"]
    r = f(X)
    np.testing.assert_allclose(r, np.exp((X * 2).T[1:]))
    assert r.flags.c_contiguous

    # two results from one temporary: only the last reader may overwrite it
    z = x * 2
    outs = [pt.exp(z), pt.sin(z)]
    f, stats = compiled([x], outs)
    assert len(stats.inplace) == 1
    for r, want in zip(f(X), [np.exp(X * 2), np.sin(X * 2)], strict=True):
        np.testing.assert_allclose(r, want)


def test_layouts_are_checked_with_overwriting():
    x = pt.matrix("x")
    out = pt.exp((x * 2).T[::2]) + pt.set_subtensor((x + 1)[:, 1:3], 0.0).T[::2]
    mode = MODE.including()
    mode = type(mode)(mode.linker.clone(), mode.optimizer)
    f = pytensor.function([x], out, mode=mode)
    np.testing.assert_allclose(f(X), expected([x], out, X))


# ------------------------------------------------------------------ what the op says


def test_an_output_may_be_the_input_it_overwrites():
    x = pt.matrix("x")
    assert not can_update_in_place(pt.exp(x).owner, 0, 0)
    inplace = (
        pytensor.function([x], pt.exp(x * 2), mode=MODE).maker.fgraph.outputs[0].owner
    )
    assert inplace.op.destroy_map == {0: [0]}
    assert can_update_in_place(inplace, 0, 0)
    (o,) = node_outputs(inplace, writable={0}, ctx=layout_ctx())
    assert o.passing is R and o.aliased_inputs == (0,)
    (o,) = node_outputs(inplace, ctx=layout_ctx())
    # without the planner's word: new memory
    assert o.passing is R and o.aliased_inputs == ()


class Halve(Op):
    """x / 2, written over x."""

    __props__ = ()
    destroy_map = {0: [0]}

    def make_node(self, x):
        x = pt.as_tensor_variable(x)
        return Apply(self, [x], [x.type()])

    def perform(self, node, inputs, output_storage):
        (x,) = inputs
        x /= 2
        output_storage[0][0] = x


def _halve(cg, out):
    b = cg.b
    cg.for_each(
        out.shape,
        [out],
        lambda p: store(
            b, out.scalar_type, b.fmul(load(b, out.scalar_type, p[0]), 0.5), p[0]
        ),
    )


@llvm_emit.register(Halve)
def _(op, node, cg, inputs, outputs):
    x, out = inputs[0], outputs[0]
    if out.may_overwrite(x):
        result = out.overwrite(x)
    else:
        result = out.allocate(x.shape)
        result.copy_from(cg, x)
    _halve(cg, result)


class HalveCopying(Halve):
    """The same, into new memory: its emitter ignores that it may overwrite x."""


@llvm_emit.register(HalveCopying)
def _(op, node, cg, inputs, outputs):
    (x,) = inputs
    out = outputs[0].allocate(x.shape)
    b = cg.b
    cg.for_each(
        x.shape,
        [x, out],
        lambda p: store(
            b, out.scalar_type, b.fmul(load(b, x.scalar_type, p[0]), 0.5), p[1]
        ),
    )


def test_the_emitter_decides_whether_to_overwrite():
    x = pt.matrix("x")
    # it may: Halve does, HalveCopying doesn't
    for op, overwrites in [(Halve(), True), (HalveCopying(), False)]:
        f, stats = validated([x], [op(x * 2)])
        assert stats.inplace == ([str(op)] if overwrites else [])
        np.testing.assert_allclose(f(X), X)

    # not an input whose layout doesn't give the output the one its op declares (C,
    # here): the layout is the same whether the planner lets it overwrite or not
    f, stats = validated([x], [Halve()((x * 2).T)])
    assert stats.inplace == []
    r = f(X)
    np.testing.assert_allclose(r, X.T)
    assert r.flags.c_contiguous


def test_only_the_inputs_the_node_may_overwrite_are_writable():
    x, y = pt.matrix("x"), pt.matrix("y")

    class Two(Halve):
        def make_node(self, x, y):
            return Apply(self, [x, y], [x.type()])

    seen = []

    @llvm_emit.register(Two)
    def _(op, node, cg, inputs, outputs):
        seen.append([a.writable for a in inputs])
        inputs[1].store(cg.b, 0.0, 0, 0)

    with pytest.raises(ValueError, match="storing into an input"):
        build_node_function(
            KernelModule.new("m", planner()), Two()(x, y).owner, "f", writable={0}
        )
    assert seen == [[True, False]]


# ------------------------------------------------------------------ numba kernels


class Twice(Op):
    """2 x, written over x; only numba implements it."""

    __props__ = ()
    destroy_map = {0: [0]}

    def make_node(self, x):
        x = pt.as_tensor_variable(x)
        return Apply(self, [x], [x.type()])

    def perform(self, node, inputs, output_storage):
        (x,) = inputs
        x *= 2
        output_storage[0][0] = x


@numba_funcify.register(Twice)
def _(op, node, **kwargs):
    @numba_njit
    def twice(x):
        x *= 2
        return x

    return twice


def test_a_numba_kernel_overwrites_only_what_is_safe():
    x = pt.matrix("x")
    f, stats = validated([x], [Twice()(x + 1) + Twice()(x * 3)])
    # both nodes may overwrite their input, so they share one module
    assert stats.numba == ["Twice"] and stats.n_shared == 1
    np.testing.assert_allclose(f(X), 2 * (X + 1) + 6 * X)
    np.testing.assert_allclose(f(X), 2 * (X + 1) + 6 * X)


def test_a_numba_kernel_inside_generated_code_overwrites_what_the_unit_declares():
    # the unit says it overwrites its input, so the kernel inside it may
    v = pt.matrix("v")
    unit = OpFromGraph([v], [Twice()(v)], destroy_map={0: [0]})
    x = pt.matrix("x")
    f, stats = validated([x], [unit(x + 1) + x])
    assert len(stats.numba) == 1
    xv = X.copy()
    np.testing.assert_allclose(f(xv), 2 * (X + 1) + X)
    np.testing.assert_array_equal(xv, X)


def test_a_value_that_stands_for_several_variables_is_not_overwritten():
    # the inner graph hands its input on: once inlined, `a` and `b` are one value
    v = pt.matrix("v")
    same = OpFromGraph([v], [v], inline=False)
    x = pt.matrix("x")
    a = x * 2
    b = same(a)
    out = pt.exp(b) + a
    f, _ = compiled([x], out)
    np.testing.assert_allclose(f(X), np.exp(2 * X) + 2 * X)
    a = x * 2
    f, _ = validated([x], [Twice()(same(a)) + a])
    np.testing.assert_allclose(f(X), 4 * X + 2 * X)
    # nor one a view the DestroyHandler doesn't see may lie in
    transposed = OpFromGraph([v], [v.T], inline=False)
    a = x * 2
    f, _ = validated([x], [Twice()(a) + transposed(a).T])
    np.testing.assert_allclose(f(X), 4 * X + 2 * X)


# ------------------------------------------------------------------ memory


def test_an_overwritten_value_lives_on_under_another_name():
    steps = [
        step([0], [1], [P]),
        step([1], [2], [R], [(0,)]),  # 2 is 1, overwritten
        step([0], [3], [P]),
        step([2, 3], [4], [P]),
    ]
    memory = plan_memory(steps, [0], [4], ())
    assert created(memory, 1).free_after == 3  # alive until 2 was read
    check_memory_plan(memory, steps, [4])

    # overwriting the function's output: alive until the end
    steps = [step([0], [1], [P]), step([1], [2], [R], [(0,)])]
    assert created(plan_memory(steps, [0], [2], ()), 1).free_after is None


@pytest.mark.parametrize("batched", [False, True])
def test_inner_graph_runs_readers_before_what_overwrites(batched):
    # The unit's inner graph overwrites `exp(v)` in place after `dot` reads it. A
    # data-only order of its outputs would run the overwrite first. Batched, the
    # unit is the core op of a Blockwise.
    v = pt.matrix("v")
    t = pt.exp(v)
    unit = OpFromGraph([v], [pt.dot(t, t), pt.set_subtensor(t[0], 0.0)], inline=False)
    if batched:
        unit = Blockwise(unit, signature="(m,m)->(m,m),(m,m)")
    x = pt.tensor3("x") if batched else pt.matrix("x")
    f, _ = compiled([x], unit(x))
    xv = np.arange(18.0).reshape(2, 3, 3) / 20
    xv = xv if batched else xv[0]
    product, zeroed = f(xv)
    expected_zeroed = np.exp(xv)
    expected_zeroed[..., 0, :] = 0
    np.testing.assert_allclose(product, np.exp(xv) @ np.exp(xv))
    np.testing.assert_allclose(zeroed, expected_zeroed)
