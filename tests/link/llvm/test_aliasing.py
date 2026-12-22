"""Which memory outputs may share: the op's view_map decides."""

import re
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

import pytensor
import pytensor.tensor as pt
from pytensor.compile.builders import OpFromGraph
from pytensor.compile.mode import get_mode
from pytensor.graph.basic import Apply
from pytensor.graph.fg import FunctionGraph
from pytensor.graph.op import Op


ir = pytest.importorskip("pytensor_llvm.ir")

import pytensor.scalar as ps  # noqa: E402
from pytensor.link.llvm.codegen.array import Array  # noqa: E402
from pytensor.link.llvm.codegen.kernel_module import CodegenOptions  # noqa: E402
from pytensor.link.llvm.codegen.num import load  # noqa: E402
from pytensor.link.llvm.layout import Layout  # noqa: E402
from pytensor.link.llvm.planning.memory import (  # noqa: E402
    Frame,
    first_fit,
    plan_memory,
)
from pytensor.link.llvm.planning.planner import Planner  # noqa: E402
from pytensor.link.llvm.planning.signature import (  # noqa: E402
    Output,
    Passing,
    Signature,
    node_outputs,
)
from pytensor.link.llvm.program import Options, compile_program  # noqa: E402
from pytensor.link.llvm.registry import llvm_emit, llvm_layout  # noqa: E402
from pytensor.link.llvm.types import TensorRepr  # noqa: E402


STRICT = get_mode("LLVM").clone(link_kwargs={"numba_fallback": False})
P, R, V = Passing.CALLER_BUFFER, Passing.CALLEE_SLOT, Passing.VIEW
S = Frame.STACK


def layout_ctx():
    """What an op's `llvm_layout` gets outside a program."""
    return Planner(CodegenOptions()).ctx


# ------------------------------------------------------------------ what the op says


def test_how_an_output_comes_to_be_follows_from_the_op_and_the_type():
    x = pt.matrix("x")
    static = pt.tensor("s", shape=(3, 4))
    (o,) = node_outputs(pt.exp(static).owner, ctx=layout_ctx())
    assert o.passing is P and o.aliased_inputs == ()  # new memory of a known size
    (o,) = node_outputs(pt.exp(x).owner, ctx=layout_ctx())
    assert o.passing is R and o.aliased_inputs == ()  # new memory: the node allocates
    (o,) = node_outputs(x.T.owner, [Layout.c(2)], ctx=layout_ctx())
    assert (
        o.passing is V and o.aliased_inputs == (0,) and str(o.layout) == "F"
    )  # always a view (`llvm_views`)
    (o,) = node_outputs(static.T.owner, ctx=layout_ctx())
    assert o.passing is V and o.aliased_inputs == (0,)  # ... also with a static shape
    (o,) = node_outputs(x.reshape((-1,)).owner, [None, None], ctx=layout_ctx())
    assert o.passing is R and o.aliased_inputs == (0,)  # a view or a copy


def test_a_unit_output_made_by_views_of_an_input_is_a_view():
    x = pt.vector("x")
    unit = OpFromGraph([x], [x[1:][::-1], pt.exp(x)], view_map={0: [0]})
    view, new = unit(x)
    o = node_outputs(view.owner, [Layout.c(1)], ctx=layout_ctx())
    assert [out.passing for out in o] == [V, R]
    assert o[0].aliased_inputs == (0,)
    # The graph is compiled as it is. `pytensor.function` would put a copy of the view
    # into the unit's graph, which the units rewrite doesn't.
    program, fn, _ = compile_program(
        FunctionGraph([x], [view * 2, new], clone=False), Options(numba_fallback=False)
    )
    assert re.search(r"%1 .+ view +\S+ +%0$", program.dump(), re.M)
    v = np.arange(5.0)
    r = fn(v)
    np.testing.assert_allclose(r[0], v[1:][::-1] * 2)
    np.testing.assert_allclose(r[1], np.exp(v))


def test_an_llvm_layout_an_llvm_plan_hides_is_refused():
    class Unit(OpFromGraph):
        pass

    # OpFromGraph's `llvm_plan` decides its layouts, so this would never be called.
    llvm_layout.register(Unit, lambda op, node, input_layouts, ctx: [Layout.c(1)])
    x = pt.vector("x")
    with pytest.raises(TypeError, match="never called"):
        node_outputs(Unit([x], [pt.exp(x)])(x).owner, ctx=layout_ctx())


# ------------------------------------------------------------------ memory planning


def step(inputs, outputs, passings, aliases=None):
    """A step as `analysis.memory` sees it: arguments, outputs, how they are passed
    and the arguments they may be views of. Outputs passed in a caller buffer are 64
    bytes."""
    aliases = aliases or [()] * len(outputs)
    representation = TensorRepr(ps.float64, (8,), Layout.c(1))
    outs = [
        Output(representation, passing, a)
        for passing, a in zip(passings, aliases, strict=True)
    ]
    return SimpleNamespace(
        arguments=inputs,
        outputs=outputs,
        signature=Signature((), tuple(outs)),
    )


def created(memory, value_id):
    """The buffer created for `value_id`."""
    return memory.buffers[memory.created_for[value_id]]


def check_memory_plan(memory, steps, out_ids):
    """Check what any memory plan must satisfy, for the planned graph with the steps
    `steps` and outputs `out_ids`.

    A buffer a step creates is freed right after the last step that reads a value
    that may be in it, and never if an output may be in it. Buffers placed in the same
    frame that are needed at the same time don't overlap, and fit in the frame. For
    example, a buffer freed after step 3 may not share memory with one created by
    step 3, since that step reads the first while it writes the second."""
    outputs = set(out_ids)
    last_read: dict = {}
    for i, step in enumerate(steps):
        for value_id in step.arguments:
            last_read[value_id] = i
    placed = []
    for buffer in memory.buffers:
        if buffer.created_by is None:
            continue
        if outputs.intersection(buffer.values):
            assert buffer.free_after is None, buffer
        else:
            reads = [last_read.get(v, buffer.created_by) for v in buffer.values]
            assert buffer.free_after == max([buffer.created_by, *reads]), buffer
        if buffer.frame is not None:
            assert buffer.offset + buffer.nbytes <= memory.frame_bytes[buffer.frame]
            placed.append(buffer)

    def end(buffer):
        return len(steps) if buffer.free_after is None else buffer.free_after

    for a, b in combinations(placed, 2):
        if a.frame is b.frame and a.created_by <= end(b) and b.created_by <= end(a):
            disjoint = (
                a.offset + a.nbytes <= b.offset or b.offset + b.nbytes <= a.offset
            )
            assert disjoint, (a, b)


def test_a_value_lives_as_long_as_what_may_alias_it():
    steps = [
        step([0], [1], [P]),  # 1: new
        step([1], [2], [R], [(0,)]),  # 2 may be a view of 1
        step([2], [3], [R], [(0,)]),  # 3 may be a view of 2 (and so of 1)
        step([0], [4], [P]),  # 4: new, while 3 is still needed
        step([3, 4], [5], [P]),
    ]
    memory = plan_memory(steps, [0], [5], ())
    # the chain may put 2 and 3 into 1's buffer, which lives until 3 is read
    assert created(memory, 1).values == (1, 2, 3)
    assert created(memory, 1).free_after == 4
    # so 4 can't take 1's place
    check_memory_plan(memory, steps, [5])


def test_a_sure_view_has_no_buffer_of_its_own():
    steps = [
        step([0], [1], [P]),
        step([1], [2], [V], [(0,)]),  # 2 is always a view of 1
        step([0], [3], [P]),
        step([2, 3], [4], [P]),
    ]
    memory = plan_memory(steps, [0], [4], ())
    assert 2 not in memory.created_for
    assert memory.buffer_of[2] == (memory.created_for[1],)
    assert created(memory, 1).free_after == 3


def test_several_candidates_are_all_kept_alive():
    steps = [
        step([0], [1], [P]),
        step([0], [2], [P]),
        step([1, 2], [3], [R], [(0, 1)]),  # a view of 1 or of 2
        step([0], [4], [P]),
        step([3, 4], [5], [P]),
    ]
    memory = plan_memory(steps, [0], [5], ())
    created_for = memory.created_for
    assert memory.buffer_of[3] == (created_for[3], created_for[1], created_for[2])
    assert created(memory, 1).free_after == created(memory, 2).free_after == 4
    check_memory_plan(memory, steps, [5])


def test_frame_space_is_reused_when_nothing_needs_it():
    steps = [step([0], [1], [P]), step([1], [2], [P]), step([2], [3], [P])]
    # 3 is the output: the call provides its memory, so it isn't in the frame
    memory = plan_memory(steps, [0], [3], ())
    check_memory_plan(memory, steps, [3])
    assert memory.place_in_frame(3) is None
    # Once 2 is made, nothing reads 1, so 3 can take its place: the three 64-byte
    # temporaries fit in less than 3 * 64 bytes.
    steps.append(step([3], [4], [P]))
    memory = plan_memory(steps, [0], [4], ())
    check_memory_plan(memory, steps, [4])
    assert all(memory.place_in_frame(k) for k in (1, 2, 3))
    assert memory.frame_bytes[S] < 3 * 64
    offsets, total = first_fit(
        [(0, 1, 100, "a"), (1, 2, 10, "b"), (2, 3, 100, "c"), (3, 3, 10, "d")]
    )
    assert offsets == {"a": 0, "b": 128, "c": 0, "d": 128} and total == 192


# ------------------------------------------------------------------ an op that may alias two inputs


class Pick(Op):
    """`a` if the flag is set, else `b`: a view of either."""

    __props__ = ()
    view_map = {0: [1, 2]}

    def make_node(self, flag, a, b):
        flag, a, b = (
            pt.as_tensor_variable(flag),
            pt.as_tensor_variable(a),
            pt.as_tensor_variable(b),
        )
        return Apply(self, [flag, a, b], [a.type()])

    def perform(self, node, inputs, output_storage):
        flag, a, b = inputs
        output_storage[0][0] = a if flag else b


@llvm_layout.register(Pick)
def _(op, node, input_layouts, ctx):
    _, a, b = input_layouts
    return [a.join(b, (None,), 8)]  # what both views have


@llvm_emit.register(Pick)
def _(op, node, cg, inputs, outputs):
    b = cg.b
    flag, x, y = inputs
    with b.if_(b.ne(load(b, flag.scalar_type, flag.data), 0)):
        outputs[0].set_view(x)
    with b.else_():
        outputs[0].set_view(y)


pick = Pick()


def test_an_output_may_alias_several_inputs():
    flag = pt.scalar("flag", dtype="int8")
    x, y = pt.vector("x"), pt.vector("y")
    (o,) = node_outputs(pick(flag, x, y).owner, ctx=layout_ctx())
    assert o.passing is R and o.aliased_inputs == (1, 2)

    xv, yv = np.arange(5.0), -np.arange(3.0)
    # As the graph's output: a copy (the caller's arrays aren't handed back). PyTensor's
    # own function compilation doesn't accept such an op yet, so the program is built
    # from the graph directly.
    from pytensor.graph.fg import FunctionGraph
    from pytensor.link.llvm.program import Options, build_program, compile_program

    program, _ = build_program(
        FunctionGraph([flag, x, y], [pick(flag, x, y)], clone=False),
        Options(numba_fallback=False),
    )
    for on, want in [(1, xv), (0, yv)]:
        (r,) = program(np.int8(on), xv, yv)
        np.testing.assert_array_equal(r, want)
        assert not np.shares_memory(r, want)
    # of temporaries, read after both of them were last used otherwise (built from the
    # graph directly too: a view is copied into the compiled units that read it, and
    # this is about the program's memory)
    picked = pick(flag, pt.exp(x), pt.cumsum(y))
    program, _, _ = compile_program(
        FunctionGraph([flag, x, y], [picked * 2, picked[::-1] + 1], clone=False),
        Options(numba_fallback=False),
    )
    for on, want in [(1, np.exp(xv)), (0, np.cumsum(yv))]:
        r1, r2 = program(np.int8(on), xv, yv)
        np.testing.assert_allclose(r1, want * 2)
        np.testing.assert_allclose(r2, want[::-1] + 1)
    dump = program.dump()
    # Pick's result may be in the memory of either of its arguments
    assert re.search(r"scratch/view +\S+ +%\d+, %\d+$", dump, re.M), dump
    assert dump.count("Pick") == 1


def test_an_emitter_only_returns_views_the_op_declares():
    class Passes(Op):
        def __init__(self, view):
            if view:
                self.view_map = {0: [0]}

        def make_node(self, a):
            return Apply(self, [a], [pt.tensor(dtype=a.type.dtype, shape=(2,))])

        def perform(self, node, inputs, output_storage):
            output_storage[0][0] = inputs[0][::2]

    @llvm_emit.register(Passes)
    def _(op, node, cg, inputs, outputs):
        (x,) = inputs
        stride = cg.b.mul(x.strides[0], 2)
        outputs[0].set_view(x.view(x.data, [cg.b.i64(2)], [stride]))

    x = pt.vector("x", shape=(4,))
    v = np.arange(4.0)
    # with a view_map, the output may be a view
    (o,) = node_outputs(Passes(True)(x).owner, ctx=layout_ctx())
    assert o.aliased_inputs == (0,)
    f = pytensor.function([x], Passes(True)(x) + 1, mode=STRICT)
    np.testing.assert_array_equal(f(v), v[::2] + 1)
    # without one, it is new memory, and the emitter has no view to return
    (o,) = node_outputs(Passes(False)(x).owner, ctx=layout_ctx())
    assert o.aliased_inputs == ()
    with pytest.raises(ValueError, match="view_map doesn't list it"):
        pytensor.function([x], Passes(False)(x) + 1, mode=STRICT)


def test_inputs_are_read_only():
    m = ir.Module("m")
    f = m.function("f", [ir.ptr], ir.i32)
    b = f.builder()
    shape, strides = [b.i64(4)], [b.i64(8)]
    layout = Layout.unknown([4])
    x = Array(ps.float64, f.params[0], shape, strides, layout, base=0, writable=False)
    with pytest.raises(ValueError, match="storing into an input"):
        x.store(b, 1.0, 0)
    with pytest.raises(ValueError, match="storing into an input"):
        x.at(b, 0).store(b, 1.0)  # views of an input are read-only too
    assert x.view(x.data, x.shape, x.strides).base == 0
    # other memory is fine
    Array(ps.float64, f.params[0], shape, strides, layout).store(b, 1.0, 0)
