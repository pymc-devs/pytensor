import numpy as np
import pytest

import pytensor
import pytensor.tensor as pt
from pytensor.graph.basic import Apply, Variable
from pytensor.graph.op import Op
from pytensor.graph.type import Type
from pytensor.link.c.type import Generic
from pytensor.tensor.type import dmatrix, dscalar, dvector


def as_variable(x):
    assert isinstance(x, Variable)
    return x


class MyType(Type):
    def __init__(self, thingy):
        self.thingy = thingy

    def __eq__(self, other):
        return type(other) is type(self) and other.thingy == self.thingy

    def __str__(self):
        return str(self.thingy)

    def __repr__(self):
        return str(self.thingy)

    def filter(self, x, strict=False, allow_downcast=None):
        # Dummy filter: we want this type to represent strings that
        # start with `self.thingy`.
        if not isinstance(x, str):
            raise TypeError("Invalid type")
        if not x.startswith(self.thingy):
            raise ValueError("Invalid value")
        return x

    # Added to make those tests pass in DebugMode
    @staticmethod
    def may_share_memory(a, b):
        # As this represent a string and string are immutable, they
        # never share memory in the DebugMode sense. This is needed as
        # Python reuse string internally.
        return False


class MyOp(Op):
    __props__ = ()

    def make_node(self, *inputs):
        inputs = list(map(as_variable, inputs))
        for input in inputs:
            if not isinstance(input.type, MyType):
                raise Exception("Error 1")
            outputs = [MyType(sum(input.type.thingy for input in inputs))()]
            return Apply(self, inputs, outputs)

    def perform(self, *args, **kwargs):
        raise NotImplementedError("No Python implementation available.")


MyOp = MyOp()


class NoInputOp(Op):
    """An Op to test the corner-case of an Op with no input."""

    __props__ = ()

    def make_node(self):
        return Apply(self, [], [MyType("test")()])

    def perform(self, node, inputs, output_storage):
        output_storage[0][0] = "test Op no input"


class TestOp:
    # Sanity tests
    def test_sanity_0(self):
        r1, r2 = MyType(1)(), MyType(2)()
        node = MyOp.make_node(r1, r2)
        # Are the inputs what I provided?
        assert list(node.inputs) == [r1, r2]
        # Are the outputs what I expect?
        assert [x.type for x in node.outputs] == [MyType(3)]
        assert node.outputs[0].owner is node and node.outputs[0].index == 0

    # validate
    def test_validate(self):
        try:
            MyOp(Generic()(), MyType(1)())  # MyOp requires MyType instances
            raise Exception("Expected an exception")
        except Exception as e:
            if str(e) != "Error 1":
                raise

    @pytest.mark.parametrize("attr", ["destroy_map", "view_map"])
    def test_alias_maps_in_props(self, attr):
        class Pair(Op):
            __props__ = ()
            itypes = otypes = [dvector, dvector]

            def perform(self, node, inputs, outputs):
                raise NotImplementedError

        plain, first, second = Pair(), Pair(), Pair()
        setattr(first, attr, {0: [0], 1: [1]})
        setattr(second, attr, {1: [1], 0: [0]})

        assert first != plain
        assert hash(first) != hash(plain)
        assert first == second
        assert hash(first) == hash(second)
        assert first._props_dict() == {}

    def test_op_no_input(self):
        x = NoInputOp()()
        f = pytensor.function([], x)
        rval = f()
        assert rval == "test Op no input"


class TestMakeThunk:
    def test_no_make_node(self):
        class DoubleOp(Op):
            """An Op without make_node"""

            __props__ = ()

            itypes = [dmatrix]
            otypes = [dmatrix]

            def perform(self, node, inputs, outputs):
                inp = inputs[0]
                output = outputs[0]
                output[0] = inp * 2

        x_input = dmatrix("x_input")
        f = pytensor.function([x_input], DoubleOp()(x_input))
        inp = np.random.random((5, 4))
        out = f(inp)
        assert np.allclose(inp * 2, out)


def test_op_invalid_input_types():
    class TestOp(pytensor.graph.op.Op):
        itypes = [dvector, dvector, dvector]
        otypes = [dvector]

        def perform(self, node, inputs, outputs):
            pass

    msg = r"^Invalid input types for Op.*"
    with pytest.raises(TypeError, match=msg):
        TestOp()(dvector(), dscalar(), dvector())


def test_op_input_broadcastable():
    # Test that we can create an op with a broadcastable subtype as input
    class SomeOp(pytensor.tensor.Op):
        itypes = [pt.dvector]
        otypes = [pt.dvector]

        def perform(self, *_):
            raise NotImplementedError()

    x = pt.TensorType(dtype="float64", shape=(1,))("x")
    assert SomeOp()(x).type == pt.dvector


@pytest.mark.parametrize("multi_output", [True, False])
def test_call_name(multi_output):
    def dummy_variable(name):
        return Variable(MyType(thingy=None), None, None, name=name)

    x = dummy_variable("x")

    class TestCallOp(Op):
        def __init__(self, default_output, multi_output):
            super().__init__()
            self.default_output = default_output
            self.multi_output = multi_output

        def make_node(self, input):
            inputs = [input]
            if self.multi_output:
                outputs = [input.type(), input.type()]
            else:
                outputs = [input.type()]
            return Apply(self, inputs, outputs)

        def perform(self, node, inputs, outputs):
            raise NotImplementedError()

    if multi_output:
        multi_op = TestCallOp(default_output=None, multi_output=multi_output)
        res = multi_op(x, name="test_name")
        for i, r in enumerate(res):
            assert r.name == f"test_name_{i}"

        multi_op = TestCallOp(default_output=1, multi_output=multi_output)
        result = multi_op(x, name="test_name")
        assert result.owner.outputs[0].name is None
        assert result.name == "test_name"
    else:
        single_op = TestCallOp(default_output=None, multi_output=multi_output)
        res_single = single_op(x, name="test_name")
        assert res_single.name == "test_name"

        res_nameless = single_op(x)
        assert res_nameless.name is None


@pytest.mark.xfail(reason="Not implemented")
def test_io_connection_pattern():
    raise AssertionError()
