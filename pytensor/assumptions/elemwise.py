from pytensor.assumptions.core import AssumptionKey, FactState, true_if
from pytensor.scalar.basic import (
    Add,
    Mul,
    Pow,
    Sub,
    TrueDiv,
    UnaryScalarOp,
)
from pytensor.tensor.basic import (
    NotScalarConstantError,
    get_underlying_scalar_constant_value,
)
from pytensor.tensor.property_inference import is_provably_positive


def elemwise_preserves_zero_pattern(
    key: AssumptionKey, op, feature, node, input_states
) -> list[FactState]:
    """Inference for keys whose defining property is a fixed pattern of zeros.

    A matrix input can supply a zero pattern when neither trailing axis expands.

    - ``Mul`` requires at least one such input with *key*.
    - ``Add`` and ``Sub`` require at least one such input, each with *key*,
      and require the remaining inputs to be zero.
    - ``TrueDiv`` requires the numerator to be such an input with *key*.
    - ``Pow`` requires a base with *key* and unexpanded matrix axes, and a
      provably positive exponent.
    - Zero-preserving unary ops such as ``Neg``, ``Abs``, ``Sin``, and ``Sqr``
      inherit *key* from the input.
    """

    output_bcast = node.outputs[0].type.broadcastable[-2:]

    def keeps_matrix_axes(var) -> bool:
        return var.type.ndim >= 2 and all(
            not (in_axis and not out_axis)
            for in_axis, out_axis in zip(
                var.type.broadcastable[-2:], output_bcast, strict=True
            )
        )

    scalar_op = op.scalar_op

    if isinstance(scalar_op, Mul):
        return true_if(
            any(
                feature.check(inp, key) and keeps_matrix_axes(inp)
                for inp in node.inputs
            )
        )

    if isinstance(scalar_op, (Add, Sub)):
        matrix_inputs = []
        broadcast_inputs = []
        for inp in node.inputs:
            if keeps_matrix_axes(inp):
                matrix_inputs.append(inp)
            else:
                broadcast_inputs.append(inp)
        if not matrix_inputs:
            return [FactState.UNKNOWN]

        # Broadcasting a nonzero can fill entries required to stay zero.
        for inp in broadcast_inputs:
            try:
                val = get_underlying_scalar_constant_value(inp)
            except NotScalarConstantError:
                return [FactState.UNKNOWN]
            if val != 0:
                return [FactState.UNKNOWN]
        return true_if(all(feature.check(inp, key) for inp in matrix_inputs))

    if isinstance(scalar_op, TrueDiv):
        numerator = node.inputs[0]
        return true_if(feature.check(numerator, key) and keeps_matrix_axes(numerator))

    if isinstance(scalar_op, Pow):
        base = node.inputs[0]
        if not (feature.check(base, key) and keeps_matrix_axes(base)):
            return [FactState.UNKNOWN]
        # 0 ** p == 0 for p > 0, so a provably-positive exponent (scalar or
        # elementwise matrix) preserves the base's zero pattern.
        return true_if(is_provably_positive(node.inputs[1]))

    if isinstance(scalar_op, UnaryScalarOp) and scalar_op.preserves_zero:
        return true_if(input_states[0] is FactState.TRUE)

    return [FactState.UNKNOWN] * len(node.outputs)
