from pytensor.assumptions.alloc import (
    alloc_diag_band_is_zero,
    alloc_diag_rule,
    alloc_has_zero_off_diagonal,
    eye_band_is_empty,
)
from pytensor.assumptions.core import (
    LOWER_TRIANGULAR,
    UPPER_TRIANGULAR,
    FactState,
    all_inputs_have_key,
    propagate_first,
    register_assumption,
    true_if,
)
from pytensor.assumptions.dimshuffle import left_expand_dims_propagates_matrix_property
from pytensor.assumptions.elemwise import elemwise_preserves_zero_pattern
from pytensor.assumptions.subtensor import subtensor_propagates_matrix_property
from pytensor.tensor.basic import Alloc, AllocDiag, Eye
from pytensor.tensor.elemwise import DimShuffle, Elemwise
from pytensor.tensor.linalg.constructors import BlockDiagonal
from pytensor.tensor.linalg.decomposition.cholesky import Cholesky
from pytensor.tensor.linalg.decomposition.lu import LU
from pytensor.tensor.linalg.decomposition.qr import QR
from pytensor.tensor.linalg.decomposition.schur import QZ, Schur
from pytensor.tensor.linalg.inverse import MatrixInverse
from pytensor.tensor.linalg.products import KroneckerProduct, Sqrtm
from pytensor.tensor.math import Dot
from pytensor.tensor.subtensor import Subtensor
from pytensor.tensor.variable import TensorConstant


@register_assumption(LOWER_TRIANGULAR, Eye)
def _eye_lower(key, op, feature, fgraph, node, input_states):
    # Eye is lower triangular when its diagonal sits on or below the main one,
    # or when a diagonal above it misses the shape, leaving all zeros.
    k = node.inputs[2]
    offset = k.unique_value if isinstance(k, TensorConstant) else None
    if offset is None:
        return [FactState.UNKNOWN]
    if offset <= 0:
        return [FactState.TRUE]
    return [eye_band_is_empty(node, offset)]


@register_assumption(UPPER_TRIANGULAR, Eye)
def _eye_upper(key, op, feature, fgraph, node, input_states):
    # Eye is upper triangular when its diagonal sits on or above the main one,
    # or when a diagonal below it misses the shape, leaving all zeros.
    k = node.inputs[2]
    offset = k.unique_value if isinstance(k, TensorConstant) else None
    if offset is None:
        return [FactState.UNKNOWN]
    if offset >= 0:
        return [FactState.TRUE]
    return [eye_band_is_empty(node, offset)]


@register_assumption(LOWER_TRIANGULAR, AllocDiag)
@alloc_diag_rule
def _alloc_diag_lower(key, op, feature, fgraph, node, input_states):
    # offset <= 0 places values on or below the main diagonal; a positive
    # offset puts them strictly above, so the result is not lower-triangular
    # unless the placed vector is all zeros.
    if op.offset <= 0:
        return [FactState.TRUE]
    return [alloc_diag_band_is_zero(node)]


@register_assumption(UPPER_TRIANGULAR, AllocDiag)
@alloc_diag_rule
def _alloc_diag_upper(key, op, feature, fgraph, node, input_states):
    # offset >= 0 places values on or above the main diagonal; a negative
    # offset puts them strictly below, so the result is not upper-triangular
    # unless the placed vector is all zeros.
    if op.offset >= 0:
        return [FactState.TRUE]
    return [alloc_diag_band_is_zero(node)]


def _is_square_matrix(var, fgraph) -> bool:
    """Return True iff *var* is provably a square matrix on its trailing two axes."""
    shape = var.type.shape
    if len(shape) < 2:
        return False
    m, n = shape[-2], shape[-1]
    if m is not None and n is not None:
        return m == n
    shape_feature = getattr(fgraph, "shape_feature", None)
    if shape_feature is not None and var in shape_feature.shape_of:
        sm, sn = shape_feature.shape_of[var][-2:]
        return sm is sn
    return False


def _square_inputs_have_key(
    key, op, feature, fgraph, node, input_states
) -> list[FactState]:
    """Propagate triangularity through ``BlockDiagonal`` / ``KroneckerProduct``
    only when every input is triangular and provably square (or for a single block).

    Rectangular triangular inputs can place nonzero entries across the main
    diagonal of the combined matrix.
    """
    if not all(s is FactState.TRUE for s in input_states):
        return [FactState.UNKNOWN]
    if len(node.inputs) == 1:
        return [FactState.TRUE]
    return true_if(all(_is_square_matrix(inp, fgraph) for inp in node.inputs))


register_assumption(LOWER_TRIANGULAR, Alloc)(alloc_has_zero_off_diagonal)
register_assumption(UPPER_TRIANGULAR, Alloc)(alloc_has_zero_off_diagonal)
register_assumption(LOWER_TRIANGULAR, BlockDiagonal)(_square_inputs_have_key)
register_assumption(UPPER_TRIANGULAR, BlockDiagonal)(_square_inputs_have_key)
register_assumption(LOWER_TRIANGULAR, MatrixInverse)(propagate_first)
register_assumption(UPPER_TRIANGULAR, MatrixInverse)(propagate_first)
register_assumption(LOWER_TRIANGULAR, Dot)(all_inputs_have_key)
register_assumption(UPPER_TRIANGULAR, Dot)(all_inputs_have_key)
register_assumption(LOWER_TRIANGULAR, KroneckerProduct)(_square_inputs_have_key)
register_assumption(UPPER_TRIANGULAR, KroneckerProduct)(_square_inputs_have_key)
register_assumption(LOWER_TRIANGULAR, Sqrtm)(propagate_first)
register_assumption(UPPER_TRIANGULAR, Sqrtm)(propagate_first)
register_assumption(LOWER_TRIANGULAR, Subtensor)(subtensor_propagates_matrix_property)
register_assumption(UPPER_TRIANGULAR, Subtensor)(subtensor_propagates_matrix_property)


@register_assumption(LOWER_TRIANGULAR, Cholesky)
def _chol_lower(key, op, feature, fgraph, node, input_states):
    return true_if(op.lower)


@register_assumption(UPPER_TRIANGULAR, Cholesky)
def _chol_upper(key, op, feature, fgraph, node, input_states):
    return true_if(not op.lower)


@register_assumption(UPPER_TRIANGULAR, QR)
def _qr_upper(key, op, feature, fgraph, node, input_states):
    # R (output 1) is always upper triangular in full/economic modes
    n_out = len(node.outputs)
    if op.mode in ("full", "economic"):
        states = [FactState.UNKNOWN] * n_out
        states[1] = FactState.TRUE
        return states
    return [FactState.UNKNOWN] * n_out


@register_assumption(UPPER_TRIANGULAR, Schur)
def _schur_upper(key, op, feature, fgraph, node, input_states):
    # T (output 0) is upper triangular only for complex Schur
    # Real Schur gives quasi-upper-triangular (2x2 blocks)
    if op.output == "complex":
        return [FactState.TRUE, FactState.UNKNOWN]
    return [FactState.UNKNOWN, FactState.UNKNOWN]


@register_assumption(UPPER_TRIANGULAR, QZ)
def _qz_upper(key, op, feature, fgraph, node, input_states):
    # BB (output 1) is upper triangular. AA (output 0) is upper triangular only for
    # complex QZ; real QZ gives quasi-upper-triangular AA (2x2 blocks)
    n_out = len(node.outputs)
    states = [FactState.UNKNOWN] * n_out
    if op.complex_output:
        states[0] = FactState.TRUE
    states[1] = FactState.TRUE
    return states


@register_assumption(LOWER_TRIANGULAR, LU)
def _lu_lower(key, op, feature, fgraph, node, input_states):
    n_out = len(node.outputs)
    states = [FactState.UNKNOWN] * n_out
    if op.permute_l:
        # outputs are (PL, U) — PL is not lower triangular
        return states
    elif op.p_indices:
        # outputs are (p_indices, L, U) — L is output 1
        states[1] = FactState.TRUE
    else:
        # outputs are (P, L, U) — L is output 1
        states[1] = FactState.TRUE
    return states


@register_assumption(UPPER_TRIANGULAR, LU)
def _lu_upper(key, op, feature, fgraph, node, input_states):
    n_out = len(node.outputs)
    states = [FactState.UNKNOWN] * n_out
    # U is always the last output
    states[-1] = FactState.TRUE
    return states


@register_assumption(LOWER_TRIANGULAR, DimShuffle)
def _lower_dimshuffle(key, op, feature, fgraph, node, input_states):
    """Mirror lower-triangularity through left-expand-dims and matrix transpose.

    Left-expand-dims preserves the matrix exactly and transpose swaps the two
    triangles, swapping their fact states.
    """
    if op.is_matrix_transpose:
        return [feature.get(node.inputs[0], UPPER_TRIANGULAR)]
    if left_expand_dims_propagates_matrix_property(op):
        return [input_states[0]]
    return [FactState.UNKNOWN]


@register_assumption(UPPER_TRIANGULAR, DimShuffle)
def _upper_dimshuffle(key, op, feature, fgraph, node, input_states):
    """Mirror upper-triangularity through left-expand-dims and matrix transpose.

    Left-expand-dims preserves the matrix exactly and transpose swaps the two
    triangles, swapping their fact states.
    """
    if op.is_matrix_transpose:
        return [feature.get(node.inputs[0], LOWER_TRIANGULAR)]
    if left_expand_dims_propagates_matrix_property(op):
        return [input_states[0]]
    return [FactState.UNKNOWN]


@register_assumption(LOWER_TRIANGULAR, Elemwise)
def _elemwise_lower(key, op, feature, fgraph, node, input_states):
    return elemwise_preserves_zero_pattern(
        LOWER_TRIANGULAR, op, feature, node, input_states
    )


@register_assumption(UPPER_TRIANGULAR, Elemwise)
def _elemwise_upper(key, op, feature, fgraph, node, input_states):
    return elemwise_preserves_zero_pattern(
        UPPER_TRIANGULAR, op, feature, node, input_states
    )
