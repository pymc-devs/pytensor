import numpy as np

from pytensor.link.numba.dispatch import basic as numba_basic
from pytensor.link.numba.dispatch.basic import (
    default_hash_key_from_props,
    register_funcify_and_cache_key,
)
from pytensor.tensor.signal.conv import Convolve1d


@register_funcify_and_cache_key(Convolve1d)
def numba_funcify_Convolve1d(op, node, **kwargs):
    """Build a 1D convolution kernel with two loop orders.

    Branches 1 and 4 let LLVM vectorize across adjacent outputs. In full
    mode (1), each tap scales the whole signal and adds it to a shifted
    output slice. In valid mode (4), we process groups of eight taps, then
    four if possible, then the remaining taps singly. Fixed group sizes let
    LLVM unroll the inner loops even when the filter length is unknown.

    Branches 2 and 3 sum over taps for each output. For filters with at
    least 16 taps and no more outputs than taps, branch 2 uses contiguous
    inputs so LLVM can vectorize across taps. Otherwise, a short, fixed
    tap count (3) lets LLVM unroll the loop and vectorize across outputs
    while reading the weights backwards without copying them.
    """
    # Loop selection in pseudocode, after putting the longer input first.
    #
    # if full_mode:
    #     accumulate_tap_into_shifted_output()  # 1
    # elif k >= 16 and out_length <= k:
    #     reduce_contiguous_taps_per_output()   # 2
    # elif known_short_filter:
    #     reduce_fixed_taps_per_output()        # 3
    # else:
    #     accumulate_taps_in_groups(8, 4, 1)    # 4

    dtype = node.outputs[0].type.numpy_dtype
    zero = dtype.type(0)
    cast_x, cast_y = (inp.dtype != dtype for inp in node.inputs[:2])

    lengths = (inp.type.shape[0] for inp in node.inputs[:2])
    static_k = min((n for n in lengths if n is not None), default=0)
    if not 2 <= static_k <= 32:
        static_k = 0

    @numba_basic.numba_njit
    def convolve_1d(x, y, full_mode, out=None):
        # Avoid compiling the truth-value conversion for a 0-d array.
        full_mode = np.asarray(full_mode).item()
        # Unify the input dtypes so swapping the operands needs one loop body.
        if cast_x:
            x = x.astype(dtype)
        if cast_y:
            y = y.astype(dtype)
        if len(x) < len(y):
            x, y = y, x
        n = len(x)
        k = len(y)
        if k == 0:
            raise ValueError("Convolution inputs cannot be empty")
        out_length = n + k - 1 if full_mode else n - k + 1

        if out is None:
            out = np.empty(out_length, dtype)

        if full_mode:
            # 1. accumulate_tap_into_shifted_output()
            x_full = np.ascontiguousarray(x)
            for i in range(out_length):
                out[i] = zero
            # Consider tiling long signals for cache reuse. Tiling the filter
            # as in branch 4 could reduce output writes, but full mode needs
            # separate handling of partial overlaps for each tile.
            for j in range(k - 1, -1, -1):
                window = out[j : j + n]
                weight = y[j]
                for i in range(n):
                    window[i] += x_full[i] * weight
        elif k >= 16 and out_length <= k:
            # 2. reduce_contiguous_taps_per_output()
            # Reversing both operands reverses the output. For the kernel
            # gradient this lets both operands be read with unit stride.
            if x.strides[0] < 0 and y.strides[0] > 0:
                x = x[::-1]
                y = y[::-1]
                result = out[::-1]
            else:
                result = out
            signal = np.ascontiguousarray(x)
            weights = np.ascontiguousarray(y[::-1])
            for i in range(out_length):
                acc = zero
                for j in range(k):
                    acc += signal[i + j] * weights[j]
                result[i] = acc
        else:
            signal = np.ascontiguousarray(x)
            # If only one length was known, the other operand may be shorter.
            if static_k and k == static_k:
                # 3. reduce_fixed_taps_per_output()
                for i in range(out_length):
                    acc = zero
                    for j in range(static_k):
                        acc += signal[i + j] * y[static_k - 1 - j]
                    out[i] = acc
            else:
                # 4. accumulate_taps_in_groups(8, 4, 1)
                stop = k - k % 8
                for j in range(0, stop, 8):
                    block = signal[j:]
                    coeff = y[k - j - 8 : k - j]
                    for i in range(out_length):
                        acc = zero if j == 0 else out[i]
                        for r in range(8):
                            acc += block[i + r] * coeff[8 - 1 - r]
                        out[i] = acc
                # Grouping four taps saves three passes over the output at the
                # cost of an extra loop to compile. It runs at most once, but
                # `while` was faster than `if` on generic x86 for 12 taps.
                while k - stop >= 4:
                    block = signal[stop:]
                    coeff = y[k - stop - 4 : k - stop]
                    for i in range(out_length):
                        acc = zero if stop == 0 else out[i]
                        for r in range(4):
                            acc += block[i + r] * coeff[4 - 1 - r]
                        out[i] = acc
                    stop += 4
                for j in range(stop, k):
                    window = signal[j : j + out_length]
                    weight = y[k - 1 - j]
                    for i in range(out_length):
                        out[i] = (zero if j == 0 else out[i]) + window[i] * weight
        return out

    convolve_1d.handles_out = True
    cache_key = default_hash_key_from_props(op, cache_version=3, static_k=static_k)
    return convolve_1d, cache_key
