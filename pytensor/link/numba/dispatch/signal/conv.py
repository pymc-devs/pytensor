import numpy as np

from pytensor.graph.basic import Constant
from pytensor.link.numba.dispatch import basic as numba_basic
from pytensor.link.numba.dispatch.basic import (
    default_hash_key_from_props,
    register_funcify_and_cache_key,
)
from pytensor.tensor.basic import (
    NotScalarConstantError,
    get_underlying_scalar_constant_value,
)
from pytensor.tensor.signal.conv import Convolve1d


@register_funcify_and_cache_key(Convolve1d)
def numba_funcify_Convolve1d(op, node, **kwargs):
    out_dtype = np.dtype(node.outputs[0].type.dtype)
    zero = out_dtype.type(0)

    a_static_len = node.inputs[0].type.shape[-1]
    b_static_len = node.inputs[1].type.shape[-1]
    match a_static_len, b_static_len:
        case int(), int():
            if b_static_len <= a_static_len:
                kernel_len, kernel_is_b = b_static_len, True
            else:
                kernel_len, kernel_is_b = a_static_len, False
        case None, int():
            kernel_len, kernel_is_b = b_static_len, True
        case int(), None:
            kernel_len, kernel_is_b = a_static_len, False
        case None, None:
            kernel_len, kernel_is_b = None, True

    mode_inp = node.inputs[2]
    static_full_mode: bool | None
    if isinstance(mode_inp, Constant):
        static_full_mode = bool(np.asarray(mode_inp.data).item())
    else:
        try:
            static_full_mode = bool(
                get_underlying_scalar_constant_value(
                    mode_inp, only_process_constants=True
                )
            )
        except NotScalarConstantError:
            static_full_mode = None

    use_static = kernel_len is not None

    @numba_basic.numba_njit(boundscheck=False)
    def _dynamic_valid_convolve1d(x, y, out=None):
        nx = x.shape[0]
        ny = y.shape[0]
        if nx < ny:
            x, y = y, x
            nx, ny = ny, nx
        length = nx - ny + 1
        if out is None:
            out = np.empty(length, out_dtype)
        for i in range(length):
            acc = zero
            for k in range(ny):
                acc += x[i + k] * y[ny - 1 - k]
            out[i] = acc
        return out

    @numba_basic.numba_njit(boundscheck=False)
    def _dynamic_full_convolve1d(x, y, out=None):
        nx = x.shape[0]
        ny = y.shape[0]
        if nx < ny:
            x, y = y, x
            nx, ny = ny, nx

        if out is None:
            out = np.empty(nx + ny - 1, out_dtype)

        for i in range(ny - 1):
            acc = zero
            for r in range(i + 1):
                acc += x[r] * y[i - r]
            out[i] = acc

        offset = ny - 1
        for i in range(nx - ny + 1):
            acc = zero
            for r in range(ny):
                acc += x[i + r] * y[ny - 1 - r]
            out[offset + i] = acc

        tail_offset = nx
        for i in range(ny - 1):
            k = ny - 1 - i
            base = nx - k
            acc = zero
            for r in range(k):
                acc += x[base + r] * y[ny - 1 - r]
            out[tail_offset + i] = acc

        return out

    if use_static:

        @numba_basic.numba_njit(boundscheck=False)
        def valid_convolve1d(x, y, out=None):
            if kernel_is_b:
                signal, kernel = x, y
            else:
                signal, kernel = y, x
            ns = signal.shape[0]
            if ns >= kernel_len:
                length = ns - kernel_len + 1
                if out is None:
                    out = np.empty(length, out_dtype)
                for i in range(length):
                    acc = zero
                    for k in range(kernel_len):
                        acc += signal[i + k] * kernel[kernel_len - 1 - k]
                    out[i] = acc
                return out
            return _dynamic_valid_convolve1d(x, y, out=out)

        @numba_basic.numba_njit(boundscheck=False)
        def full_convolve1d(x, y, out=None):
            if kernel_is_b:
                signal, kernel = x, y
            else:
                signal, kernel = y, x
            ns = signal.shape[0]
            if ns >= kernel_len:
                if out is None:
                    out = np.empty(ns + kernel_len - 1, out_dtype)
                for i in range(kernel_len - 1):
                    acc = zero
                    for r in range(i + 1):
                        acc += signal[r] * kernel[i - r]
                    out[i] = acc
                offset = kernel_len - 1
                for i in range(ns - kernel_len + 1):
                    acc = zero
                    for r in range(kernel_len):
                        acc += signal[i + r] * kernel[kernel_len - 1 - r]
                    out[offset + i] = acc
                tail_offset = ns
                for i in range(kernel_len - 1):
                    k = kernel_len - 1 - i
                    base = ns - k
                    acc = zero
                    for r in range(k):
                        acc += signal[base + r] * kernel[kernel_len - 1 - r]
                    out[tail_offset + i] = acc
                return out
            return _dynamic_full_convolve1d(x, y, out=out)

    else:
        valid_convolve1d = _dynamic_valid_convolve1d
        full_convolve1d = _dynamic_full_convolve1d

    if static_full_mode is True:

        @numba_basic.numba_njit(boundscheck=False)
        def convolve_1d(x, y, mode, out=None):
            return full_convolve1d(x, y, out=out)

    elif static_full_mode is False:

        @numba_basic.numba_njit(boundscheck=False)
        def convolve_1d(x, y, mode, out=None):
            return valid_convolve1d(x, y, out=out)

    else:

        @numba_basic.numba_njit(boundscheck=False)
        def convolve_1d(x, y, mode, out=None):
            if mode:
                return full_convolve1d(x, y, out=out)
            else:
                return valid_convolve1d(x, y, out=out)

    convolve_1d.handles_out = True

    extra_kwargs: dict[str, object] = {"static_full_mode": static_full_mode}
    if use_static:
        extra_kwargs.update(kernel_len=kernel_len, kernel_is_b=kernel_is_b)
    cache_key = default_hash_key_from_props(op, **extra_kwargs, cache_version=3)
    return convolve_1d, cache_key
