r"""
`Op`\s that have their python implementations taken from SciPy.

As SciPy is not always available, we treat them separately.
"""

from functools import reduce
from pathlib import Path

import numpy as np

from pytensor.configdefaults import config
from pytensor.gradient import grad_not_implemented, grad_undefined
from pytensor.scalar.basic import (
    BinaryScalarOp,
    ScalarOp,
    UnaryScalarOp,
    _resolve_float_dtypes,
    _resolve_float_no_complex_dtypes,
    as_scalar,
    complex_types,
    discrete_dtypes,
    discrete_types,
    eq,
    exp,
    expm1,
    float64,
    float_types,
    floor,
    identity,
    integer_types,
    isinf,
    log,
    log1p,
    maximum,
    reciprocal,
    resolve_weak_dtypes,
    switch,
    true_div,
    upcast,
)
from pytensor.scalar.basic import abs as scalar_abs
from pytensor.scalar.loop import ScalarLoop
from pytensor.utils import lazy_scipy_module


# scipy.special is considerably slow to import; defer to first use
special = lazy_scipy_module("special")


C_CODE_PATH = Path(__file__).parent / "c_code"


class Erf(UnaryScalarOp):
    name = "erf"

    resolve_dtypes = _resolve_float_dtypes

    preserves_zero = True
    monotonic_increasing = True
    nfunc_spec = ("scipy.special.erf", 1, 1)

    def impl(self, x):
        return special.erf(x)

    def pullback(self, inputs, outputs, grads):
        (x,) = inputs
        (gz,) = grads
        if x.type in complex_types:
            raise NotImplementedError()
        if outputs[0].type in discrete_types:
            if x.type in discrete_types:
                return [x.zeros_like(dtype=config.floatX)]
            else:
                return [x.zeros_like()]

        cst = np.asarray(
            2.0 / np.sqrt(np.pi), dtype=upcast(x.type.dtype, gz.type.dtype)
        )
        return (gz * cst * exp(-x * x),)

    def c_code(self, node, name, inp, out, sub):
        (x,) = inp
        (z,) = out
        if node.inputs[0].type in complex_types:
            raise NotImplementedError("type not supported", type)
        cast = node.outputs[0].type.dtype_specs()[1]
        return f"{z} = erf(({cast}){x});"


erf = Erf()


class Erfc(UnaryScalarOp):
    name = "erfc"

    resolve_dtypes = _resolve_float_no_complex_dtypes

    monotonic_decreasing = True
    non_negative = True
    nfunc_spec = ("scipy.special.erfc", 1, 1)

    def impl(self, x):
        return special.erfc(x)

    def pullback(self, inputs, outputs, grads):
        (x,) = inputs
        (gz,) = grads
        if x.type in complex_types:
            raise NotImplementedError()
        if outputs[0].type in discrete_types:
            if x.type in discrete_types:
                return [x.zeros_like(dtype=config.floatX)]
            else:
                return [x.zeros_like()]

        cst = np.asarray(
            2.0 / np.sqrt(np.pi), dtype=upcast(x.type.dtype, gz.type.dtype)
        )
        return (-gz * cst * exp(-x * x),)

    def c_code(self, node, name, inp, out, sub):
        (x,) = inp
        (z,) = out
        if node.inputs[0].type in complex_types:
            raise NotImplementedError("type not supported", type)
        cast = node.outputs[0].type.dtype_specs()[1]
        return f"{z} = erfc(({cast}){x});"


# special.erfc don't support complex. Why?
erfc = Erfc()


class Erfcx(UnaryScalarOp):
    """
    Implements the scaled complementary error function exp(x**2)*erfc(x) in a
    numerically stable way for large x. This is useful for calculating things
    like log(erfc(x)) = log(erfcx(x)) - x ** 2 without causing underflow.
    Should only be used if x is known to be large and positive, as using
    erfcx(x) for large negative x may instead introduce overflow problems.

    Notes
    -----
    This op can still be executed on GPU, despite not having c_code. When
    running on GPU an optimization will replace it with a gpu version.

    """

    name = "erfcx"

    resolve_dtypes = _resolve_float_no_complex_dtypes

    monotonic_decreasing = True
    nfunc_spec = ("scipy.special.erfcx", 1, 1)

    def impl(self, x):
        return special.erfcx(x)

    def pullback(self, inputs, outputs, grads):
        (x,) = inputs
        (gz,) = grads
        if x.type in complex_types:
            raise NotImplementedError()
        if outputs[0].type in discrete_types:
            if x.type in discrete_types:
                return [x.zeros_like(dtype=config.floatX)]
            else:
                return [x.zeros_like()]

        cst = np.asarray(
            2.0 / np.sqrt(np.pi), dtype=upcast(x.type.dtype, gz.type.dtype)
        )
        return (gz * (-cst + (2.0 * x) * erfcx(x)),)

    def c_header_dirs(self, **kwargs):
        # Using the Faddeeva.hh (c++) header for Faddeevva.cc
        res = [*super().c_header_dirs(**kwargs), str(C_CODE_PATH)]
        return res

    def c_support_code(self, **kwargs):
        # Using Faddeeva.cc source file from: http://ab-initio.mit.edu/wiki/index.php/Faddeeva_Package
        return (C_CODE_PATH / "Faddeeva.cc").read_text(encoding="utf-8")

    def c_code(self, node, name, inp, out, sub):
        (x,) = inp
        (z,) = out

        if node.inputs[0].type in float_types:
            dtype = "npy_" + node.outputs[0].dtype
            return f"{z} = ({dtype}) Faddeeva::erfcx({x});"

        raise NotImplementedError("type not supported", type)


erfcx = Erfcx()


class Erfinv(UnaryScalarOp):
    name = "erfinv"

    resolve_dtypes = _resolve_float_no_complex_dtypes

    preserves_zero = True
    monotonic_increasing = True
    """
    Implements the inverse error function.

    Notes
    -----
    This op can still be executed on GPU, despite not having c_code. When
    running on GPU, an optimization will replace it with a GPU version.

    (TODO) Find a C implementation of erfinv for CPU.
    """

    nfunc_spec = ("scipy.special.erfinv", 1, 1)

    def impl(self, x):
        return special.erfinv(x)

    def pullback(self, inputs, outputs, grads):
        (x,) = inputs
        (gz,) = grads
        if x.type in complex_types:
            raise NotImplementedError()
        if outputs[0].type in discrete_types:
            if x.type in discrete_types:
                return [x.zeros_like(dtype=config.floatX)]
            else:
                return [x.zeros_like()]

        cst = np.asarray(
            np.sqrt(np.pi) / 2.0, dtype=upcast(x.type.dtype, gz.type.dtype)
        )
        return (gz * cst * exp(erfinv(x) ** 2),)

    def c_code(self, node, name, inp, out, sub):
        # TODO: erfinv() is not provided by the C standard library
        # x, = inp
        # z, = out
        # if node.inputs[0].type in complex_types:
        #     raise NotImplementedError('type not supported', type)
        # return "%(z)s = erfinv(%(x)s);" % locals()
        raise NotImplementedError()


erfinv = Erfinv()


class Erfcinv(UnaryScalarOp):
    name = "erfcinv"

    resolve_dtypes = _resolve_float_no_complex_dtypes

    monotonic_decreasing = True
    nfunc_spec = ("scipy.special.erfcinv", 1, 1)

    def impl(self, x):
        return special.erfcinv(x)

    def pullback(self, inputs, outputs, grads):
        (x,) = inputs
        (gz,) = grads
        if x.type in complex_types:
            raise NotImplementedError()
        if outputs[0].type in discrete_types:
            if x.type in discrete_types:
                return [x.zeros_like(dtype=config.floatX)]
            else:
                return [x.zeros_like()]

        cst = np.asarray(
            np.sqrt(np.pi) / 2.0, dtype=upcast(x.type.dtype, gz.type.dtype)
        )
        return (-gz * cst * exp(erfcinv(x) ** 2),)

    def c_code(self, node, name, inp, out, sub):
        # TODO: erfcinv() is not provided by the C standard library
        # x, = inp
        # z, = out
        # if node.inputs[0].type in complex_types:
        #     raise NotImplementedError('type not supported', type)
        # return "%(z)s = erfcinv(%(x)s);" % locals()
        raise NotImplementedError()


erfcinv = Erfcinv()


class NdtriExp(UnaryScalarOp):
    """
    Implements the inverse of the standard normal CDF evaluated at the
    exponent of x, `ndtri(exp(x))`, in a way that remains accurate for very
    negative x, where `exp(x)` underflows.
    """

    name = "ndtri_exp"

    resolve_dtypes = _resolve_float_no_complex_dtypes

    monotonic_increasing = True
    nfunc_spec = ("scipy.special.ndtri_exp", 1, 1)

    def impl(self, x):
        return special.ndtri_exp(x)

    def pullback(self, inputs, outputs, grads):
        (x,) = inputs
        (z,) = outputs
        (gz,) = grads
        if x.type in complex_types:
            raise NotImplementedError()
        if z.type in discrete_types:
            if x.type in discrete_types:
                return [x.zeros_like(dtype=config.floatX)]
            else:
                return [x.zeros_like()]

        # d/dx ndtri(exp(x)) = exp(x) / pdf(z), evaluated as sqrt(2 * pi) * exp(x + z ** 2 / 2)
        # so that the underflowing exp(x) and the overflowing 1 / pdf(z) never appear on their own
        cst = np.asarray(np.sqrt(2 * np.pi), dtype=gz.type.dtype)
        return (gz * cst * exp(x + z**2 / 2),)

    def c_code(self, *args, **kwargs):
        raise NotImplementedError()


ndtri_exp = NdtriExp()


class Owens_t(BinaryScalarOp):
    name = "owens_t"

    resolve_dtypes = _resolve_float_dtypes

    nfunc_spec = ("scipy.special.owens_t", 2, 1)

    def impl(self, h, a):
        return special.owens_t(h, a)

    def pullback(self, inputs, outputs, grads):
        (h, a) = inputs
        (gz,) = grads
        return [
            gz
            * (-1)
            * exp(-(h**2) / 2)
            * erf(a * h / np.sqrt(2))
            / (2 * np.sqrt(2 * np.pi)),
            gz * exp(-0.5 * (a**2 + 1) * h**2) / (2 * np.pi * (a**2 + 1)),
        ]

    def c_code(self, *args, **kwargs):
        raise NotImplementedError()


owens_t = Owens_t()


class Gamma(UnaryScalarOp):
    name = "gamma"

    resolve_dtypes = _resolve_float_dtypes

    nfunc_spec = ("scipy.special.gamma", 1, 1)

    def impl(self, x):
        return special.gamma(x)

    def pullback(self, inputs, outputs, gout):
        (x,) = inputs
        (gz,) = gout
        if x.type in complex_types:
            raise NotImplementedError()
        if outputs[0].type in discrete_types:
            if x.type in discrete_types:
                return [x.zeros_like(dtype=config.floatX)]
            else:
                return [x.zeros_like()]

        return (gz * gamma(x) * psi(x),)

    def c_code(self, node, name, inputs, outputs, sub):
        (x,) = inputs
        (z,) = outputs
        if node.inputs[0].type in float_types:
            return f"""{z} = tgamma({x});"""
        raise NotImplementedError("only floating point is implemented")


gamma = Gamma()


class GammaLn(UnaryScalarOp):
    """
    Log gamma function.

    """

    name = "gammaln"

    resolve_dtypes = _resolve_float_dtypes

    nfunc_spec = ("scipy.special.gammaln", 1, 1)

    def impl(self, x):
        return special.gammaln(x)

    def pullback(self, inputs, outputs, grads):
        (x,) = inputs
        (gz,) = grads
        if x.type in complex_types:
            raise NotImplementedError()
        if outputs[0].type in discrete_types:
            if x.type in discrete_types:
                return [x.zeros_like(dtype=config.floatX)]
            else:
                return [x.zeros_like()]

        return [gz * psi(x)]

    def c_code(self, node, name, inp, out, sub):
        (x,) = inp
        (z,) = out
        # no c code for complex
        # [u]int* will be casted to float64 before computation
        if node.inputs[0].type in complex_types:
            raise NotImplementedError("gammaln complex c code is not implemented")
        # For some reason, on the GPU, uint64 inputs don't get casted
        # automatically to float64. This make the compilation crash
        cast = node.outputs[0].type.dtype_specs()[1]
        return f"""{z} = lgamma(({cast}){x});"""


gammaln = GammaLn()


class Psi(UnaryScalarOp):
    """
    Derivative of log gamma function.

    """

    name = "psi"

    resolve_dtypes = _resolve_float_dtypes

    nfunc_spec = ("scipy.special.psi", 1, 1)

    def impl(self, x):
        return special.psi(x)

    def pullback(self, inputs, outputs, grads):
        (x,) = inputs
        (gz,) = grads
        if x.type in complex_types:
            raise NotImplementedError()
        if outputs[0].type in discrete_types:
            if x.type in discrete_types:
                return [x.zeros_like(dtype=config.floatX)]
            else:
                return [x.zeros_like()]

        return [gz * tri_gamma(x)]

    def c_support_code(self, **kwargs):
        return """
            // For GPU support
            #ifdef WITHIN_KERNEL
            #define DEVICE WITHIN_KERNEL
            #else
            #define DEVICE
            #endif

            #ifndef M_PI
            #define M_PI 3.14159265358979323846
            #endif

            #ifndef _PSIFUNCDEFINED
            #define _PSIFUNCDEFINED
            DEVICE double _psi(double x) {

                /* As in Cephes psi: recurrence up to y >= 10, then the asymptotic
                series log(y) - 1/(2y) - sum_n B_2n / (2n y^2n) to n = 7.
                */

                double y, R, psi_ = 0;

                if (x <= 0) {
                    // the digamma function approaches infinity from one side and -infinity from the other, around negative integers and zero
                    if (x == floor(x)) {
                        return INFINITY; // note that scipy returns -INF for 0 and NaN for negative integers
                    }

                    // Use reflection formula
                    double pi_x = M_PI * x;
                    double cot_pi_x = cos(pi_x) / sin(pi_x);
                    return _psi(1.0 - x) - M_PI * cot_pi_x;
                }

                y = x;

                while (y < 10) {
                    psi_ = psi_ - 1.0 / y;
                    y = y + 1;
                }

                R = 1.0 / y;
                psi_ = psi_ + log(y) - .5 * R ;
                R= R*R;
                psi_ = psi_ - R * (1.0 / 12 - R * (1.0 / 120 - R * (1.0 / 252
                    - R * (1.0 / 240 - R * (1.0 / 132 - R * (691.0 / 32760 - R / 12))))));

                return psi_;
            }
            #endif
            """

    def c_code_cache_version(self):
        v = super().c_code_cache_version()
        if v:
            return (1, *v)
        else:
            return v

    def c_code(self, node, name, inp, out, sub):
        (x,) = inp
        (z,) = out
        if node.inputs[0].type in float_types:
            dtype = "npy_" + node.outputs[0].dtype
            return f"{z} = ({dtype}) _psi({x});"
        raise NotImplementedError("only floating point is implemented")


psi = Psi()


class TriGamma(UnaryScalarOp):
    """
    Second derivative of log gamma function.

    """

    name = "tri_gamma"

    resolve_dtypes = _resolve_float_no_complex_dtypes

    def impl(self, x):
        return special.polygamma(1, x)

    def pullback(self, inputs, outputs, outputs_gradients):
        (x,) = inputs
        (g_out,) = outputs_gradients
        if x in complex_types:
            raise NotImplementedError("gradient not implemented for complex types")
        return [g_out * polygamma(2, x)]

    def c_support_code(self, **kwargs):
        # The implementation has been copied from
        # http://people.sc.fsu.edu/~jburkardt/cpp_src/asa121/asa121.html
        return """
            // For GPU support
            #ifdef WITHIN_KERNEL
            #define DEVICE WITHIN_KERNEL
            #else
            #define DEVICE
            #endif

            #ifndef ga_double
            #define ga_double double
            #endif

            #ifndef _TRIGAMMAFUNCDEFINED
            #define _TRIGAMMAFUNCDEFINED

            DEVICE double _tri_gamma(ga_double x) {

                double a = 0.0001;
                double b = 5.0;
                double b2 =  0.1666666667;
                double b4 = -0.03333333333;
                double b6 =  0.02380952381;
                double b8 = -0.03333333333;
                double value;
                double y;
                double z;

                if (x <= 0) {
                    return 0.0;
                }

                if ( x <= a ) {
                    value = 1.0 / x / x;
                    return value;
                }

                value = 0.0;
                z = x;

                while ( z < b ) {
                    value += 1.0 / z / z;
                    z += 1.0;
                }

                y = 1.0 / z / z;

                value +=  0.5 * y + (1.0 + y * (b2 + y * (b4 + y * (b6 + y * b8 )))) / z;

                return value;
            }
            #endif
            """

    def c_code(self, node, name, inp, out, sub):
        (x,) = inp
        (z,) = out
        if node.inputs[0].type in float_types:
            return f"""{z} =
                _tri_gamma({x});"""
        raise NotImplementedError("only floating point is implemented")


# Scipy polygamma does not support complex inputs: https://github.com/scipy/scipy/issues/7410
tri_gamma = TriGamma()


class PolyGamma(BinaryScalarOp):
    """Polygamma function of order n evaluated at x.

    It corresponds to the (n+1)th derivative of the log gamma function.

    TODO: Because the first input is discrete and the output is continuous,
     the default elemwise inplace won't work, as it always tries to store the results in the first input.
    """

    name = "polygamma"

    nfunc_spec = ("scipy.special.polygamma", 2, 1)

    def resolve_dtypes(self, input_dtypes):
        order, value = (resolve_weak_dtypes((dtype,))[0] for dtype in input_dtypes)
        if order not in discrete_dtypes:
            raise TypeError(
                f"Polygamma order parameter must be discrete, got {order} dtype"
            )
        _, (output,) = _resolve_float_no_complex_dtypes(self, (value,))
        return (order, value), (output,)

    def impl(self, n, x):
        return special.polygamma(n, x)

    def pullback(self, inputs, outputs, output_gradients):
        (n, x) = inputs
        (g_out,) = output_gradients
        if x in complex_types:
            raise NotImplementedError("gradient not implemented for complex types")
        return [
            grad_undefined(self, 0, n),
            g_out * self(n + 1, x),
        ]

    def c_code(self, *args, **kwargs):
        raise NotImplementedError()


polygamma = PolyGamma()


class GammaInc(BinaryScalarOp):
    """
    Compute the regularized lower gamma function (P).
    """

    name = "gammainc"

    resolve_dtypes = _resolve_float_dtypes

    nfunc_spec = ("scipy.special.gammainc", 2, 1)

    def impl(self, k, x):
        return special.gammainc(k, x)

    def pullback(self, inputs, outputs, grads):
        (k, x) = inputs
        (gz,) = grads
        return [
            gz * gammainc_grad(k, x),
            gz * exp(-x + (k - 1) * log(x) - gammaln(k)),
        ]

    def c_support_code(self, **kwargs):
        return (C_CODE_PATH / "gamma.c").read_text(encoding="utf-8")

    def c_code(self, node, name, inp, out, sub):
        k, x = inp
        (z,) = out
        if node.inputs[0].type in float_types:
            dtype = "npy_" + node.outputs[0].dtype
            return f"""{z} =
                ({dtype}) GammaP({k}, {x});"""
        raise NotImplementedError("only floatingpoint is implemented")

    def __eq__(self, other):
        return type(self) is type(other)

    def __hash__(self):
        return hash(type(self))

    def c_code_cache_version(self):
        v = super().c_code_cache_version()
        if v:
            return (2, *v)
        else:
            return v


gammainc = GammaInc()


class GammaIncC(BinaryScalarOp):
    """
    Compute the regularized upper gamma function (Q).
    """

    name = "gammaincc"

    resolve_dtypes = _resolve_float_dtypes

    nfunc_spec = ("scipy.special.gammaincc", 2, 1)

    def impl(self, k, x):
        return special.gammaincc(k, x)

    def pullback(self, inputs, outputs, grads):
        (k, x) = inputs
        (gz,) = grads
        return [
            gz * gammaincc_grad(k, x),
            gz * -exp(-x + (k - 1) * log(x) - gammaln(k)),
        ]

    def c_support_code(self, **kwargs):
        return (C_CODE_PATH / "gamma.c").read_text(encoding="utf-8")

    def c_code(self, node, name, inp, out, sub):
        k, x = inp
        (z,) = out
        if node.inputs[0].type in float_types:
            dtype = "npy_" + node.outputs[0].dtype
            return f"""{z} =
                ({dtype}) GammaQ({k}, {x});"""
        raise NotImplementedError("only floatingpoint is implemented")

    def __eq__(self, other):
        return type(self) is type(other)

    def __hash__(self):
        return hash(type(self))

    def c_code_cache_version(self):
        v = super().c_code_cache_version()
        if v:
            return (2, *v)
        else:
            return v


gammaincc = GammaIncC()


class GammaIncInv(BinaryScalarOp):
    """
    Inverse to the regularized lower incomplete gamma function.
    """

    name = "gammaincinv"

    resolve_dtypes = _resolve_float_dtypes

    nfunc_spec = ("scipy.special.gammaincinv", 2, 1)

    def impl(self, k, x):
        return special.gammaincinv(k, x)

    def pullback(self, inputs, outputs, grads):
        (k, x) = inputs
        (gz,) = grads
        return [
            grad_not_implemented(self, 0, k),
            gz * exp(gammaincinv(k, x)) * gamma(k) * (gammaincinv(k, x) ** (1 - k)),
        ]

    def c_code(self, *args, **kwargs):
        raise NotImplementedError()


gammaincinv = GammaIncInv()


class GammaIncCInv(BinaryScalarOp):
    """
    Inverse to the regularized upper incomplete gamma function.
    """

    name = "gammainccinv"

    resolve_dtypes = _resolve_float_dtypes

    nfunc_spec = ("scipy.special.gammainccinv", 2, 1)

    def impl(self, k, x):
        return special.gammainccinv(k, x)

    def pullback(self, inputs, outputs, grads):
        (k, x) = inputs
        (gz,) = grads
        return [
            grad_not_implemented(self, 0, k),
            gz * -exp(gammainccinv(k, x)) * gamma(k) * (gammainccinv(k, x) ** (1 - k)),
        ]

    def c_code(self, *args, **kwargs):
        raise NotImplementedError()


gammainccinv = GammaIncCInv()


def _make_scalar_loop(n_steps, init, constant, inner_loop_fn, name, loop_op=ScalarLoop):
    init = [as_scalar(x) if x is not None else None for x in init]
    constant = [as_scalar(x) for x in constant]

    # Create dummy types, in case some variables have the same initial form
    init_ = [x.type() if x is not None else None for x in init]
    constant_ = [x.type() for x in constant]
    update_, until_ = inner_loop_fn(*init_, *constant_)

    # Filter Nones
    init = [i for i in init if i is not None]
    init_ = [i for i in init_ if i is not None]
    update_ = [u for u in update_ if u is not None]
    # Each update is fed back as the next init, so their dtypes must match. A
    # literal in the inner function can promote an update (e.g. a counter's
    # `+ 1` becomes int64 under cast_policy="numpy+floatX"); cast it back. No-op
    # when dtypes already agree.
    update_ = [u.astype(i.type.dtype) for i, u in zip(init_, update_)]
    op = loop_op(
        init=init_,
        constant=constant_,
        update=update_,
        until=until_,
        name=name,
    )
    return op(n_steps, *init, *constant)


def _gammainc_grad_series(k, x, skip_loop):
    """dP/dk from the power series of P, differentiated term by term.

    P(k, x) = x^k e^-x / Gamma(k + 1) * sum_n t_n, with t_0 = 1 and
    t_n = t_{n-1} x / (k + n) (DLMF 8.7.1).
    """
    dtype = upcast(k.type.dtype, x.type.dtype, "float32")
    k, x = k.astype(dtype), x.astype(dtype)
    eps = np.array(np.finfo(dtype).eps, dtype=dtype)
    max_iters = switch(
        skip_loop, np.array(0, dtype="int32"), np.array(1e5, dtype="int32")
    )

    def inner_loop(s, ds, t, dt, k_plus_n, x):
        k_plus_n += 1
        r = x / k_plus_n
        # dr/dk = -r / (k + n)
        dt = r * (dt - t / k_plus_n)
        t = t * r
        s += t
        ds += dt
        return (
            (s, ds, t, dt, k_plus_n),
            (t <= eps * s) & (scalar_abs(dt) <= eps * scalar_abs(ds)),
        )

    one, zero = np.array(1, dtype=dtype), np.array(0, dtype=dtype)
    init = [one, zero, one, zero, k]
    s, ds, *_, converges = _make_scalar_loop(
        max_iters, init, [x], inner_loop, name="gammainc_grad_series"
    )
    log_x = log(x)
    grad = exp(k * log_x - x - gammaln(k + 1)) * (s * (log_x - psi(k + 1)) + ds)
    return switch(converges, grad, np.array(np.nan, dtype=dtype))


def _gammaincc_grad_cf(k, x, skip_loop):
    """dQ/dk from the continued fraction of Q, differentiated through its recurrence.

    Q(k, x) = x^k e^-x / Gamma(k) * lim p_n / q_n, with the convergents of the
    continued fraction as Cephes `igamc` computes them (DLMF 8.9.2).
    """
    dtype = upcast(k.type.dtype, x.type.dtype, "float32")
    k, x = k.astype(dtype), x.astype(dtype)
    eps = np.array(np.finfo(dtype).eps, dtype=dtype)
    one, zero = np.array(1, dtype=dtype), np.array(0, dtype=dtype)
    log_x = log(x)
    log_prefactor = k * log_x - x - gammaln(k)
    # Q underflows, as in Cephes. Also avoids overflowing the convergents for huge x.
    underflow = (log_prefactor < np.log(np.finfo(dtype).tiny)) & (k > 0)
    max_iters = switch(
        skip_loop | underflow,
        np.array(0, dtype="int32"),
        np.array(1e5, dtype="int32"),
    )

    def inner_loop(f, df, pm2, pm1, qm2, qm1, dpm2, dpm1, dqm2, dqm1, n, k, x):
        n += 1
        # dz/dk = -1 and d(yn)/dk = -n
        z = x + 2 * n + 2 - k
        yn = (n + 1 - k) * n
        p = pm1 * z - pm2 * yn
        q = qm1 * z - qm2 * yn
        dp = dpm1 * z - pm1 - dpm2 * yn + pm2 * n
        dq = dqm1 * z - qm1 - dqm2 * yn + qm2 * n
        q_is_zero = eq(q, 0)
        f_new = switch(q_is_zero, f, p / q)
        df_new = switch(q_is_zero, df, (dp - f_new * dq) / q)
        converged = (
            ~q_is_zero
            & (scalar_abs(f_new - f) <= eps * scalar_abs(f_new))
            & (scalar_abs(df_new - df) <= eps * scalar_abs(df_new))
        )
        # Rescale before the convergents overflow
        s = switch(scalar_abs(p) > 1 / eps, eps, one)
        return (
            (
                f_new,
                df_new,
                pm1 * s,
                p * s,
                qm1 * s,
                q * s,
                dpm1 * s,
                dp * s,
                dqm1 * s,
                dq * s,
                n,
            ),
            converged,
        )

    pm1 = x + 1
    qm1 = (x + 2 - k) * x
    f = pm1 / qm1
    df = f * x / qm1
    init = [f, df, one, pm1, x, qm1, zero, zero, zero, -x, zero]
    f, df, *_, converges = _make_scalar_loop(
        max_iters, init, [k, x], inner_loop, name="gammaincc_grad_cf"
    )
    grad = exp(log_prefactor) * (f * (log_x - psi(k)) + df)
    return switch(
        underflow, zero, switch(converges, grad, np.array(np.nan, dtype=dtype))
    )


def gammainc_grad(k, x):
    """Gradient of the regularized lower gamma function (P) wrt to the first
    argument (k, a.k.a. alpha).

    Differentiates the power series of P for x <= max(k, 1) and the continued
    fraction of Q = 1 - P otherwise, the split Cephes uses for P and Q.
    """
    dtype = upcast(k.type.dtype, x.type.dtype, "float32")
    nan_branch = (k < 0) | (x < 0)
    zero_branch = eq(x, 0) | isinf(x)
    series_branch = (x <= 1) | (x <= k)
    skip_loops = nan_branch | zero_branch
    return switch(
        nan_branch,
        np.array(np.nan, dtype=dtype),
        switch(
            zero_branch,
            np.array(0, dtype=dtype),
            switch(
                series_branch,
                _gammainc_grad_series(k, x, skip_loop=skip_loops | ~series_branch),
                -_gammaincc_grad_cf(k, x, skip_loop=skip_loops | series_branch),
            ),
        ),
    )


def gammaincc_grad(k, x):
    """Gradient of the regularized upper gamma function (Q) wrt to the first
    argument (k, a.k.a. alpha).
    """
    return -gammainc_grad(k, x)


class Jv(BinaryScalarOp):
    """
    Bessel function of the first kind of order v (real).
    """

    name = "jv"

    resolve_dtypes = _resolve_float_dtypes

    nfunc_spec = ("scipy.special.jv", 2, 1)

    def impl(self, v, x):
        return special.jv(v, x)

    def pullback(self, inputs, outputs, grads):
        v, x = inputs
        (gz,) = grads
        return [
            grad_not_implemented(self, 0, v),
            gz * (jv(v - 1, x) - jv(v + 1, x)) / 2.0,
        ]

    def c_code(self, *args, **kwargs):
        raise NotImplementedError()


jv = Jv()


class J1(UnaryScalarOp):
    name = "j1"

    resolve_dtypes = _resolve_float_dtypes

    preserves_zero = True
    """
    Bessel function of the first kind of order 1.
    """

    nfunc_spec = ("scipy.special.j1", 1, 1)

    def impl(self, x):
        return special.j1(x)

    def pullback(self, inputs, outputs, grads):
        (x,) = inputs
        (gz,) = grads
        return [gz * (j0(x) - jv(2, x)) / 2.0]

    def c_code(self, node, name, inp, out, sub):
        (x,) = inp
        (z,) = out
        if node.inputs[0].type in float_types:
            return f"""{z} =
                j1({x});"""
        raise NotImplementedError("only floating point is implemented")


j1 = J1()


class J0(UnaryScalarOp):
    """
    Bessel function of the first kind of order 0.
    """

    name = "j0"

    resolve_dtypes = _resolve_float_dtypes

    nfunc_spec = ("scipy.special.j0", 1, 1)

    def impl(self, x):
        return special.j0(x)

    def pullback(self, inp, outputs, grads):
        (x,) = inp
        (gz,) = grads
        return [gz * -1 * j1(x)]

    def c_code(self, node, name, inp, out, sub):
        (x,) = inp
        (z,) = out
        if node.inputs[0].type in float_types:
            return f"""{z} =
                j0({x});"""
        raise NotImplementedError("only floating point is implemented")


j0 = J0()


class I1(UnaryScalarOp):
    name = "i1"

    resolve_dtypes = _resolve_float_dtypes

    preserves_zero = True
    monotonic_increasing = True
    """
    Modified Bessel function of the first kind of order 1.
    """

    nfunc_spec = ("scipy.special.i1", 1, 1)

    def impl(self, x):
        return special.i1(x)

    def pullback(self, inputs, outputs, grads):
        (x,) = inputs
        (gz,) = grads
        return [gz * (i0(x) + ive(2, x) * exp(abs(x))) / 2.0]

    def c_code(self, *args, **kwargs):
        raise NotImplementedError()


i1 = I1()


class I0(UnaryScalarOp):
    """
    Modified Bessel function of the first kind of order 0.
    """

    name = "i0"

    resolve_dtypes = _resolve_float_dtypes

    nfunc_spec = ("scipy.special.i0", 1, 1)

    def impl(self, x):
        return special.i0(x)

    def pullback(self, inp, outputs, grads):
        (x,) = inp
        (gz,) = grads
        return [gz * i1(x)]

    def c_code(self, *args, **kwargs):
        raise NotImplementedError()


i0 = I0()


class Ive(BinaryScalarOp):
    """
    Exponentially scaled modified Bessel function of the first kind of order v (real).
    """

    name = "ive"

    resolve_dtypes = _resolve_float_dtypes

    nfunc_spec = ("scipy.special.ive", 2, 1)

    def impl(self, v, x):
        return special.ive(v, x)

    def pullback(self, inputs, outputs, grads):
        v, x = inputs
        (gz,) = grads
        return [
            grad_not_implemented(self, 0, v),
            gz
            * (ive(v - 1, x) - 2.0 * _unsafe_sign(x) * ive(v, x) + ive(v + 1, x))
            / 2.0,
        ]

    def c_code(self, *args, **kwargs):
        raise NotImplementedError()


ive = Ive()


class Kve(BinaryScalarOp):
    """Exponentially scaled modified Bessel function of the second kind of real order v."""

    name = "kve"

    resolve_dtypes = _resolve_float_dtypes

    nfunc_spec = ("scipy.special.kve", 2, 1)

    def impl(self, v, x):
        return special.kve(v, x)

    def pullback(self, inputs, outputs, output_grads):
        v, x = inputs
        [kve_vx] = outputs
        [g_out] = output_grads
        # (1 -v/x) * kve(v, x) - kve(v - 1, x)
        kve_vm1x = self(v - 1, x)
        dx = (1 - v / x) * kve_vx - kve_vm1x

        return [
            grad_not_implemented(self, 0, v),
            g_out * dx,
        ]

    def c_code(self, *args, **kwargs):
        raise NotImplementedError()


kve = Kve()


class Sigmoid(UnaryScalarOp):
    """
    Logistic sigmoid function (1 / (1 + exp(-x)), also known as expit or inverse logit
    """

    name = "sigmoid"

    resolve_dtypes = _resolve_float_dtypes

    monotonic_increasing = True
    non_negative = True
    nfunc_spec = ("scipy.special.expit", 1, 1)

    def impl(self, x):
        return special.expit(x)

    def pullback(self, inp, outputs, grads):
        (x,) = inp
        (gz,) = grads
        y = sigmoid(x)
        rval = gz * y * (1.0 - y)

        assert rval.type.dtype.find("float") != -1

        return [rval]

    def c_code(self, node, name, inp, out, sub):
        (x,) = inp
        (z,) = out

        if node.inputs[0].type in float_types:
            # exp(-|x|) is shared with Softplus, so the compiler can reuse it
            if node.inputs[0].type == float64:
                return f"""{{
                    double e = exp(-fabs({x}));
                    {z} = ({x} >= 0 ? 1.0 : e) / (1.0 + e);
                }}"""
            else:
                return f"""{{
                    float e = exp(-fabsf({x}));
                    {z} = ({x} >= 0 ? 1.0f : e) / (1.0f + e);
                }}"""
        else:
            raise NotImplementedError("only floatingpoint is implemented")

    def c_code_cache_version(self):
        v = super().c_code_cache_version()
        if v:
            return (3, *v)
        else:
            return v


sigmoid = Sigmoid()


class Softplus(UnaryScalarOp):
    r"""
    Compute log(1 + exp(x)), also known as softplus or log1pexp

    This function is numerically faster than the naive approach, and does not overflow
    for large values of x.

    For details, see
    https://cran.r-project.org/web/packages/Rmpfr/vignettes/log1mexp-note.pdf

    References
    ----------
    .. [Machler2012] Martin Mächler (2012).
        "Accurately computing `\log(1-\exp(- \mid a \mid))` Assessed by the Rmpfr package"
    """

    resolve_dtypes = _resolve_float_dtypes

    monotonic_increasing = True
    non_negative = True

    def impl(self, x):
        # Same formula as the compiled backends. Cast integers first: numpy would compute
        # int8/uint8 in half-precision (float16), and -abs(x) wraps for unsigned integers.
        x_dtype = getattr(x, "dtype", None)
        if x_dtype is not None and x_dtype.kind in "iub":
            x = x.astype("float32" if x_dtype.itemsize <= 2 else "float64")
        return np.maximum(x, 0) + np.log1p(np.exp(-np.abs(x)))

    def pullback(self, inp, outputs, grads):
        (x,) = inp
        (gz,) = grads
        return [gz * sigmoid(x)]

    def c_code(self, node, name, inp, out, sub):
        (x,) = inp
        (z,) = out
        # Branch-free, and exp(-|x|) is shared with Sigmoid
        if node.inputs[0].type in float_types:
            if node.inputs[0].type == float64:
                return f"{z} = fmax({x}, 0.0) + log1p(exp(-fabs({x})));"
            else:
                return f"{z} = fmaxf({x}, 0.0f) + log1p(exp(-fabsf({x})));"
        else:
            raise NotImplementedError("only floatingpoint is implemented")

    def c_code_cache_version(self):
        v = super().c_code_cache_version()
        if v:
            return (4, *v)
        else:
            return v


softplus = Softplus()


class Log1mexp(UnaryScalarOp):
    r"""
    Compute log(1 - exp(x)), also known as log1mexp

    This function is numerically more stable than the naive approach.

    For details, see
    https://cran.r-project.org/web/packages/Rmpfr/vignettes/log1mexp-note.pdf

    References
    ----------
    .. [Machler2012] Martin Mächler (2012).
        "Accurately computing `\log(1-\exp(- \mid a \mid))` Assessed by the Rmpfr package"
    """

    resolve_dtypes = _resolve_float_dtypes

    monotonic_decreasing = True

    def impl(self, x):
        if x < np.log(0.5):
            return np.log1p(-np.exp(x))
        else:
            return np.log(-np.expm1(x))

    def pullback(self, inp, outputs, grads):
        (x,) = inp
        (gz,) = grads
        res = true_div(-1.0, expm1(-x))
        # Correct gradient at 0.0 to be -inf
        res = switch(isinf(res), -np.inf, res)
        return [gz * res]

    def c_code(self, node, name, inp, out, sub):
        (x,) = inp
        (z,) = out

        if node.inputs[0].type in float_types:
            if node.inputs[0].type == float64:
                return f"{z} = {x} < -0.6931471805599453 ? log1p(-exp({x})) : log(-expm1({x}));"
            else:
                return f"{z} = {x} < -0.6931471805599453f ? log1p(-exp({x})) : log(-expm1({x}));"
        else:
            raise NotImplementedError("only floating point is implemented")


log1mexp = Log1mexp()


class BetaInc(ScalarOp):
    """
    Regularized incomplete beta function
    """

    name = "betainc"

    resolve_dtypes = _resolve_float_no_complex_dtypes

    nin = 3
    nfunc_spec = ("scipy.special.betainc", 3, 1)

    def impl(self, a, b, x):
        return special.betainc(a, b, x)

    def pullback(self, inp, outputs, grads):
        a, b, x = inp
        (gz,) = grads

        return [
            gz * betainc_grad(a, b, x, True),
            gz * betainc_grad(a, b, x, False),
            gz
            * exp(
                log1p(-x) * (b - 1)
                + log(x) * (a - 1)
                - (gammaln(a) + gammaln(b) - gammaln(a + b))
            ),
        ]

    def c_support_code(self, **kwargs):
        return (C_CODE_PATH / "incbet.c").read_text(encoding="utf-8")

    def c_code(self, node, name, inp, out, sub):
        (a, b, x) = inp
        (z,) = out
        if (
            node.inputs[0].type in float_types
            and node.inputs[1].type in float_types
            and node.inputs[2].type in float_types
        ):
            return f"""{z} = BetaInc({a}, {b}, {x});"""

        raise NotImplementedError("type not supported", type)

    def c_code_cache_version(self):
        return (2,)


betainc = BetaInc()


def betainc_grad(p, q, x, wrtp: bool):
    """
    Gradient of the regularized incomplete beta function wrt to the first
    argument `p` (aka alpha) or the second argument `q` (aka beta),
    depending on whether `wrtp` is true.

    Reference: Boik, R. J., & Robison-Cox, J. F. (1998). Derivatives of the incomplete beta function.
    Journal of Statistical Software, 3(1), 1-20.
    """

    def _betainc_der(p, q, x, wrtp, skip_loop):
        dtype = upcast(p.type.dtype, q.type.dtype, x.type.dtype, "float32")

        def betaln(a, b):
            return gammaln(a) + (gammaln(b) - gammaln(a + b))

        def _betainc_a_n(f, p, q, n):
            """
            Numerator (a_n) of the nth approximant of the continued fraction
            representation of the regularized incomplete beta function
            """

            p2n = p + 2 * n
            F1 = p**2 * f**2 * (n - 1) / (q**2)
            F2 = (
                (p + q + n - 2)
                * (p + n - 1)
                * (q - n)
                / ((p2n - 3) * (p2n - 2) ** 2 * (p2n - 1))
            )

            return switch(
                eq(n, 1),
                p * f * (q - 1) / (q * (p + 1)),
                F1 * F2,
            )

        def _betainc_b_n(f, p, q, n):
            """
            Offset (b_n) of the nth approximant of the continued fraction
            representation of the regularized incomplete beta function
            """
            pf = p * f
            p2n = p + 2 * n

            N1 = 2 * (pf + 2 * q) * n * (n + p - 1) + p * q * (p - 2 - pf)
            D1 = q * (p2n - 2) * p2n

            return N1 / D1

        def _betainc_da_n_dp(f, p, q, n):
            """
            Derivative of a_n wrt p
            """

            pp = p**2
            ppp = pp * p
            p2n = p + 2 * n

            N1 = -(n - 1) * f**2 * pp * (q - n)
            N2a = (-8 + 8 * p + 8 * q) * n**3
            N2b = (16 * pp + (-44 + 20 * q) * p + 26 - 24 * q) * n**2
            N2c = (10 * ppp + (14 * q - 46) * pp + (-40 * q + 66) * p - 28 + 24 * q) * n
            N2d = 2 * pp**2 + (-13 + 3 * q) * ppp + (-14 * q + 30) * pp
            N2e = (-29 + 19 * q) * p + 10 - 8 * q

            D1 = q**2 * (p2n - 3) ** 2
            D2 = (p2n - 2) ** 3 * (p2n - 1) ** 2

            return switch(
                eq(n, 1),
                -p * f * (q - 1) / (q * (p + 1) ** 2),
                (N1 / D1) * (N2a + N2b + N2c + N2d + N2e) / D2,
            )

        def _betainc_da_n_dq(f, p, q, n):
            """
            Derivative of a_n wrt q
            """
            p2n = p + 2 * n
            F1 = (p**2 * f**2 / (q**2)) * (n - 1) * (p + n - 1) * (2 * q + p - 2)
            D1 = (p2n - 3) * (p2n - 2) ** 2 * (p2n - 1)

            return switch(
                eq(n, 1),
                p * f / (q * (p + 1)),
                F1 / D1,
            )

        def _betainc_db_n_dp(f, p, q, n):
            """
            Derivative of b_n wrt p
            """
            p2n = p + 2 * n
            pp = p**2
            q4 = 4 * q
            p4 = 4 * p

            F1 = (p * f / q) * (
                (-p4 - q4 + 4) * n**2 + (p4 - 4 + q4 - 2 * pp) * n + pp * q
            )
            D1 = (p2n - 2) ** 2 * p2n**2

            return F1 / D1

        def _betainc_db_n_dq(f, p, q, n):
            """
            Derivative of b_n wrt to q
            """
            p2n = p + 2 * n
            return -(p**2 * f) / (q * (p2n - 2) * p2n)

        min_iters = np.array(3, dtype="int32")
        max_iters = switch(
            skip_loop, np.array(0, dtype="int32"), np.array(200, dtype="int32")
        )
        err_threshold = np.array(1e-12, dtype=config.floatX)

        Am2, Am1 = np.array(1, dtype=dtype), np.array(1, dtype=dtype)
        Bm2, Bm1 = np.array(0, dtype=dtype), np.array(1, dtype=dtype)
        dAm2, dAm1 = np.array(0, dtype=dtype), np.array(0, dtype=dtype)
        dBm2, dBm1 = np.array(0, dtype=dtype), np.array(0, dtype=dtype)

        f = (q * x) / (p * (1 - x))
        K = exp(p * log(x) + (q - 1) * log1p(-x) - log(p) - betaln(p, q))
        if wrtp:
            dK = log(x) - reciprocal(p) + psi(p + q) - psi(p)
        else:
            dK = log1p(-x) + psi(p + q) - psi(q)

        derivative = np.array(0, dtype=dtype)
        n = np.array(1, dtype="int16")  # Enough for 200 max iters

        def inner_loop(
            derivative,
            Am2,
            Am1,
            Bm2,
            Bm1,
            dAm2,
            dAm1,
            dBm2,
            dBm1,
            n,
            f,
            p,
            q,
            K,
            dK,
        ):
            a_n_ = _betainc_a_n(f, p, q, n)
            b_n_ = _betainc_b_n(f, p, q, n)
            if wrtp:
                da_n = _betainc_da_n_dp(f, p, q, n)
                db_n = _betainc_db_n_dp(f, p, q, n)
            else:
                da_n = _betainc_da_n_dq(f, p, q, n)
                db_n = _betainc_db_n_dq(f, p, q, n)

            A = a_n_ * Am2 + b_n_ * Am1
            B = a_n_ * Bm2 + b_n_ * Bm1
            dA = da_n * Am2 + a_n_ * dAm2 + db_n * Am1 + b_n_ * dAm1
            dB = da_n * Bm2 + a_n_ * dBm2 + db_n * Bm1 + b_n_ * dBm1

            Am2, Am1 = identity(Am1), identity(A)
            Bm2, Bm1 = identity(Bm1), identity(B)
            dAm2, dAm1 = identity(dAm1), identity(dA)
            dBm2, dBm1 = identity(dBm1), identity(dB)

            F1 = A / B
            F2 = (dA - F1 * dB) / B
            derivative_new = K * (F1 * dK + F2)

            errapx = scalar_abs(derivative - derivative_new)
            d_errapx = errapx / maximum(err_threshold, scalar_abs(derivative_new))

            min_iters_cond = n > (min_iters - 1)
            derivative = switch(
                min_iters_cond,
                derivative_new,
                derivative,
            )
            n += 1

            return (
                (derivative, Am2, Am1, Bm2, Bm1, dAm2, dAm1, dBm2, dBm1, n),
                (d_errapx <= err_threshold) & min_iters_cond,
            )

        init = [derivative, Am2, Am1, Bm2, Bm1, dAm2, dAm1, dBm2, dBm1, n]
        constant = [f, p, q, K, dK]
        grad, *_, grad_converges = _make_scalar_loop(
            max_iters, init, constant, inner_loop, name="betainc_grad"
        )
        return switch(grad_converges, grad, np.nan)

    # Input validation
    nan_branch = (x < 0) | (x > 1) | (p < 0) | (q < 0)
    flip_branch = x > (p / (p + q))
    grad = switch(
        nan_branch,
        np.nan,
        switch(
            flip_branch,
            -_betainc_der(q, p, 1 - x, not wrtp, skip_loop=nan_branch | (~flip_branch)),
            _betainc_der(p, q, x, wrtp, skip_loop=nan_branch | flip_branch),
        ),
    )
    return grad


class BetaIncInv(ScalarOp):
    """
    Inverse of the regularized incomplete beta function.
    """

    name = "betaincinv"

    resolve_dtypes = _resolve_float_no_complex_dtypes

    nfunc_spec = ("scipy.special.betaincinv", 3, 1)

    def impl(self, a, b, x):
        return special.betaincinv(a, b, x)

    def pullback(self, inputs, outputs, grads):
        (a, b, x) = inputs
        (gz,) = grads
        return [
            grad_not_implemented(self, 0, a),
            grad_not_implemented(self, 0, b),
            gz
            * exp(betaln(a, b))
            * ((1 - betaincinv(a, b, x)) ** (1 - b))
            * (betaincinv(a, b, x) ** (1 - a)),
        ]

    def c_code(self, *args, **kwargs):
        raise NotImplementedError()


betaincinv = BetaIncInv()


def betaln(a, b):
    """
    Beta function from gamma function.
    """

    return gammaln(a) + gammaln(b) - gammaln(a + b)


class Hyp2F1(ScalarOp):
    """
    Gaussian hypergeometric function ``2F1(a, b; c; z)``.

    """

    name = "hyp2f1"

    resolve_dtypes = _resolve_float_dtypes

    nin = 4
    nfunc_spec = ("scipy.special.hyp2f1", 4, 1)

    def impl(self, a, b, c, z):
        return special.hyp2f1(a, b, c, z)

    def pullback(self, inputs, outputs, grads):
        a, b, c, z = inputs
        (gz,) = grads
        grad_a, grad_b, grad_c = hyp2f1_grad(a, b, c, z, wrt=[0, 1, 2])
        return [
            gz * grad_a,
            gz * grad_b,
            gz * grad_c,
            gz * ((a * b) / c) * hyp2f1(a + 1, b + 1, c + 1, z),
        ]

    def c_code(self, *args, **kwargs):
        raise NotImplementedError()


hyp2f1 = Hyp2F1()


def _unsafe_sign(x):
    # Unlike scalar.sign we don't worry about x being 0 or nan
    return switch(x > 0, 1, -1)


class Grad2F1Loop(ScalarLoop):
    """Subclass of ScalarLoop for easier targetting in rewrites"""


def _grad_2f1_loop(a, b, c, z, a_has_c, b_has_c, *, skip_loop, wrt, dtype):
    """
    Notes
    -----
    The algorithm can be derived by looking at the ratio of two successive terms in the series
    β_{k+1}/β_{k} = A(k)/B(k)
    β_{k+1} = A(k)/B(k) * β_{k}
    d[β_{k+1}] = d[A(k)/B(k)] * β_{k} + A(k)/B(k) * d[β_{k}] via the product rule

    In the 2F1, A(k)/B(k) corresponds to (((a + k) * (b + k) / ((c + k) (1 + k))) * z

    The partial d[A(k)/B(k)] with respect to the 3 first inputs can be obtained from the ratio A(k)/B(k),
    by dropping the respective term
    d/da[A(k)/B(k)] = A(k)/B(k) / (a + k)
    d/db[A(k)/B(k)] = A(k)/B(k) / (b + k)
    d/dc[A(k)/B(k)] = A(k)/B(k) * (c + k)

    The algorithm is implemented in the log scale, which adds the complexity of working with absolute terms and
    tracking their signs.

    When `a_has_c` (or `b_has_c`) is true, `a` (or `b`) stands for `c` minus the actual parameter (see
    `hyp2f1_grad`), so the derivative with respect to `c` also includes the one with respect to `a` (or `b`), e.g.
    d/dc[A(k)/B(k)] = A(k)/B(k) * (1 / (b + k) - 1 / (c + k))
    """

    min_steps = np.array(
        10, dtype="int32"
    )  # https://github.com/stan-dev/math/issues/2857
    max_steps = switch(
        skip_loop, np.array(0, dtype="int32"), np.array(int(1e6), dtype="int32")
    )
    precision = np.array(1e-14, dtype=config.floatX)

    grads = [np.array(0, dtype=dtype) if i in wrt else None for i in range(3)]
    log_gs = [np.array(-np.inf, dtype=dtype) if i in wrt else None for i in range(3)]
    log_gs_signs = [np.array(1, dtype="int8") if i in wrt else None for i in range(3)]

    log_t = np.array(0.0, dtype=dtype)
    log_t_sign = np.array(1, dtype="int8")

    log_z = log(scalar_abs(z))
    sign_z = _unsafe_sign(z)

    sign_zk = sign_z
    k = np.array(0, dtype="int32")

    def inner_loop(*args):
        (
            *grads_vars,
            log_t,
            log_t_sign,
            sign_zk,
            k,
            a,
            b,
            c,
            log_z,
            sign_z,
            a_has_c,
            b_has_c,
        ) = args

        (
            grad_a,
            grad_b,
            grad_c,
            log_g_a,
            log_g_b,
            log_g_c,
            log_g_sign_a,
            log_g_sign_b,
            log_g_sign_c,
        ) = grads_vars

        p = (a + k) * (b + k) / ((c + k) * (k + 1))
        if p.type.dtype != dtype:
            p = p.astype(dtype)

        # If p==0, don't update grad and get out of while loop next
        p_zero = eq(p, 0)

        if 0 in wrt:
            term_a = log_g_sign_a * log_t_sign * exp(log_g_a - log_t)
            term_a += reciprocal(a + k)
            if term_a.type.dtype != dtype:
                term_a = term_a.astype(dtype)
        if 1 in wrt:
            term_b = log_g_sign_b * log_t_sign * exp(log_g_b - log_t)
            term_b += reciprocal(b + k)
            if term_b.type.dtype != dtype:
                term_b = term_b.astype(dtype)
        if 2 in wrt:
            term_c = log_g_sign_c * log_t_sign * exp(log_g_c - log_t)
            term_c -= reciprocal(c + k)
            term_c += switch(a_has_c, reciprocal(a + k), 0)
            term_c += switch(b_has_c, reciprocal(b + k), 0)
            if term_c.type.dtype != dtype:
                term_c = term_c.astype(dtype)

        log_t = log_t + log(scalar_abs(p)) + log_z
        log_t_sign = (_unsafe_sign(p) * log_t_sign).astype("int8")

        grads = [None] * 3
        log_gs = [None] * 3
        log_gs_signs = [None] * 3
        grad_incs = [None] * 3

        if 0 in wrt:
            log_g_a = log_t + log(scalar_abs(term_a))
            log_g_sign_a = (_unsafe_sign(term_a) * log_t_sign).astype("int8")
            grad_inc_a = log_g_sign_a * exp(log_g_a) * sign_zk
            grads[0] = switch(p_zero, grad_a, grad_a + grad_inc_a)
            log_gs[0] = log_g_a
            log_gs_signs[0] = log_g_sign_a
            grad_incs[0] = grad_inc_a
        if 1 in wrt:
            log_g_b = log_t + log(scalar_abs(term_b))
            log_g_sign_b = (_unsafe_sign(term_b) * log_t_sign).astype("int8")
            grad_inc_b = log_g_sign_b * exp(log_g_b) * sign_zk
            grads[1] = switch(p_zero, grad_b, grad_b + grad_inc_b)
            log_gs[1] = log_g_b
            log_gs_signs[1] = log_g_sign_b
            grad_incs[1] = grad_inc_b
        if 2 in wrt:
            log_g_c = log_t + log(scalar_abs(term_c))
            log_g_sign_c = (_unsafe_sign(term_c) * log_t_sign).astype("int8")
            grad_inc_c = log_g_sign_c * exp(log_g_c) * sign_zk
            grads[2] = switch(p_zero, grad_c, grad_c + grad_inc_c)
            log_gs[2] = log_g_c
            log_gs_signs[2] = log_g_sign_c
            grad_incs[2] = grad_inc_c

        sign_zk *= sign_z
        k += 1

        abs_grad_incs = [
            scalar_abs(grad_inc) for grad_inc in grad_incs if grad_inc is not None
        ]
        if len(grad_incs) == 1:
            [max_abs_grad_inc] = grad_incs
        else:
            max_abs_grad_inc = reduce(maximum, abs_grad_incs)

        return (
            (*grads, *log_gs, *log_gs_signs, log_t, log_t_sign, sign_zk, k),
            (eq(p, 0) | ((k > min_steps) & (max_abs_grad_inc <= precision))),
        )

    init = [*grads, *log_gs, *log_gs_signs, log_t, log_t_sign, sign_zk, k]
    constant = [a, b, c, log_z, sign_z, a_has_c, b_has_c]
    *loop_outs, converges = _make_scalar_loop(
        max_steps, init, constant, inner_loop, name="hyp2f1_grad", loop_op=Grad2F1Loop
    )
    return *loop_outs[: len(wrt)], converges


def hyp2f1_grad(a, b, c, z, wrt: tuple[int, ...]):
    dtype = upcast(a.type.dtype, b.type.dtype, c.type.dtype, z.type.dtype, "float32")

    def is_nonpositive_integer(x):
        if x.type.dtype not in integer_types:
            return eq(floor(x), x) & (x <= 0)
        else:
            return x <= 0

    def check_2f1_converges(a, b, c, z):
        a_is_polynomial = is_nonpositive_integer(a) & (scalar_abs(a) >= 0)
        num_terms = switch(
            a_is_polynomial,
            floor(scalar_abs(a)).astype("int64"),
            0,
        )

        b_is_polynomial = is_nonpositive_integer(b) & (scalar_abs(b) >= num_terms)
        num_terms = switch(
            b_is_polynomial,
            floor(scalar_abs(b)).astype("int64"),
            num_terms,
        )

        is_undefined = is_nonpositive_integer(c) & (scalar_abs(c) <= num_terms)
        is_polynomial = a_is_polynomial | b_is_polynomial

        return (~is_undefined) & (
            is_polynomial | (scalar_abs(z) < 1) | (eq(scalar_abs(z), 1) & (c > (a + b)))
        )

    # For z < 0 the series alternates and loses accuracy (or diverges for z < -1), so we use the Pfaff transformation
    # 2F1(a, b; c; z) = (1 - z)**(-a) * 2F1(a, c - b; c; z / (z - 1))
    #                 = (1 - z)**(-b) * 2F1(c - a, b; c; z / (z - 1))
    # on the smaller of a and b, as a very negative c - a or c - b also makes the series alternate.
    # A non-positive integer c, c - a or c - b would cut the series short.
    try_pfaff = (z < 0) & ~is_nonpositive_integer(c)
    can_shift_a = ~is_nonpositive_integer(c - a)
    can_shift_b = ~is_nonpositive_integer(c - b)
    shift_b = try_pfaff & can_shift_b & ((b <= a) | ~can_shift_a)
    shift_a = try_pfaff & can_shift_a & ~shift_b
    use_pfaff = shift_a | shift_b
    # Keep the branches that the switches don't take finite
    pfaff_z = switch(use_pfaff, z, 0)
    log1m_z = log1p(-pfaff_z)
    series_a = switch(shift_a, c - a, a)
    series_b = switch(shift_b, c - b, b)
    series_z = switch(use_pfaff, pfaff_z / (pfaff_z - 1), z)

    # We have to pass the converges flag to interrupt the loop, as the switch is not lazy
    z_is_zero = eq(z, 0)
    converges = check_2f1_converges(series_a, series_b, c, series_z)
    *grads, _grad_converges = _grad_2f1_loop(
        series_a,
        series_b,
        c,
        series_z,
        shift_a,
        shift_b,
        skip_loop=z_is_zero | (~converges),
        wrt=wrt,
        dtype=dtype,
    )

    # Undo the transformation. Without it, scale is 1 and log1m_z is 0.
    scale = exp(-switch(shift_a, b, a) * log1m_z)
    for i, wrt_i in enumerate(wrt):
        if wrt_i == 0:
            grads[i] = switch(
                shift_a,
                -scale * grads[i],
                scale * grads[i] - log1m_z * switch(shift_b, hyp2f1(a, b, c, z), 0),
            )
        elif wrt_i == 1:
            grads[i] = switch(
                shift_b,
                -scale * grads[i],
                scale * grads[i] - log1m_z * switch(shift_a, hyp2f1(a, b, c, z), 0),
            )
        else:
            grads[i] = scale * grads[i]

    return [
        switch(
            z_is_zero,
            0,
            switch(
                converges,
                grad,
                np.nan,
            ),
        )
        for grad in grads
    ]
