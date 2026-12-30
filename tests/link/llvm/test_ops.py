"""Ops on the LLVM path, against PyTensor's reference implementation."""

import itertools
import re

import numpy as np
import pytest

import pytensor
import pytensor.tensor as pt
from pytensor.compile.builders import OpFromGraph
from pytensor.compile.mode import get_mode
from pytensor.raise_op import Assert, CheckAndRaise
from pytensor.tensor.basic import ExtractDiag
from pytensor.tensor.blockwise import Blockwise
from pytensor.tensor.extra_ops import CumOp
from pytensor.tensor.linalg import (
    cho_solve,
    cholesky,
    det,
    eigh,
    eigvalsh,
    inv,
    lu,
    lu_factor,
    lu_solve,
    pinv,
    qr,
    slogdet,
    solve,
    solve_triangular,
    svd,
)
from pytensor.tensor.linalg.solvers.triangular import SolveTriangular


pytensor_llvm = pytest.importorskip("pytensor_llvm")

LLVM = get_mode("LLVM")
NO_FALLBACK = LLVM.clone(link_kwargs={"numba_fallback": False})
rng = np.random.default_rng(3)


def compare(
    inputs, outputs, values, mode=NO_FALLBACK, rtol=1e-10, atol=1e-12, check_dtype=True
):
    f = pytensor.function(inputs, outputs, mode=mode, on_unused_input="ignore")
    g = pytensor.function(
        inputs, outputs, mode="FAST_COMPILE", on_unused_input="ignore"
    )
    res, ref = f(*values), g(*values)
    if not isinstance(res, list):
        res, ref = [res], [ref]
    for a, b in zip(res, ref, strict=True):
        if check_dtype:
            assert np.asarray(a).dtype == np.asarray(b).dtype
        np.testing.assert_allclose(a, b, rtol=rtol, atol=atol, equal_nan=True)
    return f


def steps(f):
    return f.maker.linker.program.steps


def test_dump_lists_values_and_steps():
    x = pt.matrix("x")
    f = compare([x], pt.exp(x).sum(axis=1) + x[:, 0], [rng.random((3, 4))])
    text = f.maker.linker.program.dump()
    assert re.search(r"^program\(%0\) -> \(%\d+ \w+\) \{$", text, re.M), text
    assert "input 0" in text and "steps:" in text


@pytest.mark.parametrize(
    "index",
    [
        lambda x, a, b: x[a],
        lambda x, a, b: x[1:, a],
        lambda x, a, b: x[::-1, a:b],
        lambda x, a, b: x[-2:, :, ::2],
        lambda x, a, b: x[a, b, 1],
        lambda x, a, b: x[b:a:-1],
    ],
)
def test_subtensor(index):
    x = pt.tensor3("x")
    a, b = pt.lscalars("a", "b")
    compare([x, a, b], index(x, a, b) * 1.0, [rng.normal(size=(6, 5, 4)), 1, 4])


def test_inc_and_set_subtensor_broadcasting():
    x = pt.matrix("x")
    y = pt.vector("y")
    i = pt.lscalar("i")
    for fn in (pt.inc_subtensor, pt.set_subtensor):
        outs = [
            fn(x[1:, i], y),
            fn(x[::2], 2.5),
            fn(x[i], y[:1] * 3),
            fn(x[:, ::-1], 1.0),
        ]
        compare([x, y, i], outs, [rng.normal(size=(5, 4)), rng.normal(size=4), 2])


@pytest.mark.parametrize("idx_dtype", ["int64", "int32", "uint8", "uint16"])
def test_take_patterns(idx_dtype):
    x = pt.tensor3("x")
    v = pt.vector("v", dtype=idx_dtype)
    m = pt.matrix("m", dtype=idx_dtype)
    outs = [x[v], x[:, v], x[:, :, v], x[m], x[:, m], x[v, v], x[:, m, m]]
    vi = [0, 2, 1, 2] if idx_dtype.startswith("uint") else [0, 2, -1, 2]
    vals = [
        rng.normal(size=(5, 4, 3)),
        np.array(vi, dtype=idx_dtype),
        np.array([[0, 1], [2, 2]], dtype=idx_dtype),
    ]
    compare([x, v, m], outs, vals)


def test_take_out_of_bounds_raises():
    x = pt.vector("x")
    y = pt.vector("y")
    v = pt.lvector("v")
    # Indices are checked after the loop, which is vectorized, so a bad index far into
    # it is caught too. One step is an AdvancedSubtensor, the other a FusedElemwise
    # reading through the index.
    f = pytensor.function([x, y, v], [x[v], (pt.exp(x[v]) * y).sum()], mode=NO_FALLBACK)
    assert [s.split("{")[0] for s in steps(f)] == ["AdvancedSubtensor", "FusedElemwise"]
    long = np.zeros(1000, dtype="int64")
    for bad in ([0, 3], [0, -4], [*long, 3]):
        with pytest.raises(Exception, match="out of bounds"):
            f(np.arange(3.0), np.ones(len(bad)), np.array(bad))
    # an empty axis: no index fits, but nothing to read is fine
    with pytest.raises(Exception, match="out of bounds"):
        f(np.zeros(0), np.ones(1), np.array([0]))
    res = f(np.zeros(0), np.ones(0), np.zeros(0, dtype="int64"))
    assert res[0].shape == (0,) and res[1] == 0
    # unsigned indices don't wrap
    u = pt.vector("u", dtype="uint8")
    f = pytensor.function([x, u], [x[u] * 2, x[u[0]] * 2], mode=NO_FALLBACK)
    f(np.arange(3.0), np.array([2, 0], dtype="uint8"))
    with pytest.raises(Exception, match="out of bounds"):
        f(np.arange(3.0), np.array([255, 0], dtype="uint8"))


def test_constant_indices_checked_when_generating_code():
    x = pt.vector("x", shape=(5,))
    y = pt.vector("y", shape=(4,))
    idx = np.array([0, 4, -5, 4])
    outs = [x[idx] * 2, x[-2] * 2, pt.inc_subtensor(x[idx], y), x[2:][[1, -3]] * 2]
    f = compare([x, y], outs, [rng.random(5), rng.random(4)])
    ir = "".join(m.optimized_ir() for m in f.maker.linker.stats.modules)
    assert "out of bounds" not in ir


def test_boolean_masks_become_unsigned_indices():
    x = pt.matrix("x", shape=(5, 3))
    y = pt.vector("y")
    mask = rng.random((5, 3)) > 0.5
    outs = [x[mask] * 2, pt.set_subtensor(x[mask], y), pt.inc_subtensor(x[~mask], 1.0)]
    f = compare([x, y], outs, [rng.random((5, 3)), rng.random(mask.sum())])
    idx_dtypes = {
        i.type.dtype
        for node in f.maker.fgraph.apply_nodes
        for i in node.inputs[1:]
        if isinstance(i, pt.TensorConstant) and i.type.ndim == 1
    }
    assert idx_dtypes == {"uint8"}


@pytest.mark.parametrize("set_", [False, True])
def test_inc_and_set_take_with_duplicates(set_):
    x = pt.matrix("x")
    v = pt.lvector("v")
    y = pt.matrix("y")
    fn = pt.set_subtensor if set_ else pt.inc_subtensor
    idx = np.array([0, 2, 2, -1])
    z = pt.matrix("z")
    outs = [fn(x[v], y), fn(x[v], 1.5), fn(x[:, v], z)]
    compare(
        [x, v, y, z],
        outs,
        [
            rng.normal(size=(5, 3)),
            idx,
            rng.normal(size=(4, 3)),
            rng.normal(size=(5, 4)),
        ],
    )


def test_shape_alloc_arange_reshape_join_split():
    x = pt.matrix("x")
    n = pt.lscalar("n")
    s = pt.dscalar("s")
    outs = [
        x.shape,
        pt.alloc(s, n, 3),
        pt.alloc(x[0], 4, x.shape[1]),
        pt.arange(n),
        pt.arange(0.5, n, 0.75),
        pt.arange(n, 0, -2),
        x.reshape((-1,)),
        x.T.reshape((2, -1)),
        pt.concatenate([x, x * 2, x[:1]], axis=0),
        pt.concatenate([x, x], axis=1),
        *pt.split(x, [1, 3], n_splits=2, axis=0),
    ]
    compare([x, n, s], outs, [rng.normal(size=(4, 3)), 5, 1.5])


def test_join_and_reshape_errors():
    x = pt.matrix("x")
    y = pt.matrix("y")
    f = pytensor.function([x, y], pt.concatenate([x, y]), mode=NO_FALLBACK)
    with pytest.raises(Exception, match="same shape"):
        f(np.ones((2, 3)), np.ones((2, 4)))
    g = pytensor.function([x], x.reshape((5, -1)), mode=NO_FALLBACK)
    with pytest.raises(Exception, match="reshape"):
        g(np.ones((2, 3)))


class SmallError(ValueError):
    pass


def test_assert_raises_its_exception_type():
    # AssertionError is a fixed kind; SmallError a ValueError the site names by its
    # qualified name, recoverable as the function was compiled to treat it
    x = pt.vector("x")
    positive = Assert("x must be positive")(x, pt.all(x > 0))
    small = CheckAndRaise(SmallError, "x must be small")(x, pt.all(x < 10))
    mode = NO_FALLBACK.clone(link_kwargs={"recoverable_exceptions": (SmallError,)})
    f = compare([x], [positive * 2, small * 2], [np.ones(3)], mode=mode)
    with pytest.raises(AssertionError, match="x must be positive") as e:
        f(-np.ones(3))
    assert not e.value.llvm_error.recoverable
    with pytest.raises(SmallError, match="x must be small") as e:
        f(np.full(3, 20.0))
    info = e.value.llvm_error
    assert info.recoverable and info.kind == pytensor_llvm.runtime.ERR_VALUE
    node = f.maker.linker.program.path_nodes(info.path)[-1]
    assert isinstance(node.op, CheckAndRaise) and info.origin == str(node.op)


def test_constants_keep_their_memory_order():
    # a matrix and its transpose (one buffer), and a permuted 3-d constant
    m, t = rng.normal(size=(6, 5)), rng.normal(size=(2, 3, 4)).transpose(2, 0, 1)
    a, b, v, x = pt.constant(m), pt.constant(m.T), pt.vector("v"), pt.matrix("x")
    c = pt.constant(t)
    # (`a` and `b` outputs too, so that they are constants of the program, not only of
    # the units reading them)
    outs = [a @ v[:5], b @ v, b * x, b[1:, ::2] * x[0, 0], c * x[0, 0], a, b]
    f = compare([v, x], outs, [rng.normal(size=6), rng.normal(size=(5, 6))])
    dump = f.maker.linker.program.dump(inner=False)
    layouts = dict(re.findall(r"(\[\d+, \d+\]) +constant +(.+?)$", dump, re.M))
    # the transpose keeps the matrix's memory order: both are the same bytes, which
    # the link table keeps once
    assert layouts == {"[6, 5]": "C", "[5, 6]": "F"}


@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize("op", [pt.cumsum, pt.cumprod])
def test_cumop(op, axis):
    x = pt.matrix("x")
    compare([x], op(x, axis=axis), [rng.random((4, 5)) + 0.5])
    # the reference returns int64 here although the output type is int32: compare values
    xi = pt.matrix("xi", dtype="int32")
    compare(
        [xi],
        op(xi, axis=axis),
        [rng.integers(-3, 4, (4, 5)).astype("int32")],
        check_dtype=False,
    )


@pytest.mark.parametrize("offset", [0, 1, -2, 7])
def test_extract_diag(offset):
    x = pt.tensor3("x")
    compare(
        [x],
        pt.diagonal(x, offset=offset, axis1=0, axis2=2) * 1.0,
        [rng.random((4, 3, 5))],
    )
    m = pt.matrix("m")
    compare([m], pt.diag(m) + 0.0, [rng.random((4, 6))])


@pytest.mark.parametrize("dtype", ["float64", "float32", "int64"])
def test_sort(dtype):
    x = pt.matrix("x", dtype=dtype)
    v = (rng.random((5, 6)) * 10).astype(dtype)
    if dtype != "int64":
        v[1, 2] = np.nan
    compare([x], [pt.sort(x, axis=0), pt.sort(x, axis=1), pt.sort(x.T, axis=-1)], [v])


@pytest.mark.parametrize("lower", [True, False])
def test_cholesky_and_solve_triangular(lower):
    a = pt.matrix("a")
    b = pt.matrix("b")
    bv = pt.vector("bv")
    m = rng.random((5, 5))
    spd = m @ m.T + 5 * np.eye(5)
    L = cholesky(a, lower=lower)
    outs = [
        L,
        solve_triangular(L, b, lower=lower),
        solve_triangular(L, bv, lower=lower, unit_diagonal=True),
    ]
    compare([a, b, bv], outs, [spd, rng.random((5, 3)), rng.random(5)], rtol=1e-8)
    f = pytensor.function([a], cholesky(a, lower=lower), mode=NO_FALLBACK)
    assert np.isnan(f(-np.eye(3))).all()


@pytest.mark.parametrize("dtype", ["float64", "float32", "int64", "uint8", "bool"])
def test_argmax(dtype):
    x = pt.tensor3("x", dtype=dtype)
    outs = [
        pt.argmax(x),
        pt.argmax(x, axis=-1),
        pt.argmax(x, axis=(0, 2)),
        pt.argmax(x[:, ::-2], axis=1),
        pt.argmax(x.transpose(2, 0, 1), axis=(1, 2)),
    ]
    v = (rng.normal(size=(3, 5, 4)) * 3).astype(dtype)
    if dtype.startswith("float"):
        v[1, 2, 0] = v[2, 4, 3] = np.nan  # the first NaN wins
    compare([x], outs, [v])
    m = pt.matrix("m")
    f = pytensor.function([m], pt.argmax(m, axis=0), mode=NO_FALLBACK)
    assert f(np.zeros((3, 0))).shape == (0,)
    with pytest.raises(Exception, match="argmax of an empty sequence"):
        f(np.zeros((0, 3)))


@pytest.mark.parametrize("dtype", ["float64", "int8", "uint8", "bool"])
def test_nonzero(dtype):
    x = pt.tensor3("x", dtype=dtype)
    outs = [
        *pt.nonzero(x),
        *pt.nonzero(x[:, ::-2].transpose(2, 0, 1)),
        pt.flatnonzero(x[0]),
    ]
    v = (
        rng.integers(-1, 2, size=(3, 5, 4)) * rng.integers(1, 4, size=(3, 5, 4))
    ).astype(dtype)
    if dtype == "float64":
        v[0, 0, 0], v[1, 1, 1] = np.nan, -0.0  # non-zero, zero
    compare([x], outs, [v])
    f = pytensor.function([x], pt.nonzero(x), mode=NO_FALLBACK)
    assert [i.shape for i in f(np.zeros((2, 0, 3), dtype=dtype))] == [(0,)] * 3


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_linalg(dtype):
    """The faer kernels against scipy/numpy; eigenvectors and singular vectors (unique
    up to sign) by reconstruction."""
    a, s = pt.matrix("a", dtype=dtype), pt.matrix("s", dtype=dtype)
    b = pt.vector("b", dtype=dtype)
    m = rng.normal(size=(5, 5))
    av, sv = (
        rng.normal(size=(5, 5)).astype(dtype),
        (m @ m.T + 5 * np.eye(5)).astype(dtype),
    )
    bv = rng.normal(size=5).astype(dtype)
    outs = [
        solve(a, b),
        solve(s, a, assume_a="sym", lower=True),
        solve(pt.triu(s), a, assume_a="sym"),
        solve(s, b, assume_a="pos"),
        cho_solve((cholesky(s, lower=False), False), a),
        inv(a),
        det(a),
        *slogdet(a),
        *lu(a),
        *lu(a, p_indices=True),
        *lu(a, permute_l=True),
        *lu_factor(a),
        lu_solve(lu_factor(a), b),
        eigvalsh(s, None),
        eigh(s)[0],
        svd(a, compute_uv=False),
        svd(a[:3], compute_uv=False),
        pinv(a[:3]),
        pinv(s, hermitian=True),
        qr(a[:, :3], mode="r"),
        *qr(a[:, :3]),
        *qr(a[:3], mode="economic"),
    ]
    tol = 1e-8 if dtype == "float64" else 1e-3
    compare([a, s, b], outs, [av, sv, bv], rtol=tol, atol=tol)

    f = pytensor.function([a, s], [*svd(a[:, :3]), *eigh(s)], mode=NO_FALLBACK)
    u, sing, vt, w, v = f(av, sv)
    np.testing.assert_allclose(u[:, :3] * sing @ vt, av[:, :3], atol=tol)
    np.testing.assert_allclose(u.T @ u, np.eye(5), atol=tol)
    np.testing.assert_allclose(v * w @ v.T, sv, atol=10 * tol)

    singular = np.array([[1, 2], [2, 4]], dtype=dtype)
    f = pytensor.function([a], [solve(a, a[0]), det(a), *slogdet(a)], mode=NO_FALLBACK)
    x, d, sign, logdet = f(singular)
    assert np.isnan(x).all() and d == 0 and sign == 0 and logdet == -np.inf
    # in a batch: recoverable, and the error says which matrix of the batch
    batch = pt.tensor3("batch", dtype=dtype)
    g = pytensor.function([batch], inv(batch), mode=NO_FALLBACK)
    with pytest.raises(np.linalg.LinAlgError, match="singular matrix") as e:
        g(np.stack([np.eye(2, dtype=dtype), singular]))
    info = e.value.llvm_error
    assert info.recoverable and info.path[-1][1] == 1


def _layouts(v):
    """`v` C-contiguous, column-major, with a step on every axis, and backwards on
    every axis (a negative stride, as `v[::-1]` makes) in C and column-major order."""
    spread = np.repeat(v, 2, axis=-1)[..., ::2]
    backwards = [np.flip(np.flip(v).copy(order=order)) for order in "CF"]
    return [v, np.asfortranarray(v), spread, *backwards]


@pytest.mark.parametrize("generic", [False, True], ids=["host", "generic"])
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_dot(dtype, generic):
    """Products of matrices and vectors with lengths only known at run time, so that
    the kernel follows from the strides at run time (row- and column-major vector
    kernels, dot products along k, each also on operands that are backwards, the scalar
    loop for steps) and the lengths (faer from 46 on), with lengths that don't fill the
    tiles. The tiles are sized for the
    target's registers: the host's, and a generic CPU's (128-bit vectors)."""
    x, y = pt.matrix("x", dtype=dtype), pt.matrix("y", dtype=dtype)
    u = pt.vector("u", dtype=dtype)
    mode = NO_FALLBACK
    if generic:
        target = pytensor_llvm.ir.Target(cpu="generic", features="")
        mode = mode.clone(link_kwargs={"target": target})
    f = pytensor.function(
        [x, y, u],
        [pt.dot(x, y), pt.dot(x, u), pt.dot(u, y), pt.dot(u, u)],
        mode=mode,
    )
    tol = 1e-10 if dtype == "float64" else 1e-4
    for m, k, n in [(13, 11, 9), (3, 0, 2), (1, 5, 1), (50, 50, 50)]:
        xv, yv, uv = (
            rng.normal(size=shape).astype(dtype) for shape in [(m, k), (k, n), k]
        )
        want = [xv @ yv, xv @ uv, uv @ yv, uv @ uv]
        for xl, yl, ul in itertools.product(_layouts(xv), _layouts(yv), _layouts(uv)):
            for got, w in zip(f(xl, yl, ul), want, strict=True):
                np.testing.assert_allclose(got, w, rtol=tol, atol=tol * k)
    with pytest.raises(ValueError, match="not aligned"):
        f(xv, yv[1:], uv)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_dot_static_lengths(dtype):
    """Static lengths: the kernel (or faer) is chosen when generating the code, and the
    tiles have static remainders."""
    shapes = [(13, 7, 5), (2, 2, 2), (9, 1, 30), (1, 30, 9), (64, 64, 64)]
    xs = [pt.tensor(dtype=dtype, shape=(m, k)) for m, k, _ in shapes]
    ys = [pt.tensor(dtype=dtype, shape=(k, n)) for _, k, n in shapes]
    values = [rng.normal(size=(m, k)).astype(dtype) for m, k, _ in shapes]
    values += [
        np.asfortranarray(rng.normal(size=(k, n)).astype(dtype)) for _, k, n in shapes
    ]
    tol = 1e-10 if dtype == "float64" else 1e-4
    outs = [pt.dot(x, y) for x, y in zip(xs, ys, strict=True)]
    compare([*xs, *ys], outs, values, rtol=tol, atol=tol)


def test_dot_of_other_dtypes():
    """Operands of other dtypes than the float result: generated code converts them as
    it loads them, faer gets converted copies. In every layout, with lengths only known
    at run time, and static ones: a row times an int32 matrix of weights, and the
    transposed weights, column-major, times a vector."""
    x, w = pt.matrix("x"), pt.matrix("w", dtype="int32")
    u, s = pt.vector("u", dtype="float32"), pt.vector("s", dtype="uint8")
    m = pt.matrix("m", dtype="bool")
    r, ws = (
        pt.tensor("r", shape=(1, 19)),
        pt.tensor("ws", dtype="int32", shape=(19, 13)),
    )
    outs = [pt.dot(x, w), pt.dot(w, u), pt.dot(x, s), pt.dot(u, m)]
    f = pytensor.function(
        [x, w, u, s, m, r, ws],
        [*outs, pt.dot(r, ws), pt.dot(ws.T, r[0])],
        mode=NO_FALLBACK,
    )
    assert [o.dtype for o in outs] == ["float64", "float64", "float64", "float32"]
    rv, wsv = (
        rng.normal(size=(1, 19)),
        rng.integers(-3, 4, size=(19, 13), dtype="int32"),
    )
    for i, j, k in [(13, 11, 9), (3, 0, 2), (50, 50, 50)]:
        xv, uv = rng.normal(size=(i, j)), rng.normal(size=k).astype("float32")
        wv = rng.integers(-3, 4, size=(j, k), dtype="int32")
        sv, mv = rng.integers(0, 256, size=j, dtype="uint8"), rng.random((k, i)) < 0.5
        for xl in _layouts(xv):
            for wl in _layouts(wv):
                got = f(xl, wl, uv, sv, mv, rv, wsv)
                want = [xv @ wv, wv @ uv, xv @ sv, uv @ mv, rv @ wsv, wsv.T @ rv[0]]
                for g, w_ in zip(got, want, strict=True):
                    tol = 1e-4 if g.dtype == "float32" else 1e-10
                    np.testing.assert_allclose(g, w_, rtol=tol, atol=tol * (j + 1))


def test_batched_dot():
    """matmul of stacks of small matrices: BatchedDot (and Blockwise for a broadcast
    batch) loops over generated products, with static and dynamic lengths."""
    x, y = pt.tensor3("x"), pt.tensor3("y")
    xs, ys = pt.tensor("xs", shape=(5, 3, 4)), pt.tensor("ys", shape=(1, 4, 6))
    xv, yv = rng.normal(size=(5, 3, 4)), rng.normal(size=(5, 4, 6))
    compare(
        [x, y, xs, ys],
        [pt.matmul(x, y), pt.matmul(xs, ys)],
        [xv, yv, xv, yv[:1]],
    )


def test_blockwise():
    """Batch loops around a generated core, a Rust kernel and a core returning a view
    whose length the signature doesn't give (its core shape does); broadcast batch
    axes, strided inputs, a constant core, a core whose make_node adds a node (Assert's
    ScalarFromTensor) and empty batches."""
    cum = Blockwise(CumOp(axis=0, mode="add"), signature="(n)->(n)")
    diag = Blockwise(ExtractDiag(), signature="(m,n)->(k)")
    solve = Blockwise(
        SolveTriangular(lower=True, b_ndim=2), signature="(m,m),(m,n)->(m,n)"
    )
    check = Blockwise(Assert("not ok"), signature="(n),()->(n)")
    x = pt.tensor3("x")
    a = pt.tensor("a", shape=(None, 1, None, None))
    b = pt.tensor("b", shape=(1, None, None, None))
    ok = pt.vector("ok", dtype="bool")
    av = np.tril(rng.random((2, 1, 4, 4))) + 4 * np.eye(4)
    outs = [
        cum(x),
        cum(x[:, ::-1, ::2]),
        diag(x),
        diag(x[::2].transpose(0, 2, 1)),
        solve(a, b),
        solve(a[::-1], b[..., ::2]),
        solve(pt.constant(av[:1, 0]), x),
        check(x[0], ok),
    ]
    xv = rng.random((4, 4, 5))
    values = [xv, av, rng.random((1, 3, 4, 6)), np.ones(4, dtype=bool)]
    f = compare([x, a, b, ok], outs, values, rtol=1e-8)
    assert f.maker.linker.stats.numba == []
    with pytest.raises(Exception, match="batch axes of the inputs"):
        f(xv, av, values[2], np.ones(3, dtype=bool))
    with pytest.raises(Exception, match="not ok"):
        f(*values[:3], np.array([1, 1, 0, 1], dtype=bool))
    empty = pytensor.function([x], [cum(x), diag(x)], mode=NO_FALLBACK)
    shapes = [r.shape for r in empty(np.zeros((0, 4, 5)))]
    assert shapes == [(0, 4, 5), (0, 4)]

    # in a compiled unit, with static shapes and checked layouts
    s = pt.tensor("s", shape=(3, 4, 5), dtype="float32")
    i, j = s.type(), x.type()
    unit = OpFromGraph([i, j], [cum(i), diag(j) * 2])
    checked = NO_FALLBACK.clone(
        link_kwargs={"input_layout": "c", "check_layouts": True}
    )
    values = [rng.random((3, 4, 5)).astype("float32"), xv]
    compare([s, x], unit(s, x), values, checked, rtol=1e-6)


class _NoInferShape(ExtractDiag):
    """ExtractDiag without `infer_shape`: the core shape of a Blockwise of it can't be
    computed by the graph."""

    def infer_shape(self, *args, **kwargs):
        raise NotImplementedError()


def test_blockwise_without_core_shapes_runs_in_numba():
    x = pt.tensor3("x")
    out = Blockwise(_NoInferShape(), signature="(m,n)->(k)")(x) * 2
    with pytest.warns(UserWarning, match="object mode"):
        f = pytensor.function([x], out, mode=LLVM)
    assert f.maker.linker.stats.numba == [str(out.owner.inputs[0].owner.op)]
    xv = rng.random((3, 4, 5))
    np.testing.assert_allclose(f(xv), 2 * np.diagonal(xv, axis1=1, axis2=2))
    with pytest.raises(NotImplementedError, match="numba fallback is off"):
        pytensor.function([x], out, mode=NO_FALLBACK)


def test_fused_elemwise_patterns():
    x = pt.vector("x")
    y = pt.vector("y")
    idx = pt.lvector("idx")
    m = pt.matrix("m")
    outs = [
        (pt.exp(x) * y[: x.shape[0]]).sum(),
        pt.exp(x[idx]).sum(),
        pt.inc_subtensor(x[idx], pt.exp(y[: idx.shape[0]])),
        (pt.exp(m) * y[: m.shape[1]]).sum(axis=1),
        (pt.log1p(m) * y[: m.shape[1]]).sum(axis=0),
    ]
    f = compare(
        [x, y, idx, m],
        outs,
        [rng.random(10), rng.random(30), rng.integers(0, 10, 30), rng.random((5, 7))],
    )
    assert any(s.startswith("FusedElemwise") for s in steps(f))


def test_sigmoid_and_softplus_share_exp():
    """Fused, sigmoid(x), softplus(x) and softplus(-x) compute one exp(-|x|), and one
    log1p of it."""
    x = pt.vector("x")
    f = compare(
        [x],
        pt.sigmoid(x) * pt.softplus(x) + pt.softplus(-x),
        [np.linspace(-50, 50, 101)],
    )
    text = f.maker.linker.ir(optimized=True)
    n_exp = len(re.findall(r"call [^@\n]*@(?:_ZGV\w+_)?exp\(", text))
    n_log1p = len(re.findall(r"call [^@\n]*@(?:_ZGV\w+_)?log1p\(", text))
    assert n_exp == n_log1p > 0


def test_fused_elemwise_in_memory_order():
    # transposes of C inputs: the loop nest follows their order, with reductions and
    # increments along the innermost axis in memory (axis 0) carried in registers
    m = pt.matrix("m", shape=(5, 7))
    n = pt.matrix("n", shape=(5, 700))
    idx = pt.lvector("idx")
    a, c = m.T, n.T
    rows = c[: idx.shape[0]]
    outs = [
        (pt.exp(a) * c[:7]).sum(axis=0),
        (pt.exp(a) * c[:7]).sum(axis=1),
        (pt.exp(a[idx]) * rows).sum(axis=1),
        pt.inc_subtensor(a[idx], pt.exp(rows)),
    ]
    mode = NO_FALLBACK.clone(link_kwargs={"input_layout": "c", "check_layouts": True})
    # Long enough for several chunks of increments (fused.CHUNK).
    values = [
        rng.random((5, 7)),
        rng.random((5, 700)),
        np.sort(rng.integers(-7, 7, 600)),
    ]
    f = compare([m, n, idx], outs, values, mode)
    # The reductions run in one loop, the indexed read and increment in another.
    assert sum(s.count("FusedElemwise") for s in steps(f)) == 2


def test_fused_elemwise_indexed_increments():
    x = pt.vector("x", shape=(5,))
    y = pt.vector("y")
    idx = pt.lvector("idx")
    # runs, revisits and negative indices; increments of one element in order
    const_idx = np.array([0, 0, 3, 3, 3, -1, 0, 1, 1, -5])

    def outs(i):
        v = pt.exp(y[: i.shape[0]])
        return [pt.inc_subtensor(x[i], v), pt.inc_subtensor(x[i], v * y[0])]

    f = compare(
        [x, y, idx],
        [*outs(idx), *outs(pt.as_tensor(const_idx))],
        [rng.random(5), rng.random(10), np.array([4, 4, 2, 0, 0, 0, 4, -2, 3, 3])],
    )
    # It runs in a unit with the scalar it reads, y[0].
    assert any("FusedElemwise" in s for s in steps(f))
    # several chunks (fused.CHUNK), the last one partial, with runs across their ends
    n = 600
    long_values = [rng.random(5), rng.random(n), np.sort(rng.integers(-5, 5, n))]
    compare([x, y, idx], outs(idx), long_values)

    # a constant index is bounds-checked when the code is generated
    def ir(f):
        return "".join(m.optimized_ir() for m in f.maker.linker.stats.modules)

    f = pytensor.function([x, y], outs(pt.as_tensor(const_idx)), mode=LLVM)
    assert "index out of bounds (write)" not in ir(f)
    f = pytensor.function([x, y], outs(pt.as_tensor(const_idx + 5)), mode=LLVM)
    with pytest.raises(
        IndexError, match=r"(?s)index out of bounds.*happened in .*FusedElemwise\{"
    ):
        f(rng.random(5), rng.random(10))


def test_fused_elemwise_indexed_writes():
    # Sets, and writes into targets with more axes than the loop. The rewrite moves
    # the extra leading axes to the end, and the value is broadcast over them.
    x = pt.vector("x")
    m = pt.matrix("m")
    t = pt.tensor3("t")
    y = pt.vector("y")
    idx = pt.lvector("idx")
    # Each write has a value of its own: a value written several times is not fused.
    # The writes end up in one loop.
    outs = [
        pt.set_subtensor(x[idx], pt.exp(y)),
        pt.inc_subtensor(m[:, idx], pt.sin(y)),
        pt.set_subtensor(m[:, idx], pt.cos(y)),
        pt.inc_subtensor(t[:, :, idx], pt.log1p(y)),
    ]
    values = [
        rng.random(10),
        rng.random((3, 10)),
        rng.random((2, 3, 10)),
        rng.random(5),
        np.array([0, 3, 3, -1, 9]),
    ]
    f = compare([x, m, t, y, idx], outs, values)
    assert any("FusedElemwise" in s for s in steps(f))


def test_fused_elemwise_index_groups_and_dtypes():
    # Several index arrays per read or write, index arrays with several axes,
    # reductions and writes into another dtype: all generated as one loop.
    from pytensor.link.llvm.dispatch.fused import fused_supported
    from pytensor.tensor.rewriting.fused_elemwise import FusedElemwise

    x = pt.vector("x")
    y = pt.vector("y")
    m = pt.matrix("m")
    t = pt.tensor3("t")
    i, j = pt.lvector("i"), pt.lvector("j")
    k = pt.lmatrix("k")
    f32 = pt.fvector("f32")
    b8 = pt.bvector("b8")
    outs = [
        pt.exp(m[i, j]) * 2,
        pt.exp(t[i, j]) + 1,
        pt.exp(x[k]) + 1,
        pt.exp(m[k]) + 1,
        # two reads of one array, which the inner graph takes as one input
        pt.exp(m[i, 0]) * m[i, 1],
        (x > 0).sum(),
        (b8 * b8).sum(),
        pt.exp(f32).sum(dtype="float64"),
        pt.inc_subtensor(x[i], pt.exp(f32)),
        pt.set_subtensor(x[i], pt.exp(f32)),
        pt.inc_subtensor(m[i, j], pt.exp(y)),
        pt.set_subtensor(m[i, j], pt.exp(y)),
        pt.inc_subtensor(x[k], pt.exp(m[:3, :2])),
    ]
    values = [
        rng.random(5),
        rng.random(4),
        rng.random((5, 5)),
        rng.random((5, 5, 3)),
        np.array([0, 2, -1, 2]),
        np.array([1, 1, 3, 1]),  # (2, 1) twice
        np.array([[0, 1], [4, -2], [3, 3]]),
        rng.random(4).astype("float32"),
        rng.integers(-5, 5, 5).astype("int8"),
    ]
    inputs = [x, y, m, t, i, j, k, f32, b8]

    def all_nodes(fgraph):
        for node in fgraph.apply_nodes:
            yield node
            if getattr(node.op, "name", None) == "unit":
                yield from all_nodes(node.op.fgraph)

    for out in outs:
        f = compare(inputs, out, values, rtol=1e-6)
        nodes = [
            n for n in all_nodes(f.maker.fgraph) if isinstance(n.op, FusedElemwise)
        ]
        assert nodes and all(fused_supported(n.op, n) for n in nodes)


def test_fused_elemwise_with_scalar_io_is_not_fused():
    # Only the numba-only scalarize rewrite gives a FusedElemwise scalar inputs or
    # outputs. Such a node isn't generated, and it still runs as one node (a kernel),
    # never as its inner graph.
    from pytensor.link.llvm.dispatch.fused import fused_supported
    from pytensor.tensor.rewriting.fused_elemwise import FusedElemwise

    x = pt.vector("x")
    f = pytensor.function([x], pt.exp(x).sum(), mode=LLVM)
    (node,) = [n for n in f.maker.fgraph.apply_nodes if isinstance(n.op, FusedElemwise)]
    assert fused_supported(node.op, node)
    op = node.op.with_scalar_io(set(), {0})
    scalar_node = op.make_node(*node.inputs)
    assert not fused_supported(op, scalar_node)


def test_scan_sit_sot_mit_sot_nit_sot():
    x0 = pt.dscalar("x0")
    seq = pt.vector("seq")

    def step(s, xm2, xm1):
        nxt = 0.5 * xm1 + 0.25 * xm2 + s
        return nxt, nxt**2

    init = pt.stack([x0, x0 + 1])
    (traj, sq) = pytensor.scan(
        step,
        sequences=[seq],
        outputs_info=[{"initial": init, "taps": [-2, -1]}, None],
        return_updates=False,
    )
    acc = pytensor.scan(
        lambda a, b: a + b, sequences=[seq], outputs_info=[x0], return_updates=False
    )
    compare([x0, seq], [traj, sq, acc], [0.3, rng.random(12)], rtol=1e-9)


def test_scan_gradient_and_while():
    x = pt.vector("x")
    w = pt.dscalar("w")
    ys = pytensor.scan(
        lambda xi, acc: acc * w + xi,
        sequences=[x],
        outputs_info=[pt.zeros(())],
        return_updates=False,
    )
    cost = ys[-1] ** 2
    compare([x, w], [cost, pytensor.grad(cost, w)], [rng.random(6), 0.7], rtol=1e-8)

    from pytensor.scan.utils import until

    def stop_at(prev):
        nxt = prev * 2
        return nxt, until(nxt > 50)

    out = pytensor.scan(stop_at, outputs_info=[w], n_steps=20, return_updates=False)
    compare([w], out, [1.5])


# ------------------------------------------------------------------ ScalarLoop


def test_scalar_loop_for():
    from pytensor.scalar import ScalarLoop, float64
    from pytensor.tensor.elemwise import Elemwise

    x0, c = float64("x0"), float64("c")
    op = ScalarLoop(init=[x0], update=[x0 * c + 1.0], constant=[c])
    n, x, cc = pt.lscalar("n"), pt.dvector("x"), pt.dscalar("c")
    f = pytensor.function([n, x, cc], Elemwise(op)(n, x, cc), mode=NO_FALLBACK)
    assert f.maker.linker.stats.n_numba == 0
    for steps in (0, 1, 7):
        expected = np.arange(4.0)
        for _ in range(steps):
            expected = expected * 0.5 + 1.0
        np.testing.assert_allclose(f(steps, np.arange(4.0), 0.5), expected)


def test_scalar_loop_while():
    from pytensor.scalar import ScalarLoop, float64, int64
    from pytensor.tensor.elemwise import Elemwise

    y0, i0 = float64("y0"), int64("i0")
    op = ScalarLoop(init=[y0, i0], update=[y0 * 2, i0 + 1], until=(y0 * 2) > 100.0)
    n, y = pt.iscalar("n"), pt.dvector("y")
    outs = Elemwise(op)(n, y, pt.zeros_like(y, dtype="int64"))
    f = pytensor.function([n, y], outs, mode=NO_FALLBACK)
    ref = pytensor.function([n, y], outs, mode="FAST_COMPILE")
    for steps in (0, 3, 50):
        args = (steps, np.array([1.0, 30.0, 200.0]))
        for r, e in zip(f(*args), ref(*args), strict=True):
            np.testing.assert_array_equal(r, e)


def test_betainc_grad_uses_scalar_loop():
    a, b, z = pt.dvectors("a", "b", "z")
    g = pt.grad(pt.betainc(a, b, z).sum(), [a, b])
    f = pytensor.function([a, b, z], g, mode=NO_FALLBACK)
    ref = pytensor.function([a, b, z], g)
    args = (
        np.array([0.5, 2.0, 5.0]),
        np.array([1.5, 3.0, 0.7]),
        np.array([0.2, 0.6, 0.9]),
    )
    for r, e in zip(f(*args), ref(*args), strict=True):
        np.testing.assert_allclose(r, e, rtol=1e-10)


@pytest.mark.parametrize(
    "dtype", ["int8", "int16", "int32", "int64", "uint8", "uint16", "uint64"]
)
def test_integer_pow(dtype):
    x, e = pt.vector(dtype=dtype), pt.vector(dtype=dtype)
    f = pytensor.function([x, e], x**e, mode=NO_FALLBACK)
    xs = np.array([0, 1, 2, 3, 5, 7, 2, 3], dtype=dtype)
    es = np.array([0, 5, 3, 0, 2, 1, 7, 4], dtype=dtype)
    r = f(xs, es)
    assert r.dtype == (xs**es).dtype
    np.testing.assert_array_equal(r, xs**es)


@pytest.mark.parametrize("unit", [False, True])
def test_dimshuffle_checks_dropped_axes(unit):
    # an axis the type doesn't know has length 1 is checked when it is dropped (kernel and generated code)
    x = pt.matrix("x")
    out = x.dimshuffle(1)
    if unit:
        out = OpFromGraph([x], [out * 2])(x)
    f = compare([x], out, [rng.random((1, 3))])
    with pytest.raises(ValueError, match="cannot drop axis 0"):
        f(np.ones((2, 3)))


def test_specify_shape_of_length_one():
    # the output's type knows a length (1: always packed) its input's doesn't
    x = pt.vector("x")
    f = compare([x], pt.specify_shape(x, 1) * 2, [rng.random(1)])
    with pytest.raises(AssertionError, match="wrong length"):
        f(np.ones(2))


def test_fused_max_of_nothing_fails_like_numpy():
    x = pt.matrix("x")
    for axis, fails in [(0, True), (1, False), (None, True)]:
        f = pytensor.function([x], pt.max(pt.exp(x), axis=axis), mode="LLVM")
        assert any(s.startswith("FusedElemwise") for s in steps(f))
        if fails:
            with pytest.raises(ValueError, match="zero-size array"):
                f(np.zeros((0, 3)))
        else:
            assert f(np.zeros((0, 3))).shape == (0,)
