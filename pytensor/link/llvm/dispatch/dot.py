"""Dot and BatchedDot: products of matrices and vectors as generated code, faer for
large products of matrices.

Small products are dominated by what is around them: a call into faer costs more than
a whole 8x8 product, and faer's packing only pays off once every length is large. So
products are generated where they are, inlined into a Blockwise loop or a unit, and only
large ones call faer (the Rust Dot kernel). Which is large is `faer_is_better`; where the
lengths are only known at run time, the code has both and branches. Products with a
vector are always generated.

The operands may have other dtypes than the float result (an integer matrix of weights,
say): the generated code converts their elements as it loads them, and faer gets
converted copies.

The generated code keeps a tile of the result in SIMD registers (sized for the target:
`ir.Target.simd` of the module's target) while it runs over the shared axis, which is what makes products run
near the core's peak instead of at a fifth of it. Which kernel applies depends on which
axes have adjacent elements (a unit stride):

* `_sums_of_columns`, for a column-major matrix times a vector (A's rows and C's
  adjacent): C is the sum of A's columns times B's elements, a few columns at a time
  over all rows; also a row times a row-major matrix, on the transposed product;
* `_columns`, the result's columns in vectors: A's rows are adjacent (a unit stride
  along its first axis: column-major). B's elements are broadcast, and the tile is
  stored as vectors where C's rows are adjacent too, else element by element.
* the same on the transposed product, Cᵀ = Bᵀ Aᵀ, where B's columns are adjacent
  (row-major: the usual case for C-contiguous arrays);
* `_dots`, dot products in vectors along the shared axis: A's columns and B's rows
  are adjacent (a row-major matrix times a vector);
* `_scalar`, a plain loop over the elements, for any strides.

Strides the layouts don't fix are checked at run time, and the code branches to the
first kernel that applies. The result's layout (`dot_layout`) follows the inputs so
that one of the vector kernels applies, and the Rust kernel writes the same one.

For example, `pt.matmul(x, y)` of float64 arrays of shapes (1000, 4, 4) is a BatchedDot,
which runs a loop whose body is the transposed `_columns` kernel for a 4x4 tile, with
no call.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial

import numpy as np

import pytensor.scalar as ps
from pytensor.link.llvm.codegen.array import Array, advance
from pytensor.link.llvm.codegen.call import Kernel, call_kernel
from pytensor.link.llvm.codegen.context import Codegen
from pytensor.link.llvm.codegen.destination import ProvidedDestination
from pytensor.link.llvm.codegen.num import Num, load, store
from pytensor.link.llvm.codegen.types import ir, memory_type, value_bits, value_type
from pytensor.link.llvm.layout import PACKED, Layout
from pytensor.link.llvm.registry import (
    llvm_emit,
    llvm_layout,
    llvm_supports,
    supported_types,
)
from pytensor.scalar.basic import ScalarType
from pytensor.tensor.blas.batched import BatchedDot
from pytensor.tensor.math import Dot


#: faer computes products whose lengths are all at least this...
FAER_MIN_LENGTH = 46
#: ...or that take at least this many multiply-adds; generated code the others.
FAER_MIN_WORK = 64**3


def faer_is_better(m: int, n: int, k: int) -> bool:
    """Is faer faster than generated code for an (m, k) by (k, n) product?

    Generated code wins while some length is small: faer's call and its packing of the
    operands cost more than they save. Measured single-threaded with float64 against a
    register-blocked kernel like `_columns` (and libxsmm, which it matches): faer was
    2-10x slower up to 16x16x16, about 2x slower on skinny shapes like 1024x4x4 and
    256x256x4, as fast at 64x64x64 and faster from 128x128x128 on. The crossover is
    where the operands stop fitting in L1 and L2, which is why it carries over to other
    cores roughly.

    A product with a vector (m or n is 1) reads every element of the matrix once, so
    it runs at the speed of memory, which generated code reaches and faer doesn't: for
    a (2000, 200) matrix, 47 us generated against 66 us by faer (OpenBLAS: 46 us)."""
    if min(m, n) == 1:
        return False
    return min(m, n, k) >= FAER_MIN_LENGTH or m * n * k >= FAER_MIN_WORK


def _faer_condition(b: ir.Builder, m: ir.Value, n: ir.Value, k: ir.Value) -> ir.Value:
    """`faer_is_better` as an i1: a constant for static lengths."""
    lengths = (m.const_int, n.const_int, k.const_int)
    if None not in lengths:
        return b.const_bool(faer_is_better(*lengths))  # type: ignore[arg-type]
    if 1 in lengths[:2]:
        return b.const_bool(False)
    shortest = b.smin(b.smin(m, n), k)
    # The product of three lengths may not fit in an i64, so it is computed in floats.
    work = b.fmul(b.fmul(b.sitofp(m, ir.f64), b.sitofp(n, ir.f64)), b.sitofp(k, ir.f64))
    large = b.or_(
        b.sge(shortest, FAER_MIN_LENGTH),
        b.fcmp(ir.FCmp.OGE, work, float(FAER_MIN_WORK)),
    )
    return b.and_(b.sgt(b.smin(m, n), 1), large)


def faer_decision(node) -> bool | None:
    """Does faer compute `node`, a Dot? None if that depends on lengths only known at
    run time."""
    a, b = (var.type.shape for var in node.inputs)
    m = a[0] if len(a) == 2 else 1
    n = b[1] if len(b) == 2 else 1
    k = a[-1] if a[-1] is not None else b[0]
    if m is None or n is None or k is None:
        return None
    return faer_is_better(m, n, k)


# ------------------------------------------------------------------ layouts


def _unit(layout: Layout | None, axis: int, shape, itemsize: int) -> bool:
    """Are the elements along `axis` adjacent, for every array with `layout`?"""
    if shape[axis] == 1:
        return True
    return (
        layout is not None and layout.static_stride(axis, shape, itemsize) == itemsize
    )


def _column_major(node, in_layouts: Sequence[Layout | None]) -> bool:
    """Is the product of the matrices of `node` (the last two axes of its inputs)
    column-major? Where A's rows are adjacent, so that `_columns` writes vectors, and
    B's columns aren't: then the transposed `_columns` writes vectors into a row-major
    result."""
    a, b = node.inputs
    la, lb = in_layouts
    axis = a.type.ndim - 2
    return not _unit(lb, axis + 1, b.type.shape, b.type.numpy_dtype.itemsize) and _unit(
        la, axis, a.type.shape, a.type.numpy_dtype.itemsize
    )


def dot_layout(node, in_layouts: Sequence[Layout | None]) -> Layout:
    """The layout of the product of the two matrices of `node`: column-major where
    `_column_major`, else row-major. Vectors and scalars are packed."""
    out = node.outputs[0].type
    if out.ndim < 2:
        return Layout.c(out.ndim)
    if _column_major(node, in_layouts):
        return Layout.make(out.shape, (1, 0), (PACKED, PACKED))
    return Layout.c(2)


@llvm_layout.register(Dot)
def _(op, node, input_layouts, ctx) -> list[Layout | None]:
    return [dot_layout(node, input_layouts)]


@llvm_layout.register(BatchedDot)
def _(op, node, input_layouts, ctx) -> list[Layout | None]:
    """Products after one another, each as `dot_layout` would make it."""
    shape = node.outputs[0].type.shape
    order = (0, 2, 1) if _column_major(node, input_layouts) else (0, 1, 2)
    return [Layout.make(shape, order, (PACKED,) * 3)]


#: The dtypes of operands of a product: the generated code converts them to the
#: result's dtype as it loads them.
_OPERAND_DTYPES = frozenset(
    ["float64", "float32", "bool"]
    + [f"{kind}{bits}" for kind in ("int", "uint") for bits in (8, 16, 32, 64)]
)


def _float_product(node, ndims: Sequence[int]) -> bool:
    """Are the inputs of `node` of these numbers of axes, real numbers, and is the
    result float64 or float32?"""
    a, b = node.inputs
    return (
        supported_types(node)
        and a.type.ndim in ndims
        and b.type.ndim in ndims
        and node.outputs[0].type.dtype in ("float64", "float32")
        and a.type.dtype in _OPERAND_DTYPES
        and b.type.dtype in _OPERAND_DTYPES
    )


@llvm_supports.register(Dot)
def _(op, node) -> bool:
    return _float_product(node, (1, 2))


@llvm_supports.register(BatchedDot)
def _(op, node) -> bool:
    return _float_product(node, (3,))


# ------------------------------------------------------------------ the emitter


@dataclass(frozen=True)
class _Matrix:
    """A matrix in generated code: its data, and the lengths and byte strides of its
    two axes. A vector is a matrix with a row or a column (of stride 0).

    Where a stride is the constant minus the itemsize, the elements along that axis are
    adjacent backwards: `load` and `store` read and write vectors along it with one
    access and a reversing shuffle. For example the rows of `x[::-1]` for a
    column-major `x`, as reverse-mode gradients make them."""

    scalar_type: ScalarType
    data: ir.Value
    lengths: tuple[ir.Value, ir.Value]
    strides: tuple[ir.Value, ir.Value]

    @property
    def rows(self) -> ir.Value:
        return self.lengths[0]

    @property
    def cols(self) -> ir.Value:
        return self.lengths[1]

    @property
    def itemsize(self) -> int:
        return np.dtype(self.scalar_type.dtype).itemsize

    @property
    def t(self) -> _Matrix:
        """The transpose (the same memory)."""
        return _Matrix(
            self.scalar_type, self.data, self.lengths[::-1], self.strides[::-1]
        )

    def ptr(self, b: ir.Builder, i: ir.Value | int, j: ir.Value | int) -> ir.Value:
        """The address of element (i, j)."""
        p = advance(b, self.data, i, self.strides[0], self.scalar_type)
        return advance(b, p, j, self.strides[1], self.scalar_type)

    def _vector_ptr(
        self, b: ir.Builder, width: int, i: ir.Value | int, j: ir.Value | int, axis: int
    ) -> tuple[ir.Value, bool]:
        """The address of the `width` elements from (i, j) on along `axis`, and
        whether they are backwards in memory: then it is the address of the last."""
        if width == 1 or self.strides[axis].const_int != -self.itemsize:
            return self.ptr(b, i, j), False
        index = [i, j]
        index[axis] = b.add(index[axis], width - 1)
        return self.ptr(b, *index), True

    def load(
        self,
        b: ir.Builder,
        T: ScalarType,
        width: int,
        i: ir.Value | int,
        j: ir.Value | int,
        axis: int = 0,
    ) -> ir.Value:
        """`width` elements adjacent in memory from (i, j) on along `axis`, as a vector
        of `T` (a scalar for width 1): how the kernels read operands, converted to the
        result's dtype. For example `A.load(b, ps.float64, 4, i, p)` reads A[i:i+4, p]
        where A's rows are adjacent, forwards or backwards, from an int32 matrix too."""
        src = self.scalar_type
        ptr, backwards = self._vector_ptr(b, width, i, j, axis)
        v = b.load(_vector_type(src, width, memory_type), ptr)
        if backwards:
            v = _reversed(b, v, width)
        if src == T:
            return v
        dt = _vector_type(T, width)
        if src in ps.float_types:
            return (
                b.fpext(v, dt) if value_bits(T) > value_bits(src) else b.fptrunc(v, dt)
            )
        # bools are bytes of 0 or 1
        return b.sitofp(v, dt) if src in ps.int_types else b.uitofp(v, dt)

    def store(
        self,
        b: ir.Builder,
        value: ir.Value,
        width: int,
        i: ir.Value | int,
        j: ir.Value | int,
        axis: int = 0,
    ) -> None:
        """Store `value`, `width` elements (a scalar for width 1), to the elements
        adjacent in memory from (i, j) on along `axis`: `load` for the result."""
        ptr, backwards = self._vector_ptr(b, width, i, j, axis)
        b.store(_reversed(b, value, width) if backwards else value, ptr)

    def adjacent(self, axis: int) -> bool:
        """Are the elements along `axis` adjacent, forwards or backwards, for every
        array this matrix can be?"""
        return self.lengths[axis].const_int == 1 or self.strides[axis].const_int in (
            self.itemsize,
            -self.itemsize,
        )

    def _with_stride(self, axis: int, stride: ir.Value, **changes) -> _Matrix:
        s0, s1 = self.strides
        strides = (stride, s1) if axis == 0 else (s0, stride)
        return replace(self, strides=strides, **changes)

    def forwards(self, b: ir.Builder, axis: int) -> tuple[ir.Value, _Matrix]:
        """i1: are the elements along `axis` adjacent forwards? With the matrix for
        when they are, its stride a constant: what a kernel's variant for it reads. A
        constant condition where the length or the stride settles it."""
        length, stride = self.lengths[axis], self.strides[axis]
        if length.const_int == 1 or stride.const_int == self.itemsize:
            return b.const_bool(True), self
        if stride.const_int is not None:
            return b.const_bool(False), self
        return b.eq(stride, self.itemsize), self._with_stride(
            axis, b.i64(self.itemsize)
        )

    def backwards(self, b: ir.Builder, axis: int) -> tuple[ir.Value, _Matrix] | None:
        """`forwards` for elements adjacent backwards; None where the length or the
        stride rules them out."""
        length, stride = self.lengths[axis], self.strides[axis]
        if length.const_int == 1 or stride.const_int not in (None, -self.itemsize):
            return None
        if stride.const_int is None:
            ok = b.eq(stride, -self.itemsize)
        else:
            ok = b.const_bool(True)
        return ok, self._with_stride(axis, b.i64(-self.itemsize))

    def directions(self, b: ir.Builder, axis: int) -> list[tuple[ir.Value, _Matrix]]:
        """`forwards` and `backwards`: the variants of a kernel that reads vectors
        along `axis`."""
        backwards = self.backwards(b, axis)
        return [self.forwards(b, axis), *([backwards] if backwards else [])]

    def flip(self, b: ir.Builder, axis: int) -> _Matrix:
        """The matrix indexed from the other end along `axis`: its element i is
        element length - 1 - i of this one, and elements adjacent backwards are
        adjacent forwards (`_made_forwards`)."""
        index: list[ir.Value | int] = [0, 0]
        index[axis] = b.sub(self.lengths[axis], 1)
        stride = self.strides[axis]
        if stride.const_int is None:
            stride = b.neg(stride)
        else:
            stride = b.i64(-stride.const_int)
        return self._with_stride(axis, stride, data=self.ptr(b, *index))


def _made_forwards(
    b: ir.Builder, M: _Matrix, axis: int, other: _Matrix, other_axis: int
) -> list[tuple[ir.Value, _Matrix, _Matrix]]:
    """The variants of a kernel that reads vectors along `axis` of M, with their
    conditions: where M's elements are adjacent forwards, and where they are adjacent
    backwards, with `axis` flipped together with `other`'s `other_axis` (A's rows and
    C's, say). So M is read forwards in both, and the reversal of the vectors falls on
    `other`: the result, or the operand loaded fewer times a step. For example
    `x[::-1] @ v` for a column-major `x` writes C backwards, reversing a vector of C a
    pass over x's rows instead of every vector of x."""
    ok, forwards = M.forwards(b, axis)
    out = [(ok, forwards, other)]
    if (backwards := M.backwards(b, axis)) is not None:
        ok, M_ = backwards
        out.append((ok, M_.flip(b, axis), other.flip(b, other_axis)))
    return out


def _matrices(b: ir.Builder, x: Array, y: Array, c: Array):
    """The operands and the result of `x . y` as matrices: a vector on the left is a
    row, one on the right a column."""
    zero, one = b.i64(0), b.i64(1)

    def matrix(arr: Array, vector_is_row: bool) -> _Matrix:
        if arr.ndim == 2:
            (rows, cols), (row_stride, col_stride) = arr.shape, arr.strides
            return _Matrix(
                arr.scalar_type, arr.data, (rows, cols), (row_stride, col_stride)
            )
        if arr.ndim == 0:
            return _Matrix(arr.scalar_type, arr.data, (one, one), (zero, zero))
        (n,), (s,) = arr.shape, arr.strides
        if vector_is_row:
            return _Matrix(arr.scalar_type, arr.data, (one, n), (zero, s))
        return _Matrix(arr.scalar_type, arr.data, (n, one), (s, zero))

    return matrix(x, True), matrix(y, False), matrix(c, x.ndim == 1)


@llvm_emit.register(Dot)
def _(op, node, cg, inputs, outputs):
    b = cg.b
    x, y = inputs
    cg.check(b.eq(x.shape[-1], y.shape[0]), "the shapes are not aligned")
    _dot(cg, x, y, outputs[0].allocate([*x.shape[:-1], *y.shape[1:]]))


@llvm_emit.register(BatchedDot)
def _(op, node, cg, inputs, outputs):
    b = cg.b
    x, y = inputs
    cg.check(b.eq(x.shape[0], y.shape[0]), "the batches differ in length")
    cg.check(b.eq(x.shape[2], y.shape[1]), "the shapes are not aligned")
    c = outputs[0].allocate([x.shape[0], x.shape[1], y.shape[2]])
    with b.loop(x.shape[0]) as i:
        _dot(cg, x.at(b, i), y.at(b, i), c.at(b, i))


def _dot(cg: Codegen, x: Array, y: Array, c: Array) -> None:
    """`c = x . y`, of matrices or vectors: by faer where it is better (decided at run
    time where the lengths aren't static), else generated."""
    b = cg.b
    A, B, C = _matrices(b, x, y, c)
    faer = _faer_condition(b, A.rows, B.cols, A.cols)
    if faer.const_int == 1:
        _faer(cg, x, y, c)
        return
    if faer.const_int is None:
        with b.if_(faer):
            _faer(cg, x, y, c)
        with b.else_():
            _product(cg, A, B, C)
        return
    _product(cg, A, B, C)


def _faer(cg: Codegen, x: Array, y: Array, c: Array) -> None:
    """`c = x . y` by the Rust Dot kernel (faer), writing into `c`. Operands of another
    dtype than `c` are converted into temporaries first, freed after the call: it may
    run in a branch, which they must not outlive."""
    with cg.scratch_scope():
        x, y = (_converted(cg, v, c.scalar_type) for v in (x, y))
        _call_faer(cg, x, y, c)


def _call_faer(cg: Codegen, x: Array, y: Array, c: Array) -> None:
    """`c = x . y` by the Rust Dot kernel, for operands of `c`'s dtype."""
    from pytensor_llvm import runtime

    k = runtime.Dot(
        np.dtype(c.scalar_type.dtype),
        cg.unit.options.linalg_parallel,
        [x.layout.to_spec(), y.layout.to_spec()],
        [c.ndim],
        c.layout.to_spec(),
    )
    call_kernel(
        cg,
        Kernel.rust(k),
        [(x, x.scalar_type), (y, y.scalar_type)],
        [ProvidedDestination(cg, c)],
    )


def _converted(cg: Codegen, arr: Array, T: ScalarType) -> Array:
    """`arr` with elements of type `T`: itself, or a converted copy in a temporary."""
    if arr.scalar_type == T:
        return arr
    b = cg.b
    copy = cg.temporary(T, list(arr.shape))

    def convert(ptrs: list[ir.Value]) -> None:
        value = Num(b, load(b, arr.scalar_type, ptrs[0]), arr.scalar_type)
        store(b, T, value.astype(T).value, ptrs[1])

    cg.for_each(list(arr.shape), [arr, copy], convert)
    return copy


def _product(cg: Codegen, A: _Matrix, B: _Matrix, C: _Matrix) -> None:
    """C = A B in generated code: the first kernel that applies to the strides, checked
    at run time where they aren't known (see the module's docstring)."""
    b = cg.b
    lanes, _ = _simd(cg, C.scalar_type)
    m, n, k = A.rows, B.cols, A.cols

    def worth(length: ir.Value) -> bool:
        """Do vectors along an axis of this length fill at least one register?"""
        return length.const_int is None or length.const_int >= lanes

    candidates: list[tuple[ir.Value, Callable[[], None]]] = []

    def add(ok: ir.Value, kernel: Callable[..., None], *args: _Matrix) -> None:
        candidates.append((ok, partial(kernel, cg, *args)))

    # Each vector kernel in a variant for each direction the elements it reads vectors
    # of are adjacent in, forwards or backwards (`_made_forwards`).
    if n.const_int == 1 and worth(m):
        ok_c, C_ = C.forwards(b, 0)
        for ok, A_, C2 in _made_forwards(b, A, 0, C_, 0):
            add(b.and_(ok, ok_c), _sums_of_columns, A_, B, C2)
    if m.const_int == 1 and worth(n):
        ok_c, C_ = C.forwards(b, 1)
        for ok, B_, C2 in _made_forwards(b, B, 1, C_, 1):
            add(b.and_(ok, ok_c), _sums_of_columns, B_.t, A.t, C2.t)
    if worth(n):
        for ok, B_, C_ in _made_forwards(b, B, 1, C, 1):
            add(ok, _columns, B_.t, A.t, C_.t)
    if worth(m):
        for ok, A_, C_ in _made_forwards(b, A, 0, C, 0):
            add(ok, _columns, A_, B, C_)
    if worth(k):
        # B's vectors are the ones reversed: the vector's, in a matrix times a vector,
        # and a vector times a matrix is computed transposed.
        At, Bt, Ct = (B.t, A.t, C.t) if m.const_int == 1 else (A, B, C)
        for ok_a, A_, B1 in _made_forwards(b, At, 1, Bt, 0):
            for ok_b, B_ in B1.directions(b, 0):
                add(b.and_(ok_a, ok_b), _dots, A_, B_, Ct)
    add(b.const_bool(True), _scalar, A, B, C)

    def first(options: list[tuple[ir.Value, Callable[[], None]]]) -> None:
        options = [(ok, kernel) for ok, kernel in options if ok.const_int != 0]
        ok, kernel = options[0]
        if ok.const_int == 1:
            kernel()
            return
        with b.if_(ok):
            kernel()
        with b.else_():
            first(options[1:])

    first(candidates)


# ------------------------------------------------------------------ kernels


def _simd(cg: Codegen, scalar_type: ScalarType) -> tuple[int, int]:
    """(elements per SIMD register, number of registers) of the target the module is
    generated for."""
    bits, registers = cg.unit.module.target.simd
    return bits // (8 * np.dtype(scalar_type.dtype).itemsize), registers


def _blocks(
    b: ir.Builder, n: ir.Value, size: int, body: Callable[[ir.Value, int], None]
) -> None:
    """Run `body(start, count)` over `0 .. n` in blocks of `size`: a loop over the full
    ones, then the rest, in one block of the remaining count where `n` is static, else
    one at a time."""
    full = b.sdiv(n, size)
    if full.const_int != 0:
        with b.loop(full) as t:
            body(b.mul(t, size, nsw=True), size)
    start = b.mul(full, size, nsw=True)
    rest = n.const_int
    if rest is not None:
        if rest % size:
            body(start, rest % size)
        return
    with b.loop(b.sub(n, start, nsw=True)) as t:
        body(b.add(start, t, nsw=True), 1)


def _fmuladd(b: ir.Builder, x: ir.Value, y: ir.Value, acc: ir.Value) -> ir.Value:
    return b.intrinsic(ir.Intrinsic.FmulAdd, [x, y, acc])


def _reversed(b: ir.Builder, v: ir.Value, width: int) -> ir.Value:
    """The `width` elements of vector `v` in reverse order."""
    return b.shuffle(v, list(range(width - 1, -1, -1)))


def _vector_type(
    scalar_type: ScalarType,
    width: int,
    of: Callable[[ScalarType], ir.Type] = value_type,
) -> ir.Type:
    """A vector of `width` values of `scalar_type`, a scalar for width 1; `of` gives
    the element type (`memory_type` for what is in memory)."""
    t = of(scalar_type)
    return t if width == 1 else ir.Type.vector(t, width)


def _row_tiles(
    b: ir.Builder,
    m: ir.Value,
    lanes: int,
    vectors: int,
    tile: Callable[[ir.Value, Sequence[int]], None],
) -> None:
    """`tile(i0, groups)` over the rows 0 .. m: tiles of `vectors` vectors of `lanes`
    rows, then the rest. `groups` are the widths of the tile's vectors: for the rest
    one tile of the remaining widths where `m` is static, else vectors and then single
    rows. For example m = 11 with 4 lanes and 2 vectors: tiles at 0 of [4, 4] and at 8
    of [3]."""
    rows = vectors * lanes
    full = b.sdiv(m, rows)
    if full.const_int != 0:
        with b.loop(full) as t:
            tile(b.mul(t, rows, nsw=True), [lanes] * vectors)
    i0 = b.mul(full, rows, nsw=True)
    if m.const_int is not None:
        rest = m.const_int % rows
        groups = [lanes] * (rest // lanes) + ([rest % lanes] if rest % lanes else [])
        if groups:
            tile(i0, groups)
        return
    whole = b.sdiv(b.sub(m, i0, nsw=True), lanes)
    with b.loop(whole) as t:
        tile(b.add(i0, b.mul(t, lanes, nsw=True), nsw=True), [lanes])
    i1 = b.add(i0, b.mul(whole, lanes, nsw=True), nsw=True)
    with b.loop(b.sub(m, i1, nsw=True)) as t:
        tile(b.add(i1, t, nsw=True), [1])


#: The columns of A that `_sums_of_columns` adds in one pass over C. Measured on Zen 1
#: (AVX2): a (1000, 1000) matrix took 214 us with 2, 180 with 4, 148 with 8, 173 with
#: 12 and 205 with 16 (OpenBLAS: 178).
SUMMED_COLUMNS = 8


def _sums_of_columns(cg: Codegen, A: _Matrix, B: _Matrix, C: _Matrix) -> None:
    """C = A B for a column B, where A's rows and C's are adjacent: a column-major
    matrix times a vector. C is the sum of A's columns times B's elements: each pass
    over the rows adds `SUMMED_COLUMNS` of them to C, in vectors. A is read once, in
    the order of its memory, and C stays in the cache between passes. `_columns` would
    instead read A across its columns, a column's length apart in memory, which is 1.8x
    slower for a (2000, 200) matrix."""
    b, T = cg.b, C.scalar_type
    lanes, _ = _simd(cg, T)
    m, k = A.rows, A.cols

    def add_columns(p0: ir.Value, count: int, first: bool) -> None:
        """Add the `count` columns from p0 on to C; to zeros on the `first` pass."""
        x = [B.load(b, T, 1, b.add(p0, j), 0) for j in range(count)]

        def tile(i0: ir.Value, groups: Sequence[int]) -> None:
            for o, w in zip(
                [sum(groups[:g]) for g in range(len(groups))], groups, strict=True
            ):
                i = b.add(i0, o)
                acc = b.zero(_vector_type(T, w)) if first else C.load(b, T, w, i, 0)
                for j in range(count):
                    factor = x[j] if w == 1 else b.splat(x[j], w)
                    a = A.load(b, T, w, i, b.add(p0, j))
                    acc = _fmuladd(b, a, factor, acc)
                C.store(b, acc, w, i, 0)

        _row_tiles(b, m, lanes, 2, tile)

    def block(p0: ir.Value, count: int) -> None:
        if p0.const_int is not None:
            add_columns(p0, count, first=p0.const_int == 0)
            return
        b.if_else(
            b.eq(p0, 0),
            lambda: add_columns(p0, count, first=True),
            lambda: add_columns(p0, count, first=False),
        )

    # without columns, C is zeros
    if k.const_int is None:
        with b.if_(b.eq(k, 0)):
            add_columns(b.i64(0), 0, first=True)
    elif k.const_int == 0:
        add_columns(b.i64(0), 0, first=True)
    _blocks(b, k, SUMMED_COLUMNS, block)


def _columns(cg: Codegen, A: _Matrix, B: _Matrix, C: _Matrix) -> None:
    """C = A B, for A whose rows are adjacent: a tile of C of `vectors` registers of
    rows by `cols` columns stays in registers over all of K, each step a vector of A's
    column times a broadcast element of B (BLIS's microkernel, without packing). The
    tile is stored once at the end: as vectors where C's rows are adjacent too, else
    element by element."""
    b, T = cg.b, C.scalar_type
    lanes, registers = _simd(cg, T)
    m, n, k = A.rows, B.cols, A.cols
    # accumulators, A's vectors and B's broadcast element in registers
    if n.const_int == 1:
        vectors, width = 4, 1
    else:
        vectors = 3 if registers >= 32 else 2
        width = (registers - vectors - 2) // vectors
    contiguous = C.adjacent(0)

    def tile(i0: ir.Value, j0: ir.Value, groups: Sequence[int], cols: int) -> None:
        """The tile of C at (i0, j0) of `cols` columns, its rows in groups of these
        widths (a vector each)."""
        types = [_vector_type(T, w) for w in groups]
        offsets = [sum(groups[:g]) for g in range(len(groups))]
        acc = [b.zero(t) for t in types for _ in range(cols)]

        def step(p: ir.Value, *acc: ir.Value) -> list[ir.Value]:
            column = [
                A.load(b, T, w, b.add(i0, o), p)
                for w, o in zip(groups, offsets, strict=True)
            ]
            new = list(acc)
            for j in range(cols):
                element = B.load(b, T, 1, p, b.add(j0, j))
                for g, w in enumerate(groups):
                    factor = element if w == 1 else b.splat(element, w)
                    new[g * cols + j] = _fmuladd(
                        b, column[g], factor, acc[g * cols + j]
                    )
            return new

        acc = b.fold(k, acc, step)
        for g, (o, w) in enumerate(zip(offsets, groups, strict=True)):
            for j in range(cols):
                value = acc[g * cols + j]
                if w == 1 or contiguous:
                    C.store(b, value, w, b.add(i0, o), b.add(j0, j))
                    continue
                for lane in range(w):
                    b.store(
                        b.extract_element(value, lane),
                        C.ptr(b, b.add(i0, o + lane), b.add(j0, j)),
                    )

    def column_block(j0: ir.Value, cols: int) -> None:
        _row_tiles(b, m, lanes, vectors, lambda i0, groups: tile(i0, j0, groups, cols))

    _blocks(b, n, width, column_block)


def _dots(cg: Codegen, A: _Matrix, B: _Matrix, C: _Matrix) -> None:
    """C = A B, for A whose columns and B whose rows are adjacent: a tile of dot
    products, each summed in a vector along K, then across it. C may have any
    strides."""
    b, T = cg.b, C.scalar_type
    lanes, registers = _simd(cg, T)
    m, n, k = A.rows, B.cols, A.cols
    V = _vector_type(T, lanes)
    # accumulators, a vector of each row of A and of each column of B in registers
    if n.const_int == 1:
        tile_rows, tile_cols = 4, 1
    elif m.const_int == 1:
        tile_rows, tile_cols = 1, 4
    else:
        tile_rows, tile_cols = (4, 4) if registers >= 32 else (2, 4)
    whole = b.sdiv(k, lanes)
    tail = b.mul(whole, lanes, nsw=True)

    def tile(i0: ir.Value, j0: ir.Value, rows: int, cols: int) -> None:
        def step(q: ir.Value, *acc: ir.Value) -> list[ir.Value]:
            p = b.mul(q, lanes, nsw=True)
            a = [A.load(b, T, lanes, b.add(i0, r), p, axis=1) for r in range(rows)]
            c = [B.load(b, T, lanes, p, b.add(j0, j)) for j in range(cols)]
            return [
                _fmuladd(b, a[r], c[j], acc[r * cols + j])
                for r in range(rows)
                for j in range(cols)
            ]

        acc = b.fold(whole, [b.zero(V)] * (rows * cols), step)
        sums = [b.reduce_fadd(v) for v in acc]

        def rest(t: ir.Value, *acc: ir.Value) -> list[ir.Value]:
            p = b.add(tail, t, nsw=True)
            a = [A.load(b, T, 1, b.add(i0, r), p) for r in range(rows)]
            c = [B.load(b, T, 1, p, b.add(j0, j)) for j in range(cols)]
            return [
                _fmuladd(b, a[r], c[j], acc[r * cols + j])
                for r in range(rows)
                for j in range(cols)
            ]

        sums = b.fold(b.sub(k, tail, nsw=True), sums, rest)
        for r in range(rows):
            for j in range(cols):
                b.store(sums[r * cols + j], C.ptr(b, b.add(i0, r), b.add(j0, j)))

    _blocks(
        b,
        m,
        tile_rows,
        lambda i0, rows: _blocks(
            b, n, tile_cols, lambda j0, cols: tile(i0, j0, rows, cols)
        ),
    )


def _scalar(cg: Codegen, A: _Matrix, B: _Matrix, C: _Matrix) -> None:
    """C = A B for any strides: a dot product per element of C."""
    b, T = cg.b, C.scalar_type
    t = value_type(T)
    with b.loop(A.rows) as i, b.loop(B.cols) as j:

        def step(p: ir.Value, acc: ir.Value) -> ir.Value:
            x = A.load(b, T, 1, i, p)
            return _fmuladd(b, x, B.load(b, T, 1, p, j), acc)

        (total,) = b.fold(A.cols, [b.zero(t)], step)
        b.store(total, C.ptr(b, i, j))


__all__ = ["dot_layout", "faer_decision", "faer_is_better"]
