"""
Tests of printing functionality
"""

import importlib.util
import io
import json
import logging
import re
from io import StringIO
from textwrap import dedent

import numpy as np
import pytest

import pytensor
import pytensor.tensor as pt
from pytensor import config
from pytensor.assumptions import assume
from pytensor.compile.builders import OpFromGraph
from pytensor.compile.debug.profiling import ProfileStats
from pytensor.compile.mode import get_mode
from pytensor.compile.ops import deep_copy_op
from pytensor.conditional.op import LazyIfElse
from pytensor.printing import (
    PatternPrinter,
    PPrinter,
    Print,
    PrinterState,
    _try_pydot_import,
    build_graph_model,
    char_from_number,
    debugprint,
    default_printer,
    get_node_by_id,
    iter_graph_nodes,
    latex_pprint,
    min_informative_str,
    pp,
    pydotprint,
)
from pytensor.scalar import Composite, float64
from pytensor.tensor import as_tensor_variable, scalars
from pytensor.tensor.blockwise import Blockwise
from pytensor.tensor.elemwise import Elemwise
from pytensor.tensor.linalg import inv, slogdet
from pytensor.tensor.math import maximum
from pytensor.tensor.type import dmatrix, dvector, iscalar, lvector, matrix
from tests.graph.utils import MyInnerGraphOp, MyOp, MyVariable


try:
    _try_pydot_import()
    pydot_imported = True
except Exception:
    pydot_imported = False


@pytest.mark.parametrize(
    "number,s",
    [
        (0, "A"),
        (1, "B"),
        (25, "Z"),
        (26, "BA"),
        (27, "BB"),
        (3 * 26**2 + 2 * 26 + 0, "DCA"),
        (42421337, "DOVPLX"),
    ],
)
def test_char_from_number(number: int, s: str):
    assert char_from_number(number) == s


@pytest.mark.skipif(not pydot_imported, reason="pydot not available")
def test_pydotprint_cond_highlight():
    # This is a REALLY PARTIAL TEST.
    # I did them to help debug stuff.
    x = dvector()
    f = pytensor.function([x], x * 2)
    f([1, 2, 3, 4])

    s = StringIO()
    new_handler = logging.StreamHandler(s)
    new_handler.setLevel(logging.DEBUG)
    orig_handler = pytensor.logging_default_handler

    pytensor.pytensor_logger.removeHandler(orig_handler)
    pytensor.pytensor_logger.addHandler(new_handler)
    try:
        pydotprint(f, cond_highlight=True, print_output_file=False)
    finally:
        pytensor.pytensor_logger.addHandler(orig_handler)
        pytensor.pytensor_logger.removeHandler(new_handler)

    assert (
        s.getvalue() == "pydotprint: cond_highlight is set but there"
        " is no IfElse node in the graph\n"
    )


@pytest.mark.skipif(not pydot_imported, reason="pydot not available")
def test_pydotprint_return_image():
    x = dvector()
    ret = pydotprint(x * 2, return_image=True)
    assert isinstance(ret, str | bytes)


@pytest.mark.skipif(not pydot_imported, reason="pydot not available")
def test_pydotprint_long_name():
    # This is a REALLY PARTIAL TEST.
    # It prints a graph where there are variable and apply nodes whose long
    # names are different, but not the shortened names.
    # We should not merge those nodes in the dot graph.
    x = dvector()
    mode = pytensor.compile.mode.get_default_mode().excluding("fusion")
    f = pytensor.function([x], [x * 2, x + x], mode=mode)
    f([1, 2, 3, 4])

    pydotprint(f, max_label_size=5, print_output_file=False)
    pydotprint([x * 2, x + x], max_label_size=5, print_output_file=False)


@pytest.mark.skipif(
    not pydot_imported or pytensor.config.mode in ("DebugMode", "DEBUG_MODE"),
    reason="Can't profile in DebugMode",
)
def test_pydotprint_profile():
    A = matrix()
    prof = ProfileStats(atexit_print=False, gpu_checks=False)
    f = pytensor.function([A], A + 1, profile=prof)
    pydotprint(f, print_output_file=False)
    f([[1]])
    pydotprint(f, print_output_file=False)


def test_min_informative_str():
    # evaluates a reference output to make sure the
    # min_informative_str function works as intended

    A = matrix(name="A")
    B = matrix(name="B")
    C = A + B
    C.name = "C"
    D = matrix(name="D")
    E = matrix(name="E")

    F = D + E
    G = C + F

    mis = min_informative_str(G).replace("\t", "        ")

    reference = """A. Add
 B. C
 C. Add
  D. D
  E. E"""

    # if mis != reference:
    #     print("--" + mis + "--")
    #     print("--" + reference + "--")

    assert mis == reference


def test_debugprint():
    with pytest.raises(TypeError):
        debugprint("blah")

    A = dmatrix(name="A")
    B = dmatrix(name="B")
    C = A + B
    C.name = "C"
    D = dmatrix(name="D")
    E = dmatrix(name="E")

    F = D + E
    G = C + F
    g = pytensor.function([A, B, D, E], G)

    # just test that it work
    s = StringIO()
    debugprint(G, file=s)

    s = StringIO()
    debugprint(G, file=s, id_type="int")
    s = s.getvalue()
    reference = dedent(
        r"""
        Add [id 0]
         ├─ Add [id 1] 'C'
         │  ├─ A [id 2]
         │  └─ B [id 3]
         └─ Add [id 4]
            ├─ D [id 5]
            └─ E [id 6]
        """
    ).lstrip()

    assert s == reference

    s = StringIO()
    debugprint(G, file=s, id_type="CHAR")
    s = s.getvalue()
    # The additional white space are needed!
    reference = dedent(
        r"""
        Add [id A]
         ├─ Add [id B] 'C'
         │  ├─ A [id C]
         │  └─ B [id D]
         └─ Add [id E]
            ├─ D [id F]
            └─ E [id G]
        """
    ).lstrip()

    assert s == reference

    s = StringIO()
    debugprint(G, file=s, id_type="CHAR", stop_on_name=True)
    s = s.getvalue()
    # The additional white space are needed!
    reference = dedent(
        r"""
        Add [id A]
         ├─ Add [id B] 'C'
         │  └─ ···
         └─ Add [id C]
            ├─ D [id D]
            └─ E [id E]
        """
    ).lstrip()

    assert s == reference

    s = StringIO()
    debugprint(G, file=s, id_type="")
    s = s.getvalue()
    reference = dedent(
        r"""
        Add
         ├─ Add 'C'
         │  ├─ A
         │  └─ B
         └─ Add
            ├─ D
            └─ E
        """
    ).lstrip()

    assert s == reference

    s = StringIO()
    debugprint(g, file=s, id_type="", print_storage=True)
    s = s.getvalue()
    reference = dedent(
        r"""
        Add 0 [None]
         ├─ A [None]
         ├─ B [None]
         ├─ D [None]
         └─ E [None]
        """
    ).lstrip()

    assert s == reference

    # Test the `profile` handling when profile data is missing
    g = pytensor.function([A, B, D, E], G, profile=True)

    s = StringIO()
    debugprint(g, file=s, id_type="", print_storage=True)
    s = s.getvalue()
    reference = dedent(
        r"""
        Add 0 [None]
         ├─ A [None]
         ├─ B [None]
         ├─ D [None]
         └─ E [None]
        """
    ).lstrip()

    assert s == reference

    # Add profile data
    g(np.c_[[1.0]], np.c_[[1.0]], np.c_[[1.0]], np.c_[[1.0]])

    s = StringIO()
    debugprint(g, file=s, id_type="", print_storage=True)
    s = s.getvalue()
    reference = dedent(
        r"""
        Add 0 [None]
         ├─ A [None]
         ├─ B [None]
         ├─ D [None]
         └─ E [None]
        """
    ).lstrip()

    assert reference in s

    A = dmatrix(name="A")
    B = dmatrix(name="B")
    D = dmatrix(name="D")
    J = dvector()
    s = StringIO()
    debugprint(
        pytensor.function([A, B, D, J], A + (B.dot(J) - D), mode="CVM"),
        file=s,
        id_type="",
        print_destroy_map=True,
        print_view_map=True,
    )
    s = s.getvalue()
    Gemv_op_name = "CGemv" if pytensor.config.blas__ldflags else "Gemv"
    exp_res = dedent(
        r"""
        Composite{(i0 + (i1 - i2))} 4
        ├─ A
        ├─ ExpandDims{axis=0} v={0: [0]} 3
        """
        f"        │  └─ {Gemv_op_name}{{inplace}} d={{0: [0]}} 2"
        r"""
        │     ├─ AllocEmpty{dtype='float64'} 1
        │     │  └─ Shape_i{0} 0
        │     │     └─ B
        │     ├─ 1.0
        │     ├─ B
        │     ├─ <Vector(float64, shape=(?,))>
        │     └─ 0.0
        └─ D

        Inner graphs:

        Composite{(i0 + (i1 - i2))}
        ← add
            ├─ i0
            └─ sub
            ├─ i1
            └─ i2
        """
    ).lstrip()

    assert [l.strip() for l in s.split("\n")] == [
        l.strip() for l in exp_res.split("\n")
    ]


def test_debugprint_assumptions():
    x = matrix("x")
    out = inv(assume(x, diagonal=True))

    s = StringIO()
    debugprint(out, file=s, print_assumptions=True)
    reference = dedent(
        r"""
        Blockwise{MatrixInverse, (m,m)->(m,m)} [id A] a={diag}
         └─ SpecifyAssumptions{diagonal} [id B] a={diag}
            └─ x [id C]
        """
    ).lstrip()
    assert s.getvalue() == reference

    # The flag is off by default, so no a={...} tag is printed.
    s = StringIO()
    debugprint(out, file=s)
    assert "a={" not in s.getvalue()


def test_debugprint_assumptions_prunes_implied_facts():
    # positive_definite implies symmetric; only the strongest fact is shown.
    x = matrix("x")
    s = StringIO()
    debugprint(assume(x, positive_definite=True), file=s, print_assumptions=True)
    reference = dedent(
        r"""
        SpecifyAssumptions{positive_definite} [id A] a={pd}
         └─ x [id B]
        """
    ).lstrip()
    assert s.getvalue() == reference


def test_debugprint_assumptions_negation_and_multiple():
    x = matrix("x")

    s = StringIO()
    debugprint(assume(x, symmetric=False), file=s, print_assumptions=True)
    assert (
        s.getvalue()
        == dedent(
            r"""
        SpecifyAssumptions{!symmetric} [id A] a={!sym}
         └─ x [id B]
        """
        ).lstrip()
    )

    # Two independent facts survive propagation through ``inv``.
    s = StringIO()
    debugprint(
        inv(assume(x, diagonal=True, orthogonal=True)),
        file=s,
        print_assumptions=True,
    )
    assert (
        s.getvalue()
        == dedent(
            r"""
        Blockwise{MatrixInverse, (m,m)->(m,m)} [id A] a={diag, orth}
         └─ SpecifyAssumptions{diagonal, orthogonal} [id B] a={diag, orth}
            └─ x [id C]
        """
        ).lstrip()
    )


def test_debugprint_id_type():
    a_at = dmatrix()
    b_at = dmatrix()

    d_at = b_at.dot(a_at)
    e_at = d_at + a_at

    s = StringIO()
    debugprint(e_at, id_type="auto", file=s)
    s = s.getvalue()

    exp_res = f"""Add [id {e_at.auto_name}]
 ├─ Dot [id {d_at.auto_name}]
 │  ├─ <Matrix(float64, shape=(?, ?))> [id {b_at.auto_name}]
 │  └─ <Matrix(float64, shape=(?, ?))> [id {a_at.auto_name}]
 └─ <Matrix(float64, shape=(?, ?))> [id {a_at.auto_name}]
    """

    assert [l.strip() for l in s.split("\n")] == [
        l.strip() for l in exp_res.split("\n")
    ]


def test_pprint():
    x = dvector()
    y = x[1]
    assert pp(y) == "<Vector(float64, shape=(?,))>[1]"


def test_pprint_named_leaves():
    x = dvector("x")
    a = x + 1
    b = x * 2
    a.name = b.name = "term"
    result = a - b
    result.name = "result"

    state = PrinterState(pprinter=pp)
    assert pp(result, state) == "((x + 1.0) - (x * 2.0))"
    assert pp(result, state, named_leaves=True) == "(term - term)"
    assert pp(result, named_leaves={"term"}) == "(term - term)"
    assert pp(result, named_leaves=iter([a])) == "(term - (x * 2.0))"
    assert pp(result, state) == "((x + 1.0) - (x * 2.0))"


def test_pprint_named_leaves_op_dispatch():
    x = dmatrix("x")
    t = x.T
    t.name = "t"
    assert pp(t, named_leaves=True) == "x.T"
    assert pp(t.T, named_leaves=True) == "t.T"
    assert pp.process_graph([x], [t + x]) == "t = x.T\nreturn (t + x)"


def test_pprint_named_leaves_nested():
    a, b, x = pt.scalars("a", "b", "x")
    mu = a + b * x
    mu.name = "mu"
    eta = pt.exp(mu)
    assert pp(eta) == "Exp((a + (b * x)))"
    assert pp(eta, named_leaves="mu") == "Exp(mu)"
    assert latex_pprint(eta, named_leaves={mu}) == r"\exp(\mu)"
    assert latex_pprint(eta) == r"\exp((a + (b \cdot x)))"
    assert pp(pt.stack([mu, x]), named_leaves=True) == "[mu, x]"
    k = pt.constant(2.0, name="k")
    assert pp(k + k, named_leaves=True) == "(k + k)"
    assert latex_pprint(k + k, named_leaves=True) == "(k + k)"


def test_latex_pprint():
    x, y = pt.scalars("x", "y")
    assert latex_pprint(pt.sqrt(x**y) / pt.log(y)) == r"\frac{\sqrt{{x}^{y}}}{\log(y)}"
    assert latex_pprint(-pt.sin(x) + pt.tanh(y)) == r"((-\sin(x)) + \tanh(y))"
    assert (
        latex_pprint(pt.softplus(pt.scalar("x_1%")))
        == r"\operatorname{Softplus}(\text{x\_1\%})"
    )


def test_latex_pprint_constants():
    assert latex_pprint(pt.constant([1, 23])) == "[1, 23]"
    assert latex_pprint(pt.constant([12, 3])) == "[12, 3]"
    assert latex_pprint(pt.constant([[1, 2], [3, 4]])) == "[[1, 2], [3, 4]]"
    assert latex_pprint(pt.constant(1e-6)) == r"10^{-6}"
    assert (
        latex_pprint(pt.constant([-2.5e-7, 1e20])) == r"[-2.5 \times 10^{-7}, 10^{20}]"
    )


@pytest.mark.parametrize("printer", [pp, latex_pprint])
def test_pprint_multiple_outputs(printer):
    values, vectors = pt.linalg.eigh(dmatrix("M"))
    assert printer(values).endswith("(M)[0]")
    assert printer(vectors).endswith("(M)[1]")


def test_latex_pprint_reductions_and_indexing():
    m = dmatrix("M")
    idx = pt.ivector("i") + 1
    idx.name = "idx"
    assert latex_pprint(m.sum()) == r"\sum\left(M\right)"
    assert latex_pprint(m.sum(axis=1)) == r"\sum_{1}\left(M\right)"
    assert latex_pprint(m[1:3, 0]) == r"{M}_{[1:3,\,0]}"
    assert latex_pprint(m[idx], named_leaves=True) == r"{M}_{[\text{idx}]}"
    assert pp(m[idx], named_leaves=True) == "M[idx]"


def test_pprint_matrix_products():
    m = dmatrix("M")
    for product in (m.T @ m, pt.dot(m.T, m)):
        assert pp(product) == "(M.T @ M)"
        assert latex_pprint(product) == r"({M}^{T} \times M)"
    assert latex_pprint(m * m) == r"(M \cdot M)"


def test_pprint_dimshuffle():
    w = pt.tensor3("W")
    assert pp(w.mT) == "W.mT"
    assert pp(w.T) == "W.T"
    assert latex_pprint(w.mT) == r"{W}^{\mathrm{mT}}"
    assert latex_pprint(w.T) == r"{W}^{T}"
    assert pp(w.dimshuffle(2, 0, 1)) == "Transpose{axes=(2, 0, 1)}(W)"
    assert (
        latex_pprint(w.dimshuffle(2, "x", 0, 1))
        == r"\operatorname{DimShuffle\{order=[2,x,0,1]\}}(W)"
    )

    x = dvector("x")
    assert pp(x[:, None] * x) == "(ExpandDims{axis=1}(x) * x)"
    assert (
        latex_pprint(x[:, None] * x)
        == r"(\operatorname{ExpandDims\{axis=1\}}(x) \cdot x)"
    )


def test_pprint_negative_base():
    x = pt.vector("x")
    assert pp((-2.0) ** x) == "((-2.0) ** x)"
    assert latex_pprint((-2.0) ** x) == r"{(-2.0)}^{x}"
    assert latex_pprint(pt.sqr(pt.constant(-2.0))) == r"{(-2.0)}^{2}"


def test_pprint_matvec():
    X = dmatrix("X")
    beta = dvector("beta")
    for product in (X @ beta, X.dot(beta), pt.tensor3("X") @ beta):
        assert pp(product) == r"(X @ \beta)"
        assert latex_pprint(product) == r"(X\,\beta)"

    # Don't skip a named column, or turn a matrix product into a vector.
    column = beta[:, None]
    column.name = "b"
    product = X @ column
    assert pp(product, named_leaves=True) == "(X @ b)"
    squeezed = product.squeeze(-1)
    assert pp(squeezed, named_leaves=True) == "Squeeze{axis=1}((X @ b))"
    assert (
        latex_pprint(squeezed, named_leaves=True)
        == r"\operatorname{Squeeze\{axis=1\}}((X \times b))"
    )
    assert pp(pt.matvec(pt.tensor3("X"), dmatrix("B"))) == "matvec(X, B)"


def test_pprint_piecewise():
    x, y = pt.scalars("x", "y")
    expr = pt.switch(x <= y, pt.sqr(x), pt.sigmoid(y))
    assert pp(expr) == "((x ** 2) if (x <= y) else Sigmoid(y))"
    assert latex_pprint(expr) == (
        r"\begin{cases}{x}^{2} & \text{if } (x \le y) \\ \sigma(y) & \text{otherwise}\end{cases}"
    )
    assert latex_pprint(pt.gammaln(x)) == r"\log\Gamma(x)"


def test_pprint_linalg():
    A, b = dmatrix("A"), dvector("b")
    assert pp(pt.linalg.solve(A, b)) == "solve(A, b)"
    assert latex_pprint(pt.linalg.solve(A, b)) == r"\operatorname{solve}(A, b)"
    assert (
        pp(pt.linalg.solve_triangular(A, b, lower=True))
        == "solve_triangular(A, b, lower=True)"
    )
    assert pp(pt.linalg.cholesky(A, lower=False)) == "chol_upper(A)"
    assert r"\text{lower=False, unit\_diagonal=True}" in latex_pprint(
        pt.linalg.solve_triangular(A, b, unit_diagonal=True)
    )
    assert (
        latex_pprint(pt.linalg.cholesky(pt.tensor3("K"))) == r"\operatorname{chol}(K)"
    )


def test_pprint_axes():
    x = dmatrix("X")
    assert (
        latex_pprint(pt.special.softmax(x, axis=-1))
        == r"\operatorname{softmax}_{1}\left(X\right)"
    )
    assert (
        latex_pprint(pt.logsumexp(x, axis=0))
        == r"\operatorname{logsumexp}_{0}\left(X\right)"
    )
    assert pp(x.cumsum(axis=1)) == "cumsum(X, axis=1)"
    assert pp(x.cumprod(axis=0)) == "cumprod(X, axis=0)"
    assert (
        latex_pprint(pt.concatenate([x, x], axis=1))
        == r"\operatorname{join}_{1}\left(X, X\right)"
    )
    assert latex_pprint(pt.stack(pt.scalars("x", "y"))) == "[x, y]"

    # A reduction over the core axis 0 is not a reduction over X's axis 0.
    batched_sum = Blockwise(pt.math.Sum(axis=0), signature="(n)->()")(x)
    assert "Blockwise" in latex_pprint(batched_sum)


def test_pprint_convolution():
    x, k = pt.vectors("x", "k")
    assert latex_pprint(pt.signal.convolve1d(x, k)) == r"(x \ast_{\mathrm{full}} k)"
    assert (
        pp(pt.signal.convolve1d(x, k, mode="valid")) == "convolve(x, k, mode='valid')"
    )
    padded = pp(pt.signal.convolve1d(x, k, mode="same"))
    assert "join(" in padded and "mode='valid'" in padded
    a, b = pt.matrices("A", "B")
    assert (
        latex_pprint(pt.signal.convolve2d(a, b, mode="valid"))
        == r"(A \ast_{\mathrm{valid}} B)"
    )


def test_latex_pprint_graph():
    x = pt.scalar("x")
    mu = pt.sqr(x)
    mu.name = "mu"
    eta = pt.exp(mu) + mu
    eta.name = "eta_1"
    equations = latex_pprint.process_graph([x], eta)
    assert latex_pprint.process_graph([x], [eta, mu]) == equations
    assert equations == (
        "\\begin{aligned}\n"
        "\\mu &= {x}^{2} \\\\\n"
        "\\text{eta\\_1} &= (\\exp(\\mu) + \\mu)\n"
        "\\end{aligned}"
    )


def test_debugprint_inner_graph():
    r1, r2 = MyVariable("1"), MyVariable("2")
    o1 = MyOp("op1")(r1, r2)
    o1.name = "o1"

    # Inner graph
    igo_in_1 = MyVariable("4")
    igo_in_2 = MyVariable("5")
    igo_out_1 = MyOp("op2")(igo_in_1, igo_in_2)
    igo_out_1.name = "igo1"

    igo = MyInnerGraphOp([igo_in_1, igo_in_2], [igo_out_1])

    r3, r4 = MyVariable("3"), MyVariable("4")
    out = igo(r3, r4)

    output_str = debugprint(out, file="str")
    lines = output_str.split("\n")

    exp_res = """MyInnerGraphOp [id A]
 ├─ 3 [id B]
 └─ 4 [id C]

Inner graphs:

MyInnerGraphOp [id A]
 ← op2 [id D] 'igo1'
    ├─ i0 [id E]
    └─ i1 [id F]
    """

    for exp_line, res_line in zip(exp_res.split("\n"), lines, strict=True):
        assert exp_line.strip() == res_line.strip()

    # Test nested inner-graph `Op`s
    igo_2 = MyInnerGraphOp([r3, r4], [out])

    r5 = MyVariable("5")
    out_2 = igo_2(r5)

    output_str = debugprint(out_2, file="str")
    lines = output_str.split("\n")

    exp_res = """MyInnerGraphOp [id A]
 └─ 5 [id B]

Inner graphs:

MyInnerGraphOp [id A]
 ← MyInnerGraphOp [id C]
    ├─ i0 [id D]
    └─ i1 [id E]

MyInnerGraphOp [id C]
 ← op2 [id F] 'igo1'
    ├─ i0 [id D]
    └─ i1 [id E]
    """

    for exp_line, res_line in zip(exp_res.split("\n"), lines, strict=True):
        assert exp_line.strip() == res_line.strip()


def test_debugprint_lazy_ifelse():
    c, x = iscalar("c"), dvector("x")
    true_branch = OpFromGraph([x], [x * 2])
    false_branch = OpFromGraph([x], [x * 3])
    op = LazyIfElse(true_branch, false_branch, [x.type])
    # Both branch graphs render directly, without a synthetic selection graph.
    output = debugprint(op(c, x), file="str")
    assert output == dedent(
        """\
        LazyIfElse [id A]
         ├─ c [id B]
         └─ x [id C]

        Inner graphs:

        LazyIfElse [id A]
         true_branch:
            ← Mul [id D]
               ├─ i0 [id E]
               └─ ExpandDims{axis=0} [id F]
                  └─ 2.0 [id G]
         false_branch:
            ← Mul [id H]
               ├─ i0 [id E]
               └─ ExpandDims{axis=0} [id I]
                  └─ 3.0 [id J]
        """
    )


def test_debugprint_blockwise_opfromgraph():
    x, y, v = dmatrix("x"), dmatrix("y"), dvector("v")
    op = OpFromGraph([v], [v + 1], name="inner")
    blockwise = Blockwise(op, signature="(t)->(t)")
    out = blockwise(x) + blockwise(y)
    assert debugprint(out, file="str") == dedent(
        """\
        Add [id A]
         ├─ Blockwise{inner{inline=False}, (t)->(t)} [id B]
         │  └─ x [id C]
         └─ Blockwise{inner{inline=False}, (t)->(t)} [id D]
            └─ y [id E]

        Inner graphs:

        Blockwise{inner{inline=False}, (t)->(t)} [id B, D]
         ← inner{inline=False} [id F]
            └─ <Vector(float64, shape=(?,))> [id G]

        inner{inline=False} [id F]
         ← Add [id H]
            ├─ i0 [id I]
            └─ ExpandDims{axis=0} [id J]
               └─ 1.0 [id K]
        """
    )


def test_debugprint_blockwise_scan():
    x, v = dmatrix("x"), dvector("v")
    scan_out = pytensor.scan(
        lambda s: s + 1, sequences=[v], name="inner", return_updates=False
    )
    n = lvector("n")
    out = Blockwise(scan_out.owner_op, signature="(),(t),()->(t)")(n, x, n)
    assert debugprint(out, file="str") == dedent(
        """\
        Blockwise{Scan{inner, while_loop=False, inplace=none}, (),(t),()->(t)} [id A]
         ├─ n [id B]
         ├─ x [id C]
         └─ n [id B]

        Inner graphs:

        Blockwise{Scan{inner, while_loop=False, inplace=none}, (),(t),()->(t)} [id A]
         ← Scan{inner, while_loop=False, inplace=none} [id D]
            ├─ <Scalar(int64, shape=())> [id E]
            ├─ <Vector(float64, shape=(?,))> [id F]
            └─ <Scalar(int64, shape=())> [id G]

        Scan{inner, while_loop=False, inplace=none} [id D]
         ← Add [id H]
            ├─ i0 [id I] -> [id F]
            └─ 1.0 [id J]
        """
    )


def test_debugprint_inner_graph_shared():
    """Inner-graph `Op`s that compare equal share a single printed body, whose
    header lists every node id it applies to (deduped, instead of one body per
    occurrence)."""
    x = dvector("x")

    def relu_ofg():
        i = dvector("i")
        return OpFromGraph([i], [maximum(i, 0)], inline=False, name="Relu")

    # `a` and `b` use distinct-but-equal OFG instances (identical inner graph);
    # `c` uses a structurally different OFG.
    a = relu_ofg()(x)
    b = relu_ofg()(a)
    out = OpFromGraph([x], [x + 1], inline=False, name="AddOne")(b)

    lines = debugprint(out, file="str").split("\n")

    exp_res = """AddOne{inline=False} [id A]
 └─ Relu{inline=False} [id B]
    └─ Relu{inline=False} [id C]
       └─ x [id D]

Inner graphs:

AddOne{inline=False} [id A]
 ← Add [id E]
    ├─ i0 [id F]
    └─ ExpandDims{axis=0} [id G]
       └─ 1.0 [id H]

Relu{inline=False} [id B, C]
 ← Maximum [id I]
    ├─ i0 [id F]
    └─ ExpandDims{axis=0} [id J]
       └─ 0.0 [id K]
    """

    for exp_line, res_line in zip(exp_res.split("\n"), lines, strict=True):
        assert exp_line.strip() == res_line.strip()

    def add_one_composite():
        xs = float64("xs")
        return Composite([xs], [xs + 1.0])

    d = Elemwise(add_one_composite())(x)
    e = Elemwise(add_one_composite())(d)

    lines = debugprint(e, file="str").split("\n")

    exp_res = """Composite{(i0 + 1.0)} [id A]
 └─ Composite{(i0 + 1.0)} [id B]
    └─ x [id C]

Inner graphs:

Composite{(i0 + 1.0)} [id A, B]
 ← add [id D]
    ├─ i0 [id E]
    └─ 1.0 [id F]
    """

    for exp_line, res_line in zip(exp_res.split("\n"), lines, strict=True):
        assert exp_line.strip() == res_line.strip()

    # An Op that only appears nested inside other inner graphs is still
    # discovered and printed in the "Inner graphs" section. Here both A and B
    # apply the same Relu to their (nominal) input, so global FrozenApply
    # interning collapses it to a single shared node, printed once.
    i1 = dvector("i")
    a_op = OpFromGraph([i1], [relu_ofg()(i1) + 1], inline=False, name="A")
    i2 = dvector("i")
    b_op = OpFromGraph([i2], [relu_ofg()(i2) * 2], inline=False, name="B")

    lines = debugprint(a_op(x) + b_op(x), file="str").split("\n")

    exp_res = """Add [id A]
 ├─ A{inline=False} [id B]
 │  └─ x [id C]
 └─ B{inline=False} [id D]
    └─ x [id C]

Inner graphs:

A{inline=False} [id B]
 ← Add [id E]
    ├─ Relu{inline=False} [id F]
    │  └─ i0 [id G]
    └─ ExpandDims{axis=0} [id H]
       └─ 1.0 [id I]

B{inline=False} [id D]
 ← Mul [id J]
    ├─ Relu{inline=False} [id F]
    │  └─ ···
    └─ ExpandDims{axis=0} [id K]
       └─ 2.0 [id L]

Relu{inline=False} [id F]
 ← Maximum [id M]
    ├─ i0 [id G]
    └─ ExpandDims{axis=0} [id N]
       └─ 0.0 [id O]
    """

    for exp_line, res_line in zip(exp_res.split("\n"), lines, strict=True):
        assert exp_line.strip() == res_line.strip()


def test_get_var_by_id():
    r1, r2 = MyVariable("v1"), MyVariable("v2")
    o1 = MyOp("op1")(r1, r2)
    o1.name = "o1"

    igo_in_1 = MyVariable("v4")
    igo_in_2 = MyVariable("v5")
    igo_out_1 = MyOp("op2")(igo_in_1, igo_in_2)
    igo_out_1.name = "igo1"

    igo = MyInnerGraphOp([igo_in_1, igo_in_2], [igo_out_1])

    r3 = MyVariable("v3")
    o2 = igo(r3, o1)

    res = get_node_by_id(o1, "blah")

    assert res is None

    res = get_node_by_id([o1, o2], "C")

    assert res == r2

    res = get_node_by_id([o1, o2], "F")

    exp_res = igo.fgraph.outputs[0].owner
    assert res == exp_res


def test_PatternPrinter():
    r1, r2 = MyVariable("1"), MyVariable("2")
    op1 = MyOp("op1")
    o1 = op1(r1, r2)
    o1.name = "o1"

    pprint = PPrinter()
    pprint.assign(op1, PatternPrinter(("|%(0)s - %(1)s|", -1000)))
    pprint.assign(lambda pstate, r: True, default_printer)

    res = pprint(o1)

    assert res == "|1 - 2|"


def test_Print(capsys):
    r"""Make sure that `Print` `Op`\s are present in compiled graphs with constant folding."""
    x = as_tensor_variable(1.0) * as_tensor_variable(3.0)
    print_op = Print("hello")
    x_print = print_op(x)

    # Just to be more sure that we'll have constant folding...
    mode = get_mode("FAST_RUN").including("topo_constant_folding")

    fn = pytensor.function([], x_print, mode=mode)

    nodes = fn.maker.fgraph.toposort()
    assert len(nodes) == 2
    assert nodes[0].op == print_op
    assert nodes[1].op == deep_copy_op

    fn()

    stdout, _stderr = capsys.readouterr()
    assert "hello" in stdout


def test_summary_with_profile_optimizer():
    with config.change_flags(profile_optimizer=True):
        f = pytensor.function(inputs=[], outputs=[], profile=True)

    s = StringIO()
    f.profile.summary(file=s)
    assert "Rewriter Profile" in s.getvalue()


@pytest.mark.skipif(
    importlib.util.find_spec("rich") is None, reason="rich is not installed"
)
class TestDebugprintRich:
    """Tests for debugprint(..., file="rich").

    We test PyTensor's tree-building contract only — not Rich's rendering.
    Rich's own test suite covers rendering; our job is to verify that we
    construct the right tree structure and don't crash on various graph shapes.
    """

    def test_return_type(self):
        from rich.tree import Tree

        x = dvector("x")
        tree = debugprint(x.sum(), file="rich")
        assert isinstance(tree, Tree)

    def test_single_output_has_one_child(self):
        # One output variable → the hidden root should have exactly one child.
        x = dvector("x")
        tree = debugprint(x.sum(), file="rich")
        assert len(tree.children) == 1

    def test_multiple_outputs_have_multiple_children(self):
        # Two output variables → the hidden root has two children.
        x = dvector("x")
        mean = x.mean()
        std = x.std()
        tree = debugprint([mean, std], file="rich")
        assert len(tree.children) == 2

    def test_linear_graph(self):
        # sum(x * 2): root → sum_node → mul_node → [x_leaf, 2_leaf]
        x = dvector("x")
        y = (x * 2).sum()
        tree = debugprint(y, file="rich")
        sum_node = tree.children[0]
        mul_node = sum_node.children[0]
        assert len(mul_node.children) == 2

    def test_named_var(self):
        # Named intermediate: the label of the mul node contains its name.
        x = dvector("x")
        y = x * 2
        y.name = "doubled"
        tree = debugprint(y.sum(), file="rich")
        mul_node = tree.children[0].children[0]
        assert "doubled" in str(mul_node.label)

    def test_dag_shared_leaf(self):
        # x + x: the add node has two children, both representing x.
        x = dvector("x")
        tree = debugprint(x + x, file="rich")
        add_node = tree.children[0]
        assert len(add_node.children) == 2

    def test_diamond_dag(self):
        # (x*2) + (x+1): add has two children; each has x as a child,
        # but the second occurrence of x is a repeat (still a child node).
        x = dvector("x")
        a = x * 2
        b = x + 1
        tree = debugprint(a + b, file="rich")
        add_node = tree.children[0]
        assert len(add_node.children) == 2
        # Each branch (mul, add) has x as a child.
        assert len(add_node.children[0].children) >= 1
        assert len(add_node.children[1].children) >= 1

    def test_depth_limit(self):
        # depth=1: the root op node is present but its inputs are not expanded.
        x = dvector("x")
        y = (x * 2).sum()
        tree = debugprint(y, depth=1, file="rich")
        sum_node = tree.children[0]
        assert len(sum_node.children) == 0

    def test_stop_on_name(self):
        # stop_on_name=True: traversal stops when it hits the named leaf x,
        # so the mul node's child (x) has no further children.
        x = dvector("x")
        x.name = "x"
        tree = debugprint((x * 2).sum(), stop_on_name=True, file="rich")
        sum_node = tree.children[0]
        mul_node = sum_node.children[0]
        x_node = mul_node.children[0]
        assert len(x_node.children) == 0

    def test_print_type(self):
        # print_type=True: the type annotation appears in the root op's label.
        x = dvector("x")
        tree = debugprint(x.sum(), print_type=True, file="rich")
        sum_node = tree.children[0]
        assert "<" in str(sum_node.label)

    def test_function_graph(self):
        # FunctionGraph: one output → one child under the hidden root.
        from pytensor.graph.fg import FunctionGraph

        x = dvector("x")
        y = x.sum()
        fg = FunctionGraph([x], [y])
        tree = debugprint(fg, file="rich")
        assert len(tree.children) == 1

    def test_inner_graph_op(self):
        # HasInnerGraph op: root has two children — the op node and the
        # "Inner graphs:" section. The op node has the two outer inputs as children.
        igo_in_1, igo_in_2 = MyVariable("x"), MyVariable("y")
        igo_out = MyOp("op")(igo_in_1, igo_in_2)
        op = MyInnerGraphOp([igo_in_1, igo_in_2], [igo_out])
        a, b = MyVariable("a"), MyVariable("b")
        out = op(a, b)
        tree = debugprint(out, file="rich")
        assert len(tree.children) == 2  # op node + "Inner graphs:" section
        op_node = tree.children[0]
        assert len(op_node.children) == 2

    def test_opfromgraph_expands_inner_graph(self):
        # OpFromGraph should produce an "Inner graphs:" section as a second
        # top-level child of the hidden root, matching the text renderer.
        x = dvector("x")
        out = OpFromGraph([x], [x.std()])(x)
        tree = debugprint(out, file="rich")
        # root child 0: the op node; root child 1: "Inner graphs:" section
        assert len(tree.children) == 2
        inner_section = tree.children[1]
        assert len(inner_section.children) >= 1

    def test_lazy_ifelse_expands_both_branches(self):
        c, x = iscalar("c"), dvector("x")
        nested = OpFromGraph([x], [x * 2], name="nested")
        true_branch = OpFromGraph([x], [nested(x)])
        false_branch = OpFromGraph([x], [x * 3])
        op = LazyIfElse(true_branch, false_branch, [x.type])
        tree = debugprint(op(c, x), file="rich")
        inner_section = tree.children[1]
        lazy_tree = inner_section.children[0]
        assert [str(child.label) for child in lazy_tree.children] == [
            "true_branch:",
            "false_branch:",
        ]
        # An OFG nested inside the true graph still gets its own inner body.
        assert any("nested" in str(child.label) for child in inner_section.children[1:])

    def test_inner_graph_header_is_bold(self):
        # The "Inner graphs:" header should be bold.
        x = dvector("x")
        out = OpFromGraph([x], [x.std()])(x)
        tree = debugprint(out, file="rich")
        inner_section = tree.children[1]
        assert "bold" in str(inner_section.label), (
            f"'Inner graphs:' header should have bold markup, got: {inner_section.label!r}"
        )

    def test_repeated_node_no_duplication(self):
        # The second occurrence of a shared node shows its colored label with
        # ··· as a child — no full subtree expansion.
        x = dvector("x")
        shared = x * 2
        tree = debugprint(shared + shared, file="rich")
        add_node = tree.children[0]
        # The add has two children: canonical Mul (full subtree) and repeat Mul (··· child)
        assert len(add_node.children) == 2
        repeat_entry = add_node.children[1]
        assert "···" not in str(repeat_entry.label), (
            f"Repeat entry label should be the node label, not ···: {repeat_entry.label!r}"
        )
        assert len(repeat_entry.children) == 1, (
            f"Repeat entry should have exactly one child (···), got: {repeat_entry.children}"
        )
        sentinel = repeat_entry.children[0]
        assert "···" in str(sentinel.label), (
            f"Expected '···' as child of repeat entry, got: {sentinel.label!r}"
        )
        assert len(sentinel.children) == 0, "··· should be a leaf"

    def test_repeated_nodes_same_color(self):
        # The canonical label, the repeat entry label, and the ··· sentinel
        # should all share the same color.
        x = dvector("x")
        shared = x * 2
        tree = debugprint(shared + shared, file="rich")
        add_node = tree.children[0]
        canonical_mul = add_node.children[0]
        repeat_entry = add_node.children[1]
        sentinel = repeat_entry.children[0]
        color_re = re.compile(r"\[(\w+)\]")
        canonical_colors = color_re.findall(str(canonical_mul.label))
        repeat_colors = color_re.findall(str(repeat_entry.label))
        sentinel_colors = color_re.findall(str(sentinel.label))
        assert canonical_colors, "canonical shared node should have a color tag"
        assert repeat_colors, (
            f"repeat entry should have a color tag, got: {repeat_entry.label!r}"
        )
        assert sentinel_colors, (
            f"sentinel should have a color tag, got: {sentinel.label!r}"
        )
        assert canonical_colors[0] == repeat_colors[0] == sentinel_colors[0], (
            f"canonical, repeat entry, and sentinel should share the same color: "
            f"{canonical_colors[0]!r}, {repeat_colors[0]!r}, {sentinel_colors[0]!r}"
        )

    def test_two_distinct_shared_nodes_get_different_colors(self):
        # Two independently shared nodes should each get a distinct color so
        # they can be visually distinguished from one another.
        x = dvector("x")
        a = x * 2
        b = x + 1
        tree = debugprint((a + b) + (a - b), file="rich")
        # Walk the tree and collect all color tags used on colored nodes.
        color_re = re.compile(r"\[(\w+)\]")

        def collect_colors(node):
            colors = set()
            m = color_re.findall(str(node.label))
            if m:
                colors.add(m[0])
            for child in node.children:
                colors |= collect_colors(child)
            return colors

        colors = collect_colors(tree)
        # Both shared nodes must have been assigned a color, and they must differ.
        assert len(colors) >= 2, (
            f"Expected at least 2 distinct colors for 2 shared nodes, got: {colors}"
        )

    def test_markup_escaping(self):
        # If a variable name or op contains Rich markup delimiters like [ or ],
        # the label must be escaped so rendering does not raise.
        x = dvector("x")
        y = x * 2
        y.name = "result[0]"  # square brackets would break Rich markup if unescaped
        tree = debugprint(y.sum(), file="rich")
        # Verify the name is present in the label (escaped form is still readable).
        mul_node = tree.children[0].children[0]
        assert "result" in str(mul_node.label)
        # Verify Rich can render the tree without raising a markup error.
        from rich.console import Console

        buf = io.StringIO()
        console = Console(file=buf, highlight=False)
        console.print(tree)  # raises MarkupError if escaping is broken

    def test_deep_shared_node_sentinel_depth(self):
        # A shared node at depth > 1 should show its colored label with ···
        # as a child at the correct depth in the tree.
        x = dvector("x")
        shared = x * 2  # will appear at depth 2 (grandchild of add)
        out = shared.sum() + shared.mean()
        tree = debugprint(out, file="rich")
        add_node = tree.children[0]
        # Second branch is mean (True_div); its Sum child has the repeat entry.
        mean_node = add_node.children[1]  # True_div 'mean'
        sum_under_mean = mean_node.children[0]  # Sum
        repeat_entry = sum_under_mean.children[0]  # colored repeat entry
        assert len(repeat_entry.children) == 1, (
            f"Repeat entry should have exactly one child (···), got: {repeat_entry.children}"
        )
        sentinel = repeat_entry.children[0]
        assert "···" in str(sentinel.label), (
            f"Expected ··· as child of repeat entry, got: {sentinel.label!r}"
        )
        assert len(sentinel.children) == 0, "··· should be a leaf"

    def test_shared_node_colored_across_outputs(self):
        # A node shared between two separate outputs should produce a colored
        # canonical label in the first subtree and a colored ··· sentinel in the
        # second, since node_colors spans all outputs.
        x = dvector("x")
        shared = x * 2
        tree = debugprint([shared.sum(), shared.mean()], file="rich")

        def find_sentinel_and_colored(node):
            results = []
            label = str(node.label)
            if re.search(r"\[(\w+)\]", label) or "···" in label:
                results.append(label)
            for child in node.children:
                results.extend(find_sentinel_and_colored(child))
            return results

        found = find_sentinel_and_colored(tree)
        # At minimum: one colored canonical Mul and one ··· sentinel
        colored = [l for l in found if re.search(r"\[(\w+)\]", l) and "···" not in l]
        sentinels = [l for l in found if "···" in l]
        assert colored, "canonical shared node should be colored"
        assert sentinels, "second occurrence should produce a ··· sentinel"


def test_iter_graph_nodes_stable_keys():
    """Keys are first-visit order, shared across occurrences."""
    x, y = dvector("x"), dvector("y")
    u = x * y
    records = list(iter_graph_nodes(u + u))

    by_var = {}
    for r in records:
        by_var.setdefault(r.var, set()).add(r.key)
        if r.var.owner is not None:
            assert r.owner_key is not None
        else:
            assert r.owner_key is None

    # Four distinct variables, keys assigned in first-visit order:
    # Add, Mul (u), x, y
    assert sorted(k for keys in by_var.values() for k in keys) == [
        "n0",
        "n1",
        "n2",
        "n3",
    ]
    # u is yielded twice as a label record (two input slots of Add),
    # plus once as a "···" sentinel for the second slot
    assert sum(r.var is u and not r.is_repeat for r in records) == 2


def test_iter_graph_nodes_owner_key_multi_output():
    """Outputs of one Apply share owner_key; leaves have none."""
    x = matrix("x")
    sign, logabsdet = slogdet(x)

    (sign_rec,) = [r for r in iter_graph_nodes(sign) if r.var is sign]
    (logabsdet_rec,) = [r for r in iter_graph_nodes(logabsdet) if r.var is logabsdet]
    assert sign_rec.owner_key is not None
    assert logabsdet_rec.owner_key == sign_rec.owner_key


def test_graph_model_reconstructs_dag():
    """Reference resolution reproduces the exact DAG edge set."""
    x, y = dvector("x"), dvector("y")
    u = x * y
    sign, _ = slogdet(matrix("m"))
    outputs = [u + u, sign]

    model = build_graph_model(outputs)
    nodes = model.flattened()
    key2var = {}
    node_keys: dict = {}
    owner_keys: dict = {}
    for out in outputs:
        for r in iter_graph_nodes(out, node_keys=node_keys, owner_keys=owner_keys):
            key2var[r.key] = r.var

    # Repeat occurrences share the key of the canonical occurrence, which
    # keeps its expanded children in the flattened table
    diamond_root = model.roots[0]
    canonical, mul_ref = diamond_root.children
    assert mul_ref.key == canonical.key
    assert mul_ref.is_reference
    assert nodes[mul_ref.key]["children"]

    def resolve(entry):
        if entry.get("reference") and entry["kind"] == "node":
            # Resolve to the canonical expansion of the same owner
            owner = entry["owner_key"]
            canonical_entry = next(
                e
                for e in nodes.values()
                if not e.get("reference") and e["owner_key"] == owner
            )
            return canonical_entry["children"]
        return entry["children"]

    edges = set()
    for key, entry in nodes.items():
        for child in resolve(entry):
            edges.add((id(key2var[key]), id(key2var[child])))

    ground_truth = set()
    for out in outputs:
        for r in iter_graph_nodes(out, node_keys=node_keys, owner_keys=owner_keys):
            if r.var.owner is None:
                continue
            for inp in r.var.owner.inputs:
                ground_truth.add((id(r.var), id(inp)))

    assert edges == ground_truth


def test_graph_model_deterministic():
    """Two independent builds give identical dumps (golden-file proxy)."""
    x = dvector("x")
    a, b = scalars("a", "b")
    ofg = OpFromGraph([a, b], [a + b, a * b])
    z0, z1 = ofg(x.sum(), x.sum())
    graph = z0 + z1

    dumps = [
        json.dumps(build_graph_model(graph, print_type=True).flattened(), indent=2)
        for _ in range(2)
    ]
    assert dumps[0] == dumps[1]


def test_graph_model_multi_output_and_inner_graphs():
    """Outputs of one Apply share owner_key; inner graphs back-link to them."""
    x = dvector("x")
    a, b = scalars("a", "b")
    ofg = OpFromGraph([a, b], [a + b, a * b])
    z0, z1 = ofg(x.sum(), x.sum())
    graph = z0 + z1

    model = build_graph_model(graph)
    nodes = model.flattened()

    # Both outputs of the OpFromGraph Apply share their owner_key
    ofg_entries = [e for e in nodes.values() if e.get("op_type") == "OpFromGraph"]
    assert len(ofg_entries) == 2
    z0_entry = next(e for e in ofg_entries if not e.get("reference"))
    z1_entry = next(e for e in ofg_entries if e.get("reference"))
    assert z0_entry["owner_key"] == z1_entry["owner_key"]

    # The inner graph links back to the outer node
    assert len(model.inner_graphs) == 1
    (header,) = model.inner_graphs
    assert header.meta["outer_node"] == z0_entry["key"]
    # Inner outputs appear as children of the header
    assert len(header.children) == 2
    assert header.children[0].label.startswith("Add")


def test_graph_model_depth():
    """Depth limits propagate to the model."""
    x = dvector("x")
    model = build_graph_model(x * x + x, depth=1)
    (root,) = model.roots
    assert root.children == []


def test_graph_model_structured_meta():
    """Consumers can group by op type and dtype without parsing reprs."""
    x = dvector("x")
    sign, _ = slogdet(matrix("m"))
    model = build_graph_model([x * x + x, sign])

    nodes = model.flattened()
    by_op_type = {}
    by_op = {}
    for entry in nodes.values():
        if entry["kind"] == "node":
            by_op_type.setdefault(entry["op_type"], []).append(entry)
            by_op.setdefault(entry["op"], []).append(entry)
            assert entry["dtype"] == "float64"

    # Coarse families: Elemwise for the vector ops, Blockwise for Det
    assert {"Elemwise", "Blockwise"} == set(by_op_type)
    # Specific ops, without parsing the repr
    assert {"Add", "Mul"} <= set(by_op)


def test_graph_model_shared_keys():
    """Shared registries keep node identity across separate builds."""
    x = dvector("x")
    node_keys: dict = {}
    first = build_graph_model(x + 1, node_keys=node_keys)
    second = build_graph_model(x * 2, node_keys=node_keys)

    first_flat, second_flat = first.flattened(), second.flattened()
    x_key = next(k for k, e in first_flat.items() if e["name"] == "x")
    # Surviving variables keep their keys across builds
    assert second_flat[x_key]["name"] == "x"
    # A fresh registry would re-assign by traversal position
    fresh = build_graph_model(2 * x)
    fresh_key = next(k for k, e in fresh.flattened().items() if e["name"] == "x")
    assert fresh_key != x_key
