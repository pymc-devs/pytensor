"""Pretty printers for tensor expressions, registered after the tensor Ops are loaded."""

from pytensor.graph.basic import Variable
from pytensor.printing import (
    FunctionPrinter,
    OperatorPrinter,
    PatternPrinter,
    Printer,
    latex_pprint,
    pprint,
)
from pytensor.tensor import math as ptm
from pytensor.tensor.basic import (
    Join,
    MakeVector,
    MakeVectorPrinter,
    get_underlying_scalar_constant_value,
    switch,
)
from pytensor.tensor.blockwise import Blockwise
from pytensor.tensor.elemwise import DimShuffle
from pytensor.tensor.extra_ops import CumOp
from pytensor.tensor.linalg import Cholesky, Solve, SolveTriangular
from pytensor.tensor.signal.conv import Convolve1d, Convolve2d
from pytensor.tensor.special import LogSumExp, Softmax


class BlockwisePrinter(Printer):
    """Delegate to core printers whose notation is independent of batch axes."""

    def __init__(self, core_types):
        self.core_types = core_types

    def matches(self, pstate, var):
        op = var.owner_op
        return isinstance(op, Blockwise) and type(op.core_op) in self.core_types

    def process(self, output, pstate):
        core = output.owner_op.core_op
        printers = pstate.pprinter.printers_dict
        return printers.get(core, printers[type(core)]).process(output, pstate)


def matvec_inputs(product, pstate):
    """Recognize a matrix times a column just before the final axis is squeezed."""
    if pstate.is_named_leaf(product):
        return None
    match product.owner_op_and_inputs:
        case (ptm.Dot() | Blockwise(ptm.Dot()), matrix, column):
            pass
        case _:
            return None

    # Blockwise may pad the column on the left to match the matrix's batch rank.
    while not pstate.is_named_leaf(column):
        match column.owner_op_and_inputs:
            case (DimShuffle(is_left_expand_dims=True), inner):
                column = inner
            case (DimShuffle(is_right_expand_dims=True, augment=(_,)), vector):
                return matrix, vector
            case _:
                break
    return None


class PowerPrinter(Printer):
    def __init__(self, latex):
        self.latex = latex

    def process(self, output, pstate):
        if output in pstate.memo:
            return pstate.memo[output]
        base, *exponent = output.owner.inputs
        x = pstate.pprinter.process(base, pstate)
        y = pstate.pprinter.process(exponent[0], pstate) if exponent else "2"
        # TeX braces group the base without displaying parentheses.
        if x.startswith("-") or (self.latex and x[:1].isdigit() and "10^{" in x):
            x = f"({x})"
        pstate.memo[output] = rf"{{{x}}}^{{{y}}}" if self.latex else f"({x} ** {y})"
        return pstate.memo[output]


class AxisPrinter(Printer):
    def __init__(self, name, latex):
        self.name = name
        self.latex = latex

    def process(self, output, pstate):
        op, *inputs = output.owner_op_and_inputs
        args = ", ".join(pstate.pprinter.process(i, pstate) for i in inputs)
        name = self.name
        if isinstance(op, CumOp):
            name = "cumsum" if op.mode == "add" else "cumprod"
        if not self.latex:
            return f"{name}({args}, axis={op.axis})"
        symbol = name if name.startswith("\\") else rf"\operatorname{{{name}}}"
        if op.axis is not None:
            axes = op.axis if isinstance(op.axis, tuple) else (op.axis,)
            symbol += "_{" + ", ".join(map(str, axes)) + "}"
        return rf"{symbol}\left({args}\right)"


class TriangularPrinter(Printer):
    def __init__(self, latex):
        self.latex = latex

    def process(self, output, pstate):
        op = output.owner_op
        if isinstance(op, Blockwise):
            op = op.core_op
        args = [pstate.pprinter.process(x, pstate) for x in output.owner.inputs]
        if isinstance(op, Cholesky):
            name = "chol" if op.lower else "chol_upper"
        else:
            name = "solve_triangular"
            options = f"lower={op.lower}"
            if op.unit_diagonal:
                options += ", unit_diagonal=True"
            args.append(
                rf"\text{{{options.replace('_', r'\_')}}}" if self.latex else options
            )
        if self.latex:
            name = rf"\operatorname{{{name.replace('_', r'\_')}}}"
        return f"{name}({', '.join(args)})"


class ConvolutionPrinter(Printer):
    def __init__(self, latex):
        self.latex = latex

    def process(self, output, pstate):
        x, k, full = output.owner.inputs
        a = pstate.pprinter.process(x, pstate)
        b = pstate.pprinter.process(k, pstate)
        flag = get_underlying_scalar_constant_value(
            full, elemwise=False, raise_not_constant=False
        )
        if isinstance(flag, Variable):
            mode = pstate.pprinter.process(full, pstate)
            name = r"\operatorname{convolve}" if self.latex else "convolve"
            return f"{name}({a}, {b}, full={mode})"
        mode = "full" if flag else "valid"
        if self.latex:
            return rf"({a} \ast_{{\mathrm{{{mode}}}}} {b})"
        return f"convolve({a}, {b}, mode='{mode}')"


for printer, latex in ((pprint, False), (latex_pprint, True)):
    for op in (ptm.pow, ptm.sqr):
        printer.assign(op, PowerPrinter(latex))
    for op, plain, tex in (
        (ptm.lt, "<", "<"),
        (ptm.le, "<=", r"\le"),
        (ptm.gt, ">", ">"),
        (ptm.ge, ">=", r"\ge"),
        (ptm.eq, "==", "="),
        (ptm.neq, "!=", r"\ne"),
    ):
        printer.assign(op, OperatorPrinter(tex if latex else plain, -3))
    for op, name in (
        (Softmax, "softmax"),
        (LogSumExp, "logsumexp"),
        (CumOp, "cumsum"),
        (Join, "join"),
    ):
        printer.assign(op, AxisPrinter(name, latex))
    triangular = TriangularPrinter(latex)
    convolution = ConvolutionPrinter(latex)
    core_printers = {
        ptm.Dot: OperatorPrinter(r"\times" if latex else "@", -1, "left"),
        Cholesky: triangular,
        SolveTriangular: triangular,
        Solve: FunctionPrinter([r"\operatorname{solve}" if latex else "solve"]),
        Convolve1d: convolution,
        Convolve2d: convolution,
    }
    for core_type, core_printer in core_printers.items():
        printer.assign(core_type, core_printer)
    blockwise = BlockwisePrinter(frozenset(core_printers))
    printer.assign(blockwise.matches, blockwise)


for op, symbol in (
    (ptm.Sum, r"\sum"),
    (ptm.Prod, r"\prod"),
    (ptm.Max, r"\max"),
    (ptm.Min, r"\min"),
):
    latex_pprint.assign(op, AxisPrinter(symbol, latex=True))

pprint.assign(switch, PatternPrinter("(%(1)s if %(0)s else %(2)s)"))
latex_pprint.assign(
    switch,
    PatternPrinter(
        r"\begin{cases}%(1)s & \text{if } %(0)s \\ %(2)s & \text{otherwise}\end{cases}"
    ),
)
latex_pprint.assign(MakeVector, MakeVectorPrinter())
latex_pprint.assign(ptm.sigmoid, FunctionPrinter([r"\sigma"]))
latex_pprint.assign(ptm.gammaln, FunctionPrinter([r"\log\Gamma"]))
latex_pprint.assign(ptm.add, OperatorPrinter("+", -2, "either"))
latex_pprint.assign(ptm.mul, OperatorPrinter(r"\cdot", -1, "either"))
latex_pprint.assign(ptm.sub, OperatorPrinter("-", -2, "left"))
latex_pprint.assign(ptm.neg, OperatorPrinter("-", 0, "either"))
latex_pprint.assign(ptm.true_div, PatternPrinter(r"\frac{%(0)s}{%(1)s}"))
latex_pprint.assign(
    ptm.int_div, PatternPrinter(r"\left\lfloor\frac{%(0)s}{%(1)s}\right\rfloor")
)
latex_pprint.assign(ptm.mod, OperatorPrinter(r"\bmod", -1, "left"))
latex_pprint.assign(ptm.abs, PatternPrinter(r"\left|%(0)s\right|"))
latex_pprint.assign(ptm.sqrt, PatternPrinter(r"\sqrt{%(0)s}"))
for _op in (
    ptm.exp,
    ptm.log,
    ptm.sin,
    ptm.cos,
    ptm.tan,
    ptm.sinh,
    ptm.cosh,
    ptm.tanh,
    ptm.arcsin,
    ptm.arccos,
    ptm.arctan,
):
    latex_pprint.assign(_op, FunctionPrinter(["\\" + str(_op).lower()]))
