"""Define new Ops from existing Ops"""

from __future__ import annotations

import contextvars
import enum
import warnings
from collections.abc import Callable, Sequence
from copy import copy
from functools import partial

from pytensor.compile.inner_function import HasInnerFunction
from pytensor.compile.sharedvalue import SharedVariable
from pytensor.gradient import DisconnectedType, disconnected_type, grad, pushforward
from pytensor.graph.basic import (
    Apply,
    Constant,
    NominalVariable,
    Variable,
)
from pytensor.graph.features import op_view_parents, view_feature
from pytensor.graph.fg import FrozenFunctionGraph, FunctionGraph
from pytensor.graph.null_type import NullType
from pytensor.graph.op import Op, io_connection_pattern
from pytensor.graph.replace import clone_replace
from pytensor.graph.traversal import graph_inputs
from pytensor.graph.utils import MissingInputError
from pytensor.tensor.shape import Shape_i


def infer_shape(outs, inputs, input_shapes):
    """Compute the shape of the outputs given the shape of the inputs of a PyTensor graph."""
    from pytensor.tensor.rewriting.shape import ShapeFeature

    for inp, inp_shp in zip(inputs, input_shapes, strict=True):
        if inp_shp is not None and len(inp_shp) != inp.type.ndim:
            assert len(inp_shp) == inp.type.ndim

    shape_feature = ShapeFeature()
    output_shapes = [shape_feature.shape_tuple(o) for o in outs]

    # Shape expressions for root inputs are Shape_i(inp, i).
    # Replace those with the caller-provided input_shapes.
    replacements = {}
    for inp, shp in zip(inputs, input_shapes, strict=True):
        if shp is None:
            continue
        per_dim = shape_feature._shape_i_cache.get(inp)
        if per_dim is None:
            continue
        for i, s in enumerate(shp):
            cached = per_dim.get(i)
            if cached is not None:
                replacements[cached] = s

    flat = [s for tup in output_shapes if tup is not None for s in tup]
    flat_replaced = clone_replace(flat, replace=replacements)
    result = []
    idx = 0
    for tup in output_shapes:
        if tup is None:
            result.append(None)
        else:
            result.append(tuple(flat_replaced[idx : idx + len(tup)]))
            idx += len(tup)
    return result


def construct_nominal_fgraph(
    inputs: Sequence[Variable],
    outputs: Sequence[Variable],
    *,
    replace: dict[Variable, Variable] | None = None,
) -> FunctionGraph:
    """Construct an inner-`FunctionGraph` with ordered nominal inputs.

    Raises ``MissingInputError`` if ``outputs`` implicitly depend on a variable
    that is neither a `Constant` nor listed in ``inputs`` (including shared
    variables, which must be passed explicitly).

    ``replace`` folds an extra substitution into the same clone that nominalizes
    the inputs, so a caller can rewrite some leaves (e.g. a tensor into
    ``tensor_from_scalar`` of a scalar input) without a separate clone. Its keys
    are exempt from the missing-input check and its values may reference
    ``inputs``.
    """
    replace = replace or {}
    dummy_inputs = [inp.type() for inp in inputs]
    provided = set(inputs) | set(replace)
    for var in graph_inputs(outputs, provided):
        if var in provided or isinstance(var, Constant):
            continue
        if isinstance(var, SharedVariable):
            raise MissingInputError(
                f"Inner graph implicitly depends on shared variable {var}. "
                "Provide it explicitly in the 'inputs' list."
            )
        raise MissingInputError(f"NominalGraph is missing an input: {var}")

    input_to_dummy = dict(zip(inputs, dummy_inputs, strict=True))
    # ``replace`` values may reference ``inputs``; rewrite them onto the dummies
    # so the whole substitution happens in the single clone below.
    replacements = {
        k: clone_replace([v], replace=input_to_dummy)[0] for k, v in replace.items()
    }
    replacements.update(input_to_dummy)

    # ``outputs`` must be mutable ``Apply`` graphs; a caller holding a frozen
    # graph thaws it first (``FrozenFunctionGraph.unfreeze``).
    local_inputs = dummy_inputs
    local_outputs = clone_replace(outputs, replace=replacements)

    assert len(local_inputs) == len(inputs)
    assert len(local_outputs) == len(outputs)

    fgraph = FunctionGraph(local_inputs, local_outputs, clone=False)

    # The inputs need to be `NominalVariable`s so that we can merge
    # inner-graphs
    nominal_local_inputs = tuple(
        NominalVariable(n, var.type) for n, var in enumerate(local_inputs)
    )

    fgraph.replace_all(zip(local_inputs, nominal_local_inputs, strict=True))

    for i, inp in enumerate(fgraph.inputs):
        nom_inp = nominal_local_inputs[i]
        fgraph.inputs[i] = nom_inp
        fgraph.clients.pop(inp, None)
        fgraph.add_input(nom_inp)

    return fgraph


class Execution(enum.Enum):
    """Where a backend that compiles graphs compiles the nodes of an `OpFromGraph`'s
    inner graph (the LLVM backend). Backends that don't distinguish ways of running it
    ignore it.
    """

    #: All of them in one module, the graph's (the LLVM backend calls it a unit). The
    #: default for an OpFromGraph a backend runs.
    ONE_MODULE = "one_module"
    #: Each in a module of its own, which the graph's module calls (the program's graph,
    #: whose modules are compiled in parallel).
    MODULE_PER_NODE = "module_per_node"


class OpFromGraph(HasInnerFunction, Op):
    r"""Create an Op from inputs and outputs lists of variables.

    The signature is similar to :func:`pytensor.function` and the resulting Op's perform will do
    the same operation as ``pytensor.function(inputs, outputs, **kwargs)``.

    Does not support ``updates`` or ``givens``.

    .. TODO::
        - Add support for NullType and DisconnectedType when R_op supports them
        - Add optimization to removing unused inputs/outputs
        - Add optimization to work inplace on inputs when not inline

    Notes
    -----
    - Shared variables used in the inner graph must be passed explicitly as inputs; implicit
      capture raises ``MissingInputError``.
    - Unused inputs are supported (needed for gradient overrides).
    - Nested OpFromGraph is supported.
    - ``inline=True`` causes the Op's inner graph to be inlined during compilation, which gives
      better runtime optimization at the cost of compilation time. Currently only works with
      ``fast_compile`` or ``fast_run`` mode.
    - Override callables should be pure functions (no side effects). They are called once at the
      first call to L_op/R_op and converted to OpFromGraph instances. They are also called once at
      construction time with dummy inputs to build a frozen representation for equality comparison.
    - Two OpFromGraph instances with the same inner graph, overrides, and settings
      are considered equal. This allows the MergeOptimizer to deduplicate identical OpFromGraph
      nodes.

    Examples
    --------
    Basic usage:

    .. code-block:: python

        from pytensor import function, tensor as pt
        from pytensor.compile.builders import OpFromGraph

        x, y, z = pt.scalars("xyz")
        e = x + y * z
        op = OpFromGraph([x, y, z], [e])
        # op behaves like a normal pytensor op
        e2 = op(x, y, z) + op(z, y, x)
        fn = function([x, y, z], [e2])

    With a shared variable (passed explicitly as an input):

    .. code-block:: python

        import numpy as np
        import pytensor
        from pytensor import config, function, tensor as pt
        from pytensor.compile.builders import OpFromGraph

        x, y, z = pt.scalars("xyz")
        s = pytensor.shared(np.random.random((2, 2)).astype(config.floatX))
        e = x + y * z + s
        op = OpFromGraph([x, y, z, s], [e])
        e2 = op(x, y, z, s) + op(z, y, x, s)
        fn = function([x, y, z], [e2])

    Per-input L_op override:

    .. code-block:: python

        from pytensor import function, tensor as pt, grad
        from pytensor.compile.builders import OpFromGraph

        x, y, z = pt.scalars("xyz")
        e = x + y * z


        def rescale_dy(inps, outputs, out_grads):
            x, y, z = inps
            (g,) = out_grads
            return z * 2


        op = OpFromGraph(
            [x, y, z],
            [e],
            pullback=[None, rescale_dy, None],
        )
        e2 = op(x, y, z)
        dx, dy, dz = grad(e2, [x, y, z])
        fn = function([x, y, z], [dx, dy, dz])
        # the gradient wrt y is now doubled
        fn(2.0, 3.0, 4.0)  # [1., 8., 3.]
    """

    def __init__(
        self,
        inputs: list[Variable],
        outputs: list[Variable],
        *,
        inline: bool = False,
        execution: Execution | None = None,
        pullback: Callable | OpFromGraph | None = None,
        pushforward: Callable | OpFromGraph | None = None,
        lop_overrides: Callable | OpFromGraph | None = None,
        rop_overrides: Callable | OpFromGraph | None = None,
        connection_pattern: list[list[bool]] | None = None,
        strict: bool = False,
        name: str | None = None,
        destroy_map: dict[int, tuple[int, ...]] | None = None,
        fgraph: FunctionGraph | FrozenFunctionGraph | None = None,
        view_map: dict[int, tuple[int, ...]] | None = None,
        **kwargs,
    ):
        """
        Parameters
        ----------
        inputs : list of Variable
            The inputs to the graph.
        outputs : list of Variable
            The outputs to the graph.
        inline : bool, optional
            If True, the Op's inner graph is inlined during compilation. If False (default), a
            pre-compiled function is used instead.
        execution : Execution, optional
            For backends that compile graphs: where the nodes of the inner graph are
            compiled, ``ONE_MODULE`` or ``MODULE_PER_NODE``. ``None`` leaves it to the
            backend.
        pullback
            Overrides the :meth:`Op.pullback` (vector-Jacobian product) method.

            ``None``: Do not override, use the default :meth:`Op.pullback` result

            `OpFromGraph`: Override with another `OpFromGraph`, should
            accept inputs as the same order and types of ``inputs``,
            ``outputs`` and ``cotangents`` arguments as one would specify in
            :meth:`Op.pullback`.

            `callable`: Should take three args: ``inputs``, ``outputs`` and ``cotangents``.
            Each argument is expected to be a list of :class:`Variable`.
            Must return list of :class:`Variable`.

            ``list``: Each `OpFromGraph`/callable must return a single
            :class:`Variable`. Each list element corresponds to gradient of
            a specific input, length of list must be equal to number of inputs.

        pushforward
            Overrides the :meth:`Op.pushforward` (Jacobian-vector product) method.

            ``None``: Do not override, use the default :meth:`Op.pushforward` result

            `OpFromGraph`: Override with another `OpFromGraph`, should
            accept inputs as the same order and types of ``inputs`` and ``tangents``
            arguments as one would specify in :meth:`Op.pushforward`.

            `callable`: Should take two args: ``inputs`` and ``tangents``.
            Each argument is expected to be a list of :class:`Variable`.  Must
            return list of :class:`Variable`.

            ``list``:
            Each :class:`OpFromGraph`/callable must return a single
            :class:`Variable <pytensor.graph.basic.Variable>`. Each list element
            corresponds to a specific output of :meth:`Op.pushforward`, length of list
            must be equal to number of outputs.

            .. warning::

                pushforward is ignored when ``pytensor.gradient.pushforward`` is called with
                ``use_op_pushforward=False`` (the default). In that case the pullback is used
                twice to obtain a mathematically equivalent pushforward.

        lop_overrides
            .. deprecated:: Use ``pullback`` instead.

        rop_overrides
            .. deprecated:: Use ``pushforward`` instead.
        connection_pattern : list of list of bool, optional
            If provided, used as the connection pattern for this Op. Each inner list has one bool
            per output, and the outer list has one entry per input.
        strict : bool, optional
            Ignored. All variables needed to compute the inner graph must always be
            provided as explicit inputs; implicitly captured shared variables raise.
        name : str, optional
            A name for debugging purposes.
        fgraph : FunctionGraph or FrozenFunctionGraph, optional
            A prebuilt inner graph with the same input and output types as
            ``inputs`` and ``outputs``. Frozen graphs are reused directly;
            mutable graphs are frozen with their existing node ordering.
        **kwargs
            Additional arguments passed to :func:`pytensor.function`. Only used when
            ``inline=False``.
        """
        ignore_unused_inputs = kwargs.get("on_unused_input", False) == "ignore"
        if not ignore_unused_inputs and len(inputs) != len(set(inputs)):
            var_counts = {var: inputs.count(var) for var in inputs}
            duplicated_inputs = [var for var, count in var_counts.items() if count > 1]
            raise ValueError(
                f"The following variables were provided more than once as inputs to the OpFromGraph, resulting in an "
                f"invalid graph: {duplicated_inputs}. Use dummy variables or var.copy() to distinguish "
                f"variables when creating the OpFromGraph graph."
            )

        if not (isinstance(inputs, list) and isinstance(outputs, list)):
            raise TypeError("Inputs and outputs must be lists")

        for out in outputs:
            if not isinstance(out, Variable):
                raise TypeError(
                    f"Inputs and outputs must be Variable instances; got {out}"
                )

        if "updates" in kwargs or "givens" in kwargs:
            raise NotImplementedError("Updates and givens are not supported")

        self.is_inline = inline
        if execution is not None and not isinstance(execution, Execution):
            raise TypeError(
                f"execution must be an Execution or None, got {execution!r}"
            )
        self.execution = execution

        if fgraph is None:
            self.fgraph = FrozenFunctionGraph.from_io(inputs, outputs)
        elif isinstance(fgraph, FrozenFunctionGraph):
            self.fgraph = fgraph
        elif isinstance(fgraph, FunctionGraph):
            self.fgraph = fgraph.freeze()
        else:
            raise TypeError("fgraph must be a FunctionGraph or FrozenFunctionGraph")

        # `compile_kwargs` used to control how the inner graph was compiled.
        # That is now the job of the `ofg_inner_graph` rewrite (which
        # inherits the outer compilation), so they are deprecated AND ignored:
        # the inner function is compiled with default settings (see `fn`).
        # `on_unused_input` is exempt: tolerating unused inputs is now the
        # default behavior, so passing it is a harmless no-op (not warned).
        deprecated_kwargs = {k for k in kwargs if k != "on_unused_input"}
        if deprecated_kwargs:
            warnings.warn(
                "Passing `compile_kwargs` to `OpFromGraph` is deprecated and "
                "now ignored: the inner graph inherits the outer compilation. "
                f"Ignored: {sorted(deprecated_kwargs)}.",
                FutureWarning,
            )
        self.kwargs = kwargs
        self.input_types = [inp.type for inp in inputs]
        self.output_types = [out.type for out in outputs]

        if lop_overrides is not None:
            if pullback is not None:
                raise ValueError("lop_overrides and pullback are mutually exclusive")
            warnings.warn(
                "lop_overrides is deprecated in favor of pullback.",
                FutureWarning,
            )
            pullback = lop_overrides

        if rop_overrides is not None:
            if pushforward is not None:
                raise ValueError("rop_overrides and pushforward are mutually exclusive")
            warnings.warn(
                "rop_overrides is deprecated in favor of pushforward.",
                FutureWarning,
            )
            pushforward = rop_overrides

        self.pullback_overrides = pullback
        self.pushforward_overrides = pushforward
        # Dictionary where we cache OpFromGraph that represent the pullback
        # A distinct OpFromGraph is needed to represent each pattern of cotangents connection
        # It also returns a tuple that indicates which input_gradients are disconnected
        self._lop_op_cache: dict[tuple[bool, ...], Callable] = {}
        self._rop_op_cache: Callable | None = None

        self._connection_pattern = connection_pattern

        if name is not None:
            assert isinstance(name, str), "name must be None or string object"
        self.name = name
        self.destroy_map = destroy_map if destroy_map is not None else {}
        self.view_map = view_map if view_map is not None else {}

        self._frozen_lop = None
        self._frozen_rop = None
        # The shapes of the inner outputs, built by `infer_shape` on first use: per
        # output, its shape graph (None: no shape), and those graphs frozen
        self._inner_shape_template: list | None = None
        self._inner_shape_frozen: FrozenFunctionGraph | None = None

    # Thread-safe guard against infinite recursion when freezing overrides.
    # When True, __eq__ skips override comparison entirely.
    _freezing_overrides = contextvars.ContextVar(
        "OpFromGraph._freezing_overrides", default=False
    )

    @staticmethod
    def _freeze_override_to_fgraph(
        all_inputs: list[Variable], results: list[Variable]
    ) -> tuple[tuple[bool, ...], FrozenFunctionGraph | None]:
        """Build a FrozenFunctionGraph from override results, filtering out disconnected/null types."""
        pattern = tuple(
            isinstance(r.type, DisconnectedType | NullType) for r in results
        )
        connected = [
            r for r, is_disc in zip(results, pattern, strict=True) if not is_disc
        ]
        if not connected:
            return pattern, None
        return pattern, FrozenFunctionGraph.from_io(all_inputs, connected)

    def _freeze_override(self, override, make_dummy_args):
        """Freeze one override (lop/grad/rop) into a FrozenFunctionGraph."""
        if override is None:
            return None
        if isinstance(override, OpFromGraph):
            return override.fgraph

        all_inputs, callable_args = make_dummy_args()

        if isinstance(override, list):
            results = []
            for entry in override:
                if entry is None:
                    results.append(disconnected_type())
                elif isinstance(entry, Variable):
                    results.append(entry)
                elif callable(entry):
                    results.append(entry(*callable_args))
            return self._freeze_override_to_fgraph(all_inputs, results)

        return self._freeze_override_to_fgraph(all_inputs, override(*callable_args))

    def _ensure_frozen_overrides(self):
        if self._frozen_lop is not None or self._frozen_rop is not None:
            return

        lop = self.pullback_overrides
        rop = self.pushforward_overrides
        if lop is None and rop is None:
            return

        token = self._freezing_overrides.set(True)
        try:
            if lop is not None:

                def make_lop_args():
                    dummy_inputs = [t() for t in self.input_types]
                    dummy_outputs = [t() for t in self.output_types]
                    dummy_output_grads = [t() for t in self.output_types]
                    return dummy_inputs + dummy_outputs + dummy_output_grads, (
                        dummy_inputs,
                        dummy_outputs,
                        dummy_output_grads,
                    )

                self._frozen_lop = self._freeze_override(lop, make_lop_args)

            if rop is not None:

                def make_rop_args():
                    dummy_inputs = [t() for t in self.input_types]
                    dummy_eval_points = [t() for t in self.input_types]
                    return dummy_inputs + dummy_eval_points, (
                        dummy_inputs,
                        dummy_eval_points,
                    )

                self._frozen_rop = self._freeze_override(rop, make_rop_args)
        finally:
            self._freezing_overrides.reset(token)

    def __eq__(self, other):
        if self is other:
            return True
        if type(self) is not type(other):
            return False
        if (
            self.fgraph != other.fgraph
            or self.is_inline != other.is_inline
            or getattr(self, "execution", None) != getattr(other, "execution", None)
            or self.destroy_map != other.destroy_map
            or self.view_map != other.view_map
        ):
            return False
        # Identical override objects (e.g. a clone from ``clone_with_inner_graph``)
        # are equal without freezing, which would invoke callable overrides.
        if (
            self.pullback_overrides is other.pullback_overrides
            and self.pushforward_overrides is other.pushforward_overrides
        ):
            return True
        # When freezing overrides, skip override comparison to break infinite
        # recursion for self-referential overrides (e.g. Sylvester L_op).
        # The fgraph comparison above is sufficient for cache correctness
        # since overrides only affect gradient computation, not forward output.
        if self._freezing_overrides.get():
            return True
        self._ensure_frozen_overrides()
        other._ensure_frozen_overrides()
        return (
            self._frozen_lop == other._frozen_lop
            and self._frozen_rop == other._frozen_rop
        )

    def __hash__(self):
        return hash(
            (type(self), self.fgraph, self.is_inline, getattr(self, "execution", None))
        )

    def __str__(self):
        name = self.__class__.__name__ if self.name is None else self.name
        is_inline = self.is_inline
        execution = getattr(self, "execution", None)
        if execution is None:
            return f"{name}{{inline={is_inline}}}"
        return f"{name}{{inline={is_inline}, execution={execution.value}}}"

    def _combine_list_overrides(self, default_outs, custom_outs, callable_args):
        """Combines default and custom overrides into a single list of outputs."""
        default_out_iter = iter(default_outs)
        combined_outs = []
        for custom_out in custom_outs:
            if custom_out is None:
                combined_outs.append(next(default_out_iter))
            elif isinstance(custom_out, Variable):
                if not isinstance(custom_out.type, NullType | DisconnectedType):
                    raise ValueError(
                        f"Override list can only contain NullType or DisconnectedType Variable instances, got {custom_out.type}"
                    )
                combined_outs.append(custom_out)
            elif callable(custom_out):
                combined_outs.append(custom_out(*callable_args))
            else:
                raise ValueError(
                    f"Override list should contain None, Variable or callable, got {type(custom_out)}"
                )
        return combined_outs

    def _call_custom_override(self, op_overrides, callable_args, nout):
        """Calls custom override function and provides informative error messages."""
        if not callable(op_overrides):
            raise TypeError(
                f"L_op/R_op override should be None, a list or a Callable, got {type(op_overrides)}"
            )
        outputs = op_overrides(*callable_args)
        if not isinstance(outputs, list):
            raise TypeError(
                f"pullback/pushforward overriding function should return a list, got {type(outputs)}"
            )
        if len(outputs) != nout:
            raise ValueError(
                f"pullback/pushforward overriding function {self.pushforward_overrides} should return "
                f"a list of {nout} outputs, got {len(outputs)}"
            )
        return outputs

    @property
    def derivative_op_type(self):
        """Type used to wrap automatically constructed derivative graphs."""
        return OpFromGraph

    def _build_and_cache_lop_op(
        self, disconnected_output_grads: tuple[bool, ...]
    ) -> Callable:
        """Converts pullback_overrides from user supplied form to type(self) instance,
        specialized for the pattern of disconnected_output_grads.

        Results are cached in self._lop_op_cache
        """
        try:
            return self._lop_op_cache[disconnected_output_grads]
        except KeyError:
            pass

        # Differentiate a thawed copy of the inner graph so ``grad`` walks
        # mutable ``Apply`` nodes rather than the immutable ``FrozenApply`` nodes
        # of ``self.fgraph`` (whose tuple inputs/outputs break Ops that
        # concatenate them, e.g. ``Blockwise.pullback``).
        unfrozen_fgraph = self.fgraph.unfreeze()
        inner_inputs = list(unfrozen_fgraph.inputs)
        inner_outputs = list(unfrozen_fgraph.outputs)
        nin = len(inner_inputs)
        nout = len(inner_outputs)
        pullback_overrides = self.pullback_overrides

        if isinstance(pullback_overrides, OpFromGraph):
            self._lop_op_cache[disconnected_output_grads] = pullback_overrides
            pullback_overrides.kwargs["on_unused_input"] = "ignore"
            return pullback_overrides

        all_inner_outputs = [inner_out.copy() for inner_out in inner_outputs]
        all_output_grads = [
            disconnected_type() if disconnected else out_t()
            for out_t, disconnected in zip(
                self.output_types, disconnected_output_grads, strict=True
            )
        ]
        connected_inner_outputs = [
            inner_out
            for inner_out, disconnected in zip(
                all_inner_outputs, disconnected_output_grads, strict=True
            )
            if not disconnected
        ]
        connected_output_grads = [
            output_grad
            for output_grad, disconnected in zip(
                all_output_grads, disconnected_output_grads, strict=True
            )
            if not disconnected
        ]
        fn_grad = partial(
            grad,
            cost=None,
            disconnected_inputs="ignore",
            return_disconnected="disconnected",
            null_gradients="return",
            known_grads=dict(
                zip(connected_inner_outputs, connected_output_grads, strict=True)
            ),
        )

        callable_args = (
            inner_inputs,
            all_inner_outputs,
            all_output_grads,
        )

        # we need to convert _lop_op into an OfG instance
        if pullback_overrides is None:
            input_grads = fn_grad(wrt=inner_inputs)
        elif isinstance(pullback_overrides, list):
            custom_input_grads = pullback_overrides
            if len(custom_input_grads) != nin:
                raise ValueError(
                    f"Need to override {nin} gradients, got {len(custom_input_grads)}",
                    custom_input_grads,
                )
            # compute non-overriding downstream grads from upstreams grads
            # it's normal some input may be disconnected, thus the 'ignore'
            wrt = [
                lin
                for lin, gov in zip(inner_inputs, custom_input_grads, strict=True)
                if gov is None
            ]
            default_input_grads = fn_grad(wrt=wrt) if wrt else []
            input_grads = self._combine_list_overrides(
                default_input_grads, custom_input_grads, callable_args
            )
        else:
            input_grads = self._call_custom_override(
                pullback_overrides, callable_args, nin
            )

        # Filter out disconnected/null input generated from the inner graph grad
        # We append them in the outer wrapper function below
        connected_input_grads = [
            inp_grad
            for inp_grad in input_grads
            if not isinstance(inp_grad.type, DisconnectedType | NullType)
        ]
        lop_op = self.derivative_op_type(
            inputs=inner_inputs + all_inner_outputs + connected_output_grads,
            outputs=connected_input_grads,
            inline=self.is_inline,
            name=(None if self.name is None else f"{self.name}_LOp"),
            on_unused_input="ignore",
        )

        # Return a wrapper that combines connected and disconnected/null input gradients
        # And also filters out disconnected/null output gradients
        def wrapper(*inputs: Variable, **kwargs) -> list[Variable]:
            inputs, outputs, output_grads = (
                inputs[: -nout * 2],
                inputs[-nout * 2 : -nout],
                inputs[-nout:],
            )
            connected_output_grads = [
                output_grad
                for output_grad in output_grads
                if not isinstance(output_grad.type, DisconnectedType)
            ]
            connected_input_grads = iter(
                lop_op(*inputs, *outputs, *connected_output_grads, **kwargs)
            )
            return [
                input_grad
                if isinstance(input_grad.type, DisconnectedType | NullType)
                else next(connected_input_grads)
                for input_grad in input_grads
            ]

        self._lop_op_cache[disconnected_output_grads] = wrapper
        return wrapper

    def _build_and_cache_rop_op(self):
        """Converts pushforward_overrides from user supplied form to type(self) instance.

        Results are cached in self._rop_op_cache
        """
        if self._rop_op_cache is not None:
            return self._rop_op_cache

        # Thaw the inner graph before differentiating (see ``_build_and_cache_lop_op``).
        unfrozen_fgraph = self.fgraph.unfreeze()
        inner_inputs = list(unfrozen_fgraph.inputs)
        inner_outputs = list(unfrozen_fgraph.outputs)
        nout = len(inner_outputs)
        pushforward_overrides = self.pushforward_overrides

        if isinstance(pushforward_overrides, OpFromGraph):
            self._rop_op_cache = pushforward_overrides
            return pushforward_overrides

        eval_points = [inp_t() for inp_t in self.input_types]
        fn_pf = partial(
            pushforward,
            wrt=inner_inputs,
            tangents=eval_points,
            use_op_pushforward=True,
        )

        callable_args = (inner_inputs, eval_points)
        if pushforward_overrides is None:
            output_grads = fn_pf(f=inner_outputs)
        elif isinstance(pushforward_overrides, list):
            custom_output_grads = pushforward_overrides
            if len(custom_output_grads) != nout:
                raise ValueError(
                    f"Need to override {int(nout)} pushforward, got {len(custom_output_grads)}",
                    custom_output_grads,
                )
            # get outputs that don't have pushforward override
            f = [
                output
                for output, custom_output_grad in zip(
                    inner_outputs, custom_output_grads, strict=True
                )
                if custom_output_grad is None
            ]
            default_output_grads = fn_pf(f=f) if f else []
            output_grads = self._combine_list_overrides(
                default_output_grads, custom_output_grads, callable_args
            )
        else:
            output_grads = self._call_custom_override(
                pushforward_overrides, callable_args, nout
            )

        # Filter out disconnected output gradients
        filtered_output_grads = [
            out_grad
            for out_grad in output_grads
            if not isinstance(out_grad.type, DisconnectedType | NullType)
        ]
        rop_op = self.derivative_op_type(
            inputs=inner_inputs + eval_points,
            outputs=filtered_output_grads,
            inline=self.is_inline,
            name=(None if self.name is None else self.name + "_rop"),
            on_unused_input="ignore",
        )

        # Return a wrapper that combines connected and disconnected output gradients
        def wrapper(*inputs: Variable, **kwargs) -> list[Variable]:
            connected_output_grads = iter(rop_op(*inputs, **kwargs))
            all_output_grads = []
            for out_grad in output_grads:
                if isinstance(out_grad.type, DisconnectedType):
                    all_output_grads.append(disconnected_type())
                elif isinstance(out_grad.type, NullType):
                    all_output_grads.append(out_grad)
                else:
                    all_output_grads.append(next(connected_output_grads))
            return all_output_grads

        self._rop_op_cache = wrapper
        return wrapper

    def pullback(self, inputs, outputs, output_grads):
        disconnected_output_grads = tuple(
            isinstance(og.type, DisconnectedType) for og in output_grads
        )
        lop_op = self._build_and_cache_lop_op(disconnected_output_grads)
        return lop_op(*inputs, *outputs, *output_grads, return_list=True)

    def pushforward(self, inputs, outputs, eval_points):
        rop_op = self._build_and_cache_rop_op()
        return rop_op(*inputs, *eval_points, return_list=True)

    def make_node(self, *inputs):
        # The `inputs` received here should correspond to the inputs in the
        # `Apply` nodes we produce below
        if len(inputs) != len(self.inner_inputs):
            raise ValueError(f"Expected {len(self.inner_inputs)} input(s)")

        inputs = [
            inp_t.filter_variable(inp)
            for inp, inp_t in zip(inputs, self.input_types, strict=True)
        ]
        return Apply(self, inputs, [type() for type in self.output_types])

    def connection_pattern(self, node):
        """
        Return connection pattern of subfgraph defined by inputs and outputs.

        """
        if self._connection_pattern is not None:
            return self._connection_pattern

        ret = io_connection_pattern(self.inner_inputs, self.inner_outputs)
        self._connection_pattern = ret
        return ret

    def infer_shape(self, node, shapes):
        if self._inner_shape_frozen is None or self._inner_shape_template is None:
            from pytensor.tensor.rewriting.shape import ShapeFeature

            sf = ShapeFeature()
            # Build the shape graph on a thawed copy: the fresh shape nodes must
            # not be built on top of the frozen inner variables (freezing such a
            # mixed graph is not supported).
            unfrozen_fgraph = self.fgraph.unfreeze()
            inner_inputs = list(unfrozen_fgraph.inputs)
            inner_outputs = list(unfrozen_fgraph.outputs)
            template = [sf.shape_tuple(o) for o in inner_outputs]
            flat_shapes = [s for tup in template if tup is not None for s in tup]

            # Express the inner-output shapes as a frozen function of the inner
            # inputs plus each input's per-dim size. from_structural_inputs rewires
            # every Shape_i(inner_input, dim) occurrence to the matching input, so
            # bind can later swap in the caller's shapes. One slot per input dim:
            # static or unused dims become dead inputs, keeping the layout positional.
            shape_inputs = [
                Shape_i(dim)(inp)
                for inp in inner_inputs
                for dim in range(getattr(inp.type, "ndim", 0))
            ]
            frozen = FrozenFunctionGraph.from_structural_inputs(
                [*inner_inputs, *shape_inputs], flat_shapes
            )
            self._inner_shape_template = template
            self._inner_shape_frozen = frozen
        template = self._inner_shape_template
        frozen = self._inner_shape_frozen

        # frozen.inputs is [*inner_inputs, *per-dim sizes]; mirror that layout.
        replacements = list(node.inputs)
        for shp in shapes:
            if shp is not None:
                replacements.extend(shp)

        bound_shapes = frozen.bind(replacements)

        ret = []
        idx = 0
        for tup in template:
            if tup is None:
                ret.append(None)
            else:
                nb = len(tup)
                ret.append(bound_shapes[idx : idx + nb])
                idx += nb

        return ret

    def clone(self):
        # The inner graph is immutable (a frozen ``FunctionGraph``), so there is
        # nothing to deep-clone -- mirror ``Composite.clone``.
        return self

    def clone_with_inner_graph(self, inner_fgraph) -> OpFromGraph:
        """Return a copy of this op whose inner graph is ``inner_fgraph``.

        Used by the ``ofg_inner_graph`` rewrite to bake an already-optimized inner
        graph into a NEW op without mutating ``self``.

        ``inner_fgraph`` is the rewrite's optimized graph and already carries the
        ordering we must keep: when it has baked inplace ops its ``DestroyHandler``
        defines a destroy-aware toposort (every reader of a destroyed buffer runs
        before the op that destroys it). We therefore assign it directly --
        ``freeze`` re-roots it on nominal inputs by position and bakes that order
        into the frozen graph (and each node's ``topo_idx``). Routing it through
        ``construct_nominal_fgraph`` instead would rebuild and re-toposort, losing
        the destroy-aware order. Mirrors ``Scan.clone_with_inner_graph``.
        """
        new = copy(self)
        new._fn = None
        new.fgraph = (
            inner_fgraph
            if isinstance(inner_fgraph, FrozenFunctionGraph)
            else inner_fgraph.freeze()
        )
        new.input_types = [inp.type for inp in new.fgraph.inputs]
        new.output_types = [out.type for out in new.fgraph.outputs]
        # Drop caches tied to the previous inner graph.
        new._lop_op_cache = {}
        new._rop_op_cache = None
        new._frozen_lop = None
        new._frozen_rop = None
        new._inner_shape_template = None
        new._inner_shape_frozen = None
        return new

    def perform(self, node, inputs, outputs):
        variables = self.fn(*inputs)
        # zip strict not specified because we are in a hot loop
        for output, variable in zip(outputs, variables):
            output[0] = variable


@op_view_parents.register(OpFromGraph)
def _ofg_view_parents(op, node):
    """Besides its `view_map`: the inputs whose memory an inner output may lie in, and
    the earlier output whose memory it shares (one inner value returned twice, or
    views of one)."""
    fg = op.fgraph
    inner = view_feature(fg)
    position = {v: k for k, v in enumerate(fg.inputs)}
    first_output = {}  # inner root that isn't an input -> the first output in it
    parents = []
    for k, (io, o) in enumerate(zip(fg.outputs, node.outputs, strict=True)):
        mine = dict.fromkeys(node.inputs[i] for i in op.view_map.get(k, ()))
        for r in inner.view_roots(fg, io):
            if r in position:
                mine[node.inputs[position[r]]] = None
            elif r in first_output:
                mine[first_output[r]] = None
            else:
                first_output[r] = o
        parents.append(tuple(mine))
    return parents


class FinalizedOpFromGraph(OpFromGraph):
    """An OpFromGraph whose inner graph is ready for backend lowering.

    General inner-graph optimization must preserve its implementation.
    """


class SymbolicOp(OpFromGraph):
    r"""OpFromGraph subclass that builds the inner graph from input types.

    Subclasses define the forward graph via :meth:`build_inner_graph` and
    optionally override :meth:`pullback` / :meth:`pushforward`.

    Override :meth:`filter_inputs` to coerce raw arguments (e.g. Python
    scalars) into typed Variables at call sites.

    Set the class attribute ``inline`` to control whether the inner graph is
    inlined during compilation (default ``False``).
    """

    inline: bool = False

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "__props__" in cls.__dict__:
            # MetaType installs props-only __hash__ and __eq__ which ignores the inner graph
            # override with fgraph-aware version
            cls.__hash__ = OpFromGraph.__hash__
            cls.__eq__ = OpFromGraph.__eq__

    @staticmethod
    def filter_inputs(*inputs):
        return inputs

    def build_inner_graph(self, *inputs) -> list[Variable]:
        raise NotImplementedError

    def __init__(self, input_types=None, **kwargs):
        """Construct op for the given input Types.

        When input_types is None, construction is deferred until the first
        __call__, which inspects the actual input types and builds the graph.
        """
        for prop in getattr(type(self), "__props__", ()):
            if prop in kwargs:
                setattr(self, prop, kwargs.pop(prop))
        self._init_kwargs = kwargs
        if input_types is not None:
            kwargs.setdefault("inline", type(self).inline)
            kwargs.setdefault("strict", True)
            dummy_inputs = [t() for t in input_types]
            outputs = self.build_inner_graph(*dummy_inputs)
            super().__init__(dummy_inputs, outputs, **kwargs)

    def __call__(self, *inputs, **kwargs):
        inputs = self.filter_inputs(*inputs)
        input_types = tuple(inp.type for inp in inputs)

        if hasattr(self, "fgraph") and input_types == tuple(self.input_types):
            return super().__call__(*inputs, **kwargs)

        init_kwargs = dict(self._init_kwargs)
        for prop in getattr(type(self), "__props__", ()):
            init_kwargs[prop] = getattr(self, prop)
        op = type(self)(input_types=list(input_types), **init_kwargs)
        return super(SymbolicOp, op).__call__(*inputs, **kwargs)
