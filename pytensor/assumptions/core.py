from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from enum import IntFlag, auto
from typing import Any

from pytensor.graph import Apply, FunctionGraph, Op
from pytensor.graph.basic import Variable
from pytensor.graph.features import AlreadyThere, Feature
from pytensor.graph.fg import AbstractFunctionGraph, FrozenFunctionGraph
from pytensor.graph.traversal import walk_toposort
from pytensor.tensor import TensorLike
from pytensor.tensor.variable import TensorConstant


class FactState(IntFlag):
    """Three-valued logic for assumption inference.

    The three fact states are TRUE, FALSE and UNKNOWN.

    UNKNOWN is the default condition, in which we cannot confirm or deny the fact.  TRUE and FALSE are definitive
    states.  If we have evidence that a fact is both TRUE and FALSE, we get CONFLICT. In general, a CONFLICT state
    should not be possible.
    """

    UNKNOWN = 0
    TRUE = auto()
    FALSE = auto()
    CONFLICT = TRUE | FALSE

    def __bool__(self) -> bool:
        raise TypeError(
            "FactState has no boolean value; compare against FactState.TRUE, "
            "FactState.UNKNOWN, etc. explicitly, or use AssumptionFeature.check()."
        )

    @classmethod
    def join(cls, left: "FactState", right: "FactState") -> "FactState":
        """Combine two pieces of evidence about the *same* (variable, key)."""
        return cls(left | right)


@dataclass(frozen=True)
class AssumptionKey:
    """Identifies a named structural property (e.g. "diagonal" or "triangular").

    Constructing a key registers it in :data:`KEY_REGISTRY` and installs every rule
    declared with :func:`register_universal_assumption` for it, which is all a
    downstream library must do to add a property of its own.

    ``name`` is the key's identity: it is what :func:`assume` accepts as a keyword and
    what two keys may not share unless they are identical in every field.

    Parameters
    ----------
    name : str
        Unique identifier for the property, also the keyword :func:`assume` accepts.
    short_name : str, optional
        Abbreviated label used by ``debugprint(print_assumptions=True)``. Falls back
        to ``name`` when empty.

    Examples
    --------
    .. code-block:: python

        import pytensor.tensor as pt
        from pytensor.assumptions import AssumptionKey, FactState, register_assumption
        from pytensor.tensor.elemwise import Elemwise

        TOEPLITZ = AssumptionKey("toeplitz", short_name="toep")

        x = TOEPLITZ.assume(pt.matrix("x"))
        TOEPLITZ.holds(x)  # True
        TOEPLITZ.holds(pt.exp(x))  # False -- no rule teaches it about Elemwise yet

    A key answers only what its rules can derive, so teach it the Ops it should see
    through. Constant diagonals survive an entrywise op, unless an input broadcasts
    along one of the last two axes while varying along the other:

    .. code-block:: python

        @register_assumption(TOEPLITZ, Elemwise)
        def _elemwise_is_toeplitz(key, op, feature, fgraph, node, input_states):
            entrywise = all(
                feature.check(inp, key)  # the operand is itself Toeplitz
                or all(inp.type.broadcastable[-2:])  # or broadcasts a single value
                for inp in node.inputs
            )
            return [FactState.TRUE if entrywise else FactState.UNKNOWN]


        TOEPLITZ.holds(pt.exp(x))  # True
        TOEPLITZ.holds(x + x)  # True
        TOEPLITZ.holds(x + pt.vector("v"))  # False -- the row varies along one axis

    See :func:`register_matrix_property_rules` for the rules a property of the
    trailing two axes needs to survive transposes, reshapes, and indexing.
    """

    name: str
    short_name: str = ""

    def __post_init__(self) -> None:
        registered = KEY_REGISTRY.get(self.name)
        if registered is not None:
            if registered != self:
                raise ValueError(
                    f"An assumption named {self.name!r} is already registered as "
                    f"{registered!r} with different metadata. Assumption names are "
                    f"global identifiers; pick a distinct one."
                )
            # Re-creating an identical key (a module imported twice) is a no-op:
            # equal keys hash alike, so the installed rules already apply to it.
            return

        KEY_REGISTRY[self.name] = self
        for op_types, fn in UNIVERSAL_RULES:
            _install_rule(self, op_types, fn)

    def __reduce__(self):
        # Unpickle through the constructor: the default dataclass path skips __init__,
        # leaving a key that is in no registry and has no rules installed -- not even
        # the one that reads declarations back off SpecifyAssumptions.
        return type(self), (self.name, self.short_name)

    def __repr__(self) -> str:
        return self.name

    def __hash__(self) -> int:
        return hash(self.name)

    def assume(self, x: TensorLike, *, state: bool = True):
        """Return a view of *x* declaring this assumption.

        Parameters
        ----------
        x : tensor-like
            The input to annotate.
        state : bool, optional
            Whether to assert the property holds or that it does not. Default True.

        Returns
        -------
        out : TensorVariable
            A view of *x* with the assumption attached.
        """
        from pytensor.assumptions.specify import SpecifyAssumptions

        fact = FactState.TRUE if state else FactState.FALSE
        return SpecifyAssumptions({self: fact})(x)

    def holds(self, var: Variable, fgraph: FunctionGraph | None = None) -> bool:
        """Return True iff this assumption is provably TRUE for *var*.

        Parameters
        ----------
        var : Variable
            The variable to ask about.
        fgraph : FunctionGraph, optional
            Graph to resolve the question in. Pass one when asking about several
            variables of the same graph: without it a throwaway ``FunctionGraph`` is
            built per call, which walks the ancestors of *var* and discards the
            inference cache afterwards.

        Returns
        -------
        holds : bool
            True when the property is known to hold, False when it is known not to
            hold or is simply unknown.
        """
        if fgraph is None:
            fgraph = FunctionGraph(outputs=[var], clone=False)
        return check_assumption(fgraph, var, self)


class ConflictingAssumptionsError(ValueError):
    """Raised when joining evidence about a (variable, key) produces ``FactState.CONFLICT``.

    Surfaces contradictions between user-asserted facts and inferred facts (or between
    multiple sources of inferred facts) before they can silently corrupt downstream rewrites.
    """


# An inference function takes the active AssumptionKey, the Op, the current AssumptionInference, the graph,
# the Apply node being analyzed, and the states of the input variables for the current key. It returns a list of
# FactState with one entry per node output.
InferFactFn = Callable[
    [
        AssumptionKey,
        Op,
        "AssumptionInference",
        AbstractFunctionGraph,
        Apply,
        list[FactState],
    ],
    list[FactState],
]

# The global inference registry maps (AssumptionKey, Op type) pairs to lists of inference functions.
# Rules are tried in registration order; the first to return TRUE wins.
ASSUMPTION_INFER_REGISTRY: dict[tuple[AssumptionKey, type], list[InferFactFn]] = {}

# Every AssumptionKey ever constructed, by name. Downstream libraries join the system
# by constructing a key; nothing else is required of them. This resolves the names
# :func:`assume` takes as keywords -- graphs themselves carry keys, not names, so
# nothing downstream of graph construction needs to look anything up here.
KEY_REGISTRY: dict[str, AssumptionKey] = {}

# Rules that hold for every key regardless of what the key means, as (op_types, fn)
# pairs. Kept separately from ASSUMPTION_INFER_REGISTRY so that keys created *after*
# the rule is declared still receive it -- see AssumptionKey.__post_init__.
UNIVERSAL_RULES: list[tuple[tuple[type, ...], InferFactFn]] = []


def _install_rule(
    key: AssumptionKey, op_types: tuple[type, ...], fn: InferFactFn
) -> None:
    for op_type in op_types:
        ASSUMPTION_INFER_REGISTRY.setdefault((key, op_type), []).append(fn)


def register_universal_assumption(
    *op_types: type,
) -> Callable[[InferFactFn], InferFactFn]:
    """Decorator registering an inference rule that applies to *every* assumption key.

    Use this for rules that are indifferent to what the property means -- an Op that
    forwards its input unchanged, or one that delegates to another Op. The rule is
    installed for keys that already exist and for every key created later.

    Parameters
    ----------
    *op_types : type
        Op classes the rule applies to.
    """

    def decorator(fn: InferFactFn) -> InferFactFn:
        UNIVERSAL_RULES.append((op_types, fn))
        for key in KEY_REGISTRY.values():
            _install_rule(key, op_types, fn)
        return fn

    return decorator


class KeyRegistryView:
    """Live, read-only view of every registered :class:`AssumptionKey`."""

    __slots__ = ()

    def __iter__(self) -> Iterator[AssumptionKey]:
        # Snapshot: a rule that constructs a key would otherwise resize the registry
        # mid-iteration.
        return iter(tuple(KEY_REGISTRY.values()))

    def __contains__(self, value: object) -> bool:
        # Only a key can be registered, so the isinstance both guards the ``name``
        # access and lets the lookup be a hit rather than a scan.
        return (
            isinstance(value, AssumptionKey) and KEY_REGISTRY.get(value.name) == value
        )

    def __len__(self) -> int:
        return len(KEY_REGISTRY)

    def __repr__(self) -> str:
        return f"({', '.join(KEY_REGISTRY)})"


# Registry mapping assumptions to other assumptions they imply.  For example, a "diagonal" matrix is also "symmetric"
# and "triangular".  This is consulted after all other inference rules to derive additional facts.
IMPLIES: dict[AssumptionKey, list[AssumptionKey]] = {}
# (stronger, weaker) pairs from IMPLIES that hold only for real dtypes.
REAL_ONLY_IMPLIES: set[tuple[AssumptionKey, AssumptionKey]] = set()


def register_implies(
    stronger: AssumptionKey, *weaker: AssumptionKey, real_only: bool = False
) -> None:
    """Declare that *stronger* being TRUE implies each *weaker* key is also TRUE.

    Parameters
    ----------
    stronger : AssumptionKey
        The key whose truth implies the others.
    *weaker : AssumptionKey
        Keys implied by *stronger*.
    real_only : bool, optional
        Apply the implications only to variables with a real dtype. Default False.
    """
    IMPLIES.setdefault(stronger, []).extend(weaker)
    if real_only:
        REAL_ONLY_IMPLIES.update((stronger, key) for key in weaker)


def implication_holds(var: Any, stronger: AssumptionKey, weaker: AssumptionKey) -> bool:
    """Return whether the registered implication *stronger* -> *weaker* applies to *var*."""
    if (stronger, weaker) not in REAL_ONLY_IMPLIES:
        return True
    return not getattr(var.type, "dtype", "").startswith("complex")


# Maps a key to a function that infers it directly from a literal TensorConstant's data.
# AssumptionFeature consults this for variables with no owner, letting a property be
# derived from raw values (e.g. recognising a constant diagonal matrix).
ConstantInferFn = Callable[[TensorConstant], FactState]
CONSTANT_INFER_REGISTRY: dict[AssumptionKey, ConstantInferFn] = {}


def register_constant_inference(key: AssumptionKey, fn: ConstantInferFn) -> None:
    """Register *fn* as the literal-constant inference for *key*."""
    CONSTANT_INFER_REGISTRY[key] = fn


# Maps a key to a function that infers it from a variable's type alone, such as a
# matrix with static shape (1, 1) being diagonal. AssumptionFeature joins it with the
# owner or constant data, so a declaration that contradicts the type raises.
TypeInferFn = Callable[[Variable], FactState]
TYPE_INFER_REGISTRY: dict[AssumptionKey, TypeInferFn] = {}


def register_type_inference(key: AssumptionKey, fn: TypeInferFn) -> None:
    """Register *fn* as the type-level inference for *key*."""
    TYPE_INFER_REGISTRY[key] = fn


# Maps (key, Op type) to rules that read a fact about a variable off a node consuming it,
# such as ``solve(a, b, assume_a="pos")`` promising that ``a`` is positive definite. A rule
# is called as ``fn(key, op, node, input_index)`` and returns the state of that input.
ClientInferFn = Callable[[AssumptionKey, Op, Apply, int], FactState]
CLIENT_INFER_REGISTRY: dict[tuple[AssumptionKey, type], ClientInferFn] = {}
# Keys with at least one client rule. Inference skips the client scan for every other key.
CLIENT_INFER_KEYS: set[AssumptionKey] = set()


def register_client_inference(
    key: AssumptionKey, *op_types: type
) -> Callable[[ClientInferFn], ClientInferFn]:
    """Decorator that registers a client inference rule for ``(key, op_type)`` pairs."""

    def decorator(fn: ClientInferFn) -> ClientInferFn:
        for op_type in op_types:
            CLIENT_INFER_REGISTRY[(key, op_type)] = fn
        CLIENT_INFER_KEYS.add(key)
        return fn

    return decorator


def infer_assumption_from_client(
    key: AssumptionKey, op: Op, node: Apply, input_index: int
) -> FactState:
    """Return what *node* promises about its input at *input_index* for *key*."""
    # Imported here because pytensor.tensor.rewriting loads this module before tensor.basic,
    # and importing blockwise first trips the compile.builders <-> tensor.basic cycle.
    from pytensor.tensor.blockwise import Blockwise

    if isinstance(op, Blockwise):
        op = op.core_op
    for cls in type(op).__mro__:
        fn = CLIENT_INFER_REGISTRY.get((key, cls))
        if fn is not None:
            return fn(key, op, node, input_index)
    return FactState.UNKNOWN


# The canonical structural-property keys
DIAGONAL = AssumptionKey("diagonal", short_name="diag")
LOWER_TRIANGULAR = AssumptionKey("lower_triangular", short_name="tril")
UPPER_TRIANGULAR = AssumptionKey("upper_triangular", short_name="triu")
SYMMETRIC = AssumptionKey("symmetric", short_name="sym")
TRIDIAGONAL = AssumptionKey("tridiagonal", short_name="tridiag")
POSITIVE_DEFINITE = AssumptionKey("positive_definite", short_name="pd")
ORTHOGONAL = AssumptionKey("orthogonal", short_name="orth")
SELECTION = AssumptionKey("selection", short_name="sel")
PERMUTATION = AssumptionKey("permutation", short_name="perm")
UNIQUE_INDICES = AssumptionKey("unique_indices", short_name="uniq")
UNIT_MAGNITUDE = AssumptionKey("unit_magnitude", short_name="unit")

MATRIX_KEYS = (
    DIAGONAL,
    LOWER_TRIANGULAR,
    UPPER_TRIANGULAR,
    SYMMETRIC,
    TRIDIAGONAL,
    POSITIVE_DEFINITE,
    ORTHOGONAL,
    SELECTION,
    PERMUTATION,
)

# Live view rather than a tuple: a key registered by a downstream library shows up here
# too, so anything that iterates the keys at call time (debugprint, the drain rewrite)
# covers it without further registration.
ALL_KEYS = KeyRegistryView()

# Implications about structural properties derivably from other structural properties
register_implies(DIAGONAL, LOWER_TRIANGULAR, UPPER_TRIANGULAR, SYMMETRIC, TRIDIAGONAL)
# A complex positive definite matrix is Hermitian, which is not symmetric
register_implies(POSITIVE_DEFINITE, SYMMETRIC, real_only=True)
register_implies(PERMUTATION, SELECTION, ORTHOGONAL)


def register_assumption(
    key: AssumptionKey, *op_types: type, prepend: bool = False
) -> Callable[[InferFactFn], InferFactFn]:
    """Decorator that registers an inference rule for ``(key, op_type)`` pairs.

    The decorated function is called as ``fn(key, op, feature, fgraph, node, input_states)``
    and must return a list of :class:`FactState` with one entry per node output.

    With :class:`~pytensor.tensor.blockwise.Blockwise`, ``op`` can be the core Op
    while ``node`` is the original Apply with leading batch axes.

    A rule also runs over the frozen inner graph of an Op such as
    :class:`~pytensor.scan.op.Scan`. There *fgraph* is a ``FrozenFunctionGraph`` and
    *node* a frozen node, so a rule reads facts through *feature* and neither changes
    *fgraph* nor attaches features to it.

    Parameters
    ----------
    key : AssumptionKey
        The property the rule infers.
    *op_types : type
        Op classes the rule applies to.
    prepend : bool, optional
        Run this rule ahead of those already registered for the same pair rather than
        after them. Rules are tried in order until one returns a non-UNKNOWN state, so
        this is how a key overrides a rule it inherited from a bundle. Default False.
    """

    def decorator(fn: InferFactFn) -> InferFactFn:
        for op_type in op_types:
            rules = ASSUMPTION_INFER_REGISTRY.setdefault((key, op_type), [])
            if prepend:
                rules.insert(0, fn)
            else:
                rules.append(fn)
        return fn

    return decorator


def infer_assumption_for_node(
    key: AssumptionKey,
    op: Op,
    feature: "AssumptionInference",
    fgraph: AbstractFunctionGraph,
    node: Apply,
    input_states: list[FactState],
) -> Sequence[FactState]:
    """Determine the *key* fact for every output of *node*.

    Walks the Op's MRO for the most specific :func:`register_assumption` rule and
    returns the first non-UNKNOWN result. Falls back to ``UNKNOWN`` per output.
    """
    rules: list[InferFactFn] = []
    for cls in type(op).__mro__:
        fns = ASSUMPTION_INFER_REGISTRY.get((key, cls))
        if fns is not None:
            rules = fns
            break

    n_outputs = len(node.outputs)
    last = len(rules) - 1
    for position, fn in enumerate(rules):
        output_states = fn(key, op, feature, fgraph, node, input_states)
        if len(output_states) != n_outputs:
            raise ValueError(
                f"an assumption rule returned {len(output_states)} states for "
                f"{n_outputs} outputs on node {node!r}"
            )
        # The last rule's answer stands whatever it holds. Returning it unread lets
        # a rule infer each output only when that output is asked for.
        if position == last or any(s is not FactState.UNKNOWN for s in output_states):
            return output_states

    return [FactState.UNKNOWN] * n_outputs


class AssumptionInference:
    """Lazily infer and cache facts about the variables of a frozen graph.

    Facts are ``(variable, AssumptionKey) -> FactState`` mappings, inferred on demand
    via per-Op rules registered with :func:`register_assumption` and cached
    inputs-first. Facts known from outside the graph, such as those of the outer
    inputs feeding an inner graph, come from *leaf_fact*, asked only for the leaves
    and keys that inference reaches.

    Construct it to query the frozen inner graph of an Op such as
    :class:`~pytensor.scan.op.Scan`: a frozen graph accepts no features, and thawing a
    mutable copy for each query costs more than the inference itself. The cache lives
    as long as this object, so reuse one instance for every query over the same graph
    and *leaf_fact*. Nothing invalidates the cache, so the constructor refuses a
    mutable ``FunctionGraph``: query one with :func:`check_assumption`, which attaches
    an :class:`AssumptionFeature`.

    Inference rules receive an instance of this class as their *feature*. Over a
    mutable graph it is the attached :class:`AssumptionFeature`, a subclass that
    follows rewrites, so a rule may rely only on :meth:`get`, :meth:`check` and
    ``rule_memo``, a dict where a costly rule may keep results until the graph changes.

    Parameters
    ----------
    fgraph : FrozenFunctionGraph
        The graph whose variables are queried. It is handed to every rule.
    leaf_fact : callable, optional
        Called as ``leaf_fact(variable, key)`` for an ownerless variable that no
        constant rule answers, and returns its :class:`FactState`. Its answer must
        not change while this object is in use. Leaves are UNKNOWN when omitted.
    """

    __slots__ = ("_leaf_fact", "_var_to_keys", "cache", "fgraph", "rule_memo")

    def __init__(
        self,
        fgraph: FrozenFunctionGraph,
        leaf_fact: Callable[[Variable, "AssumptionKey"], FactState] | None = None,
    ) -> None:
        if not isinstance(fgraph, FrozenFunctionGraph):
            raise TypeError(
                f"AssumptionInference needs a FrozenFunctionGraph, got "
                f"{type(fgraph).__name__}: nothing would invalidate its cache. Query a "
                "mutable graph with check_assumption."
            )
        self._bind(fgraph, leaf_fact)

    def _bind(
        self,
        fgraph: Any,
        leaf_fact: Callable[[Variable, "AssumptionKey"], FactState] | None = None,
    ) -> None:
        self.fgraph = fgraph
        self._leaf_fact = leaf_fact
        self.cache: dict[tuple[Any, AssumptionKey], FactState] = {}
        self._var_to_keys: dict[Any, set[AssumptionKey]] = {}
        self.rule_memo: dict[Any, Any] = {}

    def get(self, var: Any, key: AssumptionKey) -> FactState:
        """Return the inferred :class:`FactState` for ``(var, key)``.

        Raise :class:`ConflictingAssumptionsError` when the cached state is
        :attr:`FactState.CONFLICT` -- surfaces conflicts from substitutions or
        owner-inferred rules at the point of query, where the graph is stable
        and the caller can react.
        """
        state = self.cache.get((var, key))
        if state is None:
            state = self._compute(var, key)
        if state is FactState.CONFLICT:
            raise ConflictingAssumptionsError(
                f"Conflicting evidence for key {key!r} on {var!r}."
            )
        return state

    def check(self, var: Any, key: AssumptionKey) -> bool:
        """Return ``True`` iff the assumption is definitively TRUE for ``var``."""
        return self.get(var, key) is FactState.TRUE

    def _compute(self, var: Any, key: AssumptionKey) -> FactState:
        """Infer the fact state for ``(var, key)``, caching ancestors inputs-first.

        Joins the type-level rule with the owner or literal constant data, so a
        declaration that contradicts the type raises. When those say nothing, asks
        the clients of ``var`` what they promise about it.
        Then walks the ``IMPLIES`` graph in both directions:
          - Forward: a stronger key being TRUE makes this (weaker) key TRUE.
          - Contrapositive: a weaker key being FALSE makes this (stronger) key FALSE.

        Raise :class:`ConflictingAssumptionsError` if the type, owner, or constant
        rules produce ``FactState.CONFLICT``.
        """

        cache = self.cache
        owner = var.owner
        pending: Iterable[Any]
        # Skip the topological walk when all direct inputs already have a
        # cached state for this key, including when there are no inputs.
        if owner is None or all((inp, key) in cache for inp in owner.inputs):
            pending = (var,)
        else:

            def deps(v: Any):
                # Stop descending at cached variables — their facts (and their ancestors')
                # are already settled for this key.
                if (v, key) in cache:
                    return ()
                owner = v.owner
                return owner.inputs if owner is not None else ()

            pending = walk_toposort([var], deps)

        for v in pending:
            cache_key = (v, key)
            if cache_key in cache:
                continue

            # Cache UNKNOWN up front so any recursive ``self.get(v, other_key)`` triggered
            # by the IMPLIES checks sees a placeholder instead of recursing back here.
            # A raise drops it, so the next query raises again instead of reading it.
            cache[cache_key] = FactState.UNKNOWN
            self._var_to_keys.setdefault(v, set()).add(key)
            try:
                cache[cache_key] = self._infer(v, key)
            except Exception:
                del cache[cache_key]
                self._var_to_keys[v].discard(key)
                raise

        return cache[(var, key)]

    def _infer(self, v: Any, key: AssumptionKey) -> FactState:
        """Infer the fact for ``(v, key)`` from its type and owner or leaf, then clients and IMPLIES."""
        type_rule = TYPE_INFER_REGISTRY.get(key)
        state = FactState.UNKNOWN if type_rule is None else type_rule(v)

        owner = v.owner
        if owner is not None:
            input_states = [self.get(inp, key) for inp in owner.inputs]
            output_states = infer_assumption_for_node(
                key, owner.op, self, self.fgraph, owner, input_states
            )
            inferred = output_states[v.index]
            state = (
                inferred
                if state is FactState.UNKNOWN
                else FactState.join(state, inferred)
            )
        elif isinstance(v, TensorConstant) and key in CONSTANT_INFER_REGISTRY:
            state = FactState.join(state, CONSTANT_INFER_REGISTRY[key](v))
        elif self._leaf_fact is not None:
            state = FactState.join(state, self._leaf_fact(v, key))

        if state is FactState.UNKNOWN and key in CLIENT_INFER_KEYS:
            for client, input_index in self.fgraph.clients.get(v, ()):
                state = infer_assumption_from_client(
                    key, client.op, client, input_index
                )
                if state is not FactState.UNKNOWN:
                    break

        if state is FactState.UNKNOWN:
            for stronger, weaker_list in IMPLIES.items():
                if (
                    key in weaker_list
                    and implication_holds(v, stronger, key)
                    and self.get(v, stronger) is FactState.TRUE
                ):
                    return FactState.TRUE

        if state is FactState.UNKNOWN:
            for weaker in IMPLIES.get(key, ()):
                if (
                    implication_holds(v, key, weaker)
                    and self.get(v, weaker) is FactState.FALSE
                ):
                    return FactState.FALSE

        if state is FactState.CONFLICT:
            raise ConflictingAssumptionsError(
                f"Conflicting evidence for {key} on {v!r} from inference rules."
            )
        return state


class AssumptionFeature(AssumptionInference, Feature):
    """``FunctionGraph`` feature that keeps an :class:`AssumptionInference` current.

    Attached lazily by :func:`check_assumption` on first use. Graph changes carry
    facts from replaced variables to their replacements and mark downstream UNKNOWN
    entries stale, so the next query re-derives them.
    """

    __slots__ = ("_stale_vars",)

    def __init__(self) -> None:
        # Bound to a graph by ``on_attach``.
        pass

    def on_attach(self, fgraph: Any) -> None:
        if hasattr(fgraph, "assumption_feature"):
            raise AlreadyThere("AssumptionFeature is already attached")
        # A mutable graph is fine here: the change events below invalidate the cache.
        self._bind(fgraph)
        self._stale_vars: set = set()
        fgraph.assumption_feature = self

    def on_detach(self, fgraph: Any) -> None:
        self.cache = {}
        self._var_to_keys = {}
        self.rule_memo = {}
        self._stale_vars = set()
        self.fgraph = None
        del fgraph.assumption_feature

    def on_change_input(self, fgraph, node, i, old_var, new_var, reason=None) -> None:
        # Carry non-UNKNOWN facts from old_var to new_var, then defer downstream
        # UNKNOWN invalidation to the next get()/check() call.
        # CONFLICT is cached, not raised: the graph mutation has already landed,
        # so raising here corrupts the caller's view.
        self.rule_memo.clear()
        for key in self._var_to_keys.get(old_var, ()):
            old_state = self.cache.get((old_var, key))
            if old_state is None or old_state is FactState.UNKNOWN:
                continue
            new_state = self.cache.get((new_var, key))
            if new_state is None or new_state is FactState.UNKNOWN:
                self.cache[(new_var, key)] = old_state
            else:
                self.cache[(new_var, key)] = FactState.join(old_state, new_state)
            self._var_to_keys.setdefault(new_var, set()).add(key)
            # new_var gained a fact whose implications were cached UNKNOWN before it was
            # known; flag it so the next get() sweep re-derives those stale entries.
            self._stale_vars.add(new_var)

        self._stale_vars.update(node.outputs)

    def on_prune(self, fgraph, node, reason=None) -> None:
        self._stale_vars.difference_update(node.outputs)

    def clone(self) -> "AssumptionFeature":
        # Cache entries are keyed on variable identity, so the cloned feature starts empty
        # and re-derives facts from the cloned graph (assumptions attached via ``assume()``
        # follow their variables through the clone since they live as graph nodes).
        return AssumptionFeature()

    def get(self, var: Any, key: AssumptionKey) -> FactState:
        if self._stale_vars:
            state = self.cache.get((var, key))
            if state is None or state is FactState.UNKNOWN:
                self._drop_unknown_downstream(self._stale_vars)
                self._stale_vars.clear()
        # Explicit base call: super() adds measurable cost to this hot cached path.
        return AssumptionInference.get(self, var, key)

    def _drop_unknown_downstream(self, start_vars) -> None:
        """Drop UNKNOWN entries for *start_vars* and downstream so they re-probe."""
        cache = self.cache
        var_to_keys = self._var_to_keys
        clients = self.fgraph.clients
        queue = deque(start_vars)
        seen = set(start_vars)
        while queue:
            var = queue.popleft()
            keys = var_to_keys.get(var)
            if keys:
                for key in [
                    k for k in keys if cache.get((var, k)) is FactState.UNKNOWN
                ]:
                    cache.pop((var, key), None)
                    keys.discard(key)
                if not keys:
                    var_to_keys.pop(var, None)
            for client_node, _ in clients.get(var, ()):
                for out in client_node.outputs:
                    if out not in seen:
                        seen.add(out)
                        queue.append(out)


def true_if(cond: bool, else_false: bool = False) -> list[FactState]:
    """``[TRUE]`` when *cond* holds, ``[UNKNOWN]`` (or ``[FALSE]``) otherwise."""
    if cond:
        return [FactState.TRUE]
    return [FactState.FALSE] if else_false else [FactState.UNKNOWN]


def propagate_first(key, op, feature, fgraph, node, input_states) -> list[FactState]:
    """Output inherits the assumption iff the first input has it."""
    return true_if(input_states[0] is FactState.TRUE)


def all_inputs_have_key(
    key, op, feature, fgraph, node, input_states
) -> list[FactState]:
    """Output inherits the assumption iff *every* input has it."""
    return true_if(all(s is FactState.TRUE for s in input_states))


def check_assumption(
    fgraph: FunctionGraph | None, var: Any, key: AssumptionKey
) -> bool:
    """Return True iff *key* is definitively TRUE for *var* in *fgraph*.

    Lazily attaches :class:`AssumptionFeature` to *fgraph* if it is not already present.
    """
    if fgraph is None:
        return False
    feature = getattr(fgraph, "assumption_feature", None)
    if feature is None:
        feature = AssumptionFeature()
        fgraph.attach_feature(feature)
    return feature.check(var, key)
