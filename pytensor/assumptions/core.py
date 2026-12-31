from collections import deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from enum import IntFlag, auto
from typing import Any, ClassVar, Literal

from pytensor.graph import Apply, FunctionGraph, Op
from pytensor.graph.basic import Variable
from pytensor.graph.features import AlreadyThere, Feature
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

    A key whose fact is a value other than a :class:`FactState` -- a bound, a set, a
    pair -- subclasses ``AssumptionKey`` and overrides ``value_type``, ``unknown``,
    :meth:`join` and :meth:`is_conflict`. ``unknown`` means "nothing proven" and is
    what inference returns when no rule applies, so it must be correct for every
    variable. :meth:`coerce` converts declared values with ``value_type``, and
    :meth:`format_fact` prints a value. :meth:`is_true` and :meth:`is_false` say which
    values prove or refute the property, for :meth:`holds` and for
    :func:`register_implies`, whose implications assign ``true_value`` and
    ``false_value``. :meth:`refine` strengthens a value from the variable it describes.

    .. code-block:: python

        import math


        class RankBound(AssumptionKey):
            value_type = float
            unknown = math.inf

            def join(self, left, right):
                return min(left, right)

            def is_conflict(self, value):
                return False


        RANK = RankBound("rank")
    """

    name: str
    short_name: str = ""

    value_type: ClassVar[type] = FactState
    unknown: ClassVar[Any] = FactState.UNKNOWN
    true_value: ClassVar[Any] = FactState.TRUE
    false_value: ClassVar[Any] = FactState.FALSE

    def join(self, left: Any, right: Any) -> Any:
        """Combine two pieces of evidence about the same variable."""
        return FactState.join(left, right)

    def is_conflict(self, value: Any) -> bool:
        """Return True when *value* records contradictory evidence."""
        return value is FactState.CONFLICT

    def is_true(self, value: Any) -> bool:
        """Return True when *value* proves the property, which :meth:`holds` reports."""
        return value is FactState.TRUE

    def is_false(self, value: Any) -> bool:
        """Return True when *value* proves the property does not hold."""
        return value is FactState.FALSE

    def refine(self, var: Variable, value: Any) -> Any:
        """Return *value* strengthened by what *var* itself shows, such as its shape."""
        return value

    def format_fact(self, label: str, value: Any) -> str:
        """Return the printed token for *value*, labelled *label*.

        A TRUE fact prints as ``label``, a FALSE one as ``!label``, and any other value
        as ``label=value``.
        """
        if value is FactState.TRUE:
            return label
        if value is FactState.FALSE:
            return f"!{label}"
        return f"{label}={value}"

    def coerce(self, value: Any) -> Any:
        """Return *value* converted with ``value_type``.

        A key that is not boolean rejects a ``bool``.
        """
        if self.value_type is not FactState and isinstance(value, bool):
            raise TypeError(
                f"Assumption {self.name!r} takes a {self.value_type.__name__} value, "
                f"not a bool."
            )
        return self.value_type(value)

    def declare(self, value: Any) -> Any:
        """Return the fact a user declaration of *value* stores.

        A boolean key maps truthiness to ``TRUE`` or ``FALSE``. Any other key returns
        :meth:`coerce` of *value*.
        """
        if self.value_type is FactState:
            return FactState.TRUE if value else FactState.FALSE
        return self.coerce(value)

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

    def assume(self, x: TensorLike, *, state: Any = True):
        """Return a view of *x* declaring this assumption.

        Parameters
        ----------
        x : tensor-like
            The input to annotate.
        state : bool or value, optional
            For a boolean key, whether to assert the property holds or that it does
            not. For any other key, the value to declare, which this key's
            :meth:`declare` accepts. Default True.

        Returns
        -------
        out : TensorVariable
            A view of *x* with the assumption attached.
        """
        from pytensor.assumptions.specify import SpecifyAssumptions

        return SpecifyAssumptions({self: self.declare(state)})(x)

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


# An inference function takes the active AssumptionKey, the Op, the current AssumptionFeature, the FunctionGraph,
# the Apply node being analyzed, and the values of the input variables for the current key. It returns a list of
# values of the key's type (a FactState for boolean keys) with one entry per node output.
InferFactFn = Callable[
    [AssumptionKey, Op, "AssumptionFeature", FunctionGraph, Apply, list[Any]],
    list[Any],
]

# The global inference registry maps (AssumptionKey, Op type) pairs to lists of inference functions.
# Rules are tried in registration order, and the first to return a value other than key.unknown wins.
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
ClientInferFn = Callable[[AssumptionKey, Op, Apply, int], Any]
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
) -> Any:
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
    return key.unknown


OrthogonalFact = Literal["columns", "rows", "not_orthogonal"]
ORTHONORMAL_COLUMNS: OrthogonalFact = "columns"
ORTHONORMAL_ROWS: OrthogonalFact = "rows"
NOT_ORTHOGONAL: OrthogonalFact = "not_orthogonal"


class OrthogonalKey(AssumptionKey):
    """Key whose value is the set of facts proven about a matrix's orthonormality.

    The set is drawn from ``"columns"`` (``X^T X = I``), ``"rows"`` (``X X^T = I``)
    and ``"not_orthogonal"`` (not both). The property holds when both sides do. Join
    is union, and a set that has both sides and ``"not_orthogonal"`` is a conflict.
    A statically square matrix with either side has both.
    """

    value_type = frozenset
    unknown = frozenset()
    true_value = frozenset({ORTHONORMAL_COLUMNS, ORTHONORMAL_ROWS})
    false_value = frozenset({NOT_ORTHOGONAL})

    def join(
        self, left: frozenset[OrthogonalFact], right: frozenset[OrthogonalFact]
    ) -> frozenset[OrthogonalFact]:
        return left | right

    def is_conflict(self, value: Any) -> bool:
        return self.is_true(value) and self.is_false(value)

    def is_true(self, value: frozenset[OrthogonalFact]) -> bool:
        return value >= self.true_value

    def is_false(self, value: Any) -> bool:
        return NOT_ORTHOGONAL in value

    def refine(
        self, var: Variable, value: frozenset[OrthogonalFact]
    ) -> frozenset[OrthogonalFact]:
        if not value & self.true_value or var.type.ndim < 2:
            return value
        rows, cols = var.type.shape[-2:]
        if rows is not None and rows == cols:
            return value | self.true_value
        return value

    def coerce(self, value: Any) -> frozenset[OrthogonalFact]:
        """Return *value* as a set of orthonormality facts.

        ``True`` and ``FactState.TRUE`` mean both sides, ``False`` and
        ``FactState.FALSE`` mean ``"not_orthogonal"``, a string is one fact, and any
        other iterable is a set of them.
        """
        if value is True or value is FactState.TRUE:
            return self.true_value
        if value is False or value is FactState.FALSE:
            return self.false_value
        facts = frozenset({value} if isinstance(value, str) else value)
        invalid = facts - self.true_value - self.false_value
        if invalid:
            raise ValueError(
                f"Unknown orthogonality facts {sorted(invalid)!r}. Use "
                f"{ORTHONORMAL_COLUMNS!r}, {ORTHONORMAL_ROWS!r} or {NOT_ORTHOGONAL!r}."
            )
        return facts

    def format_fact(self, label: str, value: frozenset[OrthogonalFact]) -> str:
        tokens = []
        if self.is_true(value):
            tokens.append(label)
        else:
            tokens.extend(
                f"{label}={side}" for side in sorted(value - self.false_value)
            )
        if self.is_false(value):
            tokens.append(f"!{label}")
        return ", ".join(tokens)


# The canonical structural-property keys
DIAGONAL = AssumptionKey("diagonal", short_name="diag")
LOWER_TRIANGULAR = AssumptionKey("lower_triangular", short_name="tril")
UPPER_TRIANGULAR = AssumptionKey("upper_triangular", short_name="triu")
SYMMETRIC = AssumptionKey("symmetric", short_name="sym")
TRIDIAGONAL = AssumptionKey("tridiagonal", short_name="tridiag")
POSITIVE_DEFINITE = AssumptionKey("positive_definite", short_name="pd")
ORTHOGONAL = OrthogonalKey("orthogonal", short_name="orth")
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
    and must return a list of the key's values, one per node output. For a boolean key
    those are :class:`FactState` members.

    With :class:`~pytensor.tensor.blockwise.Blockwise`, ``op`` can be the core Op
    while ``node`` is the original Apply with leading batch axes.

    Parameters
    ----------
    key : AssumptionKey
        The property the rule infers.
    *op_types : type
        Op classes the rule applies to.
    prepend : bool, optional
        Run this rule ahead of those already registered for the same pair rather than
        after them. Rules are tried in order until one returns a value other than
        ``key.unknown``, so this is how a key overrides a rule it inherited from a
        bundle. Default False.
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
    feature: "AssumptionFeature",
    fgraph: FunctionGraph,
    node: Apply,
    input_states: list[FactState],
) -> list[FactState]:
    """Determine the *key* fact for every output of *node*.

    Walks the Op's MRO for the most specific :func:`register_assumption` rule and
    returns the first result that is not ``key.unknown``. Falls back to
    ``key.unknown`` per output.
    """
    rules: list[InferFactFn] = []
    for cls in type(op).__mro__:
        fns = ASSUMPTION_INFER_REGISTRY.get((key, cls))
        if fns is not None:
            rules = fns
            break

    n_outputs = len(node.outputs)
    for fn in rules:
        output_states = fn(key, op, feature, fgraph, node, input_states)
        if len(output_states) != n_outputs:
            raise ValueError(
                f"an assumption rule returned {len(output_states)} states for "
                f"{n_outputs} outputs on node {node!r}"
            )
        if any(s != key.unknown for s in output_states):
            return output_states

    return [key.unknown] * n_outputs


class AssumptionFeature(Feature):
    """``FunctionGraph`` feature that tracks symbolic assumptions about variables.

    Assumptions (e.g. "this matrix is diagonal") are represented as ``(variable,
    AssumptionKey) -> value`` mappings, where the value is a :class:`FactState` for
    boolean keys. Facts are inferred lazily via per-Op
    rules registered with :func:`register_assumption`.

    Attached lazily by :func:`check_assumption` on first use.
    Results are cached and automatically refreshed when the graph changes.
    """

    __slots__ = ("_stale_vars", "_var_to_keys", "cache", "fgraph")

    def on_attach(self, fgraph: Any) -> None:
        if hasattr(fgraph, "assumption_feature"):
            raise AlreadyThere("AssumptionFeature is already attached")
        self.fgraph = fgraph
        self.cache: dict[tuple[Any, AssumptionKey], Any] = {}
        self._var_to_keys: dict[Any, set[AssumptionKey]] = {}
        self._stale_vars: set = set()
        fgraph.assumption_feature = self

    def on_detach(self, fgraph: Any) -> None:
        self.cache = {}
        self._var_to_keys = {}
        self._stale_vars = set()
        self.fgraph = None
        del fgraph.assumption_feature

    def on_change_input(self, fgraph, node, i, old_var, new_var, reason=None) -> None:
        # Carry non-UNKNOWN facts from old_var to new_var, then defer downstream
        # UNKNOWN invalidation to the next get()/check() call.
        # CONFLICT is cached, not raised: the graph mutation has already landed,
        # so raising here corrupts the caller's view.
        for key in self._var_to_keys.get(old_var, ()):
            old_state = self.cache.get((old_var, key))
            if old_state is None or old_state == key.unknown:
                continue
            new_state = self.cache.get((new_var, key))
            if new_state is None or new_state == key.unknown:
                self.cache[(new_var, key)] = old_state
            else:
                self.cache[(new_var, key)] = key.join(old_state, new_state)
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

    def get(self, var: Any, key: AssumptionKey) -> Any:
        """Return the inferred value for ``(var, key)``, a :class:`FactState` for boolean keys.

        Raise :class:`ConflictingAssumptionsError` when the cached value is a
        conflict for *key* -- surfaces conflicts from substitutions or
        owner-inferred rules at the point of query, where the graph is stable
        and the caller can react.
        """
        cache_key = (var, key)
        state = self.cache.get(cache_key)
        if state is None or state == key.unknown:
            if self._stale_vars:
                self._drop_unknown_downstream(self._stale_vars)
                self._stale_vars.clear()
                # Re-check: the UNKNOWN will still be valid
                # if the stale vars were not ancestors of var.
                state = self.cache.get(cache_key)
            if state is None:
                state = self._compute(var, key)
        if key.is_conflict(state):
            raise ConflictingAssumptionsError(
                f"Conflicting evidence for key {key!r} on {var!r}."
            )
        return state

    def check(self, var: Any, key: AssumptionKey) -> bool:
        """Return ``True`` iff the assumption is definitively TRUE for ``var``."""
        return key.is_true(self.get(var, key))

    def _compute(self, var: Any, key: AssumptionKey) -> Any:
        """Infer the value for ``(var, key)``, caching ancestors inputs-first.

        Joins the type-level rule with the owner or literal constant data, so a
        declaration that contradicts the type raises. When those say nothing, asks
        the clients of ``var`` what they promise about it.
        Then walks the ``IMPLIES`` graph in both directions:
          - Forward: a stronger key being TRUE makes this (weaker) key TRUE.
          - Contrapositive: a weaker key being FALSE makes this (stronger) key FALSE.

        Raise :class:`ConflictingAssumptionsError` if the type, owner, or constant
        rules produce a conflict for *key*.
        """
        unknown = key.unknown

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

            # Cache key.unknown up front so any recursive ``self.get(v, other_key)`` triggered
            # by the IMPLIES checks sees a placeholder instead of recursing back here.
            cache[cache_key] = unknown
            self._var_to_keys.setdefault(v, set()).add(key)

            type_rule = TYPE_INFER_REGISTRY.get(key)
            state = unknown if type_rule is None else type_rule(v)

            owner = v.owner
            if owner is not None:
                input_states = [self.get(inp, key) for inp in owner.inputs]
                output_states = infer_assumption_for_node(
                    key, owner.op, self, self.fgraph, owner, input_states
                )
                inferred = output_states[v.index]
                state = inferred if state == unknown else key.join(state, inferred)
            elif isinstance(v, TensorConstant) and key in CONSTANT_INFER_REGISTRY:
                state = key.join(state, CONSTANT_INFER_REGISTRY[key](v))

            if state == unknown and key in CLIENT_INFER_KEYS:
                for client, input_index in self.fgraph.clients.get(v, ()):
                    state = infer_assumption_from_client(
                        key, client.op, client, input_index
                    )
                    if state != unknown:
                        break

            if state == unknown:
                for stronger, weaker_list in IMPLIES.items():
                    if (
                        key in weaker_list
                        and implication_holds(v, stronger, key)
                        and stronger.is_true(self.get(v, stronger))
                    ):
                        state = key.true_value
                        break

            if state == unknown:
                for weaker in IMPLIES.get(key, ()):
                    if implication_holds(v, key, weaker) and weaker.is_false(
                        self.get(v, weaker)
                    ):
                        state = key.false_value
                        break

            state = key.refine(v, state)
            if key.is_conflict(state):
                raise ConflictingAssumptionsError(
                    f"Conflicting evidence for {key} on {v!r} from inference rules."
                )

            cache[cache_key] = state

        return cache[(var, key)]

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
                for key in [k for k in keys if cache.get((var, k)) == k.unknown]:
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
    """``[TRUE]`` when *cond* holds, ``[UNKNOWN]`` (or ``[FALSE]``) otherwise.

    For boolean keys only.
    """
    if cond:
        return [FactState.TRUE]
    return [FactState.FALSE] if else_false else [FactState.UNKNOWN]


def propagate_first(key, op, feature, fgraph, node, input_states) -> list[FactState]:
    """Output inherits the assumption iff the first input has it. For boolean keys only."""
    return true_if(input_states[0] is FactState.TRUE)


def all_inputs_have_key(
    key, op, feature, fgraph, node, input_states
) -> list[FactState]:
    """Output inherits the assumption iff *every* input has it. For boolean keys only."""
    return true_if(all(s is FactState.TRUE for s in input_states))


def _assumption_feature(fgraph: FunctionGraph) -> AssumptionFeature:
    feature = getattr(fgraph, "assumption_feature", None)
    if feature is None:
        feature = AssumptionFeature()
        fgraph.attach_feature(feature)
    return feature


def check_assumption(
    fgraph: FunctionGraph | None, var: Any, key: AssumptionKey
) -> bool:
    """Return True iff *key* is definitively TRUE for *var* in *fgraph*.

    Lazily attaches :class:`AssumptionFeature` to *fgraph* if it is not already present.
    """
    if fgraph is None:
        return False
    return _assumption_feature(fgraph).check(var, key)


def get_assumption_value(
    fgraph: FunctionGraph | None, var: Any, key: AssumptionKey
) -> Any:
    """Return the value of *key* for *var* in *fgraph*.

    Lazily attaches :class:`AssumptionFeature` to *fgraph* if it is not already present.
    Without a graph, return ``key.unknown``.
    """
    if fgraph is None:
        return key.unknown
    return _assumption_feature(fgraph).get(var, key)
