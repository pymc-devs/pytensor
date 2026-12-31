from collections.abc import Sequence

from pytensor.assumptions.core import (
    MATRIX_KEYS,
    UNIT_MAGNITUDE,
    AssumptionInference,
    AssumptionKey,
    FactState,
    check_assumption,
    register_assumption,
)
from pytensor.assumptions.specify import SpecifyAssumptions
from pytensor.compile import optdb
from pytensor.graph.basic import Constant
from pytensor.graph.rewriting.basic import copy_stack_trace, dfs_rewriter, node_rewriter
from pytensor.scan.op import Scan
from pytensor.tensor.basic import Alloc, AllocEmpty
from pytensor.tensor.subtensor import IncSubtensor


# Keys registered with ``register_scan_assumption``. Insertion-ordered, so the facts
# pushed into an inner graph are built deterministically.
_SCAN_KEYS: dict[AssumptionKey, None] = {}


def _recurrent_init_fact(buffer_var, key, feature, buffer_fact):
    """Return the *key* fact of a recurrence's initial value.

    Scan stores a ``sit-sot`` recurrence's initial value as
    ``SetSubtensor{:n_taps}(AllocEmpty(...), init)``. The buffer's own fact is
    UNKNOWN -- the rows scan has yet to fill are uninitialized -- so read the
    fact of the written ``init`` instead. For a buffer of any other shape, fall back
    to *buffer_fact*, the buffer's own fact, when it is TRUE: TRUE on the buffer holds
    for its initial rows, while FALSE only says some row lacks the property.

    A zero-filled buffer is UNKNOWN. It is how `Scan.pullback` starts a gradient
    accumulator, and zeros have every structural property, so each key would seed an
    induction over a gradient body that does not keep it.
    """
    match buffer_var.owner_op_and_inputs:
        case (IncSubtensor(set_instead_of_inc=True), base, init, *_) if isinstance(
            base.owner_op, AllocEmpty
        ):
            return feature.get(init, key)
        case (Alloc(), Constant(data=fill), *_) if not fill.any():
            return FactState.UNKNOWN
    return buffer_fact if buffer_fact is FactState.TRUE else FactState.UNKNOWN


def scan_delegate(key, op, feature, fgraph, node, input_states):
    """Infer *key* for a :class:`Scan`'s outer outputs, once per node and key."""
    memo_key = (node, key)
    out_states = feature.rule_memo.get(memo_key)
    if out_states is None:
        out_states = _ScanOutputFacts(key, op, feature, node, input_states)
        feature.rule_memo[memo_key] = out_states
    return out_states


class _ScanOutputFacts(Sequence):
    """The *key* facts of a :class:`Scan`'s outer outputs, each inferred when first read.

    A sequence or non-sequence inner input takes, for any key registered with
    :func:`register_scan_assumption`, the fact of the outer input feeding it, read only
    when inference reaches it. Each outer output takes the fact of its inner output.
    Sequences take TRUE facts only, and traced outputs keep TRUE only: FALSE on a stack
    says just that some slice lacks the property, and an empty stack has every
    property.

    A recurrence keeps its initial value's fact only when the loop body reproduces it
    with the other recurrences seeded the same way. Recurrences that fail are demoted
    to UNKNOWN and the body is re-inferred until the remaining seeds are consistent.
    Multi-output recurrences (``mit-mot``) stay UNKNOWN.

    The inner graph is inferred only for an output that can hold a fact. A recurrence
    whose initial value is UNKNOWN cannot: its buffer holds that initial value.
    """

    __slots__ = (
        "_converged_inference",
        "_feature",
        "_init_facts",
        "_inner_out_from_outer_out",
        "_inner_seqs",
        "_key",
        "_maybe_padded",
        "_node",
        "_op",
        "_outer_input_of",
        "_recurrence_of",
        "_states",
    )

    def __init__(self, key, op, feature, node, input_states):
        self._key = key
        self._op = op
        self._feature = feature
        self._node = node
        self._states = {}
        self._converged_inference = None

        mappings = op.get_oinp_iinp_iout_oout_mappings()
        inner_inputs = op.inner_inputs
        self._inner_out_from_outer_out = mappings["inner_out_from_outer_out"]
        self._inner_seqs = set(op.inner_seqs(inner_inputs))
        self._outer_input_of = {
            inner_input: node.inputs[mappings["outer_inp_from_inner_inp"][inner_idx]]
            for inner_idx, inner_input in enumerate(inner_inputs)
        }

        # Recurrences keyed by outer output. Their outer input is the state buffer,
        # whose own fact is UNKNOWN, so the seed comes from the initial value.
        self._init_facts = {}
        self._recurrence_of = {}
        for outer_oidx, inner_iidxs in mappings["inner_inp_from_outer_out"].items():
            if not inner_iidxs:
                continue
            outer_iidx = mappings["outer_inp_from_outer_out"][outer_oidx]
            if len(self._inner_out_from_outer_out[outer_oidx]) == 1:
                self._init_facts[outer_oidx] = _recurrent_init_fact(
                    node.inputs[outer_iidx], key, feature, input_states[outer_iidx]
                )
            else:
                self._init_facts[outer_oidx] = FactState.UNKNOWN
            for inner_iidx in inner_iidxs:
                self._recurrence_of[inner_inputs[inner_iidx]] = outer_oidx

        # A nit-sot buffer longer than the step count ends in rows the loop never
        # writes, as `Scan.pullback` emits under ``truncate_gradient``. Sizes count as
        # equal only when they are the same variable.
        n_steps = node.inputs[0]
        self._maybe_padded = {
            outer_out
            for outer_out, size in zip(
                op.outer_nitsot_outs(node.outputs),
                op.outer_nitsot(node.inputs),
                strict=True,
            )
            if size is not n_steps
        }

    def __len__(self):
        return len(self._node.outputs)

    def __getitem__(self, outer_oidx):
        if not 0 <= outer_oidx < len(self):
            raise IndexError(outer_oidx)
        state = self._states.get(outer_oidx)
        if state is None:
            state = self._states[outer_oidx] = self._infer_output(outer_oidx)
        return state

    def _infer_output(self, outer_oidx):
        if self._node.outputs[outer_oidx] in self._maybe_padded:
            return FactState.UNKNOWN
        if len(self._inner_out_from_outer_out.get(outer_oidx, ())) != 1:
            return FactState.UNKNOWN

        # A recurrent output's buffer holds the initial value too, so its fact must
        # agree with the initial value's. A traced output keeps TRUE only.
        required_fact = self._init_facts.get(outer_oidx, FactState.TRUE)
        if required_fact is FactState.UNKNOWN:
            return FactState.UNKNOWN

        if self._converged_inference is None:
            self._converged_inference = self._converge_seeds()
        fact = self._inner_output_fact(self._converged_inference, outer_oidx)
        return fact if fact is required_fact else FactState.UNKNOWN

    def _inner_output_fact(self, inner_inference, outer_oidx):
        [inner_oidx] = self._inner_out_from_outer_out[outer_oidx]
        return inner_inference.get(self._op.inner_outputs[inner_oidx], self._key)

    def _converge_seeds(self):
        """Return the inner inference whose recurrence seeds the loop body reproduces."""
        seeded = {
            outer_oidx
            for outer_oidx, init_fact in self._init_facts.items()
            if init_fact is not FactState.UNKNOWN
        }
        while True:
            inner_inference = self._inner_inference_for(frozenset(seeded))
            broken = {
                outer_oidx
                for outer_oidx in seeded
                if self._inner_output_fact(inner_inference, outer_oidx)
                is not self._init_facts[outer_oidx]
            }
            if not broken:
                return inner_inference
            seeded -= broken

    def _inner_inference_for(self, seeds):
        key = self._key
        feature = self._feature
        init_facts = self._init_facts
        recurrence_of = self._recurrence_of
        outer_input_of = self._outer_input_of
        inner_seqs = self._inner_seqs

        def leaf_fact(inner_input, leaf_key):
            if inner_input in recurrence_of:
                outer_oidx = recurrence_of[inner_input]
                if leaf_key == key and outer_oidx in seeds:
                    return init_facts[outer_oidx]
                return FactState.UNKNOWN
            if inner_input not in outer_input_of or leaf_key not in _SCAN_KEYS:
                return FactState.UNKNOWN
            state = feature.get(outer_input_of[inner_input], leaf_key)
            if inner_input in inner_seqs and state is not FactState.TRUE:
                return FactState.UNKNOWN
            return state

        if seeds:
            return AssumptionInference(self._op.fgraph, leaf_fact=leaf_fact)

        # With no seeds the leaves do not depend on *key*, so every key shares one
        # inference. Without that, nested Scans multiply the keys asked at each depth.
        memo_key = (self._node, None)
        inference = feature.rule_memo.get(memo_key)
        if inference is None:
            inference = AssumptionInference(self._op.fgraph, leaf_fact=leaf_fact)
            feature.rule_memo[memo_key] = inference
        return inference


def register_scan_assumption(key: AssumptionKey) -> None:
    """Let *key* propagate through :class:`~pytensor.scan.op.Scan`.

    Register only a key that holds for a tensor exactly when it holds for every
    slice along a leading axis, such as a property of the trailing two axes or an
    elementwise property. A Scan stacks its per-step results and slices its
    sequences, so any other key would be carried where it does not hold. An
    unregistered key is UNKNOWN on every Scan output.
    """
    _SCAN_KEYS[key] = None
    register_assumption(key, Scan)(scan_delegate)


for _key in (*MATRIX_KEYS, UNIT_MAGNITUDE):
    register_scan_assumption(_key)


def _keys_stated_on(inner_input, clients):
    """Return the keys that markers state on every use of *inner_input*.

    Follow the chain of ``SpecifyAssumptions`` starting at the input, ending where a
    variable has another client: a marker on one branch of the body says nothing for
    the rest. A key stated FALSE counts, so a push never contradicts it.
    """
    stated = set()
    var = inner_input
    while True:
        match clients[var]:
            case [(marker, _)] if isinstance(marker.op, SpecifyAssumptions):
                stated.update(key for key, _ in marker.op.assumptions)
                var = marker.outputs[0]
            case _:
                return stated


@node_rewriter([Scan])
def push_assumptions_into_scan(fgraph, node):
    """Restate the facts a Scan's inner inputs are known to have on those inputs.

    An inner input is a bare leaf, so an ``assume`` on the outer variable is
    invisible to rewrites of the inner graph. This re-asserts it with a
    :class:`SpecifyAssumptions` node inside, so those rewrites can fire -- e.g.
    ``inv(X) @ y`` of a positive-definite :math:`X` specializes to a Cholesky
    solve within the loop body. Only keys registered with
    :func:`register_scan_assumption` are pushed, because only they hold for every
    slice of a tensor that has them.

    A sequence or non-sequence takes the facts of the outer input feeding it. A
    recurrence's carried state takes the facts of the recurrence's outer output: that
    output is the buffer of every state, so a TRUE fact on it is the proof that the
    loop body preserves the fact from the initial value on.
    """
    scan_op = node.op
    inner_inputs = scan_op.inner_inputs
    mappings = scan_op.get_oinp_iinp_iout_oout_mappings()

    source_of = {
        inner_inp: node.inputs[mappings["outer_inp_from_inner_inp"][inner_idx]]
        for inner_idx, inner_inp in enumerate(inner_inputs)
    }
    for outer_oidx, inner_iidxs in mappings["inner_inp_from_outer_out"].items():
        for inner_iidx in inner_iidxs:
            source_of[inner_inputs[inner_iidx]] = node.outputs[outer_oidx]

    inner_clients = scan_op.fgraph.clients
    new_facts = {}
    for inner_inp, source in source_of.items():
        # A marker on an input the body does not use is dead code, and would be
        # pushed again on every pass.
        if inner_inp not in inner_clients:
            continue
        # A stated key is not pushed again, which is what ends the rewrite.
        stated = _keys_stated_on(inner_inp, inner_clients)
        facts = {
            key: FactState.TRUE
            for key in _SCAN_KEYS
            if key not in stated and check_assumption(fgraph, source, key)
        }
        if facts:
            new_facts[inner_inp] = facts

    if not new_facts:
        return None

    # Rebuild the inner graph over fresh leaves, splicing the assertions on.
    replace = {}
    new_inner_inputs = []
    for inner_inp in inner_inputs:
        dummy = inner_inp.type()
        new_inner_inputs.append(dummy)
        facts = new_facts.get(inner_inp)
        replace[inner_inp] = SpecifyAssumptions(facts)(dummy) if facts else dummy
    new_inner_outputs = scan_op.fgraph.bind(replace)

    new_scan_op = Scan(
        new_inner_inputs,
        new_inner_outputs,
        scan_op.info,
        mode=scan_op.mode,
        profile=scan_op.profile,
        truncate_gradient=scan_op.truncate_gradient,
        name=scan_op.name,
        allow_gc=scan_op.allow_gc,
    )
    new_outs = new_scan_op.make_node(*node.inputs).outputs
    copy_stack_trace(node.outputs, new_outs)
    return new_outs


# Twice around the `scan_eqopt1` equilibrium at 0.05, and not inside it: each query
# here walks the outer graph, so repeating it on every equilibrium pass costs compile
# time for nothing. Before, so rewrites in the equilibrium that read the loop body's
# facts see them, such as the split of a non-sequence solve choosing its
# decomposition. After, because the push-out rewrites drop markers from the sequences
# they rebuild. Both before ShapeOpt at 0.1, like `scan_eqopt1`, so no ShapeFeature
# tracks the replaced Scans.
for _name, _position in (("before_push_out", 0.049), ("after_push_out", 0.051)):
    optdb.register(
        f"{push_assumptions_into_scan.__name__}_{_name}",
        dfs_rewriter(push_assumptions_into_scan, ignore_newtrees=True),
        push_assumptions_into_scan.__name__,
        "fast_run",
        "scan",
        position=_position,
    )
