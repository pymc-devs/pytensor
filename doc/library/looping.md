(lib_looping)=
# Symbolic loops with `loop`

PyTensor evaluates symbolic expressions lazily. A Python `for` loop runs
while you build the graph, so it needs the iteration count up front and
adds a copy of the loop body for each step. This works well for a few
fixed steps. For long loops, the growing graph can make compilation slow.

{func}`pytensor.loop` represents the repetition in the graph with
a single `Scan` operation. PyTensor builds the step once, and the compiled
function can decide how many times to run it from the input data.
Use it for recurrences where each step needs a previous result. If the
steps are independent, try a vectorized tensor expression first.

See {ref}`tutloop` for a worked comparison with a Python loop or
{ref}`looping_migration` to update existing code.

## Running total

Here each step adds one number to a running total. Returning the total in
both positions lets the next step use it and the caller see it.

```{testcode}
import pytensor
import pytensor.tensor as pt

def add(total, x):
    updated = total + x
    return updated, updated

xs = pt.vector("xs")
final, totals = pytensor.loop(add, init=pt.zeros(()), xs=xs)

evaluate = pytensor.function([xs], [final, totals])
last, trace = evaluate([2.0, 3.0, 4.0])
print(float(last), trace.tolist())
```

```{testoutput}
9.0 [2.0, 5.0, 9.0]
```

## Choosing what to carry and what to collect

Think of `final, ys = pytensor.loop(step, init, xs)` as this Python loop over a
single sequence.

```python
carry = init
ys = []
for x in xs:
    carry, y = step(carry, x)
    ys.append(y)
final = carry
```

PyTensor calls `step` once with symbolic arguments to build the graph.
When the compiled function runs, it stacks the values of `y` along a
new time axis. Each step sees only the previous carry and the current
input slice. It has no access to the list of outputs.

| Goal | Return from the step | Result of `loop` |
| --- | --- | --- |
| Keep only the final state | `return updated, None` | `final, None` |
| Record every updated state | `return updated, updated` | `final, history` |
| Record a derived quantity | `return updated, loss` | `final, losses` |
| Process independent slices | `return None, transform(x)` | `None, results` |

For independent slices, use `init=None` or write
`results = pytensor.looping.map(transform, xs)`. The helper calls
`transform` with a single symbolic slice and stacks its results.

If `xs` has shape `(T, D)`, the step sees a vector of shape
`(D,)`. If the step returns a scalar loss and the loop runs for `N`
iterations, `losses` has shape `(N,)`. The initial state is never
prepended to the collected values.

With several sequences, the shortest available sequence sets
the length. Set `length` to a nonnegative integer or symbolic integer
scalar to use fewer steps. It cannot exceed the available length of any
sequence. With no sequences, supply `length` and the step receives
`None` as its second argument. At zero steps the initial carry is
unchanged and the output time axis is empty.

### Iterating without an input sequence

To apply the same operation a symbolic number of times, pass `length`
and omit `xs`. The step still takes two arguments. Here `_` stands for
the unused second argument, which is always `None`.

```{testcode}
steps = pt.lscalar("steps")
factor = pt.scalar("factor")

def multiply(value, _):
    return value * factor, None

final, _ = pytensor.loop(multiply, init=pt.ones(()), length=steps)
power = pytensor.function([factor, steps], final)
print(float(power(2.0, 3)), float(power(2.0, 0)))
```

```{testoutput}
8.0 1.0
```

The step captures `factor` from the surrounding scope. Its value can
change between calls to `power`, but stays fixed across iterations.
Only the running product belongs in the carry.

## Structured inputs and outputs

The carry, sequences and collected outputs each have their own structure.
You can nest lists, tuples, namedtuples, dataclass instances and dictionaries
with sortable keys. Empty containers and `None` keep their places.
A Python list describes separate inputs. To iterate over one sequence of
numbers, pass a tensor such as `pt.as_tensor([1, 2, 3])`.

The first step result becomes the next carry, so its structure must match
`init` at every level. For example, if `init` is a dictionary, return a
dictionary with the same keys, even for entries that stay unchanged.
Key order can differ. The final carry has that same structure. See
{ref}`the dictionary carry example <looping_dict_carry>`.

Container types, namedtuple and dataclass classes, and the shapes and
dtypes of the carried tensors must also stay the same. Dataclasses are
rebuilt by keyword, so every field must have `init=True` and the constructor
and any `__post_init__` must accept symbolic values.

For example, track the balance and the number of deposits in an account.
The input has a sequence of amounts and a Boolean mask. We want a history
of balances, but only the final deposit count.

```{testcode}
from dataclasses import dataclass

@dataclass(frozen=True)
class Account:
    balance: pt.TensorVariable
    deposits: pt.TensorVariable

def post(account, transaction):
    amount = transaction["amount"]
    deposit = transaction["deposit"]
    balance = account.balance + pt.switch(deposit, amount, -amount)
    updated = Account(balance, account.deposits + deposit)
    return updated, balance

amounts = pt.vector("amounts")
deposits = pt.vector("deposits", dtype="bool")

account, balances = pytensor.loop(
    post,
    init=Account(pt.zeros(()), pt.as_tensor(0, dtype="int64")),
    xs={"amount": amounts, "deposit": deposits},
)
```

The final carry is an `Account`. Select its symbolic fields when
building a function. The three transactions below are a deposit of 10,
a withdrawal of 4 and a deposit of 2.

```{testcode}
ledger = pytensor.function([amounts, deposits], [account.deposits, balances])
count, history = ledger([10.0, 4.0, 2.0], [True, False, True])
print(int(count), history.tolist())
```

```{testoutput}
2 [10.0, 6.0, 8.0]
```

(looping_history)=
## History and early stopping

Each Fibonacci number is the sum of the two previous ones. A natural
way to write this is to carry two scalars. Each step moves the second
number into the first position and puts the sum in the second.

```{testcode}
steps = pt.lscalar("steps")

def fibonacci_pair(carry, _):
    older, newer = carry
    return (newer, older + newer), None

pair, _ = pytensor.loop(fibonacci_pair, init=(1, 1), length=steps)
```

This works, but PyTensor tracks two separate states. Each step produces
two updates, even though the first just passes along a value we already
computed. With a longer history, most of the updates would just move
values from one position to the next.

{func}`~pytensor.looping.shift` lets PyTensor handle this more efficiently.
It tells the loop that `older` and `newer` are two points in the history
of a single state. The step only needs to supply the new sum.

```{testcode}
from pytensor.looping import shift

start = shift([1, 1], by=(-2, -1))
```

`shift` returns a `ShiftedArg` that pairs a tensor of initial values,
oldest first, with the offsets in `by`. Here `-2` means two steps ago
and `-1` means one step ago.

Inside the step, unpacking `carry` gives one symbolic value per offset,
in the order requested. Returning `carry.push(older + newer)` advances
the history by one position. The first update takes `[1, 1]` to `[1, 2]`.

```{testcode}
def fibonacci(carry, _):
    older, newer = carry
    return carry.push(older + newer), None

final, _ = pytensor.loop(fibonacci, init=start, length=steps)
```

For each shifted carry, call `push` on that input and return the result in
the same position. Inside the step, you cannot index the result of `push`.
To collect the new value, write `return carry.push(value), value`.

Like `start`, the final carry is a `ShiftedArg` with offsets `(-2, -1)`.
You can unpack it as `older, newer = final` just as you did inside the
step. Use `final[:]` to get both values as one tensor or `final[-1]` to
get just the last requested value. Here that is the latest Fibonacci number.

```{testcode}
evaluate = pytensor.function([steps], [final[:], final[-1]])
history, last = evaluate(5)
print(history.tolist(), int(last))
```

```{testoutput}
[8, 13] 13
```

If the oldest offset is `-k`, the loop uses the first `k` initial values
and keeps the last `k` values in `final.x`. This includes any gaps between
the requested offsets. For example, with `by=(-3, -1)` and a final history
of `[3, 5, 7]`, `final[:]` selects `[3, 7]` and `final.x` contains all three.

### Stopping at a threshold

Suppose we want the first Fibonacci number that reaches a limit.
Return a scalar Boolean as the third step result to stop the loop
after the current update.

```{testcode}
limit = pt.lscalar("limit")

def fibonacci_until(carry, _):
    older, newer = carry
    value = older + newer
    until = value >= limit
    return carry.push(value), None, until

final, _ = pytensor.loop(fibonacci_until, init=start, length=20)
```

With a stop condition, `length` or the available sequence length is
an upper bound. The stopping step is included in any collected outputs.
Here we return `None` in the second position because we only need the
last value. With a limit of 10, the loop computes 2, 3, 5, 8 and 13.

```{testcode}
run = pytensor.function([limit], final[-1])
print(int(run(10)))
```

```{testoutput}
13
```

### Reading adjacent sequence values

For a sequence, offsets look forward from the current input position.
They must be nonnegative and are read-only. With `by=(0, 1)`, each step
sees a pair of neighbors. Four inputs give three complete pairs.

```{testcode}
def difference(pair):
    left, right = pair
    return right - left

samples = pt.vector("samples")
changes = pytensor.looping.map(difference, shift(samples, by=(0, 1)))
differences = pytensor.function([samples], changes)
print(differences([1.0, 4.0, 9.0, 16.0]).tolist())
```

```{testoutput}
[3.0, 5.0, 7.0]
```

For a sequence of length `T`, the largest offset `m` leaves
`T - m` complete steps. To process a sequence backwards, reverse
its time axis before passing it to the loop.

(looping_truncated_gradients)=
## Truncated gradients

By default, `truncate_gradient=-1` differentiates through every step.
With `truncate_gradient=k`, backpropagation visits only the last `k`
steps. The forward calculation is unchanged.

Consider adding `weight * x` at every step. For inputs 1, 10 and 100,
the full derivative of the final total with respect to `weight` is 111.
Keeping the last two steps gives 110.

```{testcode}
weight = pt.scalar("weight")
inputs = pt.vector("inputs")

def accumulate(total, x):
    return total + weight * x, None

total, _ = pytensor.loop(
    accumulate, init=pt.zeros(()), xs=inputs, truncate_gradient=2
)
derivative = pt.grad(total, weight)
evaluate = pytensor.function([inputs, weight], [total, derivative])
value, slope = evaluate([1.0, 10.0, 100.0], 2.0)
print(float(value), float(slope))
```

```{testoutput}
222.0 110.0
```

Each retained step contributes to the gradient of `weight`. Binding
`weight` with `functools.partial` gives the same gradient as reading it
from the surrounding scope.

## Random draws and shared variables

The carry connects iterations within a call. An update passed to
{func}`pytensor.function` connects successive calls. For random draws,
pass the generator as the carry, return the next generator at each step
and collect the samples. Generator states cannot be stacked.

```{testcode}
rng = pt.random.shared_rng(seed=123)

def draw(state, _):
    next_state, sample = state.normal()
    return next_state, sample

final_rng, samples = pytensor.loop(draw, init=rng, length=3)
sample_three = pytensor.function([], samples, updates={rng: final_rng})

first = sample_three()
second = sample_three()
assert first.shape == second.shape == (3,)
assert (first != second).any()
```

Without the update, both calls would start from the same generator state.
The same pattern works for a shared tensor. Pass it as `init` and
compile with `updates={shared_state: final}`. See {ref}`looping_rng`
for a comparison of repeated and independent draws.

(looping_migration)=
## Migrating from `scan`

The user-facing {func}`pytensor.scan` function is deprecated. Both interfaces
build the same underlying `Scan` operation. The main change is how you
describe the state and choose which outputs to save.

For example, this legacy call keeps every value of a recurrence. Its step
receives the current input first, followed by the previous state and a
fixed coefficient.

```{testcode}
initial = pt.scalar("initial")
signal = pt.vector("signal")
rho = pt.scalar("rho")

def scan_step(x, previous, rho):
    return rho * previous + x

old_values = pytensor.scan(
    scan_step,
    sequences=signal,
    outputs_info=initial,
    non_sequences=[rho],
    return_updates=False,
)
```

With `pytensor.loop`, the carry comes first and the step captures `rho`.
Return the updated state twice to reproduce the original trace.

```{testcode}
def loop_step(previous, x):
    updated = rho * previous + x
    return updated, updated

final, values = pytensor.loop(loop_step, init=initial, xs=signal)

compare = pytensor.function([initial, signal, rho], [old_values, values])
old, new = compare(0.0, [2.0, 3.0, 4.0], 0.5)
print(old.tolist(), new.tolist())
```

```{testoutput}
[2.0, 4.0, 6.0] [2.0, 4.0, 6.0]
```

For a nonempty sequence, `final` corresponds to `old_values[-1]`.
For an empty sequence, `final` is `initial` and indexing the old trace
would fail.

| Legacy `scan` | Equivalent in `loop` |
| --- | --- |
| `sequences` | `xs`. A single tensor is one sequence. Lists and tuples keep their structure. |
| Recurrent `outputs_info` | Supply the initial state as `init` and return its update first. |
| `None` in `outputs_info` | Put the value in the second step result to collect it without carrying it. |
| `non_sequences` | Capture the variables from the surrounding scope or {ref}`bind them explicitly with functools.partial <looping_fixed_parameters>`. |
| `n_steps` | `length` |
| `go_backwards=True` | Reverse each input sequence along its time axis. |
| `taps` | Use `shift` with negative offsets for state or nonnegative offsets for inputs. |
| `until(condition)` | Return `condition` as the third step result. |
| Updates dictionary | Carry the state explicitly and pass the final state to `pytensor.function` as an update. |
| `mode` | Set the compilation mode on `pytensor.function`. |
| `allow_gc` | Set `pytensor.config.scan__allow_gc` before building the loop. |
| `profile` | Enable `pytensor.config.profile` when compiling with the CVM backend. Use `name` to identify the loop in the report. |

### Migrating the loop helpers

The legacy `pytensor.map`, `reduce`, `foldl`, `foldr` and `filter` helpers
are also deprecated. For a single sequence `xs`, use the following patterns.

| Legacy call with `return_updates=False` | Equivalent loop |
| --- | --- |
| `pytensor.map(f, xs)` | `ys = pytensor.looping.map(f, xs)` |
| `reduce(f, xs, start)` or `foldl(f, xs, start)` | `final, _ = pytensor.loop(lambda c, x: (f(x, c), None), start, xs)` |
| `foldr(f, xs, start)` | `final, _ = pytensor.loop(lambda c, x: (f(x, c), None), start, xs[::-1])` |

With several sequences, {func}`pytensor.looping.map` passes their slices
as a single argument with the structure of `xs`. For example, use
`pytensor.looping.map(lambda pair: f(*pair), (xs, zs))` for a function
that takes two arguments. Capture fixed parameters in the step.
For shared variable updates or early stopping, use `pytensor.loop`.

For reductions over an empty sequence, the loop returns `start` as the
final carry. For `filter`, use Boolean indexing such as `xs[xs > 0]`.
If the predicate needs a loop, use `xs[pytensor.looping.map(predicate, xs)]`.

See {ref}`lib_scan` for the legacy calling conventions and
{ref}`scan_internals` for the implementation.

:::{toctree}
:hidden:

scan
:::

## API reference

:::{module} pytensor.looping
:::

```{eval-rst}
.. autofunction:: loop

.. autofunction:: map

.. autofunction:: shift

.. autoclass:: ShiftedArg
   :members: push

.. autoclass:: InnerShiftedArg
```
