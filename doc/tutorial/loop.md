(tutloop)=
# Writing a symbolic loop

You can use a Python `for` loop with PyTensor variables. But when does
the loop run?

PyTensor is lazy. When you write `a + b` for two symbolic variables,
PyTensor adds an operation to a computation graph. It computes the sum
later, when you call the compiled function. A Python `for` loop, on the
other hand, runs immediately, while you're building that graph.

## What a Python loop builds

Suppose a sensor reports a temperature every minute. To smooth the readings,
move the previous estimate halfway toward the latest reading. Starting at 6,
a reading of 10 gives an estimate of 8. The next reading must use 8 as
its starting point.

This dependence on the previous result is a *recurrence*. Let's use a
Python loop to build the calculation for the first three readings.

```{testcode}
import pytensor
import pytensor.tensor as pt

initial = pt.scalar("initial")
readings = pt.vector("readings")
alpha = pt.scalar("alpha")

estimate = initial
for i in range(3):
    estimate = estimate + alpha * (readings[i] - estimate)

first_three = pytensor.function([initial, readings, alpha], estimate)
print(float(first_three(6.0, [10.0, 14.0, 13.0, 16.0], 0.5)))
```

```{testoutput}
12.0
```

We passed four readings, but the graph only refers to `readings[0]`,
`readings[1]` and `readings[2]`. Python built three copies of the update,
each connected to the previous one. This is called *unrolling*.

Unrolling is fine for a few fixed steps. With 10,000 steps, PyTensor
would have 10,000 copies of the update to build and optimize. And we
can't write `range(readings.shape[0])` here. Python needs an integer now,
but the length of this vector is only known when we supply the data.

{func}`pytensor.loop` puts the iteration itself in the graph.
PyTensor builds the update once. The compiled function then runs it once
per reading, however many readings we pass in.

## Write one step

The value passed from one iteration to the next is called the carry.
Here the carry is the current estimate. The second argument to the step
is one slice of the input sequence.

```{testcode}
def smooth(estimate, reading):
    updated = estimate + alpha * (reading - estimate)
    return updated, updated
```

Why return `updated` twice? The first position answers *what does the
next step need?* The second answers *what do I want to record?* Here we
want both the running estimate and a history of all the estimates.

The step reads `alpha` from the surrounding scope. Its value stays fixed
across all iterations of a single call.

## Run the loop

Pass the initial estimate as `init` and the full sequence as `xs`.
The two results are the final carry and the stacked outputs.

```{testcode}
final, history = pytensor.loop(smooth, init=initial, xs=readings)
evaluate = pytensor.function([initial, readings, alpha], [final, history])

last, estimates = evaluate(6.0, [10.0, 14.0, 13.0], 0.5)
print(float(last))
print(estimates.tolist())
```

```{testoutput}
12.0
[8.0, 11.0, 12.0]
```

Follow the first return value down the table. Each outgoing estimate
becomes the incoming estimate on the next row.

| Step | Reading | Carry in | Carry out | Saved |
| --- | --- | --- | --- | --- |
| 1 | 10 | 6 | 8 | 8 |
| 2 | 14 | 8 | 11 | 11 |
| 3 | 13 | 11 | 12 | 12 |

The initial 6 never appears in the saved column. Now try the four readings
from the Python example. The same compiled function processes the fourth
reading too, moving the estimate from 12 to 14. With no readings, it
returns the initial estimate and an empty history.

```{testcode}
last, estimates = evaluate(6.0, [10.0, 14.0, 13.0, 16.0], 0.5)
print(float(last), estimates.tolist())

last, estimates = evaluate(6.0, [], 0.5)
print(float(last), estimates.tolist())
```

```{testoutput}
14.0 [8.0, 11.0, 12.0, 14.0]
6.0 []
```

:::{note}
PyTensor calls `smooth` once with symbolic arguments to build the graph.
A Python `print` or `list.append` in the step would run during graph
construction. Return the values you want to inspect in the second position
to see them at evaluation time.
:::

(looping_fixed_parameters)=
## Pass a fixed parameter explicitly

For a reusable step, you may want to make `alpha` an explicit parameter.
Use `functools.partial` to bind it before passing the step to `pytensor.loop`.

```{testcode}
from functools import partial

def smooth_explicit(estimate, reading, *, alpha):
    updated = estimate + alpha * (reading - estimate)
    return updated, updated

step = partial(smooth_explicit, alpha=alpha)
final, history = pytensor.loop(step, init=initial, xs=readings)
```

`partial` binds the symbolic variable `alpha`. You still supply its
numeric value when you call the compiled function, so you can change
the smoothing rate between calls.

```{testcode}
evaluate_explicit = pytensor.function([initial, readings, alpha], history)
print(evaluate_explicit(6.0, [10.0, 14.0, 13.0], 0.5).tolist())
print(evaluate_explicit(6.0, [10.0, 14.0, 13.0], 1.0).tolist())
```

```{testoutput}
[8.0, 11.0, 12.0]
[10.0, 14.0, 13.0]
```

## Keep only the final estimate

If you want one estimate per series, return `None` in the second position.
You can still differentiate the final estimate with respect to the starting
value.

```{testcode}
def smooth_final(estimate, reading):
    updated = estimate + alpha * (reading - estimate)
    return updated, None

final, _ = pytensor.loop(smooth_final, init=initial, xs=readings)
sensitivity = pt.grad(final, initial)
predict = pytensor.function([initial, readings, alpha], [final, sensitivity])

last, slope = predict(6.0, [10.0, 14.0, 13.0], 0.5)
print(float(last), float(slope))
```

```{testoutput}
12.0 0.125
```

Each step halves the influence of the starting value. After three steps,
raising the starting value by one raises the final estimate by
$(1/2)^3 = 0.125$.

(looping_dict_carry)=
## Skip invalid readings

Now the sensor sometimes reports an invalid reading. We want to keep the
previous estimate on those steps and count how many readings we used.
We still only want to plot the estimates.

We can use dictionaries for both the carry and the input sequences.
They serve different purposes, so each has its own keys.

* `init` gives the step a starting `estimate` and a `count` of zero.
* `xs` gives the step one `reading` and its `valid` flag at a time.

```{testcode}
valid = pt.vector("valid", dtype="bool")
initial_state = {"estimate": initial, "count": pt.as_tensor(0, dtype="int64")}
observations = {"reading": readings, "valid": valid}
```

The first value returned by the step must have the same structure as
`init`. Here that means a dictionary with both `estimate` and `count`.
Returning just the estimate or a tuple of the two values would fail.
The second value can have a different structure, so we can record just
the estimate.

```{testcode}
def smooth_valid(carry, row):
    estimate = carry["estimate"]
    candidate = estimate + alpha * (row["reading"] - estimate)
    updated = pt.switch(row["valid"], candidate, estimate)
    count = carry["count"] + row["valid"]
    return {"estimate": updated, "count": count}, updated

final, history = pytensor.loop(smooth_valid, init=initial_state, xs=observations)
```

`final` is a dictionary with the same keys as `initial_state`. Only
`history` has a time axis. When the reading of 100 is marked invalid,
{func}`~pytensor.tensor.switch` keeps the estimate at 8 and adding the
false flag leaves the count unchanged.

```{testcode}
evaluate_valid = pytensor.function(
    [initial, readings, valid, alpha],
    [final["estimate"], final["count"], history],
)
last, used, estimates = evaluate_valid(
    6.0, [10.0, 100.0, 14.0], [True, False, True], 0.5
)
print(float(last), int(used), estimates.tolist())
```

```{testoutput}
11.0 2 [8.0, 8.0, 11.0]
```

## Exercise

Evaluate a polynomial without storing its intermediate values. The coefficients
`[1, 0, 2]` represent $1 + 0x + 2x^2$. At $x = 3$ the result
should be 19.

Start with a scalar carry of zero. Read the coefficients in reverse order
and update the carry with `carry * x + coefficient`. Which value belongs
in `xs`? Which one can the step capture?

{download}`Download the worked solution <loop_solution_1.py>`

## Where to go next

* {ref}`Look up step signatures and shapes <lib_looping>`.
* {ref}`Use several previous values or stop early <looping_history>`.
* {ref}`Convert an existing scan call <looping_migration>`.
