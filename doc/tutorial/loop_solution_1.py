"""Evaluate a polynomial with Horner's method."""

import pytensor
import pytensor.tensor as pt


coefficients = pt.vector("coefficients")
x = pt.scalar("x")


def step(carry, coefficient):
    return carry * x + coefficient, None


# Start with the highest power and keep only the final result.
value, _ = pytensor.loop(step, init=pt.zeros(()), xs=coefficients[::-1])
evaluate = pytensor.function([coefficients, x], value)

assert evaluate([1.0, 0.0, 2.0], 3.0) == 19.0
