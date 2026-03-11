.. _lib_scan:

=========================
Legacy ``scan`` interface
=========================

.. warning::

   ``pytensor.scan`` and its helpers ``map``, ``reduce``, ``foldl``, ``foldr``
   and ``filter`` are deprecated. For new code, start with :ref:`tutloop`.
   To update an existing call, see :ref:`looping_migration`.

This page documents the positional arguments, output histories and update
dictionaries used by existing ``scan`` programs. The underlying ``Scan``
operation still powers :func:`pytensor.loop`. Its implementation
is described in :ref:`scan_internals`.


.. _looping_migration:

Migrating from ``scan``
=======================

Both :func:`pytensor.scan` and :func:`pytensor.loop` build the same
underlying ``Scan`` operation. The main change is how you describe the
state and choose which outputs to save.

For example, this legacy call keeps every value of a recurrence. Its step
receives the current input first, followed by the previous state and a
fixed coefficient.

.. testcode:: migration

    import pytensor
    import pytensor.tensor as pt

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

With ``pytensor.loop``, the carry comes first and the step captures ``rho``.
Return the updated state twice to reproduce the original trace.

.. testcode:: migration

    def loop_step(previous, x):
        updated = rho * previous + x
        return updated, updated

    final, values = pytensor.loop(loop_step, init=initial, xs=signal)

    compare = pytensor.function([initial, signal, rho], [old_values, values])
    old, new = compare(0.0, [2.0, 3.0, 4.0], 0.5)
    print(old.tolist(), new.tolist())

.. testoutput:: migration

    [2.0, 4.0, 6.0] [2.0, 4.0, 6.0]

For a nonempty sequence, ``final`` corresponds to ``old_values[-1]``.
For an empty sequence, ``final`` is ``initial`` and indexing the old trace
would fail.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Legacy ``scan``
     - Equivalent in ``loop``
   * - ``sequences``
     - ``xs``. A single tensor is one sequence. Lists and tuples keep their
       structure.
   * - Recurrent ``outputs_info``
     - Supply the initial state as ``init`` and return its update first.
   * - ``None`` in ``outputs_info``
     - Put the value in the second step result to collect it without carrying it.
   * - ``non_sequences``
     - Capture the variables from the surrounding scope or
       :ref:`bind them explicitly with functools.partial <looping_fixed_parameters>`.
   * - ``n_steps``
     - ``length``
   * - ``truncate_gradient=k``
     - For a final-state loss with ``0 < k < xs.shape[0]``, run ``loop`` on
       ``xs[:-k]``. Use ``pytensor.gradient.disconnected_grad(carry)`` as ``init``
       for a second loop on ``xs[-k:]``.
   * - ``go_backwards=True``
     - Reverse each input sequence along its time axis.
   * - ``taps``
     - Use ``shift`` with negative offsets for state or nonnegative offsets for
       inputs.
   * - ``until(condition)``
     - Return ``condition`` as the third step result.
   * - Updates dictionary
     - Carry the state explicitly and pass the final state to ``pytensor.function``
       as an update.
   * - ``mode``
     - Set the compilation mode on ``pytensor.function``.
   * - ``allow_gc``
     - Set ``pytensor.config.scan__allow_gc`` before building the loop.
   * - ``profile``
     - Enable ``pytensor.config.profile`` when compiling with the CVM backend. Use
       ``name`` to identify the loop in the report.


Migrating the loop helpers
--------------------------

The legacy ``pytensor.map``, ``reduce``, ``foldl``, ``foldr`` and ``filter`` helpers
are also deprecated. For a single sequence ``xs``, use the following patterns.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Legacy call with ``return_updates=False``
     - Equivalent loop
   * - ``pytensor.map(f, xs)``
     - ``ys = pytensor.looping.map(f, xs)``
   * - ``reduce(f, xs, start)`` or ``foldl(f, xs, start)``
     - ``final, _ = pytensor.loop(lambda c, x: (f(x, c), None), start, xs)``
   * - ``foldr(f, xs, start)``
     - ``final, _ = pytensor.loop(lambda c, x: (f(x, c), None), start, xs[::-1])``

With several sequences, :func:`pytensor.looping.map` passes their slices
as a single argument with the structure of ``xs``. For example, use
``pytensor.looping.map(lambda pair: f(*pair), (xs, zs))`` for a function
that takes two arguments. Capture fixed parameters in the step.
For shared variable updates or early stopping, use ``pytensor.loop``.

For reductions over an empty sequence, the loop returns ``start`` as the
final carry. For ``filter``, use Boolean indexing such as ``xs[xs > 0]``.
If the predicate needs a loop, use ``xs[pytensor.looping.map(predicate, xs)]``.


Guide
=====


Simple loop with accumulation:  Computing :math:`A^k`
-----------------------------------------------------

Assume that, given *k* you want to get ``A**k`` using a loop.
More precisely, if *A* is a tensor you want to compute
``A**k`` elemwise. The python/numpy code might look like:

.. code-block:: python

  result = 1
  for i in range(k):
      result = result * A

There are three things here that we need to handle: the initial value
assigned to ``result``, the accumulation of results in ``result``, and
the unchanging variable ``A``. Unchanging variables are passed to scan as
``non_sequences``. Initialization occurs in ``outputs_info``, and the accumulation
happens automatically.

The equivalent PyTensor code would be:

.. testcode::

  import pytensor
  import pytensor.tensor as pt

  k = pt.iscalar("k")
  A = pt.vector("A")

  # Symbolic description of the result
  result, updates = pytensor.scan(fn=lambda prior_result, A: prior_result * A,
                                outputs_info=pt.ones_like(A),
                                non_sequences=A,
                                n_steps=k)

  # We only care about A**k, but scan has provided us with A**1 through A**k.
  # Discard the values that we don't care about. Scan is smart enough to
  # notice this and not waste memory saving them.
  final_result = result[-1]

  # compiled function that returns A**k
  power = pytensor.function(inputs=[A,k], outputs=final_result, updates=updates)

  print(power([1, 2, 3], 2).tolist())
  print(power([1, 2, 3], 4).tolist())

.. testoutput::

    [1.0, 4.0, 9.0]
    [1.0, 16.0, 81.0]

Let us go through the example line by line. What we did is first to
construct a function (using a lambda expression) that given ``prior_result`` and
``A`` returns ``prior_result * A``. The order of parameters is fixed by scan:
the output of the prior call to ``fn`` (or the initial value, initially)
is the first parameter, followed by all non-sequences.

Next we initialize the output as a tensor with same shape and dtype as ``A``,
filled with ones. We give ``A`` to scan as a non sequence parameter and
specify the number of steps ``k`` to iterate over our lambda expression.

For a vector ``A``, ``result`` is a matrix with one row per step.
The function uses only ``result[-1]``, so PyTensor can avoid storing the
entire history. The updates dictionary is empty in this example.


Iterating over the first dimension of a tensor: Calculating a polynomial
------------------------------------------------------------------------
In addition to looping a fixed number of times, scan can iterate over
the leading dimension of tensors (similar to Python's ``for x in a_list``).

The tensor(s) to be looped over should be provided to scan using the
``sequences`` keyword argument.

Here's an example that builds a symbolic calculation of a polynomial
from a list of its coefficients:

.. testcode::

    import numpy

    coefficients = pytensor.tensor.vector("coefficients")
    x = pt.scalar("x")

    max_coefficients_supported = 10000

    # Generate the components of the polynomial
    components, updates = pytensor.scan(fn=lambda coefficient, power, free_variable: coefficient * (free_variable ** power),
                                      outputs_info=None,
                                      sequences=[coefficients, pytensor.tensor.arange(max_coefficients_supported)],
                                      non_sequences=x)
    # Sum them up
    polynomial = components.sum()

    # Compile a function
    calculate_polynomial = pytensor.function(inputs=[coefficients, x], outputs=polynomial)

    # Test
    test_coefficients = numpy.asarray([1, 0, 2], dtype=numpy.float32)
    test_value = 3
    print(calculate_polynomial(test_coefficients, test_value))
    print(1.0 * (3 ** 0) + 0.0 * (3 ** 1) + 2.0 * (3 ** 2))

.. testoutput::

    19.0
    19.0

There are a few things to note here.

First, we calculate the polynomial by first generating each of the coefficients, and
then summing them at the end. (We could also have accumulated them along the way, and then
taken the last one, which would have been more memory-efficient, but this is an example.)

Second, there is no accumulation of results, we can set ``outputs_info`` to ``None``. This indicates
to scan that it doesn't need to pass the prior result to ``fn``.

The general order of function parameters to ``fn`` is::

    sequences (if any), prior result(s) (if needed), non-sequences (if any)

Third, there's a handy trick used to simulate python's ``enumerate``: simply include
``pytensor.tensor.arange`` to the sequences.

Fourth, given multiple sequences of uneven lengths, scan will truncate to the shortest of them.
This makes it safe to pass a very long arange, which we need to do for generality, since
arange must have its length specified at creation time.


Simple accumulation into a scalar, ditching lambda
--------------------------------------------------

Although this example would seem almost self-explanatory, it stresses a
pitfall to be careful of: the initial output state that is supplied, that is
``outputs_info``, must be of a **shape similar to that of the output variable**
generated at each iteration and moreover, it **must not involve an implicit
downcast** of the latter.

.. testcode::


    import numpy as np
    import pytensor
    import pytensor.tensor as pt

    up_to = pt.iscalar("up_to")

    # define a named function, rather than using lambda
    def accumulate_by_adding(arange_val, sum_to_date):
        return sum_to_date + arange_val
    seq = pt.arange(up_to)

    # An unauthorized implicit downcast from the dtype of 'seq', to that of
    # 'pt.as_tensor_variable(0)' which is of dtype 'int8' by default would occur
    # if this instruction were to be used instead of the next one:
    # outputs_info = pt.as_tensor_variable(0)

    outputs_info = pt.as_tensor_variable(np.asarray(0, seq.dtype))
    scan_result, scan_updates = pytensor.scan(fn=accumulate_by_adding,
                                            outputs_info=outputs_info,
                                            sequences=seq)
    triangular_sequence = pytensor.function(inputs=[up_to], outputs=scan_result)

    # test
    some_num = 15
    print(triangular_sequence(some_num))
    print([n * (n + 1) // 2 for n in range(some_num)])

.. testoutput::

    [  0   1   3   6  10  15  21  28  36  45  55  66  78  91 105]
    [0, 1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105]

Another simple example
----------------------

Unlike some of the prior examples, this one is hard to reproduce except by using scan.

This takes a sequence of array indices, and values to place there,
and a "model" output array (whose shape and dtype will be mimicked),
and produces a sequence of arrays with the shape and dtype of the model,
with all values set to zero except at the provided array indices.

.. testcode::

    location = pt.imatrix("location")
    values = pt.vector("values")
    output_model = pt.matrix("output_model")

    def set_value_at_position(a_location, a_value, output_model):
        zeros = pt.zeros_like(output_model)
        zeros_subtensor = zeros[a_location[0], a_location[1]]
        return pt.set_subtensor(zeros_subtensor, a_value)

    result, updates = pytensor.scan(fn=set_value_at_position,
                                  outputs_info=None,
                                  sequences=[location, values],
                                  non_sequences=output_model)

    assign_values_at_positions = pytensor.function(inputs=[location, values, output_model], outputs=result)

    # test
    test_locations = numpy.asarray([[1, 1], [2, 3]], dtype=numpy.int32)
    test_values = numpy.asarray([42, 50], dtype=numpy.float32)
    test_output_model = numpy.zeros((5, 5), dtype=numpy.float32)
    matrices = assign_values_at_positions(test_locations, test_values, test_output_model)
    print(matrices.shape)
    print(matrices[matrices != 0].tolist())

.. testoutput::

    (2, 5, 5)
    [42.0, 50.0]

This demonstrates that you can introduce new PyTensor variables into a scan function.


.. _lib_scan_shared_variables:

Using shared variables - Gibbs sampling
---------------------------------------

Another useful feature of scan, is that it can handle shared variables.
For example, if we want to implement a Gibbs chain of length 10 we would do
the following:

.. testcode:: scan1

    import pytensor
    import pytensor.tensor as pt
    import numpy as np

    rng = np.random.default_rng(203940)
    W_values = rng.uniform(size=(2, 2))
    bvis_values = rng.uniform(size=(2,))
    bhid_values = rng.uniform(size=(2,))

    W = pytensor.shared(W_values)
    bvis = pytensor.shared(bvis_values)
    bhid = pytensor.shared(bhid_values)

    rng = pt.random.shared_rng(seed=1234, name="rng_h")

    def one_step(rng, vsample):
        hmean = pt.sigmoid(pt.dot(vsample, W) + bhid)
        next_rng, hsample = rng.binomial(1, hmean, size=hmean.shape)
        vmean = pt.sigmoid(pt.dot(hsample, W.T) + bvis)
        next_rng, vsample = next_rng.binomial(1, vmean, size=vsample.shape)

        return next_rng, vsample

    sample = pt.lvector()

    final_rng, values = pytensor.scan(
        one_step,
        outputs_info=[rng, sample],
        n_steps=10,
        return_updates=False,
    )

    gibbs10 = pytensor.function(
        [sample], values[-1],
        updates={rng: final_rng},
    )

The first, and probably most crucial observation is that the updates
dictionary becomes important in this case. It links a shared variable
with its updated value after k steps. In this case it tells how the
random generators get updated after 10 iterations. If you do not pass this
update dictionary to your function, you will always get the same 10
sets of random numbers. Look at this example :

.. testsetup:: scan2

   import pytensor

.. testcode:: scan2

    a = pytensor.shared(1)
    values, updates = pytensor.scan(lambda: {a: a+1}, n_steps=10)

In this case the lambda expression does not require any input parameters
and returns an update dictionary which tells how ``a`` should be updated
after each step of scan. If we write :

.. testcode:: scan2

    b = a + 1
    c = updates[a] + 1
    f = pytensor.function([], [b, c], updates=updates)

    print([int(value) for value in f()])
    print(int(a.get_value()))

.. testoutput:: scan2

   [2, 12]
   11

We will see that because ``b`` does not use the updated version of
``a``, it will be 2, ``c`` will be 12, while ``a.value`` is ``11``.
If we call the function again, ``b`` will become 12, ``c`` will be 22
and ``a.value`` 21. If we do not pass the ``updates`` dictionary to the
function, then ``a.value`` will always remain 1, ``b`` will always be 2 and
``c`` will always be ``12``.

The second observation is that if we use shared variables ( ``W``, ``bvis``,
``bhid``) but we do not iterate over them (i.e. scan doesn't really need to know
anything in particular about them, just that they are used inside the
function applied at each step) you do not need to pass them as arguments.
Scan will find them on its own and add them to the graph.
However, passing them to the scan function is a good practice, as it avoids
Scan Op calling any earlier (external) Op over and over. This results in a
simpler computational graph, which speeds up the rewriting and the
execution. To pass the shared variables to Scan you need to put them in a list
and give it to the ``non_sequences`` argument. Here is the Gibbs sampling code
updated:

.. testcode:: scan1

    W = pytensor.shared(W_values) # we assume that ``W_values`` contains the
                                # initial values of your weight matrix

    bvis = pytensor.shared(bvis_values)
    bhid = pytensor.shared(bhid_values)

    rng = pt.random.shared_rng(seed=1234, name="rng")

    # OneStep, with explicit use of the shared variables (W, bvis, bhid)
    def OneStep(rng, vsample, W, bvis, bhid):
        hmean = pt.sigmoid(pt.dot(vsample, W) + bhid)
        next_rng, hsample = rng.binomial(n=1, p=hmean, size=hmean.shape)
        vmean = pt.sigmoid(pt.dot(hsample, W.T) + bvis)
        next_rng, vsample = next_rng.binomial(n=1, p=vmean, size=vsample.shape)
        return next_rng, vsample,

    sample = pt.lvector()

    # The new scan, with the shared variables passed as non_sequences
    final_rng, values = pytensor.scan(
        fn=OneStep,
        outputs_info=[rng, sample],
        non_sequences=[W, bvis, bhid],
        n_steps=10,
        return_updates=False,
    )

    gibbs10 = pytensor.function(
        [sample], values[-1],
        updates={rng: final_rng})


.. _lib_scan_strict:

Using shared variables - the strict flag
----------------------------------------

As we just saw, passing the shared variables to scan may result in a simpler
computational graph, which speeds up the rewriting and the execution. A
good way to remember to pass every shared variable used during scan is to use
the ``strict`` flag. When set to true, scan checks that all the necessary shared
variables in ``fn`` are passed as explicit arguments to ``fn``. This has to be
ensured by the user. Otherwise, it will result in an error.

Using the original Gibbs sampling example, with ``strict=True`` added to the
``scan()`` call:

.. testcode:: scan1

    # Same OneStep as in original example, but without explicit non_sequences.
    def OneStep(rng, vsample) :
        hmean = pt.sigmoid(pt.dot(vsample, W) + bhid)
        next_rng, hsample = rng.binomial(n=1, p=hmean, size=hmean.shape)
        vmean = pt.sigmoid(pt.dot(hsample, W.T) + bvis)
        next_rng, vsample = next_rng.binomial(n=1, p=vmean, size=vsample.shape)
        return next_rng, vsample

    from pytensor.graph.utils import MissingInputError

    try:
        pytensor.scan(
            OneStep,
            outputs_info=[rng, sample],
            n_steps=10,
            strict=True,
            return_updates=False,
        )
    except MissingInputError as error:
        print(error)

.. testoutput:: scan1
    :options: +ELLIPSIS

    Inner graph implicitly depends on shared variable ...

The error indicates that ``OneStep`` relies on variables that are not passed
as arguments explicitly. Here is the correct version, with the shared
variables passed explicitly to ``OneStep`` and to scan:

.. testcode:: scan1

    # OneStep, with explicit use of the shared variables (W, bvis, bhid)
    def OneStep(rng, vsample, W, bvis, bhid) :
        hmean = pt.sigmoid(pt.dot(vsample, W) + bhid)
        next_rng, hsample = rng.binomial(n=1, p=hmean, size=hmean.shape)
        vmean = pt.sigmoid(pt.dot(hsample, W.T) + bvis)
        next_rng, vsample = next_rng.binomial(n=1, p=vmean, size=vsample.shape)
        return next_rng, vsample

    # The new scan, adding strict=True to the original call, and passing
    # explicitly W, bvis, and bhid as non-sequences.
    final_rng, values = pytensor.scan(
        OneStep,
        outputs_info=[rng, sample],
        non_sequences=[W, bvis, bhid],
        n_steps=10,
        strict=True,
        return_updates=False,
    )


Multiple outputs, several taps values - Recurrent Neural Network with Scan
--------------------------------------------------------------------------

The examples above showed simple uses of scan. However, scan also supports
referring not only to the prior result and the current sequence value, but
also looking back more than one step.

This is needed, for example, to implement a RNN using scan. Assume
that our RNN is defined as follows :

.. math::
  x(n) = \tanh( W x(n-1) + W^{in}_1 u(n) + W^{in}_2 u(n-4) +
  W^{feedback} y(n-1) )

  y(n) = W^{out} x(n- 3)

Note that this network is far from a classical recurrent neural
network and might be useless. The reason we defined as such
is to better illustrate the features of scan.

In this case we have a sequence over which we need to iterate ``u``,
and two outputs ``x`` and ``y``. To implement this with scan we first
construct a function that computes one iteration step :

.. testsetup:: scan3

   import pytensor
   from pytensor import tensor as pt

.. testcode:: scan3

  def oneStep(u_tm4, u_t, x_tm3, x_tm1, y_tm1, W, W_in_1, W_in_2,  W_feedback, W_out):

    x_t = pt.tanh(pt.dot(x_tm1, W) + \
                 pt.dot(u_t,   W_in_1) + \
                 pt.dot(u_tm4, W_in_2) + \
                 pt.dot(y_tm1, W_feedback))
    y_t = pt.dot(x_tm3, W_out)

    return [x_t, y_t]

As naming convention for the variables we used ``a_tmb`` to mean ``a`` at
``t-b`` and ``a_tpb`` to be ``a`` at ``t+b``.
Note the order in which the parameters are given, and in which the
result is returned. Try to respect chronological order among
the taps ( time slices of sequences or outputs) used. For scan is crucial only
for the variables representing the different time taps to be in the same order
as the one in which these taps are given. Also, not only taps should respect
an order, but also variables, since this is how scan figures out what should
be represented by what. Given that we have all
the PyTensor variables needed we construct our RNN as follows :

.. testcode:: scan3

   W = pt.matrix()
   W_in_1 = pt.matrix()
   W_in_2 = pt.matrix()
   W_feedback = pt.matrix()
   W_out = pt.matrix()

   u = pt.matrix() # it is a sequence of vectors
   x0 = pt.matrix() # initial state of x has to be a matrix, since
                   # it has to cover x[-3]
   y0 = pt.vector() # y0 is just a vector since scan has only to provide
                   # y[-1]


   ([x_vals, y_vals], updates) = pytensor.scan(fn=oneStep,
                                             sequences=dict(input=u, taps=[-4,-0]),
                                             outputs_info=[dict(initial=x0, taps=[-3,-1]), y0],
                                             non_sequences=[W, W_in_1, W_in_2, W_feedback, W_out],
                                             strict=True)
        # for second input y, scan adds -1 in output_taps by default



Now ``x_vals`` and ``y_vals`` are symbolic variables pointing to the
sequence of x and y values generated by iterating over u. The
``sequence_taps``, ``outputs_taps`` give to scan information about what
slices are exactly needed. Note that if we want to use ``x[t-k]`` we do
not need to also have ``x[t-(k-1)], x[t-(k-2)],..``, but when applying
the compiled function, the numpy array given to represent this sequence
should be large enough to cover this values. Assume that we compile the
above function, and we give as ``u`` the array ``uvals = [0,1,2,3,4,5,6,7,8]``.
By abusing notations, scan will consider ``uvals[0]`` as ``u[-4]``, and
will start scanning from ``uvals[4]`` towards the end.


Conditional ending of Scan
--------------------------

Scan can also be used as a ``repeat-until`` block. In such a case scan
will stop when either the maximal number of iteration is reached, or the
provided condition evaluates to True.

This example computes powers of two through the first value greater than
``max_value``. The output includes the step that triggers the stop condition.

.. testcode::

    from pytensor.scan.utils import until

    def power_of_2(previous_power, max_value):
        value = previous_power * 2
        return value, until(value > max_value)

    max_value = pt.scalar()
    values, _ = pytensor.scan(power_of_2,
                            outputs_info = pt.constant(1.),
                            non_sequences = max_value,
                            n_steps = 1024)

    f = pytensor.function([max_value], values)

    print(f(45).tolist())

.. testoutput::

    [2.0, 4.0, 8.0, 16.0, 32.0, 64.0]

As you can see, in order to terminate on condition, the only thing required
is that the inner function ``power_of_2`` to return also the condition
wrapped in the class ``pytensor.scan.utils.until``. The condition has to be
expressed in terms of the arguments of the inner function (in this case
``previous_power`` and ``max_value``).

As a rule, scan always expects the condition to be the last thing returned
by the inner function, otherwise an error will be raised.


Reducing Scan's memory usage
----------------------------

This section presents the ``scan_checkpoints`` function. In short, this
function reduces the memory usage of scan (at the cost of more computation
time) by not keeping in memory all the intermediate time steps of the loop,
and recomputing them when computing the gradients. This function is therefore
only useful if you need to compute the gradient of the output of scan with
respect to its inputs, and shouldn't be used otherwise.

Before going more into the details, here are its current limitations:

* It only works in the case where only the output of the last time step is
  needed, like when computing ``A**k`` or in an `encoder-decoder` setup.
* It only accepts sequences of the same length.
* If ``n_steps`` is specified, it has the same value as the length of any
  sequences.
* It is singly-recurrent, meaning that only the previous time step can be used
  to compute the current one (i.e. ``h[t]`` can only depend on ``h[t-1]``). In
  other words, ``taps`` can not be used in ``sequences`` and ``outputs_info``.

Often, in order to be able to compute the gradients through scan operations,
PyTensor needs to keep in memory some intermediate computations of scan. This
can sometimes use a prohibitively large amount of memory.
``scan_checkpoints`` allows to discard some of those intermediate steps and
recompute them again when computing the gradients. Its ``save_every_N`` argument
specifies the number time steps to do without storing the intermediate results.
For example, ``save_every_N = 4`` will reduce the memory usage by 4, while having
to recompute 3/4 time steps of the forward loop. Since the grad of scan is
about 6x slower than the forward, a ~20% slowdown is expected. Apart from the
``save_every_N`` argument and the current limitations, the usage of this function
is similar to the classic ``scan`` function.


Improving Scan's performance
----------------------------

This section covers some ways to improve performance of an PyTensor function
using Scan.


Minimizing Scan usage
^^^^^^^^^^^^^^^^^^^^^

Scan makes it possible to define simple and compact graphs that can do the
same work as much larger and more complicated graphs. However, it comes with
a significant overhead. As such, when performance is the objective, a good
rule of thumb is to perform as much of the computation as possible outside of
Scan. This may have the effect of increasing memory usage but can also
reduce the overhead introduces by using Scan.


Explicitly passing inputs of the inner function to scan
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

It is possible, inside of Scan, to use variables previously defined outside of
the Scan without explicitly passing them as inputs to the Scan. However, it is
often more efficient to explicitly pass them as non-sequence inputs instead.
Section :ref:`lib_scan_shared_variables` provides an explanation for this and
section :ref:`lib_scan_strict` describes the *strict* flag, a tool that Scan
provides to help ensure that the inputs to the function inside Scan have all
been provided as explicit inputs to the ``scan()`` function.


Deactivating garbage collecting in Scan
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Deactivating the garbage collection for Scan can allow it to reuse memory
between executions instead of always having to allocate new memory. This can
improve performance at the cost of increased memory usage. By default, Scan
reuses memory between iterations of the same execution but frees the memory
after the last iteration.

There are two ways to achieve this, using the PyTensor flag
``config.scan__allow_gc`` and setting it to False, or using the argument
``allow_gc`` of the function pytensor.scan() and set it to False (when a value
is not provided for this argument, the value of the flag
``config.scan__allow_gc`` is used).


Graph Rewrites
^^^^^^^^^^^^^^

This one is simple but still worth pointing out. PyTensor is able to
automatically recognize and rewrite many computation patterns. However, there
are patterns that PyTensor doesn't rewrite because doing so would change the
user interface (such as merging shared variables together into a single one,
for instance). Additionally, PyTensor doesn't catch every case that it could
rewrite and so it remains useful for performance that the user defines an
efficient graph in the first place. This is also the case, and sometimes even
more so, for the graph inside of Scan. This is because it will be executed
many times for every execution of the PyTensor function that contains it.

The `LSTM tutorial <http://deeplearning.net/tutorial/lstm.html>`_ on
`DeepLearning.net <http://deeplearning.net>`_ provides an example of a
rewrite that PyTensor cannot perform. Instead of performing many matrix
multiplications between matrix :math:`x_t` and each of the shared matrices
:math:`W_i`, :math:`W_c`, :math:`W_f` and :math:`W_o`, the matrices
:math:`W_*`, are merged into a single shared matrix :math:`W` and the graph
performs a single larger matrix multiplication between :math:`W` and
:math:`x_t`. The resulting matrix is then sliced to obtain the results of that
the small individual matrix multiplications would have produced. This
rewrite replaces several small and inefficient matrix multiplications by
a single larger one and thus improves performance at the cost of a potentially
higher memory usage.


Legacy API reference
====================

.. autofunction:: pytensor.scan

.. autofunction:: pytensor.scan.map
.. autofunction:: pytensor.scan.reduce
.. autofunction:: pytensor.scan.foldl
.. autofunction:: pytensor.scan.foldr
.. autofunction:: pytensor.scan.views.filter
.. autofunction:: pytensor.scan.scan_checkpoints
