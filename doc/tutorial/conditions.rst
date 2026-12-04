.. _tutconditions:

==========
Conditions
==========

IfElse vs Switch
================


``switch`` selects elementwise between two tensors and evaluates both branches.
``ifelse`` uses a scalar condition to select an entire branch. Whether it skips
computations in the other branch depends on the compilation mode.

The ``vm`` and ``cvm`` linkers use a stack to request inputs as they are needed.
They can skip shared computations whenever none of the selected branches needs them.

Numba and JAX rely on a rewrite enabled in their standard compilation modes. The
rewrite moves eligible computations into separate functions for each branch. At
runtime, only the selected branch function runs. Computations that remain outside
those functions, such as work shared by separate ``ifelse`` expressions, can still
run eagerly. PyTorch and MLX evaluate both branches before selecting the result.

**Example**


.. testcode::

   from pytensor import tensor as pt
   from pytensor.conditional import ifelse
   import pytensor, time, numpy

   a,b = pt.scalars('a', 'b')
   x,y = pt.matrices('x', 'y')

   z_switch = pt.switch(pt.lt(a, b), pt.mean(x), pt.mean(y))
   z_lazy = ifelse(pt.lt(a, b), pt.mean(x), pt.mean(y))

   f_switch = pytensor.function([a, b, x, y], z_switch,
                              mode=pytensor.compile.mode.Mode(linker='vm'))
   f_lazyifelse = pytensor.function([a, b, x, y], z_lazy,
                                  mode=pytensor.compile.mode.Mode(linker='vm'))

   val1 = 0.
   val2 = 1.
   big_mat1 = numpy.ones((10000, 1000))
   big_mat2 = numpy.ones((10000, 1000))

   n_times = 10

   tic = time.perf_counter()
   for i in range(n_times):
       f_switch(val1, val2, big_mat1, big_mat2)
   print('time spent evaluating both values %f sec' % (time.perf_counter() - tic))

   tic = time.perf_counter()
   for i in range(n_times):
       f_lazyifelse(val1, val2, big_mat1, big_mat2)
   print('time spent evaluating one value %f sec' % (time.perf_counter() - tic))

.. testoutput::
   :hide:
   :options: +ELLIPSIS

   time spent evaluating both values ... sec
   time spent evaluating one value ... sec

In this example, the ``IfElse`` op spends less time (about half as much) than ``Switch``
since it computes only one variable out of the two.

.. code-block:: none

   $ python ifelse_switch.py
   time spent evaluating both values 0.6700 sec
   time spent evaluating one value 0.3500 sec

There is no automatic rewrite replacing a ``switch`` with a
broadcasted scalar to an ``ifelse``, as this is not always faster. See
this `ticket <http://www.assembla.com/spaces/theano/tickets/764>`_.

