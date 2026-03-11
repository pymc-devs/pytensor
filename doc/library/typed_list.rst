.. _libdoc_typed_list:

===============================
:mod:`typed_list` -- Typed List
===============================

.. note::

    This has been added in release 0.7.

.. note::

    This works, but is not well integrated with the rest of PyTensor. If
    speed is important, it is probably better to pad to a dense
    tensor.

This is a type that represents a list in PyTensor. All elements must have
the same PyTensor type. Here is an example:

>>> import pytensor.typed_list
>>> tl = pytensor.typed_list.TypedListType(pytensor.tensor.fvector)()
>>> v = pytensor.tensor.fvector()
>>> o = pytensor.typed_list.append(tl, v)
>>> f = pytensor.function([tl, v], o)
>>> f([[1, 2, 3], [4, 5]], [2])
[array([1., 2., 3.], dtype=float32), array([4., 5.], dtype=float32), array([2.], dtype=float32)]

To process a typed list with :func:`pytensor.loop`, iterate over
its indices and capture the list in the step. The vectors can have
different lengths because each step returns a scalar sum.

>>> indices = pytensor.tensor.arange(pytensor.typed_list.length(tl))
>>> _, sums = pytensor.loop(lambda _, i: (None, tl[i].sum()), init=None, xs=indices)
>>> f = pytensor.function([tl], sums)
>>> f([[1, 2, 3], [4, 5]])
array([6., 9.], dtype=float32)

.. automodule:: pytensor.typed_list.basic
    :members:
