.. _glossary:

Glossary
========

.. testsetup::

   import pytensor
   import pytensor.tensor as pt

.. glossary::

    Apply
        Instances of :class:`~pytensor.graph.basic.Apply` represent the application of an :term:`Op`
        to some input :term:`Variable` (or variables) to produce some output
        :term:`Variable` (or variables).  They are like the application of a [symbolic]
        mathematical function to some [symbolic] inputs.

    Broadcasting
        Broadcasting is a mechanism which allows tensors with
        different numbers of dimensions to be used in element-by-element
        (i.e. element-wise) computations.  It works by
        (virtually) replicating the smaller tensor along
        the dimensions that it is lacking.

        For more detail, see :ref:`tutbroadcasting`, and also
        * `SciPy documentation about numpy's broadcasting <http://www.scipy.org/EricsBroadcastingDoc>`_
        * `OnLamp article about numpy's broadcasting <http://www.onlamp.com/pub/a/python/2000/09/27/numerically.html>`_

    Canonicalize
        The first rewrite phase of compilation. It rewrites equivalent
        expressions into one standard form, so that later rewrites have
        fewer patterns to match.

    Client
        An :term:`Apply` node that takes a :term:`Variable` as an input.
        ``fgraph.clients[var]`` lists the clients of ``var`` as pairs of the
        node and the position of ``var`` among its inputs.

    Constant
        A variable with an immutable value.
        For example, when you type

        >>> x = pt.ivector()
        >>> y = x + 3

        Then a `constant` is created to represent the ``3`` in the graph.

        See also: :class:`graph.basic.Constant`


    Elemwise
        An element-wise operation ``f`` on two tensor variables ``M`` and ``N``
        is one such that::

          f(M, N)[i, j] == f(M[i, j], N[i, j])

        In other words, each element of an input matrix is combined
        with the corresponding element of the other(s). There are no
        dependencies between elements whose ``[i, j]`` coordinates do
        not correspond, so an element-wise operation is like a scalar
        operation generalized along several dimensions.  Element-wise
        operations are defined for tensors of different numbers of dimensions by
        :term:`broadcasting` the smaller ones.
        The :class:`~pytensor.graph.op.Op` responsible for performing element-wise computations
        is :class:`Elemwise`.

    Expression
        See :term:`Apply`

    Expression Graph
        A directed, acyclic set of connected :term:`Variable` and
        :term:`Apply` nodes that express symbolic functional relationship
        between variables.  You use PyTensor by defining expression graphs, and
        then compiling them with :term:`pytensor.function`.

        See also :term:`Variable`, :term:`Op`, :term:`Apply`, and
        :term:`Type`, or read more about :ref:`graphstructures`.

    Destructive
        An :term:`Op` is destructive--of particular input(s)--if its
        computation requires that one or more inputs be overwritten or
        otherwise invalidated.  For example, :term:`inplace`\ :class:`~pytensor.graph.op.Op`\s are
        destructive.  Destructive :class:`~pytensor.graph.op.Op`\s can sometimes be faster than
        non-destructive alternatives.  PyTensor encourages users not to put
        destructive :class:`~pytensor.graph.op.Op`\s into graphs that are given to :term:`pytensor.function`,
        but instead to trust the rewrites to insert destructive :class:`~pytensor.graph.op.Op`\s
        judiciously.

        Destructive :class:`~pytensor.graph.op.Op`\s are indicated via a :attr:`Op.destroy_map <pytensor.graph.op.Op.destroy_map>` attribute. (See
        :class:`~pytensor.graph.op.Op`.


    Graph
        see :term:`expression graph`

    Inplace
        Inplace computations are computations that destroy their inputs as a
        side-effect.  For example, if you iterate over a matrix and double
        every element, this is an inplace operation because when you are done,
        the original input has been overwritten.  :class:`~pytensor.graph.op.Op`\s representing inplace
        computations are :term:`destructive`, and by default these can only be
        inserted by rewrites, not user code.

    Linker
        A :class:`Linker` instance responsible for "running" the compiled
        function.  Among other things, the linker determines whether
        computations are carried out with
        C or Python code.

    Mode
        A :class:`Mode` instance specifying an :term:`optimizer` and a :term:`linker` that is
        passed to :term:`pytensor.function`.  It parametrizes how an expression
        graph is converted to a callable object.

    Op
        The ``.op`` of an :term:`Apply`, together with its symbolic inputs
        fully determines what kind of computation will be carried out for that
        :class:`~pytensor.graph.basic.Apply` at run-time.  Mathematical functions such as addition
        (i.e. :func:`pytensor.tensor.add`) and indexing ``x[i]`` are :class:`~pytensor.graph.op.Op`\s
        in PyTensor.  Much of the library documentation is devoted to describing
        the various :class:`~pytensor.graph.op.Op`\s that are provided with PyTensor, but you can add
        more.

        See also :term:`Variable`, :term:`Type`, and :term:`Apply`,
        or read more about :ref:`graphstructures`.

    Rewriter
        A function or class that transforms an PyTensor :term:`graph`.

    Optimizer
        An instance of a :term:`rewriter` that has the capacity to provide
        an improvement to the performance of a graph.

    Pure
        An :term:`Op` is *pure* if it has no :term:`destructive` side-effects.

    Storage
        The memory that is used to store the value of a :class:`~pytensor.graph.basic.Variable`.  In most
        cases storage is internal to a compiled function, but in some cases
        (such as :term:`constant` and :term:`shared variable <shared variable>` the storage is not internal.

    Shared Variable
        A :term:`Variable` whose value may be shared between multiple functions.  See :func:`shared <shared.shared>` and :func:`pytensor.function <function.function>`.

    Specialize
        The rewrite phase that follows :term:`stabilize`. It replaces general
        operations with faster special cases, such as ``x ** 2`` with
        ``sqr(x)``.

    Stabilize
        The rewrite phase that follows :term:`canonicalize`. It replaces
        expressions that lose floating-point precision with stable
        equivalents, such as ``log(1 + x)`` with ``log1p(x)``.

    pytensor.function
        The interface for PyTensor's compilation from symbolic expression graphs
        to callable objects.  See :func:`function.function`.

    Type
        The ``.type`` of a
        :term:`Variable` indicates what kinds of values might be computed for it in a
        compiled graph.
        An instance that inherits from :class:`Type`, and is used as the
        ``.type`` attribute of a :term:`Variable`.

        See also :term:`Variable`, :term:`Op`, and :term:`Apply`,
        or read more about :ref:`graphstructures`.

    Variable
        The the main data structure you work with when using PyTensor.
        For example,

        >>> x = pt.ivector()
        >>> y = -x**2

        ``x`` and ``y`` are both :class:`~pytensor.graph.basic.Variable`\s, i.e. instances of the :class:`~pytensor.graph.basic.Variable` class.

        See also :term:`Type`, :term:`Op`, and :term:`Apply`,
        or read more about :ref:`graphstructures`.

    View
        Some tensor :class:`~pytensor.graph.op.Op`\s (such as :class:`Subtensor` and :class:`DimShuffle`) can be computed in
        constant time by simply re-indexing their inputs.   The outputs of
        such :class:`~pytensor.graph.op.Op`\s are views because their
        storage might be aliased to the storage of other variables (the inputs
        of the :class:`~pytensor.graph.basic.Apply`).  It is important for PyTensor to know which :class:`~pytensor.graph.basic.Variable`\s are
        views of which other ones in order to introduce :term:`Destructive`
        :class:`~pytensor.graph.op.Op`\s correctly.

        :class:`~pytensor.graph.op.Op`\s that are views have their :attr:`Op.view_map <pytensor.graph.op.Op.view_map>` attributes set.
