
.. _libdoc:
.. _Library documentation:

=================
API Documentation
=================

This documentation covers PyTensor module-wise.  This is suited to finding the
Types and Ops that you can use to build and compile expression graphs.

Modules
=======

.. toctree::
   :maxdepth: 1

   assumptions
   compile/index
   config
   d3viz/index
   graph/index
   link/index
   looping
   misc/pkl_utils
   printing
   sparse/index
   tensor/index
   typed_list
   xtensor/index

.. module:: pytensor
   :platform: Unix, Windows
   :synopsis: PyTensor top-level import
.. moduleauthor:: LISA

The following sections list common entry points for building and compiling graphs.

Graph
=====

.. function:: shared(...)

   Alias for :func:`pytensor.compile.sharedvalue.shared`

.. function:: function(...)

   Alias for :func:`pytensor.compile.maker.function`

Control flow
============

.. function:: loop(...)

   Alias for :func:`pytensor.looping.loop`. See :ref:`tutloop` for a worked
   example and :ref:`lib_looping` for the full guide.

See :ref:`looping_migration` to update code that uses the
:ref:`legacy scan interface <lib_scan>`.

.. autofunction:: pytensor.ifelse

Convert to Variable
====================

.. autofunction:: pytensor.basic.as_symbolic(...)

Wrap JAX functions
==================

.. autofunction:: wrap_jax(...)

   Alias for :func:`pytensor.link.jax.ops.wrap_jax`

Debug
=====

.. autofunction:: pytensor.dprint(...)

   Alias for :func:`pytensor.printing.debugprint`
