nlsq.error\_messages module
============================

.. automodule:: nlsq.utils.error_messages
   :members:
   :noindex:
   :undoc-members:
   :show-inheritance:

Overview
--------

The ``error_messages`` module provides standardized error messages with helpful debugging information.

Key Features
------------

- **Standardized error messages** across the library
- **Helpful context** for debugging
- **Actionable suggestions** for fixing errors
- **Error classification** by category

Functions
---------

.. autofunction:: nlsq.utils.error_messages.format_error_message
   :noindex:
.. autofunction:: nlsq.utils.error_messages.analyze_failure
   :noindex:
.. autofunction:: nlsq.utils.error_messages.check_convergence_quality
   :noindex:

Example Usage
-------------

.. code-block:: python

   from nlsq.utils.error_messages import analyze_failure, format_error_message

   # result: an OptimizeResult whose success is False
   reasons, recommendations = analyze_failure(
       result, gtol=1e-8, ftol=1e-8, xtol=1e-8, max_nfev=200
   )
   message = format_error_message(reasons, recommendations, {"nfev": result.nfev})
   raise RuntimeError(message)

Error Categories
----------------

- **Input Validation Errors**: Invalid input data or parameters
- **Convergence Errors**: Optimization failed to converge
- **Numerical Errors**: Numerical stability issues
- **JAX Errors**: JAX-specific errors with workarounds

See Also
--------

- :doc:`nlsq.validators` - Input validation
- :doc:`../howto/troubleshooting` - Troubleshooting guide
