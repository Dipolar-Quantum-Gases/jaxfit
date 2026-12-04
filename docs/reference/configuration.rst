Configuration Reference
=======================

NLSQ is configured via environment variables (read once at import time) and
programmatic Python configuration objects. There is no auto-discovered
``nlsq.yaml`` or ``~/.config/nlsq/config.yaml`` project config file, and no
``Config`` class or ``config_context()`` helper.

.. note::

   The NLSQ **CLI** does support YAML *workflow* files (a different feature
   from what this page describes) — see :doc:`/howto/configure_yaml` for the
   ``paths`` / ``data`` / ``model`` / ``fitting`` / ``hybrid_streaming``
   workflow schema used by the CLI runner.

Precision
---------

NLSQ computes in float64. If a callback, chunk factory, data iterator or
diagnostic plugin turns 64-bit precision off, it is switched back on, with a
warning, when that code returns, and without replacing the exception when it
raises. The same holds when a large fit reads a block of a lazy data source
or of a chunk factory. The fit entry points (``curve_fit``,
``curve_fit_large``, ``fit``, ``LeastSquares.least_squares`` and the
optimizer classes' ``fit`` methods) read each argument that has an
``__array__`` method once, one at a time, and switch the setting back on
after each read. Not covered: reading an attribute of a data object, such as
``shape`` or its length; JAX pytrees and values that convert only to object
arrays, which are passed on as they are; scalar options given as array
objects; arrays given to result methods or diagnostic helpers; and the
lower-level solver classes (such as ``TrustRegionReflective``), which switch
the setting back on but do not read their inputs one at a time. A model must
not change the setting inside its own body: the fit then fails, or, in the
hybrid solver, computes partly in float32 and warns. The setting is switched
back on either way. Another thread changing the setting during a fit is not
detected. Model, Jacobian and loss outputs are widened to float64 before
use, but widening cannot restore digits that were already rounded away:
write models that compute in float64, since one that casts to ``float32``
can give slightly different parameters. The extra ``args`` and ``kwargs`` of
``LeastSquares.least_squares`` are passed on unchanged, and only when
``xdata`` and ``ydata`` are not both given; with data they are ignored with
an ``OptimizeWarning``. ``curve_fit``, ``CMAESOptimizer.fit`` and the
hybrid streaming workflow reject ``args``. Complex outputs raise
``nlsq.config.ComplexOutputError``, a ``ValueError``: stack the real and
imaginary parts instead.

Environment Variables
----------------------

.. list-table::
   :class: longtable
   :header-rows: 1
   :widths: 30 50 20

   * - Variable
     - Effect
     - Default
   * - ``NLSQ_FORCE_CPU``
     - Force the JAX CPU backend
     - unset
   * - ``NLSQ_DISABLE_X64``
     - Ignored, with a warning. 64-bit precision is mandatory: ``enable_x64(False)``
       raises, and the computing entry points switch ``jax_enable_x64`` back on
       if other code turned it off
     - ignored (x64 always on)
   * - ``NLSQ_DISABLE_PERSISTENT_CACHE``
     - Disable the JAX compilation cache
     - unset (cache enabled)
   * - ``NLSQ_DISABLE_WRAPPER_CACHE``
     - Set to ``1`` to stop ``curve_fit`` reusing a model's traced
       residual/Jacobian wrappers across calls (every fit re-traces)
     - unset (cache enabled)
   * - ``NLSQ_JAX_CACHE_DIR``
     - JAX compilation cache directory. Ignored when a cache directory is
       already configured (``JAX_COMPILATION_CACHE_DIR`` or ``jax.config``
       set before NLSQ is imported); that directory is kept
     - ``~/.cache/nlsq/jax_cache``
   * - ``NLSQ_CACHE_MIN_COMPILE_TIME_SECS``
     - Minimum compile time (seconds) before caching
     - ``1``
   * - ``NLSQ_GPU_MEMORY_FRACTION``
     - Fraction of GPU memory XLA may claim (0.0-1.0)
     - ``0.8`` (NLSQ sets ``XLA_PYTHON_CLIENT_MEM_FRACTION`` unless already defined)
   * - ``NLSQ_MEMORY_LIMIT_GB``
     - ``MemoryConfig.memory_limit_gb``: memory limit in GB (0.1-1024) used by strategy selection; an out-of-range value is ignored with a warning
     - unset (detected system memory)
   * - ``NLSQ_CHUNK_SIZE_MB``
     - Default ``MemoryConfig.chunk_size_mb``
     - auto
   * - ``NLSQ_OOM_STRATEGY``
     - ``MemoryConfig.out_of_memory_strategy`` (``fallback``, ``reduce``, or ``error``)
     - ``fallback``
   * - ``NLSQ_SAFETY_FACTOR``
     - ``MemoryConfig.safety_factor``; fraction of the memory limit strategy selection may use (0.1-1.0)
     - unset (workflow default ``0.75``)
   * - ``NLSQ_DISABLE_PROGRESS_REPORTING``
     - Disable progress reporting for large operations
     - unset (enabled)
   * - ``NLSQ_DISABLE_AUTO_SOLVER_SELECTION``
     - Disable automatic solver selection for large datasets
     - unset (enabled)
   * - ``NLSQ_JACOBIAN_MODE``
     - Force Jacobian AD mode: ``auto``, ``fwd``, or ``rev``
     - ``auto``
   * - ``NLSQ_SKIP_GPU_CHECK``
     - Suppress the startup GPU availability warning
     - unset
   * - ``NLSQ_DEBUG``
     - Enable debug-level logging
     - unset
   * - ``NLSQ_VERBOSE``
     - Set to ``1`` to lower the library log level from ``WARNING`` to
       ``INFO`` (``NLSQ_DEBUG=1`` takes precedence)
     - unset (``WARNING``)
   * - ``NLSQ_SAVE_ITERATIONS``
     - Directory for saved optimization iteration history; setting it (any
       value other than empty, ``0``, ``false``, ``no`` or ``off``, which
       disable saving) also records per-iteration metrics at the default
       log level (bounded and unbounded fits). Each fit writes its own
       ``optimization_history_*.npz`` (``iter``, ``cost`` and the other recorded
       metrics). A flag value
       (``1``/``true``/``yes``) saves into ``NLSQ_LOG_DIR`` (default: current
       directory) instead of a directory of that name
     - unset
   * - ``NLSQ_STRICT_MODELS``
     - Enable strict allowlist validation for CLI custom models (same as
       ``strict: true`` in the model config) and for GUI custom models:
       only a short list of numeric modules may be imported. Values ``1``/``true``/``yes``/``on``
       (case-insensitive) enable it; anything else leaves the default
       denylist validation. See :doc:`cli`
     - unset (denylist validation)
   * - ``NLSQ_MAX_LOAD_ELEMENTS``
     - CLI only: maximum number of elements per array accepted when
       loading HDF5 or NPZ files (``nlsq fit``, ``nlsq batch``). Larger
       arrays are rejected before allocation (decompression-bomb guard).
       Must be a positive integer. ASCII/CSV loads are not capped
     - ``2000000000``
   * - ``NLSQ_DUMP_ENV``
     - GUI only: any non-empty value prints the process environment to
       stderr at startup for crash diagnosis (requires ``NLSQ_DEBUG``).
       Only an allowlist of variables is printed and secret-looking values
       are redacted
     - unset
   * - ``NLSQ_DISABLE_GPU_PREALLOCATION``
     - Set to ``1`` to set ``XLA_PYTHON_CLIENT_PREALLOCATE=false`` so JAX does
       not preallocate GPU memory
     - unset
   * - ``NLSQ_TRACE_JAX``
     - Set to ``1`` to log JAX compilation events
     - unset
   * - ``NLSQ_SAFE_MODE``
     - GUI only: any non-empty value skips the deferred recovery check and
       autosave timers (crash isolation)
     - unset
   * - ``NLSQ_GUI_USE_OPENGL``
     - GUI only: ``1``/``true``/``yes``/``on`` forces pyqtgraph OpenGL on,
       any other non-empty value forces it off. Unset: on, except on macOS
     - unset

**Example:**

.. code-block:: bash

   export NLSQ_MEMORY_LIMIT_GB=16
   export NLSQ_DEBUG=1
   python my_script.py

Programmatic Configuration
----------------------------

Memory settings
~~~~~~~~~~~~~~~~~

.. code-block:: python

   from nlsq.config import (
       MemoryConfig,
       set_memory_limits,
       get_memory_config,
       memory_context,
   )

   # Set process-wide memory limits
   set_memory_limits(memory_limit_gb=16.0, gpu_memory_fraction=0.8)

   # Inspect the current configuration
   config = get_memory_config()
   print(config.memory_limit_gb)  # 16.0 here; None until a limit is set

   # Temporarily override for a block of code
   with memory_context(MemoryConfig(memory_limit_gb=32.0)):
       ...  # runs with the temporary limit

Large-dataset settings
~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from nlsq.config import (
       configure_for_large_datasets,
       LargeDatasetConfig,
       large_dataset_context,
   )

   # One-shot setup for large-dataset workflows
   configure_for_large_datasets(memory_limit_gb=16.0, progress_reporting=True)

   # Or temporarily override solver-selection behavior
   with large_dataset_context(LargeDatasetConfig(enable_automatic_solver_selection=False)):
       ...

.. note::

   ``memory_context`` and ``large_dataset_context`` are *context-local*
   (``contextvars``): the override is seen by the thread or asyncio task that
   entered the block, other threads keep the process-wide value, and contexts
   never block each other. A plain ``threading.Thread`` started inside the block
   does not inherit the override; run pool work through
   ``contextvars.copy_context().run`` to propagate it. ``set_memory_limits`` and
   ``configure_for_large_datasets`` called *inside* a context change only that
   context's value, which is discarded when the block exits.

Jacobian AD mode
~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from nlsq.config import get_jacobian_mode, set_jacobian_mode

   mode, source = get_jacobian_mode()
   print(f"Using {mode} mode from {source}")

   set_jacobian_mode("rev")  # forces reverse-mode AD for this process

``get_jacobian_mode()`` resolves in this order:

1. ``NLSQ_JACOBIAN_MODE`` environment variable
2. ``jacobian_mode`` key in ``~/.nlsq/config.json`` (JSON, not YAML)
3. ``"auto"`` default

``set_jacobian_mode()`` only sets the environment variable for the current
process; to persist the choice, write it to ``~/.nlsq/config.json`` yourself.

Fit Workflows
----------------------------
The unified ``fit()`` entry point selects a strategy via ``workflow``
(``"auto"``, ``"auto_global"``, ``"hpc"``, or a config object):

.. code-block:: python

   from nlsq import fit

   # workflow-based selection
   popt, pcov = fit(model, x, y, workflow="auto", goal="quality")

   # without workflow: curve_fit below size_threshold points, curve_fit_large above;
   # multi-start is opt-in
   popt, pcov = fit(model, x, y, multistart=True, n_starts=5)

The ``preset`` argument was removed. Passing it raises ``TypeError``. Use
``multistart=True`` with ``n_starts=5`` (formerly ``robust``) or ``n_starts=20``
(formerly ``global``), or a ``workflow``. See the ``fit()`` API reference for the
current ``workflow``/``goal`` argument set.

See Also
----------

- :doc:`/howto/configure_yaml` - CLI workflow YAML file reference
- :doc:`/howto/optimize_performance` - Performance tuning
