Large Dataset API Reference
===========================

APIs for handling datasets that exceed GPU memory.

Overview
--------

NLSQ provides three approaches for large datasets:

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - API
     - Best For
     - Memory Behavior
   * - ``curve_fit_large``
     - Datasets up to ~100M points (and beyond, see :ref:`exact-streaming`)
     - Exact full-data streaming above ``size_threshold``; the data is read
       chunk by chunk and never needs to fit on the device whole
   * - ``LargeDatasetFitter``
     - Fine-grained control over chunking
     - Automatic memory management
   * - ``AdaptiveHybridStreamingOptimizer``
     - Huge datasets and production pipelines
     - Four-phase optimization

curve_fit_large
---------------

.. autofunction:: nlsq.curve_fit_large
   :no-index:

At or above ``size_threshold`` (default 1M points) the default path is an
exact full-data Levenberg-Marquardt fit that streams the data in chunks
(:ref:`exact-streaming`); below it, ``curve_fit_large`` calls ``curve_fit``.
The older chunked, precision-weighted (GLS) fit is still available with
``strategy=Chunked()``.

**Key Parameters:**

- ``memory_limit_gb``: Maximum GPU memory to use
- ``chunk_size``: Override automatic chunk sizing
- ``show_progress``: Show progress bar during fitting

**Example:**

.. code-block:: python

   from nlsq import curve_fit_large

   # 50 million data points
   x = jnp.linspace(0, 100, 50_000_000)
   y = 2.5 * jnp.exp(-0.1 * x) + 0.5 + noise

   popt, pcov = curve_fit_large(
       model, x, y, p0=[1.0, 0.1, 0.0], memory_limit_gb=8.0  # Limit to 8 GB
   )

.. _exact-streaming:

Exact streaming (the default above ``size_threshold``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The chunked path (``strategy=Chunked()``) fits each chunk separately and
combines the results, which is exact only for linear models. The default path
instead runs one Levenberg-Marquardt fit over the whole dataset: each trial
point costs one pass that accumulates ``J^T J``, ``J^T r`` and the cost in
float64 chunk by chunk, so the result does not depend on the chunk size (up to rounding).
It returns ``(popt, pcov)``.

``method="exact_streaming"`` selects the same solver explicitly. It runs at any
dataset size (``size_threshold`` is not consulted), accepts out-of-memory
sources and chunk factories, and applies stricter argument checks (below).

**Default-route dispatch.** At or above ``size_threshold`` the default path
uses exact streaming when the call is eligible:

- *Engine reasons* (``method`` other than the default, ``multistart``, or extra
  keyword arguments other than ``ftol``, ``xtol``, ``gtol``, ``max_nfev``) fall
  back to the chunked fit with a ``UserWarning`` that names the reason.
- *Data reasons* raise ``ValueError`` naming ``strategy=Chunked()``: multi-feature
  (2-D) ``xdata``, a model that is not pointwise, or a non-finite ``sigma``,
  ``xdata`` or ``ydata`` under ``check_finite=False``.
- ``max_nfev`` counts full-data passes (default ``100 * len(p0)``), not function
  evaluations. A stalled fit or one that runs out of passes raises
  ``ExactSolverError``; there is no silent retry on the chunked fit.
- ``sigma`` may be a 1-D array, a scalar, or contain negative nonzero values
  (``|sigma|`` is used, since the objective is ``(r / sigma)**2``).
- ``compute_covariance=False`` returns ``pcov=None`` and skips the covariance
  computation on the exact and in-memory paths. It saves nothing on the chunked
  path, which needs the per-chunk covariances.
- Opt out with ``strategy=Chunked()`` or ``strategy=Auto(exact=None)``.

.. code-block:: python

   from nlsq import curve_fit_large
   from nlsq.streaming import ExactSolverError

   try:
       popt, pcov = curve_fit_large(
           model, x, y, p0=[1.0, 0.1, 0.0], method="exact_streaming", ftol=1e-10
       )
   except ExactSolverError as err:
       print(err.result["termination"], err.result["nfev"])

- **Model contract:** ``model(x, *params)`` must be written with
  ``jax.numpy`` and be pointwise and deterministic in ``x`` (row ``i`` of the
  output depends only on ``x[i]``); a probe on the first chunk checks this.
- **Out-of-memory sources:** ``xdata``, ``ydata`` and ``sigma`` may be
  ``np.memmap``, ``h5py.Dataset``, ``zarr.Array`` or any array-like with
  ``shape``, ``len`` and slicing. They are validated from ``shape`` and read by
  slice, one chunk at a time and in order, on every pass: each pass reads the
  data once (plus one chunk of ``xdata`` for the model probe), and nothing is
  loaded or placed on a device whole. With the default ``check_finite=True``,
  non-finite ``xdata``/``ydata`` in any chunk is caught during the first pass.
  In-memory NumPy/JAX arrays are placed on an accelerator once only if they fit
  50% of free device memory and, with ``memory_limit_gb``, the data plus chunk
  workspace fit that budget; the chunk is sized from the budget first, so under
  a limit placement happens only for small inputs. A ``jax.Array`` already on a
  device stays there regardless of the limit.
- **Chunk factories:** pass a callable as ``xdata`` and ``None`` as ``ydata``:
  ``curve_fit_large(model, factory, None, p0=..., method="exact_streaming",
  n_points=N)``. ``factory(chunk_size)`` returns an iterator of ``(x, y)`` or
  ``(x, y, sigma)`` blocks (every block the same form). Contract: it is
  **replayable** (called once per full-data pass, each call yields the same
  data in the same deterministic order) and each block holds at most
  ``chunk_size`` points; blocks may differ in size and are padded to one
  compiled shape. ``chunk_size`` is the derived chunk (``chunk_size`` if
  given, else ``1 << 22`` reduced to fit ``memory_limit_gb``; clamped to
  ``n_points`` when that is given). ``n_points`` is optional: when omitted the
  points are counted on the first pass; every pass (the first too, when
  ``n_points`` is given) verifies the count and a mismatch raises
  ``ValueError``. Each block is validated as it arrives (1-D parts of equal,
  non-zero length, at most ``chunk_size`` points, finite on the first pass
  unless ``check_finite=False``, ``sigma`` finite and nonzero); the model
  probe uses the leading blocks of the first pass, joined until they hold at
  least 2 points. ``sigma`` must then come from the blocks
  (``sigma=`` raises ``ValueError``), and ``n_points`` with an array source
  raises ``ValueError``. Replay must yield identical data on every pass; only the
  point count is verified, so a factory that reorders, resamples or alters its
  data between passes is not detected. Exceptions raised by the factory propagate
  unchanged.
  With neither ``n_points`` nor ``chunk_size``, every block is padded to the
  derived chunk (default 4,194,304 rows), so pass one of them for small
  factories. Fewer than 2 points in total raises ``ValueError``.
- **Accepted arguments:** ``sigma`` (1-D or scalar), ``bounds``, ``chunk_size``,
  ``check_finite``, ``show_progress``, ``absolute_sigma``, ``memory_limit_gb``, and the keyword arguments ``ftol``,
  ``xtol``, ``gtol``, ``max_nfev`` (full-data passes, default
  ``100 * len(p0)``) and ``n_points`` (chunk factories only). Any other
  keyword argument raises ``TypeError``. ``p0="auto"`` needs in-memory arrays:
  with a lazy source or a chunk factory it raises ``ValueError``, so pass an
  explicit ``p0``.
- **Weights:** a 1-D or scalar ``sigma`` divides residuals and Jacobian rows, as
  in ``curve_fit``; a negative nonzero value acts as its magnitude. A ``sigma``
  that is 2-D (correlated errors), of the wrong length, non-finite or zero raises
  ``ValueError``; finiteness and zeros are checked during the first pass,
  whatever ``check_finite`` says.
- **Bounds:** box ``bounds`` as in ``curve_fit`` (scalars or length-``p``
  arrays, ``lb < ub`` elementwise; equal, inverted or NaN bounds raise
  ``ValueError``). They are handled by an active set, not Coleman-Li TRF:
  ``p0`` is clipped into the box, a parameter on a bound whose gradient points
  outward is held, the rest take a damped step that is projected back onto the
  box. The fit is exact for the box-constrained problem and the returned point
  is a KKT point to within the stopping tolerances; it differs from ``method="trf"`` in the path
  taken, not in what a solution is (on a non-convex problem the two may still
  reach different local minima). While a bound is active, stationarity is
  certified by the exact maximum decrease of the Gauss-Newton model over the
  box (a small host-side bounded least-squares solve, no extra data pass).
- **Not yet supported (``ValueError`` naming the argument):**
  ``multistart=True`` / ``global_search=True``, 2-D ``xdata``, and
  non-default ``stability``, ``rescale_data``,
  ``max_jacobian_elements_for_svd``, ``auto_size_detection`` or
  ``size_threshold``. ``nlsq.fit`` does not dispatch to this method.
- **Failure behaviour:** a fit that stalls or runs out of passes raises
  ``nlsq.streaming.ExactSolverError`` (a ``RuntimeError``) with the full
  result, including ``termination`` (``"stalled"`` or ``"max_nfev"``), as
  ``.result``.
- **Covariance:** ``pcov`` follows the ``curve_fit`` contract (pseudo-inverse,
  scaled by the residual variance unless ``absolute_sigma``) and is chosen
  adaptively at the solution. If ``sqrt(cond(J^T J)) <= TSQR_KAPPA`` (``1e3``),
  it comes from the normal equations ``J^T J``, whose first-order error is
  about ``eps * kappa**2`` (about 2e-10 at the threshold; measured worst case
  1.2e-10 scale-aware, at ``kappa`` = 900). Above ``TSQR_KAPPA`` one extra pass
  accumulates the ``R`` factor of ``J`` by TSQR and the covariance is its SVD,
  with the rank cutoff of ``curve_fit``; this avoids squaring ``cond(J)`` (measured
  worst case 4.0e-9 at ``cond(J)`` 7.5e11, the SVD floor). The route is reported
  as ``covariance_method`` (``"normal"``, ``"tsqr"`` or ``"skipped"``) on the
  result of ``exact_lm_fit``. The TSQR pass is not counted in ``nfev`` and
  costs 8-10 ms per 1M rows on the benchmark GPU (10 at 10M, 8 at 100M). A ``UserWarning`` is
  issued beyond ``1e4``: there the fitted *parameters* can also stop short,
  because the LM step solve stays on the normal equations (poly12,
  ``cond(J) = 7.5e8``: parameter error O(1) with ``success=True``), so check
  such results. See
  ``benchmarks/baselines/2026-10-31-exact-streaming-conditioning.md`` (at git
  ``cd3f4f7c``; since removed from the tree) for the conditioning study behind
  keeping normal equations for the step.
- **Scale:** the method has been run on one billion points (16 GB of ``x`` and
  ``y`` in an HDF5 file) with 1.8 GiB peak host memory; each pass reads the file once.

LargeDatasetFitter
------------------

.. autoclass:: nlsq.LargeDatasetFitter
   :members:
   :special-members: __init__
   :no-index:

Class-based interface for large dataset fitting with more control.

**Example:**

.. code-block:: python

   from nlsq import LargeDatasetFitter

   fitter = LargeDatasetFitter(memory_limit_gb=8.0)

   result = fitter.fit(model, x, y, p0=p0)

Chunk sizing (``min_chunk_size``, ``max_chunk_size``, etc.) is controlled via
an ``LDMemoryConfig`` passed as ``config=``, not a ``chunk_overlap`` argument:

.. code-block:: python

   from nlsq import LargeDatasetFitter
   from nlsq.streaming.large_dataset import LDMemoryConfig

   fitter = LargeDatasetFitter(
       config=LDMemoryConfig(memory_limit_gb=8.0, max_chunk_size=500_000)
   )

AdaptiveHybridStreamingOptimizer
--------------------------------

.. autoclass:: nlsq.AdaptiveHybridStreamingOptimizer
   :members:
   :special-members: __init__
   :no-index:

Production-grade optimizer with four-phase optimization:

1. **Parameter normalization**: Scales parameters for stability
2. **L-BFGS warmup**: Fast initial convergence
3. **Streaming Gauss-Newton**: Precise refinement
4. **Exact covariance**: Accurate uncertainty estimates

**Example:**

.. code-block:: python

   from nlsq import AdaptiveHybridStreamingOptimizer
   from nlsq import HybridStreamingConfig

   config = HybridStreamingConfig.scientific_default()

   optimizer = AdaptiveHybridStreamingOptimizer(config)

   result = optimizer.fit((x, y), model, p0=p0)

HybridStreamingConfig
---------------------

.. autoclass:: nlsq.HybridStreamingConfig
   :members:
   :no-index:

Configuration for the hybrid streaming optimizer.

**Presets:**

- ``scientific_default()``: High precision for scientific computing
- ``memory_optimized()``: Reduced memory footprint
- ``aggressive()``: Fast convergence, less conservative
- ``conservative()``: Maximum reliability
- ``defense_strict()``: Strict numerical guards

**Example:**

.. code-block:: python

   from nlsq import HybridStreamingConfig

   # From preset
   config = HybridStreamingConfig.scientific_default()

   # Custom configuration
   config = HybridStreamingConfig(
       warmup_iterations=50,
       gauss_newton_max_iterations=20,
       chunk_size=50_000,
       checkpoint_frequency=10,
   )

Memory Estimation
-----------------

.. autofunction:: nlsq.estimate_memory_requirements
   :no-index:

Estimate memory requirements before fitting:

.. code-block:: python

   from nlsq import estimate_memory_requirements

   stats = estimate_memory_requirements(n_points=10_000_000, n_params=5)

   print(f"Estimated memory: {stats.total_memory_estimate_gb:.2f} GB")
   print(f"Recommended chunk size: {stats.recommended_chunk_size:,}")
   print(f"Number of chunks: {stats.n_chunks}")

Checkpointing
-------------

AdaptiveHybridStreamingOptimizer supports checkpointing for long-running fits:

.. code-block:: python

   from nlsq import AdaptiveHybridStreamingOptimizer, HybridStreamingConfig

   config = HybridStreamingConfig(
       checkpoint_dir="./checkpoints",
       checkpoint_frequency=100,
   )
   optimizer = AdaptiveHybridStreamingOptimizer(config)

   # Checkpoints are written every checkpoint_frequency iterations, but
   # automatic resume from a saved checkpoint is not yet implemented --
   # see :doc:`/howto/streaming_checkpoints` for details.
   result = optimizer.fit((x, y), model, p0=p0, verbose=1)

See Also
--------

- :doc:`/tutorials/routine/data_handling/large_datasets` - Tutorial on large data handling
- :doc:`/howto/streaming_checkpoints` - Checkpoint and resume guide
- :doc:`/explanation/streaming` - Streaming concepts
