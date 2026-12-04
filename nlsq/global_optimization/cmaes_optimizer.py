"""CMA-ES global optimizer with NLSQ refinement.

This module provides the CMAESOptimizer class that runs CMA-ES global search
using evosax followed by NLSQ Trust Region Reflective refinement for proper
parameter covariance estimation.
"""

from __future__ import annotations

import contextlib
import logging
import signal
import threading
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import cholesky, solve_triangular

from nlsq.config import (
    model_output,
    read_host,
    read_host_options,
    require_x64,
    to_float64,
    x64_restored,
)
from nlsq.core._option_checks import warn_ignored_call_args
from nlsq.core.covariance import _NLSQ_DIR
from nlsq.global_optimization.bounds_transform import (
    compute_default_popsize,
    transform_from_bounds,
    transform_to_bounds,
)
from nlsq.global_optimization.cmaes_config import (
    CMAESConfig,
    is_evosax_available,
)
from nlsq.global_optimization.cmaes_diagnostics import CMAESDiagnostics
from nlsq.result import OptimizeWarning

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

    from nlsq.global_optimization.checkpoint import HPCCheckpointManager

__all__ = ["CMAESOptimizer", "CMAESPreempted"]

logger = logging.getLogger(__name__)

# BIPOP exploratory-restart sampling half-range, in unbounded (sigmoid)
# space. +-2.0 (sigmoid(2)~=0.88) permanently excludes the outer ~12% of
# each bound from ever being an explore-restart center; +-4.6
# (sigmoid(4.6)~=0.99) recovers ~11 of those 12 points, leaving only the
# outer ~1% unreachable.
_BIPOP_EXPLORE_RANGE = 4.6


class CMAESPreempted(SystemExit):
    """Raised when a preemption signal (SIGTERM/SIGUSR1) is caught after a
    checkpoint has been safely written. Exit code 75 lets a wrapping HPC
    resubmission script distinguish a clean checkpointed stop from a crash."""

    def __init__(self, generation: int) -> None:
        super().__init__(75)
        self.generation = generation


def _reject_stale_checkpoint(
    start_gen: int,
    max_generations: int,
    checkpoint_path: Path,
) -> None:
    """Reject a checkpoint whose generation exceeds `max_generations`.

    Equality is the legitimate already-done resume (a completed run's
    generation_counter == max_generations exactly); only strictly-greater
    means the caller lowered max_generations since the checkpoint was
    written, which would otherwise silently return a stale result.
    """
    if start_gen > max_generations:
        raise ValueError(
            f"Checkpoint at {checkpoint_path} is already at generation "
            f"{start_gen}, past this run's max_generations={max_generations}. "
            "Raise max_generations to resume past it, or use a different "
            "run_id/checkpoint_dir to start fresh.",
        )


def _split_covariance_sigma(
    sigma: jax.Array | None, y_shape: tuple[int, ...]
) -> tuple[jax.Array | None, jax.Array | None]:
    """Return ``(cholesky_factor, sigma)``; exactly one is non-None for sigma.

    A 2-D sigma is a covariance matrix: it is whitened with its Cholesky
    factor, as ``curve_fit`` does (``residuals / sigma`` would broadcast
    (N,)/(N,N) to inf). Any other sigma must be a scalar or have the shape of
    ydata: ``(N, 1, 1)`` would broadcast every sigma against every residual.
    """
    if sigma is None:
        return None, None
    n_data = y_shape[0]
    if sigma.ndim == 0:  # scalar sigma: chunked streaming needs a per-sample axis
        return None, jnp.full(n_data, sigma)
    if sigma.ndim != 2:
        if sigma.shape != y_shape:
            raise ValueError(
                f"sigma must be a scalar, have the shape of ydata {y_shape} or "
                f"be a ({n_data}, {n_data}) covariance matrix, got shape "
                f"{sigma.shape}",
            )
        return None, sigma
    if sigma.shape != (n_data, n_data):
        raise ValueError(
            f"2-D sigma must be a ({n_data}, {n_data}) covariance matrix, "
            f"got shape {sigma.shape}",
        )
    chol = cholesky(sigma, lower=True)
    if not bool(jnp.all(jnp.isfinite(chol))):
        raise ValueError("2-D sigma must be a positive-definite covariance matrix")
    return chol, None


def _streaming_axis(
    xdata: jax.Array, n_data: int, data_chunk_size: int | None
) -> int | None:
    """Sample axis of ``xdata`` to chunk along, or None if not streaming.

    Axis 0 for (N, ...) input, the last axis for the SciPy multi-x (k, N)
    layout. Streaming is skipped (with a warning) if the axis is ambiguous
    or no axis matches ydata.
    """
    if data_chunk_size is None or n_data <= data_chunk_size:
        return None
    if xdata.ndim > 1 and xdata.shape[0] == xdata.shape[-1] == n_data:
        logger.warning(
            f"data_chunk_size ignored: sample axis of xdata {xdata.shape} is ambiguous"
        )
        return None
    if xdata.shape[0] == n_data:
        return 0
    if xdata.shape[-1] == n_data:
        return xdata.ndim - 1
    logger.warning(
        f"data_chunk_size ignored: no axis of xdata {xdata.shape} has length "
        f"len(ydata)={n_data}",
    )
    return None


def _chunk_samples(a: jax.Array, axis: int, fill: float, chunk: int) -> jax.Array:
    """Reshape ``a`` to ``(n_chunks, chunk, ...)`` along sample ``axis``.

    The tail is padded with ``fill``; callers mask the padded entries out.
    """
    a = jnp.moveaxis(a, axis, 0)
    pad = [(0, -a.shape[0] % chunk)] + [(0, 0)] * (a.ndim - 1)
    a = jnp.pad(a, pad, constant_values=fill)
    return a.reshape((a.shape[0] // chunk, chunk, *a.shape[1:]))


def _apply_data_mask(xdata, ydata, sigma, data_mask):
    if data_mask is None:
        return xdata, ydata, sigma
    mask = np.asarray(data_mask, dtype=bool)
    ydata = np.asarray(ydata)
    xdata = np.asarray(xdata)
    if mask.shape != (len(ydata),):
        raise ValueError("Data mask doesn't match data lengths.")
    if not mask.any():
        raise ValueError("Data mask excludes all data points.")
    if sigma is not None:
        sigma = np.asarray(sigma)
        if sigma.ndim == 1 and sigma.shape != mask.shape:
            raise ValueError("sigma length does not match data lengths")
        if sigma.ndim == 2 and sigma.shape != (len(mask), len(mask)):
            raise ValueError("sigma covariance shape does not match data lengths")
    if mask.all():
        return xdata, ydata, sigma
    if xdata.ndim > 1 and xdata.shape[0] == xdata.shape[-1] == len(ydata):
        raise ValueError("Cannot apply data_mask: sample axis is ambiguous")
    axis = -1 if xdata.ndim and xdata.shape[-1] == len(ydata) else 0
    if xdata.ndim == 0 or xdata.shape[axis] != len(ydata):
        # np.compress would silently truncate xdata to the mask length
        raise ValueError(
            f"Cannot apply data_mask: xdata {xdata.shape} has no sample axis of "
            f"length len(ydata)={len(ydata)}"
        )
    xdata = np.compress(mask, xdata, axis=axis)
    ydata = ydata[mask]
    if sigma is not None:
        if sigma.ndim == 1:
            sigma = sigma[mask]
        elif sigma.ndim == 2:
            sigma = sigma[np.ix_(mask, mask)]
    return xdata, ydata, sigma


def _check_chunk_invariance(
    model_func: Callable,
    xdata: jax.Array,
    axis: int,
    chunk: int,
    lower: jax.Array,
    upper: jax.Array,
) -> None:
    """Raise if the model's predictions visibly depend on how the samples are batched.

    Chunked fitness evaluates the model per block, so a batch-dependent model (mean,
    cumulative sum, ...) would silently minimise a different objective. Best-effort
    guard, not a proof: it compares the first, a middle and the last ``chunk`` samples
    evaluated alone and together, at several in-bounds parameter points (midpoint,
    quartiles, alternating fractions, so a model that is batch-independent only at the
    midpoint is still caught). A dependence that vanishes at every probe point, or that
    shows only in other chunks, is not detected.
    """
    n = xdata.shape[axis]
    starts = sorted({0, (n // chunk // 2) * chunk, n - chunk})
    blocks = [jax.lax.slice_in_dim(xdata, s, s + chunk, axis=axis) for s in starts]
    both = jnp.concatenate(blocks, axis=axis)
    k = len(blocks)
    odd = (jnp.arange(lower.shape[0]) % 2).astype(lower.dtype)
    fractions = (
        jnp.full_like(lower, 0.5),
        jnp.full_like(lower, 0.25),
        jnp.full_like(lower, 0.75),
        0.3 + 0.4 * odd,
        0.7 - 0.4 * odd,
    )

    def predict(x: jax.Array, params: jax.Array) -> jax.Array:
        out = jnp.atleast_1d(model_output(model_func(x, *params)))
        # _residuals broadcasts a size-1 output, so compare it per sample too
        return jnp.broadcast_to(out, (x.shape[axis],)) if out.shape == (1,) else out

    for frac in fractions:
        params = lower + frac * (upper - lower)
        try:
            got = predict(both, params)
            want = [predict(x, params) for x in blocks]
        except Exception:
            return  # the real evaluation reports model errors
        if any(w.shape != (chunk,) for w in want) or got.shape != (k * chunk,):
            return  # not a per-sample prediction (or an N-d layout): cannot compare
        ref = jnp.concatenate(want)
        scale = jnp.max(jnp.where(jnp.isfinite(ref), jnp.abs(ref), 0.0))
        if not bool(
            jnp.allclose(got, ref, rtol=1e-5, atol=1e-5 * scale, equal_nan=True)
        ):
            raise ValueError(
                "CMA-ES data chunking (data_chunk_size, set explicitly or chosen from "
                "the memory estimate) requires a model whose prediction at each sample "
                "does not depend on the other samples in the batch (found "
                "batch-dependent output, e.g. a mean or cumulative sum of x); chunking "
                "would change the objective. Use a per-sample model, or set "
                "CMAESConfig(data_chunk_size=None) and population_batch_size to bound "
                "memory instead."
            )


def _residuals(y: jax.Array, predictions: jax.Array) -> jax.Array:
    """``y - predictions`` in float64, requiring one prediction per observation.

    Without this a ``(n, 1)`` prediction broadcasts against ``(n,)`` data into an
    ``(n, n)`` residual matrix, and integer operands wrap before the SSR is formed.
    A scalar or length-1 prediction (constant model) is broadcast, as
    ``curve_fit`` does.
    """
    y = jnp.asarray(y, dtype=jnp.float64)
    predictions = jnp.asarray(predictions)
    if predictions.shape not in (y.shape, (), (1,)):
        raise ValueError(
            f"model output shape {predictions.shape} does not match ydata shape "
            f"{y.shape}; CMA-ES needs one prediction per observation"
        )
    return y - predictions.astype(jnp.float64)


def _create_fitness_function(
    model_func: Callable,
    xdata: jax.Array,
    ydata: jax.Array,
    lower_bounds: jax.Array,
    upper_bounds: jax.Array,
    sigma: jax.Array | None = None,
    population_batch_size: int | None = None,
    data_chunk_size: int | None = None,
) -> Callable[[jax.Array], jax.Array]:
    """Create a fitness function for CMA-ES optimization.

    evosax's CMA-ES minimizes fitness (best_solution/best_fitness are tracked
    via argmin, and default fitness-shaping ranks ascending), so we return the
    raw SSR (sum of squared residuals) directly -- do not negate it.

    Parameters
    ----------
    model_func : Callable
        Model function f(x, *params) -> y.
    xdata : jax.Array
        Independent variable data.
    ydata : jax.Array
        Dependent variable data.
    lower_bounds : jax.Array
        Lower bounds for parameters.
    upper_bounds : jax.Array
        Upper bounds for parameters.
    sigma : jax.Array | None, optional
        Standard deviation of ydata for weighted residuals.
    population_batch_size : int | None, optional
        Batch size for population evaluation to avoid OOM.
    data_chunk_size : int | None, optional
        Chunk size for data streaming to avoid OOM on large datasets.

    Returns
    -------
    Callable[[jax.Array], jax.Array]
        Fitness function that takes unbounded parameters and returns fitness.
    """
    n_data = ydata.shape[0]

    chol, sigma = _split_covariance_sigma(sigma, ydata.shape)
    sample_axis = _streaming_axis(xdata, n_data, data_chunk_size)

    if sample_axis is not None:
        # Mypy doesn't infer not-None from the boolean flag
        assert data_chunk_size is not None

        # Pad the sample axis to an exact multiple of chunk_size; padded
        # entries are masked out of the SSR below.
        n_chunks = -(-n_data // data_chunk_size)

        _check_chunk_invariance(
            model_func,
            xdata,
            sample_axis,
            data_chunk_size,
            lower_bounds,
            upper_bounds,
        )
        xdata_chunked = _chunk_samples(xdata, sample_axis, 0.0, data_chunk_size)
        ydata_chunked = _chunk_samples(ydata, 0, 0.0, data_chunk_size)
        # Pad sigma with 1.0 to avoid division issues (residual will be 0)
        sigma_chunked = (
            None if sigma is None else _chunk_samples(sigma, 0, 1.0, data_chunk_size)
        )

        # Validity mask per chunk (False on the zero-padded tail)
        valid_chunked = (
            jnp.arange(n_chunks * data_chunk_size).reshape(n_chunks, data_chunk_size)
            < n_data
        )

        def fitness_single_streaming(params_unbounded: jax.Array) -> jax.Array:
            """Compute fitness by scanning over data chunks.

            lax.scan keeps the traced graph O(1) in the chunk count (a Python
            loop unrolled one copy of the model per chunk) while accumulating
            in the same sequential order, so results are bit-identical.
            """
            params_bounded = transform_to_bounds(
                params_unbounded,
                lower_bounds,
                upper_bounds,
            )

            def body(ssr_total, chunk):
                x_chunk, y_chunk, sigma_chunk, valid_mask = chunk
                x_chunk = jnp.moveaxis(x_chunk, 0, sample_axis)
                predictions = model_output(model_func(x_chunk, *params_bounded))
                residuals = _residuals(y_chunk, predictions)
                if chol is not None:
                    # Whitening needs every residual: collect, solve after scan
                    return ssr_total, residuals
                if sigma_chunk is not None:
                    residuals = residuals / sigma_chunk
                residuals_sq = jnp.where(valid_mask, residuals**2, 0.0)
                return ssr_total + jnp.sum(residuals_sq).astype(ssr_total.dtype), None

            ssr_total, stacked = jax.lax.scan(
                body,
                jnp.array(0.0),
                (xdata_chunked, ydata_chunked, sigma_chunked, valid_chunked),
            )
            if chol is not None:
                whitened = solve_triangular(
                    chol, stacked.reshape(-1)[:n_data], lower=True
                )
                ssr_total = jnp.sum(whitened**2)

            return jnp.where(jnp.isfinite(ssr_total), ssr_total, jnp.inf)

        fitness_single = fitness_single_streaming

        logger.debug(
            f"Data streaming enabled: {n_data} points -> {n_chunks} chunks of {data_chunk_size}",
        )
    else:
        # Original non-streaming fitness function
        @jax.jit
        def fitness_single(params_unbounded: jax.Array) -> jax.Array:
            """Compute fitness for a single parameter set."""
            # Transform to bounded space
            params_bounded = transform_to_bounds(
                params_unbounded,
                lower_bounds,
                upper_bounds,
            )

            # Compute predictions
            predictions = model_output(model_func(xdata, *params_bounded))

            # Compute residuals
            residuals = _residuals(ydata, predictions)

            # Weight by sigma if provided
            if chol is not None:
                residuals = solve_triangular(chol, residuals, lower=True)
            elif sigma is not None:
                residuals = residuals / sigma

            # Sum of squared residuals
            ssr = jnp.sum(residuals**2)

            # Handle NaN/Inf (assign worst fitness)
            fitness = jnp.where(jnp.isfinite(ssr), ssr, jnp.inf)

            return fitness

    @jax.jit
    def fitness_population_jit(population: jax.Array) -> jax.Array:
        """Compute fitness for entire population (vectorized)."""
        return jax.vmap(fitness_single)(population)

    if population_batch_size is None:
        return fitness_population_jit

    def fitness_population_batched(population: jax.Array) -> jax.Array:
        """Compute fitness for population in batches (sequential loop)."""
        n = population.shape[0]
        # If population fits in one batch, run directly
        if n <= population_batch_size:
            return fitness_population_jit(population)

        results = []
        for i in range(0, n, population_batch_size):
            batch = population[i : i + population_batch_size]
            results.append(fitness_population_jit(batch))

        return jnp.concatenate(results)

    return fitness_population_batched


def _progress_milestones(max_generations: int) -> dict[int, str]:
    """Generation index -> label for the 25/50/75% progress log lines.

    Built from a list so later entries don't silently overwrite earlier ones when
    max_generations is small (<= 3 makes the indices collide: first label wins).
    """
    milestones: dict[int, str] = {}
    for pct, label in ((0.25, "25%"), (0.50, "50%"), (0.75, "75%")):
        milestones.setdefault(int(max_generations * pct), label)
    return milestones


def _run_end_reason(std: float, tol_x: float, stagnation_counter: int) -> str | None:
    """'xtol'/'ftol' if a BIPOP run converged (std below tol_x / 5-generation
    stagnation), else None (it ended on max_generations)."""
    if std < tol_x and stagnation_counter < 5:
        return "xtol"
    return "ftol" if stagnation_counter >= 5 else None


def _bipop_final_reason(
    best_run_reason: str | None,
    budget_hit: bool,
    total_evaluations: int,
    budget: int | None,
    restarts_unused: int,
    budget_label: str | None = None,
) -> str:
    """Reason for a CMA-ES search; warns when the evaluation budget cut it short."""
    if budget_hit and best_run_reason is None:
        warnings.warn(
            f"CMA-ES stopped after {total_evaluations} fitness evaluations "
            f"({budget_label or f'max_total_evaluations={budget}'}) before converging "
            f"({restarts_unused} restart(s) unused).",
            OptimizeWarning,
            stacklevel=4,
        )
    elif budget_hit:  # converged best run: the cap is how the schedule normally ends
        logger.info(
            f"CMA-ES evaluation budget ({budget}) ended the restart schedule after "
            f"{total_evaluations} evaluations; the best run had converged"
        )
    if best_run_reason is not None:
        return best_run_reason
    return "max_evaluations" if budget_hit else "max_restarts"


def _require_bounds_shape(
    lower_bounds: jax.Array, upper_bounds: jax.Array, n_params: int | None
) -> None:
    """Bounds (after scalar broadcast) must be matching 1-D vectors, one entry per parameter."""
    if (
        lower_bounds.ndim != 1
        or upper_bounds.shape != lower_bounds.shape
        or (n_params is not None and lower_bounds.shape[0] != n_params)
    ):
        raise ValueError(
            "bounds must be scalars or 1-D arrays with one entry per parameter "
            f"(got lower {lower_bounds.shape}, upper {upper_bounds.shape}"
            + (f", p0 has {n_params} parameters)" if n_params else ")")
        )


def _require_finite_bounds(lower_bounds: jax.Array, upper_bounds: jax.Array) -> None:
    """Raise ``ValueError`` unless every bound is finite with ``lower < upper``.

    ``transform_to_bounds`` computes ``lb + (ub - lb) * sigmoid(x)``: any
    non-finite bound (or a finite-but-overflowing range, e.g.
    ``lb=-1e308``/``ub=1e308``) turns every candidate's bounded parameters
    into NaN/inf, so CMA-ES would silently search a NaN fitness landscape
    forever. ``MethodSelector``'s scale-ratio heuristic can even prefer
    ``"cmaes"`` for a partially-unbounded problem (an infinite range
    dominates the ratio), so this must be enforced here -- the one place
    every CMA-ES entry point (direct API use, ``method="cmaes"``, and
    MethodSelector-selected ``"auto"``) funnels through -- not re-derived
    per caller.
    """
    finite = (
        jnp.isfinite(lower_bounds)
        & jnp.isfinite(upper_bounds)
        & jnp.isfinite(upper_bounds - lower_bounds)
        # lb >= ub is an empty/degenerate box (and lb == ub breaks the logit)
        & (upper_bounds > lower_bounds)
    )
    if not bool(jnp.all(finite)):
        raise ValueError(
            "CMA-ES requires every parameter to have a finite lower AND "
            "upper bound (no +/-inf, no overflowing range) with lower < upper. Got "
            f"lower={np.asarray(lower_bounds)}, upper={np.asarray(upper_bounds)}.",
        )


def _finite_fitness_spread(fitness: jax.Array) -> float:
    """BIPOP stagnation spread: max - min over finite fitness values only.

    A single diverging candidate (fitness = inf, assigned by the fitness
    function on NaN/Inf residuals) would otherwise make max(fitness) inf
    and the spread inf forever, permanently masking real stagnation in the
    rest of the population. Falls back to 0.0 ("stagnant") if every
    candidate in the generation failed.
    """
    finite_fitness = fitness[jnp.isfinite(fitness)]
    if finite_fitness.size == 0:
        return 0.0
    return float(jnp.max(finite_fitness) - jnp.min(finite_fitness))


def _warn_if_never_finite(best_fitness: float, generations: int) -> None:
    """Log a warning if CMA-ES never found a finite fitness in the whole run.

    If every candidate evaluated across the whole run (all generations, all
    BIPOP restarts) produced a non-finite fitness -- typically the model
    itself is NaN/Inf everywhere in the (now bounds-validated finite)
    search region, e.g. a sqrt/log of a value that goes negative across the
    whole box -- ``best_params`` is an arbitrary, unconverged point, not a
    real optimum. Surface that instead of returning a normal-looking result
    built on it silently.
    """
    if not np.isfinite(best_fitness):
        logger.warning(
            f"CMA-ES never found a finite fitness across {generations} "
            "generation(s) -- best_params is unconverged/arbitrary, not "
            "a genuine optimum. Check that the model function produces "
            "finite output across the full parameter bounds.",
        )


class CMAESOptimizer:
    """CMA-ES global optimizer with NLSQ refinement using evosax.

    Uses evosax's CMA-ES implementation for gradient-free global optimization,
    followed by NLSQ Trust Region Reflective refinement for proper parameter
    covariance estimation.

    Parameters
    ----------
    config : CMAESConfig | None, optional
        Configuration for CMA-ES optimization. If None, uses default config.

    Attributes
    ----------
    config : CMAESConfig
        Configuration for CMA-ES optimization.

    Examples
    --------
    >>> from nlsq.global_optimization import CMAESOptimizer, CMAESConfig
    >>> import jax.numpy as jnp
    >>>
    >>> def model(x, a, b):
    ...     return a * jnp.exp(-b * x)
    >>>
    >>> x = jnp.linspace(0, 5, 100)
    >>> y = 2.5 * jnp.exp(-0.5 * x)
    >>> bounds = ([0.1, 0.01], [10.0, 2.0])
    >>>
    >>> optimizer = CMAESOptimizer()
    >>> result = optimizer.fit(model, x, y, bounds=bounds)
    >>> print(f"Optimal params: {result['popt']}")
    """

    def __init__(
        self, config: CMAESConfig | None = None, budget_label: str | None = None
    ) -> None:
        """Initialize CMAESOptimizer.

        Parameters
        ----------
        config : CMAESConfig | None, optional
            Configuration for CMA-ES optimization. If None, uses default config
            (BIPOP enabled, 100 generations, 9 max restarts).
        budget_label : str | None, optional
            Wording for the evaluation budget in the budget-exhausted warning
            (default ``max_total_evaluations=<budget>``); set by the implicit
            ``method='auto'`` route to say the budget is automatic.

        Raises
        ------
        ImportError
            If ``evosax`` is not installed.
        """
        self.config = config if config is not None else CMAESConfig()
        self._budget_label = budget_label

        # Verify evosax is available
        if not is_evosax_available():
            raise ImportError(
                "evosax is required for CMA-ES optimization. "
                "Install with: pip install evosax",
            )

    @classmethod
    def from_preset(cls, preset_name: str) -> CMAESOptimizer:
        """Create optimizer from a named preset.

        Parameters
        ----------
        preset_name : str
            Name of the preset. One of 'cmaes-fast', 'cmaes', 'cmaes-global'.

        Returns
        -------
        CMAESOptimizer
            Optimizer configured with the specified preset.

        Examples
        --------
        >>> optimizer = CMAESOptimizer.from_preset('cmaes-fast')
        >>> optimizer.config.max_generations
        50
        """
        config = CMAESConfig.from_preset(preset_name)
        return cls(config=config)

    def fit(
        self,
        f: Callable,
        xdata: ArrayLike,
        ydata: ArrayLike,
        p0: ArrayLike | None = None,
        bounds: tuple[ArrayLike, ArrayLike] | None = None,
        sigma: ArrayLike | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run CMA-ES global optimization followed by NLSQ refinement.

        Parameters
        ----------
        f : Callable
            Model function ``f(x, *params) -> y``.
        xdata : ArrayLike
            Independent variable data.
        ydata : ArrayLike
            Dependent variable data.
        p0 : ArrayLike | None, optional
            Initial parameter guess. If None, uses center of bounds.
        bounds : tuple[ArrayLike, ArrayLike] | None
            Lower and upper bounds for parameters. Required for CMA-ES.
        sigma : ArrayLike | None, optional
            Standard deviation of ydata for weighted residuals.
        **kwargs : Any
            Additional keyword arguments (passed to NLSQ refinement).
            ``nan_policy`` (``'raise'`` default, ``'omit'``, ``'propagate'``) and
            ``check_finite`` also apply to the global search, as in ``curve_fit``.

        Returns
        -------
        dict[str, Any]
            Result dictionary containing:
            - popt: Optimal parameters
            - pcov: Parameter covariance matrix (from NLSQ refinement)
            - Additional fields from NLSQ result

        Raises
        ------
        ValueError
            If bounds are not provided (required for CMA-ES), if ``args`` is passed,
            or if ``loss``, a tolerance, ``max_nfev``, ``tr_solver`` or ``f_scale``
            is invalid.

        Warns
        -----
        OptimizeWarning
            If the NLSQ refinement fails (the unrefined CMA-ES result is returned),
            or if ``kwargs`` is passed while refinement is disabled.

        Notes
        -----
        Checkpointing (``checkpoint_dir``, ``restart_strategy="none"`` only)
        has two known limitations, neither of which corrupts a checkpoint,
        that a wrapping HPC job script should account for:

        - No cross-process locking on ``(checkpoint_dir, run_id)``. Two
          concurrent runs sharing the same pair (e.g. an accidental
          duplicate job submission) will race saving/loading the same
          file. Ensure your scheduler cannot submit the same run_id twice
          concurrently.
        - SIGTERM/SIGUSR1 preemption is only observed between generations
          (after ``ask``/fitness/``tell`` for the current generation
          completes), not mid-generation. If the scheduler's SIGKILL grace
          period is shorter than one generation's wall-clock time
          (dominated by the fitness function, e.g. large streaming
          evaluations), the process can be killed before the preemption
          checkpoint is written. Give the job a grace period longer than
          the worst-case single-generation time, or lower
          ``checkpoint_interval`` as a partial mitigation (periodic saves
          still apply even when the preemption signal itself is missed).
        """
        require_x64()
        # read each input once: a later conversion would run its __array__ again
        xdata, ydata, p0, sigma, bounds = map(
            read_host, (xdata, ydata, p0, sigma, bounds)
        )
        read_host_options(kwargs)
        from nlsq.core.minpack import _check_optimizer_kwargs

        # before the search: the refinement turns its own errors into a failed result
        _check_optimizer_kwargs(kwargs)
        xdata = to_float64(xdata)
        ydata = to_float64(ydata)
        p0 = to_float64(p0)
        sigma = to_float64(sigma)
        # Validate bounds
        if bounds is None:
            raise ValueError(
                "CMA-ES requires explicit bounds. "
                "Provide bounds as (lower_bounds, upper_bounds).",
            )

        # Same nan_policy/check_finite handling as curve_fit(method="cmaes"):
        # without it a NaN makes every candidate's fitness infinite and only the
        # NLSQ refinement would honor nan_policy. Idempotent when the caller
        # already preprocessed (the data is then finite).
        from nlsq.core.minpack import _preprocess_nonfinite_for_cmaes

        xdata, ydata, sigma = _preprocess_nonfinite_for_cmaes(
            xdata,
            ydata,
            sigma,
            kwargs.get("nan_policy"),
            kwargs.get("check_finite", True),
            kwargs,
            allow_rowwise=True,
        )
        xdata, ydata, sigma = _apply_data_mask(
            xdata, ydata, sigma, kwargs.pop("data_mask", None)
        )

        # Convert inputs to JAX arrays
        xdata_jax = jnp.asarray(xdata)
        ydata_jax = jnp.asarray(ydata)
        # bounds may be SciPy-style scalars (e.g. (0, 10)) meant to broadcast
        # to every parameter. Resize using p0's length when available -- same
        # convention prepare_bounds() uses elsewhere in this codebase.
        from nlsq.core.minpack import _bounds_as_tuple

        bounds = _bounds_as_tuple(bounds)  # scipy.optimize.Bounds -> (lb, ub)
        lower_bounds = jnp.asarray(bounds[0], dtype=float)
        upper_bounds = jnp.asarray(bounds[1], dtype=float)
        n_params_hint = None
        if p0 is not None:
            n_params_hint = len(jnp.atleast_1d(jnp.asarray(p0)))
        elif lower_bounds.ndim == 0 or upper_bounds.ndim == 0:
            # p0 is None and bounds are scalar: this method's docstring
            # promises p0 defaults to the bounds center, which needs
            # n_params from somewhere. Infer it from f's signature (same
            # pattern used in large_dataset.py's LargeDatasetFitter).
            try:
                from nlsq.core.problem import _n_params_from_signature

                n_params_hint = _n_params_from_signature(f)
            except (TypeError, ValueError):
                n_params_hint = None
            if n_params_hint is None or n_params_hint < 1:
                raise ValueError(
                    "CMA-ES needs p0 or array-shaped bounds to determine "
                    "the number of parameters (got scalar bounds, no p0, "
                    "and f's signature could not be inspected)",
                )
        if n_params_hint is not None:
            if lower_bounds.ndim == 0:
                lower_bounds = jnp.full(n_params_hint, lower_bounds)
            if upper_bounds.ndim == 0:
                upper_bounds = jnp.full(n_params_hint, upper_bounds)

        _require_bounds_shape(lower_bounds, upper_bounds, n_params_hint)
        _require_finite_bounds(lower_bounds, upper_bounds)
        sigma_jax = jnp.asarray(sigma) if sigma is not None else None

        n_params = len(lower_bounds)
        n_data = len(ydata_jax)

        # Log initialization
        logger.info(
            f"CMA-ES optimizer initialized: n_params={n_params}, n_data={n_data}, "
            f"restart_strategy={self.config.restart_strategy}",
        )
        logger.debug(
            f"CMA-ES bounds: lower={np.asarray(lower_bounds)}, "
            f"upper={np.asarray(upper_bounds)}",
        )

        # Determine population size
        popsize = self.config.popsize
        if popsize is None:
            popsize = compute_default_popsize(n_params)

            # Double population for cmaes-global preset
            # (detected by max_generations == 200 and bipop). Only applies
            # to the auto-computed default -- an explicit user popsize must
            # never be silently doubled (matches the reference logic in
            # nlsq/core/minpack.py's own auto-memory popsize estimate).
            if (
                self.config.max_generations == 200
                and self.config.restart_strategy == "bipop"
            ):
                popsize = popsize * 2
                logger.debug("CMA-ES: Using 2x population for cmaes-global preset")

        # Log memory optimization settings
        if self.config.population_batch_size is not None:
            logger.info(
                f"CMA-ES memory optimization: population_batch_size="
                f"{self.config.population_batch_size}",
            )
        if self.config.data_chunk_size is not None:
            logger.info(
                f"CMA-ES memory optimization: data_chunk_size="
                f"{self.config.data_chunk_size} (data streaming enabled)",
            )

        # Determine initial solution
        if p0 is not None:
            p0_jax = jnp.asarray(p0)
            # A p0 on (or beyond) a bound maps to logit(1e-8) ~ -18, where the
            # sigmoid is flat and the search cannot leave the bound, so move it 1%
            # inwards. An interior p0 is kept: with wide bounds 1% can be far away.
            # shortcut: an interior p0 within 1e-8 of the width counts as on the
            # bound (transform_from_bounds clamps there); needs rescaled bounds.
            width = upper_bounds - lower_bounds
            on_bound = (p0_jax - lower_bounds <= 1e-8 * width) | (
                upper_bounds - p0_jax <= 1e-8 * width
            )
            inward = jnp.clip(
                p0_jax, lower_bounds + 1e-2 * width, upper_bounds - 1e-2 * width
            )
            p0_jax = jnp.where(on_bound, inward, p0_jax)
            # Transform to unbounded space
            initial_solution = transform_from_bounds(p0_jax, lower_bounds, upper_bounds)
            logger.debug(f"CMA-ES starting from p0={np.asarray(p0_jax)}")
        else:
            # Start at center of bounds (x=0 in unbounded space = midpoint)
            initial_solution = jnp.zeros(n_params)
            midpoint = (lower_bounds + upper_bounds) / 2
            logger.debug(f"CMA-ES starting from bounds midpoint={np.asarray(midpoint)}")

        # Create fitness function
        fitness_fn = _create_fitness_function(
            f,
            xdata_jax,
            ydata_jax,
            lower_bounds,
            upper_bounds,
            sigma_jax,
            population_batch_size=self.config.population_batch_size,
            data_chunk_size=self.config.data_chunk_size,
        )

        checkpoint_manager, checkpoint_path, checkpoint_fingerprint = (
            self._setup_checkpointing(
                xdata_jax, ydata_jax, sigma_jax, lower_bounds, upper_bounds, popsize
            )
        )

        # Track wall time
        import time

        start_time = time.perf_counter()

        # Initialize diagnostics
        diagnostics = CMAESDiagnostics()

        # Run CMA-ES optimization (diagnostics updated in place)
        # x64_restored: the generations run the user model
        with (
            x64_restored(),
            self._preemption_handling(checkpoint_manager) as preemption_event,
        ):
            best_params_unbounded, best_fitness, generations = self._run_cmaes(
                fitness_fn,
                initial_solution,
                popsize,
                n_params,
                diagnostics,
                checkpoint_manager=checkpoint_manager,
                checkpoint_path=checkpoint_path,
                checkpoint_fingerprint=checkpoint_fingerprint,
                preemption_event=preemption_event,
            )

        # Update diagnostics
        diagnostics.total_generations = generations
        diagnostics.best_fitness = float(best_fitness)
        diagnostics.wall_time = time.perf_counter() - start_time

        # Transform best solution back to bounded space
        best_params = transform_to_bounds(
            best_params_unbounded,
            lower_bounds,
            upper_bounds,
        )

        logger.info(
            f"CMA-ES optimization completed: {generations} generations, "
            f"best_fitness={float(best_fitness):.6e}, "
            f"wall_time={diagnostics.wall_time:.2f}s",
        )
        _warn_if_never_finite(diagnostics.best_fitness, generations)

        # NLSQ refinement phase for proper pcov estimation
        if self.config.refine_with_nlsq:
            result = self._nlsq_refinement(
                f,
                xdata,
                ydata,
                best_params,
                bounds,
                sigma,
                **kwargs,
            )
            refined = result.get("nlsq_result")
            diagnostics.nlsq_refinement = bool(
                result.get("success", getattr(refined, "success", True))
            )
        else:
            warn_ignored_call_args(None, kwargs.get("kwargs"))
            result = self._unrefined_result(
                best_params, best_fitness, n_params, diagnostics
            )

        # Add diagnostics to result
        result["cmaes_diagnostics"] = diagnostics.to_dict()

        return result

    def _unrefined_result(
        self,
        best_params: jax.Array,
        best_fitness: jax.Array,
        n_params: int,
        diagnostics: CMAESDiagnostics,
    ) -> dict[str, Any]:
        """Result dict for ``refine_with_nlsq=False``.

        Exhausting ``max_generations`` (or a BIPOP schedule whose best run did not
        converge) is a budget stop, not convergence: ``success=False`` and a warning.
        """
        finite = bool(np.isfinite(best_fitness))
        reason = diagnostics.convergence_reason
        converged = finite and reason in ("xtol", "ftol")
        diagnostics.nlsq_refinement = False
        if finite and not converged:
            warnings.warn(
                f"CMA-ES stopped without converging ({reason}); the result is "
                "unrefined.",
                OptimizeWarning,
                stacklevel=4,
            )
        if converged:
            message = "CMA-ES optimization completed"
        elif finite:
            message = f"CMA-ES stopped without converging ({reason})"
        else:
            message = "CMA-ES never found a finite fitness value"
        return {
            "popt": np.asarray(best_params),
            "pcov": self._estimate_pcov_from_cmaes(n_params),
            "success": converged,
            "status": 1 if converged else 0,
            "message": message,
        }

    def _setup_checkpointing(
        self,
        xdata_jax: jax.Array,
        ydata_jax: jax.Array,
        sigma_jax: jax.Array | None,
        lower_bounds: jax.Array,
        upper_bounds: jax.Array,
        popsize: int,
    ) -> tuple[HPCCheckpointManager | None, Path | None, dict[str, Any] | None]:
        """Build the checkpoint manager/path/fingerprint for `fit()`, or
        `(None, None, None)` when `checkpoint_dir` is unset.

        `self.config.model_id`/`self.config.run_id` are guaranteed non-`None`
        here -- `CMAESConfig` validation raises at construction time if
        `checkpoint_dir` is set without them.
        """
        if self.config.checkpoint_dir is None:
            return None, None, None

        from nlsq.global_optimization.checkpoint import (
            HPCCheckpointManager,
            compute_fingerprint,
        )

        assert self.config.model_id is not None
        assert self.config.run_id is not None

        manager = HPCCheckpointManager()
        path = Path(self.config.checkpoint_dir) / f"{self.config.run_id}.h5"
        fingerprint = compute_fingerprint(
            model_id=self.config.model_id,
            xdata=np.asarray(xdata_jax),
            ydata=np.asarray(ydata_jax),
            sigma=np.asarray(sigma_jax) if sigma_jax is not None else None,
            bounds=(np.asarray(lower_bounds), np.asarray(upper_bounds)),
            config_fields={
                "popsize": popsize,
                "sigma": self.config.sigma,
                "tol_fun": self.config.tol_fun,
                "tol_x": self.config.tol_x,
                "seed": self.config.seed,
            },
        )
        return manager, path, fingerprint

    @contextlib.contextmanager
    def _preemption_handling(
        self,
        checkpoint_manager: HPCCheckpointManager | None,
    ) -> Iterator[threading.Event | None]:
        """Register SIGTERM/SIGUSR1 handlers for `fit()` when checkpointing
        is enabled and we're on the main thread, yielding the preemption
        event (or `None` if unavailable); restores the original handlers
        on exit, however `fit()`'s `_run_cmaes(...)` call inside the `with`
        block returns or raises (including via `CMAESPreempted`, a
        `SystemExit` subclass).
        """
        preemption_event: threading.Event | None = None
        previous_handlers: dict[int, Any] = {}
        if checkpoint_manager is None:
            yield preemption_event
            return

        if threading.current_thread() is not threading.main_thread():
            # signal.signal() raises ValueError off the main thread. Periodic
            # interval saves (Task 4) remain the crash-safety net when
            # CMAESOptimizer.fit() is called from a worker thread; this is a
            # documented reduction in coverage, not a silent no-op -- log it.
            logger.warning(
                "Checkpointing enabled but fit() was not called on the main "
                "thread: SIGTERM/SIGUSR1 preemption handling is unavailable "
                "here (Python's signal.signal() requires the main thread). "
                "Periodic interval saves still apply.",
            )
            yield preemption_event
            return

        if not hasattr(signal, "SIGUSR1"):
            # SIGUSR1 doesn't exist on Windows (signal.SIGTERM does, but
            # Windows' signal handling is not POSIX-equivalent either way).
            # Same degradation as the off-main-thread case above: log and
            # fall back to periodic interval saves rather than crashing on
            # an AttributeError for an attribute that's simply absent here.
            logger.warning(
                "Checkpointing enabled but SIGUSR1 is not available on this "
                "platform (Windows): SIGTERM/SIGUSR1 preemption handling is "
                "unavailable here. Periodic interval saves still apply.",
            )
            preemption_event = None
            yield preemption_event
            return

        preemption_event = threading.Event()

        def _handle_preemption(signum: int, frame: Any) -> None:
            preemption_event.set()

        for sig in (signal.SIGTERM, signal.SIGUSR1):
            previous_handlers[sig] = signal.signal(sig, _handle_preemption)
        try:
            yield preemption_event
        finally:
            for restore_sig, handler in previous_handlers.items():
                signal.signal(restore_sig, handler)

    def _resolve_seed(self) -> int:
        """Return the configured seed, or draw one and log it so the run can be replayed."""
        if self.config.seed is not None:
            return self.config.seed
        seed = int(
            np.random.default_rng().integers(2**31)
        )  # leaves the global stream alone
        logger.info(
            f"CMAESConfig.seed is None; drew seed={seed} (pass it back to reproduce)"
        )
        return seed

    def _run_cmaes(
        self,
        fitness_fn: Callable,
        initial_solution: jax.Array,
        popsize: int,
        n_params: int,
        diagnostics: CMAESDiagnostics,
        *,
        checkpoint_manager: HPCCheckpointManager | None = None,
        checkpoint_path: Path | None = None,
        checkpoint_fingerprint: dict[str, Any] | None = None,
        preemption_event: threading.Event | None = None,
    ) -> tuple[jax.Array, jax.Array, int]:
        """Run CMA-ES optimization loop with optional BIPOP restarts.

        Parameters
        ----------
        fitness_fn : Callable
            Fitness function for population evaluation.
        initial_solution : jax.Array
            Initial solution in unbounded space.
        popsize : int
            Population size (base population for BIPOP).
        n_params : int
            Number of parameters.
        diagnostics : CMAESDiagnostics
            Diagnostics object to update with run information.
        checkpoint_manager : HPCCheckpointManager | None, optional
            Forwarded to the single-run path only; not used when
            ``restart_strategy`` is ``"bipop"``.
        checkpoint_path : Path | None, optional
            Forwarded to the single-run path only.
        checkpoint_fingerprint : dict[str, Any] | None, optional
            Forwarded to the single-run path only.
        preemption_event : threading.Event | None, optional
            Forwarded to the single-run path only.

        Returns
        -------
        tuple[jax.Array, jax.Array, int]
            Best solution, best fitness, and total number of generations.
        """
        if self.config.restart_strategy == "bipop":
            return self._run_cmaes_with_bipop(
                fitness_fn,
                initial_solution,
                popsize,
                n_params,
                diagnostics,
            )
        return self._run_cmaes_single(
            fitness_fn,
            initial_solution,
            popsize,
            n_params,
            diagnostics,
            checkpoint_manager=checkpoint_manager,
            checkpoint_path=checkpoint_path,
            checkpoint_fingerprint=checkpoint_fingerprint,
            preemption_event=preemption_event,
        )

    def _run_cmaes_single(
        self,
        fitness_fn: Callable,
        initial_solution: jax.Array,
        popsize: int,
        n_params: int,
        diagnostics: CMAESDiagnostics,
        *,
        checkpoint_manager: HPCCheckpointManager | None = None,
        checkpoint_path: Path | None = None,
        checkpoint_fingerprint: dict[str, Any] | None = None,
        preemption_event: threading.Event | None = None,
    ) -> tuple[jax.Array, jax.Array, int]:
        """Run single CMA-ES optimization without restarts.

        Parameters
        ----------
        fitness_fn : Callable
            Fitness function for population evaluation.
        initial_solution : jax.Array
            Initial solution in unbounded space.
        popsize : int
            Population size.
        n_params : int
            Number of parameters.
        diagnostics : CMAESDiagnostics
            Diagnostics object to update with run information.
        checkpoint_manager : HPCCheckpointManager | None, optional
            Checkpoint manager used to load and save CMA-ES state. When
            ``None``, no checkpointing is done.
        checkpoint_path : Path | None, optional
            Checkpoint file. Required when ``checkpoint_manager`` is given.
        checkpoint_fingerprint : dict[str, Any] | None, optional
            Fingerprint passed to the manager on load and save. Required when
            ``checkpoint_manager`` is given.
        preemption_event : threading.Event | None, optional
            When set during the run, the current state is saved and
            ``CMAESPreempted`` is raised.

        Returns
        -------
        tuple[jax.Array, jax.Array, int]
            Best solution, best fitness, and number of generations.
        """
        from evosax.algorithms import (  # type: ignore[import-not-found,import-untyped]
            CMA_ES,
        )

        from nlsq.global_optimization.checkpoint import (
            CMAESCheckpointState,
            deserialize_evosax_state,
            deserialize_key,
            serialize_evosax_state,
            serialize_key,
        )

        checkpointing = checkpoint_manager is not None

        logger.info(
            f"Starting CMA-ES: popsize={popsize}, max_gen={self.config.max_generations}",
        )

        # Initialize CMA-ES
        es = CMA_ES(population_size=popsize, solution=initial_solution)
        params = es.default_params

        # Set initial sigma
        params = params.replace(std_init=self.config.sigma)

        # Initialize random key
        seed = self._resolve_seed()
        diagnostics.seed = seed
        key = jax.random.key(seed)

        # Initialize state
        key, subkey = jax.random.split(key)
        state = es.init(subkey, initial_solution, params)

        # Track best solution (evosax/NLSQ fitness is raw SSR: lower is better)
        best_solution = initial_solution
        best_fitness = jnp.array(jnp.inf)
        convergence_reason = "max_generations"
        evaluations = 0
        budget = self.config.max_total_evaluations
        budget_hit = False
        start_gen = 0
        loop_stop = self.config.max_generations  # = start_gen if resumed run is done

        if checkpointing:
            assert checkpoint_path is not None
            assert checkpoint_manager is not None
            assert checkpoint_fingerprint is not None
            checkpoint_bak_path = checkpoint_manager.bak_path(checkpoint_path)
            # Check for .bak too, not just the primary: if a crash deleted or
            # never finished writing the primary but a prior successful
            # save's rotated .bak survives, resume must still attempt it --
            # gating on the primary alone would silently skip
            # HPCCheckpointManager.load()'s own mandatory .bak fallback (FR8)
            # entirely and start fresh instead (caught in the third review
            # pass).
            if checkpoint_path.exists() or checkpoint_bak_path.exists():
                loaded = checkpoint_manager.load(
                    checkpoint_path, checkpoint_fingerprint
                )
                # serialize_evosax_state duck-types on `loaded`'s field
                # names (a CMAESCheckpointState) exactly like it does on a
                # real evosax State -- single source of truth for the
                # field list instead of hand-writing it again here.
                state = deserialize_evosax_state(
                    serialize_evosax_state(loaded),
                    state,
                )
                key = deserialize_key(loaded.key_data, loaded.key_impl)
                best_solution = loaded.best_solution
                best_fitness = jnp.asarray(loaded.best_fitness)
                diagnostics.fitness_history = list(loaded.fitness_history)
                start_gen = loaded.generation_counter
                _reject_stale_checkpoint(
                    start_gen, self.config.max_generations, checkpoint_path
                )
                logger.info(
                    f"Resumed CMA-ES from checkpoint at generation {start_gen} "
                    f"({checkpoint_path})",
                )
                # The loop checks std < tol_x right after each save, so a
                # checkpoint with std already below tol_x is a finished run:
                # return it as-is instead of running one more generation.
                if float(state.std) < self.config.tol_x:
                    convergence_reason = "xtol"
                    loop_stop = start_gen
                # Evaluations already spent by the checkpointed generations count
                # toward the budget: each resume must not get a fresh one.
                evaluations = start_gen * popsize
                budget_hit = budget is not None and evaluations >= budget
                loop_stop = start_gen if budget_hit else loop_stop

        # Progress milestones for logging (25%, 50%, 75%)
        # Build the dict from a list so later entries don't silently overwrite
        # earlier ones when max_generations is small (e.g. <=3 causes collisions).
        milestones = _progress_milestones(self.config.max_generations)

        def _save_checkpoint(gen_idx: int, current_key: jax.Array) -> None:
            assert checkpoint_manager is not None
            assert checkpoint_path is not None
            assert checkpoint_fingerprint is not None
            checkpoint_state = CMAESCheckpointState(
                generation_counter=gen_idx + 1,
                mean=state.mean,
                std=state.std,
                p_std=state.p_std,
                p_c=state.p_c,
                C=state.C,
                B=state.B,
                D=state.D,
                best_solution=best_solution,
                best_fitness=float(best_fitness),
                key_data=serialize_key(current_key),
                key_impl=str(jax.random.key_impl(current_key)),
                fitness_history=list(diagnostics.fitness_history),
                popsize=popsize,
            )
            checkpoint_manager.save(
                checkpoint_path, checkpoint_state, checkpoint_fingerprint
            )

        # Main optimization loop
        gen = start_gen - 1
        for gen in range(start_gen, loop_stop):
            key, key_ask, key_tell = jax.random.split(key, 3)

            # Ask for new population
            population, state = es.ask(key_ask, state, params)

            # Evaluate fitness
            fitness = fitness_fn(population)

            # Update CMA-ES state
            state, _metrics = es.tell(key_tell, population, fitness, state, params)

            # Track best (fitness is raw SSR, so lower is better)
            if state.best_fitness < best_fitness:
                best_fitness = state.best_fitness
                best_solution = state.best_solution

            # Record fitness history
            diagnostics.fitness_history.append(float(best_fitness))

            evaluations += popsize
            if budget is not None and evaluations >= budget:
                budget_hit = True
                break

            if preemption_event is not None and preemption_event.is_set():
                jax.block_until_ready((state.mean, state.C, state.best_solution))
                _save_checkpoint(gen, key)
                raise CMAESPreempted(gen + 1)

            if checkpointing and (gen + 1) % self.config.checkpoint_interval == 0:
                _save_checkpoint(gen, key)

            # Simple convergence check based on std
            if float(state.std) < self.config.tol_x:
                logger.info(
                    f"CMA-ES converged at generation {gen + 1}: "
                    f"std={float(state.std):.2e} < tol_x={self.config.tol_x:.2e}",
                )
                convergence_reason = "xtol"
                break

            # Log progress at milestones (INFO level)
            if gen + 1 in milestones:
                logger.info(
                    f"CMA-ES progress {milestones[gen + 1]}: "
                    f"gen={gen + 1}/{self.config.max_generations}, "
                    f"best_fitness={float(best_fitness):.6e}, std={float(state.std):.2e}",
                )

            # Log detailed progress at debug level
            if logger.isEnabledFor(logging.DEBUG) and (gen + 1) % 10 == 0:
                logger.debug(
                    f"Generation {gen + 1}/{self.config.max_generations}: "
                    f"best_fitness={float(best_fitness):.6e}, std={float(state.std):.6e}",
                )

        # `gen >= start_gen` is false only when a resumed checkpoint's
        # generation_counter already reached max_generations, so the `for`
        # loop above ran zero iterations (fully-converged-and-resumed edge
        # case) -- skip re-saving a checkpoint that made no new progress.
        if checkpointing and gen >= start_gen:
            _save_checkpoint(gen, key)

        if budget_hit:
            convergence_reason = _bipop_final_reason(
                "xtol" if float(state.std) < self.config.tol_x else None,
                True,
                evaluations,
                budget,
                0,
                self._budget_label,
            )

        # Update diagnostics
        diagnostics.final_sigma = float(state.std)
        diagnostics.convergence_reason = convergence_reason
        diagnostics.budget_exhausted = budget_hit
        diagnostics.total_restarts = 0

        return best_solution, best_fitness, gen + 1

    def _run_cmaes_with_bipop(
        self,
        fitness_fn: Callable,
        initial_solution: jax.Array,
        base_popsize: int,
        n_params: int,
        diagnostics: CMAESDiagnostics,
    ) -> tuple[jax.Array, jax.Array, int]:
        """Run CMA-ES with BIPOP restart strategy.

        Alternates between large and small population runs, tracking the
        global best across all restarts.

        Parameters
        ----------
        fitness_fn : Callable
            Fitness function for population evaluation.
        initial_solution : jax.Array
            Initial solution in unbounded space.
        base_popsize : int
            Base population size for BIPOP (will be doubled for large runs).
        n_params : int
            Number of parameters.
        diagnostics : CMAESDiagnostics
            Diagnostics object to update with run information.

        Returns
        -------
        tuple[jax.Array, jax.Array, int]
            Best solution, best fitness, and total number of generations.
        """
        from evosax.algorithms import (  # type: ignore[import-not-found,import-untyped]
            CMA_ES,
        )

        from nlsq.global_optimization.bipop import BIPOPRestarter

        logger.info(
            f"Starting CMA-ES with BIPOP: base_popsize={base_popsize}, "
            f"max_restarts={self.config.max_restarts}, max_gen={self.config.max_generations}",
        )

        # Resolve once so both the JAX key and the restarter's popsize RNG replay
        seed = self._resolve_seed()
        diagnostics.seed = seed

        # Initialize BIPOP restarter
        restarter = BIPOPRestarter(
            base_popsize=base_popsize,
            n_params=n_params,
            max_restarts=self.config.max_restarts,
            min_fitness_spread=self.config.tol_fun,
            seed=seed,
        )

        # Initialize random key
        key = jax.random.key(seed)

        total_generations = 0
        total_evaluations = 0
        budget = self.config.max_total_evaluations
        budget_hit = False
        best_run_reason: str | None = None  # how the run holding the best point ended
        final_sigma = self.config.sigma
        original_solution = initial_solution

        while True:  # 1 + max_restarts runs; exit via the exhausted check below
            # Get population size for this run
            popsize = restarter.get_next_popsize()
            run_type = "large" if popsize >= base_popsize * 2 else "small"

            logger.info(
                f"BIPOP restart #{restarter.restart_count + 1}: "
                f"popsize={popsize} ({run_type}), "
                f"max_gen={self.config.max_generations}",
            )

            # Initialize CMA-ES for this run
            es = CMA_ES(population_size=popsize, solution=initial_solution)
            params = es.default_params
            params = params.replace(std_init=self.config.sigma)

            key, subkey = jax.random.split(key)
            state = es.init(subkey, initial_solution, params)

            # Track best for this run (fitness is raw SSR: lower is better)
            run_best_solution = initial_solution
            run_best_fitness = jnp.array(jnp.inf)

            # Run optimization loop
            stagnation_counter = 0
            few_finite = False  # the current streak includes an unmeasurable spread
            gen = -1
            for gen in range(self.config.max_generations):
                key, key_ask, key_tell = jax.random.split(key, 3)

                population, state = es.ask(key_ask, state, params)
                fitness = fitness_fn(population)
                state, _metrics = es.tell(key_tell, population, fitness, state, params)
                total_evaluations += popsize

                # Track best for this run (fitness is raw SSR: lower is better)
                if state.best_fitness < run_best_fitness:
                    run_best_fitness = state.best_fitness
                    run_best_solution = state.best_solution

                # Record the best over all restarts, as the single-run path does
                diagnostics.fitness_history.append(
                    min(float(run_best_fitness), float(restarter.best_fitness))
                )

                # Budget first: a convergence/stagnation break below must not
                # skip it, or a restart schedule would silently overrun.
                budget_hit = budget is not None and total_evaluations >= budget
                if budget_hit:
                    break

                # Check for stagnation.
                fitness_spread = _finite_fitness_spread(fitness)
                # tol_fun is relative to the current best finite fitness (robust to a
                # wild first-generation candidate; data-scale invariant). shortcut:
                # a noise-free fit with SSR -> 0 never stagnates and runs to
                # max_generations; lower max_generations if that matters.
                finite_mask = jnp.isfinite(fitness)
                fitness_scale = (
                    max(
                        float(jnp.min(fitness[finite_mask])),
                        float(np.finfo(float).tiny),
                    )
                    if bool(jnp.any(finite_mask))
                    else None
                )
                if restarter.check_stagnation(fitness_spread / (fitness_scale or 1.0)):
                    stagnation_counter += 1
                    # A spread over < 2 finite candidates restarts, but is not ftol
                    few_finite = few_finite or int(jnp.sum(finite_mask)) < 2
                else:
                    stagnation_counter = 0
                    few_finite = False

                # Trigger restart after sustained stagnation (5 consecutive)
                if stagnation_counter >= 5:
                    logger.info(
                        f"BIPOP run #{restarter.restart_count + 1}: "
                        f"stagnation at gen {gen + 1}, fitness_spread={fitness_spread:.2e}",
                    )
                    break

                # Also check std-based convergence
                if float(state.std) < self.config.tol_x:
                    logger.info(
                        f"BIPOP run #{restarter.restart_count + 1}: "
                        f"converged at gen {gen + 1}, std={float(state.std):.2e}",
                    )
                    break

                # Log progress
                if logger.isEnabledFor(logging.DEBUG) and (gen + 1) % 10 == 0:
                    logger.debug(
                        f"BIPOP Run {restarter.restart_count + 1}: "
                        f"gen {gen + 1}/{self.config.max_generations}, "
                        f"best_fitness={float(run_best_fitness):.6e}, "
                        f"std={float(state.std):.6e}",
                    )

            total_generations += gen + 1
            final_sigma = float(state.std)

            logger.info(
                f"BIPOP run #{restarter.restart_count + 1} completed: "
                f"{gen + 1} generations, best_fitness={float(run_best_fitness):.6e}",
            )

            # Record restart info
            diagnostics.restart_history.append(
                {
                    "popsize": popsize,
                    "generations": gen + 1,
                    "best_fitness": float(run_best_fitness),
                    "final_sigma": final_sigma,
                },
            )

            # How this run ended (std/stagnation = converged), kept for the run that
            # holds the best point so `success` describes the returned solution.
            # Update global best
            if float(run_best_fitness) < restarter.best_fitness:
                best_run_reason = _run_end_reason(
                    float(state.std),
                    self.config.tol_x,
                    0 if few_finite else stagnation_counter,
                )
            restarter.update_best(run_best_solution, float(run_best_fitness))

            # A cleanly converged run ends that run only: stopping the whole schedule
            # here would keep BIPOP from ever exploring another basin.
            if budget_hit:
                break

            if restarter.exhausted:
                break

            # Register restart for next iteration
            restarter.register_restart()

            # Choose the next run's starting point: best-so-far (exploit),
            # the original starting point, or a fresh random point drawn
            # uniformly from the unbounded-space search region (explore) --
            # true BIPOP (Hansen 2009) randomizes large-population restarts
            # so a bad first basin doesn't anchor every subsequent run.
            #
            # `key` is split unconditionally into three keys (key, choice_key,
            # explore_key) on every iteration regardless of which branch
            # fires below -- consuming a *variable* number of splits per
            # branch would make the RNG stream for every later restart
            # depend on which branch upstream floating-point comparisons
            # (restarter.best_solution) happened to take, so two runs that
            # should be bitwise-identical (e.g. same seed, different
            # population_batch_size) could silently diverge after the first
            # restart whose branch choice differs between them. Only the
            # *split* needs to be unconditional for this guarantee -- the
            # actual (n_params,) array draw from explore_key is a pure,
            # side-effect-free function of that key, so it's only computed
            # in the branch that uses it.
            key, choice_key, explore_key = jax.random.split(key, 3)
            choice = jax.random.uniform(choice_key)
            if choice < 1.0 / 3.0 and restarter.best_solution is not None:
                initial_solution = restarter.best_solution
            elif choice < 2.0 / 3.0:
                initial_solution = jax.random.uniform(
                    explore_key,
                    shape=(n_params,),
                    minval=-_BIPOP_EXPLORE_RANGE,
                    maxval=_BIPOP_EXPLORE_RANGE,
                )
            else:
                initial_solution = original_solution

        # Get global best
        best_solution, best_fitness = restarter.get_best()
        if best_solution is None:
            best_solution = initial_solution
            best_fitness = float("inf")

        logger.info(
            f"BIPOP completed: {restarter.restart_count} restarts, "
            f"{total_generations} total generations",
        )

        convergence_reason = _bipop_final_reason(
            best_run_reason,
            budget_hit,
            total_evaluations,
            budget,
            self.config.max_restarts - restarter.restart_count,
            self._budget_label,
        )

        # Update diagnostics
        diagnostics.total_restarts = restarter.restart_count
        diagnostics.final_sigma = final_sigma
        diagnostics.convergence_reason = convergence_reason
        diagnostics.budget_exhausted = budget_hit

        return best_solution, jnp.array(best_fitness), total_generations

    def _nlsq_refinement(
        self,
        f: Callable,
        xdata: ArrayLike,
        ydata: ArrayLike,
        p0: jax.Array,
        bounds: tuple[ArrayLike, ArrayLike],
        sigma: ArrayLike | None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run NLSQ Trust Region Reflective refinement.

        This phase provides proper parameter covariance estimation via Jacobian.

        Parameters
        ----------
        f : Callable
            Model function.
        xdata : ArrayLike
            Independent variable data.
        ydata : ArrayLike
            Dependent variable data.
        p0 : jax.Array
            Initial parameters from CMA-ES.
        bounds : tuple[ArrayLike, ArrayLike]
            Parameter bounds.
        sigma : ArrayLike | None
            Standard deviation for weighted residuals.
        **kwargs : Any
            Additional arguments for curve_fit.

        Returns
        -------
        dict[str, Any]
            Result dictionary with popt, pcov, and additional fields.
        """
        from nlsq.core.minpack import curve_fit

        # Convert p0 to numpy for NLSQ
        p0_numpy = np.asarray(p0)

        logger.info(
            f"Starting NLSQ Trust Region Reflective refinement "
            f"(n_params={len(p0_numpy)})",
        )
        logger.debug(f"NLSQ refinement starting from: {p0_numpy}")

        # Convert to numpy arrays for NLSQ compatibility
        xdata_np = np.asarray(xdata)
        ydata_np = np.asarray(ydata)
        sigma_np = np.asarray(sigma) if sigma is not None else None

        try:
            # Refine with a standard curve_fit (TRF) call. curve_fit has no
            # ``workflow`` option, so drop it; there is no memory-aware tier
            # selection here, and very large datasets are fit in one pass.
            refinement_kwargs = {**kwargs}
            refinement_kwargs.pop("workflow", None)
            # CMAESOptimizer.fit returns a dictionary and needs the native
            # CurveFitResult here; tuple formatting belongs to its caller.
            for output_flag in ("full_output", "return_eval", "timeit"):
                refinement_kwargs.pop(output_flag, None)

            # The global search accepts points-first xdata (N, k); curve_fit takes
            # points-last (k, N). Hand it the transposed data and a model that
            # transposes back, so refinement fits the same problem.
            f_fit, x_fit = f, xdata_np
            n_obs = ydata_np.shape[0]
            if (
                xdata_np.ndim > 1
                and xdata_np.shape[0] == n_obs
                and xdata_np.shape[-1] != n_obs
            ):
                x_fit = np.moveaxis(xdata_np, 0, -1)

                def f_fit(x, *params):
                    return f(jnp.moveaxis(x, -1, 0), *params)

            result = curve_fit(
                f_fit,
                x_fit,
                ydata_np,
                p0=p0_numpy,
                sigma=sigma_np,
                bounds=bounds,
                **refinement_kwargs,
            )

            # CurveFitResult has .x for parameters, .pcov for covariance
            popt = np.asarray(result.x)  # type: ignore[union-attr]
            # None when compute_covariance=False reached this call via kwargs
            pcov = (
                None if result.pcov is None else np.asarray(result.pcov)  # type: ignore[union-attr]
            )

            # TRF can stop at its first iteration after nudging a parameter off
            # a bound (absolute gtol at tiny y); never return a worse point.
            ssr_cma = self._weighted_ssr(f, xdata_np, ydata_np, sigma_np, p0_numpy)
            ssr_ref = self._weighted_ssr(f, xdata_np, ydata_np, sigma_np, popt)
            # A robust loss raises the plain SSR on purpose, so the plain-SSR
            # comparison only applies to the default linear loss.
            linear_loss = refinement_kwargs.get("loss", "linear") == "linear"
            if (
                linear_loss
                and np.isfinite(ssr_cma)
                and not ssr_ref <= ssr_cma * (1.0 + 1e-8)
            ):
                logger.warning(
                    "NLSQ refinement increased the weighted SSR (%.6e -> %.6e); "
                    "keeping the CMA-ES result.",
                    ssr_cma,
                    ssr_ref,
                )
                return {
                    "popt": p0_numpy,
                    "pcov": self._estimate_pcov_from_cmaes(len(p0_numpy)),
                    "success": False,
                    "status": 0,
                    "message": "CMA-ES completed; NLSQ refinement did not "
                    "improve the fit and was discarded",
                }

            # Compute parameter change from CMA-ES to NLSQ
            param_change = np.linalg.norm(popt - p0_numpy)
            logger.info(
                f"NLSQ refinement completed: "
                f"parameter adjustment norm={param_change:.6e}",
            )
            logger.debug(f"NLSQ refined popt={popt}")

            return {
                "popt": popt,
                "pcov": pcov,
                "nlsq_result": result,  # Include full result for diagnostics
            }

        except NotImplementedError:
            # A caller explicitly asked for something curve_fit() cannot
            # honor (e.g. sigma on a chunked/streaming refinement fit) --
            # silently falling back to the unrefined CMA-ES result here
            # would defeat that same "fail loudly instead of silently
            # dropping it" contract one level up. Let it propagate.
            raise
        except Exception as e:
            logger.warning(f"NLSQ refinement failed: {e}. Using CMA-ES result.")
            warnings.warn(
                f"NLSQ refinement failed: {e}. Returning the unrefined CMA-ES "
                "result; its covariance is not an estimate.",
                OptimizeWarning,
                skip_file_prefixes=_NLSQ_DIR,
            )
            # Return the CMA-ES point, but flag the failure so callers do not
            # report an unrefined (rough-pcov) result as a converged fit.
            return {
                "popt": p0_numpy,
                "pcov": self._estimate_pcov_from_cmaes(len(p0_numpy)),
                "success": False,
                "status": 0,
                "message": f"CMA-ES completed; NLSQ refinement failed: {e}",
            }

    @staticmethod
    def _weighted_ssr(f: Any, x: Any, y: Any, sigma: Any, p: Any) -> float:
        """Weighted sum of squared residuals; ``inf`` if non-finite or f fails."""
        try:
            predicted = np.asarray(model_output(f(x, *p)))
            r = np.asarray(y, dtype=float) - predicted
            if sigma is not None:
                sig = np.asarray(sigma, dtype=float)
                if sig.ndim == 2:
                    r = np.linalg.solve(np.linalg.cholesky(sig), r)
                else:
                    r = r / sig
            ssr = float(np.sum(r * r))
        except Exception:
            return float("inf")
        return ssr if np.isfinite(ssr) else float("inf")

    def _estimate_pcov_from_cmaes(self, n_params: int) -> NDArray[np.floating]:
        """Estimate parameter covariance when NLSQ refinement is disabled.

        This is a rough estimate; for proper pcov, use refine_with_nlsq=True.

        Parameters
        ----------
        n_params : int
            Number of parameters.

        Returns
        -------
        NDArray[np.floating]
            Estimated covariance matrix (diagonal approximation).
        """
        # Return diagonal matrix with inf variance to indicate unknown covariance
        # Proper pcov requires Jacobian from NLSQ
        # Use np.full to avoid RuntimeWarning from 0.0 * np.inf = nan in np.eye() * np.inf
        pcov = np.full((n_params, n_params), 0.0)
        np.fill_diagonal(pcov, np.inf)
        return pcov
