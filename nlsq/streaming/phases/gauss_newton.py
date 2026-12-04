"""Phase 2: Streaming Gauss-Newton optimization.

This module contains the GaussNewtonPhase class that encapsulates
the streaming Gauss-Newton logic for the AdaptiveHybridStreamingOptimizer.

The Gauss-Newton phase streams over the full dataset in chunks,
accumulating JtJ and Jtr implicitly, and solving normal equations via CG.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from nlsq.config import model_output, require_x64, to_float64
from nlsq.core._option_checks import require_real
from nlsq.streaming.normal_equations import NormalEquations, cached_kernel
from nlsq.streaming.validators import validate_group_variance_bounds
from nlsq.utils.logging import get_logger

if TYPE_CHECKING:
    from jax import Array

    from nlsq.precision.parameter_normalizer import NormalizedModelWrapper
    from nlsq.streaming.hybrid_config import HybridStreamingConfig

_logger = get_logger("gauss_newton_phase")


def scaled_norm(v: Any) -> float:
    """Euclidean norm that cannot overflow/underflow while squaring.

    ``jnp.linalg.norm`` squares first, so a finite vector with entries above
    ~1e154 gets an ``inf`` norm. Non-finite entries give ``inf``/``nan``.

    Parameters
    ----------
    v : array_like
        Vector, converted to a float array.

    Returns
    -------
    float
        Euclidean norm of ``v``.
    """
    a = np.abs(np.asarray(v, dtype=float))
    m = float(a.max(initial=0.0))
    if m == 0.0 or not np.isfinite(m):
        return m
    return m * float(np.sqrt(np.sum((a / m) ** 2)))


# Scale-free first-order optimality below which a cost-change stop is accepted
# (same value as adaptive_hybrid._GN_RELGRAD_SUCCESS).
_GN_RELGRAD_SUCCESS = 1e-6


def _relative_gradient(params, JTJ, JTr, residual_sum_sq, bounds=None) -> float:
    """``max_j |J_j.r| / (||J_j|| ||r||)``, skipping components held at a bound."""
    g = np.asarray(JTr, dtype=float)
    if bounds is not None:
        lb, ub = (np.asarray(b, dtype=float) for b in bounds)
        q = np.asarray(params, dtype=float)
        g = np.where(((q <= lb) & (g <= 0)) | ((q >= ub) & (g >= 0)), 0.0, g)
    denom = np.sqrt(np.maximum(np.diag(np.asarray(JTJ, dtype=float)), 0.0)) * np.sqrt(
        max(float(residual_sum_sq), 0.0)
    )
    cos = np.where(denom > 0, np.abs(g) / np.where(denom > 0, denom, 1.0), 0.0)
    return float(np.max(cos)) if cos.size else 0.0


def project_gradient(params: Any, JTr: Any, bounds: Any) -> tuple[Any, Any]:
    """Zero the ``J^T r`` components held at an active bound.

    A variable on a bound whose descent direction (``J^T r``) points out of the
    box is held fixed, as in ``exact_lm.free_set``.

    Parameters
    ----------
    params : array_like
        Parameters, inside ``bounds``.
    JTr : array_like
        ``J^T r`` at ``params``, including any penalty term.
    bounds : tuple of array_like or None
        ``(lb, ub)``.

    Returns
    -------
    free : array_like or None
        Boolean mask of the free variables, or None if none is held.
    projected : array_like
        ``JTr`` with the held components set to zero.
    """
    params, JTr = to_float64((params, JTr), integers=True)
    if bounds is not None:
        lb, ub = bounds
        at_bound = ((params <= lb) & (JTr <= 0)) | ((params >= ub) & (JTr >= 0))
        if bool(jnp.any(at_bound)):
            return ~at_bound, jnp.where(at_bound, 0.0, JTr)
    return None, JTr


def clip_to_radius(step: Any, radius: float) -> Any:
    """``step`` scaled onto the trust-region boundary if it is longer than ``radius``.

    Overflow-safe: a finite step of norm 1e180 is clipped, not zeroed. A
    non-finite step is returned unchanged.

    Parameters
    ----------
    step : array_like
        Step vector.
    radius : float
        Trust-region radius.

    Returns
    -------
    array_like
        ``step`` itself if it is zero, non-finite or within ``radius``,
        otherwise a JAX array scaled to norm ``radius``.
    """
    step = to_float64(step, integers=True)  # also switches x64 back on
    a = np.abs(np.asarray(step, dtype=float))
    m = float(a.max(initial=0.0))
    if m == 0.0 or not np.isfinite(m):
        return step
    unit_norm = float(np.sqrt(np.sum((a / m) ** 2)))  # ||step|| = m * unit_norm
    if m * unit_norm <= radius:
        return step
    return jnp.asarray(np.asarray(step, dtype=float) / m * (radius / unit_norm))


def reject_complex(**inputs: Any) -> None:
    """Reject complex input before a float cast drops the imaginary part.

    Parameters
    ----------
    **inputs : array_like
        Inputs keyed by the name used in the error message.

    Raises
    ------
    ValueError
        If any input holds complex values.
    """
    for name, value in inputs.items():
        require_real(name, value)


def validate_phase_data(x_data: Any, y_data: Any) -> None:
    """Raise ``ValueError`` unless ``y_data`` is 1-D with one value per ``x_data`` row.

    The standalone phases slice both arrays by ``len(x_data)``, so an unmatched
    tail of ``y_data`` would otherwise be dropped without a trace.

    Parameters
    ----------
    x_data : array_like
        Independent data; its length is the number of observations.
    y_data : array_like
        Response data.

    Raises
    ------
    ValueError
        If ``x_data`` is empty or ``y_data`` is not 1-D with length
        ``len(x_data)``.
    """
    n, m = len(x_data), np.shape(y_data)
    if n == 0 or len(m) != 1 or m[0] != n:
        raise ValueError(
            "xdata and ydata must be non-empty with one 1-D response per "
            f"observation; got {n} xdata rows and ydata of shape {m}."
        )


def project_to_bounds(params: Any, bounds: Any) -> Any:
    """``params`` clipped into ``bounds`` (a ``(lb, ub)`` pair or ``None``).

    Parameters
    ----------
    params : array_like
        Parameter vector, real-valued.
    bounds : tuple or None
        ``(lb, ub)`` pair, or None for no bounds.

    Returns
    -------
    jnp.ndarray
        ``params`` as a ``float64`` array, clipped into ``bounds`` if given.
    """
    require_x64()
    params = jnp.asarray(params, dtype=jnp.float64)
    return params if bounds is None else jnp.clip(params, *bounds)


@dataclass(frozen=True, slots=True)
class GNResult:
    """Result from streaming Gauss-Newton phase.

    Attributes
    ----------
    params : Array
        Final optimized parameters.
    cost : float
        Final cost value.
    iterations : int
        Number of GN iterations.
    converged : bool
        Whether GN converged.
    jacobian : Array | None
        Final Jacobian matrix (optional).
    cov : Array | None
        Parameter covariance matrix (optional).
    """

    params: Array
    cost: float
    iterations: int
    converged: bool
    jacobian: Array | None = None
    cov: Array | None = None


class GaussNewtonPhase:
    """Phase 2: Streaming Gauss-Newton with implicit JtJ.

    This class encapsulates the streaming Gauss-Newton logic for large
    dataset optimization. It streams over the full dataset in chunks,
    accumulating J^T J and J^T r, then solving the normal equations.

    Parameters
    ----------
    config : HybridStreamingConfig
        Configuration for streaming optimization.
    normalized_model : NormalizedModelWrapper
        Model wrapper operating in normalized parameter space.
    normalized_bounds : tuple of array_like or None
        Parameter bounds in normalized space.

    Attributes
    ----------
    config : HybridStreamingConfig
        Configuration object.
    normalized_model : NormalizedModelWrapper
        Normalized model wrapper.
    normalized_bounds : tuple of array_like or None
        Bounds in normalized space.

    Notes
    -----
    The Gauss-Newton method iteratively solves::

        (J^T J) @ step = J^T r

    where J is the Jacobian and r is the residual vector.
    """

    def __init__(
        self,
        config: HybridStreamingConfig,
        normalized_model: NormalizedModelWrapper,
        normalized_bounds: tuple[jnp.ndarray, jnp.ndarray] | None = None,
    ) -> None:
        """Initialize GaussNewtonPhase.

        Parameters
        ----------
        config : HybridStreamingConfig
            Configuration for streaming optimization.
        normalized_model : NormalizedModelWrapper
            Model wrapper operating in normalized parameter space.
        normalized_bounds : tuple of array_like or None
            Parameter bounds in normalized space.
        """
        self.config = config
        self.normalized_model = normalized_model
        self.normalized_bounds = normalized_bounds

        # Pre-compiled functions (set externally or lazily initialized)
        self._jacobian_fn_compiled: Callable | None = None
        self._cost_fn_compiled: Callable | None = None

        # Accumulators for checkpointing
        self.phase2_JTJ_accumulator: jnp.ndarray | None = None
        self.phase2_JTr_accumulator: jnp.ndarray | None = None

        # Stall detection
        self._consecutive_rejections: int = 0

        # (model, jacobian_fn, kernel) of the last cached_kernel build
        self._normal_eq: tuple[Any, Any, NormalEquations] | None = None

    def set_jacobian_fn(self, fn: Callable | None) -> None:
        """Set pre-compiled Jacobian function.

        Parameters
        ----------
        fn : callable or None
            Pre-compiled Jacobian function, or None to clear it.
        """
        self._jacobian_fn_compiled = fn

    def set_cost_fn(self, fn: Callable | None) -> None:
        """Set pre-compiled cost function.

        Parameters
        ----------
        fn : callable or None
            Pre-compiled cost function, or None to clear it.
        """
        self._cost_fn_compiled = fn

    @staticmethod
    def _track_best(best_tracker: dict[str, Any], params: Any, cost: float) -> None:
        """Keep the shared best point paired with its objective value."""
        if cost < best_tracker.get("best_cost_global", float("inf")):
            best_tracker["best_cost_global"] = cost
            best_tracker["best_params_global"] = params

    def run(
        self,
        data_source: tuple[jnp.ndarray, jnp.ndarray],
        initial_params: jnp.ndarray,
        phase_history: list[dict[str, Any]],
        best_tracker: dict[str, Any],
    ) -> dict[str, Any]:
        """Run Phase 2 streaming Gauss-Newton optimization.

        Parameters
        ----------
        data_source : tuple of array_like
            Full dataset as (x_data, y_data).
        initial_params : array_like
            Starting parameters in normalized space (from Phase 1).
        phase_history : list
            Phase history list to append records to.
        best_tracker : dict
            Dictionary tracking best_params_global and best_cost_global.

        Returns
        -------
        result : dict
            Phase 2 optimization result with keys:
            - 'final_params': Final parameters in normalized space
            - 'best_params': Best parameters found
            - 'best_cost': Best cost achieved
            - 'final_cost': Final cost value
            - 'iterations': Number of Gauss-Newton iterations
            - 'convergence_reason': Why optimization stopped
            - 'gradient_norm': Final gradient norm
            - 'JTJ_final': Final accumulated J^T J matrix (for Phase 3)
            - 'residual_sum_sq': Total residual sum of squares (for Phase 3)
            - 'gn_result': GNResult dataclass instance
        """
        # the jitted chunk kernel bakes in model state read at trace time: one run only
        self._normal_eq = None
        require_x64()
        x_data, y_data = data_source
        reject_complex(xdata=x_data, ydata=y_data, p0=initial_params)
        x_data, y_data = to_float64((x_data, y_data))
        initial_params = to_float64(initial_params, integers=True)
        validate_phase_data(x_data, y_data)
        # An infeasible start is projected before it is scored or tracked as best.
        current_params = project_to_bounds(initial_params, self.normalized_bounds)
        trust_radius = self.config.trust_region_initial

        # Track best parameters
        best_params = current_params
        best_cost = jnp.inf
        prev_cost = jnp.inf

        n_params = len(current_params)
        validate_group_variance_bounds(self.config, n_params)
        chunk_size = self.config.chunk_size
        n_points = len(x_data)

        verbose = getattr(self.config, "verbose", 1)
        log_frequency = getattr(self.config, "log_frequency", 1)

        # Compute initial JTJ with progress reporting
        n_chunks = (n_points + chunk_size - 1) // chunk_size
        init_start_time = time.time()
        if verbose >= 1:
            _logger.info(
                f"  Computing initial JTJ ({n_chunks} chunks, {n_points:,} points)...",
            )

        def report(chunk_idx: int) -> None:
            if verbose >= 1 and (
                (chunk_idx + 1) % max(1, n_chunks // 10) == 0
                or (chunk_idx + 1) == n_chunks
            ):
                elapsed = time.time() - init_start_time
                pct = (chunk_idx + 1) / n_chunks * 100
                _logger.info(
                    f"  Initial JTJ: {chunk_idx + 1}/{n_chunks} chunks "
                    f"({pct:.0f}%), elapsed={elapsed:.1f}s",
                )

        final_JTJ, final_JTr, final_residual_sum_sq = self._accumulate_pass(
            current_params, x_data, y_data, on_chunk=report
        )

        if verbose >= 1:
            init_elapsed = time.time() - init_start_time
            _logger.info(
                f"  Initial JTJ complete: cost={final_residual_sum_sq:.6e}, "
                f"time={init_elapsed:.1f}s",
            )

        # Initialize stall detection
        self._consecutive_rejections = 0
        gradient_norm = 0.0
        new_cost = float(
            final_residual_sum_sq,
        )  # guard: used after loop; set to initial cost
        # Seed best from the starting point (same cost as the trial costs,
        # incl. any group-variance term) so an all-rejected run returns it
        # rather than a rejected trial.
        best_cost = self._compute_cost(current_params, x_data, y_data)
        # Same objective as the trial costs, for the rejected-first-step fallback.
        initial_cost = best_cost
        self._track_best(best_tracker, current_params, best_cost)

        # Gauss-Newton loop
        for iteration in range(self.config.gauss_newton_max_iterations):
            iter_start_time = time.time()

            # Perform one Gauss-Newton iteration
            iter_result = self._gauss_newton_iteration(
                data_source,
                current_params,
                trust_radius,
            )

            new_params = iter_result["new_params"]
            new_cost = iter_result["new_cost"]
            gradient_norm = iter_result["gradient_norm"]
            actual_reduction = iter_result["actual_reduction"]
            trust_radius = iter_result["trust_radius"]
            iter_time = time.time() - iter_start_time

            # Progress logging
            if verbose >= 1 and (iteration + 1) % log_frequency == 0:
                max_iter = self.config.gauss_newton_max_iterations
                _logger.info(
                    f"  GN iter {iteration + 1}/{max_iter}: "
                    f"cost={new_cost:.6e}, grad={gradient_norm:.6e}, "
                    f"red={actual_reduction:.6e}, Δ={trust_radius:.4f}, "
                    f"time={iter_time:.1f}s",
                )

            # Track global best
            self._track_best(best_tracker, new_params, new_cost)

            # Accept step if cost decreased. On the first iteration
            # (prev_cost still inf), a rejected step must fall back to the
            # true pre-loop SSR, not new_cost itself -- falling back to
            # new_cost makes cost_change (computed below) exactly zero,
            # which spuriously signals convergence after one rejected step
            # with zero real progress.
            cost_before_step = prev_cost if jnp.isfinite(prev_cost) else initial_cost

            if actual_reduction > 0:
                current_params = new_params
                # best follows the accepted point, so the returned statistics
                # always describe the returned parameters
                best_params, best_cost = new_params, new_cost
                cost_before_step = (
                    prev_cost
                    if jnp.isfinite(prev_cost)
                    else new_cost + actual_reduction
                )
                prev_cost = new_cost
                self._consecutive_rejections = 0

                # Recompute J^T J at new params for Phase 3
                final_JTJ, final_JTr, final_residual_sum_sq = self._accumulate_pass(
                    current_params, x_data, y_data
                )
                # The test below and the report describe the accepted point, not
                # the one the step started from.
                penalized_JTr = self._add_group_variance_terms(
                    current_params,
                    final_JTJ,
                    final_JTr,
                    final_residual_sum_sq,
                    n_points,
                )[1]
                gradient_norm = float(
                    scaled_norm(
                        project_gradient(
                            current_params, penalized_JTr, self.normalized_bounds
                        )[1]
                    )
                )
            else:
                self._consecutive_rejections += 1

                # Stall detection
                if self._consecutive_rejections >= 10 and gradient_norm > 1e-4:
                    trust_radius = self.config.trust_region_initial
                    self._consecutive_rejections = 0
                    if verbose >= 1:
                        _logger.info(
                            f"  Stall detected: resetting trust radius to "
                            f"{trust_radius:.4f}",
                        )

            # Check convergence: gradient norm, capped by the problem's own scale
            # (||J||*||r||) so small-valued data cannot satisfy it at the start.
            gradient_scale = min(
                1.0,
                float(np.sqrt(jnp.trace(final_JTJ)))
                * float(np.sqrt(final_residual_sum_sq)),
            )
            if gradient_norm <= self.config.gauss_newton_tol * gradient_scale:
                phase_record = {
                    "phase": 2,
                    "name": "gauss_newton",
                    "iterations": iteration + 1,
                    "final_cost": best_cost,
                    "best_cost": best_cost,
                    "convergence_reason": "Gradient norm below tolerance",
                    "gradient_norm": gradient_norm,
                    "timestamp": time.time(),
                }
                phase_history.append(phase_record)

                # Return the best accepted point, not the last trial point: if
                # the final step was rejected (actual_reduction <= 0), new_params
                # is strictly worse than best_params.
                gn_result = GNResult(
                    params=best_params,
                    cost=best_cost,
                    iterations=iteration + 1,
                    converged=True,
                )

                return {
                    "final_params": best_params,
                    "best_params": best_params,
                    "best_cost": best_cost,
                    "final_cost": best_cost,
                    "iterations": iteration + 1,
                    "convergence_reason": "Gradient norm below tolerance",
                    "gradient_norm": gradient_norm,
                    "JTJ_final": final_JTJ,
                    "residual_sum_sq": final_residual_sum_sq,
                    "gn_result": gn_result,
                }

            # Check convergence: cost change
            cost_change = abs(cost_before_step - new_cost)
            relative_change = cost_change / max(
                abs(cost_before_step), float(jnp.finfo(jnp.float64).tiny)
            )

            # Same stationarity guard as the adaptive optimizer: a rejected or
            # truncated step with a small cost change is not convergence while the
            # residual is still correlated with a Jacobian column.
            if (
                relative_change < self.config.gauss_newton_tol
                and _relative_gradient(
                    current_params,
                    *self._add_group_variance_terms(
                        current_params,
                        final_JTJ,
                        final_JTr,
                        final_residual_sum_sq,
                        n_points,
                    ),
                    self.normalized_bounds,
                )
                <= _GN_RELGRAD_SUCCESS
            ):
                phase_record = {
                    "phase": 2,
                    "name": "gauss_newton",
                    "iterations": iteration + 1,
                    "final_cost": best_cost,
                    "best_cost": best_cost,
                    "convergence_reason": "Cost change below tolerance",
                    "gradient_norm": gradient_norm,
                    "timestamp": time.time(),
                }
                phase_history.append(phase_record)

                # Return the best accepted point, not the last trial point: a
                # rejected final step leaves new_params worse than best_params.
                gn_result = GNResult(
                    params=best_params,
                    cost=best_cost,
                    iterations=iteration + 1,
                    converged=True,
                )

                return {
                    "final_params": best_params,
                    "best_params": best_params,
                    "best_cost": best_cost,
                    "final_cost": best_cost,
                    "iterations": iteration + 1,
                    "convergence_reason": "Cost change below tolerance",
                    "gradient_norm": gradient_norm,
                    "JTJ_final": final_JTJ,
                    "residual_sum_sq": final_residual_sum_sq,
                    "gn_result": gn_result,
                }

        # Maximum iterations reached.
        # Use prev_cost when steps were accepted (prev_cost stays jnp.inf when
        # every step was rejected).
        # (every step rejected: current_params is still the start, at initial_cost)
        reported_final_cost = prev_cost if jnp.isfinite(prev_cost) else initial_cost
        phase_record = {
            "phase": 2,
            "name": "gauss_newton",
            "iterations": self.config.gauss_newton_max_iterations,
            "final_cost": reported_final_cost,
            "best_cost": best_cost,
            "convergence_reason": "Maximum iterations reached",
            "gradient_norm": gradient_norm,
            "timestamp": time.time(),
        }
        phase_history.append(phase_record)

        gn_result = GNResult(
            params=best_params,
            cost=best_cost,
            iterations=self.config.gauss_newton_max_iterations,
            converged=False,
        )

        return {
            "final_params": best_params,
            "best_params": best_params,
            "best_cost": best_cost,
            "final_cost": reported_final_cost,
            "iterations": self.config.gauss_newton_max_iterations,
            "convergence_reason": "Maximum iterations reached",
            "gradient_norm": gradient_norm,
            "JTJ_final": final_JTJ,
            "residual_sum_sq": final_residual_sum_sq,
            "gn_result": gn_result,
        }

    def _add_group_variance_terms(
        self,
        current_params: jnp.ndarray,
        JTJ: jnp.ndarray,
        JTr: jnp.ndarray,
        total_cost: float,
        n_points: int,
    ) -> tuple[jnp.ndarray, jnp.ndarray, float]:
        """Add the group-variance penalty to ``(J^T J, J^T r, cost)`` at ``current_params``.

        Unchanged when the regularization is disabled. Shared by the step and the
        stationarity check so both see the same (penalized) objective.
        """
        # Add group variance regularization if enabled
        if (
            self.config.enable_group_variance_regularization
            and self.config.group_variance_indices
        ):
            var_lambda = self.config.group_variance_lambda
            # Variance is over PHYSICAL params p = D q + o (D = diag(scales));
            # chain rule: grad_q = D grad_p, H_q = D H_p D.
            normalizer = self.normalized_model.normalizer
            physical = normalizer.denormalize(current_params)
            scales = normalizer.scales
            for start, end in self.config.group_variance_indices:
                group_params = physical[start:end]
                d = scales[start:end]
                n_group = end - start
                group_mean = jnp.mean(group_params)

                grad_var = d * (2.0 / n_group) * (group_params - group_mean)
                # The cost is SSR + var_lambda*var*n_points, so J^T r (the
                # negative gradient of cost/2) carries n_points/2 of it.
                JTr = JTr.at[start:end].add(-0.5 * var_lambda * grad_var * n_points)

                diag_term = (2.0 / n_group) * jnp.eye(n_group)
                off_diag_term = (2.0 / (n_group * n_group)) * jnp.ones(
                    (n_group, n_group),
                )
                H_var = d[:, None] * (diag_term - off_diag_term) * d[None, :]
                JTJ = JTJ.at[start:end, start:end].add(
                    0.5 * var_lambda * H_var * n_points
                )

                group_var = jnp.var(group_params)
                total_cost += var_lambda * float(group_var) * n_points
        return JTJ, JTr, total_cost

    def _gauss_newton_iteration(
        self,
        data_source: tuple[jnp.ndarray, jnp.ndarray],
        current_params: jnp.ndarray,
        trust_radius: float,
    ) -> dict[str, Any]:
        """Perform one complete Gauss-Newton iteration.

        Parameters
        ----------
        data_source : tuple of array_like
            Full dataset as (x_data, y_data).
        current_params : array_like
            Current parameters in normalized space.
        trust_radius : float
            Current trust region radius.

        Returns
        -------
        result : dict
            Iteration result with keys: new_params, new_cost, step,
            actual_reduction, predicted_reduction, trust_radius, gradient_norm.
        """
        x_data, y_data = data_source
        n_points = len(x_data)

        JTJ, JTr, total_cost = self._accumulate_pass(current_params, x_data, y_data)

        JTJ, JTr, total_cost = self._add_group_variance_terms(
            current_params, JTJ, JTr, total_cost, n_points
        )

        # Active set, as in the adaptive engine
        free, solve_JTr = project_gradient(current_params, JTr, self.normalized_bounds)
        gradient_norm = float(scaled_norm(solve_JTr))

        if free is None:
            solve_JTJ = JTJ
        else:
            fixed_diag = jnp.max(jnp.where(free, jnp.diag(JTJ), 0.0))
            fixed_diag = jnp.where(fixed_diag > 0, fixed_diag, 1.0)
            solve_JTJ = jnp.where(free[:, None] & free[None, :], JTJ, 0.0) + jnp.diag(
                jnp.where(free, 0.0, fixed_diag)
            )

        # Solve for Gauss-Newton step
        step, predicted_reduction = self._solve_gauss_newton_step(
            solve_JTJ,
            solve_JTr,
            trust_radius,
        )

        # Apply step
        new_params = current_params + step

        # Clip to bounds if available
        if self.normalized_bounds is not None:
            lb, ub = self.normalized_bounds
            unclipped = new_params
            new_params = jnp.clip(new_params, lb, ub)
            if free is not None or not bool(jnp.array_equal(new_params, unclipped)):
                # Predicted reduction must describe the step actually taken
                step = new_params - current_params
                predicted_reduction = float(
                    jnp.maximum(
                        jnp.dot(JTr, step) - 0.5 * jnp.dot(step, JTJ @ step), 0.0
                    )
                )

        # Evaluate cost at new parameters
        new_cost = self._compute_cost(new_params, x_data, y_data)

        # Compute actual reduction
        actual_reduction = total_cost - new_cost

        # Update trust region.
        # actual_reduction is a full sum-of-squares reduction (||r||^2), while
        # predicted_reduction is for the 0.5*||r||^2 Gauss-Newton model. Halve
        # the actual side here so the ratio is ~1 for a good step (previously it
        # was ~2, which over-expanded / under-shrank the trust radius). Only the
        # ratio is rescaled; the returned actual_reduction stays full-SSR because
        # the outer loop reconstructs cost_before_step from it.
        if predicted_reduction > 0:
            reduction_ratio = (0.5 * actual_reduction) / predicted_reduction
        else:
            reduction_ratio = 0.0

        min_trust_radius = getattr(self.config, "min_trust_radius", 1e-8)
        max_trust_radius = getattr(self.config, "max_trust_radius", 1000.0)
        step_norm = float(scaled_norm(step))

        if reduction_ratio < 0.25:
            new_trust_radius = trust_radius * 0.5
            if actual_reduction <= 0:
                # Rejected: shrink relative to the step actually taken, else a radius
                # larger than ||step|| re-proposes the identical step.
                new_trust_radius = 0.5 * min(trust_radius, step_norm)
            if new_trust_radius < min_trust_radius and gradient_norm > 1e-4:
                scaled_grad = 0.1 * gradient_norm / max(1.0, gradient_norm)
                new_trust_radius = min(scaled_grad, 1.0)
        elif reduction_ratio > 0.75 and step_norm >= 0.9 * trust_radius:
            new_trust_radius = min(trust_radius * 2.0, max_trust_radius)
        else:
            new_trust_radius = trust_radius

        new_trust_radius = max(new_trust_radius, min_trust_radius)

        return {
            "new_params": new_params,
            "new_cost": new_cost,
            "step": step,
            "actual_reduction": actual_reduction,
            "predicted_reduction": predicted_reduction,
            "trust_radius": new_trust_radius,
            "gradient_norm": gradient_norm,
        }

    def _accumulate_pass(
        self,
        params: jnp.ndarray,
        x_data: jnp.ndarray,
        y_data: jnp.ndarray,
        on_chunk: Callable[[int], None] | None = None,
    ) -> tuple[jnp.ndarray, jnp.ndarray, float]:
        """J^T J, J^T r and sum(r^2) at ``params`` over ``chunk_size`` slices.

        Slices are not padded (the last may be shorter), so the model sees only
        supplied rows.

        Parameters
        ----------
        params : array_like
            Parameters in normalized space.
        x_data, y_data : array_like
            Full dataset.
        on_chunk : callable, optional
            Called as ``on_chunk(chunk_idx)`` after each chunk.

        Returns
        -------
        JTJ : array_like
            Accumulated J^T J.
        JTr : array_like
            Accumulated J^T r.
        residual_sum_sq : float
            Sum of squared residuals.
        """
        chunk_size = self.config.chunk_size
        JTJ = jnp.zeros((len(params), len(params)))
        JTr = jnp.zeros(len(params))
        residual_sum_sq = 0.0
        for chunk_idx, i in enumerate(range(0, len(x_data), chunk_size)):
            JTJ, JTr, chunk_cost = self._accumulate_jtj_jtr(
                x_data[i : i + chunk_size],
                y_data[i : i + chunk_size],
                params,
                JTJ,
                JTr,
            )
            residual_sum_sq += chunk_cost
            if on_chunk is not None:
                on_chunk(chunk_idx)
        return JTJ, JTr, residual_sum_sq

    def _accumulate_jtj_jtr(
        self,
        x_chunk: jnp.ndarray,
        y_chunk: jnp.ndarray,
        params: jnp.ndarray,
        JTJ_prev: jnp.ndarray,
        JTr_prev: jnp.ndarray,
        valid_size: int | None = None,
    ) -> tuple[jnp.ndarray, jnp.ndarray, float]:
        """Accumulate J^T J and J^T r for a data chunk.

        Parameters
        ----------
        x_chunk : array_like
            Independent variable chunk.
        y_chunk : array_like
            Dependent variable chunk.
        params : array_like
            Current parameters in normalized space.
        JTJ_prev : array_like
            Previous accumulated J^T J.
        JTr_prev : array_like
            Previous accumulated J^T r.
        valid_size : int, optional
            Number of valid leading points of a padded chunk. If None, all
            points are valid (the phase itself never pads).

        Returns
        -------
        JTJ_new : array_like
            Updated J^T J accumulation.
        JTr_new : array_like
            Updated J^T r accumulation.
        chunk_cost : float
            Sum of squared residuals for this chunk.
        """
        JTJ_new, JTr_new, chunk_cost = cached_kernel(self).add_chunk(
            params, x_chunk, y_chunk, JTJ_prev, JTr_prev, valid_size
        )

        # Store accumulators for checkpointing
        self.phase2_JTJ_accumulator = JTJ_new
        self.phase2_JTr_accumulator = JTr_new

        return JTJ_new, JTr_new, chunk_cost

    def _compute_jacobian_chunk(
        self,
        x_chunk: jnp.ndarray,
        params: jnp.ndarray,
    ) -> jnp.ndarray:
        """Compute exact Jacobian for a data chunk.

        Parameters
        ----------
        x_chunk : array_like
            Independent variable chunk.
        params : array_like
            Parameters in normalized space.

        Returns
        -------
        J_chunk : array_like
            Jacobian matrix of shape (n_points, n_params).
        """
        if self._jacobian_fn_compiled is not None:
            return self._jacobian_fn_compiled(params, x_chunk)

        # the chunk model the residuals use, so batch-dependent models stay exact
        return jax.jacfwd(
            lambda p: jnp.reshape(
                model_output(self.normalized_model(x_chunk, *p)), (-1,)
            )
        )(params)

    def _solve_gauss_newton_step(
        self,
        JTJ: jnp.ndarray,
        JTr: jnp.ndarray,
        trust_radius: float,
        regularization: float | None = None,
    ) -> tuple[jnp.ndarray, float]:
        """Solve Gauss-Newton step using SVD.

        Parameters
        ----------
        JTJ : array_like
            Accumulated J^T J matrix.
        JTr : array_like
            Accumulated J^T r vector.
        trust_radius : float
            Trust region radius.
        regularization : float, optional
            Tikhonov term on the Jacobi-scaled J^T J; defaults to
            ``config.regularization_factor``.

        Returns
        -------
        step : array_like
            Gauss-Newton step.
        predicted_reduction : float
            Predicted reduction in cost function.
        """
        # One solver for both engines: Jacobi-scaled J^T J, the n*eps rank cutoff,
        # the configured ``regularization_factor`` and the trust-region solve.
        from nlsq.streaming.adaptive_hybrid import AdaptiveHybridStreamingOptimizer

        step, predicted = AdaptiveHybridStreamingOptimizer._solve_gauss_newton_step(
            self,  # type: ignore[arg-type]  # only ``self.config`` is read
            JTJ,
            JTr,
            trust_radius,
            regularization,
        )
        return step, float(predicted)

    def _compute_cost(
        self,
        params: jnp.ndarray,
        x_data: jnp.ndarray,
        y_data: jnp.ndarray,
    ) -> float:
        """Compute total cost (sum of squared residuals).

        Parameters
        ----------
        params : array_like
            Parameters in normalized space.
        x_data : array_like
            Full x data.
        y_data : array_like
            Full y data.

        Returns
        -------
        total_cost : float
            Total sum of squared residuals.
        """
        chunk_size = self.config.chunk_size
        n_points = len(x_data)
        total_cost = 0.0

        for i in range(0, n_points, chunk_size):
            x_chunk = x_data[i : i + chunk_size]
            y_chunk = y_data[i : i + chunk_size]

            if self._cost_fn_compiled is not None:
                chunk_cost = self._cost_fn_compiled(params, x_chunk, y_chunk)
            else:
                predictions = model_output(self.normalized_model(x_chunk, *params))
                residuals = y_chunk - predictions
                chunk_cost = float(jnp.sum(residuals**2))

            total_cost += chunk_cost

        # Add group variance regularization if enabled
        if (
            self.config.enable_group_variance_regularization
            and self.config.group_variance_indices
        ):
            var_lambda = self.config.group_variance_lambda
            physical = self.normalized_model.normalizer.denormalize(params)
            for start, end in self.config.group_variance_indices:
                group_var = jnp.var(physical[start:end])
                total_cost += var_lambda * float(group_var) * n_points

        return total_cost


__all__ = ["GNResult", "GaussNewtonPhase"]
