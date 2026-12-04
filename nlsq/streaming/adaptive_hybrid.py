"""Adaptive Hybrid Streaming Optimizer with Parameter Normalization.

This module implements a four-phase hybrid optimizer that solves three fundamental
issues in streaming optimization:

1. Weak gradient signals from parameter scale imbalance (via normalization)
2. Slow convergence near optimum (via Gauss-Newton)
3. Crude covariance estimation (via exact J^T J accumulation)

The optimizer operates in four phases:
- **Phase 0**: Parameter normalization setup
- **Phase 1**: L-BFGS warmup with adaptive switching
- **Phase 2**: Streaming Gauss-Newton with exact J^T J accumulation
- **Phase 3**: Denormalization and covariance transform

This implementation focuses on Phase 0 setup logic and phase tracking infrastructure.
"""

# mypy: disable-error-code="assignment,misc,return-value,valid-type,union-attr,operator,import-untyped,attr-defined,arg-type"
# Note: mypy errors are mostly assignment/return-value/union-attr issues from
# complex streaming state management. These require deeper refactoring.

from __future__ import annotations

import inspect
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax  # type: ignore[import-not-found]

from nlsq.callbacks import StopOptimization, call_user_callback
from nlsq.config import (
    model_output,
    read_host,
    require_x64,
    x64_restored,
)
from nlsq.core._option_checks import coerce_absolute_sigma
from nlsq.core.covariance import pcov_from_normal, warn_not_estimated
from nlsq.global_optimization.config import GlobalOptimizationConfig
from nlsq.global_optimization.sampling import (
    get_sampler,
)
from nlsq.global_optimization.tournament import TournamentSelector
from nlsq.precision.parameter_normalizer import (
    NormalizedModelWrapper,
    ParameterNormalizer,
)
from nlsq.stability.guard import NumericalStabilityGuard
from nlsq.streaming.hybrid_config import HybridStreamingConfig
from nlsq.streaming.normal_equations import NormalEquations, cached_kernel
from nlsq.streaming.phases.gauss_newton import (
    clip_to_radius,
    project_gradient,
    reject_complex,
    scaled_norm,
)
from nlsq.streaming.phases.warmup import (
    _chunked_loss,
    _clip_update_norm,
    _create_lbfgs_optimizer,
    _safe_norm,
    _validate_group_labels,
    build_warmup_loss,
    coerce_residual_weights,
    lbfgs_step_fns,
)
from nlsq.streaming.telemetry import (
    DefenseLayerTelemetry,
    get_defense_telemetry,
    reset_defense_telemetry,
)
from nlsq.streaming.validators import validate_group_variance_bounds
from nlsq.utils.bounds_sampling import sample_in_bounds
from nlsq.utils.logging import get_logger

# Lazy import cache for CheckpointManager to avoid circular imports
# Import happens at first checkpoint operation
_lazy_imports: dict = {}

# Module-level logger for warmup defense diagnostics
_logger = get_logger("adaptive_hybrid_streaming")


def _is_transient_gn_error(exc: BaseException) -> bool:
    """True for numerical failures a smaller trust radius can plausibly cure."""
    return isinstance(exc, ArithmeticError | np.linalg.LinAlgError) or (
        type(exc).__name__ in ("XlaRuntimeError", "JaxRuntimeError")
    )


# Same text as least_squares.TERMINATION_MESSAGES[-2] (TRF's callback stop).
# A cost-change/step stop only counts as convergence when the relative gradient
# (see _relative_gradient) is below this: ~1e-9 at an optimum, ~1e-5 in a flat valley.
_GN_RELGRAD_SUCCESS = 1e-6
CALLBACK_STOP_MESSAGE = "Stopped by `callback` (raised `StopOptimization`/`StopIteration` or returned True)."
# convergence_reason -> scipy-style status (1 gtol, 2 ftol, 0 max iterations,
# -2 callback stop); success is status != 0 with no phase failure.
_REASON_STATUS = {
    "Gradient norm below tolerance": 1,
    "Cost change below tolerance": 2,
    "Maximum iterations reached": 0,
    CALLBACK_STOP_MESSAGE: -2,
}

# Re-export telemetry classes for backwards compatibility
__all__ = [
    "AdaptiveHybridStreamingOptimizer",
    "DefenseLayerTelemetry",
    "get_defense_telemetry",
    "reset_defense_telemetry",
]


def _reject_legacy_callback(callback: Callable | None) -> None:
    """Raise one clear ``TypeError`` for a callback that cannot take the contract.

    ``call_user_callback`` would otherwise fail on every invocation (swallowed and
    logged), e.g. for the old ``callback(params, loss, iteration)`` form.
    Uninspectable callables and ``*args``/``**kwargs`` signatures are accepted.
    """
    if callback is None:
        return
    try:
        sig = inspect.signature(callback, follow_wrapped=False)
    except (TypeError, ValueError):
        return
    try:
        sig.bind(0, 0.0, None, None)
        return
    except TypeError:
        pass
    try:
        sig.bind(iteration=0, cost=0.0, params=None, info=None)
        return
    except TypeError:
        pass
    raise TypeError(
        "fit() callback must accept (iteration, cost, params, info), got "
        f"signature {sig}; the legacy callback(params, loss, iteration) form is "
        "no longer supported."
    )


class AdaptiveHybridStreamingOptimizer:
    """Adaptive hybrid streaming optimizer with four-phase optimization.

    This optimizer combines parameter normalization, L-BFGS warmup, streaming
    Gauss-Newton, and exact covariance computation to provide:

    - Fast convergence for parameters with different scales
    - Accurate uncertainty estimates on large datasets
    - Memory-efficient streaming for unlimited dataset sizes
    - Production-ready fault tolerance

    The optimization proceeds through four phases:

    - **Phase 0**: Setup parameter normalization and bounds transformation
    - **Phase 1**: L-BFGS warmup with adaptive switching to Phase 2
    - **Phase 2**: Streaming Gauss-Newton with exact J^T J accumulation
    - **Phase 3**: Denormalize parameters and transform covariance matrix

    The model must be pointwise: output ``i`` depends only on ``x[i]`` and the
    parameters. The solver evaluates it on pieces of at most ``chunk_size`` rows,
    while ``CurveFitResult.predictions``, ``residuals`` and the statistics derived
    from them evaluate it on all rows at once, so a batch-dependent model (e.g.
    one that centres ``x`` by its mean) gets inconsistent results.

    Parameters
    ----------
    config : HybridStreamingConfig, optional
        Configuration for all phases of optimization. If None, uses default
        configuration. See HybridStreamingConfig for details.

    Attributes
    ----------
    config : HybridStreamingConfig
        Configuration object controlling all phases
    current_phase : int
        Current optimization phase (0, 1, 2, or 3)
    phase_history : list
        History of phase transitions with timing information
    phase_start_time : float or None
        Start time of current phase (seconds since epoch)
    normalized_params : jax.Array or None
        Current parameters in normalized space
    normalizer : ParameterNormalizer or None
        Parameter normalizer instance (created in Phase 0)
    normalized_model : NormalizedModelWrapper or None
        Wrapped model function operating in normalized space
    normalized_bounds : tuple of jax.Array or None
        Bounds transformed to normalized space
    normalization_jacobian : jax.Array or None
        Denormalization Jacobian for covariance transform

    Examples
    --------
    Basic usage with default configuration:

    >>> from nlsq import AdaptiveHybridStreamingOptimizer, HybridStreamingConfig
    >>> import jax.numpy as jnp
    >>> config = HybridStreamingConfig()
    >>> optimizer = AdaptiveHybridStreamingOptimizer(config)

    With bounds-based normalization:

    >>> config = HybridStreamingConfig(
    ...     normalize=True,
    ...     normalization_strategy='bounds'
    ... )
    >>> optimizer = AdaptiveHybridStreamingOptimizer(config)

    With custom warmup settings:

    >>> config = HybridStreamingConfig(
    ...     warmup_iterations=300,
    ...     lbfgs_initial_step_size=0.5,
    ...     gauss_newton_tol=1e-10
    ... )
    >>> optimizer = AdaptiveHybridStreamingOptimizer(config)

    See Also
    --------
    HybridStreamingConfig : Configuration for all phases
    ParameterNormalizer : Parameter normalization implementation
    curve_fit : High-level interface with method='hybrid_streaming'

    Notes
    -----
    Based on Adaptive Hybrid Streaming Optimizer specification:
    ``agent-os/specs/2025-12-18-adaptive-hybrid-streaming-optimizer/spec.md``
    """

    def __init__(self, config: HybridStreamingConfig | None = None):
        """Initialize adaptive hybrid streaming optimizer.

        Parameters
        ----------
        config : HybridStreamingConfig, optional
            Configuration for all phases. If None, uses default configuration.
        """
        # Store configuration
        self.config = config if config is not None else HybridStreamingConfig()

        # Phase tracking infrastructure
        self.current_phase: int = 0
        self.phase_history: deque[dict[str, Any]] = deque(maxlen=100)
        self.phase_start_time: float | None = None
        self.normalized_params: jnp.ndarray | None = None

        # Phase 0: Normalization components (created during setup)
        self.normalizer: ParameterNormalizer | None = None
        self.normalized_model: NormalizedModelWrapper | None = None
        self.normalized_bounds: tuple[jnp.ndarray, jnp.ndarray] | None = None
        self._lbfgs_jit: tuple[Any, ...] | None = None  # see _lbfgs_step
        self._pass_cache: tuple[np.ndarray, Any, Any, float] | None = None  # Phase 2
        self.normalization_jacobian: jnp.ndarray | None = None

        # Store original model and parameters (for reference)
        self.original_model: Callable | None = None
        self.original_p0: jnp.ndarray | None = None
        self.original_bounds: tuple[jnp.ndarray, jnp.ndarray] | None = None

        # Fault tolerance components
        self.stability_guard = NumericalStabilityGuard()
        self.best_params_global: jnp.ndarray | None = None
        self.best_cost_global: float = float("inf")
        self.checkpoint_counter: int = 0
        self.retry_count: int = 0

        # Phase-specific state for checkpointing
        self.phase1_optimizer_state: optax.OptState | None = None
        self.phase2_JTJ_accumulator: jnp.ndarray | None = None
        self.phase2_JTr_accumulator: jnp.ndarray | None = None

        # Checkpoint manager (lazy initialized on first use)
        self._checkpoint_manager = None

        # Multi-start optimization with tournament selection
        self.multistart_candidates: jnp.ndarray | None = None
        self.tournament_selector = None
        self.multistart_best_candidate: jnp.ndarray | None = None
        self.multistart_diagnostics: dict[str, Any] | None = None

        # 4-Layer Defense Strategy state for warmup divergence prevention
        self._warmup_initial_loss: float | None = None
        self._warmup_relative_loss: float | None = None
        self._warmup_lr_mode: str | None = None
        self._warmup_clip_count: int = 0

        # Residual weighting state for weighted least squares
        # Allows domain-specific weighting of residuals during optimization
        self._residual_weights_jax: jnp.ndarray | None = None  # Per-group weights
        # Weights set via set_residual_weights() survive the next fit()'s setup.
        self._residual_weights_override: jnp.ndarray | None = None
        # x data of the running Phase 1 warmup (residual weighting only)
        self._warmup_x_data: jnp.ndarray | None = None

        # Pre-compiled Jacobian function (set up in _setup_jacobian_fn)
        # This avoids recompilation overhead in _compute_jacobian_chunk
        self._jacobian_fn_compiled: Callable | None = None

        # (normalized_model, _jacobian_fn_compiled, NormalEquations) built by
        # cached_kernel; rebuilt when either object is reassigned
        self._normal_eq: tuple[Any, Any, NormalEquations] | None = None

        # User progress callback set by fit(); invoked every
        # config.callback_frequency iterations in Phase 1 and Phase 2.
        self._fit_callback: Callable | None = None
        # Set when the callback raises StopOptimization; both loops then exit.
        self._stop_requested = False
        # Phase 1 iterations, so Phase 2 callback iterations continue from them.
        self._callback_iter_offset = 0

        # Pre-compiled cost-only function (set up in _setup_cost_fn)
        # Used for efficient new_cost evaluation in Gauss-Newton iterations
        self._cost_fn_compiled: Callable | None = None

        # Pre-compiled scan functions (set up in _setup_scan_functions)
        # Used for efficient chunk-based cost evaluation with JAX lax.scan
        self._cost_scan_body_compiled: bool = False

        # Telemetry token of the current warmup (None: most recent warmup)
        self._warmup_token: int | None = None

    def _has_group_penalty(self) -> bool:
        """Whether the objective carries the group-variance penalty."""
        return bool(
            self.config.enable_group_variance_regularization
            and self.config.group_variance_indices
        )

    def _callback_cost(
        self,
        params: jnp.ndarray,
        x_data: jnp.ndarray,
        y_data: jnp.ndarray,
        iteration: int,
        objective_cost: float,
        *,
        is_half_ssr: bool,
    ) -> float:
        """The documented callback cost, ``0.5 * sum(r**2)``, at ``params``.

        Parameters
        ----------
        params : array_like
            Parameters in normalized space.
        x_data, y_data : array_like
            Full dataset.
        iteration : int
            Callback iteration number.
        objective_cost : float
            The optimizer's own cost on the same scale.
        is_half_ssr : bool
            True if ``objective_cost`` already is ``0.5 * sum(r**2)``.

        Returns
        -------
        float
            ``objective_cost``, or a fresh data pass when a callback is due and
            the objective is weighted or penalized.
        """
        if (
            is_half_ssr
            or self._fit_callback is None
            or iteration % max(1, self.config.callback_frequency) != 0
        ):
            return objective_cost
        return 0.5 * float(self._compute_cost_only(params, x_data, y_data))

    def _invoke_fit_callback(
        self,
        params: jnp.ndarray,
        cost: float,
        iteration: int,
        phase: int,
        gradient_norm: float,
    ) -> None:
        """Call the user progress callback, if any, at the configured frequency.

        Same contract as ``curve_fit``/TRF: ``callback(iteration, cost, params,
        info)`` via :func:`nlsq.callbacks.call_user_callback`, with ``iteration``
        1-based and monotonic across Phase 1 and Phase 2, ``cost`` = 0.5 * sum
        of squared residuals, ``params`` physical (denormalized) NumPy values,
        and ``info`` = ``{"phase", "gradient_norm"}`` (gradient in normalized
        coordinates). ``StopOptimization``/``StopIteration`` ends the fit at the
        current best point (status -2); any other callback exception is logged, not fatal.
        """
        if self._fit_callback is None:
            return
        if iteration % max(1, self.config.callback_frequency) != 0:
            return
        try:
            # Callers see physical parameters, not the optimizer's normalized ones.
            if self.normalizer is not None:
                params = self.normalizer.denormalize(params)
            stop = call_user_callback(
                self._fit_callback,
                iteration,
                float(cost),
                np.asarray(params),
                {"phase": phase, "gradient_norm": float(gradient_norm)},
            )
            if isinstance(stop, bool | np.bool_) and stop:
                # scipy convention (as TRF): a callback returning True stops
                self._stop_requested = True
        except (StopOptimization, StopIteration):
            # StopIteration parity with TRF/least_squares (status -2)
            _logger.info("Optimization stopped by callback (StopOptimization)")
            self._stop_requested = True
        except Exception as exc:
            # exc_info=True preserves the traceback pointing into the user's
            # callback -- str(exc) alone (the previous behavior) discarded
            # exactly the information needed to debug a broken callback
            # (e.g. a typo in its signature, an exception in the user's own
            # plotting code). NLSQLogger has no .exception() method, only
            # .warning(exc_info=...).
            _logger.warning(
                f"fit() callback raised at iteration {iteration}: {exc}",
                exc_info=True,
            )

    def _update_global_best(
        self,
        loss_value: float,
        params: jnp.ndarray,
        n_points: int,
    ) -> None:
        """Update self.best_cost_global/best_params_global from a Phase 1 loss.

        Converts Phase 1's MSE to an SSR-equivalent (* n_points) so it stays
        comparable with Phase 2's SSR-based cost tracking in the SAME
        best_cost_global (see _run_phase2_gauss_newton) -- without this,
        Phase 2's `new_cost < best_cost_global` could essentially never fire
        once Phase 1 has run, silently freezing best_params_global at
        wherever Phase 1 left it.

        Skipped when residual weighting is actually in effect (config
        requests it AND weights were actually set): Phase 1's weighted loss
        (sum(w*r^2)/sum(w)) is not convertible to unweighted SSR by a
        simple n_points scale, and Phase 2 never applies residual
        weighting (it's a Phase-1-only feature), so a weighted Phase 1 loss
        is not comparable to Phase 2's cost at all. Silently storing an
        incomparable number here would be worse than leaving the tracker
        alone for Phase 2 (or a prior fit's None/inf) to set.

        Gating on the raw config flag alone (instead of also checking
        whether weights were actually set) meant that when weighting was
        requested but self._residual_weights_jax was still None,
        _setup_residual_weights already fell back to plain unweighted MSE
        for the loss itself, yet this function still skipped updating
        best_params_global for the entirety of Phase 1 -- matching the
        effective-weighting check already used at the loss call site.
        """
        if (
            self.config.enable_residual_weighting
            and self._residual_weights_jax is not None
        ):
            return
        ssr_equivalent = float(loss_value) * n_points
        if ssr_equivalent < self.best_cost_global:
            self.best_cost_global = ssr_equivalent
            self.best_params_global = params

    def _zero_p0_scales(
        self, model: Callable, x_sample: jnp.ndarray | None
    ) -> jnp.ndarray | None:
        """Scales for parameters whose p0 is ~0, from Jacobian column norms at p0.

        |p0| gives no magnitude for a zero entry, and the old fallback of 1 left
        its normalized Jacobian column orders of magnitude off the others
        (e.g. an offset c=0 next to an amplitude 2e8), so the trust region could
        not move it. Each zero-p0 parameter is scaled so its normalized column
        norm equals the median normalized column norm of the nonzero-p0 ones.
        Returns None (scale 1 everywhere) when no such reference exists.
        """
        p0 = self.original_p0
        abs_p0 = jnp.abs(p0)
        zero = abs_p0 < jnp.finfo(jnp.float64).eps * 10  # as _p0_magnitude_scale
        if x_sample is None or not bool(jnp.any(zero)) or bool(jnp.all(zero)):
            return None
        try:
            jac = jax.jacfwd(lambda p: model_output(model(x_sample, *p)))(p0)
            col = jnp.linalg.norm(jnp.reshape(jac, (-1, p0.shape[0])), axis=0)
        except Exception as exc:  # heuristic only; keep the scale-1 fallback
            _logger.debug(f"zero-p0 scale probe failed: {exc}")
            return None
        ref = col * abs_p0
        ok = ~zero & jnp.isfinite(ref) & (ref > 0)
        if not bool(jnp.any(ok)):
            return None
        target = jnp.median(ref[ok])
        return jnp.where(zero & (col > 0), target / col, jnp.nan)

    def _setup_normalization(
        self,
        model: Callable,
        p0: jnp.ndarray,
        bounds: tuple[jnp.ndarray, jnp.ndarray] | None = None,
        x_sample: jnp.ndarray | None = None,
    ) -> None:
        """Setup parameter normalization (Phase 0).

        This method determines the normalization strategy based on config and
        inputs, creates the ParameterNormalizer instance, wraps the model
        function, transforms bounds to normalized space, and stores the
        normalization Jacobian for Phase 3 covariance transform.

        Parameters
        ----------
        model : Callable
            User model function with signature: ``model(x, *params) -> predictions``
        p0 : array_like
            Initial parameter guess of shape (n_params,)
        bounds : tuple of array_like, optional
            Parameter bounds as (lb, ub) where lb and ub are arrays of shape
            (n_params,). If None, no bounds are applied.
        x_sample : array_like, optional
            Representative xdata rows used to scale parameters whose p0 is 0
            (see :meth:`_zero_p0_scales`). Without it they get scale 1.

        Notes
        -----
        This method sets up the following attributes:
        - self.normalizer: ParameterNormalizer instance
        - self.normalized_model: NormalizedModelWrapper instance
        - self.normalized_bounds: Transformed bounds in normalized space
        - self.normalization_jacobian: Jacobian for covariance transform
        - self.normalized_params: Initial parameters in normalized space
        - self.original_model, self.original_p0, self.original_bounds: References

        The normalization strategy is determined as follows:
        - If config.normalize is False: Use 'none' strategy (identity)
        - Otherwise: Use config.normalization_strategy ('auto', 'bounds', 'p0', 'none')
        - 'auto' selects 'bounds' if bounds provided, else 'p0'
        """
        # Store original inputs
        self.original_model = model
        self.original_p0 = jnp.asarray(p0, dtype=jnp.float64)
        self.original_bounds = bounds

        # Determine normalization strategy
        if not self.config.normalize:
            # Normalization disabled: use identity transform
            strategy = "none"
        else:
            # Use configured strategy
            strategy = self.config.normalization_strategy

        # A hint (even all-ones) makes the normalizer treat |p0| < 10 eps as zero,
        # matching _zero_p0_scales; with no hint those entries would get a ~1e-16
        # scale and freeze. None from the probe means "no reference": unit scale.
        zero_hint = self._zero_p0_scales(model, x_sample)
        if zero_hint is None:
            zero_hint = jnp.ones_like(self.original_p0)

        # Create ParameterNormalizer
        self.normalizer = ParameterNormalizer(
            p0=self.original_p0,
            bounds=bounds,
            strategy=strategy,
            zero_p0_scales=zero_hint,
        )

        # Create NormalizedModelWrapper
        self.normalized_model = NormalizedModelWrapper(
            model_fn=model,
            normalizer=self.normalizer,
        )

        # Transform bounds to normalized space
        if bounds is not None:
            lb_normalized, ub_normalized = self.normalizer.transform_bounds()
            self.normalized_bounds = (lb_normalized, ub_normalized)
        else:
            self.normalized_bounds = None

        # Store normalization Jacobian for Phase 3 covariance transform
        self.normalization_jacobian = self.normalizer.normalization_jacobian

        # Initialize normalized parameters
        self.normalized_params = self.normalizer.normalize(self.original_p0)
        if self.normalized_bounds is not None:
            # An infeasible p0 would otherwise look better than every clipped
            # trial step and never move (curve_fit/exact_lm clip it too).
            self.normalized_params = jnp.clip(
                self.normalized_params, *self.normalized_bounds
            )

        # Generate multi-start candidates if enabled
        if self.config.enable_multistart:
            self._generate_multistart_candidates(bounds)
        # Record Phase 0 completion in history
        phase_record = {
            "phase": 0,
            "name": "normalization_setup",
            "strategy": self.normalizer.strategy,
            "timestamp": time.time(),
            "normalized_params_shape": self.normalized_params.shape,
            "has_bounds": bounds is not None,
        }
        self.phase_history.append(phase_record)

        # Pre-compile Jacobian function for Phase 2 performance
        self._setup_jacobian_fn()

        # Initialize residual weights from config if enabled
        self._setup_residual_weights()

    def _setup_residual_weights(self) -> None:
        """Initialize residual weights from config.

        This method sets up per-group weights for weighted least squares
        optimization. When enabled, residuals are weighted during loss
        computation, allowing users to assign different importance to
        different groups of data points.

        The weights are stored as JAX arrays for efficient lookup during
        loss computation.

        Notes
        -----
        Residual weighting is useful for:
        - Heteroscedastic data (varying noise levels)
        - Emphasizing certain regions of the data
        - Domain-specific weighting schemes (e.g., XPCS shear-sensitivity)

        Scope limitation: weighting is only applied in the L-BFGS warmup
        loss (``_create_warmup_loss_fn``). Phase 2 Gauss-Newton refinement
        (``_accumulate_jtj_jtr``) does not
        currently incorporate these weights, so the effective optimization
        objective is weighted during warmup and unweighted afterward.
        """
        if not self.config.enable_residual_weighting:
            return

        if self._residual_weights_override is not None:
            self._residual_weights_jax = self._residual_weights_override
            return

        if self.config.residual_weights is None:
            _logger.warning(
                "Residual weighting enabled but no weights provided. "
                "Residual weighting will be disabled.",
            )
            return

        # Convert to JAX arrays for efficient computation
        self._residual_weights_jax = jnp.asarray(
            self.config.residual_weights,
            dtype=jnp.float64,
        )

        _logger.info(
            f"Residual weighting enabled: n_weights={len(self._residual_weights_jax)}, "
            f"weight_range=[{float(self._residual_weights_jax.min()):.3f}, "
            f"{float(self._residual_weights_jax.max()):.3f}]. "
            "Note: weighting applies only during the L-BFGS warmup phase, "
            "not Phase 2 Gauss-Newton refinement -- see docstring above.",
        )

    def set_residual_weights(self, weights: np.ndarray) -> None:
        """Set residual weights for weighted least squares optimization.

        This method allows updating weights during optimization, for example
        when weights need to be recomputed based on current parameter estimates.

        Parameters
        ----------
        weights : np.ndarray
            Per-group weights of shape (n_groups,). Higher weights give more
            importance to residuals in that group. The group index for each
            data point is determined by the first column of x_data.

        Raises
        ------
        ValueError
            If the weights are not a non-empty 1-D real array of positive finite
            values, or, during Phase 1, have no entry for a group label in the
            data being fitted. The current weights are then kept.

        Notes
        -----
        A call made while Phase 1 is running (e.g. from the ``fit`` callback)
        rebuilds the warmup objective and restarts L-BFGS from the current point
        on the next iteration. As for any ``fit`` callback exception, a
        ``ValueError`` raised there and not caught by the callback is logged and
        the fit continues. Weights must be positive. The weighted MSE is computed
        as::

            wMSE = sum(w[group_idx] * residuals^2) / sum(w[group_idx])
        """
        new_weights = coerce_residual_weights(weights)
        if self._warmup_x_data is not None:
            # JAX would clamp an out-of-range label to another group's weight
            _validate_group_labels(self._warmup_x_data, new_weights)
        self._residual_weights_jax = new_weights
        self._residual_weights_override = new_weights
        if not self.config.enable_residual_weighting:
            _logger.warning(
                "set_residual_weights() has no effect while "
                "config.enable_residual_weighting is False."
            )

        _logger.debug(
            f"Updated residual weights: range=[{float(self._residual_weights_jax.min()):.3f}, "
            f"{float(self._residual_weights_jax.max()):.3f}]",
        )

    def _setup_jacobian_fn(self) -> None:
        """Pre-compile the Jacobian function for efficient Phase 2 computation.

        This method creates a JIT-compiled Jacobian function that avoids
        recompilation overhead in _compute_jacobian_chunk. The function is
        stored in self._jacobian_fn_compiled and reuses the normalized_model.

        The Jacobian is computed using reverse-mode AD (jacrev) vectorized
        over data points (vmap). Pre-compilation avoids repeated function
        tracing in Phase 2.

        Notes
        -----
        Must be called after _setup_normalization sets self.normalized_model.
        The compiled function has signature: (params, x_chunk) -> J_chunk
        where J_chunk has shape (n_points, n_params).
        """
        if self.normalized_model is None:
            raise RuntimeError(
                "_setup_jacobian_fn must be called after _setup_normalization",
            )

        # Capture normalized_model in closure at setup time
        normalized_model = self.normalized_model

        def compute_jacobian_core(
            params: jnp.ndarray,
            x_chunk: jnp.ndarray,
        ) -> jnp.ndarray:
            """Core Jacobian computation using vmap + jacrev.

            Parameters
            ----------
            params : array_like
                Parameters in normalized space of shape (n_params,)
            x_chunk : array_like
                Data chunk of shape (n_points,) or (n_points, n_features)

            Returns
            -------
            J_chunk : array_like
                Jacobian matrix of shape (n_points, n_params)
            """

            # Differentiate the chunk model that the residuals use, so a model
            # that depends on the whole batch (e.g. subtracts mean(x)) is exact.
            def chunk_model(p):
                return jnp.reshape(model_output(normalized_model(x_chunk, *p)), (-1,))

            return jax.jacfwd(chunk_model)(params)

        # JIT compile the Jacobian function
        # Note: We don't use static_argnums here since params shape is fixed
        # but values change. The function traces once per unique shape combination.
        self._jacobian_fn_compiled = jax.jit(compute_jacobian_core)

        # Optionally warm up the compiled function with a small test
        # This triggers compilation eagerly rather than on first use
        if self._effective_verbose() >= 2:
            _logger.debug("Pre-compiled Jacobian function for Phase 2")

        # Also set up the cost-only function
        self._setup_cost_fn()

    def _setup_cost_fn(self) -> None:
        """Pre-compile the cost-only function for efficient Gauss-Newton iterations.

        This method creates a JIT-compiled function that computes only the sum of
        squared residuals (cost) without computing the Jacobian. This is used in
        `_gauss_newton_iteration` to evaluate the cost at new parameters after
        taking a step.

        The cost function is significantly faster than re-computing the full
        Jacobian, avoiding redundant model evaluations
        in Phase 2.

        Notes
        -----
        Must be called after _setup_normalization sets self.normalized_model.
        The compiled function has signature:
            (params, x_data, y_data, chunk_size) -> total_cost
        """
        if self.normalized_model is None:
            raise RuntimeError(
                "_setup_cost_fn must be called after _setup_normalization",
            )

        # Capture normalized_model in closure at setup time
        normalized_model = self.normalized_model

        def compute_chunk_cost(
            params: jnp.ndarray,
            x_chunk: jnp.ndarray,
            y_chunk: jnp.ndarray,
        ) -> float:
            """Compute cost for a single chunk.

            Parameters
            ----------
            params : array_like
                Parameters in normalized space of shape (n_params,)
            x_chunk : array_like
                Data chunk of shape (n_points,) or (n_points, n_features)
            y_chunk : array_like
                Target chunk of shape (n_points,)

            Returns
            -------
            cost : float
                Sum of squared residuals for this chunk
            """
            predictions = model_output(normalized_model(x_chunk, *params))
            residuals = y_chunk - predictions
            return jnp.sum(residuals**2)

        # JIT compile the chunk cost function
        self._cost_fn_compiled = jax.jit(compute_chunk_cost)

        if self._effective_verbose() >= 2:
            _logger.debug("Pre-compiled cost function for Phase 2")

        # Also set up scan functions for chunked cost evaluation
        self._setup_scan_functions()

    def _setup_scan_functions(self) -> None:
        """Initialize scan function infrastructure for chunked cost evaluation.

        This method prepares the optimizer to use JAX lax.scan for chunk-based
        cost evaluation, eliminating Python loop overhead and enabling XLA fusion.

        The scan removes the Python loop around per-chunk cost evaluation and lets
        XLA fuse the chunks. J^T J / J^T r accumulation does not use it (it always
        runs the chunk loop through the shared normal-equations kernel).

        Notes
        -----
        The scan cost is ONE jitted function of (params, x_data, y_data), so
        repeated evaluations reuse the compiled executable. It closes over the
        normalized model only, so it must be rebuilt per setup.
        """
        if self.normalized_model is None:
            raise RuntimeError(
                "_setup_scan_functions must be called after _setup_normalization",
            )

        normalized_model = self.normalized_model

        def scan_cost(params, x_data, y_data, chunk_size):
            def chunk_ssr(x_chunk, y_chunk):
                predictions = model_output(normalized_model(x_chunk, *params))
                return jnp.sum((y_chunk - predictions) ** 2)

            def scan_body(total, start):
                x_chunk = jax.lax.dynamic_slice_in_dim(x_data, start, chunk_size)
                y_chunk = jax.lax.dynamic_slice_in_dim(y_data, start, chunk_size)
                return total + chunk_ssr(x_chunk, y_chunk), None

            # shapes are static under jit, so these branches resolve at trace time
            n_full = x_data.shape[0] // chunk_size
            n_full_rows = n_full * chunk_size
            total = jnp.array(0.0)
            if n_full:
                starts = jnp.arange(n_full) * chunk_size
                total, _ = jax.lax.scan(scan_body, total, starts)
            if n_full_rows < x_data.shape[0]:
                total += chunk_ssr(x_data[n_full_rows:], y_data[n_full_rows:])
            return total

        self._scan_cost_fn = jax.jit(scan_cost, static_argnums=(3,))
        self._cost_scan_body_compiled = True

        if self._effective_verbose() >= 2:
            _logger.debug("Scan-based cost evaluation enabled for Phase 2")

    def _use_scan_for_accumulation(self) -> bool:
        """Determine whether to use JAX scan or Python loops for the cost evaluation.

        Returns True if JAX lax.scan should be used, False for Python loops.
        (J^T J accumulation does not consult this: it is always the chunk loop.)

        The decision is based on:
        - config.loop_strategy: 'auto', 'scan', or 'loop'
        - For 'auto': GPU/TPU use scan (better XLA fusion), CPU uses loops
          (lower tracing overhead)

        Returns
        -------
        use_scan : bool
            True to use jax.lax.scan, False to use Python for loops

        Notes
        -----
        Benchmarks show:
        - CPU: Python loops are faster due to scan tracing overhead
        - GPU: Scan is faster due to kernel launch overhead in Python loops
        """
        strategy = self.config.loop_strategy

        if strategy == "scan":
            return True
        if strategy == "loop":
            return False
        # 'auto'
        # Detect backend from first device
        devices = jax.devices()
        if devices:
            platform = devices[0].platform
            # Use scan on GPU/TPU, loops on CPU
            return platform in ("gpu", "cuda", "rocm", "tpu")
        return False  # Default to loops if no devices detected

    def clear_cache(self) -> None:
        """Do nothing; kept for backward compatibility.

        The cost evaluation holds no padded copies of the data.
        """

    def _compute_cost_scan(
        self,
        params: jnp.ndarray,
        x_data: jnp.ndarray,
        y_data: jnp.ndarray,
    ) -> float:
        """Compute total cost using JAX lax.scan for efficiency.

        This is the scan-based version of cost computation, without a
        Python loop.

        Parameters
        ----------
        params : array_like
            Parameters in normalized space of shape (n_params,)
        x_data : array_like
            Full x data of shape (n_points,) or (n_points, n_features)
        y_data : array_like
            Full y data of shape (n_points,)

        Returns
        -------
        total_cost : float
            Total sum of squared residuals

        Notes
        -----
        Full chunks run under ``lax.scan``; a shorter tail is evaluated on its
        real rows only, so every model call sees the same slice as the
        normal-equation pass (batch-dependent models, any trailing x shape).
        """
        return float(self._scan_cost_fn(params, x_data, y_data, self.config.chunk_size))

    def _compute_cost_only(
        self,
        params: jnp.ndarray,
        x_data: jnp.ndarray,
        y_data: jnp.ndarray,
    ) -> float:
        """Compute total cost (sum of squared residuals) without Jacobian.

        This method efficiently computes only the cost at the given parameters,
        without computing the Jacobian. Used in Gauss-Newton iterations to
        evaluate the cost at new parameters after taking a step.

        Parameters
        ----------
        params : array_like
            Parameters in normalized space of shape (n_params,)
        x_data : array_like
            Full x data of shape (n_points,) or (n_points, n_features)
        y_data : array_like
            Full y data of shape (n_points,)

        Returns
        -------
        total_cost : float
            Total sum of squared residuals

        Performance
        -----------
        Dispatches between JAX scan (GPU/TPU) and Python loops (CPU) based on
        config.loop_strategy for optimal performance on each backend.
        """
        # Dispatch based on backend: scan for GPU/TPU, loops for CPU
        if self._use_scan_for_accumulation():
            # Use JAX scan for GPU/TPU (better XLA fusion, reduced kernel launches)
            return self._compute_cost_scan(params, x_data, y_data)

        # Use Python loops for CPU (lower tracing overhead)
        chunk_size = self.config.chunk_size
        n_points = len(x_data)
        total_cost = 0.0

        for i in range(0, n_points, chunk_size):
            x_chunk = x_data[i : i + chunk_size]
            y_chunk = y_data[i : i + chunk_size]

            # Use pre-compiled cost function if available
            if self._cost_fn_compiled is not None:
                chunk_cost = self._cost_fn_compiled(params, x_chunk, y_chunk)
            else:
                # Fallback to inline computation
                predictions = model_output(self.normalized_model(x_chunk, *params))
                residuals = y_chunk - predictions
                chunk_cost = float(jnp.sum(residuals**2))

            total_cost += chunk_cost

        return total_cost

    def _compute_cost_with_variance_regularization(
        self,
        params: jnp.ndarray,
        x_data: jnp.ndarray,
        y_data: jnp.ndarray,
    ) -> float:
        """Compute total cost including group variance regularization.

        This is a convenience method that computes the SSR cost plus any
        group variance regularization penalty.

        Parameters
        ----------
        params : array_like
            Parameters in normalized space of shape (n_params,)
        x_data : array_like
            Full x data of shape (n_points,) or (n_points, n_features)
        y_data : array_like
            Full y data of shape (n_points,)

        Returns
        -------
        total_cost : float
            Total cost including MSE and variance regularization
        """
        # Base SSR cost (sum of squared residuals)
        total_cost = self._compute_cost_only(params, x_data, y_data)

        # Add group variance regularization if enabled
        if (
            self.config.enable_group_variance_regularization
            and self.config.group_variance_indices
        ):
            n_points = len(x_data)
            var_lambda = self.config.group_variance_lambda
            physical = self.normalizer.denormalize(params)
            for start, end in self.config.group_variance_indices:
                group_var = jnp.var(physical[start:end])
                total_cost += (
                    var_lambda
                    * float(jnp.where(jnp.isfinite(group_var), group_var, 0.0))
                    * n_points
                )

        return total_cost

    def _generate_multistart_candidates(
        self,
        bounds: tuple[jnp.ndarray, jnp.ndarray] | None = None,
    ) -> None:
        """Generate multi-start candidates using LHS or other sampling methods.

        Parameters
        ----------
        bounds : tuple of array_like, optional
            Parameter bounds as (lb, ub).

        Notes
        -----
        Generates n_starts candidates using the configured sampler (LHS, Sobol, Halton).
        If center_on_p0 is True, centers samples around the initial guess p0.
        Stores candidates in self.multistart_candidates.
        """
        import jax
        import numpy as np

        n_params = len(self.original_p0)
        n_starts = self.config.n_starts

        # Get sampler function
        sampler = get_sampler(self.config.multistart_sampler)

        # Generate samples in [0, 1] hypercube
        rng_key = jax.random.PRNGKey(42)  # Fixed seed for reproducibility
        samples = (
            sampler(n_starts, n_params, rng_key=rng_key)
            if self.config.multistart_sampler == "lhs"
            else sampler(n_starts, n_params)
        )
        samples = np.asarray(samples)

        # Scale samples to bounds or around p0. One-sided/unbounded dims have an
        # infinite span, so they sample p0 +/- halfwidth (clipped to bounds)
        # instead of lb + u * inf (which produced NaN/inf candidates).
        p0 = np.asarray(self.original_p0, dtype=np.float64)
        scale_factor = self.config.scale_factor
        halfwidth = (np.abs(p0) + 0.1) * scale_factor

        if bounds is not None:
            lb = np.asarray(bounds[0], dtype=np.float64)
            ub = np.asarray(bounds[1], dtype=np.float64)
            if self.config.center_on_p0:
                # Same window as sampling.center_samples_around_p0: clamp p0 into
                # the box, keep the window width and shift it inward (clipping
                # each end would shrink it at a bound). A dimension is boxed when
                # both endpoints are finite (``ub - lb`` can overflow for a wide
                # finite box), and its arithmetic runs at half scale (an exact
                # power-of-two) so nothing overflows. Open dimensions fall back to
                # clipping p0 +/- halfwidth.
                with np.errstate(invalid="ignore", over="ignore"):
                    finite = np.isfinite(lb) & np.isfinite(ub)
                    pc = np.clip(p0, lb, ub)
                    lbh, ubh = 0.5 * lb, 0.5 * ub
                    span_h = np.where(finite, ubh - lbh, 0.0)
                    width_h = np.minimum(scale_factor * span_h, span_h)
                    shifted_h = np.clip(0.5 * pc - width_h / 2, lbh, ubh - width_h)
                    range_half = np.where(finite, span_h * scale_factor, halfwidth)
                    lb, ub = (
                        np.where(
                            finite,
                            2.0 * shifted_h,
                            np.maximum(lb, pc - range_half),
                        ),
                        np.where(
                            finite,
                            2.0 * (shifted_h + width_h),
                            np.minimum(ub, pc + range_half),
                        ),
                    )
                halfwidth = range_half
            candidates = sample_in_bounds(samples, lb, ub, p0, halfwidth)
        else:
            # No bounds: scale around p0 with heuristic range
            candidates = p0 + (samples - 0.5) * 2 * halfwidth

        self.multistart_candidates = jnp.asarray(candidates)

    def _run_tournament_selection(
        self,
        data_source: tuple[jnp.ndarray, jnp.ndarray],
        model: Callable,
    ) -> jnp.ndarray:
        """Run tournament selection to find the best starting candidate.

        Parameters
        ----------
        data_source : tuple
            Data as (x_data, y_data); multi-dimensional ``x_data`` is points-first
            ``(M, k)`` and is batched along axis 0, as everywhere in this engine.
        model : Callable
            Model function.

        Returns
        -------
        best_params : array_like
            Best starting parameters in normalized space.

        Notes
        -----
        Batches are ``(x, y)`` and candidates are ranked on the unweighted loss:
        ``fit()`` rejects ``sigma`` with ``NotImplementedError`` (the
        ``curve_fit(method="hybrid_streaming")`` wrapper rejects ``data_mask`` the
        same way) before this runs, so there is no weighting to pass. If sigma support is added
        to the engine, yield ``(x, y, sigma)`` batches here (1-D sigma only; a
        covariance-matrix sigma would need whitening first).
        """
        import numpy as np

        # Create GlobalOptimizationConfig from HybridStreamingConfig
        global_config = GlobalOptimizationConfig(
            n_starts=self.config.n_starts,
            elimination_rounds=self.config.elimination_rounds,
            elimination_fraction=self.config.elimination_fraction,
            batches_per_round=self.config.batches_per_round,
        )

        # Convert candidates to normalized space
        normalized_candidates = np.array(
            [
                np.asarray(self.normalizer.normalize(jnp.asarray(c)))
                for c in self.multistart_candidates
            ],
        )

        # Never let a non-finite candidate into the tournament.
        finite_mask = np.all(np.isfinite(normalized_candidates), axis=1)
        if not finite_mask.all():
            import warnings

            warnings.warn(
                f"Dropping {int((~finite_mask).sum())} non-finite multistart "
                "candidate(s) before tournament selection.",
            )
            normalized_candidates = normalized_candidates[finite_mask]
            if len(normalized_candidates) == 0:
                self.multistart_diagnostics = {
                    "error": "no finite candidates",
                    "fallback": True,
                }
                return self.normalized_params

        # Create tournament selector
        self.tournament_selector = TournamentSelector(
            candidates=normalized_candidates,
            config=global_config,
        )

        # Create data batch generator
        x_data, y_data = data_source
        x_data = np.asarray(x_data)
        y_data = np.asarray(y_data)

        chunk_size = self.config.chunk_size
        n_points = len(x_data)

        shuffle_rng = np.random.default_rng(42)  # local: don't touch global RNG

        def data_batch_generator():
            # Shuffle indices for each epoch
            indices = np.arange(n_points)
            shuffle_rng.shuffle(indices)

            # Yield chunks
            for i in range(0, n_points, chunk_size):
                batch_idx = indices[i : i + chunk_size]
                yield x_data[batch_idx], y_data[batch_idx]

            # Repeat if needed for more rounds
            for _ in range(
                self.config.elimination_rounds * self.config.batches_per_round,
            ):
                shuffle_rng.shuffle(indices)
                for i in range(0, n_points, chunk_size):
                    batch_idx = indices[i : i + chunk_size]
                    yield x_data[batch_idx], y_data[batch_idx]

        # Run tournament with normalized model
        try:
            best_candidates = self.tournament_selector.run_tournament(
                data_batch_iterator=data_batch_generator(),
                model=self.normalized_model,
                top_m=1,
            )

            # Store diagnostics
            self.multistart_diagnostics = self.tournament_selector.get_diagnostics()

            # Return best candidate
            best_normalized = best_candidates[0]
            if not np.all(np.isfinite(np.asarray(best_normalized))):
                raise ValueError("tournament selected a non-finite candidate")
            self.multistart_best_candidate = best_normalized

            return jnp.asarray(best_normalized)

        except Exception as e:
            # Fallback: use original p0
            import warnings

            warnings.warn(
                f"Tournament selection failed: {e}. Using p0 as starting point.",
            )
            self.multistart_diagnostics = {"error": str(e), "fallback": True}
            return self.normalized_params

    def _create_lbfgs_optimizer(
        self,
        params: jnp.ndarray,
        initial_step_size: float | None = None,
    ) -> tuple[optax.GradientTransformationExtraArgs, optax.OptState]:
        """Create L-BFGS optimizer with optax for Phase 1 warmup.

        L-BFGS uses approximate Hessian information to move into the basin of
        attraction.

        Parameters
        ----------
        params : array_like
            Initial parameters in normalized space
        initial_step_size : float, optional
            Override initial step size for L-BFGS line search.
            If None, uses config.lbfgs_initial_step_size.

        Returns
        -------
        optimizer : optax.GradientTransformationExtraArgs
            L-BFGS optimizer instance with line search
        opt_state : optax.OptState
            Initial optimizer state

        Notes
        -----
        Uses optax.lbfgs with backtracking line search for step acceptance.
        The history size is configured via config.lbfgs_history_size (default 10).

        Cold start scaffolding: During the first m iterations (where m is the
        history size), the Hessian approximation is poor (starts as identity).
        The initial_step_size parameter controls how conservative the first
        steps are before the history buffer fills.

        Examples
        --------
        Basic L-BFGS with default settings:
        >>> optimizer, state = self._create_lbfgs_optimizer(params)

        L-BFGS with small initial step (exploration mode):
        >>> optimizer, state = self._create_lbfgs_optimizer(params, initial_step_size=0.1)

        L-BFGS with large initial step (refinement mode):
        >>> optimizer, state = self._create_lbfgs_optimizer(params, initial_step_size=1.0)
        """
        # Determine initial step size (learning rate) for line search
        step_size = (
            initial_step_size
            if initial_step_size is not None
            else self.config.lbfgs_initial_step_size
        )
        return _create_lbfgs_optimizer(self.config, params, step_size)

    def _lbfgs_step(
        self,
        params: jnp.ndarray,
        opt_state: optax.OptState,
        optimizer: optax.GradientTransformationExtraArgs,
        loss_fn: Callable,
        x_batch: jnp.ndarray,
        y_batch: jnp.ndarray,
        iteration: int,
    ) -> tuple[jnp.ndarray, float, float, optax.OptState, bool]:
        """Perform single L-BFGS optimization step with cold start scaffolding.

        Parameters
        ----------
        params : array_like
            Current parameters in normalized space
        opt_state : optax.OptState
            Current optimizer state
        optimizer : optax.GradientTransformationExtraArgs
            L-BFGS optimizer instance
        loss_fn : Callable
            Loss function
        x_batch : array_like
            Independent variable batch
        y_batch : array_like
            Dependent variable batch
        iteration : int
            Current iteration number (for cold start detection)

        Returns
        -------
        new_params : array_like
            Updated parameters in normalized space
        loss : float
            Loss value before update
        grad_norm : float
            L2 norm of gradient
        new_opt_state : optax.OptState
            Updated optimizer state
        line_search_failed : bool
            True if line search failed to find acceptable step

        Notes
        -----
        Uses jax.value_and_grad for efficient loss and gradient computation.
        Includes NaN/Inf validation if enabled in config.

        Cold start scaffolding: During the first m iterations (history_size),
        the step is scaled by lbfgs_initial_step_size to prevent overshooting
        when the Hessian approximation is poor.
        """
        # Denominator of the per-step telemetry rates (clip, line-search failure).
        step_generation = get_defense_telemetry().record_lbfgs_iteration()

        # Validate input parameters
        self._validate_numerics(params, context="at L-BFGS step input")

        # One jitted value/grad and optimizer update per (loss_fn, optimizer): the
        # eager optax L-BFGS update retraces its line search on every call.
        cached = self._lbfgs_jit
        if cached is None or cached[0] is not loss_fn or cached[1] is not optimizer:
            # The model never sees more than config.chunk_size rows at once
            # (value, gradient and line-search evaluations alike); shared with
            # WarmupPhase.
            _value_and_grad, _update = lbfgs_step_fns(
                loss_fn, optimizer, self.config.chunk_size
            )
            cached = self._lbfgs_jit = (
                loss_fn,
                optimizer,
                _value_and_grad,
                _update,
            )
        _value_and_grad, _update = cached[2], cached[3]

        # Compute loss and gradient
        full = _value_and_grad.decide(params, x_batch)  # once per step
        loss_value, grads = _value_and_grad(params, x_batch, y_batch, full=full)

        # Validate loss and gradients
        if not self._validate_numerics(
            params,
            loss=float(loss_value),
            gradients=grads,
            context="in L-BFGS step",
        ):
            # Handle numerical issues
            if (
                hasattr(self.config, "enable_fault_tolerance")
                and self.config.enable_fault_tolerance
            ):
                # Return current params unchanged (fallback)
                return params, float("inf"), float("inf"), opt_state, True
            raise ValueError("Numerical issues detected in L-BFGS step")

        # Compute gradient norm
        grad_norm = _safe_norm(grads)

        # Apply optimizer updates (L-BFGS with line search)
        try:
            updates, new_opt_state = _update(
                grads, opt_state, params, loss_value, x_batch, y_batch, full=full
            )
            line_search_failed = False
        except Exception as e:
            # Line search can fail in some cases
            if self._effective_verbose() >= 2:
                _logger.warning(f"L-BFGS line search failed: {e}")
            # Fall back to gradient descent step
            updates = -self.config.lbfgs_initial_step_size * grads
            new_opt_state = opt_state
            line_search_failed = True

            # Record line search failure in telemetry
            telemetry = get_defense_telemetry()
            telemetry.record_lbfgs_line_search_failure(
                iteration, str(e), warmup=self._warmup_token
            )

        # Layer 4: Trust Region Constraint - clip update magnitude (JIT-compatible)
        if self.config.enable_step_clipping:
            # Track original norm for telemetry before clipping
            original_update_norm = float(_safe_norm(updates))
            max_norm = self.config.max_warmup_step_size

            updates = self._clip_update_norm(updates, max_norm)

            # Record Layer 4 telemetry if clipping occurred
            if original_update_norm > max_norm:
                telemetry = get_defense_telemetry()
                telemetry.record_layer4_clip(
                    original_norm=original_update_norm,
                    max_norm=max_norm,
                    generation=step_generation,
                )

        new_params = optax.apply_updates(params, updates)

        # Clip to bounds if available. Phase 2's Gauss-Newton step already
        # does this (see _gauss_newton_iteration); L-BFGS was missing it,
        # letting unconstrained descent drift outside the user's bounds in
        # normalized space -- exposed once best-parameter tracking above was
        # fixed to correctly pair loss with the point it was measured at.
        if self.normalized_bounds is not None:
            lb, ub = self.normalized_bounds
            new_params = jnp.clip(new_params, lb, ub)

        # Validate updated parameters
        if not self._validate_numerics(new_params, context="after L-BFGS update"):
            # Fallback: keep old parameters
            if (
                hasattr(self.config, "enable_fault_tolerance")
                and self.config.enable_fault_tolerance
            ):
                return params, float(loss_value), float(grad_norm), opt_state, True
            raise ValueError("NaN/Inf in parameters after L-BFGS update")

        # Track best parameters globally. loss_value was computed at the INPUT
        # params (see jax.value_and_grad(loss_fn)(params, ...) above), not at
        # new_params -- pairing it with new_params here mislabeled the just-
        # taken (possibly divergent) step with the previous step's loss.
        # See _update_global_best for the MSE->SSR unit conversion this needs.
        self._update_global_best(float(loss_value), params, len(x_batch))

        # Store optimizer state for checkpointing
        self.phase1_optimizer_state = new_opt_state

        # Record history buffer fill event (once when history is fully populated)
        if iteration == self.config.lbfgs_history_size:
            telemetry = get_defense_telemetry()
            telemetry.record_lbfgs_history_fill(iteration)

        return (
            new_params,
            float(loss_value),
            float(grad_norm),
            new_opt_state,
            line_search_failed,
        )

    def _create_warmup_loss_fn(self) -> Callable:
        """Create loss function for warmup phase.

        Returns
        -------
        loss_fn : Callable
            Loss function with signature: loss_fn(params, x_batch, y_batch) -> scalar_loss
            Operates in normalized parameter space and returns mean squared residuals.

        Notes
        -----
        The loss function is JIT-compiled for performance.

        When `enable_group_variance_regularization=True`, the loss becomes:
            L = MSE + group_variance_lambda * sum(Var(group_i))
        where each group_i is defined by `group_variance_indices`.
        This prevents per-angle parameters from absorbing angle-dependent physical signals.

        When `enable_residual_weighting=True`, the MSE becomes weighted MSE:
            wMSE = sum(w[group_idx] * residuals^2) / sum(w[group_idx])
        where w[group_idx] are per-group weights. The group index is determined
        by the first column of x_data.
        """
        # Physical parameters for the variance penalty: params * scale + offset
        norm_scales = self.normalizer.scales
        norm_offsets = self.normalizer.offsets
        cfg = self.config

        # The weights are captured at build time; if they are updated via
        # set_residual_weights, call _create_warmup_loss_fn again.
        return build_warmup_loss(
            self.normalized_model,
            denormalize=lambda p: p * norm_scales + norm_offsets,
            var_reg_enabled=cfg.enable_group_variance_regularization,
            var_lambda=cfg.group_variance_lambda,
            var_indices=cfg.group_variance_indices,
            weights=(
                self._residual_weights_jax if cfg.enable_residual_weighting else None
            ),
        )

    @staticmethod
    def _clip_update_norm(updates: jnp.ndarray, max_norm: float) -> jnp.ndarray:
        """Clip parameter update vector to maximum L2 norm (JIT-compatible).

        This is Layer 4 of the 4-layer defense strategy for warmup divergence
        prevention. It limits the magnitude of warmup updates to prevent
        large steps that could destabilize optimization when near an optimum.

        Parameters
        ----------
        updates : array_like
            Parameter updates from optimizer
        max_norm : float
            Maximum allowed L2 norm for the update vector

        Returns
        -------
        clipped_updates : array_like
            Updates with L2 norm <= max_norm. If original norm <= max_norm,
            returns updates unchanged. Otherwise scales updates to have
            exactly max_norm.

        Notes
        -----
        Uses jnp.minimum for JIT compatibility - no Python conditionals.
        Small epsilon (1e-10) added to denominator to prevent division by zero.
        """
        return _clip_update_norm(updates, max_norm)

    def _check_phase1_switch_criteria(
        self,
        iteration: int,
        current_loss: float,
        prev_loss: float,
        grad_norm: float,
    ) -> tuple[bool, str]:
        """Check if Phase 1 should switch to Phase 2.

        Parameters
        ----------
        iteration : int
            Current iteration number
        current_loss : float
            Current loss value
        prev_loss : float
            Previous loss value
        grad_norm : float
            Current gradient norm

        Returns
        -------
        should_switch : bool
            Whether to switch to Phase 2
        reason : str
            Reason for switching (or empty if not switching)

        Notes
        -----
        Checks criteria specified in config.active_switching_criteria:
        - 'plateau': Loss plateau detection
        - 'gradient': Gradient norm below threshold
        - 'max_iter': Maximum iterations reached
        """
        active_criteria = self.config.active_switching_criteria

        # Check max iterations criterion. Unreachable via the normal Phase 1
        # driver loop (`for iteration in range(config.max_warmup_iterations)`
        # never yields iteration == max_warmup_iterations); the post-loop
        # fallback in _run_phase1_warmup covers that exit instead. Left as a
        # defensive check in case this method is ever called from elsewhere.
        if "max_iter" in active_criteria:
            if iteration >= self.config.max_warmup_iterations:
                return True, "Maximum warmup iterations reached"

        # Check gradient norm criterion
        if "gradient" in active_criteria:
            if grad_norm < self.config.gradient_norm_threshold:
                return True, "Gradient norm below threshold"

        # Check loss plateau criterion. Iteration 0 compares the initial loss with
        # itself (both are the pre-step loss), so it can never show a plateau.
        if "plateau" in active_criteria and iteration > 0:
            # Compute relative loss change
            eps = jnp.finfo(jnp.float64).eps
            relative_change = jnp.abs(current_loss - prev_loss) / (
                jnp.abs(prev_loss) + eps
            )

            if relative_change < self.config.loss_plateau_threshold:
                return True, "Loss plateau detected"

        # No switch criteria met
        return False, ""

    # =========================================================================
    # Phase 1 Helper Methods (extracted for complexity reduction)
    # =========================================================================

    def _check_warm_start_and_record(
        self,
        current_params: jnp.ndarray,
        loss_fn: Callable,
        x_data: jnp.ndarray,
        y_data: jnp.ndarray,
        telemetry: Any,
    ) -> tuple[bool, dict[str, Any] | None, float, float]:
        """Check warm start detection (Layer 1 defense).

        Computes initial loss and relative loss, checks if we're already
        near optimal and can skip L-BFGS warmup.

        Parameters
        ----------
        current_params : jnp.ndarray
            Current parameters in normalized space.
        loss_fn : Callable
            Loss function.
        x_data : jnp.ndarray
            Input data.
        y_data : jnp.ndarray
            Output data.
        telemetry : DefenseLayerTelemetry
            Telemetry recorder.

        Returns
        -------
        should_exit : bool
            True if warm start detected and should skip warmup.
        result : dict or None
            If should_exit, the result dict to return. Otherwise None.
        initial_loss : float
            Computed initial loss value.
        relative_loss : float
            Computed relative loss (loss / y_variance).
        """
        initial_loss = _chunked_loss(
            loss_fn, current_params, x_data, y_data, self.config.chunk_size
        )
        y_variance = float(jnp.var(y_data))
        # Scale-free: an absolute epsilon would swamp a small-valued y.
        relative_loss = initial_loss / max(y_variance, float(np.finfo(np.float64).tiny))

        # Store for Layer 3 cost-increase guard
        self._warmup_initial_loss = initial_loss
        self._warmup_relative_loss = relative_loss

        # Log diagnostic info
        if self._effective_verbose() >= 2:
            _logger.debug(
                f"Phase 1 initial assessment: loss={initial_loss:.6e}, "
                f"y_var={y_variance:.6e}, relative_loss={relative_loss:.6e}",
            )

        # Check warm start threshold
        if (
            self.config.enable_warm_start_detection
            and relative_loss < self.config.warm_start_threshold
        ):
            # Record Layer 1 telemetry
            telemetry.record_layer1_trigger(
                relative_loss=relative_loss,
                threshold=self.config.warm_start_threshold,
            )

            phase_record = {
                "phase": 1,
                "name": "lbfgs_warmup",
                "iterations": 0,
                "final_loss": initial_loss,
                "best_loss": initial_loss,
                "switch_reason": (
                    f"Warm start detected (relative_loss={relative_loss:.4e} "
                    f"< {self.config.warm_start_threshold})"
                ),
                "timestamp": time.time(),
                "skipped": True,
                "warm_start": True,
                "relative_loss": relative_loss,
            }
            self.phase_history.append(phase_record)

            if self._effective_verbose() >= 1:
                _logger.info(
                    f"Phase 1: Skipping L-BFGS warmup - warm start detected "
                    f"(relative_loss={relative_loss:.4e})",
                )

            result = {
                "final_params": current_params,
                "best_params": current_params,
                "best_loss": initial_loss,
                "final_loss": initial_loss,
                "iterations": 0,
                "switch_reason": "Warm start detected - skipping L-BFGS warmup",
                "warm_start": True,
                "relative_loss": relative_loss,
            }
            return True, result, initial_loss, relative_loss

        return False, None, initial_loss, relative_loss

    def _select_adaptive_step_size(
        self,
        relative_loss: float,
        telemetry: Any,
    ) -> tuple[float, str]:
        """Select adaptive initial step size for L-BFGS (Layer 2 defense).

        Parameters
        ----------
        relative_loss : float
            Relative loss (loss / y_variance).
        telemetry : DefenseLayerTelemetry
            Telemetry recorder.

        Returns
        -------
        initial_step : float
            Selected initial step size.
        lr_mode : str
            Mode name ('refinement', 'careful', 'exploration', 'fixed').
        """
        if self.config.enable_adaptive_warmup_lr:
            if relative_loss < 0.1:
                # Refinement mode: near optimal, use large step for Newton-like speed
                initial_step = self.config.lbfgs_refinement_step_size
                lr_mode = "refinement"
            elif relative_loss < 1.0:
                # Careful mode: reasonable starting point
                initial_step = self.config.lbfgs_careful_step_size
                lr_mode = "careful"
            else:
                # Exploration mode: far from optimal, use small step to prevent overshoot
                initial_step = self.config.lbfgs_exploration_step_size
                lr_mode = "exploration"

            self._warmup_lr_mode = lr_mode

            # Record Layer 2 telemetry
            telemetry.record_layer2_lr_mode(mode=lr_mode, relative_loss=relative_loss)

            if self._effective_verbose() >= 2:
                _logger.debug(
                    f"Phase 1 L-BFGS adaptive step: mode={lr_mode}, step={initial_step:.2f}, "
                    f"relative_loss={relative_loss:.4e}",
                )
        else:
            initial_step = self.config.lbfgs_initial_step_size
            lr_mode = "fixed"
            self._warmup_lr_mode = lr_mode
            # Record fixed mode telemetry
            telemetry.record_layer2_lr_mode(mode=lr_mode, relative_loss=relative_loss)

        return initial_step, lr_mode

    def _check_cost_increase_guard(
        self,
        iteration: int,
        loss_value: float,
        best_loss: float,
        best_params: jnp.ndarray,
        lr_mode: str,
        relative_loss: float,
        telemetry: Any,
    ) -> tuple[bool, dict[str, Any] | None]:
        """Check cost increase guard (Layer 3 defense).

        Parameters
        ----------
        iteration : int
            Current iteration number.
        loss_value : float
            Current loss value.
        best_loss : float
            Best loss seen so far.
        best_params : jnp.ndarray
            Best parameters seen so far.
        lr_mode : str
            Learning rate mode.
        relative_loss : float
            Initial relative loss.
        telemetry : DefenseLayerTelemetry
            Telemetry recorder.

        Returns
        -------
        should_exit : bool
            True if cost guard triggered.
        result : dict or None
            If should_exit, the result dict to return. Otherwise None.
        """
        if not self.config.enable_cost_guard or iteration <= 0:
            return False, None

        if self._warmup_initial_loss == 0:
            return False, None

        cost_increase_ratio = loss_value / self._warmup_initial_loss
        cost_threshold = 1.0 + self.config.cost_increase_tolerance

        if cost_increase_ratio > cost_threshold:
            # Record Layer 3 telemetry
            telemetry.record_layer3_trigger(
                cost_ratio=cost_increase_ratio,
                tolerance=self.config.cost_increase_tolerance,
                iteration=iteration,
            )

            # Loss increased beyond tolerance - abort and return best
            if self._effective_verbose() >= 1:
                _logger.warning(
                    f"Phase 1: Cost increase guard triggered at iteration "
                    f"{iteration + 1}. Loss {loss_value:.6e} > "
                    f"{self._warmup_initial_loss:.6e} * {cost_threshold:.2f}. "
                    f"Reverting to best params (loss={best_loss:.6e}).",
                )

            phase_record = {
                "phase": 1,
                "name": "lbfgs_warmup",
                "iterations": iteration + 1,
                "final_loss": loss_value,
                "best_loss": best_loss,
                "switch_reason": (
                    f"Cost increase guard triggered (ratio={cost_increase_ratio:.4f})"
                ),
                "timestamp": time.time(),
                "cost_guard_triggered": True,
                "lr_mode": lr_mode,
                "relative_loss": relative_loss,
            }
            self.phase_history.append(phase_record)

            result = {
                "final_params": best_params,  # Return BEST, not current
                "best_params": best_params,
                "best_loss": best_loss,
                "final_loss": loss_value,
                "iterations": iteration + 1,
                "switch_reason": "Cost increase guard triggered",
                "cost_guard_triggered": True,
                "cost_increase_ratio": cost_increase_ratio,
                "lr_mode": lr_mode,
                "relative_loss": relative_loss,
            }
            return True, result

        return False, None

    def _build_phase1_result(
        self,
        final_params: jnp.ndarray,
        best_params: jnp.ndarray,
        best_loss: float,
        final_loss: float,
        iterations: int,
        switch_reason: str,
        lr_mode: str,
        relative_loss: float,
        record_history: bool = True,
        **extra_fields: Any,
    ) -> dict[str, Any]:
        """Build Phase 1 result dict and optionally record to phase history.

        Parameters
        ----------
        final_params : jnp.ndarray
            Final parameters.
        best_params : jnp.ndarray
            Best parameters found.
        best_loss : float
            Best loss value.
        final_loss : float
            Final loss value.
        iterations : int
            Number of iterations performed.
        switch_reason : str
            Reason for switching/ending.
        lr_mode : str
            Learning rate mode used.
        relative_loss : float
            Initial relative loss.
        record_history : bool, optional
            Whether to append to phase_history.
        **extra_fields : Any
            Additional fields to include in result.

        Returns
        -------
        result : dict
            Phase 1 result dictionary.
        """
        if record_history:
            phase_record = {
                "phase": 1,
                "name": "lbfgs_warmup",
                "iterations": iterations,
                "final_loss": final_loss,
                "best_loss": best_loss,
                "switch_reason": switch_reason,
                "timestamp": time.time(),
                "lr_mode": lr_mode,
                "relative_loss": relative_loss,
            }
            self.phase_history.append(phase_record)

        result = {
            "final_params": final_params,
            "best_params": best_params,
            "best_loss": best_loss,
            "final_loss": final_loss,
            "iterations": iterations,
            "switch_reason": switch_reason,
            "lr_mode": lr_mode,
            "relative_loss": relative_loss,
        }
        result.update(extra_fields)
        return result

    def _run_phase1_warmup(
        self,
        data_source: Any,
        model: Callable,
        p0: jnp.ndarray,
        bounds: tuple[jnp.ndarray, jnp.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Run Phase 1 L-BFGS warmup.

        L-BFGS uses approximate second-order (Hessian) information to move into
        the basin of attraction.

        Parameters
        ----------
        data_source : various types
            Data source (tuple of arrays for now)
        model : Callable
            User model function
        p0 : array_like
            Initial parameter guess
        bounds : tuple of array_like, optional
            Parameter bounds

        Returns
        -------
        result : dict
            Phase 1 result with keys:
            - 'final_params': Final parameters in normalized space
            - 'best_params': Best parameters found during warmup
            - 'best_loss': Best loss value
            - 'final_loss': Final loss value
            - 'iterations': Number of iterations performed
            - 'switch_reason': Reason for switching to Phase 2

        Notes
        -----
        Operates entirely in normalized parameter space.
        Tracks best parameters throughout warmup.
        """
        try:
            return self._run_phase1_loop(data_source, model, p0, bounds)
        finally:
            self._warmup_x_data = None  # data-specific; never outlive the run

    def _run_phase1_loop(
        self,
        data_source: Any,
        model: Callable,
        p0: jnp.ndarray,
        bounds: tuple[jnp.ndarray, jnp.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Body of :meth:`_run_phase1_warmup`, which documents it."""
        # Setup normalization if not already done
        if self.normalizer is None:
            self._setup_normalization(model, p0, bounds)

        # Extract data from source (simple tuple for now)
        if isinstance(data_source, tuple) and len(data_source) == 2:
            x_data, y_data = data_source
            x_data = jnp.asarray(x_data, dtype=jnp.float64)
            y_data = jnp.asarray(y_data, dtype=jnp.float64)
        else:
            raise NotImplementedError(
                "Only tuple data sources (x_data, y_data) supported in Phase 1 warmup",
            )

        # Initialize parameters in normalized space
        # Run tournament selection if multi-start enabled
        if self.config.enable_multistart and self.multistart_candidates is not None:
            current_params = self._run_tournament_selection(data_source, model)
        else:
            current_params = self.normalized_params

        validate_group_variance_bounds(self.config, len(current_params))

        if self.config.enable_residual_weighting:
            # lets set_residual_weights() check a mid-warmup replacement
            self._warmup_x_data = x_data
            if self._residual_weights_jax is not None:
                _validate_group_labels(x_data, self._residual_weights_jax)

        # Create loss function FIRST (needed for warm start detection)
        loss_fn = self._create_warmup_loss_fn()

        # Record telemetry for warmup start
        telemetry = get_defense_telemetry()
        self._warmup_token = telemetry.record_warmup_start()

        # LAYER 1: Warm Start Detection
        should_exit, result, initial_loss, relative_loss = (
            self._check_warm_start_and_record(
                current_params=current_params,
                loss_fn=loss_fn,
                x_data=x_data,
                y_data=y_data,
                telemetry=telemetry,
            )
        )
        if should_exit:
            return result

        # LAYER 2: Adaptive Initial Step Size Selection for L-BFGS
        initial_step, lr_mode = self._select_adaptive_step_size(
            relative_loss=relative_loss,
            telemetry=telemetry,
        )

        # Create L-BFGS optimizer with selected initial step size
        optimizer, opt_state = self._create_lbfgs_optimizer(
            current_params,
            initial_step_size=initial_step,
        )

        # Best parameter tracking
        best_params = current_params
        best_loss = initial_loss  # Initialize with computed initial loss

        # Initialize previous loss
        prev_loss = initial_loss

        # Reset clip counter for diagnostics
        self._warmup_clip_count = 0

        # Warmup loop using L-BFGS
        weights_in_use = self._residual_weights_jax
        for iteration in range(self.config.max_warmup_iterations):
            if self._residual_weights_jax is not weights_in_use:
                # set_residual_weights() changed the objective mid-warmup: rebuild
                # the loss and restart L-BFGS and the best/previous loss on it.
                weights_in_use = self._residual_weights_jax
                loss_fn = self._create_warmup_loss_fn()
                optimizer, opt_state = self._create_lbfgs_optimizer(
                    current_params, initial_step_size=initial_step
                )
                best_params = current_params
                best_loss = prev_loss = _chunked_loss(
                    loss_fn, current_params, x_data, y_data, self.config.chunk_size
                )
            # _lbfgs_step returns loss_value computed at the params BEFORE the
            # step (see its docstring: "loss: Loss value before update"), while
            # the returned params are AFTER the step. Keep the pre-step point
            # so best-tracking pairs loss_value with the params it was actually
            # computed at, not with the just-taken step.
            params_before_step = current_params

            # Perform L-BFGS step (using full data for now)
            current_params, loss_value, grad_norm, opt_state, _line_search_failed = (
                self._lbfgs_step(
                    params=current_params,
                    opt_state=opt_state,
                    optimizer=optimizer,
                    loss_fn=loss_fn,
                    x_batch=x_data,
                    y_batch=y_data,
                    iteration=iteration,
                )
            )

            # If line search failed, we may want to be more conservative
            # The _lbfgs_step already handles fallback behavior

            # Deferred line-search-failure detection: optax signals a real
            # line-search failure via a `failed` flag INSIDE the returned
            # optimizer state, not by raising, so the try/except in
            # _lbfgs_step never sees it and the telemetry never fires. Catch
            # it here instead, one iteration late and with no extra
            # evaluation: this iteration's loss_value is the loss AT the
            # params the PREVIOUS step produced, so comparing it to the
            # previous iteration's pre-step loss (prev_loss) tells us
            # whether that step actually decreased the objective.
            if iteration > 0 and loss_value > prev_loss:
                telemetry.record_lbfgs_line_search_failure(
                    iteration - 1,
                    f"step did not decrease loss: {prev_loss:.6e} -> {loss_value:.6e}",
                    warmup=self._warmup_token,
                )

            # Track best parameters. fit() seeds Phase 2 from this best_params
            # (see phase1_result["best_params"]), so pairing loss_value with
            # the wrong params here previously handed Phase 2 a mislabeled
            # starting point.
            if loss_value < best_loss:
                best_loss = loss_value
                best_params = params_before_step

            # LAYER 3: Cost-Increase Guard
            cost_guard_exit, cost_guard_result = self._check_cost_increase_guard(
                iteration=iteration,
                loss_value=loss_value,
                best_loss=best_loss,
                best_params=best_params,
                lr_mode=lr_mode,
                relative_loss=relative_loss,
                telemetry=telemetry,
            )
            if cost_guard_exit:
                return cost_guard_result

            # Save checkpoint periodically if enabled
            if (
                hasattr(self.config, "enable_checkpoints")
                and self.config.enable_checkpoints
                and hasattr(self.config, "checkpoint_frequency")
                and (iteration + 1) % self.config.checkpoint_frequency == 0
            ):
                if (
                    hasattr(self.config, "checkpoint_dir")
                    and self.config.checkpoint_dir
                ):
                    checkpoint_path = (
                        Path(self.config.checkpoint_dir)
                        / f"checkpoint_phase1_iter{iteration + 1}.h5"
                    )
                    self.current_phase = 1
                    self.normalized_params = current_params
                    self._save_checkpoint(checkpoint_path)

            # Progress callback, before the switch test so a due callback is never
            # skipped by a phase switch (no-op if fit() wasn't given one). loss_value
            # is the loss AT params_before_step (see docstring of
            # _lbfgs_step), so pair it with that point, not the post-step
            # current_params, to keep callback telemetry internally consistent.
            # The warmup loss is a mean; 0.5 * n * loss is 0.5 * SSR (exact for the
            # default unweighted, unregularized loss), the Phase 2/TRF cost unit.
            cb_cost = self._callback_cost(
                params_before_step,
                x_data,
                y_data,
                iteration + 1,
                0.5 * len(x_data) * loss_value,
                is_half_ssr=not (
                    self._has_group_penalty()
                    or (
                        self._residual_weights_jax is not None
                        and self.config.enable_residual_weighting
                    )
                ),
            )
            self._invoke_fit_callback(
                params_before_step,
                cb_cost,
                iteration + 1,
                phase=1,
                gradient_norm=grad_norm,
            )
            if self._stop_requested:
                stop_iterations = iteration + 1
                break

            # Check switch criteria after minimum warmup iterations
            if iteration + 1 >= self.config.warmup_iterations:
                should_switch, reason = self._check_phase1_switch_criteria(
                    iteration=iteration,
                    current_loss=loss_value,
                    prev_loss=prev_loss,
                    grad_norm=grad_norm,
                )

                if should_switch:
                    # loss_value is the loss at params_before_step (the point
                    # BEFORE the just-taken step), not at current_params (the
                    # step's result) -- see the pairing-fix comment above.
                    # That means the final step's own improvement was never
                    # compared against best_loss (there's no next iteration
                    # to do it), so best_params could silently lag one step
                    # behind current_params. Evaluate once, here, to close
                    # that gap and to report the correct final_loss for
                    # final_params (loss_value would mislabel it too).
                    final_loss_value = _chunked_loss(
                        loss_fn, current_params, x_data, y_data, self.config.chunk_size
                    )
                    if final_loss_value < best_loss:
                        best_loss = final_loss_value
                        best_params = current_params
                    self._update_global_best(
                        final_loss_value,
                        current_params,
                        len(x_data),
                    )
                    return self._build_phase1_result(
                        final_params=current_params,
                        best_params=best_params,
                        best_loss=best_loss,
                        final_loss=final_loss_value,
                        iterations=iteration + 1,
                        switch_reason=reason,
                        lr_mode=lr_mode,
                        relative_loss=relative_loss,
                    )

            # Update previous loss
            prev_loss = loss_value
        else:
            stop_iterations = None

        # Maximum iterations reached or callback stop.
        # Same final-step evaluation gap as the should_switch exit above.
        final_loss_value = _chunked_loss(
            loss_fn, current_params, x_data, y_data, self.config.chunk_size
        )
        if final_loss_value < best_loss:
            best_loss = final_loss_value
            best_params = current_params
        self._update_global_best(final_loss_value, current_params, len(x_data))
        return self._build_phase1_result(
            final_params=current_params,
            best_params=best_params,
            best_loss=best_loss,
            final_loss=final_loss_value,
            iterations=stop_iterations or self.config.max_warmup_iterations,
            switch_reason=(
                CALLBACK_STOP_MESSAGE
                if stop_iterations
                else "Maximum iterations reached"
            ),
            lr_mode=lr_mode,
            relative_loss=relative_loss,
        )

    def _compute_jacobian_chunk(
        self,
        x_chunk: jnp.ndarray,
        params: jnp.ndarray,
    ) -> jnp.ndarray:
        """Compute exact Jacobian for a data chunk using vmap+grad.

        This method computes the Jacobian matrix J where J[i, j] = ∂f_i/∂p_j
        for all data points in the chunk. Uses JAX automatic differentiation
        for exact gradients (no finite differences).

        Parameters
        ----------
        x_chunk : array_like
            Independent variable chunk of shape (n_points,) or (n_points, n_features)
        params : array_like
            Parameters in normalized space of shape (n_params,)

        Returns
        -------
        J_chunk : array_like
            Jacobian matrix of shape (n_points, n_params)

        Notes
        -----
        Uses jax.jacrev with vmap for efficient per-point gradient computation.
        The normalized model wrapper automatically handles parameter denormalization.

        Performance
        -----------
        Uses pre-compiled Jacobian function (self._jacobian_fn_compiled) when
        available, avoiding repeated JIT tracing.
        Falls back to inline compilation for backwards compatibility.
        """
        # Use pre-compiled function if available (set up in _setup_jacobian_fn)
        if self._jacobian_fn_compiled is not None:
            return self._jacobian_fn_compiled(params, x_chunk)

        # Fallback: inline compilation (for backwards compatibility)
        return jax.jacfwd(
            lambda p: jnp.reshape(
                model_output(self.normalized_model(x_chunk, *p)), (-1,)
            )
        )(params)

    def _accumulate_jtj_jtr(
        self,
        x_chunk: jnp.ndarray,
        y_chunk: jnp.ndarray,
        params: jnp.ndarray,
        JTJ_prev: jnp.ndarray,
        JTr_prev: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray, float]:
        """Accumulate J^T J and J^T r across chunks for memory-efficient Gauss-Newton.

        This is the key method that enables streaming optimization. Instead of storing
        the full Jacobian (n_points × n_params), we only accumulate the products:
        - J^T J: (n_params × n_params) - Gauss-Newton Hessian approximation
        - J^T r: (n_params,) - Gradient vector

        Memory: O(p^2) instead of O(np) where n >> p

        Parameters
        ----------
        x_chunk : array_like
            Independent variable chunk of shape (n_points_chunk,)
        y_chunk : array_like
            Observed data chunk of shape (n_points_chunk,)
        params : array_like
            Current parameters in normalized space of shape (n_params,)
        JTJ_prev : array_like
            Previous accumulated J^T J of shape (n_params, n_params)
        JTr_prev : array_like
            Previous accumulated J^T r of shape (n_params,)

        Returns
        -------
        JTJ_new : array_like
            Updated J^T J accumulation of shape (n_params, n_params)
        JTr_new : array_like
            Updated J^T r accumulation of shape (n_params,)
        residual_sum_sq : float
            Sum of squared residuals for this chunk

        Notes
        -----
        Accumulation formulas:
        - J^T J_new = J^T J_prev + J_chunk^T @ J_chunk
        - J^T r_new = J^T r_prev + J_chunk^T @ r_chunk
        where r_chunk = y_chunk - f(x_chunk, params)
        """
        # production chunks are unpadded
        JTJ_new, JTr_new, residual_sum_sq = cached_kernel(self).add_chunk(
            params, x_chunk, y_chunk, JTJ_prev, JTr_prev
        )

        # Store accumulators for checkpointing
        self.phase2_JTJ_accumulator = JTJ_new
        self.phase2_JTr_accumulator = JTr_new

        return JTJ_new, JTr_new, residual_sum_sq

    def _accumulate_pass(
        self,
        params: jnp.ndarray,
        x_data: Any,
        y_data: Any,
        *,
        on_chunk: Callable[[int, int], None] | None = None,
    ) -> tuple[jnp.ndarray, jnp.ndarray, float]:
        """Accumulate J^T J, J^T r and sum(r^2) over the full dataset.

        Walks ``x_data``/``y_data`` in plain ``config.chunk_size`` slices (no
        bucket padding; the last slice may be shorter) with the Python chunk loop.
        ``config.loop_strategy`` does not apply here (it still selects the
        cost evaluation in ``_compute_cost_only``).

        Parameters
        ----------
        params : array_like
            Parameters in normalized space, shape (n_params,).
        x_data, y_data : array_like
            Full dataset.
        on_chunk : callable, optional
            Called as ``on_chunk(chunk_idx, n_chunks)`` (0-based ``chunk_idx``)
            after each chunk is accumulated, for progress reporting.

        Returns
        -------
        JTJ, JTr : array_like
            Accumulated normal-equation terms.
        residual_sum_sq : float
            ``sum(r^2)`` (not ``0.5 * sum(r^2)``).

        Notes
        -----
        ``phase2_JTJ_accumulator`` / ``phase2_JTr_accumulator`` are maintained
        by ``_accumulate_jtj_jtr`` (per chunk), not by this method.
        """
        n_params = len(params)
        chunk_size = self.config.chunk_size
        n_points = len(x_data)
        n_chunks = (n_points + chunk_size - 1) // chunk_size
        JTJ = jnp.zeros((n_params, n_params))
        JTr = jnp.zeros(n_params)
        residual_sum_sq = 0.0
        for chunk_idx, i in enumerate(range(0, n_points, chunk_size)):
            JTJ, JTr, chunk_ss = self._accumulate_jtj_jtr(
                x_data[i : i + chunk_size],
                y_data[i : i + chunk_size],
                params,
                JTJ,
                JTr,
            )
            residual_sum_sq += chunk_ss
            if on_chunk is not None:
                on_chunk(chunk_idx, n_chunks)

        return JTJ, JTr, residual_sum_sq

    def _solve_gauss_newton_step(
        self,
        JTJ: jnp.ndarray,
        JTr: jnp.ndarray,
        trust_radius: float,
        regularization: float | None = None,
    ) -> tuple[jnp.ndarray, float]:
        """Solve Gauss-Newton step using SVD following trf.py patterns.

        Solves the trust region subproblem:
            minimize: 0.5 * p^T (J^T J) p + (J^T r)^T p
            subject to: ||p|| <= trust_radius

        Uses SVD decomposition for numerical stability and handles rank-deficient
        matrices through regularization.

        Parameters
        ----------
        JTJ : array_like
            Accumulated J^T J matrix of shape (n_params, n_params)
        JTr : array_like
            Accumulated J^T r vector of shape (n_params,)
        trust_radius : float
            Trust region radius (maximum allowed step norm)
        regularization : float, optional
            Tikhonov term added to the Jacobi-scaled J^T J; defaults to
            ``config.regularization_factor``.

        Returns
        -------
        step : array_like
            Gauss-Newton step of shape (n_params,)
        predicted_reduction : float
            Predicted reduction in cost function: -g^T p - 0.5 p^T H p

        Notes
        -----
        Follows the SVD-based trust region solver pattern from trf.py.
        Uses regularization to handle rank-deficient or ill-conditioned J^T J.

        Algorithm:
        1. Jacobi-scale J^T J to unit diagonal and add ``regularization * I``
           in the scaled space
        2. Compute the SVD and solve with a pseudo-inverse truncated at
           ``max(s) * n * eps`` (the sign convention follows the in-code comments
           below)
        3. If the step norm exceeds the trust radius, take a damped step to the
           radius
        """
        n_params = JTJ.shape[0]
        if regularization is None:
            # getattr: the solver is also called unbound (self=None) in tests
            regularization = getattr(
                getattr(self, "config", None), "regularization_factor", 1e-10
            )

        # Jacobi (diagonal) scaling: with Jacobian columns of very different
        # magnitude, the relative singular-value cutoff below would zero the
        # step for the weakly scaled parameters (J^T J squares the spread), and
        # an absolute ridge would swamp J^T J when y (hence J) is tiny-valued.
        # So scale first and add the Tikhonov term in the scaled (unit-diagonal)
        # space. Only a column with exactly zero (or non-finite) curvature is
        # unidentifiable and held fixed (d=0 -> zero step component); a weak but
        # nonzero column is equilibrated to unit diagonal and judged by the
        # scaled rank test below.
        diag = jnp.diag(JTJ)
        keep = jnp.isfinite(diag) & (diag > 0)
        d = jnp.where(keep, 1.0 / jnp.sqrt(jnp.where(keep, diag, 1.0)), 0.0)
        JTJ_reg = JTJ * d[:, None] * d[None, :] + regularization * jnp.eye(
            n_params, dtype=jnp.float64
        )
        JTr_orig = JTr
        JTr = JTr * d

        # Compute SVD of the scaled, regularized J^T J
        U, s, Vt = jnp.linalg.svd(JTJ_reg, full_matrices=False)

        # Solve for Gauss-Newton step using SVD
        # The Gauss-Newton step minimizes the linearized problem:
        # Cost: C = 0.5 * ||r||^2 where r = y - f(x, p)
        # Gradient: g = -J^T r (since ∂r/∂p = -J)
        # The GN step solves: J^T J δ = J^T r
        # Therefore: δ = (J^T J)^{-1} J^T r  [NO negative sign!]
        #
        # Using SVD: J^T J = U S V^T, we have:
        # δ = V S^{-1} U^T (J^T r)

        # Compute U^T @ JTr (positive, not negative!)
        UTb = U.T @ JTr

        # Solve diagonal system with regularization
        # Filter out small singular values via truncated pseudo-inverse:
        # zero their contribution (1/s -> 0) rather than flooring s to
        # s_threshold, which would instead divide by a near-zero floor and
        # amplify null-space noise components by up to ~1/threshold.
        # n*eps (as in pcov_from_normal): a looser cutoff froze ill-conditioned
        # directions (scaled cond 1e5-1e6) and stopped short of the optimum.
        s_threshold = jnp.max(s) * n_params * jnp.finfo(jnp.float64).eps
        # Guard the denominator itself (not just its result) so 1.0/s never
        # evaluates 1/0 -> inf for an exactly-zero singular value before
        # `where` discards it -- transient inf/nan can otherwise trip
        # NLSQ's own stability guard even though it never reaches step_hat.
        s_safe = jnp.where(s > s_threshold, s, 1.0)
        s_inv = jnp.where(s > s_threshold, 1.0 / s_safe, 0.0)
        step_hat = UTb * s_inv

        # Transform back to parameter space (undo the diagonal scaling)
        step = d * (Vt.T @ step_hat)
        JTr = JTr_orig

        # Trust-region constraint: when the Gauss-Newton step is too long, the
        # TR step is the DAMPED solve (H + lam I)^-1 g with ||step|| = radius,
        # not the Newton step shrunk along its own direction. On a flat valley
        # the Newton direction is dominated by the near-null curvature
        # directions, so shrinking it makes tiny, nearly useless steps (the fit
        # then "converges" on the cost-change test far from the optimum).
        step = AdaptiveHybridStreamingOptimizer._damped_step_to_radius(
            step, JTJ, JTr, keep, trust_radius, regularization
        )
        step = clip_to_radius(step, trust_radius)

        # Compute predicted reduction: -g^T δ - 0.5 δ^T H δ
        # where g = -J^T r (gradient) and H = J^T J (Hessian approx)
        # Since g = -JTr, we have: -g^T δ = JTr^T δ
        # predicted_reduction = JTr^T δ - 0.5 δ^T (J^T J) δ
        # Evaluated on a power-of-two scaled copy (exact) so the intermediate
        # products cannot overflow for a huge finite J^T J. Host numpy: XLA CPU
        # flushes the reciprocal of a huge scale to zero.
        H = np.asarray(JTJ, dtype=float)
        g_np = np.asarray(JTr, dtype=float)
        step_np = np.asarray(step, dtype=float)
        gain_scale = float(
            np.ldexp(1.0, np.frexp(np.max(np.abs(H), initial=0.0))[1] - 1)
        )
        gain_scale = gain_scale if gain_scale > 0 else 1.0
        predicted_reduction = jnp.asarray(
            gain_scale
            * max(
                float(
                    np.dot(g_np / gain_scale, step_np)
                    - 0.5 * np.dot(step_np, (H / gain_scale) @ step_np)
                ),
                0.0,
            )
        )

        return step, predicted_reduction

    def _relative_gradient(
        self,
        params: jnp.ndarray,
        JTJ: jnp.ndarray,
        JTr: jnp.ndarray,
        residual_sum_sq: float,
        n_points: int,
    ) -> float:
        """Scale-free first-order optimality: ``max_j |J_j.r| / (||J_j|| ||r||)``.

        The cosine between the residual and each Jacobian column (MINPACK/SciPy
        ``gtol`` convention), so it is independent of parameter and data units:
        ~1e-9 at a least-squares optimum, ~1e-4 on a flat valley that only a
        cost-change test mistakes for convergence. Components held at an active
        bound by an outward descent direction are excluded.
        """
        # Same objective as the step: data term plus the group-variance penalty.
        JTJ, JTr, residual_sum_sq = self._add_group_variance_terms(
            params, JTJ, JTr, residual_sum_sq, n_points
        )
        g = np.asarray(JTr, dtype=float)
        if self.normalized_bounds is not None:
            lb, ub = (np.asarray(b, dtype=float) for b in self.normalized_bounds)
            q = np.asarray(params, dtype=float)
            g = np.where(((q <= lb) & (g <= 0)) | ((q >= ub) & (g >= 0)), 0.0, g)
        denom = np.sqrt(np.maximum(np.diag(np.asarray(JTJ, dtype=float)), 0.0)) * (
            np.sqrt(max(float(residual_sum_sq), 0.0))
        )
        cos = np.where(denom > 0, np.abs(g) / np.where(denom > 0, denom, 1.0), 0.0)
        return float(np.max(cos)) if cos.size else 0.0

    @staticmethod
    def _damped_step_to_radius(step, JTJ, JTr, keep, radius, regularization=0.0):
        """Euclidean trust-region step of norm ``radius`` when ``step`` is longer.

        Solves ``(H + lam I) p = g`` with ``||p||_2 = radius`` (Moré-Sorensen) on
        the identifiable parameters ``keep``, from the eigendecomposition of
        ``H = JTJ``; the damping is in the same (Euclidean) norm the radius is
        measured in. Returns ``step`` unchanged when it already fits or the
        inputs are not finite. ``regularization`` is the configured unit-diagonal
        (Jacobi-scaled) Tikhonov term, i.e. ``H + regularization * diag(H)``, the
        same Hessian the unconstrained solve uses.
        """
        step_norm = scaled_norm(step)
        if not np.isfinite(step_norm) or step_norm <= radius or radius <= 0:
            return step
        keep_np = np.asarray(keep, dtype=bool)
        h = np.asarray(JTJ, dtype=float)[np.ix_(keep_np, keep_np)]
        h = h + regularization * np.diag(np.diag(h))
        g = np.asarray(JTr, dtype=float)[keep_np]
        if not (np.all(np.isfinite(h)) and np.all(np.isfinite(g))):
            return step
        # Scale by an exact power of two so symmetrising / eigh cannot overflow on
        # a huge finite Hessian. (H/s + lam' I) p = g/s has the same p as the
        # unscaled system, with lam' = lam/s, so the step needs no rescaling.
        scale = float(np.max(np.abs(h), initial=0.0))
        if scale > 0:
            scale = float(np.ldexp(1.0, np.frexp(scale)[1] - 1))
            h = h / scale
            g = g / scale
        lam_eig, q = np.linalg.eigh(0.5 * h + 0.5 * h.T)
        lam_eig = np.maximum(lam_eig, 0.0)
        c = q.T @ g
        if not (np.all(np.isfinite(lam_eig)) and np.all(np.isfinite(c))):
            import warnings

            from nlsq.result import OptimizeWarning

            warnings.warn(
                "Gauss-Newton trust-region solve could not form a finite "
                "eigensystem; using the shrunk Newton step (not the "
                "trust-region optimum).",
                OptimizeWarning,
                stacklevel=2,
            )
            return step

        def norm(lam):
            return scaled_norm(c / (lam_eig + lam))

        hi = max(float(lam_eig.max(initial=0.0)), 1e-300)
        for _ in range(2000):  # grow until the damped step fits
            if norm(hi) <= radius:
                break
            hi *= 2.0
        else:
            return step
        lo = 0.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if mid in (lo, hi):
                break
            if norm(mid) > radius:
                lo = mid
            else:
                hi = mid
        full = np.zeros(len(keep_np))
        full[keep_np] = q @ (c / (lam_eig + hi))
        return jnp.asarray(full)

    # =========================================================================
    # CG-based Gauss-Newton Solver Methods (Task Group 3)
    # =========================================================================

    def _select_gn_solver(self, n_params: int) -> str:
        """Select which Gauss-Newton solver a given parameter count calls for.

        NOTE: this selection is NOT actually wired into the live Phase 2
        loop. `_gauss_newton_iteration` always calls the materialized
        SVD-based `_solve_gauss_newton_step`, regardless of what this method
        returns -- the CG-based implicit solve (`_solve_gauss_newton_step_cg`,
        `_cg_solve_implicit`, `_implicit_jtj_matvec`) is implemented and unit
        tested (see test_cg_solver.py) but never auto-selected. fit() raises
        NotImplementedError instead of silently running the O(p^2)-memory
        materialized solver when n_params >= cg_param_threshold; see fit().

        Parameters
        ----------
        n_params : int
            Number of parameters in the optimization problem

        Returns
        -------
        solver_type : str
            Either 'materialized' (for small p) or 'cg' (for large p) --
            advisory only, not consumed by the Phase 2 driver.

        Notes
        -----
        Threshold logic:
        - p < cg_param_threshold: Materialize J^T J, use SVD solve
        - p >= cg_param_threshold: Use CG with implicit matvec

        For p < 2000, O(p^3) SVD solve is fast and SVD provides better
        conditioning information. For p >= 2000, CG avoids O(p^2) memory
        for J^T J storage.
        """
        threshold = self.config.cg_param_threshold

        if n_params < threshold:
            solver_type = "materialized"
        else:
            solver_type = "cg"

        if self._effective_verbose() >= 2:
            _logger.debug(
                f"GN solver selection: p={n_params}, threshold={threshold}, "
                f"selected={solver_type}",
            )

        return solver_type

    def _implicit_jtj_matvec(
        self,
        v: jnp.ndarray,
        params: jnp.ndarray,
        x_data: jnp.ndarray,
        y_data: jnp.ndarray,
    ) -> jnp.ndarray:
        """Compute (J^T J) @ v without materializing J^T J.

        Implements implicit matrix-vector product for CG solver:
            result = J^T @ (J @ v)

        This avoids O(p^2) storage for J^T J, enabling optimization with
        large parameter counts.

        Parameters
        ----------
        v : array_like
            Vector to multiply, shape (n_params,)
        params : array_like
            Current parameters in normalized space, shape (n_params,)
        x_data : array_like
            Full x data, shape (n_points,) or (n_points, n_features)
        y_data : array_like
            Full y data, shape (n_points,) (unused, kept for API consistency)

        Returns
        -------
        result : array_like
            Result of (J^T J) @ v, shape (n_params,)

        Notes
        -----
        Memory complexity: O(n_chunk * p) per chunk instead of O(p^2).
        Operates on chunks to avoid memory explosion for large datasets.

        The computation is:
        1. For each chunk: compute J_chunk @ v (forward pass)
        2. For each chunk: compute J_chunk^T @ (J_chunk @ v) (backward pass)
        3. Sum across chunks
        """
        chunk_size = self.config.chunk_size
        n_points = len(x_data)
        n_params = len(v)

        # Initialize result accumulator
        result = jnp.zeros(n_params)

        # Process in chunks to limit memory
        for i in range(0, n_points, chunk_size):
            x_chunk = x_data[i : i + chunk_size]

            # Compute Jacobian for this chunk: (chunk_size, n_params)
            J_chunk = self._compute_jacobian_chunk(x_chunk, params)

            # Forward: J @ v -> (chunk_size,)
            Jv = J_chunk @ v

            # Backward: J^T @ (J @ v) -> (n_params,)
            JTJv_chunk = J_chunk.T @ Jv

            # Accumulate
            result = result + JTJv_chunk

        return result

    def _compute_jacobi_preconditioner(
        self,
        params: jnp.ndarray,
        x_data: jnp.ndarray,
        y_data: jnp.ndarray,
    ) -> jnp.ndarray:
        """Compute Jacobi (diagonal) preconditioner for CG solver.

        Computes the diagonal of J^T J efficiently via chunked accumulation:
            diag_JTJ[j] = sum_i (J[i, j])^2

        Parameters
        ----------
        params : array_like
            Current parameters in normalized space, shape (n_params,)
        x_data : array_like
            Full x data, shape (n_points,) or (n_points, n_features)
        y_data : array_like
            Full y data, shape (n_points,) (unused, kept for API consistency)

        Returns
        -------
        diag_JTJ : array_like
            Diagonal of J^T J, shape (n_params,). Values are always positive.

        Notes
        -----
        The Jacobi preconditioner M = diag(J^T J) is applied as M^{-1} r
        in preconditioned CG. This scales the residual by inverse column
        norms, improving convergence for poorly-scaled problems.
        """
        chunk_size = self.config.chunk_size
        n_points = len(x_data)
        n_params = len(params)

        # Initialize diagonal accumulator
        diag_JTJ = jnp.zeros(n_params)

        # Accumulate column norms squared across chunks
        for i in range(0, n_points, chunk_size):
            x_chunk = x_data[i : i + chunk_size]

            # Compute Jacobian for this chunk: (chunk_size, n_params)
            J_chunk = self._compute_jacobian_chunk(x_chunk, params)

            # Accumulate squared column values: diag_JTJ[j] += sum_i J[i,j]^2
            diag_JTJ = diag_JTJ + jnp.sum(J_chunk**2, axis=0)

        # Ensure positive (add small regularization to avoid division by zero)
        diag_JTJ = jnp.maximum(diag_JTJ, self.config.regularization_factor)

        return diag_JTJ

    def _cg_solve_implicit(
        self,
        JTr: jnp.ndarray,
        params: jnp.ndarray,
        x_data: jnp.ndarray,
        y_data: jnp.ndarray,
        trust_radius: float,
    ) -> tuple[jnp.ndarray, int, bool]:
        """Solve (J^T J) @ step = J^T r using Conjugate Gradient with implicit matvec.

        Uses CG iteration with implicit J^T J matvec to avoid O(p^2) storage.
        Follows the pattern from trf.py:conjugate_gradient_solve().

        Parameters
        ----------
        JTr : array_like
            Right-hand side vector J^T r, shape (n_params,)
        params : array_like
            Current parameters in normalized space, shape (n_params,)
        x_data : array_like
            Full x data
        y_data : array_like
            Full y data
        trust_radius : float
            Trust region radius (for step constraint)

        Returns
        -------
        step : array_like
            Approximate solution, shape (n_params,)
        iterations : int
            Number of CG iterations performed
        converged : bool
            True if CG converged within tolerance

        Notes
        -----
        Implements Inexact Newton via CG with tolerance ||r_k|| < rtol * ||r_0||.
        On non-convergence, returns incomplete solution (still a descent direction).

        Uses jax.lax.while_loop for GPU acceleration.
        """
        n_params = len(JTr)
        max_iter = self.config.cg_max_iterations
        rtol = self.config.cg_relative_tolerance
        atol = self.config.cg_absolute_tolerance

        # Initial guess: zero
        step = jnp.zeros(n_params)

        # Initial residual: r = b - A @ x = JTr - (J^T J) @ 0 = JTr
        r = JTr
        r_norm_initial = jnp.linalg.norm(r)

        # Convergence threshold (Inexact Newton strategy)
        tol = jnp.maximum(rtol * r_norm_initial, atol)

        # Initialize CG vectors
        p = r  # Search direction
        r_dot_r = jnp.dot(r, r)

        # CG iteration state: (step, r, p, r_dot_r, iteration, converged)
        def cg_body(state):
            step, r, p, r_dot_r, iteration, _ = state

            # Compute A @ p = (J^T J) @ p implicitly
            Ap = self._implicit_jtj_matvec(p, params, x_data, y_data)

            # Compute step length
            pAp = jnp.dot(p, Ap)
            # Safeguard against negative curvature or zero
            pAp_safe = jnp.maximum(pAp, 1e-15)
            alpha = r_dot_r / pAp_safe

            # Update solution
            step_new = step + alpha * p

            # Update residual
            r_new = r - alpha * Ap

            # Compute new residual norm squared
            r_dot_r_new = jnp.dot(r_new, r_new)

            # Check convergence
            r_norm = jnp.sqrt(r_dot_r_new)
            converged = r_norm < tol

            # Compute beta for next search direction
            beta = r_dot_r_new / (r_dot_r + 1e-15)

            # Update search direction
            p_new = r_new + beta * p

            return (step_new, r_new, p_new, r_dot_r_new, iteration + 1, converged)

        def cg_cond(state):
            _, _, _, _, iteration, converged = state
            return jnp.logical_and(iteration < max_iter, jnp.logical_not(converged))

        # Run CG iterations using while_loop for GPU efficiency.
        # Seeding converged=True when r_norm_initial < atol makes cg_cond return
        # False on the first check, so the loop body never executes — avoids a
        # Python `if` on a traced value which would raise ConcretizationTypeError.
        init_state = (step, r, p, r_dot_r, jnp.array(0), r_norm_initial < atol)
        final_state = jax.lax.while_loop(cg_cond, cg_body, init_state)

        step_final, _r_final, _, _, iterations, converged = final_state

        # Apply trust region constraint
        step_final = clip_to_radius(step_final, trust_radius)

        return step_final, int(iterations), bool(converged)

    def _solve_gauss_newton_step_cg(
        self,
        JTJ: jnp.ndarray,
        JTr: jnp.ndarray,
        trust_radius: float,
        params: jnp.ndarray,
        x_data: jnp.ndarray,
        y_data: jnp.ndarray,
    ) -> tuple[jnp.ndarray, float]:
        """Solve Gauss-Newton step using CG with implicit J^T J matvec.

        Alternative to SVD-based _solve_gauss_newton_step() for large parameter
        counts. Uses CG iteration with implicit matvec to avoid O(p^2) storage.

        Parameters
        ----------
        JTJ : array_like
            Accumulated J^T J matrix (may not be used if using implicit matvec)
        JTr : array_like
            Accumulated J^T r vector, shape (n_params,)
        trust_radius : float
            Trust region radius
        params : array_like
            Current parameters in normalized space
        x_data : array_like
            Full x data
        y_data : array_like
            Full y data

        Returns
        -------
        step : array_like
            Gauss-Newton step, shape (n_params,)
        predicted_reduction : float
            Predicted reduction in cost function

        Notes
        -----
        On CG non-convergence, returns incomplete solution which is typically
        still a descent direction (useful for trust region methods).
        """
        # Solve using CG with implicit matvec
        step, cg_iterations, converged = self._cg_solve_implicit(
            JTr,
            params,
            x_data,
            y_data,
            trust_radius,
        )

        # Log CG diagnostics
        if self._effective_verbose() >= 2:
            status = "converged" if converged else "incomplete"
            _logger.debug(f"CG solver: {cg_iterations} iterations, {status}")

        # If CG didn't converge, the incomplete solution is still usable
        # as a descent direction. Optionally apply Jacobi preconditioner
        # and re-solve if configured.
        if not converged and cg_iterations >= self.config.cg_max_iterations * 0.9:
            # CG struggled - this is logged for diagnostics but we use the
            # incomplete solution which is typically still a descent direction
            if self._effective_verbose() >= 1:
                _logger.warning(
                    f"CG solver hit iteration limit ({cg_iterations}). "
                    "Using incomplete solution as descent direction.",
                )

        # Compute predicted reduction: JTr^T @ step - 0.5 * step^T @ (J^T J) @ step
        # Use implicit matvec for the JTJ @ step term
        JTJ_step = self._implicit_jtj_matvec(step, params, x_data, y_data)
        predicted_reduction = jnp.dot(JTr, step) - 0.5 * jnp.dot(step, JTJ_step)
        predicted_reduction = float(jnp.maximum(predicted_reduction, 0.0))

        return step, predicted_reduction

    def _apply_trust_region(
        self,
        step: jnp.ndarray,
        trust_radius: float,
    ) -> jnp.ndarray:
        """Apply trust region constraint by scaling step if necessary.

        If the step norm exceeds the trust radius, scale it to lie on the
        trust region boundary.

        Parameters
        ----------
        step : array_like
            Proposed parameter step of shape (n_params,)
        trust_radius : float
            Trust region radius

        Returns
        -------
        scaled_step : array_like
            Step scaled to satisfy ||step|| <= trust_radius

        Notes
        -----
        This is a simple trust region implementation. More sophisticated
        approaches (e.g., dogleg, 2D subspace) are used in trf.py but
        require the full Jacobian.
        """
        return clip_to_radius(step, trust_radius)

    def _add_group_variance_terms(
        self,
        current_params: jnp.ndarray,
        JTJ: jnp.ndarray,
        JTr: jnp.ndarray,
        total_cost: float,
        n_points: int,
    ) -> tuple[jnp.ndarray, jnp.ndarray, float]:
        """Add the group-variance penalty to (J^T J, J^T r, cost) at ``current_params``.

        Returns the inputs unchanged when the regularization is disabled. Shared by
        the Gauss-Newton step and the stationarity check so both see the same objective.
        """
        # Add group variance regularization if enabled
        # This prevents per-angle parameters from absorbing angle-dependent signals
        if (
            self.config.enable_group_variance_regularization
            and self.config.group_variance_indices
        ):
            var_lambda = self.config.group_variance_lambda
            # Variance is over PHYSICAL params p = D q + o (D = diag(scales));
            # chain rule: grad_q = D grad_p, H_q = D H_p D.
            physical = self.normalizer.denormalize(current_params)
            scales = self.normalizer.scales
            for start, end in self.config.group_variance_indices:
                group_params = physical[start:end]
                d = scales[start:end]
                n_group = end - start
                group_mean = jnp.mean(group_params)

                # Gradient of variance: ∂Var/∂p_i = (2/n) * (p_i - mean)
                grad_var = d * (2.0 / n_group) * (group_params - group_mean)

                # JTr/JTJ are the gradient/Hessian of the HALF-cost 0.5*SSR
                # model (see _solve_gauss_newton_step: step solves JTJ@d=JTr
                # with JTr = -grad(0.5*SSR); predicted_reduction is likewise
                # in 0.5*SSR units, and the caller halves the full-SSR
                # actual_reduction before comparing). The regularization term
                # added to total_cost below is R = var_lambda*group_var*
                # n_points in FULL-SSR units, so its contribution here must
                # be halved to land in the same 0.5*SSR units as the rest of
                # JTr/JTJ -- otherwise the regularizer's effect on the
                # trust-region model is 2x too strong relative to the data
                # term, biasing accept/reject and trust-radius decisions.
                JTr = JTr.at[start:end].add(-0.5 * var_lambda * grad_var * n_points)

                # Hessian of variance: H = (2/n) * (I - (1/n)*11^T)
                # This is a dense (n_group x n_group) matrix
                diag_term = (2.0 / n_group) * jnp.eye(n_group, dtype=jnp.float64)
                off_diag_term = (2.0 / (n_group * n_group)) * jnp.ones(
                    (n_group, n_group),
                    dtype=jnp.float64,
                )
                H_var = d[:, None] * (diag_term - off_diag_term) * d[None, :]

                # Add to JTJ for the group block (n_points- and 0.5-scaled, see above)
                JTJ = JTJ.at[start:end, start:end].add(
                    0.5 * var_lambda * H_var * n_points,
                )

                # Add variance cost to total
                group_var = jnp.var(group_params)
                total_cost += (
                    var_lambda
                    * float(jnp.where(jnp.isfinite(group_var), group_var, 0.0))
                    * n_points
                )
        return JTJ, JTr, total_cost

    def _gradient_norm_at(
        self,
        params: jnp.ndarray,
        JTJ: jnp.ndarray,
        JTr: jnp.ndarray,
        residual_sum_sq: float,
        n_points: int,
    ) -> float:
        """Norm of ``J^T r`` at ``params``, penalized and projected as for the step."""
        JTr = self._add_group_variance_terms(
            params, JTJ, JTr, residual_sum_sq, n_points
        )[1]
        return float(
            scaled_norm(project_gradient(params, JTr, self.normalized_bounds)[1])
        )

    def _gauss_newton_iteration(
        self,
        data_source: tuple[jnp.ndarray, jnp.ndarray],
        current_params: jnp.ndarray,
        trust_radius: float,
    ) -> dict[str, Any]:
        """Perform one complete Gauss-Newton iteration with J^T J accumulation.

        This method:
        1. Accumulates J^T J and J^T r across all data chunks
        2. Solves the trust region subproblem for the step
        3. Evaluates the new parameters and cost
        4. Updates trust region based on actual vs predicted reduction

        Parameters
        ----------
        data_source : tuple of array_like
            Full dataset as (x_data, y_data)
        current_params : array_like
            Current parameters in normalized space of shape (n_params,)
        trust_radius : float
            Current trust region radius

        Returns
        -------
        result : dict
            Iteration result with keys:
            - 'new_params': Updated parameters
            - 'new_cost': New cost value
            - 'step': Parameter step taken
            - 'actual_reduction': Actual cost reduction
            - 'predicted_reduction': Predicted cost reduction
            - 'trust_radius': Updated trust region radius
            - 'gradient_norm': Gradient norm ||J^T r||

        Notes
        -----
        Uses chunk-based accumulation (``_accumulate_pass``) for memory efficiency.
        Cost evaluation of the trial step dispatches between JAX scan (GPU/TPU)
        and Python loops (CPU) based on config.loop_strategy.
        """
        x_data, y_data = data_source
        n_points = len(x_data)

        # Reuse the pass at these exact parameters when Phase 2 already computed it.
        cache = self._pass_cache
        if cache is not None and np.array_equal(cache[0], np.asarray(current_params)):
            _, JTJ, JTr, total_cost = cache
        else:
            JTJ, JTr, total_cost = self._accumulate_pass(current_params, x_data, y_data)

        JTJ, JTr, total_cost = self._add_group_variance_terms(
            current_params, JTJ, JTr, total_cost, n_points
        )

        # Active set and projected gradient
        free, solve_JTr = project_gradient(current_params, JTr, self.normalized_bounds)
        gradient_norm = float(scaled_norm(solve_JTr))

        if free is None:
            solve_JTJ = JTJ
        else:
            # The step is solved over the free variables only (fixed ones get an
            # identity row so their step component is exactly 0).
            # The fixed rows' diagonal must be on the free curvature's scale: an
            # absolute 1.0 would dominate the solver's relative cutoff and zero
            # every free column of a small-valued problem.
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

        # Apply step to get new parameters
        new_params = current_params + step

        # Clip to bounds if available (important for constrained optimization)
        if self.normalized_bounds is not None:
            lb, ub = self.normalized_bounds
            unclipped = new_params
            new_params = jnp.clip(new_params, lb, ub)
            if free is not None or not bool(jnp.array_equal(new_params, unclipped)):
                # Predicted reduction must describe the step actually taken
                step = new_params - current_params
                predicted_reduction = jnp.maximum(
                    jnp.dot(JTr, step) - 0.5 * jnp.dot(step, JTJ @ step),
                    0.0,
                )

        # Evaluate cost at new parameters using optimized pre-compiled function
        # Avoids recompiling the computation inline
        new_cost = self._compute_cost_with_variance_regularization(
            new_params,
            x_data,
            y_data,
        )

        # Compute actual reduction
        actual_reduction = total_cost - new_cost

        # Update trust region based on reduction ratio.
        # actual_reduction is a full sum-of-squares reduction (||r||^2), while
        # predicted_reduction is for the 0.5*||r||^2 Gauss-Newton model. Halve
        # the actual side here so the ratio is ~1 for a good step (previously ~2,
        # which over-expanded / under-shrank the trust radius). Only the ratio is
        # rescaled; the stored actual_reduction stays full-SSR because the outer
        # loop reconstructs cost_before_step from it.
        if predicted_reduction > 0:
            reduction_ratio = (0.5 * actual_reduction) / predicted_reduction
        else:
            reduction_ratio = 0.0

        # Trust region update logic with recovery mechanism
        # Minimum and maximum trust radius bounds
        min_trust_radius = getattr(self.config, "min_trust_radius", 1e-8)
        max_trust_radius = getattr(self.config, "max_trust_radius", 1000.0)

        step_norm = float(jnp.linalg.norm(step))

        if reduction_ratio < 0.25:
            # Poor agreement: shrink trust region (use 0.5 instead of 0.25 for
            # less aggressive shrinkage)
            new_trust_radius = trust_radius * 0.5
            if actual_reduction <= 0:
                # Rejected: shrink relative to the step actually taken (as TRF
                # does). Halving a radius larger than ||step|| re-proposes the
                # identical step, and the stall reset then cycles forever.
                new_trust_radius = 0.5 * min(trust_radius, step_norm)

            # Recovery mechanism: if trust radius is very small but gradient is
            # large, the optimizer may be stuck. Reset to allow exploration.
            if new_trust_radius < min_trust_radius and gradient_norm > 1e-4:
                # Reset to gradient-scaled value for recovery
                new_trust_radius = min(
                    0.1 * gradient_norm / max(1.0, gradient_norm),
                    1.0,
                )
        elif reduction_ratio > 0.75 and step_norm >= 0.9 * trust_radius:
            # Good agreement and step at boundary: expand trust region
            new_trust_radius = min(trust_radius * 2.0, max_trust_radius)
        else:
            # Acceptable agreement: keep trust region
            new_trust_radius = trust_radius

        # Enforce minimum trust radius to prevent complete collapse
        new_trust_radius = max(new_trust_radius, min_trust_radius)

        return {
            "new_params": new_params,
            "new_cost": new_cost,
            "step": step,
            "actual_reduction": actual_reduction,
            "predicted_reduction": predicted_reduction,
            "trust_radius": new_trust_radius,
            "gradient_norm": gradient_norm,
            # A step cut off by the trust radius says nothing about convergence
            "step_at_boundary": step_norm >= 0.999 * trust_radius,
        }

    def _gn_iteration_with_retry(
        self,
        data_source: tuple[jnp.ndarray, jnp.ndarray],
        current_params: jnp.ndarray,
        trust_radius: float,
        best_params: jnp.ndarray,
        best_cost: float,
    ) -> tuple[dict[str, Any], float]:
        """Execute Gauss-Newton iteration with retry logic.

        Parameters
        ----------
        data_source : tuple of array_like
            Full dataset as (x_data, y_data).
        current_params : array_like
            Current parameters.
        trust_radius : float
            Current trust region radius.
        best_params : array_like
            Best parameters found so far (fallback).
        best_cost : float
            Best cost found so far (fallback).

        Returns
        -------
        iter_result : dict
            Iteration result dictionary.
        trust_radius : float
            Updated trust radius.
        """
        max_retries = getattr(self.config, "max_retries_per_batch", 0)

        for retry_attempt in range(max_retries + 1):
            try:
                iter_result = self._gauss_newton_iteration(
                    data_source,
                    current_params,
                    trust_radius,
                )
                new_params = iter_result["new_params"]
                new_cost = iter_result["new_cost"]

                # Validate results - if finite, return success
                if jnp.all(jnp.isfinite(new_params)) and jnp.isfinite(new_cost):
                    return iter_result, trust_radius

                # Non-finite results: retry or use fallback
                if retry_attempt < max_retries:
                    trust_radius *= 0.5
                    continue

                # Max retries exhausted: use best known params
                iter_result["new_params"] = best_params
                iter_result["new_cost"] = best_cost
                iter_result["gradient_norm"] = 0.0
                iter_result["actual_reduction"] = 0.0
                iter_result["retry_exhausted"] = True
                return iter_result, trust_radius

            except Exception as exc:
                # Only numerical failures are worth retrying with a smaller
                # radius. A TypeError / shape ValueError is deterministic: retrying
                # it (and then "falling back") only hides the bug, so let it reach
                # fit()'s Phase 2 failure handler, which surfaces it in the result.
                if not _is_transient_gn_error(exc):
                    raise
                if retry_attempt < max_retries:
                    trust_radius *= 0.5
                    continue

                # Max retries exhausted: check fault tolerance
                if not (
                    hasattr(self.config, "enable_fault_tolerance")
                    and self.config.enable_fault_tolerance
                ):
                    raise

                # Use best parameters as fallback. Log unconditionally: this
                # silently substituted the last-known-good point for a real
                # Gauss-Newton step with zero diagnostic trace before -- with
                # fault tolerance on (a real, documented opt-in), a genuine
                # bug anywhere in _gauss_newton_iteration would otherwise
                # produce a stalled/degraded fit with no indication why.
                _logger.warning(
                    f"_gauss_newton_iteration raised {type(exc).__name__}: "
                    f"{exc} after {max_retries} retries; falling back to "
                    "best known parameters for this iteration "
                    "(config.enable_fault_tolerance=True).",
                )
                iter_result = {
                    "new_params": best_params,
                    "new_cost": best_cost,
                    "gradient_norm": 0.0,
                    "actual_reduction": 0.0,
                    "trust_radius": trust_radius,
                    "retry_exhausted": True,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                return iter_result, trust_radius

        # Should not reach here, but provide fallback
        iter_result = {
            "new_params": best_params,
            "new_cost": best_cost,
            "gradient_norm": 0.0,
            "actual_reduction": 0.0,
            "trust_radius": trust_radius,
            "retry_exhausted": True,
        }
        return iter_result, trust_radius

    def _should_save_checkpoint(self, iteration: int) -> bool:
        """Check if checkpoint should be saved at this iteration.

        Parameters
        ----------
        iteration : int
            Current iteration number (0-indexed).

        Returns
        -------
        should_save : bool
            True if checkpoint should be saved.
        """
        if not getattr(self.config, "enable_checkpoints", False):
            return False
        if not getattr(self.config, "checkpoint_dir", None):
            return False
        frequency = getattr(self.config, "checkpoint_frequency", 0)
        if frequency <= 0:
            return False
        return (iteration + 1) % frequency == 0

    def _run_phase2_gauss_newton(
        self,
        data_source: tuple[jnp.ndarray, jnp.ndarray],
        initial_params: jnp.ndarray,
        verbose: int | None = None,
    ) -> dict[str, Any]:
        """Run Phase 2 (see :meth:`_run_phase2_loop`); ``verbose`` caps ``config.verbose``.

        Requires Phase 0 (:meth:`_setup_normalization`) of the same fit: the compiled
        Jacobian and cost functions bake in model state read when it ran, and
        :meth:`fit` re-runs it on every call.
        """
        try:
            return self._run_phase2_loop(data_source, initial_params, verbose)
        finally:
            self._pass_cache = None  # data-specific; never outlive the run
            self._normal_eq = None  # bakes in model state read at trace time

    def _run_phase2_loop(
        self,
        data_source: tuple[jnp.ndarray, jnp.ndarray],
        initial_params: jnp.ndarray,
        verbose: int | None = None,
    ) -> dict[str, Any]:
        """Run Phase 2 streaming Gauss-Newton optimization.

        This is the main Phase 2 loop that iterates Gauss-Newton steps until
        convergence or maximum iterations.

        Parameters
        ----------
        data_source : tuple of array_like
            Full dataset as (x_data, y_data)
        initial_params : array_like
            Starting parameters in normalized space (from Phase 1)
        verbose : int, optional
            Verbosity level. ``None`` uses ``config.verbose``; otherwise the
            smaller of this value and ``config.verbose`` is used.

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

        Notes
        -----
        Convergence criteria:
        - Gradient norm < gauss_newton_tol
        - Cost change < gauss_newton_tol
        - Maximum iterations reached
        """
        current_params = initial_params
        validate_group_variance_bounds(self.config, len(current_params))
        trust_radius = self.config.trust_region_initial

        # Track best parameters. best_cost is seeded with the actual initial
        # cost once it's computed below (not left at inf) so that a
        # retry-exhaustion fallback on iteration 0 -- before any GN step is
        # ever accepted -- reports the real starting cost instead of inf.
        best_params = current_params
        best_cost = jnp.inf
        prev_cost = jnp.inf

        # Store final J^T J and residual sum for Phase 3
        # Initialize with JTJ at initial params (in case no steps accepted)
        x_data, y_data = data_source
        chunk_size = self.config.chunk_size
        n_points = len(x_data)

        # Get verbosity from config or default to 1 for progress output
        config_verbose = getattr(self.config, "verbose", 1)
        verbose = config_verbose if verbose is None else min(verbose, config_verbose)
        log_frequency = getattr(
            self.config,
            "log_frequency",
            1,
        )  # Log every N iterations

        # Compute initial JTJ with progress reporting
        n_chunks = (n_points + chunk_size - 1) // chunk_size
        init_start_time = time.time()
        if verbose >= 1:
            print(
                f"  Computing initial JTJ ({n_chunks} chunks, {n_points:,} points)...",
            )

        def _report_init_progress(chunk_idx: int, n_chunks: int) -> None:
            # Every 10% of chunks and on the last chunk
            if verbose >= 1 and (
                (chunk_idx + 1) % max(1, n_chunks // 10) == 0
                or (chunk_idx + 1) == n_chunks
            ):
                elapsed = time.time() - init_start_time
                pct = (chunk_idx + 1) / n_chunks * 100
                print(
                    f"  Initial JTJ: {chunk_idx + 1}/{n_chunks} chunks "
                    f"({pct:.0f}%), elapsed={elapsed:.1f}s",
                )

        # progress callback only; _accumulate_pass always uses the chunk loop
        final_JTJ, init_JTr, final_residual_sum_sq = self._accumulate_pass(
            current_params, x_data, y_data, on_chunk=_report_init_progress
        )
        self._pass_cache = (
            np.asarray(current_params),
            final_JTJ,
            init_JTr,
            final_residual_sum_sq,
        )
        final_JTr = init_JTr

        if verbose >= 1:
            init_elapsed = time.time() - init_start_time
            print(
                f"  Initial JTJ complete: cost={final_residual_sum_sq:.6e}, time={init_elapsed:.1f}s",
            )

        # Seed best_cost from the initial cost (see comment above best_cost's
        # declaration) now that it's been computed. Must use the SAME cost
        # definition new_cost uses below (_compute_cost_with_variance_regularization,
        # i.e. SSR + group-variance penalty when enabled) -- seeding from the
        # data-only final_residual_sum_sq left the penalty term out, making
        # the seed artificially low whenever enable_group_variance_regularization
        # is set, so `new_cost < best_cost` could never fire and Phase 2 would
        # silently return the unoptimized starting point while still reporting
        # convergence.
        best_cost = (
            float(
                self._compute_cost_with_variance_regularization(
                    current_params,
                    x_data,
                    y_data,
                ),
            )
            if self.config.enable_group_variance_regularization
            else float(final_residual_sum_sq)
        )

        # Gauss-Newton loop
        # Initialize stall detection counter
        self._consecutive_rejections = 0

        # SSR at float64 rounding level of y: an exact (noise-free) fit sits
        # here, where neither relative test below can resolve progress.
        cost_floor = (10 * np.finfo(np.float64).eps) ** 2 * float(jnp.sum(y_data**2))
        # A zero data residual does not end the fit while the group penalty is
        # still non-zero: test the penalized cost then.
        penalty_active = bool(
            self.config.enable_group_variance_regularization
            and self.config.group_variance_indices
        )

        def _stopped_by_callback(iterations: int, gradient_norm: float) -> dict:
            self.phase_history.append(
                {
                    "phase": 2,
                    "name": "gauss_newton",
                    "iterations": iterations,
                    "final_cost": best_cost,
                    "best_cost": best_cost,
                    "convergence_reason": CALLBACK_STOP_MESSAGE,
                    "gradient_norm": gradient_norm,
                    "timestamp": time.time(),
                }
            )
            # final_JTJ is at current_params, the last accepted (== best) point.
            return {
                "final_params": best_params,
                "best_params": best_params,
                "best_cost": best_cost,
                "final_cost": best_cost,
                "iterations": iterations,
                "convergence_reason": CALLBACK_STOP_MESSAGE,
                "gradient_norm": gradient_norm,
                "JTJ_final": final_JTJ,
                "residual_sum_sq": final_residual_sum_sq,
            }

        if self._stop_requested:  # stopped during Phase 1
            return _stopped_by_callback(
                0,
                self._gradient_norm_at(
                    current_params,
                    final_JTJ,
                    init_JTr,
                    final_residual_sum_sq,
                    n_points,
                ),
            )

        last_gn_error: str | None = None
        for iteration in range(self.config.gauss_newton_max_iterations):
            iter_start_time = time.time()

            # Perform one Gauss-Newton iteration with retry logic
            iter_result, retry_trust_radius = self._gn_iteration_with_retry(
                data_source,
                current_params,
                trust_radius,
                best_params,
                best_cost,
            )

            # Extract results
            new_params = iter_result["new_params"]
            new_cost = iter_result["new_cost"]
            gradient_norm = iter_result["gradient_norm"]
            actual_reduction = iter_result["actual_reduction"]
            # retry_exhausted marks a numerical-failure fallback: gradient_norm
            # and actual_reduction are sentinel 0.0 values, not real measurements,
            # so they must not be read as "converged" below.
            retry_exhausted = iter_result.get("retry_exhausted", False)
            if iter_result.get("error"):
                last_gn_error = iter_result["error"]
            # On retry exhaustion, iter_result["trust_radius"] is whatever the
            # LAST FAILED _gauss_newton_iteration call computed internally
            # (its recovery-reset logic can bump the radius back up in
            # response to a non-finite step). retry_trust_radius is the
            # correctly halved-per-retry value _gn_iteration_with_retry
            # tracked; use it instead so a numerical failure can't widen the
            # trust radius right before the next attempt.
            trust_radius = (
                retry_trust_radius if retry_exhausted else iter_result["trust_radius"]
            )
            iter_time = time.time() - iter_start_time

            # Progress logging for Phase 2 iterations
            if verbose >= 1 and (iteration + 1) % log_frequency == 0:
                print(
                    f"  GN iter {iteration + 1}/{self.config.gauss_newton_max_iterations}: "
                    f"cost={new_cost:.6e}, grad_norm={gradient_norm:.6e}, "
                    f"reduction={actual_reduction:.6e}, Δ={trust_radius:.4f}, "
                    f"time={iter_time:.1f}s",
                )

            # Update best parameters
            if new_cost < best_cost:
                best_cost = new_cost
                best_params = new_params

            # Track global best
            if new_cost < self.best_cost_global:
                self.best_cost_global = new_cost
                self.best_params_global = new_params

            # Accept step if cost decreased
            # Save cost before step for convergence check. actual_reduction is
            # cost(current_params) - new_cost for every iteration (accepted or
            # rejected), so this recovers the pre-step cost even before the
            # first accepted step (when prev_cost is still inf). Using new_cost
            # alone here made a rejected first iteration compare new_cost
            # against itself, reporting a false "Cost change below tolerance".
            cost_before_step = (
                prev_cost if jnp.isfinite(prev_cost) else new_cost + actual_reduction
            )

            if actual_reduction > 0:
                current_params = new_params
                prev_cost = new_cost
                self._consecutive_rejections = 0  # Reset rejection counter on success

                # Recompute J^T J at new params for Phase 3
                # This ensures we have J^T J at the final parameters.
                x_data, y_data = data_source

                final_JTJ, final_JTr, final_residual_sum_sq = self._accumulate_pass(
                    current_params, x_data, y_data
                )
                self._pass_cache = (
                    np.asarray(current_params),
                    final_JTJ,
                    final_JTr,
                    final_residual_sum_sq,
                )
            else:
                # Step rejected - trust radius is already updated in
                # _gauss_newton_iteration, no need to shrink again here.
                # Track consecutive rejections for stall detection.
                consecutive_rejections = getattr(self, "_consecutive_rejections", 0) + 1
                self._consecutive_rejections = consecutive_rejections

                # Stall detection: if many consecutive rejections with large
                # gradient, the optimizer is stuck. Reset trust radius.
                # On a retry_exhausted iteration, gradient_norm is a 0.0
                # sentinel (not a real measurement, see the convergence-check
                # comment below), so `gradient_norm > 1e-4` can never be true
                # and this reset could never fire for repeated numerical
                # failures -- consecutive_rejections would grow without bound
                # and the trust radius would stay permanently locked. Skip
                # the (meaningless, in that case) gradient check instead.
                should_reset_for_stall = consecutive_rejections >= 10 and (
                    retry_exhausted or gradient_norm > 1e-4
                )
                if should_reset_for_stall:
                    # Not after non-finite trials: trust_region_initial is the
                    # radius that produced them, so keep the shrunk radius.
                    if not retry_exhausted:
                        trust_radius = self.config.trust_region_initial
                    self._consecutive_rejections = 0
                    if verbose >= 1:
                        print(
                            f"  Stall detected: resetting trust radius to "
                            f"{trust_radius:.4f}",
                        )

            # The tests below and the report describe the point this iteration
            # ended at: not an accepted step's start, nor the retry-exhaustion
            # 0.0 sentinel.
            if actual_reduction > 0 or retry_exhausted:
                gradient_norm = self._gradient_norm_at(
                    current_params,
                    final_JTJ,
                    final_JTr,
                    final_residual_sum_sq,
                    n_points,
                )

            # Progress callback (no-op if fit() wasn't given one) with the point
            # this iteration ended at, as TRF: never a rejected trial, so params,
            # cost and gradient agree.
            cb_iteration = self._callback_iter_offset + iteration + 1
            # SSR plus any group-variance penalty
            held_cost = (
                new_cost
                if actual_reduction > 0
                else self._add_group_variance_terms(
                    current_params,
                    final_JTJ,
                    final_JTr,
                    final_residual_sum_sq,
                    n_points,
                )[2]
            )
            self._invoke_fit_callback(
                current_params,
                self._callback_cost(
                    current_params,
                    x_data,
                    y_data,
                    cb_iteration,
                    0.5 * held_cost,
                    is_half_ssr=not self._has_group_penalty(),
                ),
                cb_iteration,
                phase=2,
                gradient_norm=gradient_norm,
            )

            # Save checkpoint periodically if enabled (after the accept/reject
            # update, so it holds the point this iteration ended at)
            if self._should_save_checkpoint(iteration):
                checkpoint_path = (
                    Path(self.config.checkpoint_dir)
                    / f"checkpoint_phase2_iter{iteration + 1}.h5"
                )
                self.current_phase = 2
                self.normalized_params = current_params
                self._save_checkpoint(checkpoint_path)

            # After the accept/reject update, so final_JTJ matches best_params.
            if self._stop_requested:
                return _stopped_by_callback(iteration + 1, gradient_norm)

            # Check convergence: gradient norm (skip on a retry-exhaustion
            # fallback, where gradient_norm is a 0.0 sentinel, not a real value)
            # The absolute tolerance is capped by the problem's own scale
            # (||J||*||r||) so a small-valued y cannot satisfy it at the start.
            # sqrt(tr) * sqrt(SSR), not sqrt(tr * SSR): the product underflows
            # for y ~ 1e-100 although each factor is representable.
            gradient_scale = min(
                1.0,
                float(jnp.sqrt(jnp.trace(final_JTJ)))
                * float(np.sqrt(final_residual_sum_sq)),
            )
            # <= so an exactly-zero residual (scale 0, gradient 0) converges.
            if not retry_exhausted and (
                gradient_norm <= self.config.gauss_newton_tol * gradient_scale
                or float(best_cost if penalty_active else final_residual_sum_sq)
                <= cost_floor
            ):
                # Record Phase 2 completion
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
                self.phase_history.append(phase_record)

                # Return the best accepted point, not the last trial point: a
                # rejected final step leaves new_params worse than best_params.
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
                }

            # Check convergence: cost change (compare to cost before this step)
            cost_change = abs(cost_before_step - new_cost)
            relative_change = cost_change / max(
                abs(cost_before_step), float(np.finfo(np.float64).tiny)
            )

            if (
                not retry_exhausted
                and not iter_result.get("step_at_boundary", False)
                and relative_change < self.config.gauss_newton_tol
                # Keep iterating while still far from first-order stationary
                and self._relative_gradient(
                    current_params,
                    final_JTJ,
                    final_JTr,
                    final_residual_sum_sq,
                    len(data_source[0]),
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
                self.phase_history.append(phase_record)

                # Return the best accepted point, not the last trial point: a
                # rejected final step leaves new_params worse than best_params.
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
                }

        # Maximum iterations reached.
        # final_params is best_params, so final_cost must match best_cost. Using
        # prev_cost here returned inf when every step was rejected (prev_cost is
        # only assigned on an accepted step); fall back to the finite initial
        # residual sum of squares in the degenerate all-rejected case.
        reported_final_cost = (
            best_cost if jnp.isfinite(best_cost) else final_residual_sum_sq
        )
        relative_gradient = self._relative_gradient(
            current_params,
            final_JTJ,
            final_JTr,
            final_residual_sum_sq,
            len(data_source[0]),
        )
        phase_record = {
            "phase": 2,
            "name": "gauss_newton",
            "iterations": self.config.gauss_newton_max_iterations,
            "final_cost": reported_final_cost,
            "best_cost": best_cost,
            "convergence_reason": "Maximum iterations reached",
            "gradient_norm": gradient_norm,
            "timestamp": time.time(),
            "last_error": last_gn_error,
            "relative_gradient": relative_gradient,
        }
        self.phase_history.append(phase_record)

        return {
            "last_error": last_gn_error,
            "relative_gradient": relative_gradient,
            "final_params": best_params,  # Use best, not current
            "best_params": best_params,
            "best_cost": best_cost,
            "final_cost": reported_final_cost,
            "iterations": self.config.gauss_newton_max_iterations,
            "convergence_reason": "Maximum iterations reached",
            "gradient_norm": gradient_norm,
            "JTJ_final": final_JTJ,
            "residual_sum_sq": final_residual_sum_sq,
        }

    def _denormalize_params(self, normalized_params: jnp.ndarray) -> jnp.ndarray:
        """Denormalize parameters back to original space.

        This method uses the stored normalizer to transform parameters from
        normalized space (used during optimization) back to the original
        parameter space for final results.

        Parameters
        ----------
        normalized_params : array_like
            Parameters in normalized space of shape (n_params,)

        Returns
        -------
        params_original : array_like
            Parameters in original space of shape (n_params,)

        Notes
        -----
        Uses the normalizer.denormalize() method which implements the exact
        inverse of the normalization transform applied in Phase 0.

        Examples
        --------
        >>> # After optimization completes
        >>> normalized_result = jnp.array([0.6, 0.7])
        >>> original_result = optimizer._denormalize_params(normalized_result)
        """
        if self.normalizer is None:
            raise RuntimeError(
                "Normalizer not initialized. Call _setup_normalization first.",
            )

        return self.normalizer.denormalize(normalized_params)

    def _compute_normalized_covariance(self, JTJ: jnp.ndarray) -> jnp.ndarray:
        """Compute covariance matrix in normalized space from J^T J.

        The covariance is the (unit-variance) pseudo-inverse of the Hessian
        approximation: Cov_norm = pinv(J^T J), via
        :func:`nlsq.core.covariance.pcov_from_normal` on the unit-diagonal
        equilibrated J^T J (eigen-directions above ``p*eps*lambda_max``; dropped directions give zero rows and columns, so a
        partially rank-deficient J^T J still gives a finite matrix).

        Parameters
        ----------
        JTJ : array_like
            Accumulated J^T J matrix from Phase 2 of shape (n_params, n_params)

        Returns
        -------
        cov_norm : array_like
            Covariance matrix in normalized space of shape (n_params, n_params).
            All ``inf`` (after one ``OptimizeWarning``) when no direction survives the
            cutoff or J^T J or the result is non-finite.
        """
        # pcov_from_normal equilibrates internally for the rank cutoff and, when
        # the equilibrated matrix is still singular, returns the Moore-Penrose
        # pseudo-inverse of J^T J itself (a pre-scaling here changed that
        # pseudo-inverse for collinear columns of unequal norm).
        JTJ = np.asarray(JTJ)
        cov, _ = pcov_from_normal(
            JTJ,
            0.0,  # unused: absolute_sigma=True leaves the variance to the caller
            JTJ.shape[0] + 1,
            JTJ.shape[0],
            absolute_sigma=True,
            cond_warn=False,
        )
        return jnp.asarray(cov)

    def _compute_original_covariance(self, JTJ: jnp.ndarray) -> jnp.ndarray:
        """Covariance in ORIGINAL parameter space: pinv of the un-normalized J^T J.

        ``p = D q + o`` gives ``H_orig = D^-1 H_norm D^-1``. A pseudo-inverse is not
        congruence-invariant, so for a rank-deficient ``H`` the inverse must be taken
        in the coordinates the user sees (``pinv(H_norm)`` rescaled by ``D`` is a
        different matrix). Full-rank ``H`` gives the same result as
        ``D pinv(H_norm) D``. Falls back to that route if the un-normalization is not
        finite.
        """
        if self.normalization_jacobian is None:
            raise RuntimeError(
                "Normalization Jacobian not available. Call _setup_normalization first.",
            )
        scales = np.asarray(jnp.diag(self.normalization_jacobian), dtype=float)
        H = np.asarray(JTJ, dtype=float)
        if np.all(np.isfinite(scales) & (scales > 0)):
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                H_orig = (H / scales[:, None]) / scales[None, :]
            if np.isfinite(H_orig).all():
                return self._compute_normalized_covariance(H_orig)
        return self._transform_covariance(self._compute_normalized_covariance(JTJ))

    def _transform_covariance(self, cov_norm: jnp.ndarray) -> jnp.ndarray:
        """Transform covariance from normalized to original parameter space.

        Uses the chain rule for covariance transformation:
        Cov_orig = D @ Cov_norm @ D^T

        where D is the denormalization Jacobian (stored in Phase 0).

        For our diagonal normalization (element-wise scaling), D is diagonal:
        D = diag(scales)

        This simplifies to:
        Cov_orig[i,j] = scale_i * scale_j * Cov_norm[i,j]

        Parameters
        ----------
        cov_norm : array_like
            Covariance matrix in normalized space of shape (n_params, n_params)

        Returns
        -------
        cov_orig : array_like
            Covariance matrix in original space of shape (n_params, n_params)

        Notes
        -----
        The transformation preserves:
        - Symmetry: Cov_orig is symmetric if Cov_norm is symmetric
        - Positive semi-definiteness: Eigenvalues remain non-negative
        - Shape: (n_params, n_params)

        Mathematical derivation:
        Let p_orig = denormalize(p_norm) = D @ p_norm + offset
        Then Jacobian of denormalization is D (constant, diagonal)
        By chain rule: Cov(p_orig) = D @ Cov(p_norm) @ D^T
        """
        if self.normalization_jacobian is None:
            raise RuntimeError(
                "Normalization Jacobian not available. Call _setup_normalization first.",
            )

        # Get denormalization Jacobian (diagonal matrix with scales)
        D = self.normalization_jacobian

        # Cov_orig = D @ Cov_norm @ D^T for diagonal D, as two sequential row/column
        # scalings (no D_i*D_j product, which can overflow, and no 0 * inf from a
        # dense matmul when Cov_norm is the all-inf fallback)
        scales = jnp.diag(D)
        cov_orig = (cov_norm * scales[:, None]) * scales[None, :]

        # Ensure symmetry (should be preserved, but enforce for numerical stability);
        # halve before adding so a large cov_orig cannot overflow
        cov_orig = 0.5 * cov_orig + 0.5 * cov_orig.T

        return cov_orig

    def _apply_residual_variance(
        self,
        cov_orig: jnp.ndarray,
        residual_sum_sq: float,
        n_points: int,
    ) -> tuple[jnp.ndarray, float]:
        """Apply residual variance scaling to covariance matrix.

        Scales the covariance by the residual variance estimate:
        sigma^2 = residual_sum_sq / (n - p)
        Cov_final = sigma^2 * Cov_orig

        This provides the final covariance estimate accounting for the
        goodness-of-fit of the model to the data.

        Parameters
        ----------
        cov_orig : array_like
            Covariance matrix in original space (before variance scaling)
            of shape (n_params, n_params)
        residual_sum_sq : float
            Total sum of squared residuals from Phase 2
        n_points : int
            Total number of data points

        Returns
        -------
        cov_final : array_like
            Final scaled covariance matrix of shape (n_params, n_params)
        sigma_sq : float
            Residual variance estimate (sigma^2)

        Notes
        -----
        The residual variance is computed as:
        sigma^2 = sum(residuals^2) / (n - p)

        where n is the number of data points and p is the number of parameters.
        This is an unbiased estimator of the error variance.

        Special cases:
        - If n <= p: sigma^2 set to infinity (covariance undefined)
        - If residual_sum_sq = 0: Perfect fit, sigma^2 = 0

        This matches scipy.optimize.curve_fit behavior when absolute_sigma=False.
        """
        n_params = cov_orig.shape[0]

        # Compute degrees of freedom
        dof = n_points - n_params

        if dof <= 0:
            # Not enough data points to estimate variance
            # Set to infinity (covariance undefined)
            sigma_sq = jnp.inf
            cov_final = jnp.full_like(cov_orig, jnp.inf)
        else:
            # Compute residual variance
            sigma_sq = residual_sum_sq / dof

            # Scale covariance by residual variance
            cov_final = sigma_sq * cov_orig

        return cov_final, float(sigma_sq)

    def _compute_standard_errors(self, pcov: jnp.ndarray) -> jnp.ndarray:
        """Compute standard errors from covariance matrix diagonal.

        Standard errors are the square root of the diagonal elements of
        the covariance matrix:
        perr[i] = sqrt(pcov[i, i])

        Parameters
        ----------
        pcov : array_like
            Covariance matrix of shape (n_params, n_params)

        Returns
        -------
        perr : array_like
            Standard errors of shape (n_params,)

        Notes
        -----
        Standard errors represent the uncertainty in each parameter estimate
        (1-sigma confidence interval).

        Special cases:
        - If pcov[i,i] < 0: Sets perr[i] = NaN (indicates numerical issues)
        - If pcov[i,i] = inf: Sets perr[i] = inf (undefined uncertainty)

        The standard errors can be used to compute confidence intervals:
        95% CI: param ± 1.96 * perr
        """
        # Extract diagonal elements
        variances = jnp.diag(pcov)

        # Compute standard errors (sqrt of variances)
        # Handle negative variances by setting to NaN
        perr = jnp.where(variances >= 0, jnp.sqrt(variances), jnp.nan)

        return perr

    def _run_phase3_finalize(
        self,
        optimized_params_normalized: jnp.ndarray,
        JTJ_final: jnp.ndarray,
        residual_sum_sq: float,
        n_points: int,
        absolute_sigma: bool = False,
    ) -> dict[str, Any]:
        """Run Phase 3: Denormalization and covariance transform.

        This is the final phase that:
        1. Denormalizes optimized parameters to original space
        2. Computes covariance in normalized space from J^T J
        3. Transforms covariance to original space
        4. Applies residual variance scaling
        5. Computes standard errors

        Parameters
        ----------
        optimized_params_normalized : array_like
            Optimized parameters in normalized space from Phase 2
        JTJ_final : array_like
            Final accumulated J^T J matrix from Phase 2
        residual_sum_sq : float
            Total sum of squared residuals
        n_points : int
            Total number of data points
        absolute_sigma : bool, default=False
            If True the data weights are absolute (sigma=1 here, as no sigma is
            supported), so the covariance is not scaled by the residual
            variance -- same as ``scipy.optimize.curve_fit``.

        Returns
        -------
        result : dict
            Phase 3 result with keys:
            - 'popt': Optimized parameters in original space
            - 'pcov': Full covariance matrix in original space
            - 'perr': Standard errors (1-sigma)
            - 'sigma_sq': Residual variance estimate
            - 'diagnostics': Phase 3 diagnostics

        Notes
        -----
        This method orchestrates all Phase 3 operations to produce
        final results compatible with scipy.optimize.curve_fit:
        - popt: Optimized parameters
        - pcov: Covariance matrix for uncertainty analysis
        - perr: Standard errors (not returned by scipy but useful)

        The covariance transformation follows:
        1. H_orig = D^-1 J^T J D^-1  [un-normalize J^T J]
        2. Cov_orig = pinv(H_orig)  [in original space]
        3. Cov_final = sigma^2 * Cov_orig  [scale by residual variance]
        """
        phase_start = time.time()

        # Step 1: Denormalize parameters to original space
        popt = self._denormalize_params(optimized_params_normalized)

        # Steps 2-3: covariance in original space, from the pseudo-inverse of the
        # un-normalized J^T J (all-inf + one OptimizeWarning if J^T J is degenerate
        # or non-finite)
        cov_orig = self._compute_original_covariance(JTJ_final)
        degenerate = bool(jnp.isinf(cov_orig).any())

        # Step 4: Apply residual variance scaling
        if absolute_sigma:
            pcov, sigma_sq = cov_orig, 1.0
        else:
            pcov, sigma_sq = self._apply_residual_variance(
                cov_orig,
                residual_sum_sq,
                n_points,
            )
        if degenerate:
            # keep the all-inf fallback (inf * sigma^2 would be NaN for a perfect fit)
            pcov = cov_orig
        elif not bool(jnp.isfinite(pcov).all()):
            # n_points <= n_params, or the scaled covariance overflowed
            pcov = jnp.full_like(pcov, jnp.inf)
            warn_not_estimated()

        # Step 5: Compute standard errors
        perr = self._compute_standard_errors(pcov)

        # Record Phase 3 completion
        phase_duration = time.time() - phase_start
        phase_record = {
            "phase": 3,
            "name": "denormalization_covariance",
            "duration": phase_duration,
            "sigma_sq": sigma_sq,
            "cov_condition": float(jnp.linalg.cond(pcov))
            if jnp.isfinite(pcov).all()
            else jnp.inf,
            "timestamp": time.time(),
        }
        self.phase_history.append(phase_record)

        return {
            "popt": popt,
            "pcov": pcov,
            "perr": perr,
            "sigma_sq": sigma_sq,
            "diagnostics": phase_record,
        }

    def _validate_numerics(
        self,
        params: jnp.ndarray,
        loss: float | None = None,
        gradients: jnp.ndarray | None = None,
        context: str = "",
    ) -> bool:
        """Validate numerical stability of parameters, loss, and gradients.

        Parameters
        ----------
        params : array_like
            Parameters to validate
        loss : float, optional
            Loss value to validate
        gradients : array_like, optional
            Gradient values to validate
        context : str, optional
            Context string for error messages

        Returns
        -------
        is_valid : bool
            True if all values are finite, False otherwise

        Raises
        ------
        ValueError
            If validate_numerics is enabled and non-finite values detected
        """
        if (
            not hasattr(self.config, "validate_numerics")
            or not self.config.validate_numerics
        ):
            return True

        # Check parameters
        if not jnp.all(jnp.isfinite(params)):
            if (
                hasattr(self.config, "enable_fault_tolerance")
                and self.config.enable_fault_tolerance
            ):
                # Log warning but continue
                return False
            raise ValueError(f"NaN/Inf detected in parameters {context}")

        # Check loss
        if loss is not None and not jnp.isfinite(loss):
            if (
                hasattr(self.config, "enable_fault_tolerance")
                and self.config.enable_fault_tolerance
            ):
                return False
            raise ValueError(f"NaN/Inf detected in loss {context}")

        # Check gradients
        if gradients is not None and not jnp.all(jnp.isfinite(gradients)):
            if (
                hasattr(self.config, "enable_fault_tolerance")
                and self.config.enable_fault_tolerance
            ):
                return False
            raise ValueError(f"NaN/Inf detected in gradients {context}")

        return True

    def _get_checkpoint_manager(self):
        """Get or create the checkpoint manager (lazy initialization).

        Returns
        -------
        CheckpointManager
            The checkpoint manager instance.
        """
        if self._checkpoint_manager is None:
            if "CheckpointManager" not in _lazy_imports:
                from nlsq.streaming.phases.checkpoint import CheckpointManager

                _lazy_imports["CheckpointManager"] = CheckpointManager
            self._checkpoint_manager = _lazy_imports["CheckpointManager"](self.config)
        return self._checkpoint_manager

    def _create_checkpoint_state(self):
        """Create a CheckpointState from current optimizer state.

        Returns
        -------
        CheckpointState
            State container with all optimizer state for checkpointing.
        """
        from nlsq.streaming.phases.checkpoint import CheckpointState

        return CheckpointState(
            current_phase=self.current_phase,
            normalized_params=self.normalized_params,
            phase1_optimizer_state=self.phase1_optimizer_state,
            phase2_JTJ_accumulator=self.phase2_JTJ_accumulator,
            phase2_JTr_accumulator=self.phase2_JTr_accumulator,
            best_params_global=self.best_params_global,
            best_cost_global=self.best_cost_global,
            phase_history=self.phase_history,
            normalizer=self.normalizer,
            tournament_selector=self.tournament_selector,
            multistart_candidates=self.multistart_candidates,
        )

    def _restore_from_checkpoint_state(self, state) -> None:
        """Restore optimizer state from a CheckpointState.

        Parameters
        ----------
        state : CheckpointState
            State container to restore from.
        """
        self.current_phase = state.current_phase
        self.normalized_params = state.normalized_params
        self.phase1_optimizer_state = state.phase1_optimizer_state
        self.phase2_JTJ_accumulator = state.phase2_JTJ_accumulator
        self.phase2_JTr_accumulator = state.phase2_JTr_accumulator
        self.best_params_global = state.best_params_global
        self.best_cost_global = state.best_cost_global
        self.phase_history = state.phase_history
        # Note: normalizer is NOT restored from checkpoint - recreated in _setup_normalization
        if state.tournament_selector is not None:
            self.tournament_selector = state.tournament_selector
        if state.multistart_candidates is not None:
            self.multistart_candidates = state.multistart_candidates

    def _save_checkpoint(self, checkpoint_path: str | Path) -> None:
        """Save checkpoint with phase-specific state to HDF5 file.

        Parameters
        ----------
        checkpoint_path : str or Path
            Path to checkpoint file (.h5)

        Notes
        -----
        Checkpoint format version 3.0 includes:
        - current_phase: Current phase number
        - normalized_params: Parameters in normalized space
        - phase1_optimizer_state: Optax L-BFGS state (history + params)
        - phase2_jtj_accumulator: Accumulated J^T J matrix
        - phase2_jtr_accumulator: Accumulated J^T r vector
        - best_params_global: Best parameters found globally
        - best_cost_global: Best cost value globally
        - phase_history: Complete phase history
        """
        # A checkpoint failure must never abort or degrade the fit itself.
        try:
            manager = self._get_checkpoint_manager()
            state = self._create_checkpoint_state()
            manager.save(checkpoint_path, state)
        except Exception as exc:
            _logger.warning(f"Checkpoint save to {checkpoint_path} failed: {exc!r}")

    def _load_checkpoint(self, checkpoint_path: str | Path) -> None:
        """Load checkpoint and restore phase-specific state.

        Parameters
        ----------
        checkpoint_path : str or Path
            Path to checkpoint file (.h5)

        Raises
        ------
        FileNotFoundError
            If checkpoint file does not exist
        ValueError
            If checkpoint version is incompatible
        """
        manager = self._get_checkpoint_manager()

        # Create GlobalOptimizationConfig for tournament reconstruction if needed
        global_config = None
        if self.config.enable_multistart:
            global_config = GlobalOptimizationConfig(
                n_starts=self.config.n_starts,
                elimination_rounds=self.config.elimination_rounds,
                elimination_fraction=self.config.elimination_fraction,
                batches_per_round=self.config.batches_per_round,
            )

        state = manager.load(checkpoint_path, global_config)
        self._restore_from_checkpoint_state(state)

    def _effective_verbose(self) -> int:
        """``config.verbose`` capped by the active ``fit(verbose=...)`` call, if any."""
        fit_verbose = getattr(self, "_fit_verbose", None)
        config_verbose = self.config.verbose
        return (
            config_verbose if fit_verbose is None else min(fit_verbose, config_verbose)
        )

    def fit(
        self,
        data_source: Any,
        func: Callable,
        p0: jnp.ndarray,
        bounds: tuple[jnp.ndarray, jnp.ndarray] | None = None,
        sigma: jnp.ndarray | None = None,
        absolute_sigma: bool = False,
        callback: Callable | None = None,
        verbose: int = 1,
    ) -> dict[str, Any]:
        """Fit model parameters using four-phase hybrid optimization.

        This method orchestrates all four phases:
        - Phase 0: Setup normalization
        - Phase 1: L-BFGS warmup
        - Phase 2: Streaming Gauss-Newton
        - Phase 3: Denormalization and covariance

        Parameters
        ----------
        data_source : tuple
            ``(x_data, y_data)`` arrays with a one-dimensional ``y_data`` (or one
            column). Generators and HDF5 paths raise ``NotImplementedError``; use
            ``nlsq.curve_fit_large`` for out-of-core data.
        func : Callable
            Model function with signature: ``func(x, *params) -> predictions``
        p0 : array_like
            Initial parameter guess of shape (n_params,)
        bounds : tuple of array_like or scipy.optimize.Bounds, optional
            Parameter bounds as (lb, ub); real-valued
        sigma : array_like, optional
            Uncertainties in y_data for weighted least squares. Must be
            ``None``: any other value raises ``NotImplementedError``.
        absolute_sigma : bool, default=False
            If True, sigma is used in absolute sense (pcov not scaled)
        callback : Callable, optional
            ``callback(iteration, cost, params, info)`` as for ``curve_fit``,
            called every config.callback_frequency iterations (see
            :meth:`_invoke_fit_callback`); raise ``StopOptimization`` (or ``StopIteration``) to stop.
            The legacy ``callback(params, loss, iteration)`` form is not
            supported and raises ``TypeError`` before any work is done.
        verbose : int, default=1
            Verbosity level (0=silent, 1=progress, 2=debug)

        Returns
        -------
        result : dict
            Optimization result dictionary with keys:
            - 'x': Optimized parameters in original space
            - 'success': Boolean indicating success
            - 'message': Status message
            - 'fun': Final residuals, ``f(x, popt) - y`` (as the TRF result)
            - 'pcov': Covariance matrix (Phase 3)
            - 'perr': Standard errors (Phase 3)
            - 'streaming_diagnostics': Phase information, timing, etc.

        Raises
        ------
        ValueError
            If ``data_source`` does not hold non-empty ``x_data`` and one-dimensional
            (or ``(n, 1)``) ``y_data`` with the same number of observations, if
            ``x_data`` or ``y_data`` contains NaN or inf, or if the config fails
            re-validation (``ConfigValidationError``).
        TypeError
            If ``callback`` does not accept ``(iteration, cost, params, info)``.
        NotImplementedError
            If ``data_source`` is not a 2-tuple, ``sigma`` is not ``None``, the
            number of parameters is at least ``config.cg_param_threshold``, or
            ``config.use_learning_rate_schedule`` is True.

        Notes
        -----
        The result dictionary is compatible with scipy.optimize.curve_fit
        and can be used interchangeably.
        """
        require_x64()
        # read each input once, here: a later conversion would run its __array__ again
        data_source, p0, bounds, sigma = map(
            read_host, (data_source, p0, bounds, sigma)
        )
        # The config is a mutable dataclass; re-run its validation so a field
        # changed after construction cannot bypass the constructor checks.
        self.config.__post_init__()

        _reject_legacy_callback(callback)

        # One effective level for every print: the call-site ``verbose`` caps the
        # config's (a config with verbose=0 stays silent whatever the caller passes).
        verbose = min(verbose, self.config.verbose)
        self._fit_verbose = verbose

        # Track total optimization time
        total_start_time = time.time()

        # Phase timing storage
        phase_timings = {}
        phase_iterations = {}

        if bounds is not None:
            if hasattr(bounds, "lb") and hasattr(bounds, "ub"):  # scipy Bounds
                n = np.size(p0)
                bounds = tuple(np.broadcast_to(b, n) for b in (bounds.lb, bounds.ub))
            for bound in bounds:
                reject_complex(bounds=bound)

        # Extract data from source (currently only supports tuple)
        if isinstance(data_source, tuple) and len(data_source) == 2:
            x_data, y_data = data_source
            reject_complex(xdata=x_data, ydata=y_data, p0=p0)
            x_data = jnp.asarray(x_data, dtype=jnp.float64)
            y_data = jnp.asarray(y_data, dtype=jnp.float64)
            if y_data.ndim == 2 and y_data.shape[1] == 1:
                y_data = y_data[:, 0]  # a column would broadcast (n,1)-(n,) to (n,n)
            n_points = len(x_data)
            if n_points == 0 or y_data.ndim != 1 or len(y_data) != n_points:
                raise ValueError(
                    "xdata and ydata must be non-empty with the same number of "
                    f"observations; got {n_points} and "
                    f"{'a scalar' if y_data.ndim == 0 else y_data.shape}."
                )
        else:
            raise NotImplementedError(
                "Only tuple data sources (x_data, y_data) currently supported",
            )
        p0_array = jnp.asarray(p0, dtype=jnp.float64)

        absolute_sigma = coerce_absolute_sigma(absolute_sigma)
        # Paths that skip check_finite would otherwise return success=True at p0
        # (NaN loss -> no step accepted). TRF raises the same message.
        if not (
            bool(jnp.all(jnp.isfinite(x_data))) and bool(jnp.all(jnp.isfinite(y_data)))
        ):
            raise ValueError(
                "Residuals are not finite in the initial point: xdata/ydata "
                "contain NaN or inf."
            )

        # sigma/absolute_sigma are accepted for API compatibility but no phase
        # actually applies sigma weighting to the loss or Jacobian; silently
        # ignoring it would return an unweighted fit while claiming otherwise.
        # Fail loudly instead of returning a silently-wrong result.
        if sigma is not None:
            raise NotImplementedError(
                "method='hybrid_streaming' does not support the 'sigma' "
                "parameter (weighted least squares) yet. Use a different "
                "method (e.g. 'trf') for weighted fits, or omit sigma.",
            )

        # config.cg_param_threshold documents auto-selecting a CG-based
        # implicit solver for p >= threshold to avoid O(p^2) JTJ memory
        # (_select_gn_solver). That selection is never consulted by the live
        # Phase 2 loop, which always materializes JTJ. Fail loudly rather
        # than silently attempt an O(p^2) allocation the docs say we'd avoid.
        if len(p0_array) >= self.config.cg_param_threshold:
            raise NotImplementedError(
                f"{len(p0_array)} parameters >= config.cg_param_threshold "
                f"({self.config.cg_param_threshold}): the documented CG "
                "auto-selection for large parameter counts is not wired "
                "into Phase 2, which always materializes an O(p^2) JTJ "
                "matrix. Raise cg_param_threshold if you accept that memory "
                "cost, or reduce the parameter count.",
            )

        # Validated in HybridStreamingConfig, but Phase 1 builds optax.lbfgs
        # with a constant learning rate; no code consumes the schedule fields.
        if self.config.use_learning_rate_schedule:
            raise NotImplementedError(
                "config.use_learning_rate_schedule=True is not supported: "
                "Phase 1 uses a constant learning rate and the lr_schedule_* "
                "settings are not applied. Set use_learning_rate_schedule=False.",
            )

        # Reset per-fit optimization state now that all validation above has
        # passed. Without this, calling fit() more than once on the same
        # optimizer instance (a supported pattern -- nothing in __init__
        # forbids it) leaks best_params_global/best_cost_global from a PRIOR
        # fit's p0/bounds/model into this one: that state is stored in
        # normalized coordinates whose scale/offset depend on the previous
        # call's setup, and it now also feeds the Phase 1/2 exception-fallback
        # path below, so a stale value there could silently hand the wrong
        # coordinate system to a different model/parameter count instead of
        # erroring. Resetting AFTER validation (not before) means a second
        # fit() call with invalid arguments raises without first wiping the
        # first call's successful best_params_global/best_cost_global --
        # e.g. _save_checkpoint() serializes them and could otherwise silently
        # lose the prior fit's state on an unrelated validation failure.
        self.best_params_global = None
        self.best_cost_global = float("inf")
        # Same reasoning: otherwise a second fit() appends to the first fit's
        # history (and, pre-copy, mutated the first result's diagnostics).
        self.phase_history.clear()
        # Per-fit checkpoint/tournament state: a prior fit's arrays have its
        # parameter count and make this fit's checkpoints unreadable.
        self.normalized_params = None
        self.phase1_optimizer_state = None
        self.phase2_JTJ_accumulator = None
        self.phase2_JTr_accumulator = None
        self.multistart_candidates = None
        self.tournament_selector = None
        self.multistart_best_candidate = None
        self.multistart_diagnostics = None

        # Progress callback, invoked from Phase 1/2 loops via
        # _invoke_fit_callback() every config.callback_frequency iterations.
        # Reset alongside best_params_global/best_cost_global above (after
        # validation, not before) for the same reason.
        self._fit_callback = callback
        self._stop_requested = False
        self._callback_iter_offset = 0

        # ============================================================
        # Phase 0: Setup Normalization
        # ============================================================
        if verbose >= 1:
            print("=" * 60)
            print("Adaptive Hybrid Streaming Optimizer")
            print("=" * 60)
            print(f"Dataset size: {n_points:,} points")
            print(f"Parameters: {len(p0_array)}")
            print(f"Normalization: {self.config.normalization_strategy}")
            print()

        phase0_start = time.time()
        sample_stride = max(1, n_points // max(1, self.config.chunk_size))
        self._setup_normalization(
            func, p0_array, bounds, x_sample=x_data[::sample_stride]
        )
        phase0_duration = time.time() - phase0_start
        phase_timings["phase0_normalization"] = phase0_duration

        if verbose >= 1:
            print(f"Phase 0: Normalization setup complete ({phase0_duration:.3f}s)")
            print(f"  Strategy: {self.normalizer.strategy}")
            print()

        # ============================================================
        # Phase 1: L-BFGS warmup
        # ============================================================
        if verbose >= 1:
            print("Phase 1: L-BFGS warmup...")

        # phase1_failure/phase2_failure record why the pipeline fell back so
        # the final result can be honestly labeled success=False, instead of
        # letting an exception here skip Phase 3 entirely and lose whatever
        # best_params_global was already found.
        phase1_failure: str | None = None
        self.current_phase = 1  # also without checkpoints
        phase1_start = time.time()
        try:
            try:
                with x64_restored():  # runs the user model
                    phase1_result = self._run_phase1_warmup(
                        data_source=(x_data, y_data),
                        model=func,
                        p0=p0_array,
                        bounds=bounds,
                    )
            finally:
                get_defense_telemetry().record_warmup_end(self._warmup_token)
        except Exception as exc:
            phase1_failure = f"{type(exc).__name__}: {exc}"
            # Log unconditionally -- see the matching comment on the Phase 2
            # except-block below for why this must not be gated on verbose.
            _logger.warning(
                f"Phase 1 (L-BFGS warmup) raised {phase1_failure}; "
                "falling back to best known parameters.",
            )
            fallback_params = (
                self.best_params_global
                if self.best_params_global is not None
                else self.normalized_params
            )
            phase1_result = {
                "best_params": fallback_params,
                "best_loss": self.best_cost_global,
                "final_loss": self.best_cost_global,
                "switch_reason": f"Phase 1 failed: {phase1_failure}",
                "iterations": 0,
            }
        self._lbfgs_jit = None  # holds the warmup loss closure and optax optimizer
        phase1_duration = time.time() - phase1_start
        phase_timings["phase1_warmup"] = phase1_duration
        phase_iterations["phase1"] = phase1_result["iterations"]
        self._callback_iter_offset = phase1_result["iterations"]

        if verbose >= 1:
            print(
                f"Phase 1 complete: {phase1_result['iterations']} iterations ({phase1_duration:.3f}s)",
            )
            print(f"  Best loss: {phase1_result['best_loss']:.6e}")
            print(f"  Switch reason: {phase1_result['switch_reason']}")
            print()

        # Use best parameters from Phase 1 as starting point for Phase 2
        warmup_params = phase1_result["best_params"]

        # ============================================================
        # Phase 2: Streaming Gauss-Newton
        # ============================================================
        if verbose >= 1:
            print("Phase 2: Streaming Gauss-Newton...")

        phase2_failure: str | None = None
        self.current_phase = 2  # also without checkpoints
        phase2_start = time.time()
        try:
            with x64_restored():  # runs the user model
                phase2_result = self._run_phase2_gauss_newton(
                    data_source=(x_data, y_data),
                    initial_params=warmup_params,
                    verbose=verbose,
                )
        except Exception as exc:
            phase2_failure = f"{type(exc).__name__}: {exc}"
            # Log unconditionally (not gated on verbose): this is an anomaly
            # report, not progress output, and verbose=0 is an explicit,
            # commonly-used mode (e.g. batch/production runs) where a caller
            # is most likely to consume result["x"] without also checking
            # result["success"] -- exactly where a silent degraded fit would
            # otherwise go unnoticed.
            _logger.warning(
                f"Phase 2 (Gauss-Newton) raised {phase2_failure}; "
                "falling back to best known parameters for Phase 3.",
            )
            fallback_params = (
                self.best_params_global
                if self.best_params_global is not None
                else warmup_params
            )
            n_params_fb = len(fallback_params)
            # Phase 3 needs JTJ/residual_sum_sq at the fallback point for the
            # covariance transform; recompute it the same way Phase 2 does
            # for its own initial JTJ (this only runs on the failure path).
            # This recompute has its own try/except: without one, a second
            # failure here (e.g. fallback_params itself degenerate) would
            # propagate out of fit() uncaught, defeating the whole point of
            # this fallback -- fit() would crash instead of degrading
            # gracefully to a success=False result.
            try:
                with x64_restored():  # runs the user model
                    JTJ_fb, _JTr_fb, residual_sum_sq_fb = self._accumulate_pass(
                        fallback_params, x_data, y_data
                    )
                residual_sum_sq_fb = float(residual_sum_sq_fb)
            except Exception as recompute_exc:
                _logger.warning(
                    f"JTJ recompute for the Phase 2 fallback also raised "
                    f"{type(recompute_exc).__name__}: {recompute_exc}; "
                    "returning fallback_params with an uninformative (zero) "
                    "covariance instead of crashing fit().",
                )
                JTJ_fb = jnp.zeros((n_params_fb, n_params_fb))
                residual_sum_sq_fb = float("nan")
                phase2_failure = (
                    f"{phase2_failure}; JTJ recompute also failed: "
                    f"{type(recompute_exc).__name__}: {recompute_exc}"
                )
            phase2_result = {
                "final_params": fallback_params,
                "best_params": fallback_params,
                "best_cost": residual_sum_sq_fb,
                "final_cost": residual_sum_sq_fb,
                "iterations": 0,
                "convergence_reason": f"Phase 2 failed: {phase2_failure}",
                "gradient_norm": float("nan"),
                "JTJ_final": JTJ_fb,
                "residual_sum_sq": residual_sum_sq_fb,
            }
        if (
            phase2_failure is None
            and phase2_result["convergence_reason"] == "Maximum iterations reached"
        ):
            import warnings

            from nlsq.core.covariance import _NLSQ_DIR
            from nlsq.result import OptimizeWarning

            warnings.warn(
                "hybrid streaming stopped at max iterations; "
                "result may not be converged",
                OptimizeWarning,
                # Attribute the warning to the first frame outside nlsq (the
                # user's call site), however many nlsq layers sit in between.
                skip_file_prefixes=_NLSQ_DIR,
            )
        phase2_duration = time.time() - phase2_start
        phase_timings["phase2_gauss_newton"] = phase2_duration
        phase_iterations["phase2"] = phase2_result["iterations"]

        if verbose >= 1:
            print(
                f"Phase 2 complete: {phase2_result['iterations']} iterations ({phase2_duration:.3f}s)",
            )
            print(f"  Final cost: {phase2_result['final_cost']:.6e}")
            print(f"  Convergence: {phase2_result['convergence_reason']}")
            print(f"  Gradient norm: {phase2_result['gradient_norm']:.6e}")
            print()

        # ============================================================
        # Phase 3: Denormalization and Covariance
        # ============================================================
        if verbose >= 1:
            print("Phase 3: Computing covariance...")

        self.current_phase = 3  # also without checkpoints
        phase3_start = time.time()
        with x64_restored():  # runs the user model
            phase3_result = self._run_phase3_finalize(
                optimized_params_normalized=phase2_result["final_params"],
                JTJ_final=phase2_result["JTJ_final"],
                residual_sum_sq=phase2_result["residual_sum_sq"],
                n_points=n_points,
                absolute_sigma=absolute_sigma,
            )
        phase3_duration = time.time() - phase3_start
        phase_timings["phase3_finalize"] = phase3_duration

        if verbose >= 1:
            print(f"Phase 3 complete ({phase3_duration:.3f}s)")
            print(f"  Residual variance (σ²): {phase3_result['sigma_sq']:.6e}")
            print()

        # ============================================================
        # Assemble Final Result
        # ============================================================
        total_duration = time.time() - total_start_time

        # Compute final residuals for 'fun' field,
        # in chunk_size pieces: the model was chosen to fit per chunk, not whole.
        chunk = self.config.chunk_size
        with x64_restored():  # runs the user model
            if len(x_data) <= chunk:
                final_predictions = model_output(func(x_data, *phase3_result["popt"]))
            else:
                final_predictions = jnp.concatenate(
                    [
                        # broadcast: a model may return a scalar for a chunk
                        jnp.broadcast_to(
                            jnp.asarray(
                                model_output(
                                    func(x_data[s : s + chunk], *phase3_result["popt"])
                                )
                            ),
                            np.shape(y_data[s : s + chunk]),
                        )
                        for s in range(0, len(x_data), chunk)
                    ]
                )
        final_residuals = final_predictions - y_data  # model - data, as TRF

        # Build streaming diagnostics
        streaming_diagnostics = {
            "phase_timings": phase_timings,
            "phase_iterations": phase_iterations,
            "total_time": total_duration,
            "warmup_diagnostics": {
                "best_loss": phase1_result["best_loss"],
                "final_loss": phase1_result["final_loss"],
                "switch_reason": phase1_result["switch_reason"],
            },
            "gauss_newton_diagnostics": {
                "best_cost": phase2_result["best_cost"],
                "final_cost": phase2_result["final_cost"],
                "gradient_norm": phase2_result["gradient_norm"],
                "convergence_reason": phase2_result["convergence_reason"],
            },
            "phase_history": list(self.phase_history),
        }

        # A phase falling back to best-known params (see try/except above) is
        # a salvaged, not a genuinely converged, result -- report it as such
        # rather than claiming success=True just because Phase 3 ran.
        pipeline_failure = phase1_failure or phase2_failure
        result_message = (
            f"Fell back to best known parameters ({pipeline_failure})"
            if pipeline_failure
            else phase2_result["convergence_reason"]
        )
        if (
            phase2_result["convergence_reason"] == "Maximum iterations reached"
            and phase2_result.get("relative_gradient", 0.0) > _GN_RELGRAD_SUCCESS
        ):
            result_message += (
                f" (not first-order stationary: relative gradient "
                f"{phase2_result['relative_gradient']:.1e} > {_GN_RELGRAD_SUCCESS:.0e}; "
                "if more iterations do not help, the fit may be stuck in a flat "
                "valley: try a different p0 or warmup settings)"
            )
        if phase2_result.get("last_error"):
            # Fault tolerance substituted best-known params for a failed step.
            result_message += f" (a Gauss-Newton iteration fell back after: {phase2_result['last_error']})"
        # A phase failure or max-iterations stop is status 0 / success=False
        # (curve_fit full_output then reports ier=5, as for TRF).
        status = (
            0
            if pipeline_failure
            else _REASON_STATUS.get(phase2_result["convergence_reason"], 0)
        )
        nit = phase_iterations["phase1"] + phase_iterations["phase2"]

        # Format result dictionary (scipy-compatible + NLSQ extensions)
        result = {
            "x": phase3_result["popt"],  # Optimized parameters
            "success": status != 0,
            "status": status,
            "message": result_message,
            # Structured stop reason for consumers (the message text is free-form).
            "convergence_reason": (
                "Phase failed"
                if pipeline_failure
                else phase2_result["convergence_reason"]
            ),
            "nit": nit,
            # Approximate full-data model evaluations: one per L-BFGS iteration
            # (line-search re-evaluations not counted), two per Gauss-Newton
            # iteration (trial cost + Jacobian pass), plus the initial pass.
            "nfev": phase_iterations["phase1"] + 2 * phase_iterations["phase2"] + 1,
            "fun": final_residuals,  # Final residuals
            "pcov": phase3_result["pcov"],  # Covariance matrix
            "perr": phase3_result["perr"],  # Standard errors (NLSQ extension)
            "streaming_diagnostics": streaming_diagnostics,  # NLSQ extension
        }

        if verbose >= 1:
            print("=" * 60)
            print("Optimization Complete")
            print("=" * 60)
            print(f"Total time: {total_duration:.3f}s")
            print(f"Final parameters: {result['x']}")
            print(f"Parameter std errors: {result['perr']}")
            print("=" * 60)

        return result

    @property
    def phase_status(self) -> dict[str, Any]:
        """Get current phase status and history.

        Returns
        -------
        status : dict
            Phase status dictionary with keys:
            - 'current_phase': Current phase number
            - 'phase_name': Name of current phase
            - 'phase_history': List of completed phases with timing
            - 'total_phases': Total number of phases (4)

        Examples
        --------
        >>> config = HybridStreamingConfig()
        >>> optimizer = AdaptiveHybridStreamingOptimizer(config)
        >>> status = optimizer.phase_status
        >>> print(status['current_phase'])
        0
        >>> print(status['phase_name'])
        Phase 0: Normalization Setup
        """
        phase_names = {
            0: "Phase 0: Normalization Setup",
            1: "Phase 1: L-BFGS Warmup",
            2: "Phase 2: Streaming Gauss-Newton",
            3: "Phase 3: Denormalization and Covariance",
        }

        return {
            "current_phase": self.current_phase,
            "phase_name": phase_names.get(self.current_phase, "Unknown"),
            "phase_history": self.phase_history,
            "total_phases": 4,
        }
