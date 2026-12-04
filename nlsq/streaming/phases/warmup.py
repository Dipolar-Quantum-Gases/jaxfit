"""Phase 1: L-BFGS Warmup optimization.

This module contains the WarmupPhase class that encapsulates
the L-BFGS warmup logic for the AdaptiveHybridStreamingOptimizer.

The warmup phase runs L-BFGS on sampled data chunks to provide
warm-started parameters for the streaming Gauss-Newton phase.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
import optax  # type: ignore[import-not-found,import-untyped]

from nlsq.config import model_output, require_x64, to_float64
from nlsq.streaming.phases.gauss_newton import (
    project_to_bounds,
    reject_complex,
    validate_phase_data,
)
from nlsq.streaming.telemetry import get_defense_telemetry
from nlsq.streaming.validators import (
    validate_group_variance_bounds,
    validate_residual_weighting_config,
)
from nlsq.utils.logging import get_logger

if TYPE_CHECKING:
    from jax import Array

    from nlsq.precision.parameter_normalizer import NormalizedModelWrapper
    from nlsq.streaming.hybrid_config import HybridStreamingConfig

_logger = get_logger("warmup_phase")


def coerce_residual_weights(weights: Any) -> jnp.ndarray:
    """Validate per-group residual weights and return them as a float64 JAX array.

    Raises ``ValueError`` for complex, non-1-D, empty, non-positive or non-finite
    weights (a complex array would otherwise lose its imaginary part silently).

    Parameters
    ----------
    weights : array_like
        Per-group residual weights.

    Returns
    -------
    jnp.ndarray
        The weights as a ``float64`` JAX array.

    Raises
    ------
    ValueError
        If ``weights`` is complex, or fails ``validate_residual_weighting_config``
        (not 1-D, empty, non-positive or non-finite).
    """
    require_x64()  # or jnp.asarray below silently narrows the weights to float32
    arr = np.asarray(weights)
    if np.iscomplexobj(arr):
        raise ValueError("residual weights must be real, got a complex array")
    validate_residual_weighting_config(True, arr)
    return jnp.asarray(arr, dtype=jnp.float64)


def _validate_group_labels(x_data: Any, weights: Any) -> None:
    """Host-side check that residual-weighting group labels are valid.

    Column 0 of ``x_data`` must hold finite integers in ``[0, len(weights))``.
    Inside the jitted loss, JAX would otherwise truncate non-integers and
    silently clamp out-of-range labels, applying the wrong weight.
    """
    if not hasattr(x_data, "shape"):
        x_data = np.asarray(x_data)
    if len(x_data.shape) < 2:
        raise ValueError(
            "enable_residual_weighting=True requires xdata shaped (N, k) with "
            "k>=1 -- column 0 must hold each point's group index. Got xdata "
            f"of shape {tuple(x_data.shape)}. Disable residual weighting or provide "
            "xdata as a 2D array."
        )
    # Slice on the device first: only the label column is copied to the host.
    labels = np.asarray(x_data[:, 0])
    n_weights = int(np.shape(weights)[0])
    ok = np.isfinite(labels) & (labels == np.floor(labels))
    ok &= (labels >= 0) & (labels < n_weights)
    if not bool(np.all(ok)):
        bad = labels[~ok]
        raise ValueError(
            "enable_residual_weighting=True requires xdata column 0 to hold "
            f"finite integer group labels in [0, {n_weights}) (one per "
            f"residual weight); found {bad.size} invalid label(s), e.g. "
            f"{bad[:3].tolist()}."
        )


def _chunked_loss(
    loss_fn: Callable, params: Any, x_data: Any, y_data: Any, chunk_size: int
) -> float:
    """Evaluate a warmup loss in ``chunk_size``-row pieces.

    Same value as ``loss_fn(params, x_data, y_data)`` but no call sees more than
    ``chunk_size`` rows: the per-chunk numerator/denominator sums are combined
    (``sum(w r^2) / sum(w)``, or the mean for unweighted) and the
    parameter-only variance penalty is added once. Falls back to a single call
    for a loss function without the ``base_sums``/``penalty`` parts.
    """
    n = len(x_data)
    if n <= chunk_size or not hasattr(loss_fn, "base_sums"):
        return float(loss_fn(params, x_data, y_data))
    num = den = 0.0
    for s in range(0, n, chunk_size):
        a, b = loss_fn.base_sums(
            params, x_data[s : s + chunk_size], y_data[s : s + chunk_size]
        )
        num += float(a)
        den += float(b)
    return num / den + float(loss_fn.penalty(params))


def _full_batch_fits(n_points: int, n_params: int) -> bool:
    """True when a whole-batch loss/gradient comfortably fits the memory budget.

    Same per-point estimate and budget as chunk sizing in ``large_dataset``
    (``MemoryEstimator``; ``get_memory_config().memory_limit_gb``, default 8 GB,
    capped by the available RAM, times the safety factor), but requires the batch
    to use at most half of it: autodiff keeps model intermediates for every row.
    """
    from nlsq.config import get_memory_config
    from nlsq.streaming.large_dataset import LDMemoryConfig, MemoryEstimator

    cfg, default = get_memory_config(), LDMemoryConfig()
    limit = (
        cfg.memory_limit_gb
        if cfg.memory_limit_gb is not None
        else default.memory_limit_gb
    )
    safety = (
        cfg.safety_factor if cfg.safety_factor is not None else default.safety_factor
    )
    budget = min(limit, MemoryEstimator.get_available_memory_gb()) * safety * 1024**3
    return (
        n_points * MemoryEstimator.estimate_memory_per_point(n_params) <= 0.5 * budget
    )


def _chunk_local_loss(loss_fn: Callable, chunk_size: int, checkpoint: bool) -> Callable:
    """``loss_fn`` with the model evaluated per ``chunk_size``-row piece.

    ``checkpoint=True`` runs the full chunks under ``lax.scan`` with
    ``jax.checkpoint`` (one chunk of intermediates in memory); ``False``
    evaluates them in one ``vmap`` (whole-batch speed and memory). Same value
    either way.
    """
    base_sums, penalty = loss_fn.base_sums, loss_fn.penalty

    @jax.jit
    def loss(params, x, y):
        n = x.shape[0]
        if n <= chunk_size:
            return loss_fn(params, x, y)
        n_full = n // chunk_size
        m = n_full * chunk_size
        xs = x[:m].reshape((n_full, chunk_size, *x.shape[1:]))
        ys = y[:m].reshape((n_full, chunk_size, *y.shape[1:]))
        if checkpoint:
            shape = jax.eval_shape(base_sums, params, xs[0], ys[0])
            init = tuple(jnp.zeros(t.shape, t.dtype) for t in shape)

            @jax.checkpoint
            def body(carry, xy):
                a, b = base_sums(params, *xy)
                return (carry[0] + a, carry[1] + b), None

            (num, den), _ = jax.lax.scan(body, init, (xs, ys))
        else:
            a, b = jax.vmap(base_sums, in_axes=(None, 0, 0))(params, xs, ys)
            num, den = a.sum(), b.sum()
        if m < n:
            a, b = base_sums(params, x[m:], y[m:])
            num, den = num + a, den + b
        return num / den + penalty(params)

    return loss


def _use_full_batch(
    loss_fn: Callable,
    chunk_size: int,
    n: int,
    n_params: int,
    fits: Callable[[int, int], bool] | None,
) -> bool:
    """Evaluate all chunks at once this call? Looked up per call, never cached."""
    if not hasattr(loss_fn, "base_sums") or n <= chunk_size:
        return True
    return (_full_batch_fits if fits is None else fits)(n, n_params)


def chunked_loss_fn(
    loss_fn: Callable,
    chunk_size: int,
    full_batch_fits: Callable[[int, int], bool] | None = None,
) -> Callable:
    """Differentiable ``loss_fn`` that never evaluates the model on > ``chunk_size`` rows.

    Chunk numerator/denominator sums are added, the parameter-only penalty once.
    For pointwise models this equals ``loss_fn(params, x, y)``; a batch-dependent
    model is evaluated per chunk, the same objective as the rest of the hybrid
    engine. A batch that comfortably fits the memory budget
    (``_full_batch_fits``) evaluates all chunks in one ``vmap``. Otherwise they
    run under ``lax.scan`` with ``jax.checkpoint``, so value AND gradient hold one
    chunk of model intermediates at a time, at the price of slower evaluation.
    The latter is also used from then on if the model or its derivative has no
    batching rule (e.g. ``pure_callback`` without ``vmap_method``).
    Inputs with at most ``chunk_size`` rows and loss functions without the
    ``base_sums``/``penalty`` parts go straight to ``loss_fn``.

    The full/chunked choice is made in Python on EVERY call from the current memory
    context (each variant is compiled once and cached), so a tighter
    ``memory_context`` enforces chunking even for shapes already compiled whole.
    Inside an outer ``jit`` the choice is fixed when that outer function traces.

    Parameters
    ----------
    loss_fn : Callable
        Loss function ``loss_fn(params, x, y)``. Chunked evaluation needs the
        ``base_sums`` and ``penalty`` attributes set by ``build_warmup_loss``.
    chunk_size : int
        Maximum number of rows per model evaluation in the chunked variant.
    full_batch_fits : Callable[[int, int], bool] or None, optional
        Called as ``full_batch_fits(n_points, n_params)``; returns ``True`` to
        evaluate all chunks at once. If None, ``_full_batch_fits`` is used.

    Returns
    -------
    Callable
        ``loss_fn`` itself if it has no ``base_sums`` attribute; otherwise a
        function ``loss(params, x, y)`` that picks the vectorized or
        checkpointed variant on each call.
    """
    if not hasattr(loss_fn, "base_sums"):
        return loss_fn
    whole = _chunk_local_loss(loss_fn, chunk_size, checkpoint=False)
    chunked = _chunk_local_loss(loss_fn, chunk_size, checkpoint=True)
    unbatchable: list[bool] = []  # set once ``vmap`` fails to trace the model

    def loss(params, x, y):
        if not unbatchable and _use_full_batch(
            loss_fn, chunk_size, x.shape[0], params.shape[0], full_batch_fits
        ):
            try:
                return whole(params, x, y)
            except NotImplementedError:
                unbatchable.append(True)
        return chunked(params, x, y)

    return loss


def lbfgs_step_fns(
    loss_fn: Callable, optimizer: Any, chunk_size: int
) -> tuple[Callable, Callable]:
    """Jitted ``(value_and_grad, update)`` for one L-BFGS step, shared by every warmup.

    Both ``WarmupPhase`` and ``AdaptiveHybridStreamingOptimizer`` build their step
    from this, so the value, gradient and line-search evaluations use the same
    memory-aware loss (no model call sees more than ``chunk_size`` rows). As in
    ``chunked_loss_fn`` the vectorized/checkpointed choice is re-made on every call
    (``value_and_grad.decide``; a step decides once and passes ``full=`` to both
    functions); one compiled pair is cached per choice.

    Parameters
    ----------
    loss_fn : Callable
        Loss function ``loss_fn(params, x, y)``; chunked evaluation needs its
        ``base_sums`` and ``penalty`` attributes.
    optimizer : Any
        optax optimizer whose ``update`` accepts the ``value``, ``grad`` and
        ``value_fn`` keyword arguments (as ``optax.lbfgs`` does).
    chunk_size : int
        Maximum number of rows per model evaluation in the chunked variant.

    Returns
    -------
    value_and_grad : Callable
        ``value_and_grad(p, x, y, full=None)`` returning the loss value and
        its gradient. It has a ``decide(p, x)`` attribute that returns the
        vectorized/checkpointed choice for one step.
    update : Callable
        ``update(grads, state, p, value, x, y, full=None)`` returning the
        result of ``optimizer.update``.
    """
    pairs: dict[bool, tuple[Callable, Callable]] = {}

    def pair(full: bool) -> tuple[Callable, Callable]:
        if full not in pairs:
            eval_loss = (
                _chunk_local_loss(loss_fn, chunk_size, checkpoint=not full)
                if hasattr(loss_fn, "base_sums")
                else loss_fn
            )

            @jax.jit
            def value_and_grad(p, x, y):
                return jax.value_and_grad(eval_loss)(p, x, y)

            @jax.jit
            def update(grads, state, p, value, x, y):
                return optimizer.update(
                    grads,
                    state,
                    p,
                    value=value,
                    grad=grads,
                    value_fn=lambda q: eval_loss(q, x, y),
                )

            pairs[full] = (value_and_grad, update)
        return pairs[full]

    unbatchable: list[bool] = []  # set once ``vmap`` fails to trace the model

    def decide(p, x) -> bool:
        """The memory decision for one step: call once, pass as ``full=`` to both."""
        return not unbatchable and _use_full_batch(
            loss_fn, chunk_size, x.shape[0], p.shape[0], None
        )

    def run(which: int, full: bool, *args):
        if full and not unbatchable:
            try:
                return pair(True)[which](*args)
            except NotImplementedError:
                unbatchable.append(True)
        return pair(False)[which](*args)

    def value_and_grad(p, x, y, full: bool | None = None):
        return run(0, decide(p, x) if full is None else full, p, x, y)

    def update(grads, state, p, value, x, y, full: bool | None = None):
        full = decide(p, x) if full is None else full
        return run(1, full, grads, state, p, value, x, y)

    value_and_grad.decide = decide  # type: ignore[attr-defined]
    return value_and_grad, update


def _create_lbfgs_optimizer(
    config: HybridStreamingConfig,
    params: jnp.ndarray,
    initial_step_size: float,
) -> tuple[optax.GradientTransformationExtraArgs, optax.OptState]:
    """Build the shared warmup optimizer and initialize its state."""
    line_search_type = config.lbfgs_line_search
    if line_search_type == "backtracking":
        linesearch = optax.scale_by_backtracking_linesearch(
            max_backtracking_steps=20,
            slope_rtol=1e-4,
            decrease_factor=0.8,
            increase_factor=1.5,
            max_learning_rate=initial_step_size,
        )
    else:
        linesearch = optax.scale_by_zoom_linesearch(
            max_linesearch_steps=20,
            initial_guess_strategy="one",
        )

    optimizer = optax.lbfgs(
        # The backtracking search is already capped at max_learning_rate=
        # initial_step_size; a learning_rate on top applied s**2 to the direction.
        learning_rate=None if line_search_type == "backtracking" else initial_step_size,
        memory_size=config.lbfgs_history_size,
        scale_init_precond=True,
        linesearch=linesearch,
    )

    if config.gradient_clip_value is not None:
        optimizer = optax.chain(
            optax.clip_by_global_norm(config.gradient_clip_value),
            optimizer,
        )

    opt_state = optimizer.init(params)
    return optimizer, opt_state


@jax.jit
def _safe_norm(v: jnp.ndarray) -> jnp.ndarray:
    """L2 norm that survives finite entries above ~1e154 (JIT-safe, no host sync).

    ``jnp.linalg.norm`` squares first and returns ``inf`` there. The plain norm is
    kept whenever it is finite (bit-identical results); otherwise the vector is
    scaled by its largest component. Non-finite input still gives inf/nan.
    """
    plain = jnp.linalg.norm(v)
    m = jnp.max(jnp.abs(v), initial=0.0)
    ok = jnp.isfinite(m) & (m > 0)
    m1 = jnp.where(ok, m, 1.0)
    scaled = m1 * jnp.sqrt(jnp.sum((v / m1) ** 2))
    return jnp.where(jnp.isfinite(plain), plain, jnp.where(ok, scaled, m))


def _clip_update_norm(updates: jnp.ndarray, max_norm: float) -> jnp.ndarray:
    """Limit warmup updates with the shared JIT-compatible L2 constraint."""
    update_norm = _safe_norm(updates)
    scale = jnp.minimum(1.0, max_norm / (update_norm + 1e-10))
    return updates * scale


@dataclass(frozen=True, slots=True)
class WarmupResult:
    """Result from L-BFGS warmup phase.

    Attributes
    ----------
    params : Array
        Optimized parameters after warmup.
    cost : float
        Final cost after warmup.
    iterations : int
        Number of warmup iterations performed.
    converged : bool
        Whether warmup converged.
    cost_history : list[float]
        Cost at each iteration.
    """

    params: Array
    cost: float
    iterations: int
    converged: bool
    cost_history: list[float]


def build_warmup_loss(
    normalized_model: Callable,
    *,
    denormalize: Callable[[jnp.ndarray], jnp.ndarray],
    var_reg_enabled: bool,
    var_lambda: float,
    var_indices: Any,
    weights: Any = None,
) -> Callable:
    """JIT-compiled warmup loss shared by ``WarmupPhase`` and the hybrid optimizer.

    Returns ``loss_fn(params, x_batch, y_batch) -> scalar`` in normalized
    parameter space: mean squared residuals, or the weighted MSE
    ``sum(w[g] * r**2) / sum(w[g])`` when ``weights`` is given (group index ``g``
    is column 0 of ``x_batch``), plus ``var_lambda * sum(Var(group_i))`` when
    group variance regularization is enabled. The variance is taken over the
    PHYSICAL parameters, ``denormalize(params)``, not the normalized ones the
    optimizer works in.

    One closure covers every combination of variance regularization and residual
    weighting: Python-level branching selects the code path at trace time and the
    variance penalty uses ``lax.fori_loop`` with padded group extraction, so a
    change in the number of groups does not re-trace. The config is captured at
    build time: rebuild after the weights change.

    ``loss_fn.base_sums`` and ``loss_fn.penalty`` are the parts used for chunked
    evaluation (see :func:`_chunked_loss`).

    Parameters
    ----------
    normalized_model : Callable
        Model called as ``normalized_model(x_batch, *params)`` on normalized
        parameters.
    denormalize : Callable[[jnp.ndarray], jnp.ndarray]
        Maps normalized parameters to physical parameters; used by the
        variance penalty.
    var_reg_enabled : bool
        Whether group variance regularization is requested. It is applied only
        if ``var_indices`` is also non-empty.
    var_lambda : float
        Weight of the variance penalty.
    var_indices : Any
        Sequence of ``(start, end)`` index pairs, one per parameter group.
    weights : array_like or None, optional
        Per-group residual weights indexed by column 0 of ``x_batch``. If
        None, the unweighted mean squared residual is used. Default is None.

    Returns
    -------
    Callable
        JIT-compiled ``loss_fn(params, x_batch, y_batch)`` returning a scalar,
        with the ``base_sums`` and ``penalty`` attributes.

    Raises
    ------
    ValueError
        Raised when the returned loss is traced or evaluated, if ``weights`` is
        given and ``x_batch`` has fewer than 2 dimensions.
    """
    require_x64()
    enable_var_reg = bool(var_reg_enabled and var_indices)
    enable_weighting = weights is not None
    residual_weights = weights

    # Pre-convert group indices to JAX arrays for lax.fori_loop.
    # Each group is extracted via dynamic_slice with a fixed max_group_size,
    # then masked to the actual group size for correct variance computation.
    if enable_var_reg:
        group_starts = jnp.array([s for s, _e in var_indices], dtype=jnp.int32)
        group_sizes = jnp.array([e - s for s, e in var_indices], dtype=jnp.int32)
        n_groups = len(var_indices)
        max_group_size = max(e - s for s, e in var_indices)
    else:
        group_starts = jnp.zeros(0, dtype=jnp.int32)
        group_sizes = jnp.zeros(0, dtype=jnp.int32)
        n_groups = 0
        max_group_size = 0

    def base_sums(
        params: jnp.ndarray,
        x_batch: jnp.ndarray,
        y_batch: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """(numerator, denominator) of the base loss; chunks add up."""
        predictions = model_output(normalized_model(x_batch, *params))
        residuals = y_batch - predictions

        # Base loss: weighted or unweighted MSE
        if enable_weighting:
            # x_batch.ndim is static at trace time, so this runs once per
            # distinct input shape. Without it, 1D xdata (the common case) hits
            # a cryptic "too many indices for array" inside the jit'd function.
            if x_batch.ndim < 2:
                raise ValueError(
                    "enable_residual_weighting=True requires xdata "
                    "shaped (N, k) with k>=1 -- column 0 must hold "
                    f"each point's group index. Got 1D xdata of shape "
                    f"{x_batch.shape}. Disable residual weighting or "
                    "provide xdata as a 2D array.",
                )
            group_idx = x_batch[:, 0].astype(jnp.int32)
            assert residual_weights is not None
            group_weights = residual_weights[group_idx]
            return jnp.sum(group_weights * residuals**2), jnp.sum(group_weights)
        return jnp.sum(residuals**2), jnp.asarray(residuals.shape[0], residuals.dtype)

    def penalty(params: jnp.ndarray) -> jnp.ndarray:
        """Variance regularization term (parameter-only; 0 if disabled)."""
        if not enable_var_reg:
            return jnp.zeros((), dtype=params.dtype)

        # dynamic_slice clamps its start index to keep a fixed-size window in
        # bounds. For a group whose (start + max_group_size) overruns
        # len(params) -- e.g. the trailing group when group sizes are unequal --
        # that silently shifts the window to include elements from the PREVIOUS
        # group instead of raising. Pad params so every max_group_size window
        # fits without ever needing to clamp; the mask below ignores the padding.
        physical_params = denormalize(params)
        padded_params = jnp.concatenate(
            [physical_params, jnp.zeros(max_group_size, dtype=params.dtype)],
        )

        def var_body(i, acc):
            start = group_starts[i]
            size = group_sizes[i]
            # Extract with fixed max_group_size, mask to actual size
            group_params = jax.lax.dynamic_slice(
                padded_params,
                (start,),
                (max_group_size,),
            )
            mask = jnp.arange(max_group_size) < size
            # Masked variance: Var = E[x^2] - E[x]^2 over valid elements
            n = jnp.maximum(size, 1)  # avoid division by zero
            mean_val = jnp.sum(jnp.where(mask, group_params, 0.0)) / n
            sq_diff = jnp.where(mask, (group_params - mean_val) ** 2, 0.0)
            group_var = jnp.sum(sq_diff) / n
            return acc + group_var

        variance_penalty = jax.lax.fori_loop(
            0,
            n_groups,
            var_body,
            jnp.array(0.0),
        )
        return var_lambda * variance_penalty

    @jax.jit
    def loss_fn(
        params: jnp.ndarray,
        x_batch: jnp.ndarray,
        y_batch: jnp.ndarray,
    ) -> jnp.ndarray:
        num, den = base_sums(params, x_batch, y_batch)
        base_loss = num / den
        if enable_var_reg:
            return base_loss + penalty(params)
        return base_loss

    loss_fn.base_sums = jax.jit(base_sums)  # type: ignore[attr-defined]
    loss_fn.penalty = jax.jit(penalty)  # type: ignore[attr-defined]

    return loss_fn


class WarmupPhase:
    """Phase 1: L-BFGS warmup for initial convergence.

    This class encapsulates the L-BFGS warmup logic that provides
    warm-started parameters for the streaming Gauss-Newton phase.

    L-BFGS uses approximate second-order (Hessian) information to move into
    the basin of attraction.

    Parameters
    ----------
    config : HybridStreamingConfig
        Configuration for streaming optimization.
    normalized_model : NormalizedModelWrapper
        Model wrapper operating in normalized parameter space.

    Attributes
    ----------
    config : HybridStreamingConfig
        Configuration object.
    normalized_model : NormalizedModelWrapper
        Normalized model wrapper.

    Notes
    -----
    The 4-Layer Defense Strategy is implemented to prevent warmup divergence:
    - Layer 1: Warm start detection (skip if already near optimum)
    - Layer 2: Adaptive initial step size based on relative loss
    - Layer 3: Cost-increase guard (abort if loss increases beyond tolerance)
    - Layer 4: Trust region constraint (clip update magnitude)
    """

    def __init__(
        self,
        config: HybridStreamingConfig,
        normalized_model: NormalizedModelWrapper,
        normalized_bounds: tuple[jnp.ndarray, jnp.ndarray] | None = None,
    ) -> None:
        """Initialize WarmupPhase.

        Parameters
        ----------
        config : HybridStreamingConfig
            Configuration for streaming optimization.
        normalized_model : NormalizedModelWrapper
            Model wrapper operating in normalized parameter space.
        normalized_bounds : tuple of array_like or None
            Parameter bounds in normalized space; L-BFGS updates are clipped to them.
        """
        self.config = config
        self.normalized_model = normalized_model
        self.normalized_bounds = normalized_bounds

        # State for 4-layer defense strategy
        self._initial_loss: float | None = None
        self._relative_loss: float | None = None
        self._lr_mode: str | None = None
        self._clip_count: int = 0

        # Residual weighting state (optional); set_residual_weights() overrides
        self._residual_weights: jnp.ndarray | None = None
        if config.enable_residual_weighting:
            self.set_residual_weights(config.residual_weights)

    def set_residual_weights(self, weights: jnp.ndarray | None) -> None:
        """Set per-group residual weights for weighted least squares.

        Parameters
        ----------
        weights : array_like or None
            Per-group weights for weighted MSE computation.
        """
        self._residual_weights = (
            None if weights is None else coerce_residual_weights(weights)
        )

    def run(
        self,
        data_source: tuple[jnp.ndarray, jnp.ndarray],
        initial_params: jnp.ndarray,
        phase_history: list[dict[str, Any]],
        best_tracker: dict[str, Any],
    ) -> dict[str, Any]:
        """Run Phase 1 L-BFGS warmup (see :meth:`_run`); always ends its telemetry token.

        Parameters
        ----------
        data_source : tuple of array_like
            Data source as (x_data, y_data).
        initial_params : array_like
            Initial parameters in normalized space.
        phase_history : list
            Phase history list to append records to.
        best_tracker : dict
            Dictionary tracking best_params_global and best_cost_global.

        Returns
        -------
        dict
            Phase 1 result as returned by :meth:`_run`, with keys
            ``'final_params'``, ``'best_params'``, ``'best_loss'``,
            ``'final_loss'``, ``'iterations'``, ``'switch_reason'`` and
            ``'warmup_result'``, plus ``'warm_start'``, ``'lr_mode'`` and
            ``'relative_loss'`` depending on the exit path, and
            ``'cost_guard_triggered'`` and ``'cost_increase_ratio'`` when the cost
            guard stops the phase.
        """
        self._warmup_token = None
        require_x64()
        data_source = to_float64(data_source)
        initial_params = to_float64(initial_params, integers=True)
        try:
            return self._run(data_source, initial_params, phase_history, best_tracker)
        finally:
            get_defense_telemetry().record_warmup_end(self._warmup_token)

    def _run(
        self,
        data_source: tuple[jnp.ndarray, jnp.ndarray],
        initial_params: jnp.ndarray,
        phase_history: list[dict[str, Any]],
        best_tracker: dict[str, Any],
    ) -> dict[str, Any]:
        """Run Phase 1 L-BFGS warmup.

        Parameters
        ----------
        data_source : tuple of array_like
            Data source as (x_data, y_data).
        initial_params : array_like
            Initial parameters in normalized space.
        phase_history : list
            Phase history list to append records to.
        best_tracker : dict
            Dictionary tracking best_params_global and best_cost_global.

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
            - 'warmup_result': WarmupResult dataclass instance
        """
        # Extract data
        x_data, y_data = data_source
        reject_complex(xdata=x_data, ydata=y_data, p0=initial_params)
        x_data = jnp.asarray(x_data, dtype=jnp.float64)
        y_data = jnp.asarray(y_data, dtype=jnp.float64)
        validate_phase_data(x_data, y_data)

        # An infeasible start is projected before it is scored or tracked as best.
        current_params = project_to_bounds(initial_params, self.normalized_bounds)

        if self.config.enable_residual_weighting and self._residual_weights is not None:
            _validate_group_labels(x_data, self._residual_weights)

        validate_group_variance_bounds(self.config, len(current_params))

        # Create loss function
        loss_fn = self._create_loss_fn()

        # Record telemetry for warmup start
        telemetry = get_defense_telemetry()
        self._warmup_token = telemetry.record_warmup_start()

        # =====================================================
        # LAYER 1: Warm Start Detection
        # =====================================================
        initial_loss = _chunked_loss(
            loss_fn, current_params, x_data, y_data, self.config.chunk_size
        )
        y_variance = float(jnp.var(y_data))
        relative_loss = initial_loss / max(
            y_variance, float(jnp.finfo(jnp.float64).tiny)
        )

        self._initial_loss = initial_loss
        self._relative_loss = relative_loss

        if self.config.verbose >= 2:
            _logger.debug(
                f"Phase 1 initial assessment: loss={initial_loss:.6e}, "
                f"y_var={y_variance:.6e}, relative_loss={relative_loss:.6e}",
            )

        # Check warm start threshold
        if (
            self.config.enable_warm_start_detection
            and relative_loss < self.config.warm_start_threshold
        ):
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
            phase_history.append(phase_record)

            if self.config.verbose >= 1:
                _logger.info(
                    f"Phase 1: Skipping L-BFGS warmup - warm start detected "
                    f"(relative_loss={relative_loss:.4e})",
                )

            self._offer_to_tracker(
                best_tracker, initial_loss, x_data.shape[0], current_params
            )
            warmup_result = WarmupResult(
                params=current_params,
                cost=initial_loss,
                iterations=0,
                converged=True,
                cost_history=[initial_loss],
            )

            return {
                "final_params": current_params,
                "best_params": current_params,
                "best_loss": initial_loss,
                "final_loss": initial_loss,
                "iterations": 0,
                "switch_reason": "Warm start detected - skipping L-BFGS warmup",
                "warm_start": True,
                "relative_loss": relative_loss,
                "warmup_result": warmup_result,
            }

        # =====================================================
        # LAYER 2: Adaptive Initial Step Size Selection
        # =====================================================
        initial_step, lr_mode = self._select_initial_step_size(relative_loss, telemetry)
        self._lr_mode = lr_mode

        # Create L-BFGS optimizer
        optimizer, opt_state = self._create_lbfgs_optimizer(
            current_params,
            initial_step,
        )

        # Best parameter tracking
        best_params = current_params
        best_loss = initial_loss
        cost_history = [initial_loss]

        prev_loss = initial_loss
        loss_value = (
            initial_loss  # guard: used after loop (in case max_warmup_iterations==0)
        )
        self._clip_count = 0

        # Warmup loop
        for iteration in range(self.config.max_warmup_iterations):
            # loss_value is the loss AT the params fed to the step, not at the
            # updated ones, so best_params must pair with these.
            params_at_loss = current_params
            current_params, loss_value, grad_norm, opt_state, _line_search_failed = (
                self._lbfgs_step(
                    params=current_params,
                    opt_state=opt_state,
                    optimizer=optimizer,
                    loss_fn=loss_fn,
                    x_batch=x_data,
                    y_batch=y_data,
                    iteration=iteration,
                    best_tracker=best_tracker,
                )
            )

            cost_history.append(loss_value)

            # Deferred line-search-failure detection (optax flags it in the state,
            # it does not raise): this loss is at the previous step's result.
            if iteration > 0 and loss_value > prev_loss:
                telemetry.record_lbfgs_line_search_failure(
                    iteration - 1,
                    f"step did not decrease loss: {prev_loss:.6e} -> {loss_value:.6e}",
                    warmup=self._warmup_token,
                )

            # Track best parameters
            if loss_value < best_loss:
                best_loss = loss_value
                best_params = params_at_loss

            # =====================================================
            # LAYER 3: Cost-Increase Guard
            # =====================================================
            if self.config.enable_cost_guard and iteration > 0:
                result = self._check_cost_guard(
                    iteration=iteration,
                    loss_value=loss_value,
                    best_params=best_params,
                    best_loss=best_loss,
                    lr_mode=lr_mode,
                    relative_loss=relative_loss,
                    phase_history=phase_history,
                    telemetry=telemetry,
                    cost_history=cost_history,
                )
                if result is not None:
                    return result

            # Check switch criteria after minimum warmup iterations
            if iteration + 1 >= self.config.warmup_iterations:
                should_switch, reason = self._check_switch_criteria(
                    iteration=iteration,
                    current_loss=loss_value,
                    prev_loss=prev_loss,
                    grad_norm=grad_norm,
                )

                if should_switch:
                    # loss_value is the loss BEFORE this step; evaluate the step's
                    # result so best_params/final_loss do not lag it.
                    loss_value, best_loss, best_params = self._evaluate_final(
                        current_params,
                        best_loss,
                        best_params,
                        loss_fn,
                        x_data,
                        y_data,
                        best_tracker,
                    )
                    phase_record = {
                        "phase": 1,
                        "name": "lbfgs_warmup",
                        "iterations": iteration + 1,
                        "final_loss": loss_value,
                        "best_loss": best_loss,
                        "switch_reason": reason,
                        "timestamp": time.time(),
                        "lr_mode": lr_mode,
                        "relative_loss": relative_loss,
                    }
                    phase_history.append(phase_record)

                    warmup_result = WarmupResult(
                        params=current_params,
                        cost=loss_value,
                        iterations=iteration + 1,
                        converged=True,
                        cost_history=cost_history,
                    )

                    return {
                        "final_params": current_params,
                        "best_params": best_params,
                        "best_loss": best_loss,
                        "final_loss": loss_value,
                        "iterations": iteration + 1,
                        "switch_reason": reason,
                        "lr_mode": lr_mode,
                        "relative_loss": relative_loss,
                        "warmup_result": warmup_result,
                    }

            prev_loss = loss_value

        # Maximum iterations reached
        # loss_value is the loss BEFORE the last step; evaluate the step's result.
        loss_value, best_loss, best_params = self._evaluate_final(
            current_params,
            best_loss,
            best_params,
            loss_fn,
            x_data,
            y_data,
            best_tracker,
        )
        phase_record = {
            "phase": 1,
            "name": "lbfgs_warmup",
            "iterations": self.config.max_warmup_iterations,
            "final_loss": loss_value,
            "best_loss": best_loss,
            "switch_reason": "Maximum iterations reached",
            "timestamp": time.time(),
            "lr_mode": lr_mode,
            "relative_loss": relative_loss,
        }
        phase_history.append(phase_record)

        warmup_result = WarmupResult(
            params=current_params,
            cost=loss_value,
            iterations=self.config.max_warmup_iterations,
            converged=False,
            cost_history=cost_history,
        )

        return {
            "final_params": current_params,
            "best_params": best_params,
            "best_loss": best_loss,
            "final_loss": loss_value,
            "iterations": self.config.max_warmup_iterations,
            "switch_reason": "Maximum iterations reached",
            "lr_mode": lr_mode,
            "relative_loss": relative_loss,
            "warmup_result": warmup_result,
        }

    def _offer_to_tracker(
        self,
        best_tracker: dict[str, Any],
        loss: float,
        n_rows: int,
        params: jnp.ndarray,
    ) -> None:
        """Offer ``(loss, params)`` to the shared tracker on the SSR scale.

        Skipped under residual weighting: the weighted loss is not convertible to the
        unweighted SSR Phase 2 tracks by a batch-size scale.
        """
        if self.config.enable_residual_weighting and self._residual_weights is not None:
            return
        ssr = float(loss) * n_rows
        if ssr < best_tracker.get("best_cost_global", float("inf")):
            best_tracker["best_cost_global"] = ssr
            best_tracker["best_params_global"] = params

    def _evaluate_final(
        self,
        params: jnp.ndarray,
        best_loss: float,
        best_params: jnp.ndarray,
        loss_fn: Callable,
        x_data: jnp.ndarray,
        y_data: jnp.ndarray,
        best_tracker: dict[str, Any],
    ) -> tuple[float, float, jnp.ndarray]:
        """Loss at the final params, and best (loss, params) including that point.

        Also offers the point to ``best_tracker`` on the SSR scale, as ``_lbfgs_step`` does.
        """
        final_loss = _chunked_loss(
            loss_fn, params, x_data, y_data, self.config.chunk_size
        )
        self._offer_to_tracker(best_tracker, final_loss, x_data.shape[0], params)
        if final_loss < best_loss:
            return final_loss, final_loss, params
        return final_loss, best_loss, best_params

    def _create_loss_fn(self) -> Callable:
        """Create loss function for warmup phase.

        Returns a single JIT-compiled closure that handles all combinations of
        variance regularization and residual weighting. Python-level branching
        selects the code path at trace time; the variance penalty uses
        ``lax.fori_loop`` with padded group extraction instead of a Python
        for-loop to prevent re-tracing when the number of groups changes.

        Returns
        -------
        loss_fn : callable
            Loss function: loss_fn(params, x_batch, y_batch) -> scalar.
        """
        normalizer = getattr(self.normalized_model, "normalizer", None)
        cfg = self.config
        return build_warmup_loss(
            self.normalized_model,
            denormalize=(lambda p: p) if normalizer is None else normalizer.denormalize,
            var_reg_enabled=cfg.enable_group_variance_regularization,
            var_lambda=cfg.group_variance_lambda,
            var_indices=cfg.group_variance_indices,
            weights=self._residual_weights if cfg.enable_residual_weighting else None,
        )

    def _select_initial_step_size(
        self,
        relative_loss: float,
        telemetry: Any,
    ) -> tuple[float, str]:
        """Select initial step size based on relative loss (Layer 2).

        Parameters
        ----------
        relative_loss : float
            Initial loss relative to data variance.
        telemetry : DefenseLayerTelemetry
            Telemetry collector.

        Returns
        -------
        initial_step : float
            Selected initial step size.
        lr_mode : str
            Mode name for logging.
        """
        if self.config.enable_adaptive_warmup_lr:
            if relative_loss < 0.1:
                initial_step = self.config.lbfgs_refinement_step_size
                lr_mode = "refinement"
            elif relative_loss < 1.0:
                initial_step = self.config.lbfgs_careful_step_size
                lr_mode = "careful"
            else:
                initial_step = self.config.lbfgs_exploration_step_size
                lr_mode = "exploration"

            telemetry.record_layer2_lr_mode(mode=lr_mode, relative_loss=relative_loss)

            if self.config.verbose >= 2:
                _logger.debug(
                    f"L-BFGS adaptive: mode={lr_mode}, step={initial_step:.2f}, "
                    f"rel_loss={relative_loss:.4e}",
                )
        else:
            initial_step = self.config.lbfgs_initial_step_size
            lr_mode = "fixed"
            telemetry.record_layer2_lr_mode(mode=lr_mode, relative_loss=relative_loss)

        return initial_step, lr_mode

    def _create_lbfgs_optimizer(
        self,
        params: jnp.ndarray,
        initial_step_size: float,
    ) -> tuple[optax.GradientTransformationExtraArgs, optax.OptState]:
        """Create L-BFGS optimizer with optax.

        Parameters
        ----------
        params : array_like
            Initial parameters in normalized space.
        initial_step_size : float
            Initial step size for L-BFGS line search.

        Returns
        -------
        optimizer : optax.GradientTransformationExtraArgs
            L-BFGS optimizer instance.
        opt_state : optax.OptState
            Initial optimizer state.
        """
        return _create_lbfgs_optimizer(self.config, params, initial_step_size)

    def _lbfgs_step(
        self,
        params: jnp.ndarray,
        opt_state: optax.OptState,
        optimizer: optax.GradientTransformationExtraArgs,
        loss_fn: Callable,
        x_batch: jnp.ndarray,
        y_batch: jnp.ndarray,
        iteration: int,
        best_tracker: dict[str, Any],
    ) -> tuple[jnp.ndarray, float, float, optax.OptState, bool]:
        """Perform single L-BFGS optimization step.

        Parameters
        ----------
        params : array_like
            Current parameters in normalized space.
        opt_state : optax.OptState
            Current optimizer state.
        optimizer : optax.GradientTransformationExtraArgs
            L-BFGS optimizer instance.
        loss_fn : callable
            Loss function.
        x_batch : array_like
            Independent variable batch.
        y_batch : array_like
            Dependent variable batch.
        iteration : int
            Current iteration number.
        best_tracker : dict
            Dictionary tracking best_params_global and best_cost_global.

        Returns
        -------
        new_params : array_like
            Updated parameters.
        loss : float
            Loss value before update.
        grad_norm : float
            L2 norm of gradient.
        new_opt_state : optax.OptState
            Updated optimizer state.
        line_search_failed : bool
            True if line search failed.
        """
        # Denominator of the per-iteration clip / line-search-failure rates.
        step_generation = get_defense_telemetry().record_lbfgs_iteration()

        # Validate input parameters
        if not self._validate_numerics(params, context="at L-BFGS step input"):
            if self.config.enable_fault_tolerance:
                return params, float("inf"), float("inf"), opt_state, True
            raise ValueError("Numerical issues detected in L-BFGS step input")

        # One jitted value/grad and update per (loss_fn, optimizer), as in the
        # adaptive optimizer (shared helper, memory-aware chunking).
        cached = getattr(self, "_lbfgs_jit", None)
        if cached is None or cached[0] is not loss_fn or cached[1] is not optimizer:
            cached = self._lbfgs_jit = (
                loss_fn,
                optimizer,
                *lbfgs_step_fns(loss_fn, optimizer, self.config.chunk_size),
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
            if self.config.enable_fault_tolerance:
                return params, float("inf"), float("inf"), opt_state, True
            raise ValueError("Numerical issues detected in L-BFGS step")

        grad_norm = _safe_norm(grads)

        try:
            updates, new_opt_state = _update(
                grads, opt_state, params, loss_value, x_batch, y_batch, full=full
            )
            line_search_failed = False
        except Exception as e:
            if self.config.verbose >= 2:
                _logger.warning(f"L-BFGS line search failed: {e}")
            updates = -self.config.lbfgs_initial_step_size * grads
            new_opt_state = opt_state
            line_search_failed = True

            telemetry = get_defense_telemetry()
            telemetry.record_lbfgs_line_search_failure(
                iteration, str(e), warmup=getattr(self, "_warmup_token", None)
            )

        # Layer 4: Trust Region Constraint
        if self.config.enable_step_clipping:
            original_update_norm = float(_safe_norm(updates))
            max_norm = self.config.max_warmup_step_size
            updates = self._clip_update_norm(updates, max_norm)

            if original_update_norm > max_norm:
                self._clip_count += 1
                telemetry = get_defense_telemetry()
                telemetry.record_layer4_clip(
                    original_norm=original_update_norm,
                    max_norm=max_norm,
                    generation=step_generation,
                )

        new_params = optax.apply_updates(params, updates)
        if self.normalized_bounds is not None:
            new_params = jnp.clip(new_params, *self.normalized_bounds)

        # Validate updated parameters
        if not self._validate_numerics(new_params, context="after L-BFGS update"):
            if self.config.enable_fault_tolerance:
                return params, float(loss_value), float(grad_norm), opt_state, True
            raise ValueError("NaN/Inf in parameters after L-BFGS update")

        # Track best parameters globally. loss_value is Phase 1's MSE; Phase 2
        # (gauss_newton.py) tracks best_cost_global as SSR (jnp.sum, not
        # jnp.mean). Storing MSE directly here means Phase 2's
        # `new_cost < best_cost_global` (SSR vs MSE) is essentially never
        # true for datasets beyond a few points, silently freezing
        # best_params_global at wherever Phase 1 left it -- mirror
        # adaptive_hybrid.py's _update_global_best fix by converting to an
        # SSR-equivalent (* batch size) before comparing/storing. Skipped
        # under residual weighting: the weighted loss
        # (sum(w*r^2)/sum(w)) isn't convertible to unweighted SSR by a
        # simple batch-size scale, and Phase 2 never applies residual
        # weighting, so a weighted Phase 1 loss isn't comparable to Phase
        # 2's cost at all.
        self._offer_to_tracker(best_tracker, loss_value, x_batch.shape[0], params)

        # Record history buffer fill event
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

    @staticmethod
    def _clip_update_norm(updates: jnp.ndarray, max_norm: float) -> jnp.ndarray:
        """Clip parameter update vector to maximum L2 norm (JIT-compatible).

        Parameters
        ----------
        updates : array_like
            Parameter updates from optimizer.
        max_norm : float
            Maximum allowed L2 norm.

        Returns
        -------
        clipped_updates : array_like
            Updates with L2 norm <= max_norm.
        """
        return _clip_update_norm(updates, max_norm)

    def _validate_numerics(
        self,
        params: jnp.ndarray,
        loss: float | None = None,
        gradients: jnp.ndarray | None = None,
        context: str = "",
    ) -> bool:
        """Validate numerical stability.

        Parameters
        ----------
        params : array_like
            Parameters to validate.
        loss : float, optional
            Loss value to validate.
        gradients : array_like, optional
            Gradient values to validate.
        context : str, optional
            Context string for error messages.

        Returns
        -------
        is_valid : bool
            True if all values are finite.
        """
        if not getattr(self.config, "validate_numerics", False):
            return True

        if not jnp.all(jnp.isfinite(params)):
            return False

        if loss is not None and not jnp.isfinite(loss):
            return False

        return gradients is None or bool(jnp.all(jnp.isfinite(gradients)))

    def _check_switch_criteria(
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
            Current iteration number.
        current_loss : float
            Current loss value.
        prev_loss : float
            Previous loss value.
        grad_norm : float
            Current gradient norm.

        Returns
        -------
        should_switch : bool
            Whether to switch to Phase 2.
        reason : str
            Reason for switching.
        """
        active_criteria = self.config.active_switching_criteria or []

        if "max_iter" in active_criteria:
            if iteration >= self.config.max_warmup_iterations:
                return True, "Maximum warmup iterations reached"

        if "gradient" in active_criteria:
            if grad_norm < self.config.gradient_norm_threshold:
                return True, "Gradient norm below threshold"

        # iteration 0 compares the initial loss with itself (change 0), as in
        # the adaptive engine
        if "plateau" in active_criteria and iteration > 0:
            eps = jnp.finfo(jnp.float64).eps
            relative_change = jnp.abs(current_loss - prev_loss) / (
                jnp.abs(prev_loss) + eps
            )
            if relative_change < self.config.loss_plateau_threshold:
                return True, "Loss plateau detected"

        return False, ""

    def _check_cost_guard(
        self,
        iteration: int,
        loss_value: float,
        best_params: jnp.ndarray,
        best_loss: float,
        lr_mode: str,
        relative_loss: float,
        phase_history: list[dict[str, Any]],
        telemetry: Any,
        cost_history: list[float],
    ) -> dict[str, Any] | None:
        """Check cost-increase guard (Layer 3).

        Parameters
        ----------
        iteration : int
            Current iteration.
        loss_value : float
            Current loss.
        best_params : array_like
            Best parameters found.
        best_loss : float
            Best loss found.
        lr_mode : str
            Learning rate mode.
        relative_loss : float
            Initial relative loss.
        phase_history : list
            Phase history list.
        telemetry : DefenseLayerTelemetry
            Telemetry collector.
        cost_history : list
            Cost history.

        Returns
        -------
        result : dict or None
            Result dict if guard triggered, None otherwise.
        """
        assert self._initial_loss is not None
        if self._initial_loss == 0:
            return None
        cost_increase_ratio = loss_value / self._initial_loss
        cost_threshold = 1.0 + self.config.cost_increase_tolerance

        if cost_increase_ratio > cost_threshold:
            telemetry.record_layer3_trigger(
                cost_ratio=cost_increase_ratio,
                tolerance=self.config.cost_increase_tolerance,
                iteration=iteration,
            )

            if self.config.verbose >= 1:
                _logger.warning(
                    f"Phase 1: Cost increase guard triggered at iteration "
                    f"{iteration + 1}. Loss {loss_value:.6e} > "
                    f"{self._initial_loss:.6e} * {cost_threshold:.2f}. "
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
            phase_history.append(phase_record)

            warmup_result = WarmupResult(
                params=best_params,
                cost=best_loss,
                iterations=iteration + 1,
                converged=False,
                cost_history=cost_history,
            )

            return {
                "final_params": best_params,
                "best_params": best_params,
                "best_loss": best_loss,
                "final_loss": loss_value,
                "iterations": iteration + 1,
                "switch_reason": "Cost increase guard triggered",
                "cost_guard_triggered": True,
                "cost_increase_ratio": cost_increase_ratio,
                "lr_mode": lr_mode,
                "relative_loss": relative_loss,
                "warmup_result": warmup_result,
            }

        return None


__all__ = ["WarmupPhase", "WarmupResult"]
