"""Validators for streaming configuration parameters.

This module provides validation functions for HybridStreamingConfig parameters,
extracted from the monolithic __post_init__ method to reduce complexity and
improve testability.
"""

import decimal
import math
import numbers
from typing import Any

import numpy as np

from nlsq.core._option_checks import _unwrap_scalar, is_integral, is_integral_count


class ConfigValidationError(ValueError):
    """Exception raised when configuration validation fails."""


def validate_enum_value(
    value: Any,
    valid_options: tuple[str, ...],
    param_name: str,
) -> None:
    """Validate that value is one of the valid options.

    Parameters
    ----------
    value : Any
        The value to validate.
    valid_options : tuple[str, ...]
        Tuple of valid option strings.
    param_name : str
        Name of the parameter for error messages.

    Raises
    ------
    ConfigValidationError
        If value is not in valid_options.
    """
    if value not in valid_options:
        raise ConfigValidationError(
            f"{param_name} must be one of: {valid_options}, got: {value}",
        )


def validate_positive(value: float, param_name: str) -> None:
    """Validate that value is strictly positive.

    Parameters
    ----------
    value : float or int
        The value to validate.
    param_name : str
        Name of the parameter for error messages.

    Raises
    ------
    ConfigValidationError
        If value is not positive.
    """
    # `value <= 0` is False for NaN (all IEEE-754 comparisons involving NaN
    # are False), so a plain `<=` check silently lets NaN through. +inf passes
    # `> 0` but is never a usable tolerance/step/count, so reject it too.
    if math.isnan(value) or math.isinf(value) or value <= 0:
        raise ConfigValidationError(f"{param_name} must be positive and finite")


def coerce_integral_fields(obj: object, names: tuple[str, ...]) -> None:
    """Replace integral-valued float fields (e.g. ``100.0``) by ``int``.

    The integer validators accept integral floats; call this after validation so
    downstream code (slicing, shapes, ``range``) receives a real ``int``. Uses
    ``object.__setattr__`` so frozen and slotted dataclasses work. bool and
    ``None`` are left untouched.

    Parameters
    ----------
    obj : object
        Object whose attributes are updated in place.
    names : tuple[str, ...]
        Names of the attributes to coerce.
    """
    for name in names:
        value = _unwrap_scalar(getattr(obj, name))
        if is_integral(value):
            object.__setattr__(obj, name, int(value))


def validate_positive_int(value: float, param_name: str) -> None:
    """Validate that value is a strictly positive integer count/size.

    Accepts ints, numpy integers and integral floats (e.g. ``100.0``); rejects
    bool, NaN/inf, non-integral values and values below 1. Validation only:
    owners of the value convert it with :func:`coerce_integral_fields`.

    Parameters
    ----------
    value : float or int
        The value to validate.
    param_name : str
        Name of the parameter for error messages.

    Raises
    ------
    ConfigValidationError
        If value is not a positive integer.
    """
    if not is_integral_count(value, 1):
        raise ConfigValidationError(f"{param_name} must be positive and an integer")


def validate_non_negative_int(value: float, param_name: str) -> None:
    """Validate that value is a non-negative integer count (rejects bool, NaN/inf, non-integral).

    Integral floats such as ``5.0`` pass; owners convert them with
    :func:`coerce_integral_fields`.

    Parameters
    ----------
    value : float or int
        The value to validate.
    param_name : str
        Name of the parameter for error messages.

    Raises
    ------
    ConfigValidationError
        If value is not a non-negative integer.
    """
    if not is_integral_count(value, 0):
        raise ConfigValidationError(f"{param_name} must be non-negative and an integer")


def validate_non_negative(value: float, param_name: str) -> None:
    """Validate that value is non-negative.

    Parameters
    ----------
    value : float or int
        The value to validate.
    param_name : str
        Name of the parameter for error messages.

    Raises
    ------
    ConfigValidationError
        If value is negative.
    """
    if math.isnan(value) or math.isinf(value) or value < 0:
        raise ConfigValidationError(f"{param_name} must be non-negative and finite")


def validate_range(
    value: float,
    min_val: float,
    max_val: float,
    param_name: str,
    inclusive_min: bool = True,
    inclusive_max: bool = True,
) -> None:
    """Validate that value is within a range.

    Parameters
    ----------
    value : float
        The value to validate.
    min_val : float
        Minimum value.
    max_val : float
        Maximum value.
    param_name : str
        Name of the parameter for error messages.
    inclusive_min : bool
        Whether min is inclusive.
    inclusive_max : bool
        Whether max is inclusive.

    Raises
    ------
    ConfigValidationError
        If value is out of range.
    """
    min_ok = value >= min_val if inclusive_min else value > min_val
    max_ok = value <= max_val if inclusive_max else value < max_val

    if not (min_ok and max_ok):
        min_bracket = "[" if inclusive_min else "("
        max_bracket = "]" if inclusive_max else ")"
        raise ConfigValidationError(
            f"{param_name} must be in {min_bracket}{min_val}, {max_val}{max_bracket}, "
            f"got {value}",
        )


def validate_less_than_or_equal(
    value1: float,
    value2: float,
    name1: str,
    name2: str,
) -> None:
    """Validate that value1 <= value2.

    Parameters
    ----------
    value1 : float or int
        First value.
    value2 : float or int
        Second value.
    name1 : str
        Name of first parameter.
    name2 : str
        Name of second parameter.

    Raises
    ------
    ConfigValidationError
        If value1 > value2.
    """
    if math.isnan(value1) or math.isnan(value2) or value1 > value2:
        raise ConfigValidationError(f"{name1} ({value1}) must be <= {name2} ({value2})")


def validate_normalization_strategy(strategy: str) -> None:
    """Validate normalization strategy parameter.

    Parameters
    ----------
    strategy : str
        Normalization strategy.

    Raises
    ------
    ConfigValidationError
        If ``strategy`` is not ``"auto"``, ``"bounds"``, ``"p0"`` or ``"none"``.
    """
    validate_enum_value(
        strategy,
        ("auto", "bounds", "p0", "none"),
        "normalization_strategy",
    )


def validate_loop_strategy(strategy: str) -> None:
    """Validate loop strategy parameter.

    Parameters
    ----------
    strategy : str
        Loop strategy.

    Raises
    ------
    ConfigValidationError
        If ``strategy`` is not ``"auto"``, ``"scan"`` or ``"loop"``.
    """
    validate_enum_value(strategy, ("auto", "scan", "loop"), "loop_strategy")


def validate_lbfgs_line_search(line_search: str) -> None:
    """Validate L-BFGS line search method.

    Parameters
    ----------
    line_search : str
        L-BFGS line search method.

    Raises
    ------
    ConfigValidationError
        If ``line_search`` is not ``"wolfe"``, ``"strong_wolfe"`` or ``"backtracking"``.
    """
    validate_enum_value(
        line_search,
        ("wolfe", "strong_wolfe", "backtracking"),
        "lbfgs_line_search",
    )


def validate_multistart_sampler(sampler: str) -> None:
    """Validate multi-start sampler method.

    Parameters
    ----------
    sampler : str
        Multi-start sampler method.

    Raises
    ------
    ConfigValidationError
        If ``sampler`` is not ``"lhs"``, ``"sobol"`` or ``"halton"``.
    """
    validate_enum_value(sampler, ("lhs", "sobol", "halton"), "multistart_sampler")


def validate_warmup_config(
    warmup_iterations: int,
    max_warmup_iterations: int,
    warmup_learning_rate: float,
    loss_plateau_threshold: float,
    gradient_norm_threshold: float,
) -> None:
    """Validate Phase 1 warmup configuration parameters.

    Parameters
    ----------
    warmup_iterations : int
        Number of warmup iterations.
    max_warmup_iterations : int
        Maximum warmup iterations.
    warmup_learning_rate : float
        Learning rate for warmup.
    loss_plateau_threshold : float
        Loss plateau detection threshold.
    gradient_norm_threshold : float
        Gradient norm threshold.

    Raises
    ------
    ConfigValidationError
        If any parameter is invalid.
    """
    validate_non_negative_int(warmup_iterations, "warmup_iterations")
    validate_positive_int(max_warmup_iterations, "max_warmup_iterations")
    validate_positive(warmup_learning_rate, "warmup_learning_rate")
    validate_positive(loss_plateau_threshold, "loss_plateau_threshold")
    validate_positive(gradient_norm_threshold, "gradient_norm_threshold")
    validate_less_than_or_equal(
        warmup_iterations,
        max_warmup_iterations,
        "warmup_iterations",
        "max_warmup_iterations",
    )


def validate_lbfgs_config(
    history_size: int,
    initial_step_size: float,
    line_search: str,
    exploration_step_size: float,
    refinement_step_size: float,
    careful_step_size: float,
) -> None:
    """Validate L-BFGS configuration parameters.

    Parameters
    ----------
    history_size : int
        L-BFGS history size.
    initial_step_size : float
        Initial step size.
    line_search : str
        Line search method.
    exploration_step_size : float
        Step size for exploration mode.
    refinement_step_size : float
        Step size for refinement mode.
    careful_step_size : float
        Step size for careful (intermediate relative-loss) mode.

    Raises
    ------
    ConfigValidationError
        If any parameter is invalid.
    """
    validate_positive_int(history_size, "lbfgs_history_size")
    validate_positive(initial_step_size, "lbfgs_initial_step_size")
    validate_lbfgs_line_search(line_search)
    validate_positive(exploration_step_size, "lbfgs_exploration_step_size")
    validate_positive(refinement_step_size, "lbfgs_refinement_step_size")
    validate_positive(careful_step_size, "lbfgs_careful_step_size")
    # documented hierarchy (HybridStreamingConfig): exploration <= careful <= refinement
    validate_less_than_or_equal(
        exploration_step_size,
        careful_step_size,
        "lbfgs_exploration_step_size",
        "lbfgs_careful_step_size",
    )
    validate_less_than_or_equal(
        careful_step_size,
        refinement_step_size,
        "lbfgs_careful_step_size",
        "lbfgs_refinement_step_size",
    )


def validate_gauss_newton_config(
    max_iterations: int,
    tol: float,
    trust_region_initial: float,
    regularization_factor: float,
) -> None:
    """Validate Phase 2 Gauss-Newton configuration parameters.

    Parameters
    ----------
    max_iterations : int
        Maximum iterations.
    tol : float
        Convergence tolerance.
    trust_region_initial : float
        Initial trust region radius.
    regularization_factor : float
        Regularization factor.

    Raises
    ------
    ConfigValidationError
        If any parameter is invalid.
    """
    validate_positive_int(max_iterations, "gauss_newton_max_iterations")
    validate_positive(tol, "gauss_newton_tol")
    validate_positive(trust_region_initial, "trust_region_initial")
    validate_non_negative(regularization_factor, "regularization_factor")


def validate_cg_config(
    max_iterations: int,
    relative_tolerance: float,
    absolute_tolerance: float,
    param_threshold: int,
) -> None:
    """Validate Conjugate Gradient solver configuration.

    Parameters
    ----------
    max_iterations : int
        Maximum CG iterations.
    relative_tolerance : float
        Relative tolerance.
    absolute_tolerance : float
        Absolute tolerance.
    param_threshold : int
        Parameter count threshold.

    Raises
    ------
    ConfigValidationError
        If any parameter is invalid.
    """
    validate_positive_int(max_iterations, "cg_max_iterations")
    validate_positive(relative_tolerance, "cg_relative_tolerance")
    validate_positive(absolute_tolerance, "cg_absolute_tolerance")
    validate_positive_int(param_threshold, "cg_param_threshold")


def validate_group_variance_config(
    enabled: bool,
    lambda_val: float,
    indices: list[tuple[int, int]] | None,
) -> None:
    """Validate group variance regularization configuration.

    Parameters
    ----------
    enabled : bool
        Whether regularization is enabled.
    lambda_val : float
        Regularization strength.
    indices : list of tuple or None
        Parameter group indices.

    Raises
    ------
    ConfigValidationError
        If any parameter is invalid when enabled.
    """
    if not enabled:
        return

    validate_positive(lambda_val, "group_variance_lambda")

    if indices is None:
        return

    if not isinstance(indices, list):
        raise ConfigValidationError(
            "group_variance_indices must be a list of (start, end) tuples",
        )

    for idx, item in enumerate(indices):
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ConfigValidationError(
                f"group_variance_indices[{idx}] must be a (start, end) tuple",
            )
        start, end = item
        if not all(
            isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))
            for v in (start, end)
        ):
            raise ConfigValidationError(
                f"group_variance_indices[{idx}] start/end must be integers",
            )
        if start < 0:
            raise ConfigValidationError(
                f"group_variance_indices[{idx}] start must be non-negative",
            )
        if end <= start:
            raise ConfigValidationError(
                f"group_variance_indices[{idx}] end ({end}) must be > start ({start})",
            )


def validate_group_variance_bounds(config: Any, n_params: int) -> None:
    """Reject group-variance ranges that extend past the parameter vector.

    Phase 1 (padded/masked) and Phase 2 (slice) would otherwise compute
    different penalties for an out-of-range group without any error.

    Parameters
    ----------
    config : Any
        Configuration object with ``enable_group_variance_regularization`` and
        ``group_variance_indices`` attributes; nothing is checked when the
        former is false.
    n_params : int
        Number of parameters.

    Raises
    ------
    ConfigValidationError
        If any ``(start, end)`` has ``end > n_params``.
    """
    if not config.enable_group_variance_regularization:
        return
    for idx, (_start, end) in enumerate(config.group_variance_indices or ()):
        if end > n_params:
            raise ConfigValidationError(
                f"group_variance_indices[{idx}] end ({end}) exceeds the number "
                f"of parameters ({n_params})",
            )


def validate_streaming_config(
    chunk_size: int,
    checkpoint_frequency: int,
    callback_frequency: int,
) -> None:
    """Validate streaming configuration parameters.

    Parameters
    ----------
    chunk_size : int
        Data chunk size.
    checkpoint_frequency : int
        Checkpoint save frequency.
    callback_frequency : int
        Callback frequency.

    Raises
    ------
    ConfigValidationError
        If any parameter is invalid.
    """
    validate_positive_int(chunk_size, "chunk_size")
    validate_positive_int(checkpoint_frequency, "checkpoint_frequency")
    validate_positive_int(callback_frequency, "callback_frequency")


def validate_error_handling_config(
    max_retries_per_batch: int,
    min_success_rate: float,
    log_frequency: int,
) -> None:
    """Validate batch-retry, success-rate and logging-frequency settings.

    Parameters
    ----------
    max_retries_per_batch : int
        Maximum retries per batch.
    min_success_rate : float
        Minimum success rate.
    log_frequency : int
        Logging frequency.

    Raises
    ------
    ConfigValidationError
        If retries are negative, the success rate is outside [0, 1], or
        log_frequency is not a positive integer.
    """
    validate_non_negative_int(max_retries_per_batch, "max_retries_per_batch")
    validate_range(min_success_rate, 0.0, 1.0, "min_success_rate")
    validate_positive_int(log_frequency, "log_frequency")


def validate_lr_schedule_config(
    enabled: bool,
    warmup_steps: int,
    decay_steps: int,
    end_value: float,
) -> None:
    """Validate learning rate schedule configuration.

    Parameters
    ----------
    enabled : bool
        Whether schedule is enabled.
    warmup_steps : int
        Warmup steps.
    decay_steps : int
        Decay steps.
    end_value : float
        End learning rate value.

    Raises
    ------
    ConfigValidationError
        If any parameter is invalid when enabled.
    """
    if not enabled:
        return

    validate_non_negative_int(warmup_steps, "lr_schedule_warmup_steps")
    validate_positive_int(decay_steps, "lr_schedule_decay_steps")
    validate_positive(end_value, "lr_schedule_end_value")


def validate_gradient_clip(clip_value: float | None) -> None:
    """Validate gradient clipping value.

    Parameters
    ----------
    clip_value : float or None
        Gradient clip value.

    Raises
    ------
    ConfigValidationError
        If clip_value is not None and not positive.
    """
    if clip_value is not None:
        validate_positive(clip_value, "gradient_clip_value")


def validate_defense_layer_config(
    enable_warm_start: bool,
    warm_start_threshold: float,
    enable_cost_guard: bool,
    cost_tolerance: float,
    enable_step_clipping: bool,
    max_step_size: float,
) -> None:
    """Validate 4-layer defense strategy configuration.

    Parameters
    ----------
    enable_warm_start : bool
        Enable Layer 1.
    warm_start_threshold : float
        Warm start threshold.
    enable_cost_guard : bool
        Enable Layer 3.
    cost_tolerance : float
        Cost increase tolerance.
    enable_step_clipping : bool
        Enable Layer 4.
    max_step_size : float
        Maximum step size.

    Raises
    ------
    ConfigValidationError
        If any parameter is invalid.
    """
    # Layer 1: Warm start detection
    if enable_warm_start:
        validate_range(
            warm_start_threshold,
            0,
            1,
            "warm_start_threshold",
            inclusive_min=False,
            inclusive_max=False,
        )

    # Layer 3: Cost-increase guard
    if enable_cost_guard:
        validate_range(
            cost_tolerance,
            0,
            1,
            "cost_increase_tolerance",
            inclusive_min=True,
            inclusive_max=True,
        )

    # Layer 4: Step clipping
    if enable_step_clipping:
        validate_positive(max_step_size, "max_warmup_step_size")


def validate_residual_weighting_config(
    enabled: bool,
    weights: Any,
) -> None:
    """Validate residual weighting configuration.

    Residual weighting allows users to assign different importance to
    different data points or groups of data points during optimization.
    This is useful for:
    - Heteroscedastic data (varying noise levels)
    - Emphasizing certain regions of the data
    - Down-weighting outliers
    - Domain-specific weighting schemes

    Parameters
    ----------
    enabled : bool
        Whether residual weighting is enabled.
    weights : array-like or None
        Weight array. Can be either:
        - Per-group weights of shape (n_groups,) with group_indices provided
        - Per-point weights of shape (n_data,) for direct weighting

    Raises
    ------
    ConfigValidationError
        If configuration is invalid.
    """
    if not enabled:
        return

    if weights is None:
        raise ConfigValidationError(
            "residual_weights must be provided when enable_residual_weighting=True",
        )

    # Check that weights is array-like with positive values
    import numpy as np

    try:
        weights_arr = np.asarray(weights)
    except (ValueError, TypeError) as e:
        raise ConfigValidationError(f"residual_weights must be array-like: {e}") from e

    if weights_arr.ndim != 1:
        raise ConfigValidationError(
            f"residual_weights must be 1D array, got {weights_arr.ndim}D",
        )

    if len(weights_arr) == 0:
        raise ConfigValidationError("residual_weights must not be empty")

    # the optimizer casts to float64 and would silently keep only the real part
    if np.iscomplexobj(weights_arr):
        raise ConfigValidationError("residual_weights must be real, got complex values")

    # strings/objects fail the comparisons below with a bare TypeError; bool is not a weight
    if not np.issubdtype(weights_arr.dtype, np.number):
        raise ConfigValidationError(
            f"residual_weights must be numeric, got dtype {weights_arr.dtype}",
        )

    if not np.all(np.isfinite(weights_arr)) or np.any(weights_arr <= 0):
        raise ConfigValidationError("residual_weights must all be positive and finite")


def validate_multistart_config(
    enabled: bool,
    n_starts: int,
    sampler: str,
    elimination_fraction: float,
    elimination_rounds: int,
    batches_per_round: int,
    scale_factor: float,
) -> None:
    """Validate multi-start optimization configuration.

    Parameters
    ----------
    enabled : bool
        Whether multi-start is enabled.
    n_starts : int
        Number of starting points.
    sampler : str
        Sampling method.
    elimination_fraction : float
        Fraction to eliminate per round.
    elimination_rounds : int
        Number of rounds.
    batches_per_round : int
        Batches per round.
    scale_factor : float
        Scale factor for sampling.

    Raises
    ------
    ConfigValidationError
        If any parameter is invalid. The fields are checked even when
        multi-start is disabled (they can be enabled later and are coerced to
        int); only then is ``n_starts=0`` accepted.
    """
    if enabled:
        validate_positive_int(n_starts, "n_starts")
    else:
        validate_non_negative_int(n_starts, "n_starts")

    validate_multistart_sampler(sampler)
    validate_range(
        elimination_fraction,
        0,
        1,
        "elimination_fraction",
        inclusive_min=False,
        inclusive_max=False,
    )
    validate_non_negative_int(elimination_rounds, "elimination_rounds")
    validate_positive_int(batches_per_round, "batches_per_round")
    validate_positive(scale_factor, "scale_factor")
