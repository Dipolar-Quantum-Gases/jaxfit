"""Input preparation for ``curve_fit``: ``prepare_problem``.

One pipeline turns the raw ``curve_fit`` arguments into a ``PreparedProblem``.
The step order is fixed and is the contract of this module:

1. parameter count (and ``p0='auto'`` estimation), solver validation, bounds/``p0``;
2. validation, array conversion and length check, then NaN removal when
   ``nan_policy='omit'`` (``sigma`` and a caller ``data_mask`` are realigned to
   the surviving rows) -- before method selection, so the selector's
   data-driven heuristics never see NaN/Inf rows that ``omit`` asked to remove;
3. method selection (on the cleaned, unpadded data);
4. mask construction and padding to ``flength``.

Downstream the effective point count is ``PreparedProblem.n_effective`` (the
number of unmasked rows), not ``m_real``: it drives the covariance
degrees of freedom. ``len_diff`` is the padding length and feeds the sigma
transform.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from inspect import signature
from typing import Any, overload

import jax.numpy as jnp
import numpy as np

from nlsq.common_scipy import EPS
from nlsq.core._option_checks import (
    has_complex,
    require_real,
)
from nlsq.core.least_squares import prepare_bounds
from nlsq.utils.logging import NLSQLogger, get_logger
from nlsq.utils.validators import InputValidator

__all__ = ["PrepareContext", "PreparedProblem", "prepare_problem"]


@dataclass(frozen=True)
class PrepareContext:
    """``CurveFit`` state that input preparation reads.

    Callers that do not pad and do not use stability checks pass nothing.
    ``logger`` and ``validator`` default to a ``curve_fit`` logger and a
    fast-mode ``InputValidator``.
    """

    flength: float | None = None  # integral length; a float such as 1e6 is accepted
    use_dynamic_sizing: bool = False
    enable_stability: bool = False
    # Layout of multi-dimensional x for the x/y length check only: True is
    # (n_features, n_points) (standard path); hybrid streaming passes False for
    # (n_points, n_features). NaN omission (nan_policy="omit") and padding honour
    # this layout (row mask on axis 0 when False, column mask on the last axis when True).
    x_points_axis_last: bool = True
    validator: InputValidator = field(
        default_factory=lambda: InputValidator(fast_mode=True)
    )
    logger: NLSQLogger = field(default_factory=lambda: get_logger("curve_fit"))


@dataclass(frozen=True)
class PreparedProblem:
    """Validated, cleaned and (optionally) padded ``curve_fit`` inputs.

    Field mapping from the legacy 13-tuple ``(n, p0, xdata, ydata, data_mask,
    method, lb, ub, m, len_diff, should_pad, none_mask, sigma)``:
    ``xdata -> x``, ``ydata -> y``, ``data_mask -> mask``, ``m -> m_real``;
    the rest keep their names. ``n_effective`` is derived.
    """

    n: int
    p0: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    x: Any
    y: Any
    sigma: Any | None
    mask: np.ndarray
    method: str
    m_real: int
    n_effective: int
    len_diff: int
    should_pad: bool
    none_mask: bool


def _is_auto_p0(p0: object) -> bool:
    """True if p0 is the "auto" sentinel requesting parameter estimation.

    p0="auto" is a control-flow sentinel, not literal parameter data --
    np.atleast_1d("auto")/np.asarray("auto") would otherwise treat it as a
    1-element string array, miscounting n_params as 1 regardless of the
    model's real parameter count.
    """
    return isinstance(p0, str) and p0 == "auto"


def _initialize_feasible(lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    """Initialize feasible parameters for optimization.

    This function initializes feasible parameters for optimization based on the
    lower and upper bounds of the variables. If both bounds are finite, the
    feasible parameters are set to the midpoint between the bounds. If only the
    lower bound is finite, the feasible parameters are set to the lower bound
    plus 1. If only the upper bound is finite, the feasible parameters are set
    to the upper bound minus 1. If neither bound is finite, the feasible
    parameters are set to 1.

    Parameters
    ----------
    lb : np.ndarray
        The lower bounds of the variables.
    ub : np.ndarray
        The upper bounds of the variables.

    Returns
    -------
    np.ndarray
        The initialized feasible parameters.
    """

    p0 = np.ones_like(lb)
    lb_finite = np.isfinite(lb)
    ub_finite = np.isfinite(ub)

    mask = lb_finite & ub_finite
    p0[mask] = 0.5 * lb[mask] + 0.5 * ub[mask]

    mask = lb_finite & ~ub_finite
    p0[mask] = lb[mask] + 1

    mask = ~lb_finite & ub_finite
    p0[mask] = ub[mask] - 1

    return p0


def pad_fit_data(
    xdata: np.ndarray,
    ydata: np.ndarray,
    xdims: int,
    len_diff: int,
    points_axis_last: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Pad fit data to match the fixed input data length.

    This function pads the input data arrays with small values to match the
    fixed input data length to avoid JAX retracing the JITted functions.
    The padding is added along the points axis of the `xdata` array if it's
    multidimensional data (the last axis, or the first when
    ``points_axis_last`` is False) otherwise along the first dimension. The
    small values are chosen to be `EPS`, a global constant defined as a
    very small positive value which avoids numerical issues.

    Parameters
    ----------
    xdata : np.ndarray
        The independent variables of the data.
    ydata : np.ndarray
        The dependent variables of the data.
    xdims : int
        The number of dimensions in the `xdata` array.
    len_diff : int
        The difference in length between the data arrays and the fixed input data length.
    points_axis_last : bool
        Layout of multi-dimensional `xdata`: ``(n_features, n_points)`` when True,
        ``(n_points, n_features)`` when False.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        The padded `xdata` and `ydata` arrays.
    """

    axis = -1 if xdims > 1 and points_axis_last else 0
    pad_shape = list(xdata.shape)
    pad_shape[axis] = len_diff
    xdata = np.concatenate([xdata, EPS * np.ones(pad_shape)], axis=axis)
    ypad = EPS * np.ones([len_diff])
    ydata = np.concatenate([ydata, ypad])
    return xdata, ydata


def _n_params_from_signature(f: Callable) -> int:
    """Count positional fit parameters after the independent variable.

    Variadics and keyword-only options are not fit parameters, as in SciPy.
    """
    return (
        sum(
            p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
            for p in signature(f).parameters.values()
        )
        - 1
    )


_VALID_NAN_POLICIES = frozenset({"raise", "omit", "propagate"})


@overload
def finite_rows(
    xdata: np.ndarray, ydata: np.ndarray, points_axis_last: bool = True
) -> tuple[np.ndarray, np.ndarray]: ...


@overload
def finite_rows(
    xdata: object, ydata: object, points_axis_last: bool = True
) -> tuple[object, object]: ...


def finite_rows(
    xdata: object, ydata: object, points_axis_last: bool = True
) -> tuple[object, object]:
    """Return (xdata, ydata) restricted to rows where both are finite.

    Only 1-D ``xdata``, or 2-D ``xdata`` with the points on the last axis
    ``(k, m)`` (``points_axis_last=True``) or the first axis ``(m, k)``
    (``points_axis_last=False``), of the same length as ``ydata`` is filtered;
    anything else is returned unchanged.

    Parameters
    ----------
    xdata : object
        Independent variable data.
    ydata : object
        Dependent variable data.
    points_axis_last : bool, optional
        Layout of multi-dimensional ``xdata``: points on the last axis when
        True, on the first axis when False.

    Returns
    -------
    tuple
        ``(xdata, ydata)`` with the non-finite rows removed (as float arrays),
        or the inputs unchanged when they cannot be converted to float or are
        not row-aligned.
    """
    try:
        xa, ya = np.asarray(xdata, float), np.asarray(ydata, float)
    except (TypeError, ValueError):
        return xdata, ydata
    pts_axis = -1 if (xa.ndim == 1 or points_axis_last) else 0
    if ya.ndim != 1 or xa.ndim == 0 or xa.shape[pts_axis] != ya.shape[0]:
        return xdata, ydata
    valid = np.isfinite(ya) & _finite_points(xa, points_axis_last)
    return np.compress(valid, xa, axis=pts_axis), ya[valid]


_ALL_ZERO_WEIGHT_MSG = (
    "sigma is infinite for every observation used; nothing to fit "
    "(every row has zero weight)."
)


def reject_complex_inputs(x: Any, y: Any, sigma: Any = None) -> None:
    """Raise ``ValueError`` for complex x/y/sigma (the float casts would drop the
    imaginary part).

    Parameters
    ----------
    x : array_like
        Independent variable data.
    y : array_like
        Dependent variable data.
    sigma : array_like, optional
        Uncertainties in ``y``.

    Raises
    ------
    ValueError
        If ``x``, ``y`` or ``sigma`` holds complex values.
    """
    for name, arr in (("xdata", x), ("ydata", y), ("sigma", sigma)):
        require_real(name, arr)


def _real_weights(sigma: Any) -> np.ndarray | None:
    """``sigma`` as a float array, or None when it carries no real weight information.

    Complex and datetime dtypes are never cast (the explicit input validation
    reports them); object/string/extension (bfloat16, float8) dtypes are converted
    when every entry is a real number and otherwise give None.
    """
    try:
        raw = np.asarray(sigma)
        if raw.dtype.kind in "cMm" or has_complex(raw):
            return None
        return raw.astype(float, copy=False)  # callers only read it
    except (TypeError, ValueError):
        return None


def coerce_real_sigma(sigma: Any) -> Any:
    """An in-memory object-dtype ``sigma`` of real numbers as a float array.

    Other inputs (None, float arrays, complex, out-of-core sources) are returned
    as given; downstream code may then use float ufuncs such as ``np.isinf``.

    Parameters
    ----------
    sigma : object
        Uncertainties as supplied by the caller.

    Returns
    -------
    object
        A float ``ndarray`` when ``sigma`` is an object-dtype array whose
        entries are all real numbers, otherwise ``sigma`` unchanged.
    """
    if isinstance(sigma, np.ndarray) and sigma.dtype == object:
        real = _real_weights(sigma)
        if real is not None:
            return real
    return sigma


def zero_weight_rows(sigma: Any, mask: np.ndarray) -> int:
    """Used rows with ``sigma=inf`` (1-D sigma): zero weight, so not observations.

    ``mask`` may be longer than ``sigma`` (padded data); the extra rows are padding.

    Parameters
    ----------
    sigma : array_like or None
        Uncertainties in ``ydata``; only a 1-D ``sigma`` is counted.
    mask : np.ndarray
        Boolean mask of the rows used by the fit.

    Returns
    -------
    int
        Number of used rows whose ``sigma`` is infinite; 0 when ``sigma`` is
        None, not 1-D or numeric, or longer than ``mask``.
    """
    s = None if sigma is None else _real_weights(sigma)
    if s is None or s.ndim != 1 or s.shape[0] > mask.shape[0]:
        return 0
    # flength padding is appended after the caller's rows; sigma covers only those
    return int(np.sum(mask[: s.shape[0]] & np.isinf(s)))


def reject_all_zero_weight(sigma: Any, data_mask: Any = None) -> None:
    """Raise ``ValueError`` when every used row has ``sigma=inf`` (nothing weighted).

    Called at the entry of every route so that all of them share one contract.
    Misaligned or non-numeric inputs are left to the route's own validation.

    Parameters
    ----------
    sigma : array_like or float or None
        Uncertainties in ``ydata``. Only in-memory containers are inspected;
        out-of-core sources are not read.
    data_mask : array_like, optional
        Boolean mask of the rows used by the fit. None means every row.

    Raises
    ------
    ValueError
        If every used row has infinite ``sigma`` (a scalar infinite ``sigma``
        counts as every row).
    """
    # In-memory containers only (host or JAX arrays, sequences, numbers): an
    # out-of-core source (memmap/h5py/zarr/lazy loader) must not be read here.
    if not isinstance(
        sigma, (np.ndarray, np.generic, jnp.ndarray, list, tuple, int, float)
    ) or isinstance(sigma, (bool, np.memmap)):
        return
    s = _real_weights(sigma)
    if s is None:
        return
    try:
        if s.ndim == 0:  # a scalar sigma is broadcast over every observation
            if np.isinf(s) and (data_mask is None or np.any(np.asarray(data_mask))):
                raise ValueError(_ALL_ZERO_WEIGHT_MSG)
            return
        if s.ndim != 1:  # a covariance matrix has no zero-weight rows
            return
        mask = (
            np.ones(s.shape, bool) if data_mask is None else np.asarray(data_mask, bool)
        )
    except (TypeError, ValueError) as exc:
        if exc.args == (_ALL_ZERO_WEIGHT_MSG,):
            raise
        return
    if s.shape != mask.shape:
        return
    n_used = int(mask.sum())
    if n_used > 0 and zero_weight_rows(s, mask) == n_used:
        raise ValueError(_ALL_ZERO_WEIGHT_MSG)


def rows_used_by_fit(
    xdata: Any,
    ydata: Any,
    sigma: Any = None,
    data_mask: Any = None,
    nan_policy: str | None = "raise",
    points_axis_last: bool = True,
) -> tuple[Any, Any]:
    """``(xdata, ydata)`` restricted to the rows the fit will use, for ``p0='auto'``.

    Drops rows excluded by ``data_mask``, rows with an infinite 1-D ``sigma``
    entry (zero weight) and, for ``nan_policy='omit'``, rows with non-finite x, y
    or 1-D sigma. Inputs that are not row-aligned are returned unchanged (the
    fit's own validation reports them).

    Parameters
    ----------
    xdata : array_like
        Independent variable data.
    ydata : array_like
        Dependent variable data.
    sigma : array_like, optional
        Uncertainties in ``ydata``; an infinite 1-D entry drops its row (unless
        that would leave no rows), and any non-finite one does when
        ``nan_policy='omit'``.
    data_mask : array_like, optional
        Boolean mask of the rows to keep; ignored if its shape differs from
        ``ydata``.
    nan_policy : {'raise', 'omit', 'propagate'} or None, optional
        Only ``'omit'`` removes non-finite rows here.
    points_axis_last : bool, optional
        Layout of multi-dimensional ``xdata``: points on the last axis when
        True, on the first axis when False.

    Returns
    -------
    tuple
        ``(xdata, ydata)`` restricted to the used rows (as float arrays), or
        the inputs unchanged when nothing is dropped or they are not
        row-aligned.
    """
    try:
        xa, ya = np.asarray(xdata, float), np.asarray(ydata, float)
        pts_axis = -1 if (xa.ndim == 1 or points_axis_last) else 0
        if ya.ndim != 1 or xa.ndim == 0 or xa.shape[pts_axis] != ya.shape[0]:
            return xdata, ydata
        keep = np.ones(ya.shape, bool)
        if data_mask is not None:
            mask = np.asarray(data_mask, bool)
            if mask.shape == ya.shape:
                keep &= mask
        if nan_policy == "omit":
            keep &= _omit_valid_mask(xa, ya, sigma, points_axis_last)
        # shape first: converting a 2-D covariance sigma would copy all of it
        aligned = sigma is not None and np.shape(sigma) == ya.shape
        s = _real_weights(sigma) if aligned else None
        if s is not None:
            weighted = keep & ~np.isinf(s)
            if weighted.any():  # else the fit's all-zero-weight check reports it
                keep = weighted
    except (TypeError, ValueError):
        return xdata, ydata
    if keep.all():
        return xdata, ydata
    return np.compress(keep, xa, axis=pts_axis), ya[keep]


def _finite_points(xdata: np.ndarray, points_axis_last: bool) -> np.ndarray:
    """Per-point finiteness mask of ``xdata`` (1-D, or 2-D in either layout)."""
    if xdata.ndim == 1:
        return np.isfinite(xdata)
    if points_axis_last:
        return np.all(np.isfinite(xdata), axis=tuple(range(xdata.ndim - 1)))
    return np.all(np.isfinite(xdata), axis=tuple(range(1, xdata.ndim)))


def _determine_parameter_count(
    f: Callable,
    p0: np.ndarray | str | None,
    xdata: np.ndarray | None = None,
    ydata: np.ndarray | None = None,
    *,
    ctx: PrepareContext,
) -> tuple[int, np.ndarray | None]:
    """Determine number of fit parameters from p0 or function signature.

    Parameters
    ----------
    f : Callable
        The fit function
    p0 : np.ndarray | None | 'auto'
        Initial parameter guess. If 'auto', will estimate from data
        if xdata and ydata are provided. If None, uses default behavior
        (determined by bounds in _prepare_bounds_and_initial_guess).
    xdata : np.ndarray, optional
        Independent variable data (for auto p0 estimation)
    ydata : np.ndarray, optional
        Dependent variable data (for auto p0 estimation)
    ctx : PrepareContext
        Preparation context; its logger reports the auto-estimate result.

    Returns
    -------
    n : int
        Number of parameters
    p0 : np.ndarray | None
        Validated p0 array (or None if auto-estimation not requested)
    """
    # If p0 is explicitly provided (not None or 'auto'), use it
    if p0 is not None and not _is_auto_p0(p0):
        p0 = np.atleast_1d(p0)
        if p0.ndim > 1:
            raise ValueError(
                f"`p0` must have at most 1 dimension, got shape {p0.shape}"
            )
        n = p0.size
        return n, p0

    # Only auto-estimate if p0='auto' is explicitly requested
    # (not when p0=None, to preserve backward compatibility)
    if _is_auto_p0(p0) and xdata is not None and ydata is not None:
        try:
            # Lazy import to reduce module dependencies
            from nlsq.precision.parameter_estimation import (
                estimate_initial_parameters,
            )

            p0_estimated = estimate_initial_parameters(f, xdata, ydata, p0)
            p0 = np.atleast_1d(p0_estimated)
            n = p0.size
            ctx.logger.debug(
                "Auto-estimated initial parameters",
                p0=p0.tolist(),
                n_params=n,
            )
            return n, p0
        except Exception as e:
            # If auto-estimation fails, fall back to default behavior
            ctx.logger.warning(
                "Auto p0 estimation failed, using defaults",
                error=str(e),
            )
            if any(
                a.kind == a.VAR_POSITIONAL for a in signature(f).parameters.values()
            ):
                raise ValueError(
                    "p0='auto' failed and the number of parameters of a model "
                    "with *args cannot be inferred; provide p0 explicitly."
                ) from e
            p0 = None  # drop the "auto" sentinel so bounds-derived defaults apply

    # Fall back: determine n from function signature, p0 stays None
    # (will be initialized to defaults in _prepare_bounds_and_initial_guess)
    n = _n_params_from_signature(f)
    if n < 1:
        raise ValueError("Unable to determine number of fit parameters.")

    return n, p0  # type: ignore[return-value]  # p0 is only a str for the 'auto' sentinel, which is resolved above


def _validate_solver_config(solver: str, batch_size: int | None) -> None:
    """Validate solver and batch_size configuration.

    Parameters
    ----------
    solver : str
        Solver type
    batch_size : int | None
        Batch size for minibatch solver

    Raises
    ------
    ValueError
        If solver or batch_size is invalid
    """
    valid_solvers = {"auto", "svd", "cg", "lsqr", "minibatch"}
    if solver not in valid_solvers:
        raise ValueError(
            f"Invalid solver '{solver}'. Must be one of {valid_solvers}.",
        )

    if solver == "minibatch" and batch_size is not None and batch_size <= 0:
        raise ValueError("batch_size must be positive when using minibatch solver.")


def _prepare_bounds_and_initial_guess(
    bounds: tuple,
    n: int,
    p0: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prepare bounds and initialize p0 if needed.

    Parameters
    ----------
    bounds : tuple
        Bounds tuple (lower, upper)
    n : int
        Number of parameters
    p0 : np.ndarray | None
        Initial parameter guess

    Returns
    -------
    lb : np.ndarray
        Lower bounds
    ub : np.ndarray
        Upper bounds
    p0 : np.ndarray
        Initial parameter guess (clipped to bounds if necessary)
    """
    lb, ub = prepare_bounds(bounds, n)
    if lb.shape != (n,) or ub.shape != (n,):
        raise ValueError(
            f"`bounds` must have length {n} (number of parameters); got lower "
            f"{lb.shape}, upper {ub.shape}."
        )
    if p0 is None:
        p0 = _initialize_feasible(lb, ub)
    else:
        # Clip p0 to bounds to ensure feasibility. This applies to any
        # p0 (user-supplied or auto-estimated), and is why NLSQ diverges
        # from scipy here: scipy.optimize.curve_fit raises
        # ValueError("x0 is infeasible") for an out-of-bounds p0 instead.
        p0 = np.clip(p0, lb, ub)

    return lb, ub, p0


def _select_optimization_method(
    method: str | None,
    f: Callable,
    xdata: np.ndarray,
    ydata: np.ndarray,
    p0: np.ndarray,
    bounds: tuple,
    kwargs: dict,
    *,
    ctx: PrepareContext,
) -> str:
    """Select optimization method, auto-selecting if needed.

    Parameters
    ----------
    method : str | None
        Optimization method (None for auto-selection)
    f : Callable
        Fit function
    xdata : np.ndarray
        X data
    ydata : np.ndarray
        Y data
    p0 : np.ndarray
        Initial parameter guess
    bounds : tuple
        Bounds tuple
    kwargs : dict
        Additional optimization parameters
    ctx : PrepareContext
        Preparation context; ``enable_stability`` turns on auto-selection and
        its logger reports the choice.

    Returns
    -------
    method : str
        Selected optimization method
    """
    if method is None:
        if ctx.enable_stability:
            # Lazy import to reduce module dependencies
            from nlsq.precision.algorithm_selector import auto_select_algorithm

            recommendations = auto_select_algorithm(f, xdata, ydata, p0, bounds)
            method = recommendations["algorithm"]
            ctx.logger.info(
                "Auto-selected algorithm",
                method=method,
                loss=recommendations.get("loss", "linear"),
            )
            # Only the scaling is applied: injecting the recommended iteration
            # cap or relaxed tolerances would silently truncate/loosen fits that
            # converge with the solver defaults (stability must not change them).
            for key in ["x_scale"]:
                if key in recommendations and key not in kwargs:
                    kwargs[key] = recommendations[key]
        else:
            method = "trf"

    return method


def _used_rows(
    data_mask: np.ndarray | None, omit_mask: np.ndarray | None
) -> np.ndarray | None:
    """Rows that enter the fit: ``data_mask`` AND the rows ``nan_policy='omit'`` keeps."""
    keep = None if data_mask is None else np.asarray(data_mask, dtype=bool)
    if omit_mask is not None and (keep is None or keep.shape == omit_mask.shape):
        keep = omit_mask if keep is None else keep & omit_mask
    return keep


def _neutralize_unused_sigma(
    sigma: np.ndarray | None, keep: np.ndarray | None
) -> np.ndarray | None:
    """Sigma aligned with x/y, with the rows outside ``keep`` set to a neutral unit.

    The full validator needs sigma the same length as ydata, so rows dropped by
    ``nan_policy='omit'`` or excluded by ``data_mask`` are neutralised, not removed.
    """
    if sigma is None or keep is None:
        return sigma
    sigma_arr = np.asarray(sigma, dtype=float)
    drop = ~keep
    if sigma_arr.ndim == 1 and sigma_arr.shape == drop.shape:
        return np.where(drop, 1.0, sigma_arr)
    if sigma_arr.ndim == 2 and sigma_arr.shape == drop.shape * 2:
        out = sigma_arr.copy()
        out[drop, :] = 0.0
        out[:, drop] = 0.0
        out[drop, drop] = 1.0
        return out
    return sigma


def _validate_and_sanitize_inputs(
    f: Callable,
    xdata: np.ndarray,
    ydata: np.ndarray,
    p0: np.ndarray,
    bounds: tuple | None = None,
    check_finite: bool = True,
    sigma: np.ndarray | None = None,
    *,
    ctx: PrepareContext,
    data_mask: np.ndarray | None = None,
    omit_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and sanitize curve fit inputs if stability is enabled.

    ``omit_mask`` (``nan_policy='omit'``) marks the rows that survive omission; sigma
    is validated on those rows only, like ``data_mask``.

    Parameters
    ----------
    f : Callable
        Fit function
    xdata : np.ndarray
        X data
    ydata : np.ndarray
        Y data
    p0 : np.ndarray
        Initial parameter guess
    bounds : tuple, optional
        Normalized ``(lb, ub)`` bounds used for the validator's bounds checks.
    check_finite : bool, optional
        Whether the sigma validation checks for finite values.
    sigma : np.ndarray, optional
        Uncertainties in ``ydata`` (1-D) or a covariance matrix (2-D).
    ctx : PrepareContext
        Preparation context; supplies the validator, the logger and
        ``enable_stability``.
    data_mask : np.ndarray, optional
        Boolean mask of the rows used by the fit; sigma is validated on those
        rows only.
    omit_mask : np.ndarray, optional
        Boolean mask of the rows kept by ``nan_policy='omit'``.

    Returns
    -------
    xdata : np.ndarray
        Cleaned X data
    ydata : np.ndarray
        Cleaned Y data

    Raises
    ------
    ValueError
        If the security-constraint, sigma or (with ``enable_stability``)
        full input validation reports errors.
    """
    # Security constraints (array-size/Jacobian-overflow DoS limits,
    # bounds/parameter range checks) must run regardless of
    # enable_stability -- ctx.enable_stability defaults to False on
    # both CurveFit and the public curve_fit() wrapper, and these
    # checks were previously only reachable through the full
    # validate_curve_fit_inputs() pipeline gated behind it, making them
    # dead code on the default "drop-in scipy.optimize.curve_fit
    # replacement" path.
    security_validator = ctx.validator
    n_params = security_validator._estimate_n_params(f, p0)
    security_errors, security_warnings = (
        security_validator.validate_security_constraints(
            len(ydata),
            n_params,
            bounds,
            p0,
        )
    )
    if security_errors:
        error_msg = f"Input validation failed: {'; '.join(security_errors)}"
        ctx.logger.error("Input validation failed", error=error_msg)
        raise ValueError(error_msg)
    for warning in security_warnings:
        ctx.logger.warning("Input validation warning", warning=warning)

    # Always-on sigma check, independent of enable_stability: a zero sigma gives
    # an infinite weight (previously a misleading "Residuals are not finite").
    # Negative sigma is accepted as in SciPy; strict sigma > 0 is part of the
    # enable_stability validation below.
    # Masked-out rows may legitimately hold bad sigma values (the residual/Jacobian
    # wrappers zero them after weighting), so validate only the rows that are used.
    sigma_chk, ydata_chk = sigma, ydata
    keep = _used_rows(data_mask, omit_mask)
    if sigma is not None and keep is not None:
        sigma_arr = np.asarray(sigma)
        y_arr = np.asarray(ydata)
        if keep.shape == y_arr.shape:
            if sigma_arr.ndim == 1 and sigma_arr.shape == keep.shape:
                sigma_chk, ydata_chk = sigma_arr[keep], y_arr[keep]
            elif sigma_arr.ndim == 2 and sigma_arr.shape == keep.shape * 2:
                sigma_chk, ydata_chk = sigma_arr[np.ix_(keep, keep)], y_arr[keep]
    sigma_errors, _ = security_validator._validate_sigma(
        sigma_chk, ydata_chk, check_finite, strict=False
    )
    if sigma_errors:
        error_msg = f"Input validation failed: {'; '.join(sigma_errors)}"
        ctx.logger.error("Input validation failed", error=error_msg)
        raise ValueError(error_msg)

    sigma_val = _neutralize_unused_sigma(sigma, keep)

    if ctx.enable_stability:
        try:
            errors, warnings_list, xdata_clean, ydata_clean = (
                ctx.validator.validate_curve_fit_inputs(
                    f,
                    xdata,
                    ydata,
                    p0,
                    bounds=bounds,
                    sigma=sigma_val,
                    check_finite=check_finite,
                )
            )

            if errors:
                error_msg = f"Input validation failed: {'; '.join(errors)}"
                ctx.logger.error("Input validation failed", error=error_msg)
                raise ValueError(error_msg)

            for warning in warnings_list:
                ctx.logger.warning("Input validation warning", warning=warning)

            xdata = xdata_clean
            ydata = ydata_clean

        except ValueError as e:
            if "too many values to unpack" not in str(e):
                ctx.logger.error("Input validation failed", error=str(e))
            raise

    return xdata, ydata


def _convert_and_validate_arrays(
    xdata: np.ndarray | tuple | list,
    ydata: np.ndarray,
    check_finite: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert inputs to arrays and validate finiteness.

    Parameters
    ----------
    xdata : array-like
        X data
    ydata : array-like
        Y data
    check_finite : bool
        Whether to check for finite values

    Returns
    -------
    xdata : np.ndarray
        X data as array
    ydata : np.ndarray
        Y data as array
    """
    # Convert ydata
    if check_finite:
        ydata = np.asarray_chkfinite(ydata, float)
    else:
        ydata = np.asarray(ydata, float)

    # Convert xdata
    if hasattr(xdata, "__array__") or isinstance(
        xdata,
        (list, tuple, np.ndarray, jnp.ndarray),
    ):
        if check_finite:
            xdata = np.asarray_chkfinite(xdata, float)
        else:
            xdata = np.asarray(xdata, float)
    else:
        raise ValueError("X needs arrays")

    if ydata.size == 0:
        raise ValueError("`ydata` must not be empty!")

    return xdata, ydata


def _validate_data_lengths(
    xdata: np.ndarray,
    ydata: np.ndarray,
    points_axis_last: bool = True,
) -> tuple[int, int]:
    """Validate that X and Y data lengths match.

    Parameters
    ----------
    xdata : np.ndarray
        X data
    ydata : np.ndarray
        Y data
    points_axis_last : bool, default True
        For multi-dimensional ``xdata``: points on the last axis
        ``(n_features, n_points)`` (standard path) or the first axis
        ``(n_points, n_features)`` (hybrid streaming).

    Returns
    -------
    m : int
        Data length
    xdims : int
        X data dimensionality

    Raises
    ------
    ValueError
        If X and Y lengths don't match
    """
    m = len(ydata)
    xdims = xdata.ndim
    if not isinstance(xdata, tuple) and getattr(xdata, "ndim", None) == 0:
        raise ValueError("xdata must be at least 1-dimensional")
    xlen = len(xdata) if xdims == 1 or not points_axis_last else xdata.shape[-1]
    if xlen != m:
        hint = ""
        if xdims > 1:
            hint = (
                " NLSQ expects multi-dimensional xdata as (n_dims, n_points), "
                "i.e. points on the last axis (transpose an (n_points, n_dims) "
                "array with `.T`)."
                if points_axis_last
                else " This path expects xdata as (n_points, n_dims)."
            )
        raise ValueError(
            f"X and Y data lengths dont match: xdata has shape "
            f"{tuple(xdata.shape)} but ydata has {m} points.{hint}"
        )

    return m, xdims


def _setup_data_mask_and_padding(
    data_mask: np.ndarray | None,
    m: int,
    *,
    ctx: PrepareContext,
) -> tuple[np.ndarray, bool, int, bool]:
    """Setup data mask and compute padding parameters.

    Parameters
    ----------
    data_mask : np.ndarray | None
        Optional data mask
    m : int
        Data length
    ctx : PrepareContext
        Preparation context; ``flength`` and ``use_dynamic_sizing`` decide
        the padding.

    Returns
    -------
    data_mask : np.ndarray
        Data mask array
    none_mask : bool
        Whether data_mask was None on input
    len_diff : int
        Length difference for padding
    should_pad : bool
        Whether padding is needed
    """
    none_mask = data_mask is None
    should_pad = False
    len_diff = 0

    if data_mask is not None:
        data_mask = np.asarray(data_mask, dtype=bool)
        if len(data_mask) != m:
            raise ValueError("Data mask doesn't match data lengths.")
        if m > 0 and not data_mask.any():
            raise ValueError("data_mask excludes every data point; nothing to fit.")

    if ctx.flength is not None:
        len_diff = int(ctx.flength) - m
        if ctx.use_dynamic_sizing:
            should_pad = len_diff > 0
        else:
            should_pad = len_diff >= 0

        if data_mask is None:
            data_mask = np.ones(m, dtype=bool)
        if should_pad and len_diff > 0:
            data_mask = np.concatenate(
                [data_mask, np.zeros(len_diff, dtype=bool)],
            )
    elif data_mask is None:
        data_mask = np.ones(m, dtype=bool)

    return data_mask, none_mask, len_diff, should_pad


def _preprocess_input_data(
    f: Callable,
    xdata: np.ndarray,
    ydata: np.ndarray,
    p0: np.ndarray,
    check_finite: bool,
    nan_policy: str = "raise",
    bounds: tuple | None = None,
    sigma: np.ndarray | None = None,
    *,
    ctx: PrepareContext,
    data_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int, int, np.ndarray | None, np.ndarray | None]:
    """Preprocess input data.

    Parameters
    ----------
    f : Callable
        Model function
    xdata : np.ndarray
        X data
    ydata : np.ndarray
        Y data
    p0 : np.ndarray
        Initial parameter guess
    check_finite : bool
        Whether to check for finite values
    nan_policy : {'raise', 'omit', 'propagate'}, optional
        ``'omit'`` drops rows with non-finite values; ``'omit'`` and
        ``'propagate'`` defer the ``check_finite`` error.
    bounds : tuple, optional
        Normalized ``(lb, ub)`` bounds forwarded to the input validation.
    sigma : np.ndarray, optional
        Uncertainties/weights. When nan_policy='omit', rows dropped for
        non-finite x/y (or a non-finite 1D sigma entry) are also dropped
        from sigma, so the returned sigma stays aligned with xdata/ydata.
    ctx : PrepareContext
        Preparation context; ``x_points_axis_last`` gives the layout of
        multi-dimensional ``xdata``.
    data_mask : np.ndarray, optional
        Caller mask over the original data length, used when validating sigma.

    Returns
    -------
    xdata : np.ndarray
        Validated X data
    ydata : np.ndarray
        Validated Y data
    m : int
        Data length
    xdims : int
        X data dimensionality
    sigma : np.ndarray | None
        Sigma, filtered consistently with xdata/ydata under nan_policy='omit'
    omit_mask : np.ndarray | None
        Boolean mask (over the ORIGINAL pre-omit length) used to filter
        rows, so a caller-supplied data_mask can be realigned the same
        way. None when nan_policy != 'omit'.
    """
    # Defer finiteness raising when nan_policy handles it instead:
    # 'omit' filters invalid rows below, 'propagate' intentionally keeps NaN/Inf.
    effective_check_finite = check_finite and nan_policy not in (
        "omit",
        "propagate",
    )

    omit_pre = None
    if nan_policy == "omit":
        # Rows nan_policy='omit' will drop, known before sigma is validated
        try:
            x_pre = np.asarray(xdata, float)
            y_pre = np.asarray(ydata, float)
            if _finite_points(x_pre, ctx.x_points_axis_last).shape == y_pre.shape:
                omit_pre = _omit_valid_mask(x_pre, y_pre, sigma, ctx.x_points_axis_last)
        except (TypeError, ValueError):
            omit_pre = None  # malformed input: the checks below report it

    # Step 6: Validate and sanitize inputs (if stability enabled).
    # Forward bounds + check_finite so bounds-consistency and finiteness
    # checks are actually exercised (previously they were silently dropped).
    xdata, ydata = _validate_and_sanitize_inputs(
        f,
        xdata,
        ydata,
        p0,
        bounds=bounds,
        check_finite=effective_check_finite,
        sigma=sigma,
        ctx=ctx,
        data_mask=data_mask,
        omit_mask=omit_pre,
    )

    # Step 7: Convert to arrays and validate finiteness
    xdata, ydata = _convert_and_validate_arrays(
        xdata,
        ydata,
        effective_check_finite,
    )

    # Step 8: Validate data lengths
    m, xdims = _validate_data_lengths(xdata, ydata, ctx.x_points_axis_last)

    omit_mask = None
    if nan_policy == "omit":
        xdata, ydata, sigma, m, omit_mask = _omit_nonfinite_rows(
            xdata,
            ydata,
            sigma,
            xdims,
            ctx.x_points_axis_last,
            data_mask,
        )

    return xdata, ydata, m, xdims, sigma, omit_mask


def _omit_valid_mask(
    xdata: np.ndarray,
    ydata: np.ndarray,
    sigma: np.ndarray | None,
    points_axis_last: bool,
) -> np.ndarray:
    """Rows kept by ``nan_policy='omit'``: finite x, y and (1-D) sigma entries."""
    valid_mask = np.isfinite(ydata) & _finite_points(xdata, points_axis_last)
    sigma_arr = np.asarray(sigma) if sigma is not None else None
    if sigma_arr is not None and sigma_arr.ndim == 1:
        valid_mask = valid_mask & np.isfinite(sigma_arr)
    return valid_mask


def _omit_nonfinite_rows(
    xdata: np.ndarray,
    ydata: np.ndarray,
    sigma: np.ndarray | None,
    xdims: int,
    points_axis_last: bool = True,
    data_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, int, np.ndarray]:
    """Drop rows with non-finite x/y (or a non-finite 1D sigma entry).

    Parameters
    ----------
    xdata, ydata : np.ndarray
        Data to filter.
    sigma : np.ndarray | None
        1D sigma is filtered alongside xdata/ydata (rows with a
        non-finite sigma entry are also dropped). A 2D covariance-matrix
        sigma is row/column-extracted to match the same mask.
    xdims : int
        xdata.ndim, to select row-wise vs column-wise masking.
    points_axis_last : bool
        For multi-dimensional ``xdata``: points on the last axis ``(k, m)``
        (standard path) or the first axis ``(m, k)`` (hybrid streaming).
    data_mask : np.ndarray | None
        Caller mask over the original length; non-finite covariance entries on
        rows it excludes are not an error.

    Returns
    -------
    xdata, ydata, sigma, m, omit_mask : filtered data, new data length, and
        the boolean mask (over the ORIGINAL, pre-omit length) used to
        filter — so a caller-supplied data_mask can be filtered the same
        way to stay aligned.
    """
    valid_mask = _omit_valid_mask(xdata, ydata, sigma, points_axis_last)
    sigma_arr = np.asarray(sigma) if sigma is not None else None
    sigma_1d = sigma_arr is not None and sigma_arr.ndim == 1

    if not np.any(valid_mask):
        msg = "nan_policy='omit' removed all data points (every row contained NaN/Inf)."
        raise ValueError(msg)

    omit_mask = valid_mask
    ydata = ydata[valid_mask]
    xdata = (
        xdata[..., valid_mask] if xdims > 1 and points_axis_last else xdata[valid_mask]
    )
    if sigma_1d:
        sigma = sigma_arr[valid_mask]  # type: ignore[index]  # sigma_arr is not None whenever sigma_1d is True
    elif sigma_arr is not None and sigma_arr.ndim == 2:
        sigma = sigma_arr[np.ix_(valid_mask, valid_mask)]
        if data_mask is not None and np.shape(data_mask) != valid_mask.shape:
            data_mask = None  # a wrong-length mask is reported by the caller
        used = _used_rows(data_mask, valid_mask)  # data_mask AND omit-retained
        used_in_sigma = used[valid_mask] if used is not None else None
        block = (
            sigma
            if used_in_sigma is None
            else sigma[np.ix_(used_in_sigma, used_in_sigma)]
        )
        if not np.all(np.isfinite(block)):
            raise ValueError(
                "Sigma covariance matrix contains non-finite values in "
                "valid data rows/columns after NaN filtering",
            )

    return xdata, ydata, sigma, len(ydata), omit_mask


def _apply_padding_if_needed(
    xdata: np.ndarray,
    ydata: np.ndarray,
    xdims: int,
    m: int,
    len_diff: int,
    should_pad: bool,
    *,
    ctx: PrepareContext,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Apply padding to data if needed.

    Parameters
    ----------
    xdata : np.ndarray
        X data
    ydata : np.ndarray
        Y data
    xdims : int
        X data dimensionality
    m : int
        Data length
    len_diff : int
        Length difference
    should_pad : bool
        Whether padding is needed
    ctx : PrepareContext
        Preparation context; ``flength``, ``use_dynamic_sizing`` and
        ``x_points_axis_last`` control the padding.

    Returns
    -------
    xdata : np.ndarray
        Possibly padded X data
    ydata : np.ndarray
        Possibly padded Y data
    len_diff : int
        Updated length difference
    """
    if ctx.flength is not None and should_pad:
        if len_diff > 0:
            xdata, ydata = pad_fit_data(
                xdata, ydata, xdims, len_diff, ctx.x_points_axis_last
            )
    elif ctx.flength is not None and len_diff < 0:
        if ctx.use_dynamic_sizing:
            len_diff = 0
        else:
            ctx.logger.debug(
                "Data size exceeds fixed length, JIT retracing may occur",
                data_size=m,
                flength=ctx.flength,
            )

    return xdata, ydata, len_diff


# Frozen, so one shared default instance is safe (and satisfies ruff B008).
_DEFAULT_CTX = PrepareContext()


def prepare_problem(
    f: Callable,
    x: Any,
    y: Any,
    p0: np.ndarray | str | None = None,
    bounds: tuple = (-np.inf, np.inf),
    sigma: np.ndarray | None = None,
    data_mask: np.ndarray | None = None,
    check_finite: bool = True,
    nan_policy: str = "raise",
    method: str | None = None,
    solver: str = "auto",
    batch_size: int | None = None,
    kwargs: dict | None = None,
    ctx: PrepareContext = _DEFAULT_CTX,
) -> PreparedProblem:
    """Prepare and validate inputs for curve fitting.

    ``kwargs`` is the caller's dict and is mutated in place: nothing is
    consumed, but method auto-selection (``method=None`` with
    ``ctx.enable_stability``) adds an ``x_scale`` default the caller did not set
    (``ftol``/``xtol``/``gtol``/``max_nfev`` are left alone). ``nan_policy`` is passed
    explicitly; the caller reads it from its own ``kwargs``.

    Parameters
    ----------
    f : callable
        Model function ``f(x, *params)``.
    x : array_like
        Independent variable data.
    y : array_like
        Dependent variable data.
    p0 : np.ndarray or 'auto' or None, optional
        Initial parameter guess. ``'auto'`` estimates it from the data; None
        derives it from the bounds, with the parameter count taken from the
        signature of ``f``.
    bounds : tuple, optional
        Parameter bounds as ``(lower, upper)``.
    sigma : np.ndarray, optional
        Uncertainties in ``y`` (1-D) or a covariance matrix (2-D).
    data_mask : np.ndarray, optional
        Boolean mask over the data; ``False`` rows are excluded from the fit.
    check_finite : bool, optional
        Whether to raise on NaN/Inf in the inputs.
    nan_policy : {'raise', 'omit', 'propagate'} or None, optional
        Handling of non-finite values. None behaves as ``'raise'``.
    method : str, optional
        Optimization method. None selects one (``'trf'`` unless
        ``ctx.enable_stability`` auto-selects).
    solver : {'auto', 'svd', 'cg', 'lsqr', 'minibatch'}, optional
        Solver; validated only.
    batch_size : int, optional
        Batch size, validated only when ``solver='minibatch'``.
    kwargs : dict, optional
        The caller's optimization options; mutated in place as described
        above.
    ctx : PrepareContext, optional
        Preparation context (padding length, dynamic sizing, stability,
        validator, logger).

    Returns
    -------
    PreparedProblem
        See the module docstring for the step order and the field mapping
        from the legacy 13-tuple.

    Raises
    ------
    ValueError
        If ``nan_policy``, ``solver`` or ``batch_size`` is invalid; if ``p0`` has
        more than one dimension; if the number of fit parameters cannot be
        determined, or ``p0='auto'`` fails for a model with ``*args``; if
        ``x``, ``y`` or ``sigma`` is complex; if ``x`` and ``y`` lengths or
        the bounds length do not match; if input validation fails or
        ``nan_policy='omit'`` removes every point; if ``data_mask`` has the
        wrong length or excludes every point; or if every used row has
        infinite ``sigma``.
    """
    if kwargs is None:
        kwargs = {}
    if nan_policy is None:  # scipy's default; behaves as 'raise'
        nan_policy = "raise"
    if nan_policy not in _VALID_NAN_POLICIES:
        raise ValueError(
            f"nan_policy must be one of {sorted(_VALID_NAN_POLICIES)}, "
            f"got {nan_policy!r}"
        )
    xdata, ydata = x, y
    reject_complex_inputs(x, y, sigma)

    # Step 1: Determine parameter count and auto-estimate p0 if needed. The
    # estimate runs before masking/NaN removal (steps 5-9), so it must see only
    # the rows the fit will use (data_mask, and nan_policy='omit' non-finite rows).
    if _is_auto_p0(p0):
        x_est, y_est = rows_used_by_fit(
            xdata, ydata, sigma, data_mask, nan_policy, ctx.x_points_axis_last
        )
    else:
        x_est, y_est = xdata, ydata
    n, p0 = _determine_parameter_count(f, p0, x_est, y_est, ctx=ctx)

    # Step 2: Validate solver configuration
    _validate_solver_config(solver, batch_size)

    # Step 3: Log curve fit start
    # Check if bounds are provided (not infinite)
    has_bounds = False
    if isinstance(bounds, tuple) and len(bounds) == 2:
        lower_b, upper_b = bounds
        lower_arr = np.atleast_1d(lower_b)
        upper_arr = np.atleast_1d(upper_b)
        has_bounds = not (
            np.all(np.isneginf(lower_arr)) and np.all(np.isposinf(upper_arr))
        )

    ctx.logger.info(
        "Starting curve fit",
        n_params=n,
        n_data_points=len(ydata),
        method=method or "trf",
        solver=solver,
        batch_size=batch_size if solver == "minibatch" else None,
        has_bounds=has_bounds,
        dynamic_sizing=ctx.use_dynamic_sizing,
    )

    # Step 4: Prepare bounds and initial guess
    lb, ub, p0 = _prepare_bounds_and_initial_guess(bounds, n, p0)

    # Steps 5-7: Preprocess data (validation, conversion, length check,
    # NaN handling) BEFORE method/algorithm auto-selection below — auto
    # selection's data-driven heuristics (percentile/diff/ptp) must not
    # run against NaN/Inf-contaminated data that nan_policy='omit' asked
    # to have removed.
    xdata, ydata, m, xdims, sigma, omit_mask = _preprocess_input_data(
        f,
        xdata,
        ydata,
        p0,
        check_finite,
        nan_policy=nan_policy,
        # Pass the *normalized* (lb, ub) arrays (not the raw bounds tuple,
        # which may be scalar (-inf, inf)) so the validator's bounds checks
        # receive per-parameter arrays of the expected shape.
        bounds=(lb, ub),
        sigma=sigma,
        ctx=ctx,
        data_mask=data_mask,
    )

    # A user-supplied data_mask is sized to the ORIGINAL data length; if
    # nan_policy='omit' dropped rows, realign it the same way so it isn't
    # rejected by _setup_data_mask_and_padding's length check below.
    if data_mask is not None and omit_mask is not None and m != len(omit_mask):
        # A mask the length of the already-shortened data would silently drop
        # the wrong rows; the contract is the original length.
        if len(data_mask) != len(omit_mask):
            raise ValueError("Data mask doesn't match data lengths.")
        data_mask = np.asarray(data_mask)[omit_mask]

    # Step 8: Select optimization method (on cleaned data)
    method = _select_optimization_method(
        method,
        f,
        xdata,
        ydata,
        p0,
        (lb, ub),  # normalized: the caller's bounds may be a scipy Bounds object
        kwargs,
        ctx=ctx,
    )

    # Step 9: Setup data mask and padding parameters
    data_mask, none_mask, len_diff, should_pad = _setup_data_mask_and_padding(
        data_mask,
        m,
        ctx=ctx,
    )

    # Step 10: Apply padding if needed
    xdata, ydata, len_diff = _apply_padding_if_needed(
        xdata,
        ydata,
        xdims,
        m,
        len_diff,
        should_pad,
        ctx=ctx,
    )

    n_used = int(np.sum(data_mask))
    if n_used > 0 and zero_weight_rows(sigma, data_mask) == n_used:
        raise ValueError(_ALL_ZERO_WEIGHT_MSG)
    if n_used > 0 and sigma is not None and np.ndim(sigma) == 0:  # scalar: every row
        reject_all_zero_weight(sigma)

    return PreparedProblem(
        n=n,
        p0=p0,
        lb=lb,
        ub=ub,
        x=xdata,
        y=ydata,
        sigma=sigma,
        mask=data_mask,
        method=method,
        m_real=m,
        n_effective=int(np.sum(data_mask)),
        len_diff=len_diff,
        should_pad=should_pad,
        none_mask=none_mask,
    )
