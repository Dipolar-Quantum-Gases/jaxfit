"""
Smart Parameter Bounds Inference
=================================

This module provides automatic inference of reasonable parameter bounds based on
data characteristics and model structure.

Key Features:
- Data-driven bound estimation from x/y ranges
- Model-aware heuristics for common function types
- Conservative bounds that avoid over-constraining
- Support for user-provided partial bounds

Examples
--------
>>> from nlsq.precision.bound_inference import infer_bounds
>>>
>>> bounds = infer_bounds(xdata, ydata, p0=[1, 0.5, 0.1])
>>> print(f"Lower bounds: {bounds[0]}")
>>> print(f"Upper bounds: {bounds[1]}")
"""

from typing import Any

import numpy as np

from nlsq.config import require_x64

__all__ = [
    "BoundsInference",
    "infer_bounds",
    "infer_bounds_for_multistart",
    "merge_bounds",
]


class BoundsInference:
    """
    Infer reasonable parameter bounds from data characteristics.

    This class implements heuristics to estimate parameter bounds that help
    constrain optimization without being overly restrictive. The bounds are
    based on data ranges, parameter scales, and common patterns.

    Parameters
    ----------
    xdata : array_like
        Independent variable data
    ydata : array_like
        Dependent variable data
    p0 : array_like
        Initial parameter guess
    safety_factor : float, optional
        Multiplier for bound ranges (larger = more conservative). Default: 10.0
    enforce_positivity : bool, optional
        Force all bounds to be non-negative if p0 is positive. Default: True

    Attributes
    ----------
    x_min, x_max : float
        Range of independent variable
    y_min, y_max : float
        Range of dependent variable
    x_range, y_range : float
        Span of data

    Examples
    --------
    >>> x = np.linspace(0, 10, 100)
    >>> y = 2.5 * np.exp(-0.5 * x) + 1.0
    >>> p0 = [2.0, 0.5, 1.0]
    >>>
    >>> inference = BoundsInference(x, y, p0)
    >>> bounds = inference.infer()
    >>> print(bounds)
    (array([0.  , 0.01, 0.  ]), array([20.,  5., 10.]))
    """

    def __init__(
        self,
        xdata,
        ydata,
        p0,
        safety_factor: float = 10.0,
        enforce_positivity: bool = True,
    ):
        """Initialize bounds inference.

        Parameters
        ----------
        xdata : array_like
            Independent variable data. Converted to ``float64``.
        ydata : array_like
            Dependent variable data. Converted to ``float64``.
        p0 : array_like
            Initial parameter guess.
        safety_factor : float, optional
            Multiplier for bound ranges. Must be finite and ``>= 1``.
        enforce_positivity : bool, optional
            Force bounds to be non-negative when ``p0`` is positive.

        Raises
        ------
        ValueError
            If ``p0``, ``xdata`` or ``ydata`` contains non-finite values, or
            if ``safety_factor`` is not finite and ``>= 1``.
        """
        # float64 so integer / float16 data cannot wrap or overflow in ranges
        self.xdata = np.asarray(xdata, dtype=np.float64)
        self.ydata = np.asarray(ydata, dtype=np.float64)
        self.p0 = np.atleast_1d(np.asarray(p0, dtype=np.float64))
        if not np.isfinite(self.p0).all():
            raise ValueError("p0 must be finite to infer bounds")
        if not (np.isfinite(safety_factor) and safety_factor >= 1):
            raise ValueError(
                f"safety_factor must be finite and >= 1, got {safety_factor!r}"
            )
        self.safety_factor = safety_factor
        self.enforce_positivity = enforce_positivity

        # NaN would otherwise propagate into some bounds (and be dropped from
        # others by Python's min/max), returning bounds that look valid.
        if not (np.isfinite(self.xdata).all() and np.isfinite(self.ydata).all()):
            raise ValueError("xdata and ydata must be finite to infer bounds")

        # Data statistics
        self.x_min = np.min(self.xdata)
        self.x_max = np.max(self.xdata)
        self.y_min = np.min(self.ydata)
        self.y_max = np.max(self.ydata)

        self.x_range = self.x_max - self.x_min
        self.y_range = self.y_max - self.y_min

        # Handle edge cases
        if self.x_range == 0:
            self.x_range = 1.0
        if self.y_range == 0:
            self.y_range = 1.0

    def infer(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Infer bounds for all parameters.

        Returns
        -------
        lower_bounds : ndarray
            Lower bounds for each parameter
        upper_bounds : ndarray
            Upper bounds for each parameter
        """
        n_params = len(self.p0)
        lower = np.zeros(n_params)
        upper = np.zeros(n_params)

        for i in range(n_params):
            lower[i], upper[i] = self._infer_parameter_bounds(i)

        return lower, upper

    def _infer_parameter_bounds(self, param_idx: int) -> tuple[float, float]:
        """
        Infer bounds for a single parameter.

        Parameters
        ----------
        param_idx : int
            Index of parameter in p0

        Returns
        -------
        lower : float
            Lower bound
        upper : float
            Upper bound
        """
        p0_val = self.p0[param_idx]

        # Strategy 1: Bounds based on parameter magnitude
        if p0_val != 0:
            # Use parameter magnitude as scale. For negative p0, dividing by
            # safety_factor (>1) moves toward zero and multiplying moves away
            # from zero - the opposite of the positive-p0 case - so sort
            # explicitly instead of assuming p0/sf < p0*sf.
            scale = abs(p0_val)
            lower_mag = min(p0_val / self.safety_factor, p0_val * self.safety_factor)
            upper_mag = max(p0_val / self.safety_factor, p0_val * self.safety_factor)
        else:
            # For zero p0, use data range as scale
            scale = max(self.y_range, 1.0)
            lower_mag = -scale * self.safety_factor
            upper_mag = scale * self.safety_factor

        # Strategy 2: Bounds based on data characteristics
        # First parameter often relates to amplitude/scale
        if param_idx == 0:
            # Amplitude usually related to y-range
            lower_data = self.y_min - self.y_range
            upper_data = self.y_max + self.y_range
        # Second parameter often relates to rate/frequency
        elif param_idx == 1:
            # Rate parameters often in range [1/x_range, x_range]
            if self.x_range > 0:
                lower_data = 0.1 / self.x_range
                upper_data = 10.0 / self.x_range
            else:
                lower_data = 0.01
                upper_data = 100.0
        # Third+ parameters often offsets or secondary effects
        else:
            lower_data = self.y_min - self.y_range
            upper_data = self.y_max + self.y_range

        # Combine strategies (take union for safety)
        lower = min(lower_mag, lower_data)
        upper = max(upper_mag, upper_data)

        # Enforce positivity if requested and p0 is positive
        if self.enforce_positivity and p0_val > 0:
            lower = max(0, lower)
            # Also enforce positivity for rate-like parameters (param_idx == 1)
            if param_idx == 1:
                lower = max(min(1e-10, p0_val / self.safety_factor), lower)

        # Ensure lower < upper
        if lower >= upper:
            # Fallback to symmetric bounds around p0
            if p0_val != 0:
                lower = min(p0_val / self.safety_factor, p0_val * self.safety_factor)
                upper = max(p0_val / self.safety_factor, p0_val * self.safety_factor)
            else:
                lower = -self.safety_factor
                upper = self.safety_factor

        return lower, upper


def infer_bounds(
    xdata,
    ydata,
    p0,
    safety_factor: float = 10.0,
    enforce_positivity: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Infer reasonable parameter bounds from data and initial guess.

    This is a convenience function that creates a BoundsInference instance
    and returns the inferred bounds.

    Parameters
    ----------
    xdata : array_like
        Independent variable data
    ydata : array_like
        Dependent variable data
    p0 : array_like
        Initial parameter guess
    safety_factor : float, optional
        Multiplier for bound ranges (larger = more conservative). Default: 10.0
    enforce_positivity : bool, optional
        Force all bounds to be non-negative if p0 is positive. Default: True

    Returns
    -------
    lower_bounds : ndarray
        Lower bounds for each parameter
    upper_bounds : ndarray
        Upper bounds for each parameter

    Examples
    --------
    Basic usage:

    >>> import numpy as np
    >>> x = np.linspace(0, 10, 100)
    >>> y = 2.5 * np.exp(-0.5 * x) + 1.0
    >>> p0 = [2.0, 0.5, 1.0]
    >>> bounds = infer_bounds(x, y, p0)
    >>> print(f"Lower: {bounds[0]}")
    >>> print(f"Upper: {bounds[1]}")

    With custom safety factor:

    >>> bounds = infer_bounds(x, y, p0, safety_factor=20.0)  # More conservative

    Allow negative parameters:

    >>> bounds = infer_bounds(x, y, p0, enforce_positivity=False)
    """
    require_x64()
    inference = BoundsInference(
        xdata,
        ydata,
        p0,
        safety_factor=safety_factor,
        enforce_positivity=enforce_positivity,
    )
    return inference.infer()


def infer_bounds_for_multistart(
    xdata,
    ydata,
    p0,
    user_bounds: tuple | None = None,
    safety_factor: float = 20.0,
    enforce_positivity: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Infer bounds suitable for multi-start LHS sampling.

    This is a wrapper around infer_bounds() with defaults appropriate for
    global exploration in multi-start optimization. Uses a larger safety_factor
    to allow broader exploration of the parameter space.

    Parameters
    ----------
    xdata : array_like
        Independent variable data
    ydata : array_like
        Dependent variable data
    p0 : array_like
        Initial parameter guess (used for centering and scale inference)
    user_bounds : tuple, optional
        User-provided (lower, upper) bounds. If provided and finite, these
        take precedence over inferred bounds.
    safety_factor : float, optional
        Multiplier for bound ranges. Default: 20.0 (larger than standard
        infer_bounds to allow broader exploration)
    enforce_positivity : bool, optional
        Force all bounds to be non-negative if p0 is positive. Default: True

    Returns
    -------
    lower_bounds : ndarray
        Lower bounds suitable for LHS sampling
    upper_bounds : ndarray
        Upper bounds suitable for LHS sampling

    Raises
    ------
    ValueError
        If ``xdata``, ``ydata``, ``p0`` or ``safety_factor`` is rejected by
        :func:`infer_bounds`, if ``user_bounds`` is rejected by
        :func:`merge_bounds`, or if no finite interval with ``lower < upper``
        can be formed for some parameter.

    Notes
    -----
    This function ensures that returned bounds are always finite, which is
    required for Latin Hypercube Sampling. If user provides infinite bounds,
    they are replaced with inferred finite bounds.

    The default safety_factor of 20.0 is larger than the standard 10.0 used
    in infer_bounds() to allow for broader exploration during multi-start
    optimization.

    Examples
    --------
    Basic usage for multi-start:

    >>> import numpy as np
    >>> x = np.linspace(0, 10, 100)
    >>> y = 2.5 * np.exp(-0.5 * x) + 1.0
    >>> p0 = [2.0, 0.5, 1.0]
    >>> bounds = infer_bounds_for_multistart(x, y, p0)
    >>> # bounds will be wider than standard infer_bounds

    With user-provided bounds (finite bounds are preserved):

    >>> user_bounds = ([0, 0, 0], [10, np.inf, 5])
    >>> bounds = infer_bounds_for_multistart(x, y, p0, user_bounds=user_bounds)
    >>> # First and third params use user bounds, second is inferred

    See Also
    --------
    infer_bounds : Standard bound inference with smaller safety_factor
    merge_bounds : Merge user-provided and inferred bounds
    """
    p0 = np.atleast_1d(np.asarray(p0, dtype=np.float64))

    # Infer bounds with larger safety factor for exploration
    inferred_bounds = infer_bounds(
        xdata,
        ydata,
        p0,
        safety_factor=safety_factor,
        enforce_positivity=enforce_positivity,
    )

    # If user provides bounds, merge them
    if user_bounds is not None:
        merged_bounds = merge_bounds(inferred_bounds, user_bounds)
    else:
        merged_bounds = inferred_bounds

    # Ensure all bounds are finite (required for LHS)
    lower, upper = merged_bounds

    # Replace any remaining infinities with inferred values
    inferred_lower, inferred_upper = inferred_bounds

    lower = np.where(np.isfinite(lower), lower, inferred_lower)
    upper = np.where(np.isfinite(upper), upper, inferred_upper)

    # A finite user side beyond the inferred opposite side leaves lower >= upper
    # (e.g. user lb=100 vs inferred ub=20): widen the filled-in side instead.
    lo_m, hi_m = np.asarray(merged_bounds[0]), np.asarray(merged_bounds[1])
    span = np.maximum(np.abs(np.where(np.isfinite(lo_m), lo_m, hi_m)), 1.0)
    with np.errstate(over="ignore"):
        span = np.where(np.isfinite(span), span, 1.0) * safety_factor
        up_cand = lo_m + span
        lo_cand = hi_m - span
    # An overflowing candidate falls back to the largest representable endpoint.
    fmax = np.finfo(np.float64).max
    up_cand = np.where(np.isfinite(up_cand), up_cand, fmax)
    lo_cand = np.where(np.isfinite(lo_cand), lo_cand, -fmax)
    bad = lower >= upper
    upper = np.where(bad & np.isfinite(lo_m) & ~np.isfinite(hi_m), up_cand, upper)
    lower = np.where(bad & ~np.isfinite(lo_m) & np.isfinite(hi_m), lo_cand, lower)

    # Final check: if bounds are still not finite, use fallback
    # Vectorized fallback for lower bounds
    if not np.all(np.isfinite(lower)):
        # Create fallback values vectorized based on p0 sign
        # p0 > 0: use p0 / safety_factor
        # p0 < 0: use p0 * safety_factor
        # p0 == 0: use -safety_factor
        fallback_lower = np.where(
            p0 > 0,
            p0 / safety_factor,
            np.where(p0 < 0, p0 * safety_factor, -safety_factor),
        )
        # Apply fallback only where lower is not finite
        lower = np.where(np.isfinite(lower), lower, fallback_lower)

    # Vectorized fallback for upper bounds
    if not np.all(np.isfinite(upper)):
        # Create fallback values vectorized based on p0 sign
        # p0 > 0: use p0 * safety_factor
        # p0 < 0: use p0 / safety_factor
        # p0 == 0: use safety_factor
        fallback_upper = np.where(
            p0 > 0,
            p0 * safety_factor,
            np.where(p0 < 0, p0 / safety_factor, safety_factor),
        )
        # Apply fallback only where upper is not finite
        upper = np.where(np.isfinite(upper), upper, fallback_upper)

    # LHS needs a finite, ordered box; a user bound no fallback can bracket
    # (crossed, or beyond the float range) must fail loudly, not sample garbage.
    invalid = ~(np.isfinite(lower) & np.isfinite(upper) & (lower < upper))
    if invalid.any():
        raise ValueError(
            "Cannot form a finite multistart interval with lower < upper for "
            f"parameter(s) {np.flatnonzero(invalid).tolist()}; check bounds"
        )

    return lower, upper


def merge_bounds(
    inferred_bounds: tuple[np.ndarray, np.ndarray],
    user_bounds: tuple | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Merge user-provided bounds with inferred bounds.

    User-provided bounds take precedence. If user provides partial bounds
    (e.g., only lower or only for some parameters), the remaining bounds
    are filled from inferred bounds.

    Parameters
    ----------
    inferred_bounds : tuple of ndarray
        Inferred (lower, upper) bounds
    user_bounds : tuple of array_like or None, optional
        User-provided (lower, upper) bounds. Can contain -np.inf or np.inf
        for unbounded parameters.

    Returns
    -------
    lower_bounds : ndarray
        Merged lower bounds
    upper_bounds : ndarray
        Merged upper bounds

    Raises
    ------
    ValueError
        If ``user_bounds`` contains NaN, a ``+inf`` lower bound or a ``-inf``
        upper bound, or if a user bound is not a scalar or a 1-D array with
        one element per inferred parameter.

    Notes
    -----
    - If user provides -np.inf for lower bound, use inferred lower bound
    - If user provides np.inf for upper bound, use inferred upper bound
    - Scalar user bounds are broadcast to all parameters
    - NaN, ``+inf`` lower or ``-inf`` upper user bounds raise ``ValueError``

    Examples
    --------
    >>> inferred = (np.array([0, 0, 0]), np.array([10, 5, 10]))
    >>> user = (np.array([1, -np.inf, 0]), np.array([5, np.inf, 10]))
    >>> merged = merge_bounds(inferred, user)
    >>> print(merged)
    (array([1., 0., 0.]), array([5., 5., 10.]))
    """
    lower_inferred, upper_inferred = inferred_bounds

    if user_bounds is None:
        return lower_inferred, upper_inferred

    lower_user, upper_user = user_bounds

    # Only -inf (lower) / +inf (upper) mean "unbounded"; anything else
    # non-finite is a malformed constraint, not a request for inferred bounds.
    lower_user_arr = np.atleast_1d(np.asarray(lower_user, dtype=np.float64))
    upper_user_arr = np.atleast_1d(np.asarray(upper_user, dtype=np.float64))
    if (
        np.isnan(lower_user_arr).any()
        or np.isnan(upper_user_arr).any()
        or np.isposinf(lower_user_arr).any()
        or np.isneginf(upper_user_arr).any()
    ):
        raise ValueError(
            "user bounds must not contain NaN, +inf lower or -inf upper values"
        )

    # A scalar or one value per parameter: a column/matrix would broadcast against
    # the parameter vector into a multidimensional "box".
    n_inferred = np.size(lower_inferred)
    for name, arr in (("lower", lower_user_arr), ("upper", upper_user_arr)):
        if arr.ndim > 1 or arr.size not in (1, n_inferred):
            raise ValueError(
                f"user {name} bounds must be a scalar or have {n_inferred} "
                f"elements, got shape {arr.shape}"
            )

    # Check if user bounds are effectively infinite (all -inf, all +inf)
    if np.all(np.isneginf(lower_user_arr)) and np.all(np.isposinf(upper_user_arr)):
        return lower_inferred, upper_inferred

    lower_user = lower_user_arr
    upper_user = upper_user_arr

    # Broadcast scalar bounds to all parameters
    n_params = len(lower_inferred)
    if len(lower_user) == 1:
        lower_user = np.full(n_params, lower_user[0])
    if len(upper_user) == 1:
        upper_user = np.full(n_params, upper_user[0])

    # Merge bounds: user takes precedence, but use inferred for inf values
    lower_merged = np.where(np.isfinite(lower_user), lower_user, lower_inferred)
    upper_merged = np.where(np.isfinite(upper_user), upper_user, upper_inferred)

    # A user side can sit past the inferred opposite side (e.g. user lb above
    # the inferred ub); then keep the user's bounds as given.
    crossed = lower_merged >= upper_merged
    lower_merged = np.where(crossed, lower_user, lower_merged)
    upper_merged = np.where(crossed, upper_user, upper_merged)

    return lower_merged, upper_merged


def analyze_bounds_quality(
    bounds: tuple[np.ndarray, np.ndarray],
    p0: np.ndarray,
) -> dict[str, Any]:
    """
    Analyze quality and characteristics of parameter bounds.

    Parameters
    ----------
    bounds : tuple of ndarray
        (lower, upper) bounds
    p0 : ndarray
        Initial parameter guess

    Returns
    -------
    analysis : dict
        Dictionary with quality metrics:

        - is_feasible: bool, whether p0 is within bounds
        - bound_ratios: ndarray, upper/lower ratios for each parameter
          (lower < 0: bound width divided by ``abs(p0)``, or by the larger
          bound magnitude where ``p0`` is 0)
        - avg_bound_ratio: float, geometric mean of bound ratios
        - tight_parameters: list, indices of tightly constrained parameters
        - loose_parameters: list, indices of loosely constrained parameters

    Examples
    --------
    >>> bounds = (np.array([0, 0]), np.array([10, 100]))
    >>> p0 = np.array([5, 50])
    >>> analysis = analyze_bounds_quality(bounds, p0)
    >>> print(f"Feasible: {analysis['is_feasible']}")
    >>> print(f"Average bound ratio: {analysis['avg_bound_ratio']:.1f}")
    """
    lower, upper = (np.asarray(b) for b in bounds)
    p0 = np.asarray(p0)

    # Check feasibility (vectorized), before float64 can round large integers
    is_feasible = np.all((p0 >= lower) & (p0 <= upper))

    # float64 so integer bounds cannot wrap in ub - lb or abs()
    lower, upper, p0 = (np.asarray(a, dtype=float) for a in (lower, upper, p0))

    # Compute bound ratios vectorized
    # Case 1: lower > 0 -> ratio = upper / lower
    # Case 2: lower == 0 and upper > 0 -> ratio = inf
    # Case 3: lower < 0 -> ratio = (upper - lower) / |p0| (width vs. parameter scale)

    # Vectorized computation of bound ratios
    abs_lower = np.abs(lower)
    abs_upper = np.abs(upper)
    max_abs = np.maximum(abs_lower, abs_upper)

    # Create safe divisor to avoid divide by zero warning
    # Use 1.0 where lower <= 0, actual lower value where lower > 0
    safe_lower = np.where(lower > 0, lower, 1.0)
    # an infinite bound must not become the divisor: inf / inf is nan
    safe_max_abs = np.where((max_abs > 0) & np.isfinite(max_abs), max_abs, 1.0)

    # Compute all three cases with safe divisors
    # Case 1: lower > 0 -> upper / lower
    ratio_positive_lower = upper / safe_lower

    # Case 2: lower == 0 and upper > 0 -> inf
    # Case 3: lower < 0 -> (upper - lower) / |p0|; the old max(|lower|, |upper|)
    # divisor capped the ratio at 2, labelling every straddling interval tight
    p0_scale = np.where(np.abs(p0) > 0, np.abs(p0), safe_max_abs)
    ratio_negative_lower = (upper - lower) / p0_scale

    # Select the appropriate ratio based on lower bound value
    bound_ratios = np.where(
        lower > 0,
        ratio_positive_lower,
        np.where((lower == 0) & (upper > 0), np.inf, ratio_negative_lower),
    )

    # Geometric mean of finite ratios
    finite_ratios = bound_ratios[np.isfinite(bound_ratios)]
    if len(finite_ratios) > 0:
        avg_bound_ratio = np.exp(np.mean(np.log(finite_ratios)))
    else:
        avg_bound_ratio = np.inf

    # Identify tight and loose parameters (vectorized)
    tight_parameters = list(np.where(bound_ratios < 5.0)[0])
    loose_parameters = list(np.where(bound_ratios > 50.0)[0])

    return {
        "is_feasible": bool(is_feasible),
        "bound_ratios": bound_ratios,
        "avg_bound_ratio": float(avg_bound_ratio),
        "tight_parameters": tight_parameters,
        "loose_parameters": loose_parameters,
    }
