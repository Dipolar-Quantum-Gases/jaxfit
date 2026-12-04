"""Common curve fitting functions with automatic parameter estimation.

This module provides pre-built functions for common curve fitting tasks.
Each function includes:

- JAX-compatible implementation for GPU/TPU acceleration
- Automatic p0 estimation via `.estimate_p0(xdata, ydata)` method
- Reasonable default bounds via `.bounds()` method
- Comprehensive docstrings with mathematical equations

Examples
--------
Basic usage with automatic parameter estimation:

>>> from nlsq import curve_fit
>>> from nlsq.core.functions import exponential_decay
>>> import numpy as np
>>>
>>> # Generate data
>>> x = np.linspace(0, 5, 50)
>>> y = 3 * np.exp(-0.5 * x) + 1 + np.random.normal(0, 0.1, 50)
>>>
>>> # Fit with automatic p0 estimation
>>> popt, pcov = curve_fit(exponential_decay, x, y, p0='auto')
>>> print(f"Fitted: amplitude={popt[0]:.2f}, rate={popt[1]:.2f}, offset={popt[2]:.2f}")

All functions work seamlessly with NLSQ's auto p0 estimation.

See Also
--------
nlsq.precision.parameter_estimation : Automatic parameter estimation
nlsq.core.minpack.curve_fit : Main curve fitting function
"""

import functools
import warnings
from collections.abc import Callable, Sequence
from typing import Any, Protocol, Union, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np

from nlsq.config import require_x64, to_float64

# Type aliases for clarity
# Note: ArrayLike uses numpy/jax arrays. Lists should be converted to arrays
# before being passed to these functions. ArrayReturn is Any because JAX
# operations return jax.Array which varies based on input type.
ArrayLike = Union[np.ndarray, jnp.ndarray, float]
ArrayReturn = Any  # JAX operations return jax.Array, use Any for flexibility
ParameterList = list[float]
BoundsTuple = tuple[list[float], list[float]]


@runtime_checkable
class FittableFunction(Protocol):
    """Protocol for curve fitting functions with parameter estimation.

    Functions implementing this protocol can be used with `p0='auto'`
    in curve_fit() for automatic initial parameter estimation.
    """

    def __call__(self, x: ArrayLike, *args: float) -> ArrayReturn:
        """Evaluate the function at x with given parameters.

        Parameters
        ----------
        x : ArrayLike
            Independent variable values.
        *args : float
            Model parameters.
        """
        ...

    def estimate_p0(self, xdata: np.ndarray, ydata: np.ndarray) -> ParameterList:
        """Estimate initial parameters from data.

        Parameters
        ----------
        xdata : np.ndarray
            Independent variable data.
        ydata : np.ndarray
            Dependent variable data.
        """
        ...

    def bounds(self) -> BoundsTuple:
        """Return default parameter bounds."""
        ...


def _model_inputs(x, *params):
    """``x`` and the parameters of a built-in model, ready to compute in float64.

    Parameters
    ----------
    x : array_like or tracer
        Independent variable as passed to a built-in model.
    *params : array_like or tracer
        Parameter values as passed to a built-in model.

    Returns
    -------
    tuple
        ``(x, *params)`` in float64 (complex values unchanged); a sequence ``x``
        becomes a JAX array.
    """
    require_x64()  # before asarray, which would otherwise narrow float64 input
    if isinstance(x, Sequence):
        x = jnp.asarray(x)
    return to_float64((x, *params), integers=True)


def _attach_methods(
    func: Callable[..., ArrayLike],
    estimate_p0_func: Callable[[np.ndarray, np.ndarray], ParameterList],
    bounds_func: Callable[[], BoundsTuple],
) -> None:
    """Attach estimate_p0 and bounds methods to a function.

    This is a typed helper that avoids scattered type: ignore comments.
    """

    @functools.wraps(estimate_p0_func)
    def estimate_p0(xdata, ydata):
        # NumPy would otherwise estimate narrow data in its own precision
        data = (np.asarray(xdata), np.asarray(ydata))
        return estimate_p0_func(*to_float64(data, integers=True))

    object.__setattr__(func, "estimate_p0", estimate_p0)
    object.__setattr__(func, "bounds", bounds_func)


# ============================================================================
# Linear Functions
# ============================================================================


def linear(x: ArrayLike, a: float, b: float) -> ArrayReturn:
    """Linear function: y = a*x + b

    Parameters
    ----------
    x : array_like
        Independent variable
    a : float
        Slope
    b : float
        Intercept

    Returns
    -------
    y : array_like
        Dependent variable

    Examples
    --------
    >>> from nlsq import curve_fit
    >>> from nlsq.core.functions import linear
    >>> import numpy as np
    >>>
    >>> x = np.array([1, 2, 3, 4, 5])
    >>> y = 2 * x + 3 + np.random.normal(0, 0.1, 5)
    >>> popt, pcov = curve_fit(linear, x, y, p0='auto')
    >>> print(f"Slope: {popt[0]:.2f}, Intercept: {popt[1]:.2f}")
    """
    x, a, b = _model_inputs(x, a, b)
    return a * x + b


def estimate_p0_linear(xdata: np.ndarray, ydata: np.ndarray) -> ParameterList:
    """Estimate initial parameters for linear function.

    Uses ordinary least squares to estimate slope and intercept.

    Parameters
    ----------
    xdata : ndarray
        Independent variable data
    ydata : ndarray
        Dependent variable data

    Returns
    -------
    p0 : list
        [slope, intercept]
    """
    xdata = np.asarray(xdata)
    ydata = np.asarray(ydata)

    # Ordinary least squares: solve Ax = b where A = [x, 1]
    A = np.vstack([xdata, np.ones(len(xdata))]).T
    try:
        a, b = np.linalg.lstsq(A, ydata, rcond=None)[0]
        return [float(a), float(b)]
    except np.linalg.LinAlgError:
        # Fallback if singular
        return [1.0, float(np.mean(ydata))]


def bounds_linear() -> BoundsTuple:
    """Return default bounds for linear function.

    Returns
    -------
    bounds : tuple
        ([lower_a, lower_b], [upper_a, upper_b])
    """
    return ([-np.inf, -np.inf], [np.inf, np.inf])


# Attach methods to function
_attach_methods(linear, estimate_p0_linear, bounds_linear)


# ============================================================================
# Exponential Functions
# ============================================================================


def exponential_decay(x: ArrayLike, a: float, b: float, c: float) -> ArrayReturn:
    """Exponential decay: y = a * exp(-b*x) + c

    Common for radioactive decay, cooling curves, discharge curves.

    Parameters
    ----------
    x : array_like
        Independent variable (time, distance, etc.)
    a : float
        Amplitude (initial value minus asymptote)
    b : float
        Decay rate (positive, units: 1/x)
    c : float
        Offset (asymptotic value as x → ∞)

    Returns
    -------
    y : array_like
        Dependent variable

    Notes
    -----
    - Half-life: t_half = ln(2) / b
    - Time constant: τ = 1 / b
    - At x=0: y = a + c
    - As x→∞: y → c

    Examples
    --------
    >>> from nlsq import curve_fit
    >>> from nlsq.core.functions import exponential_decay
    >>> import numpy as np
    >>>
    >>> # Radioactive decay with half-life = ln(2)/0.5 ≈ 1.4
    >>> x = np.linspace(0, 10, 100)
    >>> y = 100 * np.exp(-0.5 * x) + 10 + np.random.normal(0, 2, 100)
    >>> popt, pcov = curve_fit(exponential_decay, x, y, p0='auto')
    >>> print(f"Half-life: {np.log(2)/popt[1]:.2f}")
    """
    x, a, b, c = _model_inputs(x, a, b, c)
    return a * jnp.exp(-b * x) + c


def _amplitude_at_origin(amplitude: float, exponent: float) -> float:
    """``amplitude * exp(exponent)``; raise instead of returning an overflowed guess."""
    # Log space: exp(exponent) alone can over/underflow while the product is
    # representable (e.g. 1e100 * exp(-750)); exponentiate once, with the sign.
    amplitude = float(amplitude)
    with np.errstate(over="ignore", divide="ignore"):
        value = (
            float(np.copysign(np.exp(np.log(abs(amplitude)) + exponent), amplitude))
            if amplitude != 0.0
            else 0.0
        )
    # A nonzero amplitude that underflows to 0 is as unrepresentable as an overflow.
    if not np.isfinite(value) or (value == 0.0 and amplitude != 0.0):
        raise ValueError(
            "estimate_p0: the exponential amplitude at x = 0 is not representable in "
            "float64 for this x range; shift xdata towards 0 or pass p0 explicitly."
        )
    return value


def estimate_p0_exponential_decay(
    xdata: np.ndarray,
    ydata: np.ndarray,
) -> ParameterList:
    """Estimate initial parameters for exponential decay.

    Strategy:
    - Amplitude (a): range of y values
    - Offset (c): minimum y value (asymptote)
    - Rate (b): estimated from half-life

    Parameters
    ----------
    xdata : ndarray
        Independent variable data
    ydata : ndarray
        Dependent variable data

    Returns
    -------
    p0 : list
        [amplitude, rate, offset]
    """
    # float64: signed amplitude/midpoint arithmetic wraps for unsigned/int inputs
    xdata = np.asarray(xdata, dtype=np.float64)
    ydata = np.asarray(ydata, dtype=np.float64)

    y_max = np.max(ydata)
    y_min = np.min(ydata)

    # Direction from the two ends of the data: a rising (charging) curve
    # a*exp(-b x)+c has a < 0 and approaches c = y_max from below.
    order = np.argsort(xdata, kind="stable")
    rising = bool(ydata[order[-1]] > ydata[order[0]])
    a = -(y_max - y_min) if rising else y_max - y_min
    c = y_max if rising else y_min
    start_idx = np.argmin(ydata) if rising else np.argmax(ydata)

    # Estimate decay rate from half-life
    # Find where y ≈ (y_max + y_min) / 2
    half_val = (y_max + y_min) / 2

    try:
        # Find closest point to half value
        half_idx = np.argmin(np.abs(ydata - half_val))
        # half-life is measured from the start of the decay, not from x = 0
        x_half = xdata[half_idx] - xdata[start_idx]

        if x_half != 0:
            b = np.log(2) / abs(x_half)
        else:
            # Fallback: estimate from x range
            x_range = np.max(xdata) - np.min(xdata)
            b = 1.0 / x_range if x_range > 0 else 0.1
    except (ValueError, IndexError):
        b = 0.1  # Safe default

    # Ensure b is positive; the floor has units 1/x, so scale it with the x range
    # (0.1/range equals 0.01 for the common range of 10).
    x_span = float(np.ptp(xdata))
    b = max(b, 0.1 / x_span if x_span > 0 else 0.01)

    # The model's amplitude is its value at x = 0, not at the start of the data.
    a = _amplitude_at_origin(a, b * float(xdata[start_idx]))

    return [float(a), float(b), float(c)]


def bounds_exponential_decay() -> BoundsTuple:
    """Return default bounds for exponential decay.

    Returns
    -------
    bounds : tuple
        ([lower_a, lower_b, lower_c], [upper_a, upper_b, upper_c])
    """
    return ([-np.inf, 0, -np.inf], [np.inf, np.inf, np.inf])


_attach_methods(
    exponential_decay,
    estimate_p0_exponential_decay,
    bounds_exponential_decay,
)


def exponential_growth(x: ArrayLike, a: float, b: float, c: float) -> ArrayReturn:
    """Exponential growth: y = a * exp(b*x) + c

    Common for population growth, compound interest, bacterial growth.

    Parameters
    ----------
    x : array_like
        Independent variable (time, distance, etc.)
    a : float
        Initial amplitude
    b : float
        Growth rate (positive, units: 1/x)
    c : float
        Offset (baseline)

    Returns
    -------
    y : array_like
        Dependent variable

    Notes
    -----
    - Doubling time: t_double = ln(2) / b
    - At x=0: y = a + c
    - As x→∞: y → ∞ (unbounded growth)

    Examples
    --------
    >>> from nlsq import curve_fit
    >>> from nlsq.core.functions import exponential_growth
    >>> import numpy as np
    >>>
    >>> # Bacterial growth with doubling time = ln(2)/0.3 ≈ 2.3
    >>> x = np.linspace(0, 5, 50)
    >>> y = 10 * np.exp(0.3 * x) + np.random.normal(0, 1, 50)
    >>> popt, pcov = curve_fit(exponential_growth, x, y, p0='auto')
    >>> print(f"Doubling time: {np.log(2)/popt[1]:.2f}")
    """
    x, a, b, c = _model_inputs(x, a, b, c)
    return a * jnp.exp(b * x) + c


def estimate_p0_exponential_growth(
    xdata: np.ndarray,
    ydata: np.ndarray,
) -> ParameterList:
    """Estimate initial parameters for exponential growth.

    Similar to decay but inverted.

    Parameters
    ----------
    xdata : ndarray
        Independent variable data
    ydata : ndarray
        Dependent variable data

    Returns
    -------
    p0 : list
        [amplitude, rate, offset]
    """
    xdata = np.asarray(xdata, dtype=np.float64)
    ydata = np.asarray(ydata, dtype=np.float64)

    y_min = np.min(ydata)
    y_max = np.max(ydata)
    y_range = y_max - y_min

    # Offset just below the data (bounds() require a >= 0), so that
    # b is fitted to y - c rather than to y itself.
    c = y_min - (0.1 * y_range if y_range > 0 else 1.0)

    # Growth rate from the extreme points: b = ln((y_max - c) / (y_min - c)) / dx
    x_lo = xdata[np.argmin(ydata)]
    dx = xdata[np.argmax(ydata)] - x_lo
    if dx > 0 and y_range > 0:
        b = np.log((y_max - c) / (y_min - c)) / dx
    else:
        b = 0.1

    # The model's amplitude is its value at x = 0, not at the start of the data.
    a = _amplitude_at_origin(y_min - c, -b * float(x_lo))

    return [float(a), float(b), float(c)]


_attach_methods(
    exponential_growth,
    estimate_p0_exponential_growth,
    lambda: ([0, 0, -np.inf], [np.inf, np.inf, np.inf]),
)


# ============================================================================
# Gaussian Functions
# ============================================================================


def gaussian(x: ArrayLike, amp: float, mu: float, sigma: float) -> ArrayReturn:
    """Gaussian (normal distribution) function: y = amp * exp(-(x-mu)² / (2*sigma²))

    Common for spectral peaks, chromatography peaks, probability distributions.

    Parameters
    ----------
    x : array_like
        Independent variable
    amp : float
        Amplitude (peak height)
    mu : float
        Mean (center position, peak location)
    sigma : float
        Standard deviation (width parameter, positive)

    Returns
    -------
    y : array_like
        Dependent variable

    Notes
    -----
    - Peak position: x = mu
    - Peak height: y = amp
    - FWHM (Full Width at Half Maximum): FWHM = 2.355 * sigma
    - Integral: ∫ gaussian dx = amp * sigma * sqrt(2π)

    Examples
    --------
    >>> from nlsq import curve_fit
    >>> from nlsq.core.functions import gaussian
    >>> import numpy as np
    >>>
    >>> # Spectral peak at x=5 with FWHM ≈ 2.355
    >>> x = np.linspace(0, 10, 200)
    >>> y = 10 * np.exp(-(x-5)**2 / (2*1**2)) + np.random.normal(0, 0.2, 200)
    >>> popt, pcov = curve_fit(gaussian, x, y, p0='auto')
    >>> print(f"Peak at {popt[1]:.2f}, FWHM = {2.355*popt[2]:.2f}")
    """
    x, amp, mu, sigma = _model_inputs(x, amp, mu, sigma)
    return amp * jnp.exp(-((x - mu) ** 2) / (2 * sigma**2))


def estimate_p0_gaussian(xdata: np.ndarray, ydata: np.ndarray) -> ParameterList:
    """Estimate initial parameters for Gaussian function.

    Strategy:
    - Amplitude: peak height (max - min)
    - Mean: location of maximum
    - Sigma: estimated from FWHM

    Parameters
    ----------
    xdata : ndarray
        Independent variable data
    ydata : ndarray
        Dependent variable data

    Returns
    -------
    p0 : list
        [amplitude, mean, sigma]
    """
    xdata = np.asarray(xdata, dtype=np.float64)
    ydata = np.asarray(ydata, dtype=np.float64)

    # No baseline term: a dip has |min| > |max| (negative amplitude). Estimate on
    # the mirrored data so the peak location/width are those of the dip.
    if np.min(ydata) < 0 and abs(np.min(ydata)) > abs(np.max(ydata)):
        p0 = estimate_p0_gaussian(xdata, -ydata)
        return [-p0[0], *p0[1:]]

    y_min = np.min(ydata)
    y_max = np.max(ydata)

    amp = y_max - y_min
    mu = xdata[np.argmax(ydata)]

    # Estimate sigma from FWHM (Full Width at Half Maximum)
    half_max = (y_max + y_min) / 2
    indices = np.where(ydata > half_max)[0]

    if len(indices) > 1:
        fwhm = np.ptp(xdata[indices])
        # FWHM = 2.355 * sigma → sigma = FWHM / 2.355
        sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    else:
        # Fallback: use data range / 4 as rough estimate
        sigma = (np.max(xdata) - np.min(xdata)) / 4

    # Ensure sigma is positive
    x_span = float(np.ptp(xdata))
    sigma = max(sigma, 1e-3 * x_span if x_span > 0 else 0.01)

    return [float(amp), float(mu), float(sigma)]


_attach_methods(
    gaussian,
    estimate_p0_gaussian,
    lambda: ([-np.inf, -np.inf, 0], [np.inf, np.inf, np.inf]),  # dips: amp < 0
)


# ============================================================================
# Lorentzian (Cauchy) Functions
# ============================================================================


def lorentzian(x: ArrayLike, amp: float, x0: float, gamma: float) -> ArrayReturn:
    """Lorentzian (Cauchy) peak function: y = amp / (1 + ((x - x0) / gamma)²)

    Common for spectral line shapes (NMR, IR, Raman), resonance curves,
    and natural line broadening.

    Parameters
    ----------
    x : array_like
        Independent variable
    amp : float
        Amplitude (peak height)
    x0 : float
        Center position (peak location)
    gamma : float
        Half-width at half-maximum (HWHM, positive)

    Returns
    -------
    y : array_like
        Dependent variable

    Notes
    -----
    - Peak position: x = x0
    - Peak height: y = amp
    - FWHM (Full Width at Half Maximum): FWHM = 2 * gamma
    - Integral: ∫ lorentzian dx = amp * gamma * π
    - Heavier tails than Gaussian (decays as 1/x² vs exp(-x²))

    Examples
    --------
    >>> from nlsq import curve_fit
    >>> from nlsq.core.functions import lorentzian
    >>> import numpy as np
    >>>
    >>> # Spectral peak at x=5 with FWHM = 2
    >>> x = np.linspace(0, 10, 200)
    >>> y = 10 / (1 + ((x - 5) / 1)**2) + np.random.normal(0, 0.2, 200)
    >>> popt, pcov = curve_fit(lorentzian, x, y, p0='auto')
    >>> print(f"Peak at {popt[1]:.2f}, FWHM = {2*popt[2]:.2f}")
    """
    x, amp, x0, gamma = _model_inputs(x, amp, x0, gamma)
    return amp / (1 + ((x - x0) / gamma) ** 2)


def estimate_p0_lorentzian(xdata: np.ndarray, ydata: np.ndarray) -> ParameterList:
    """Estimate initial parameters for Lorentzian function.

    Strategy:
    - Amplitude: peak height (max - min)
    - x0: location of maximum
    - gamma: estimated from FWHM / 2

    Parameters
    ----------
    xdata : ndarray
        Independent variable data
    ydata : ndarray
        Dependent variable data

    Returns
    -------
    p0 : list
        [amplitude, x0, gamma]
    """
    xdata = np.asarray(xdata, dtype=np.float64)
    ydata = np.asarray(ydata, dtype=np.float64)

    # No baseline term: a dip has |min| > |max| (negative amplitude). Estimate on
    # the mirrored data so the peak location/width are those of the dip.
    if np.min(ydata) < 0 and abs(np.min(ydata)) > abs(np.max(ydata)):
        p0 = estimate_p0_lorentzian(xdata, -ydata)
        return [-p0[0], *p0[1:]]

    y_min = np.min(ydata)
    y_max = np.max(ydata)

    amp = y_max - y_min
    x0 = xdata[np.argmax(ydata)]

    # Estimate gamma from FWHM (Full Width at Half Maximum)
    half_max = (y_max + y_min) / 2
    indices = np.where(ydata > half_max)[0]

    if len(indices) > 1:
        fwhm = np.ptp(xdata[indices])
        # FWHM = 2 * gamma → gamma = FWHM / 2
        gamma = fwhm / 2
    else:
        # Fallback: use data range / 4 as rough estimate
        gamma = (np.max(xdata) - np.min(xdata)) / 4

    # Ensure gamma is positive
    x_span = float(np.ptp(xdata))
    gamma = max(gamma, 1e-3 * x_span if x_span > 0 else 0.01)

    return [float(amp), float(x0), float(gamma)]


_attach_methods(
    lorentzian,
    estimate_p0_lorentzian,
    lambda: ([-np.inf, -np.inf, 0], [np.inf, np.inf, np.inf]),  # dips: amp < 0
)


# ============================================================================
# Sigmoid Functions
# ============================================================================


def sigmoid(x: ArrayLike, L: float, x0: float, k: float, b: float) -> ArrayReturn:
    """Sigmoid (logistic) function: y = L / (1 + exp(-k*(x-x0))) + b

    Common for dose-response curves, growth saturation, S-curves.

    Parameters
    ----------
    x : array_like
        Independent variable
    L : float
        Amplitude of the step (upper asymptote is ``L + b``)
    x0 : float
        Midpoint (inflection point, x value at half-maximum)
    k : float
        Steepness (growth rate, positive)
    b : float
        Baseline offset (minimum asymptote)

    Returns
    -------
    y : array_like
        Dependent variable

    Notes
    -----
    - At x=x0: y = L/2 + b (midpoint)
    - As x→-∞: y → b (lower asymptote)
    - As x→+∞: y → L + b (upper asymptote)
    - Steeper curve: larger k

    Examples
    --------
    >>> from nlsq import curve_fit
    >>> from nlsq.core.functions import sigmoid
    >>> import numpy as np
    >>>
    >>> # Dose-response curve
    >>> x = np.linspace(0, 10, 100)
    >>> y = 5 / (1 + np.exp(-2*(x-5))) + 1 + np.random.normal(0, 0.1, 100)
    >>> popt, pcov = curve_fit(sigmoid, x, y, p0='auto')
    >>> print(f"EC50 (midpoint): {popt[1]:.2f}")
    """
    x, L, x0, k, b = _model_inputs(x, L, x0, k, b)
    # jax.nn.sigmoid: same value, but no inf/inf NaN in the Jacobian when exp saturates
    return L * jax.nn.sigmoid(k * (x - x0)) + b


def estimate_p0_sigmoid(xdata: np.ndarray, ydata: np.ndarray) -> ParameterList:
    """Estimate initial parameters for sigmoid function.

    Strategy:
    - L: range of y values
    - b: minimum y value (baseline)
    - x0: x value at midpoint
    - k: estimated from steepness

    Parameters
    ----------
    xdata : ndarray
        Independent variable data
    ydata : ndarray
        Dependent variable data

    Returns
    -------
    p0 : list
        [L, x0, k, b]
    """
    xdata = np.asarray(xdata, dtype=np.float64)
    ydata = np.asarray(ydata, dtype=np.float64)

    y_min = np.min(ydata)
    y_max = np.max(ydata)

    L = y_max - y_min
    b = y_min

    # Midpoint: find x where y ≈ (y_max + y_min) / 2
    y_mid = (y_max + y_min) / 2
    try:
        x0_idx = np.argmin(np.abs(ydata - y_mid))
        x0 = xdata[x0_idx]
    except (ValueError, IndexError):
        x0 = np.mean(xdata)

    # Steepness: rough estimate from x range
    x_range = np.max(xdata) - np.min(xdata)
    k = 1.0 / x_range if x_range > 0 else 1.0

    return [float(L), float(x0), float(k), float(b)]


_attach_methods(
    sigmoid,
    estimate_p0_sigmoid,
    # k may be negative (falling curve); L >= 0 removes the (L,k,b)<->(-L,-k,b+L) symmetry
    lambda: ([0, -np.inf, -np.inf, -np.inf], [np.inf, np.inf, np.inf, np.inf]),
)


# ============================================================================
# Power Law
# ============================================================================


def power_law(x: ArrayLike, a: float, b: float) -> ArrayReturn:
    """Power law function: y = a * x^b

    Common for scaling relationships, fractals, allometry.

    Parameters
    ----------
    x : array_like
        Independent variable (must be positive)
    a : float
        Prefactor (amplitude)
    b : float
        Exponent (power)

    Returns
    -------
    y : array_like
        Dependent variable

    Notes
    -----
    - b > 0: increasing function (growth)
    - b < 0: decreasing function (decay)
    - b = 1: linear relationship
    - For x=1: y = a

    Examples
    --------
    >>> from nlsq import curve_fit
    >>> from nlsq.core.functions import power_law
    >>> import numpy as np
    >>>
    >>> # Allometric scaling: metabolic rate ∝ mass^0.75
    >>> x = np.linspace(1, 100, 50)
    >>> y = 3 * x**0.75 + np.random.normal(0, 0.5, 50)
    >>> popt, pcov = curve_fit(power_law, x, y, p0='auto')
    >>> print(f"Scaling exponent: {popt[1]:.2f}")
    """
    x, a, b = _model_inputs(x, a, b)
    return a * jnp.power(x, b)


def estimate_p0_power_law(xdata: np.ndarray, ydata: np.ndarray) -> ParameterList:
    """Estimate initial parameters for power law.

    Uses log-log linear regression: log(y) = log(a) + b*log(x)

    Parameters
    ----------
    xdata : ndarray
        Independent variable data (must be positive)
    ydata : ndarray
        Dependent variable data (must be positive)

    Returns
    -------
    p0 : list
        [prefactor, exponent]
    """
    xdata = np.asarray(xdata)
    ydata = np.asarray(ydata)

    # Filter out non-positive values
    mask = (xdata > 0) & (ydata > 0)
    if np.sum(mask) < 2:
        return [1.0, 1.0]

    x_pos = xdata[mask]
    y_pos = ydata[mask]

    try:
        # Log-log linear regression
        log_x = np.log(x_pos)
        log_y = np.log(y_pos)

        A = np.vstack([log_x, np.ones(len(log_x))]).T
        b, log_a = np.linalg.lstsq(A, log_y, rcond=None)[0]
        a = np.exp(log_a)
        # exp overflow/underflow on steep data (y_pos > 0, so a true a is > 0)
        if not (np.isfinite(a) and a > 0 and np.isfinite(b)):
            return [1.0, 1.0]

        return [float(a), float(b)]
    except (np.linalg.LinAlgError, ValueError):
        return [1.0, 1.0]


_attach_methods(
    power_law,
    estimate_p0_power_law,
    lambda: ([0, -np.inf], [np.inf, np.inf]),
)


# ============================================================================
# Polynomial Factory
# ============================================================================


def polynomial(degree: int) -> Callable:
    """Create polynomial function of given degree.

    Returns a function that computes: y = c0\\*x^n + c1\\*x^(n-1) + ... + cn
    where n is the degree.

    Parameters
    ----------
    degree : int
        Polynomial degree (0, 1, 2, 3, ...)

    Returns
    -------
    poly_func : callable
        Polynomial function with signature poly(x, \\*coeffs)

    Raises
    ------
    ValueError
        If ``degree`` is not a finite, non-negative integer (``bool`` and
        ``str`` are rejected).
    TypeError
        If ``degree`` is ``None`` or otherwise not numeric.

    Examples
    --------
    >>> from nlsq import curve_fit
    >>> from nlsq.core.functions import polynomial
    >>> import numpy as np
    >>>
    >>> # Fit quadratic: y = ax² + bx + c
    >>> quadratic = polynomial(2)
    >>> x = np.linspace(-5, 5, 50)
    >>> y = 2*x**2 + 3*x + 1 + np.random.normal(0, 0.5, 50)
    >>> popt, pcov = curve_fit(quadratic, x, y, p0='auto')
    >>> print(f"Coefficients: {popt}")
    """

    if (
        isinstance(degree, (bool, str))
        or not np.isfinite(degree)
        or int(degree) != degree
        or degree < 0
    ):
        raise ValueError(
            f"polynomial degree must be a non-negative integer, got {degree!r}"
        )
    degree = int(degree)

    def poly(x, *coeffs):
        """Polynomial function with coefficients from highest to lowest degree."""
        if len(coeffs) != degree + 1:
            raise ValueError(f"Expected {degree + 1} coefficients, got {len(coeffs)}")
        x, *coeffs = _model_inputs(x, *coeffs)
        return jnp.polyval(jnp.array(coeffs), x)

    def estimate_p0_poly(xdata: np.ndarray, ydata: np.ndarray) -> list[float]:
        """Estimate polynomial coefficients using least squares."""
        xdata = np.asarray(xdata)
        ydata = np.asarray(ydata)

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", np.exceptions.RankWarning)
                coeffs = np.polyfit(xdata, ydata, degree)
            return [float(c) for c in coeffs]
        except (np.linalg.LinAlgError, ValueError):
            # Fallback to zeros except constant term
            p0 = [0.0] * degree + [float(np.mean(ydata))]
            return p0

    def bounds_poly() -> tuple[list[float], list[float]]:
        """Return unbounded limits for polynomial coefficients."""
        return ([-np.inf] * (degree + 1), [np.inf] * (degree + 1))

    # Attach methods and metadata
    _attach_methods(poly, estimate_p0_poly, bounds_poly)
    poly.__name__ = f"polynomial_degree_{degree}"
    poly.__doc__ = f"""Polynomial of degree {degree}: y = c0\\*x^{degree} + c1\\*x^{degree - 1} + ... + c{degree}

    Parameters
    ----------
    x : array_like
        Independent variable
    \\*coeffs : float
        Coefficients from highest to lowest degree ({degree + 1} coefficients)

    Returns
    -------
    y : array_like
        Dependent variable
    """

    return poly


# ============================================================================
# Module exports
# ============================================================================


__all__ = [
    "exponential_decay",
    "exponential_growth",
    "gaussian",
    "linear",
    "lorentzian",
    "polynomial",
    "power_law",
    "sigmoid",
]
