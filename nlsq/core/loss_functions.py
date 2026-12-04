"""Robust loss functions for outlier-resistant curve fitting.

This module provides JIT-compiled implementations of robust loss functions including
Huber, Cauchy, soft_l1, and arctan for nonlinear least squares optimization.
These functions reduce the influence of outliers compared to standard least squares.

Robust loss functions replace the squared residual z with a function ρ(z) that
grows more slowly for large residuals, making the optimization less sensitive to
outliers while preserving accuracy for well-behaved data.

Available Loss Functions:
    - 'linear' (default): Standard least squares, ρ(z) = z
    - 'huber': Quadratic for small residuals, linear for large (recommended)
    - 'soft_l1': Smooth approximation to L1 loss
    - 'cauchy': Heavy-tailed, very robust to outliers
    - 'arctan': Bounded loss function

Examples
--------
>>> from nlsq import curve_fit
>>> import jax.numpy as jnp
>>>
>>> def model(x, a, b): return a * jnp.exp(-b * x)
>>>
>>> # Fit with Huber loss to handle outliers
>>> popt, pcov = curve_fit(model, x, y, p0=[2.0, 0.5], loss='huber')

See Also
--------
nlsq.curve_fit : Main fitting function that uses these loss functions
nlsq.least_squares : Lower-level interface with loss function control
"""

# Initialize JAX configuration through central config
from nlsq.config import JAXConfig, model_output, require_x64, to_float64

_jax_config = JAXConfig()

import jax.numpy as jnp
from jax import jit

# Module-level JIT singletons bound by LossFunctionsJIT (same pattern as
# trf_jit.TrustRegionJITFunctions): per-instance `@jit` closures were new
# function objects on every curve_fit() call, so JAX re-compiled them.


@jit
def _stack_rhos(rho0, rho1, rho2):
    return jnp.stack([rho0, rho1, rho2])


@jit
def _huber1(z):
    mask = z <= 1

    # sqrt of a masked-safe z: sqrt'(0) = inf would turn the unused branch's 0 * inf
    # into NaN under jax.grad
    return jnp.where(mask, z, 2 * jnp.where(mask, 1.0, z) ** 0.5 - 1), mask


@jit
def _huber2(z, mask):
    safe_z = jnp.where(mask, 1.0, z)
    rho1 = jnp.where(mask, 1, safe_z**-0.5)
    rho2 = jnp.where(mask, 0, -0.5 * safe_z**-1.5)
    return rho1, rho2


@jit
def _soft_l1_1(z):
    t = 1 + z
    return jnp.where(jnp.isinf(z), z, 2 * (z / (t**0.5 + 1))), t


@jit
def _soft_l1_2(t):
    rho1 = t**-0.5
    rho2 = -0.5 * t**-1.5
    return rho1, rho2


@jit
def _cauchy1(z):
    return jnp.log1p(z)


@jit
def _cauchy2(z):
    t = 1 + z
    rho1 = 1 / t
    rho2 = -1 / t**2
    return rho1, rho2


@jit
def _arctan1(z):
    return jnp.arctan(z)


@jit
def _arctan2(z):
    t = 1 + z**2
    return 1 / t, -2 * (z / t) / t  # z / t first: t**2 overflows for huge z


@jit
def _zscale(f, f_scale):
    # the scale too: int residuals over a float16 scale would give a float16 z
    return (to_float64(f) / to_float64(f_scale)) ** 2


def _working_scale(f_scale, rho0):
    # square in rho's (widened) floating dtype: int16 256**2 overflows to 0
    return jnp.asarray(f_scale, dtype=jnp.result_type(to_float64(rho0), float))


@jit
def _calculate_cost(f_scale, rho, data_mask):
    # data_mask=None (the public default) means every point counts
    rho0 = to_float64(rho[0])  # a custom loss may return a narrow float
    cost_array = rho0 if data_mask is None else jnp.where(data_mask, rho0, 0)
    return 0.5 * _working_scale(f_scale, rho0) ** 2 * jnp.sum(cost_array)


@jit
def _scale_rhos(rho, f_scale):
    scale_sq = _working_scale(f_scale, rho[0]) ** 2
    rho0 = rho[0] * scale_sq
    rho1 = rho[1]
    rho2 = rho[2] / scale_sq
    return _stack_rhos(rho0, rho1, rho2)


class LossFunctionsJIT:
    """JIT-compiled robust loss functions for nonlinear least squares optimization.

    This class provides GPU/TPU-accelerated implementations of robust loss functions
    that reduce the influence of outliers in curve fitting. All loss functions are
    JIT-compiled for maximum performance and include analytical derivatives required
    for efficient optimization.

    Robust Loss Function Theory
    ----------------------------
    Standard least squares minimizes sum of squared residuals, making it sensitive
    to outliers. Robust loss functions ρ(z) replace z (squared residuals) with
    functions that grow more slowly for large residuals:

    Standard LS: min Σ f_i²
    Robust LS:   min Σ ρ(f_i²/σ²)

    where σ is the scaling parameter (f_scale) and z = (f/σ)².

    Available Loss Functions
    -------------------------
    1. **linear**: Standard least squares (ρ(z) = z)
       - No outlier protection
       - Fastest computation
       - Optimal for clean data without outliers

    2. **huber**: Huber loss function
       - ρ(z) = z if z ≤ 1, else 2√z - 1
       - Quadratic for small residuals, linear for large ones
       - Good balance between efficiency and robustness
       - Recommended for data with moderate outliers

    3. **soft_l1**: Soft L1 loss function
       - ρ(z) = 2(√(1+z) - 1)
       - Smooth approximation to L1 norm
       - More robust than Huber for severe outliers
       - Preserves differentiability everywhere

    4. **cauchy**: Cauchy (Lorentzian) loss function
       - ρ(z) = ln(1 + z)
       - Extremely robust to outliers
       - Can handle heavy-tailed error distributions
       - May converge slowly for well-behaved data

    5. **arctan**: Arctangent loss function
       - ρ(z) = arctan(z)
       - Bounded loss function
       - Very robust to extreme outliers
       - Useful for data with unknown error characteristics

    Mathematical Implementation
    ----------------------------
    Each loss function computes three quantities:
    - **ρ(z)**: Loss function value
    - **ρ'(z)**: First derivative for gradient computation
    - **ρ''(z)**: Second derivative for Hessian approximation

    The derivatives are used in the optimization algorithm:
    - Gradient: g = J^T (rho'(z) ⊙ f)
    - Hessian: H ≈ J^T diag(rho'(z) + 2 rho''(z) ⊙ f²) J

    Performance Characteristics
    ----------------------------
    - **JIT Compilation**: All functions compiled for GPU/TPU acceleration
    - **Vectorized Operations**: Efficient batch processing of residuals
    - **Memory Optimization**: In-place operations where possible
    - **Numerical Stability**: Careful handling of edge cases and overflow

    Usage Example
    -------------
    ::

        from nlsq.core.loss_functions import LossFunctionsJIT

        # Initialize loss function handler
        loss_jit = LossFunctionsJIT()

        # Get robust loss function
        huber_loss = loss_jit.get_loss_function('huber')

        # Apply to residuals
        residuals = jnp.array([0.1, 5.0, 0.2, 10.0])  # Contains outliers
        f_scale = 1.0
        data_mask = jnp.ones_like(residuals, dtype=bool)

        # Compute loss with derivatives
        rho = huber_loss(residuals, f_scale, data_mask, cost_only=False)
        # rho[0] = loss values, rho[1] = first derivatives, rho[2] = second derivatives

        # Compute total cost only
        cost = huber_loss(residuals, f_scale, data_mask, cost_only=True)

    Loss Function Selection Guidelines
    -----------------------------------
    - **Clean Data**: Use 'linear' for maximum efficiency
    - **Few Outliers**: Use 'huber' for balanced robustness
    - **Many Outliers**: Use 'soft_l1' or 'cauchy'
    - **Unknown Data Quality**: Start with 'huber', upgrade if needed
    - **Extreme Outliers**: Use 'cauchy' or 'arctan'

    Scale Parameter (f_scale)
    --------------------------
    The scale parameter σ (f_scale) determines the transition point between
    quadratic and robust behavior:
    - **Too Small**: All residuals treated as outliers
    - **Too Large**: No outlier protection
    - **Optimal**: ~median absolute residual or robust MAD estimate
    - **Adaptive**: Can be estimated during optimization

    Technical Implementation Details
    --------------------------------
    - All functions handle both scalar and vector inputs
    - Derivatives computed analytically for accuracy
    - Special handling for z=0 to avoid numerical issues
    - Efficient masking for missing data points
    - Compatible with JAX transformations (grad, jit, vmap)
    """

    def __init__(self):
        self.stack_rhos = self.create_stack_rhos()

        self.create_huber_funcs()
        self.create_soft_l1_funcs()
        self.create_cauchy_funcs()
        self.create_arctan_funcs()

        self.IMPLEMENTED_LOSSES = {
            "linear": None,
            "huber": self.huber,
            "soft_l1": self.soft_l1,
            "cauchy": self.cauchy,
            "arctan": self.arctan,
        }
        self.loss_funcs = self.construct_all_loss_functions()

        self.create_zscale()
        self.create_calculate_cost()
        self.create_scale_rhos()

    def create_stack_rhos(self):
        """Bind JIT-compiled function to stack rho values into array.

        Returns a function that stacks rho0, rho1, rho2 into a (3, n) array
        for efficient loss and derivative computation.

        Returns
        -------
        callable
            Jitted function ``(rho0, rho1, rho2) -> jax.Array`` that stacks its
            three arguments along a new leading axis.
        """
        return _stack_rhos

    def _rhos(self, rho0, cost_only, derivs):
        """Stack rho0 with its derivatives into the pinned ``(3, ...)`` layout.

        With ``cost_only`` the derivative callable is skipped and zeros stand in
        (``_calculate_cost`` reads only ``rho[0]``). ``zeros_like(rho0)`` also covers
        0-D ``z``, which ``len(z)`` did not.
        """
        if cost_only:
            rho1 = rho2 = jnp.zeros_like(rho0)
        else:
            rho1, rho2 = derivs()
        return self.stack_rhos(rho0, rho1, rho2)

    def create_huber_funcs(self):
        """Bind JIT-compiled Huber loss functions.

        Creates huber1 (rho0 and mask) and huber2 (rho1, rho2 derivatives).
        Huber loss is quadratic for ``|z| <= 1`` and linear for ``|z| > 1``.
        """
        self.huber1 = _huber1
        self.huber2 = _huber2

    def huber(self, z, cost_only):
        """Compute Huber loss rho values.

        Parameters
        ----------
        z : array_like
            Scaled squared residuals ``(f / f_scale) ** 2``.
        cost_only : bool
            If True, skip the derivative computation and return zeros for
            ``rho1`` and ``rho2``.

        Returns
        -------
        jax.Array
            Stacked ``(rho0, rho1, rho2)`` of shape ``(3, ...)``, with the
            trailing shape of ``z``. With ``cost_only=True`` the ``rho1`` and
            ``rho2`` rows are zeros.
        """
        z = to_float64(z, integers=True)  # also switches x64 back on
        rho0, mask = self.huber1(z)
        return self._rhos(rho0, cost_only, lambda: self.huber2(z, mask))

    def create_soft_l1_funcs(self):
        """Bind JIT-compiled soft L1 loss functions.

        Creates soft_l1_1 (rho0 and intermediate t) and soft_l1_2 (derivatives).
        Soft L1 is a smooth approximation to L1 loss: rho(z) = 2*(sqrt(1+z) - 1).
        """
        self.soft_l1_1 = _soft_l1_1
        self.soft_l1_2 = _soft_l1_2

    def soft_l1(self, z, cost_only):
        """Compute soft L1 loss rho values.

        Parameters
        ----------
        z : array_like
            Scaled squared residuals ``(f / f_scale) ** 2``.
        cost_only : bool
            If True, skip the derivative computation and return zeros for
            ``rho1`` and ``rho2``.

        Returns
        -------
        jax.Array
            Stacked ``(rho0, rho1, rho2)`` of shape ``(3, ...)``, with the
            trailing shape of ``z``. With ``cost_only=True`` the ``rho1`` and
            ``rho2`` rows are zeros.
        """
        z = to_float64(z, integers=True)  # also switches x64 back on
        rho0, t = self.soft_l1_1(z)
        return self._rhos(rho0, cost_only, lambda: self.soft_l1_2(t))

    def create_cauchy_funcs(self):
        """Bind JIT-compiled Cauchy (Lorentzian) loss functions.

        Creates cauchy1 (rho0) and cauchy2 (derivatives).
        Cauchy loss: rho(z) = ln(1 + z). Very robust to outliers.
        """
        self.cauchy1 = _cauchy1
        self.cauchy2 = _cauchy2

    def cauchy(self, z, cost_only):
        """Compute Cauchy loss rho values.

        Parameters
        ----------
        z : array_like
            Scaled squared residuals ``(f / f_scale) ** 2``.
        cost_only : bool
            If True, skip the derivative computation and return zeros for
            ``rho1`` and ``rho2``.

        Returns
        -------
        jax.Array
            Stacked ``(rho0, rho1, rho2)`` of shape ``(3, ...)``, with the
            trailing shape of ``z``. With ``cost_only=True`` the ``rho1`` and
            ``rho2`` rows are zeros.
        """
        z = to_float64(z, integers=True)  # also switches x64 back on
        rho0 = self.cauchy1(z)
        return self._rhos(rho0, cost_only, lambda: self.cauchy2(z))

    def create_arctan_funcs(self):
        """Bind JIT-compiled arctan loss functions.

        Creates arctan1 (rho0) and arctan2 (derivatives).
        Arctan loss: rho(z) = arctan(z). Bounded loss for extreme outliers.
        """
        self.arctan1 = _arctan1
        self.arctan2 = _arctan2

    def arctan(self, z, cost_only):
        """Compute arctan loss rho values.

        Parameters
        ----------
        z : array_like
            Scaled squared residuals ``(f / f_scale) ** 2``.
        cost_only : bool
            If True, skip the derivative computation and return zeros for
            ``rho1`` and ``rho2``.

        Returns
        -------
        jax.Array
            Stacked ``(rho0, rho1, rho2)`` of shape ``(3, ...)``, with the
            trailing shape of ``z``. With ``cost_only=True`` the ``rho1`` and
            ``rho2`` rows are zeros.
        """
        z = to_float64(z, integers=True)  # also switches x64 back on
        rho0 = self.arctan1(z)
        return self._rhos(rho0, cost_only, lambda: self.arctan2(z))

    def create_zscale(self):
        """Bind JIT-compiled function to compute scaled squared residuals.

        Computes z = (f/f_scale)^2 for robust loss function input.
        """
        self.zscale = _zscale

    def create_calculate_cost(self):
        """Bind JIT-compiled cost calculation function.

        Computes total cost as 0.5 * f_scale^2 * sum(rho0) with masking.
        """
        self.calculate_cost = _calculate_cost

    def create_scale_rhos(self):
        """Bind JIT-compiled function to scale rho values by f_scale.

        Applies proper scaling: ``rho0 *= f_scale**2``, ``rho2 /= f_scale**2``.
        """
        self.scale_rhos = _scale_rhos

    def construct_single_loss_function(self, loss):
        """Wrap a ``rho(z)`` loss as ``loss_function(f, f_scale, data_mask, cost_only)``.

        With ``cost_only=True`` the wrapper returns the scalar cost (masked rows
        excluded); otherwise it returns the scaled ``rho`` derivatives.

        Parameters
        ----------
        loss : callable
            Loss method called as ``loss(z, cost_only=...)`` on the scaled squared
            residuals ``z`` and returning the stacked ``(rho0, rho1, rho2)``
            array (for example ``self.huber``).

        Returns
        -------
        callable
            ``loss_function(f, f_scale, data_mask=None, cost_only=False)``.
            It returns the scalar cost if ``cost_only`` is True, otherwise the
            ``(3, ...)`` array of ``rho`` values scaled by ``f_scale``.
        """

        def loss_function(f, f_scale, data_mask=None, cost_only=False):
            require_x64()
            if cost_only and data_mask is not None:
                # excluded rows must not enter the nonlinear ops (0 * NaN in grad)
                f = jnp.where(data_mask, f, 0)
            z = self.zscale(f, f_scale)
            rho = loss(z, cost_only=cost_only)
            if cost_only:
                return self.calculate_cost(f_scale, rho, data_mask)
            rho = self.scale_rhos(rho, f_scale)
            return rho

        return loss_function

    def construct_all_loss_functions(self):
        """Build the wrapped loss function for every implemented loss except 'linear'.

        Returns
        -------
        dict
            Maps each loss name (``"huber"``, ``"soft_l1"``, ``"cauchy"``,
            ``"arctan"``) to the callable built by
            ``construct_single_loss_function``.
        """
        loss_funcs = {}
        for key, loss in self.IMPLEMENTED_LOSSES.items():
            if loss is not None:
                loss_funcs[key] = self.construct_single_loss_function(loss)

        return loss_funcs

    def get_loss_function(self, loss):
        """Return the loss function for a loss name or callable.

        Parameters
        ----------
        loss : str or callable
            A built-in loss name, or a user callable ``rho(z)``.

        Returns
        -------
        callable or None
            ``None`` for ``"linear"`` (plain least squares); otherwise a function
            ``loss_function(f, f_scale, data_mask=None, cost_only=False)``.
        """
        require_x64()
        if loss == "linear":
            return None

        if not callable(loss):
            return self.loss_funcs[loss]

        def loss_function(f, f_scale, data_mask=None, cost_only=False):
            require_x64()
            if cost_only and data_mask is not None:
                f = jnp.where(data_mask, f, 0)
            z = self.zscale(f, f_scale)
            rho = loss(z)
            if isinstance(rho, (tuple, list)):  # widened row by row: stays a tuple
                rho = tuple(model_output(r) for r in rho)
            else:
                rho = model_output(rho)
            if cost_only:
                return self.calculate_cost(f_scale, rho, data_mask)
            rho = self.scale_rhos(rho, f_scale)
            return rho

        return loss_function
