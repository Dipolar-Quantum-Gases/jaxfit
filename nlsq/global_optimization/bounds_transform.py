"""Sigmoid bound transformation for CMA-ES optimization.

CMA-ES operates in unbounded space. This module provides smooth, differentiable
transformations between bounded parameter space and unbounded CMA-ES space.

The sigmoid transformation is used:
- Forward: x_bounded = lb + (ub - lb) * sigmoid(x_unbounded)
- Inverse: x_unbounded = logit((x_bounded - lb) / (ub - lb))
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from nlsq.config import require_x64, to_float64

if TYPE_CHECKING:
    from jax import Array

__all__ = [
    "compute_default_popsize",
    "transform_from_bounds",
    "transform_to_bounds",
]


def _as_float(a: Array) -> Array:
    """Widen to float64; integer input would wrap in ``ub - lb``."""
    require_x64()  # before asarray, which would otherwise narrow float64 input
    a = to_float64(jnp.asarray(a))
    return a if jnp.issubdtype(a.dtype, jnp.floating) else a.astype(float)


def transform_to_bounds(
    x_unbounded: Array,
    lower_bounds: Array,
    upper_bounds: Array,
) -> Array:
    """Transform unbounded CMA-ES samples to bounded parameter space.

    Uses sigmoid transformation for smooth, differentiable bounds handling:
    x_bounded = lb + (ub - lb) * sigmoid(x_unbounded), evaluated as
    ub - (ub - lb) * sigmoid(-x_unbounded) for positive ``x_unbounded`` to keep
    precision near ``ub``, and clipped to ``[lb, ub]``.

    Parameters
    ----------
    x_unbounded : Array
        Unbounded parameter values from CMA-ES, shape (n_params,) or
        (population_size, n_params).
    lower_bounds : Array
        Lower bounds for each parameter, shape (n_params,).
    upper_bounds : Array
        Upper bounds for each parameter, shape (n_params,).

    Returns
    -------
    Array
        Bounded parameter values, same shape as x_unbounded.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> x = jnp.array([0.0, 1.0, -1.0])
    >>> lb = jnp.array([0.0, 0.0, 0.0])
    >>> ub = jnp.array([1.0, 10.0, 100.0])
    >>> transform_to_bounds(x, lb, ub)
    Array([ 0.5       ,  7.31058579, 26.89414214], dtype=float64)
    """
    x_unbounded = _as_float(x_unbounded)
    lower_bounds, upper_bounds = _as_float(lower_bounds), _as_float(upper_bounds)
    width = upper_bounds - lower_bounds

    # Map each half from its nearer endpoint: lb + width * sigmoid(x) rounds
    # away a small ub (lb=-1e12, ub=-1e-6) and can even pass it. Both branches
    # are safe under jnp.where: jax.nn.sigmoid never overflows for large |x|.
    mapped = jnp.where(
        x_unbounded > 0,
        upper_bounds - width * jax.nn.sigmoid(-x_unbounded),
        lower_bounds + width * jax.nn.sigmoid(x_unbounded),
    )
    return jnp.clip(mapped, lower_bounds, upper_bounds)


def transform_from_bounds(
    x_bounded: Array,
    lower_bounds: Array,
    upper_bounds: Array,
    epsilon: float = 1e-8,
) -> Array:
    """Transform bounded parameters to unbounded CMA-ES space.

    Uses logit (inverse sigmoid) transformation:
    x_unbounded = log(ratio / (1 - ratio)) where ratio = (x - lb) / (ub - lb)

    Parameters
    ----------
    x_bounded : Array
        Bounded parameter values, shape (n_params,) or (population_size, n_params).
    lower_bounds : Array
        Lower bounds for each parameter, shape (n_params,).
    upper_bounds : Array
        Upper bounds for each parameter, shape (n_params,).
    epsilon : float, optional
        Small value to prevent log(0) or log(1). Default: 1e-8.

    Returns
    -------
    Array
        Unbounded parameter values for CMA-ES, same shape as x_bounded.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> x = jnp.array([0.5, 5.0, 50.0])
    >>> lb = jnp.array([0.0, 0.0, 0.0])
    >>> ub = jnp.array([1.0, 10.0, 100.0])
    >>> transform_from_bounds(x, lb, ub)
    Array([0., 0., 0.], dtype=float64)
    """
    # Normalize to [0, 1]
    x_bounded = _as_float(x_bounded)
    lower_bounds, upper_bounds = _as_float(lower_bounds), _as_float(upper_bounds)
    range_val = upper_bounds - lower_bounds
    safe_range = jnp.where(range_val == 0, 1.0, range_val)
    ratio = (x_bounded - lower_bounds) / safe_range

    # Clamp to avoid log(0) or log(inf)
    min_epsilon = jnp.maximum(epsilon, jnp.finfo(ratio.dtype).eps)
    ratio_clamped = jnp.clip(ratio, min_epsilon, 1.0 - min_epsilon)

    # Logit: log(ratio / (1 - ratio))
    return jnp.log(ratio_clamped / (1.0 - ratio_clamped))


def compute_default_popsize(n_params: int) -> int:
    """Compute default CMA-ES population size.

    Uses the standard CMA-ES formula: int(4 + 3 * log(n))

    Parameters
    ----------
    n_params : int
        Number of parameters being optimized.

    Returns
    -------
    int
        Default population size, minimum 4.

    Examples
    --------
    >>> compute_default_popsize(5)
    8
    >>> compute_default_popsize(20)
    12
    """
    import math

    return max(4, int(4 + 3 * math.log(max(1, n_params))))
