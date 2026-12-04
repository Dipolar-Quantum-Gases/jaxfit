"""Generic interface for least-squares minimization."""

# mypy: disable-error-code="arg-type,assignment"
# Note: Remaining mypy errors are arg-type/assignment mismatches where Optional values
# are passed to methods expecting non-Optional, or Literal type narrowing issues.
# These require deeper refactoring. Fixed in this file: check_x_scale types,
# safe_clip→jnp.clip, logger.warning, None callable guards, return type fixes.

from __future__ import annotations

import contextvars
import enum
import functools
import hashlib
import logging
import os
import sys
import threading
import types
from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any, Literal
from warnings import warn

import numpy as np

# Initialize JAX configuration through central config
from nlsq.config import (
    JAXConfig,
    model_output,
    x64_restored,
)

__jax_config = JAXConfig()
import jax
import jax.numpy as jnp
import jaxlib
from jax import jacfwd, jacrev, jit
from jax.extend import core as jex_core
from jax.scipy.linalg import solve_triangular as jax_solve_triangular

try:  # the PRNG implementation registry moved in JAX 0.12
    from jax._src.random.prng import prngs as _PRNG_REGISTRY
except ImportError:  # pragma: no cover
    try:
        from jax._src.prng import prngs as _PRNG_REGISTRY
    except ImportError:
        _PRNG_REGISTRY = {}  # unknown layout: every typed PRNG key is refused
try:
    from jax._src.numpy.hijax import SearchSorted as _SearchSorted

    _JAX_CALLABLE_PARAM_TYPES = frozenset({_SearchSorted})
except ImportError:  # pragma: no cover
    _JAX_CALLABLE_PARAM_TYPES = frozenset()

from nlsq.caching.memory_manager import get_memory_manager
from nlsq.caching.unified_cache import get_global_cache
from nlsq.common_scipy import EPS, in_bounds, make_strictly_feasible
from nlsq.config import (
    read_host,
    require_x64,
    to_float64,
)
from nlsq.constants import DEFAULT_FTOL, DEFAULT_GTOL, DEFAULT_XTOL
from nlsq.core._option_checks import (
    has_complex,
    require_real,
    require_usable_tolerances,
    validate_f_scale,
    validate_max_nfev,
    validate_tolerance,
    validate_tr_solver,
    warn_ignored_call_args,
)
from nlsq.core.loss_functions import LossFunctionsJIT
from nlsq.core.trf import TrustRegionReflective, _timed_call
from nlsq.stability.guard import NumericalStabilityGuard
from nlsq.types import ArrayLike, BoundsTuple, CallbackFunction
from nlsq.utils.diagnostics import OptimizationDiagnostics
from nlsq.utils.logging import get_logger


def jacobian_mode_selector(
    n_params: int,
    n_residuals: int,
    mode: str = "auto",
) -> tuple[str, str]:
    """Select Jacobian automatic differentiation mode based on problem dimensions.

    Automatically chooses between forward-mode (jacfwd) and reverse-mode (jacrev)
    automatic differentiation based on the Jacobian shape to minimize computational cost.

    Parameters
    ----------
    n_params : int
        Number of parameters (columns in Jacobian)
    n_residuals : int
        Number of residuals (rows in Jacobian)
    mode : {'auto', 'fwd', 'rev'}, optional
        Jacobian mode selection. Default is 'auto'.
        - 'auto': Automatically select based on problem dimensions
        - 'fwd': Force forward-mode AD (jacfwd)
        - 'rev': Force reverse-mode AD (jacrev)

    Returns
    -------
    selected_mode : str
        Selected mode ('fwd' or 'rev')
    rationale : str
        Human-readable explanation of the selection

    Raises
    ------
    ValueError
        If mode is not one of 'auto', 'fwd', 'rev'

    Notes
    -----
    Selection heuristic for 'auto' mode:

    - Use jacrev when n_params > n_residuals (tall Jacobian, more params than residuals)

      - Reverse-mode is O(n_residuals) operations
      - Forward-mode would be O(n_params) operations

    - Use jacfwd when n_params <= n_residuals (wide Jacobian, more residuals than params)

      - Forward-mode is O(n_params) operations
      - Reverse-mode would be O(n_residuals) operations

    For high-parameter problems (e.g., 1000 params, 100 residuals), jacrev needs
    fewer passes than jacfwd.

    Examples
    --------
    >>> from nlsq.core.least_squares import jacobian_mode_selector
    >>> # Tall Jacobian (many parameters, few residuals)
    >>> mode, rationale = jacobian_mode_selector(1000, 100, mode='auto')
    >>> print(mode, rationale)
    rev jacrev (1000 params > 100 residuals)

    >>> # Wide Jacobian (few parameters, many residuals)
    >>> mode, rationale = jacobian_mode_selector(100, 1000, mode='auto')
    >>> print(mode, rationale)
    fwd jacfwd (100 params <= 1000 residuals)

    >>> # Manual override
    >>> mode, rationale = jacobian_mode_selector(1000, 100, mode='fwd')
    >>> print(mode, rationale)
    fwd explicit override: fwd
    """
    if mode == "auto":
        # Heuristic: use jacrev for tall Jacobians (n_params > n_residuals)
        # because reverse-mode is O(n_residuals) vs forward-mode O(n_params)
        if n_params > n_residuals:
            return "rev", f"jacrev ({n_params} params > {n_residuals} residuals)"
        return "fwd", f"jacfwd ({n_params} params <= {n_residuals} residuals)"
    if mode in ("fwd", "rev"):
        return mode, f"explicit override: {mode}"
    raise ValueError(
        f"Invalid jacobian_mode: {mode}. Must be 'auto', 'fwd', or 'rev'",
    )


TERMINATION_MESSAGES = {
    -4: "The gradient (Jacobian or residuals) contains non-finite values.",
    -3: "Inner optimization loop exceeded maximum iterations.",
    -2: "Stopped by `callback` (raised `StopOptimization`/`StopIteration` or returned True).",
    -1: "Improper input parameters status returned from `leastsq`",
    0: "The maximum number of function evaluations is exceeded.",
    1: "`gtol` termination condition is satisfied.",
    2: "`ftol` termination condition is satisfied.",
    3: "`xtol` termination condition is satisfied.",
    4: "Both `ftol` and `xtol` termination conditions are satisfied.",
}


class _ImproperInputError(TypeError, ValueError):
    """method='lm' with fewer residuals than parameters (``TypeError`` for
    leastsq/curve_fit compatibility, ``ValueError`` as scipy's least_squares)."""


def _real_array(name: str, value: Any) -> np.ndarray:
    """``value`` as a float array; ``ValueError`` rather than dropping an imaginary part."""
    require_real(name, value)
    return np.asarray(value, dtype=float)


def prepare_bounds(bounds, n) -> tuple[np.ndarray, np.ndarray]:
    """Prepare bounds for optimization.

    This function prepares the bounds for the optimization by ensuring that
    they are both 1-D arrays of length `n`. If either bound is a scalar, it is
    resized to an array of length `n`.

    Parameters
    ----------
    bounds : Tuple[np.ndarray, np.ndarray]
        The lower and upper bounds for the optimization.
    n : int
        The length of the bounds arrays.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        The prepared lower and upper bounds arrays.

    Raises
    ------
    ValueError
        If either bound is complex.
    """
    if hasattr(bounds, "lb") and hasattr(bounds, "ub"):  # scipy.optimize.Bounds
        bounds = (bounds.lb, bounds.ub)
    lb, ub = (_real_array("bounds", b) for b in bounds)
    if lb.ndim == 0:
        lb = np.resize(lb, n)

    if ub.ndim == 0:
        ub = np.resize(ub, n)

    return lb, ub


def check_tolerance(
    ftol: float,
    xtol: float,
    gtol: float,
    method: str,
) -> tuple[float, float, float]:
    """Check and prepare tolerance values for optimization.

    This function checks the tolerance values for the optimization and
    prepares them for use. If any of the tolerances is `None`, it is set to
    0. If any of the tolerances is lower than the machine epsilon, a warning
    is issued and the tolerance is left as given; with ``method="lm"`` a
    `ValueError` is raised instead. If all tolerances are lower than the
    machine epsilon, a `ValueError` is raised.

    Parameters
    ----------
    ftol : float
        The tolerance for the optimization function value.
    xtol : float
        The tolerance for the optimization variable values.
    gtol : float
        The tolerance for the optimization gradient values.
    method : str
        The name of the optimization method.

    Returns
    -------
    Tuple[float, float, float]
        The prepared tolerance values.

    Raises
    ------
    ValueError
        If ``method`` is ``"lm"`` and any tolerance is below machine epsilon,
        if all three tolerances are below machine epsilon, or if
        ``validate_tolerance`` rejects a tolerance (for example NaN).
    """

    ftol = validate_tolerance("ftol", ftol)
    xtol = validate_tolerance("xtol", xtol)
    gtol = validate_tolerance("gtol", gtol)

    if method == "lm" and min(ftol, xtol, gtol) < EPS:
        # scipy: method='lm' needs every tolerance enabled (None/0 is rejected)
        raise ValueError(
            "All tolerances must be higher than machine epsilon "
            f"({EPS:.2e}) for method 'lm'."
        )
    require_usable_tolerances(ftol, xtol, gtol)

    return ftol, xtol, gtol


def check_x_scale(
    x_scale: str | Sequence[float] | np.ndarray,
    x0: np.ndarray,
) -> str | np.ndarray:
    """Check and prepare the `x_scale` parameter for optimization.

    This function checks and prepares the `x_scale` parameter for the
    optimization. `x_scale` can either be 'jac' or an array_like with positive
    numbers. If it's 'jac' the jacobian is used as the scaling.

    Parameters
    ----------
    x_scale : str | Sequence[float] | np.ndarray
        The scaling for the optimization variables.
    x0 : np.ndarray
        The initial guess for the optimization variables.

    Returns
    -------
    str | np.ndarray
        The prepared `x_scale` parameter.

    Raises
    ------
    ValueError
        If ``x_scale`` is neither ``'jac'`` nor an array_like of finite
        positive real numbers, or if its shape is inconsistent with ``x0``.
    """

    if isinstance(x_scale, str) and x_scale == "jac":
        return x_scale

    if has_complex(x_scale):
        raise ValueError("`x_scale` must be real.")

    try:
        x_scale_arr = np.asarray(x_scale, dtype=float)
        valid: bool = bool(np.all(np.isfinite(x_scale_arr)) and np.all(x_scale_arr > 0))
    except (ValueError, TypeError):
        valid = False

    if not valid:
        raise ValueError("`x_scale` must be 'jac' or array_like with positive numbers.")

    if x_scale_arr.ndim == 0:
        x_scale_arr = np.resize(x_scale_arr, x0.shape)

    if x_scale_arr.shape != x0.shape:
        raise ValueError("Inconsistent shapes between `x_scale` and `x0`.")

    return x_scale_arr


class AutoDiffJacobian:
    """Wraps the residual fit function such that automatic differentiation is performed.

    Supports both forward-mode (jacfwd) and reverse-mode (jacrev) automatic differentiation.
    This needs to be a class since we need to maintain in memory three different versions
    of the Jacobian for different sigma/covariance cases.
    """

    def create_ad_jacobian(
        self,
        func: Callable,
        num_args: int,
        masked: bool = True,
        mode: str = "fwd",
    ) -> Callable:
        """Creates a function that returns the autodiff jacobian of the
        residual fit function. The Jacobian of the residual fit function is
        equivalent to the Jacobian of the fit function.

        Parameters
        ----------
        func : Callable
            The function to take the jacobian of.
        num_args : int
            The number of arguments the function takes.
        masked : bool, optional
            Whether to use a masked jacobian, by default True
        mode : str, optional
            Jacobian mode ('fwd' or 'rev'), by default 'fwd'

        Returns
        -------
        Callable
            The function that returns the autodiff jacobian of the given
            function.
        """

        # create a list of argument indices for the wrapped function which
        # will correspond to the arguments of the residual fit function and
        # will be passed to JAX's jacfwd/jacrev function.
        arg_list = [4 + i for i in range(num_args)]

        # Select the appropriate JAX differentiation function
        jac_func_ad = jacfwd if mode == "fwd" else jacrev

        # Note: Uses @jit (not cached_jit) because these closures capture 'func'
        # which changes each call, so caching based on source wouldn't work
        @jit
        def wrap_func(*all_args) -> jnp.ndarray:
            """Wraps the residual fit function such that it can be passed to the
            jacfwd/jacrev function. Both require the function to have a single list
            of arguments.
            """
            xdata, ydata, data_mask, atransform = all_args[:4]
            args = jnp.array(all_args[4:])
            return model_output(func(args, xdata, ydata, data_mask, atransform))

        @jit
        def jac_func(
            args: jnp.ndarray,
            xdata: jnp.ndarray,
            ydata: jnp.ndarray,
            data_mask: jnp.ndarray,
            atransform: jnp.ndarray,
        ) -> jnp.ndarray:
            """Returns the jacobian. Places all the residual fit function
            arguments into a single list for the wrapped residual fit function.
            Then calls the jacfwd or jacrev function on the wrapped function with
            the arglist of the arguments to differentiate with respect to which
            is only the arguments of the original fit function.
            """

            fixed_args = [xdata, ydata, data_mask, atransform]
            # reverse mode returns derivatives in the precision of `args`
            all_args = [*fixed_args, *to_float64(args, integers=True)]
            jac_result = jac_func_ad(wrap_func, argnums=arg_list)(*all_args)
            return jnp.array(jac_result)

        @jit
        def masked_jac(
            args: jnp.ndarray,
            xdata: jnp.ndarray,
            ydata: jnp.ndarray,
            data_mask: jnp.ndarray,
            atransform: jnp.ndarray,
        ) -> jnp.ndarray:
            """Returns the masked jacobian."""
            Jt = jac_func(args, xdata, ydata, data_mask, atransform)
            J = (jnp.where(data_mask, Jt, 0) if data_mask is not None else Jt).T
            return jnp.atleast_2d(J)

        @jit
        def no_mask_jac(
            args: jnp.ndarray,
            xdata: jnp.ndarray,
            ydata: jnp.ndarray,
            data_mask: jnp.ndarray,
            atransform: jnp.ndarray,
        ) -> jnp.ndarray:
            """Returns the unmasked jacobian."""
            J = jac_func(args, xdata, ydata, data_mask, atransform).T
            return jnp.atleast_2d(J)

        if masked:
            self.jac = masked_jac
        else:
            self.jac = no_mask_jac
        return self.jac


def _safe_coords(xdata: jnp.ndarray, data_mask: jnp.ndarray) -> jnp.ndarray:
    """Replace excluded/padded observations' coordinates by the first valid one.

    Masking the residual *after* the model call is not enough for reverse-mode
    AD: a model that is non-finite (or has a non-finite derivative) at an
    excluded row leaks ``0 * NaN`` into the gradient. Evaluating the model on a
    valid coordinate there keeps every backward pass finite while the
    post-evaluation ``where(mask, r, 0)`` keeps the residual unchanged. With an
    all-True mask this is the identity.

    Contract: the model must be pointwise in the observation axis (row ``i`` of
    the output depends only on coordinate ``i``), as already required for padding
    and for the streaming paths. A batch-dependent model (``x - mean(x)``) sees
    the substituted coordinates of excluded rows.
    """
    if type(xdata) in (tuple, list):  # coordinate containers such as (X, Y)
        if len(xdata) != data_mask.shape[0] or any(jnp.ndim(c) for c in xdata):
            return type(xdata)(_safe_coords(c, data_mask) for c in xdata)
        # one channel given as a flat sequence: substitute, keep its type
        return type(xdata)(_safe_coords(jnp.asarray(xdata), data_mask))
    if (
        not hasattr(xdata, "ndim")
        or xdata.ndim == 0
        or xdata.shape[-1] != data_mask.shape[0]
    ):
        return xdata
    first_valid = jnp.take(xdata, jnp.argmax(data_mask), axis=-1)[..., None]
    return jnp.where(data_mask, xdata, first_valid)


def _retained_factor(factor: jnp.ndarray, keep: jnp.ndarray) -> jnp.ndarray:
    """Cholesky factor of ``factor @ factor.T`` restricted to the kept observations.

    Parameters
    ----------
    factor : jnp.ndarray
        Lower-triangular ``(m, m)`` factor; entries above the diagonal are ignored.
    keep : jnp.ndarray
        Boolean mask of shape ``(m,)``.

    Returns
    -------
    jnp.ndarray
        ``(m, m)`` lower-triangular factor whose kept block is the Cholesky factor
        of the kept covariance block and which is the identity elsewhere, so that
        whitening a masked residual (or Jacobian) equals dropping the excluded
        observations. ``factor`` itself if it already has the identity there.
    """
    m = keep.shape[0]
    both = keep[:, None] & keep[None, :]
    eye = jnp.eye(m, dtype=factor.dtype)
    lower = jnp.tril(factor)
    # curve_fit already decouples sigma: skip a second O(m^3) factorisation
    if not bool(jnp.any(jnp.where(both, 0, lower - eye))):
        return factor
    kept = jnp.flatnonzero(keep)
    # thin QR of the k kept rows, O(m k^2), instead of cholesky(L @ L.T), which
    # would square the condition number
    R = jnp.linalg.qr(lower[kept].T, mode="r")
    sign = jnp.where(jnp.diagonal(R) < 0, -1.0, 1.0)
    return eye.at[jnp.ix_(kept, kept)].set(R.T * sign)


def _prepare_transform(transform: Any, data_mask: jnp.ndarray) -> jnp.ndarray:
    """Validate an array-like residual ``transform`` and apply ``data_mask`` to it.

    Parameters
    ----------
    transform : array_like
        Weights of shape ``(m,)`` (or ``(1,)``, broadcast to every observation),
        or a lower-triangular covariance factor of shape ``(m, m)``.
    data_mask : jnp.ndarray
        Boolean mask of shape ``(m,)``.

    Returns
    -------
    jnp.ndarray
        The float transform; a 2-D factor is restricted to the kept observations.

    Raises
    ------
    ValueError
        If ``transform`` is complex or has any other shape.
    """
    if has_complex(transform):
        raise ValueError("`transform` must be real.")
    transform = jnp.asarray(transform, dtype=float)
    m = data_mask.shape[0]
    if transform.shape not in ((m,), (1,), (m, m)):
        raise ValueError(
            f"`transform` must have shape ({m},) or ({m}, {m}) to match the "
            f"{m} observations, got {transform.shape}."
        )
    if transform.ndim == 2 and not bool(jnp.all(data_mask)):
        transform = _retained_factor(transform, data_mask)
    return transform


def _closure_aware_changed(old_fn: Callable | None, new_fn: Callable) -> bool:
    """Return True if ``new_fn`` differs from ``old_fn`` in a way that means
    a cached wrapper built from ``old_fn`` can no longer be reused.

    Bytecode (``co_code``) alone is not function identity: two functions can
    share ``co_code`` but differ in captured constants (``co_consts``) or
    closure cells, behaving differently. Comparing all three means reusing
    an optimizer instance with a new function/Jacobian cannot silently keep
    the stale one. Any comparison failure (e.g. non-code callables, or
    closure cells holding array-valued content that can't be compared with
    a plain ``!=``) fails safe by reporting a change, forcing a rewrap.
    """
    if old_fn is None:
        return True
    if old_fn is new_fn:
        return False
    try:
        if hasattr(old_fn, "__code__") and hasattr(new_fn, "__code__"):
            old_code, new_code = old_fn.__code__, new_fn.__code__
            old_closure = tuple(
                cell.cell_contents for cell in (old_fn.__closure__ or ())
            )
            new_closure = tuple(
                cell.cell_contents for cell in (new_fn.__closure__ or ())
            )
            return (
                old_code.co_code != new_code.co_code
                or old_code.co_consts != new_code.co_consts
                # global/attribute names are bytecode operands, not part of co_code
                or old_code.co_names != new_code.co_names
                # same global names can resolve to different values in another namespace
                or old_fn.__globals__ is not new_fn.__globals__
                or old_closure != new_closure
                # Same bytecode, different state: bound-method receiver and
                # default arguments (compared by ==; arrays raise -> rewrap).
                or getattr(old_fn, "__self__", None)
                is not getattr(new_fn, "__self__", None)
                or old_fn.__defaults__ != new_fn.__defaults__
                or old_fn.__kwdefaults__ != new_fn.__kwdefaults__
            )
        return old_fn != new_fn
    except Exception:
        return True


# Residual/Jacobian wrapper bundles for the autodiff path, shared across
# LeastSquares instances. curve_fit() builds a new LeastSquares per call, so
# per-instance wrappers were re-traced and re-compiled on every fit.
#
# A cache hit requires an identical traced computation: the model is traced
# abstractly on every call and the key is a structural digest of its closed
# jaxpr (_snapshot_jaxpr: primitive objects, canonicalised params, avals incl.
# weak_type, const/literal bytes), the AD mode and the effective jax config.
# Any model state read at trace time is therefore part of the key.
# Cached wrappers evaluate that jaxpr, never the user function, so a later
# re-trace cannot pick up state the key did not see.
_logger = logging.getLogger(__name__)
_WRAPPER_CACHE_SIZE = 32
_wrapper_cache: OrderedDict[tuple, tuple] = OrderedDict()
_wrapper_cache_lock = threading.Lock()
_bind_lock = threading.RLock()


def clear_wrapper_cache() -> None:
    """Drop every cached residual/Jacobian wrapper bundle.

    `curve_fit` reuses the compiled residual/Jacobian of a model across calls
    when the model traces to an identical computation. Call this (or
    `nlsq.clear_cache()`) to free them. Set ``NLSQ_DISABLE_WRAPPER_CACHE=1``
    to disable the cache entirely.
    """
    with _wrapper_cache_lock:
        _wrapper_cache.clear()


class _Uncacheable(Exception):
    """Raised while digesting a jaxpr that cannot be keyed exactly."""


# Remaining bytes the digest may copy or hash ([int] or None = unlimited), charged before
# each array is copied (_private) or read to host (_array_key). Set by callers that must
# not hold data-sized snapshots, e.g. the exact streaming solver's kernel cache.
_snapshot_budget: contextvars.ContextVar[list[int] | None] = contextvars.ContextVar(
    "_snapshot_budget", default=None
)


def _charge(value: Any) -> None:
    budget = _snapshot_budget.get()
    if budget is None:
        return
    budget[0] -= int(getattr(value, "nbytes", 0) or 0)
    if budget[0] < 0:
        raise _Uncacheable("captured constants exceed the snapshot byte budget")


_MESH_TYPES = (jax.sharding.Mesh, jax.sharding.AbstractMesh)
_PRNG_IMPLS = frozenset({"threefry2x32", "rbg", "unsafe_rbg"})
_JAX_DIRS = tuple(os.path.dirname(m.__file__) + os.sep for m in (jax, jaxlib))
_jax_primitive_ids: set[int] = set()
_jax_primitive_scan_size = 0


def _is_jax_primitive(prim: Any) -> bool:
    """True iff `prim` is a module-level primitive of jax/jaxlib.

    A user-made primitive's implementation/lowering state is not part of a
    jaxpr, so such primitives are refused.
    """
    global _jax_primitive_scan_size  # noqa: PLW0603
    if (
        id(prim) not in _jax_primitive_ids
        and len(sys.modules) != _jax_primitive_scan_size
    ):
        _jax_primitive_scan_size = len(sys.modules)
        for name, mod in list(sys.modules.items()):
            if mod is None or not _from_jax(name):
                continue
            for value in list(vars(mod).values()):
                if isinstance(value, jex_core.Primitive):
                    _jax_primitive_ids.add(id(value))
    return id(prim) in _jax_primitive_ids


def _aval_key(aval: Any) -> tuple:
    if not isinstance(aval, jax.core.ShapedArray):
        raise _Uncacheable(f"unsupported aval {type(aval).__name__}")
    return (tuple(aval.shape), aval.dtype, bool(aval.weak_type))


def _array_key(value: Any) -> tuple:
    dtype = getattr(value, "dtype", None)
    if dtype is not None and jax.dtypes.issubdtype(dtype, jax.dtypes.prng_key):
        # Typed PRNG keys: a built-in implementation (the object JAX
        # registered, not just its name) + raw key bits (immutable jax.Array).
        # A define_prng_impl() implementation runs user code the jaxpr does
        # not contain, so it is refused.
        impl = getattr(dtype, "_impl", None)
        name = getattr(impl, "name", None)
        if name not in _PRNG_IMPLS or _PRNG_REGISTRY.get(name) is not impl:
            raise _Uncacheable(f"PRNG implementation {name!r}")
        raw = jax.random.key_data(value)
        _charge(
            raw
        )  # before the host read; the ndarray below is then not charged again
        data = np.asarray(raw)
        return ("prng_key", name, tuple(value.shape), _array_key(data))
    if not isinstance(value, np.ndarray):  # ndarrays were charged by _private
        _charge(value)
    arr = np.ascontiguousarray(np.asarray(value))
    if arr.dtype.hasobject:
        raise _Uncacheable("object array")
    return (arr.dtype.str, arr.shape, hashlib.sha256(arr.tobytes()).hexdigest())


def _private(value: Any) -> Any:
    """Snapshot of host-mutable data; immutable values are returned as is."""
    if not isinstance(value, np.ndarray):
        return value
    _charge(value)
    return np.array(value, copy=True)


def _canon_param(value: Any) -> tuple[Any, Any]:
    """(value with private snapshots, exact hashable key) of a primitive param."""
    t = type(value)
    if isinstance(value, jex_core.Jaxpr):
        return _snapshot_jaxpr(value)
    namedtuple = isinstance(value, tuple) and hasattr(value, "_fields")
    if t in (tuple, list) or namedtuple:
        pairs = [_canon_param(v) for v in value]
        vals = [v for v, _ in pairs]
        rebuilt = t(*vals) if namedtuple else t(vals)
        # The type object itself (not its name) plus its field order.
        fields = tuple(value._fields) if namedtuple else ()
        return rebuilt, (t, fields, tuple(k for _, k in pairs))
    if t is frozenset:
        keys = frozenset(_canon_param(v)[1] for v in value)  # order-independent
        return value, (t, keys)
    if t is dict:
        pairs = {k: _canon_param(v) for k, v in value.items()}
        return (
            {k: v for k, (v, _) in pairs.items()},
            ("dict", tuple(sorted((k, c) for k, (_, c) in pairs.items()))),
        )
    if value is None or t in (bool, int, str, bytes):
        return value, (t.__name__, value)
    if t is float:
        return value, ("float", value.hex())
    if t is complex:
        return value, ("complex", value.real.hex(), value.imag.hex())
    if isinstance(value, np.dtype):
        return value, (np.dtype, value)
    if isinstance(value, (np.ndarray, np.generic, jax.Array)):
        snap = _private(value)
        return snap, ("array", _array_key(snap))
    if isinstance(value, enum.Enum):
        return value, (t, value.name)
    if isinstance(value, functools.partial):
        # jax.tree_util.Partial and friends wrap arbitrary user callables.
        raise _Uncacheable(f"partial param of type {t.__module__}.{t.__name__}")
    # A module-level JAX function (e.g. a jax.checkpoint_policies policy):
    # the real attribute of an imported jax/jaxlib module, without closure or
    # attributes, keyed by identity + defaults. A spoofed __module__ fails.
    if t is types.FunctionType:
        if value.__closure__ or value.__dict__ or not _jax_attr(value):
            raise _Uncacheable(f"function {value.__module__}.{value.__qualname__}")
        return value, (
            "fn",
            value,
            _canon_param(value.__defaults__)[1],
            _canon_param(value.__kwdefaults__)[1],
        )
    module = t.__module__
    if not _from_jax(module):
        raise _Uncacheable(f"param of type {module}.{t.__name__}")
    # JAX's own immutable, hashable param objects (shardings, Inline, flat
    # trees, ...), keyed by their own equality, as JAX's caches do. Mesh is
    # callable only as a context manager.
    if not callable(value) or isinstance(value, _MESH_TYPES):
        hash(value)
        return value, (t, value)
    # JAX operation objects of an allowlisted exact class (e.g. SearchSorted):
    # keyed by class and canonicalised attributes. Every other callable,
    # including any user callable, is refused.
    if t in _JAX_CALLABLE_PARAM_TYPES:
        return value, (t, _canon_param(dict(vars(value)))[1])
    raise _Uncacheable(f"callable param of type {module}.{t.__name__}")


def _from_jax(module: str | None) -> bool:
    return bool(module) and (
        module in ("jax", "jaxlib") or module.startswith(("jax.", "jaxlib."))
    )


def _jax_attr(fn: types.FunctionType) -> bool:
    """True iff `fn` is the attribute `fn.__name__` of an imported jax/jaxlib module."""
    mod = sys.modules.get(fn.__module__)
    path = getattr(mod, "__file__", None)
    return (
        isinstance(path, str)
        and path.startswith(_JAX_DIRS)
        and getattr(mod, fn.__name__, None) is fn
    )


def _snapshot_jaxpr(jaxpr: Any) -> tuple[Any, tuple]:
    """(copy of `jaxpr` with private constants, exact structural key).

    The key covers every equation's primitive object, canonicalised params
    (recursing into nested jaxprs and their constants), literal values by
    dtype/shape/bytes, variable wiring and avals, and constants by bytes.
    """
    ids: dict[Any, int] = {}

    def atom(a: Any) -> tuple[Any, tuple]:
        if isinstance(a, jex_core.Literal):
            val = _private(a.val)
            lit = a if val is a.val else jex_core.Literal(val, a.aval)
            return lit, ("lit", _aval_key(a.aval), _array_key(val))
        ids.setdefault(a, len(ids))
        return a, ("var", ids[a], _aval_key(a.aval))

    head = tuple(atom(v)[1] for v in (*jaxpr.constvars, *jaxpr.invars))
    eqns, eqn_keys = [], []
    for eqn in jaxpr.eqns:
        prim = eqn.primitive
        if (
            eqn.effects
            or "callback" in prim.name
            # A custom derivative rule is a live Python callable that JAX
            # re-invokes at (re)compile time: a cached entry would keep the
            # owner's closure alive and could read its *current* state while
            # fitting another model. Such models are not cached.
            or prim.name.startswith(("custom_vjp", "custom_jvp"))
            or not _is_jax_primitive(prim)
        ):
            raise _Uncacheable(f"primitive {prim.name}")
        ins = [atom(a) for a in eqn.invars]
        params, param_keys = {}, []
        for name in sorted(eqn.params):
            params[name], key = _canon_param(eqn.params[name])
            param_keys.append((name, key))
        outs = tuple(atom(o)[1] for o in eqn.outvars)
        eqns.append(eqn.replace(invars=[a for a, _ in ins], params=params))
        eqn_keys.append((prim, tuple(param_keys), tuple(k for _, k in ins), outs))
    outvars = [atom(o) for o in jaxpr.outvars]
    consts = [_private(c) for c in jaxpr.consts]
    new = jaxpr.replace(eqns=eqns, outvars=[o for o, _ in outvars]).with_consts(consts)
    key = (
        head,
        tuple(eqn_keys),
        tuple(k for _, k in outvars),
        tuple(_array_key(c) for c in consts),
    )
    return new, key


def _trace_model(
    fun: Callable, xdata: Any, ydata: Any, x0: np.ndarray, mode: str
) -> tuple[tuple, Any, tuple] | None:
    """(cache key, private jaxpr, input aval keys) of `fun`, or None.

    `fun` is traced as the residual wrappers call it (x as delivered by
    _safe_coords, incl. weak_type; n scalar params of x0's dtype). Its
    Jacobian is then fixed by the jaxpr (JAX's own AD rules; custom derivative
    rules and user primitives are refused). None (uncached path) when the
    cache is disabled, tracing fails, or anything in the jaxpr cannot be keyed
    exactly (effects, callbacks, custom rules, user primitives, unknown params).
    """
    if os.environ.get("NLSQ_DISABLE_WRAPPER_CACHE") == "1":
        return None
    try:
        x_in = jax.ShapeDtypeStruct(
            xdata.shape, xdata.dtype, weak_type=bool(getattr(xdata, "weak_type", False))
        )
        mask = jax.ShapeDtypeStruct(jnp.shape(ydata), jnp.bool_)
        x_aval = jax.eval_shape(_safe_coords, x_in, mask)
        p_aval = jax.ShapeDtypeStruct((), jnp.asarray(x0).dtype)
        avals = (x_aval, *[p_aval] * x0.size)

        # Fresh wrappers on purpose: make_jaxpr caches traces by function
        # identity, which would return a stale jaxpr after a state change.
        def model(*a):
            out = fun(*a)
            # Only a bare array output: a pytree (even one leaf) carries
            # structure and aux data that evaluating the flat jaxpr would
            # drop. The structure is read off the real traced output here,
            # never rebuilt through a user tree_unflatten.
            treedef = jax.tree_util.tree_structure(out)
            if (
                treedef.num_leaves != 1
                or treedef.num_nodes != 1
                or not isinstance(out, jax.Array)
            ):
                raise _Uncacheable(f"non-array output {type(out).__name__}")
            return out

        primal = jax.make_jaxpr(model)(*avals)
        if primal.effects or len(primal.outvars) != 1:
            raise _Uncacheable("effects or non-array output")
        private, primal_key = _snapshot_jaxpr(primal)
        in_keys = tuple(_aval_key(a) for a in primal.in_avals)
        key = (primal_key, in_keys, mode, _config_key())
        hash(key)
    except Exception as exc:  # _Uncacheable, trace failure, unhashable
        _logger.debug("wrapper cache: not cached: %s: %s", type(exc).__name__, exc)
        return None
    return key, private, in_keys


def _config_key() -> tuple:
    """Every effective JAX config value, as the calling thread sees it.

    Opaque primitives (e.g. `random_bits`) are lowered per config at compile
    time, so a config change (incl. a context-manager override such as
    `jax.threefry_partitionable`) must miss. Any value the digest cannot key
    exactly refuses caching.
    """
    items = []
    for name, value in sorted(jax.config.values.items()):
        if value is not None and not isinstance(
            value, (bool, int, float, str, enum.Enum)
        ):
            raise _Uncacheable(f"config {name} of type {type(value).__name__}")
        items.append((name, _canon_param(value)[1]))
    return tuple(items)


def _model_from_jaxpr(jaxpr: Any, in_keys: tuple) -> Callable:
    """Model that evaluates the private `jaxpr` (no reference to the user fn)."""

    def model(*args):
        got = tuple(_aval_key(jax.typeof(a)) for a in args)
        if got != in_keys:
            raise ValueError(
                f"cached model called with inputs {got}, traced for {in_keys}"
            )
        return jax.core.eval_jaxpr(jaxpr, jaxpr.consts, *args)[0]

    return model


class LeastSquares:
    """Core least squares optimization engine with JAX acceleration.

    This class implements the main optimization algorithms for nonlinear least squares
    problems, including Trust Region Reflective (TRF) and Levenberg-Marquardt (LM).
    It handles automatic differentiation, bound constraints, loss functions, and
    uncertainty propagation.

    The class maintains separate automatic differentiation instances for different
    sigma configurations (no sigma, 1D sigma, 2D covariance matrix) to optimize
    compilation and execution performance.

    Notes
    -----
    An instance is not thread-safe: each fit rebinds the residual and Jacobian
    wrappers stored on ``self``, so concurrent fits must use one instance per
    thread (``curve_fit`` already builds a fresh instance per call).

    Attributes
    ----------
    trf : TrustRegionReflective
        Trust Region Reflective algorithm implementation
    ls : LossFunctionsJIT
        JIT-compiled loss function implementations
    logger : Logger
        Internal logger for debugging and performance tracking
    f : callable
        Current objective function being optimized
    jac : callable or None
        Current Jacobian function (None for automatic differentiation)
    adjn : AutoDiffJacobian
        Automatic differentiation instance for unweighted problems
    adj1d : AutoDiffJacobian
        Automatic differentiation instance for 1D sigma weighting
    adj2d : AutoDiffJacobian
        Automatic differentiation instance for 2D covariance matrix weighting

    Methods
    -------
    least_squares : Main optimization method
    """

    def __init__(
        self,
        enable_stability: bool = False,
        enable_diagnostics: bool = False,
        max_jacobian_elements_for_svd: int = 10_000_000,
    ) -> None:
        """Initialize LeastSquares with optimization algorithms and autodiff instances.

        Sets up the Trust Region Reflective solver, loss functions, and separate
        automatic differentiation instances for different weighting schemes to
        maximize JAX compilation efficiency.

        Parameters
        ----------
        enable_stability : bool, default False
            Enable numerical stability checks and fixes
        enable_diagnostics : bool, default False
            Enable optimization diagnostics collection
        max_jacobian_elements_for_svd : int, default 10_000_000
            Maximum Jacobian size (m × n elements) for SVD computation during
            stability checks. SVD is skipped for larger Jacobians.
        """
        super().__init__()  # not sure if this is needed
        self.trf = TrustRegionReflective()
        self.ls = LossFunctionsJIT()
        self.logger = get_logger("least_squares")
        # initialize jacobian to None and f to a dummy function
        self.f = lambda x: None
        self.jac: Callable[..., jnp.ndarray] | None = None
        # Cache key of the bound traced wrappers; None = built from self.f.
        self._wrapper_key: tuple | None = None
        self._wrapped_n: int | None = None  # n the uncached wrappers were built for
        self._wrapped_mode: str | None = None  # AD mode of the uncached Jacobian

        # need a separate instance of the autodiff class for each of the
        # the different sigma/covariance cases
        self.adjn = AutoDiffJacobian()
        self.adj1d = AutoDiffJacobian()
        self.adj2d = AutoDiffJacobian()

        # Initialize unified cache for JIT compilation tracking
        self.cache = get_global_cache()

        # Stability and diagnostics systems
        self.enable_stability = enable_stability
        self.enable_diagnostics = enable_diagnostics
        self.max_jacobian_elements_for_svd = max_jacobian_elements_for_svd

        if enable_stability:
            self.stability_guard = NumericalStabilityGuard(
                max_jacobian_elements_for_svd=max_jacobian_elements_for_svd,
            )
            self.memory_manager = get_memory_manager()

        if enable_diagnostics:
            self.diagnostics = OptimizationDiagnostics()

    def _validate_least_squares_inputs(
        self,
        x0: np.ndarray,
        bounds: tuple,
        method: str,
        jac,
        loss: str,
        verbose: int,
        max_nfev: float | None,
        ftol: float,
        xtol: float,
        gtol: float,
        x_scale,
        prepared_bounds: tuple[np.ndarray, np.ndarray] | None = None,
        tr_solver: str | None = None,
        f_scale: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, np.ndarray]:
        """Validate and prepare least squares inputs.

        Parameters
        ----------
        x0 : np.ndarray
            Initial guess. Must be real, finite, at most 1-D and feasible.
        bounds : tuple
            ``(lb, ub)`` pair, or an object with ``lb`` and ``ub`` attributes
            (such as ``scipy.optimize.Bounds``).
        method : str
            ``'trf'`` or ``'lm'``. ``'lm'`` requires ``loss='linear'`` and no
            finite bounds.
        jac : callable or None
            Jacobian function; must be ``None`` or callable.
        loss : str or callable
            Loss function name from ``IMPLEMENTED_LOSSES``, or a callable.
        verbose : int
            Verbosity level; must be 0, 1 or 2.
        max_nfev : float or None
            Maximum number of function evaluations. Not used by this method.
        ftol : float
            Function tolerance, validated by ``check_tolerance``.
        xtol : float
            Parameter tolerance, validated by ``check_tolerance``.
        gtol : float
            Gradient tolerance, validated by ``check_tolerance``.
        x_scale : str or array_like
            Parameter scaling, validated by ``check_x_scale``.
        prepared_bounds : tuple[np.ndarray, np.ndarray] or None, optional
            Pre-prepared bounds as (lb, ub). If provided, skips prepare_bounds call.
            This optimization avoids redundant bounds preparation when caller has
            already called prepare_bounds. Default is None.
        tr_solver : str or None, optional
            Trust-region solver option, checked by ``validate_tr_solver``.
            Default is None.
        f_scale : float, optional
            Soft margin between inlier and outlier residuals, checked by
            ``validate_f_scale`` unless ``loss == 'linear'``. Default is 1.0.

        Returns
        -------
        x0 : np.ndarray
            Validated initial guess
        lb : np.ndarray
            Lower bounds
        ub : np.ndarray
            Upper bounds
        ftol : float
            Function tolerance
        xtol : float
            Parameter tolerance
        gtol : float
            Gradient tolerance
        x_scale : np.ndarray
            Parameter scaling
        """
        # Validate loss function
        if not callable(loss) and loss not in self.ls.IMPLEMENTED_LOSSES:
            raise ValueError(
                f"`loss` must be one of {self.ls.IMPLEMENTED_LOSSES.keys()} or a callable.",
            )

        # Validate method. There is no separate LM algorithm in NLSQ --
        # trf_no_bounds() (selected automatically below when bounds are
        # unbounded) is already the same trust-region solver without CL
        # scaling/reflection, so 'lm' is accepted as an alias for that case
        # and rejected with bounds, matching scipy's own restriction.
        if method not in ("trf", "lm"):
            raise ValueError("`method` must be 'trf' or 'lm'")
        if method == "lm" and loss != "linear":
            raise ValueError("method='lm' supports only 'linear' loss function.")

        # Validate jac parameter
        if jac is not None and not callable(jac):
            raise ValueError("`jac` must be None or callable.")

        # Validate verbose level
        if verbose not in [0, 1, 2]:
            raise ValueError("`verbose` must be in [0, 1, 2].")

        # Validate bounds
        if hasattr(bounds, "lb") and hasattr(bounds, "ub"):  # scipy.optimize.Bounds
            bounds = (bounds.lb, bounds.ub)
        if len(bounds) != 2:
            raise ValueError("`bounds` must contain 2 elements.")

        validate_tr_solver(tr_solver)
        if loss != "linear":  # f_scale is unused by the linear loss (as in scipy)
            validate_f_scale(f_scale)

        # Validate x0
        x0 = np.atleast_1d(_real_array("x0", x0)).astype(float)  # always a copy

        if x0.ndim > 1:
            raise ValueError("`x0` must have at most 1 dimension.")
        if not np.all(np.isfinite(x0)):
            raise ValueError("`x0` must be finite.")

        # Use prepared bounds if provided, otherwise prepare them
        if prepared_bounds is not None:
            lb, ub = prepared_bounds
        else:
            lb, ub = prepare_bounds(bounds, x0.shape[0])

        if lb.shape != x0.shape or ub.shape != x0.shape:
            raise ValueError("Inconsistent shapes between bounds and `x0`.")

        if method == "lm" and (np.any(np.isfinite(lb)) or np.any(np.isfinite(ub))):
            raise ValueError("Method 'lm' doesn't work when there are bounds.")

        if np.any(lb >= ub):
            raise ValueError(
                "Each lower bound must be strictly less than each upper bound.",
            )

        if not in_bounds(x0, lb, ub):
            raise ValueError("`x0` is infeasible.")

        # Check and prepare scaling/tolerances
        x_scale = check_x_scale(x_scale, x0)
        ftol, xtol, gtol = check_tolerance(ftol, xtol, gtol, method)
        x0 = make_strictly_feasible(x0, lb, ub)

        return x0, lb, ub, ftol, xtol, gtol, x_scale

    def _setup_functions(
        self,
        fun: Callable,
        jac: Callable | None,
        xdata: jnp.ndarray | None,
        ydata: jnp.ndarray | None,
        transform: jnp.ndarray | None,
        x0: np.ndarray,
        args: tuple,
        kwargs: dict,
        jacobian_mode_selected: str = "fwd",
        data_mask: jnp.ndarray | None = None,
    ) -> tuple:
        """Setup residual and Jacobian functions.

        Returns
        -------
        rfunc : callable
            Residual function
        jac_func : callable
            Jacobian function
        """
        if xdata is not None and ydata is not None:
            # Autodiff path: reuse wrappers of an identical traced computation.
            traced = jac is None and self._bind_traced_wrappers(
                fun, xdata, ydata, x0, jacobian_mode_selected
            )
            if not traced:
                # Uncached path. Rebuild if the bound wrappers came from a
                # traced jaxpr or the fit function changed.
                func_update = (
                    self._wrapper_key is not None
                    or self._wrapped_n != self.n  # autodiff Jacobian is sized by n
                    or (jac is None and self._wrapped_mode != jacobian_mode_selected)
                    or _closure_aware_changed(self.f, fun)
                )
                self._wrapper_key = None
                if func_update:
                    self.update_function(fun)
                    self._wrapped_n = self.n
                    if jac is None:
                        self.autdiff_jac(jac, mode=jacobian_mode_selected)
                        self._wrapped_mode = jacobian_mode_selected

                # Handle analytical Jacobian
                if jac is not None:
                    if _closure_aware_changed(self.jac, jac):
                        self.wrap_jac(jac)
                elif self.jac is not None and not func_update:
                    self.autdiff_jac(jac, mode=jacobian_mode_selected)

            # Select appropriate residual function and Jacobian
            if transform is None:
                rfunc = self.func_none
                jac_func = self.jac_none
            elif transform.ndim == 1:
                rfunc = self.func_1d
                jac_func = self.jac_1d
            else:
                rfunc = self.func_2d
                jac_func = self.jac_2d
        else:
            # SciPy compatibility mode
            if transform is not None:
                raise ValueError(
                    "`transform` is only supported with xdata/ydata; a direct "
                    "residual function must apply its own weighting."
                )

            def wrap_func(fargs, xdata, ydata, data_mask, atransform):
                residuals = jnp.atleast_1d(model_output(fun(fargs, *args, **kwargs)))
                if data_mask is not None:
                    if data_mask.shape != residuals.shape:
                        raise ValueError("Data mask doesn't match residual shape.")
                    residuals = jnp.where(data_mask, residuals, 0.0)
                return residuals

            rfunc = wrap_func
            if jac is None:
                adj = AutoDiffJacobian()
                # An opaque residual cannot be pre-masked: under reverse mode a
                # non-finite derivative of an excluded row leaks 0 * NaN into
                # every column. Forward mode selects the tangent and is exact.
                direct_mode = "fwd" if data_mask is not None else jacobian_mode_selected
                jac_func = adj.create_ad_jacobian(
                    wrap_func,
                    x0.size,
                    masked=True,
                    mode=direct_mode,
                )
            else:
                # Capture jac in closure with proper type narrowing
                jac_callable = jac

                def wrap_jac(fargs, xdata, ydata, data_mask, atransform):
                    J = model_output(jac_callable(fargs, *args, **kwargs))
                    J = jnp.atleast_2d(J)
                    if data_mask is not None:
                        J = jnp.where(data_mask[:, None], J, 0.0)
                    return J

                jac_func = wrap_jac

        return rfunc, jac_func

    def _evaluate_initial_residuals_and_jacobian(
        self,
        rfunc: Callable,
        jac_func: Callable,
        x0: np.ndarray,
        xdata: jnp.ndarray | None,
        ydata: jnp.ndarray | None,
        data_mask: jnp.ndarray | None,
        transform: jnp.ndarray | None,
        initial_times: list[float] | None = None,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Evaluate initial residuals and Jacobian, with stability checks.

        Parameters
        ----------
        rfunc : Callable
            Residual function
        jac_func : Callable
            Jacobian function
        x0 : np.ndarray
            Initial parameters
        xdata : jnp.ndarray | None
            X data
        ydata : jnp.ndarray | None
            Y data
        data_mask : jnp.ndarray | None
            Data mask
        transform : jnp.ndarray | None
            Transform matrix
        initial_times : list, optional
            If given, filled with the seconds taken by the residual and the
            Jacobian evaluation at ``x0`` (``timeit``).

        Returns
        -------
        f0 : jnp.ndarray
            Initial residuals
        J0 : jnp.ndarray
            Initial Jacobian

        Raises
        ------
        ValueError
            If residuals are not 1-D or not finite
        """
        if initial_times is None:
            f0 = rfunc(x0, xdata, ydata, data_mask, transform)
            J0 = jac_func(x0, xdata, ydata, data_mask, transform)
        else:  # timeit: record the x0 evaluations (residual, then Jacobian)
            f0, t_f = _timed_call(rfunc, x0, xdata, ydata, data_mask, transform)
            J0, t_j = _timed_call(jac_func, x0, xdata, ydata, data_mask, transform)
            initial_times[:] = [t_f, t_j]

        if f0.ndim != 1:
            raise ValueError(
                f"`fun` must return at most 1-d array_like. f0.shape: {f0.shape}",
            )

        if not np.all(np.isfinite(f0)):
            if not self.enable_stability:
                raise ValueError("Residuals are not finite in the initial point.")
            self.logger.warning("Non-finite residuals detected, attempting to fix")
            f0 = jnp.clip(f0, -1e10, 1e10)  # +-Inf -> +-1e10, NaN stays NaN
            # Same Jacobian repair as _check_and_fix_initial_jacobian (Inf/NaN -> 0)
            g0 = jnp.where(jnp.isfinite(J0), J0, 0.0).T @ f0
            if not (np.all(np.isfinite(f0)) and np.all(np.isfinite(g0))):
                raise ValueError("Residuals are not finite after stabilization")
            if not np.any(np.asarray(g0) != 0):
                # Clipping can also hide an overflowed start: every Jacobian row
                # is zeroed, so gtol would "converge" at x0 with success=True.
                raise ValueError(
                    "Residuals are not finite in the initial point (clipping "
                    "them leaves a zero gradient, so no step can be taken)."
                )
        return f0, J0

    def _check_and_fix_initial_jacobian(
        self,
        J0: jnp.ndarray,
        m: int,
        n: int,
        f0: jnp.ndarray | None = None,
    ) -> jnp.ndarray:
        """Check and fix initial Jacobian if stability is enabled.

        Parameters
        ----------
        J0 : jnp.ndarray
            Initial Jacobian
        m : int
            Number of residuals
        n : int
            Number of parameters
        f0 : jnp.ndarray, optional
            Initial residuals; with them a repaired Jacobian whose gradient
            vanishes is rejected (as for repaired residuals).

        Returns
        -------
        J0 : jnp.ndarray
            Validated/fixed Jacobian

        Raises
        ------
        ValueError
            If Jacobian has wrong shape
        """
        # Check and fix Jacobian if stability is enabled
        if self.enable_stability and J0 is not None:
            _, issues = self.stability_guard.check_and_fix_jacobian(J0)
            if issues:
                # Only warn if there's an actual problem, not just SVD skipped for performance
                has_problem = (
                    issues.get("has_nan")
                    or issues.get("has_inf")
                    or issues.get("is_ill_conditioned")
                    or issues.get("regularized")
                    or issues.get("svd_failed")
                )
                if has_problem:
                    self.logger.warning(
                        "Jacobian issues detected",
                        issues=issues,
                    )
                elif issues.get("svd_skipped"):
                    self.logger.debug(
                        "SVD skipped for large Jacobian (expected for datasets > 10M points)",
                        issues=issues,
                    )
                # Keep the true Jacobian: the guard's diagonal "regularization"
                # perturbs data-row entries (not a Tikhonov term) and would leak
                # into result.jac / optimality checks. Only non-finite entries
                # are replaced, as the guard does.
                if issues.get("has_nan") or issues.get("has_inf"):
                    J0 = jnp.where(jnp.isfinite(J0), J0, 0.0)
                    if f0 is not None and not np.any(np.asarray(J0.T @ f0) != 0):
                        # Zeroing hides every informative column: gtol would
                        # "converge" at x0 with success=True.
                        raise ValueError(
                            "The initial Jacobian is not finite (repairing it "
                            "leaves a zero gradient, so no step can be taken)."
                        )

        if J0 is not None and J0.shape != (m, n):
            raise ValueError(
                f"The return value of `jac` has wrong shape: expected {(m, n)}, "
                f"actual {J0.shape}.",
            )

        return J0

    def _compute_initial_cost(
        self,
        f0: jnp.ndarray,
        loss: str | Callable,
        loss_function: Callable | None,
        f_scale: float,
        data_mask: jnp.ndarray,
    ) -> float:
        """Compute initial cost from residuals and loss function.

        Parameters
        ----------
        f0 : jnp.ndarray
            Initial residuals
        loss : str | Callable
            Loss function name or callable
        loss_function : Callable | None
            Loss function implementation
        f_scale : float
            Loss function scale parameter
        data_mask : jnp.ndarray
            Data mask

        Returns
        -------
        initial_cost : float
            Initial cost value

        Raises
        ------
        ValueError
            If callable loss returns wrong shape
        """
        m = f0.size
        self.logger.debug("Computing initial cost", loss_type=loss, f_scale=f_scale)

        if callable(loss):
            if loss_function is None:
                raise ValueError("loss_function must be provided when loss is callable")
            rho = loss_function(f0, f_scale, data_mask=data_mask)
            if rho.shape != (3, m):
                raise ValueError("The return value of `loss` callable has wrong shape.")
            initial_cost_jnp = self.trf.calculate_cost(rho, data_mask)
        elif loss_function is not None:
            initial_cost_jnp = loss_function(
                f0,
                f_scale,
                data_mask=data_mask,
                cost_only=True,
            )
        else:
            initial_cost_jnp = self.trf.default_loss_func(f0)

        initial_cost = float(initial_cost_jnp)
        # Only a custom loss: an overflowed 0.5*sum(f**2) of a finite start is
        # still a valid start for the built-in losses.
        if callable(loss) and not np.isfinite(initial_cost):
            raise ValueError("The initial cost is not finite.")
        return initial_cost

    def _check_memory_and_adjust_solver(
        self,
        m: int,
        n: int,
        method: str,
        tr_solver: str | None,
        bounded: bool = False,
    ) -> str | None:
        """Check memory requirements and adjust solver if needed.

        Parameters
        ----------
        m : int
            Number of residuals
        n : int
            Number of parameters
        method : str
            Optimization method
        tr_solver : str | None
            Current trust region solver
        bounded : bool
            Whether finite bounds are active (the bounded SVD layout holds
            more memory).

        Returns
        -------
        tr_solver : str | None
            Adjusted trust region solver (or original if no adjustment needed)
        """
        if self.enable_stability:
            memory_required = self.memory_manager.predict_memory_requirement(
                m,
                n,
                method,
                bounded=bounded,
            )
            is_available, msg = self.memory_manager.check_memory_availability(
                memory_required,
            )
            if not is_available:
                self.logger.warning("Memory constraint detected", details=msg)
                # Switch to memory-efficient solver
                tr_solver = "lsmr"

        return tr_solver

    def _create_stable_wrappers(
        self,
        rfunc: Callable,
        jac_func: Callable,
    ) -> tuple[Callable, Callable]:
        """Create stability wrapper functions for residuals and Jacobian.

        NOTE: Stability checks are only performed at initialization, not per-iteration.
        Per-iteration Jacobian modification was found to cause optimization divergence
        due to accumulated numerical perturbations and expensive SVD computations.

        Trial residuals are NOT repaired: clipping an infinite residual to a
        finite value made an out-of-domain trial look like an improvement, so the
        solver accepted a point whose original objective is infinite. The solver
        rejects a non-finite trial and shrinks the trust region instead.

        Parameters
        ----------
        rfunc : Callable
            Original residual function
        jac_func : Callable
            Original Jacobian function

        Returns
        -------
        rfunc : Callable
            Residual function (unchanged)
        jac_func : Callable
            Jacobian function (unchanged)
        """
        return rfunc, jac_func

    def _run_trf_optimization(
        self,
        rfunc: Callable,
        jac_func: Callable,
        xdata: jnp.ndarray | None,
        ydata: jnp.ndarray | None,
        data_mask: jnp.ndarray,
        transform: jnp.ndarray | None,
        x0: np.ndarray,
        f0: jnp.ndarray,
        J0: jnp.ndarray,
        lb: np.ndarray,
        ub: np.ndarray,
        ftol: float,
        xtol: float,
        gtol: float,
        max_nfev: float | None,
        f_scale: float,
        x_scale: np.ndarray,
        loss_function: Callable | None,
        tr_options: dict,
        verbose: int,
        timeit: bool,
        tr_solver: str | None,
        method: str,
        loss: str,
        n: int,
        m: int,
        initial_cost: float,
        timeout_kwargs: dict,
        callback: Callable | None,
    ):
        """Run TRF optimization with diagnostics and logging.

        Returns
        -------
        result : OptimizeResult
            Optimization result
        """
        with self.logger.timer("optimization"):
            self.logger.debug("Calling TRF optimizer", initial_cost=initial_cost)

            # Initialize diagnostics if enabled
            if self.enable_diagnostics:
                self.diagnostics.start_optimization(
                    n_params=n,
                    n_data=m,
                    method=method,
                    loss=loss,
                )

            result = self.trf.trf(
                rfunc,
                xdata,
                ydata,
                jac_func,
                data_mask,
                transform,
                x0,
                f0,
                J0,
                lb,
                ub,
                ftol,
                xtol,
                gtol,
                max_nfev,
                f_scale,
                x_scale,
                loss_function,
                tr_options.copy(),
                verbose,
                timeit,
                solver=tr_solver or "exact",
                diagnostics=self.diagnostics if self.enable_diagnostics else None,
                callback=callback,
                # Built-in losses are NaN-safe jitted kernels; a callable is not.
                fuse_scalars=isinstance(loss, str),
                **timeout_kwargs,
            )

        return result

    def _process_optimization_result(self, result, initial_cost: float, verbose: int):
        """Process optimization result and log convergence.

        Parameters
        ----------
        result : OptimizeResult
            Optimization result
        initial_cost : float
            Initial cost value
        verbose : int
            Verbosity level

        Returns
        -------
        result : OptimizeResult
            Processed result with message and success flag
        """
        result.message = TERMINATION_MESSAGES[result.status]
        # -2 = user callback stop: best-so-far result is usable, curve_fit must not raise
        result.success = result.status > 0 or result.status == -2

        # Log convergence
        self.logger.convergence(
            reason=result.message,
            iterations=getattr(result, "nit", None),
            final_cost=result.cost,
            time_elapsed=self.logger.timers.get("optimization", 0),
            final_gradient_norm=getattr(result, "optimality", None),
        )

        if verbose >= 1:
            # stdout, as scipy: a logger call is invisible at the default level
            print(result.message)
            print(
                f"Function evaluations {result.nfev}, initial cost {initial_cost:.4e}, final cost "
                f"{result.cost:.4e}, first-order optimality {result.optimality:.2e}.",
            )

        return result

    def least_squares(
        self,
        fun: Callable,
        x0: ArrayLike,
        jac: Callable | None = None,
        bounds: BoundsTuple | tuple[float, float] = (-np.inf, np.inf),
        method: Literal["trf", "lm"] = "trf",
        ftol: float = DEFAULT_FTOL,
        xtol: float = DEFAULT_XTOL,
        gtol: float = DEFAULT_GTOL,
        x_scale: Literal["jac"] | ArrayLike | float = 1.0,
        loss: str = "linear",
        f_scale: float = 1.0,
        diff_step: ArrayLike | None = None,
        tr_solver: Literal["exact", "lsmr"] | None = None,
        tr_options: dict[str, Any] | None = None,
        jac_sparsity: ArrayLike | None = None,
        max_nfev: float | None = None,
        verbose: int = 0,
        jacobian_mode: Literal["auto", "fwd", "rev"] | None = None,
        xdata: ArrayLike | None = None,
        ydata: ArrayLike | None = None,
        data_mask: ArrayLike | None = None,
        transform: ArrayLike | None = None,
        timeit: bool = False,
        callback: CallbackFunction | None = None,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
        prepared_bounds: tuple[np.ndarray, np.ndarray] | None = None,
        **timeout_kwargs: Any,
    ) -> dict[str, Any]:
        """Solve nonlinear least squares problem using JAX-accelerated algorithms.

        This method orchestrates the optimization process by calling focused
        helper methods for each major step: validation, function setup,
        initial evaluation, stability checks, and optimization execution.

        Parameters
        ----------
        fun : callable
            Residual function. Must use jax.numpy operations.
        x0 : array_like
            Initial parameter guess.
        jac : callable or None, optional
            Jacobian function. If None, uses JAX autodiff.

        bounds : 2-tuple, optional
            Parameter bounds as (lower, upper).
        method : {'trf', 'lm'}, optional
            Optimization algorithm. ``'lm'`` is an alias for the unbounded
            trust-region solver and, as in scipy, requires ``loss='linear'``,
            no bounds, positive tolerances and at least as many residuals as
            parameters.
        ftol, xtol, gtol : float, optional
            Convergence tolerances for function, parameters, and gradient.
            When ``gtol`` is met on the same iteration as ``ftol``/``xtol``,
            ``status`` is 1 (as in scipy).
        tr_solver : {None, 'exact', 'lsmr'}, optional
            Trust-region subproblem solver. ``'exact'`` (default) uses an SVD.
            ``'lsmr'`` is a matrix-free *conjugate-gradient* solver, not
            scipy's LSMR, so it can take different steps than scipy's.
            ``'sparse'`` is not implemented: it warns and runs the ``'exact'``
            solver, or ``'lsmr'`` if the memory check (``enable_stability``)
            rejects the dense one.
        tr_options : dict, optional
            Accepted for scipy compatibility but not used by either solver
            (scipy also ignores it for ``'exact'``); a non-empty value with
            ``tr_solver='lsmr'`` emits a ``UserWarning``.
        diff_step : array_like, optional
            Accepted for scipy compatibility; ignored with a warning, because NLSQ
            always uses exact JAX-autodiff Jacobians, never finite differences.
        jac_sparsity : array_like, optional
            Accepted for scipy compatibility; ignored with a warning, because NLSQ
            detects Jacobian sparsity itself rather than taking a pattern.
        x_scale : str or array_like, optional
            Parameter scaling ('jac' for automatic).
        loss : str or callable, optional
            Robust loss function ('linear', 'huber', 'soft_l1', etc.).
        f_scale : float, optional
            Scale parameter for robust loss functions.
        max_nfev : int, optional
            Maximum function evaluations.
        verbose : int, optional
            Verbosity level: 0 silent (default), 1 prints the termination
            report to stdout, 2 additionally prints one row per iteration.
        jacobian_mode : {'auto', 'fwd', 'rev'}, optional
            Jacobian automatic differentiation mode. If None, uses configuration
            from environment variable, config file, or auto-default. Default is None.

            - 'auto': Automatically select based on problem dimensions
            - 'fwd': Force forward-mode AD (jacfwd)
            - 'rev': Force reverse-mode AD (jacrev)
        xdata, ydata : array_like, optional
            Data for curve fitting applications.
        data_mask : array_like, optional
            Boolean mask for data exclusion.
        transform : array_like, optional
            Residual weighting for ``xdata``/``ydata`` fits, with ``m`` the number
            of observations: weights of shape ``(m,)`` (or ``(1,)``) multiplying
            the residuals, or the lower-triangular Cholesky factor ``(m, m)`` of
            their covariance. With ``data_mask``, a covariance factor is
            restricted to the kept observations.
        timeit : bool, optional
            Record the execution time of each residual and Jacobian evaluation,
            including those at ``x0``, in ``result.all_times`` (``ftimes`` and
            ``jtimes``; unbounded fits only, bounded fits return ``{}``).
            Adds a device sync per evaluation.
        callback : callable or None, optional
            Callback function called after each optimization iteration with signature
            ``callback(iteration, cost, params, info)``. Useful for monitoring
            optimization progress, logging, or implementing custom stopping criteria.
            ``info["gradient_norm"]`` and ``info["gradient"]`` describe the
            post-step state. Raising ``StopOptimization`` or ``StopIteration``,
            or returning ``True``, stops the fit with ``status=-2``; unlike
            scipy, that status reports ``success=True`` (best-so-far result,
            so ``curve_fit`` does not raise). Any other exception is reported
            as a ``RuntimeWarning`` and the fit continues.
            If None (default), no callback is invoked.
        args : tuple, optional
            Extra positional arguments for ``fun`` and ``jac``, passed on
            unchanged (their precision is not converted). Used only when ``xdata``
            and ``ydata`` are not both given; with data they are ignored with an
            ``OptimizeWarning``.
        kwargs : dict, optional
            Extra keyword arguments for ``fun`` and ``jac``, with the same rules
            as ``args``.
        prepared_bounds : tuple[np.ndarray, np.ndarray] or None, optional
            Pre-prepared bounds as (lb, ub). If provided, skips prepare_bounds call.
            This optimization avoids redundant bounds preparation when caller has
            already called prepare_bounds. Default is None.
        **timeout_kwargs
            Unrecognised keyword arguments (including ``seed``) are ignored with an
            ``OptimizeWarning``; ``options`` raises ``TypeError``.

        Returns
        -------
        result : OptimizeResult
            Optimization result with solution, convergence info, and statistics.

        Raises
        ------
        TypeError
            If ``options`` is passed as a keyword argument, or (via
            ``_ImproperInputError``) if ``method='lm'`` and there are fewer
            residuals than parameters.
        ValueError
            If ``data_mask`` is not one-dimensional, has a length different
            from ``ydata``, excludes every observation, or its shape differs
            from the number of residuals; if ``jacobian_mode`` is not
            ``'auto'``, ``'fwd'`` or ``'rev'``; or if the inputs fail
            validation (``loss``, ``method``, ``jac``, ``verbose``,
            ``bounds``, ``x0``, ``x_scale``, tolerances, ``tr_solver``,
            ``f_scale``, ``max_nfev``); or if ``transform`` is complex or its
            shape does not match the observations.
        _ImproperInputError
            If ``method='lm'`` and the number of unmasked residuals is smaller
            than the number of parameters. Subclass of both ``TypeError`` and
            ``ValueError``.
        """
        require_x64()
        # read each input once, here: a later conversion would run its __array__ again
        x0, bounds, prepared_bounds, x_scale, f_scale = map(
            read_host, (x0, bounds, prepared_bounds, x_scale, f_scale)
        )
        xdata, ydata, data_mask, transform = map(
            read_host, (xdata, ydata, data_mask, transform)
        )
        # Step 1: Initialize parameters and validate options
        if kwargs is None:
            kwargs = {}
        if tr_options is None:
            tr_options = {}
        elif tr_options and tr_solver in ("lsmr", "cg"):
            warn(
                "tr_options are not used: NLSQ's tr_solver='lsmr' is a "
                "conjugate-gradient trust-region solver, not scipy's LSMR, and "
                "takes no options (tr_solver='exact' ignores them as in scipy).",
                UserWarning,
                stacklevel=2,
            )
        if "options" in timeout_kwargs:
            raise TypeError("'options' is not a supported keyword argument")
        if timeout_kwargs:
            # Nothing downstream reads these: warn rather than swallow them.
            # (Warning, not TypeError: several internal callers still forward
            # extras through this layer.)
            from nlsq.result import OptimizeWarning

            hint = (
                " Note: there is no `seed` argument; multi-start sampling is "
                "deterministic and CMA-ES is seeded via "
                "cmaes_config=CMAESConfig(seed=...)."
                if "seed" in timeout_kwargs
                else ""
            )
            warn(
                f"Ignoring unknown keyword argument(s): {sorted(timeout_kwargs)}."
                + hint,
                OptimizeWarning,
                stacklevel=4,
            )

        # only a direct residual function takes args/kwargs (see _setup_functions)
        if xdata is not None and ydata is not None:
            warn_ignored_call_args(args, kwargs)

        # NLSQ always computes exact Jacobians via JAX autodiff, so it has no
        # finite-difference path (diff_step) or sparsity-pattern-guided
        # differencing (jac_sparsity) to honor. Warn instead of silently
        # ignoring an explicit caller value.
        if diff_step is not None:
            warn(
                "diff_step is ignored: NLSQ always uses exact JAX-autodiff "
                "Jacobians, never finite differences.",
                stacklevel=2,
            )
        if jac_sparsity is not None:
            warn(
                "jac_sparsity is ignored: NLSQ always solves with a dense Jacobian.",
                stacklevel=2,
            )

        # array_like data: a list cannot be subtracted from a traced prediction,
        # and a list predictor would skip the masked-coordinate substitution.
        # Tuples and lists of arrays are model-specific containers; keep them.
        if isinstance(ydata, (list, tuple)):
            ydata = np.asarray(ydata)
        if isinstance(xdata, (list, tuple)) and all(np.isscalar(v) for v in xdata):
            xdata = np.asarray(xdata)
        # float16/float32 data would make the model and residuals run in float32
        xdata, ydata = to_float64(xdata), to_float64(ydata)

        if data_mask is None and ydata is not None:
            data_mask = jnp.ones(len(ydata), dtype=bool)
        elif data_mask is not None:
            data_mask = jnp.asarray(data_mask, dtype=bool)
            if data_mask.ndim != 1:
                raise ValueError("Data mask must be one-dimensional.")
            # Validate against the observations, not the broadcast residuals: a
            # longer mask would otherwise turn one observation into several.
            if ydata is not None and data_mask.shape[0] != len(ydata):
                raise ValueError(
                    f"`data_mask` has {data_mask.shape[0]} entries but there are "
                    f"{len(ydata)} observations."
                )
            if data_mask.shape[0] > 0 and not bool(jnp.any(data_mask)):
                raise ValueError("`data_mask` excludes every observation.")

        max_nfev = validate_max_nfev(max_nfev, allow_fractional=True)

        # SciPy finite-difference selectors: NLSQ always uses autodiff, which
        # is exact, so accept them (as for ``diff_step``) and fall back.
        if isinstance(jac, str) and jac in ("2-point", "3-point", "cs"):
            warn(
                f"jac={jac!r} (finite differences) is not used by NLSQ; the "
                "Jacobian is computed with JAX automatic differentiation.",
                UserWarning,
                stacklevel=2,
            )
            jac = None

        # Step 2: Validate inputs (pass prepared_bounds if available)
        x0, lb, ub, ftol, xtol, gtol, x_scale = self._validate_least_squares_inputs(
            x0,
            bounds,
            method,
            jac,
            loss,
            verbose,
            max_nfev,
            ftol,
            xtol,
            gtol,
            x_scale,
            prepared_bounds=prepared_bounds,
            tr_solver=tr_solver,
            f_scale=f_scale,
        )

        self.n = len(x0)
        n = x0.size

        # Step 2.5: Determine Jacobian mode with configuration precedence
        # Precedence: function parameter > env var > config file > auto-default
        if jacobian_mode is not None:
            # Function parameter has highest priority
            jacobian_mode_config = jacobian_mode
            jacobian_mode_source = "function parameter"
        else:
            # Get from environment/config/default
            from nlsq.config import get_jacobian_mode

            jacobian_mode_config, jacobian_mode_source = get_jacobian_mode()
        if jacobian_mode_config not in ("auto", "fwd", "rev"):
            raise ValueError(
                f"Invalid jacobian_mode: {jacobian_mode_config}. "
                "Must be 'auto', 'fwd', or 'rev'"
            )

        # Step 3: Log optimization setup
        self.logger.info(
            "Starting least squares optimization",
            method=method,
            n_params=self.n,
            loss=loss,
            ftol=ftol,
            xtol=xtol,
            gtol=gtol,
        )

        # Step 4: Setup residual and Jacobian functions
        # Use ydata length as proxy for n_residuals to avoid redundant forward pass.
        # This is correct because for standard NLSQ, n_residuals == len(ydata).
        # The actual m is verified after initial evaluation at Step 5.
        if jac is not None:
            # Analytical Jacobian supplied - AD mode selection isn't used.
            jacobian_mode_selected = "fwd"
            jacobian_rationale = "analytical Jacobian supplied; AD mode not used"
            self.logger.debug(
                f"Jacobian mode: '{jacobian_mode_selected}'. Rationale: {jacobian_rationale}",
            )
        elif xdata is not None and ydata is not None:
            m_estimate = (
                len(ydata) if hasattr(ydata, "__len__") else np.asarray(ydata).size
            )

            # Select Jacobian mode based on problem dimensions
            jacobian_mode_selected, jacobian_rationale = jacobian_mode_selector(
                n,
                m_estimate,
                mode=jacobian_mode_config,
            )

            # Log Jacobian mode selection in debug mode
            self.logger.debug(
                f"Jacobian mode: '{jacobian_mode_selected}' (from {jacobian_mode_source}). Rationale: {jacobian_rationale}",
            )
        elif jacobian_mode_config in ("fwd", "rev"):
            # Direct least_squares() call (no xdata/ydata) with an explicit
            # mode override - honor it, the dimension heuristic isn't needed
            # since jacobian_mode_selector ignores n/m for a non-'auto' mode.
            jacobian_mode_selected, jacobian_rationale = jacobian_mode_selector(
                n,
                n,
                mode=jacobian_mode_config,
            )
            self.logger.debug(
                f"Jacobian mode: '{jacobian_mode_selected}' (from {jacobian_mode_source}). Rationale: {jacobian_rationale}",
            )
        else:
            # 'auto' mode with no xdata/ydata to estimate residual count from
            # (direct least_squares() call) - can't apply the dimension
            # heuristic, so default to forward mode.
            jacobian_mode_selected = "fwd"
            jacobian_rationale = (
                "auto mode with unknown residual count (no xdata/ydata); "
                "defaulting to fwd"
            )
            self.logger.debug(
                f"Jacobian mode: '{jacobian_mode_selected}'. Rationale: {jacobian_rationale}",
            )

        if transform is not None and xdata is not None and ydata is not None:
            transform = _prepare_transform(transform, data_mask)

        rfunc, jac_func = self._setup_functions(
            fun,
            jac,
            xdata,
            ydata,
            transform,
            x0,
            args,
            kwargs,
            jacobian_mode_selected,
            data_mask,
        )

        # Step 5: Evaluate initial residuals and Jacobian
        initial_times: list[float] | None = [] if timeit else None
        with x64_restored():  # runs the user model
            f0, J0 = self._evaluate_initial_residuals_and_jacobian(
                rfunc,
                jac_func,
                x0,
                xdata,
                ydata,
                data_mask,
                transform,
                initial_times=initial_times,
            )

        m = f0.size

        if method == "lm":
            # f0 is padded to flength; count only the real (unmasked) points.
            m_eff = m if data_mask is None else int(jnp.sum(data_mask))
            if m_eff < n:
                # TypeError (leastsq / curve_fit) and ValueError (scipy's
                # least_squares) are both caught by their respective callers.
                raise _ImproperInputError(
                    f"Improper input: func input vector length N={n} must not "
                    f"exceed func output vector length M={m_eff}"
                )

        # Step 6: Check and fix initial Jacobian
        J0 = self._check_and_fix_initial_jacobian(J0, m, n, f0)

        if data_mask is not None and data_mask.shape != (m,):
            raise ValueError(
                f"`data_mask` has shape {data_mask.shape} but there are {m} residuals."
            )

        # Step 7: Setup data mask and loss function
        if data_mask is None:
            data_mask = jnp.ones(m)

        loss_function = self.ls.get_loss_function(loss)

        # Step 8: Compute initial cost
        initial_cost = self._compute_initial_cost(
            f0,
            loss,
            loss_function,
            f_scale,
            data_mask,
        )

        # Step 8.5: Diagnose Jacobian sparsity (>50% zeros AND n_residuals >10K).
        # shortcut: there is no sparse trust-region solver, so the result is only
        # reported and every fit uses the dense solvers; dispatch on it once one exists.
        sparsity_ratio = 0.0
        is_sparse_problem = False

        # Skip sparsity detection when tr_solver is explicitly set (the caller
        # already knows what solver to use) or for small problems.
        should_detect_sparsity = (
            tr_solver is None
            and m > 10000
            and xdata is not None
            and ydata is not None
            and fun is not None
        )

        if should_detect_sparsity:
            # Import sparsity detection function
            from nlsq.core.sparse_jacobian import detect_sparsity_at_p0

            # Detect sparsity at p0 (uses sampling for efficiency)
            try:
                sparsity_ratio, is_sparse_problem = detect_sparsity_at_p0(
                    func=fun,
                    p0=x0,
                    xdata=xdata,
                    n_residuals=m,
                    threshold=0.01,
                    sample_size=min(100, m),
                )
                self.logger.debug(
                    f"Jacobian sparsity={sparsity_ratio:.1%}, n_residuals={m}, "
                    f"n_params={n}; using the dense solver",
                )
            except Exception as e:
                self.logger.warning(
                    f"Sparsity detection failed: {e}. Using dense solver.",
                )

        if tr_solver is None:
            tr_solver = "exact"

        # Step 9: Check memory and adjust solver if needed
        sparse_requested = tr_solver == "sparse"
        tr_solver = self._check_memory_and_adjust_solver(
            m,
            n,
            method,
            tr_solver,
            bounded=bool(np.any(np.isfinite(lb)) or np.any(np.isfinite(ub))),
        )
        if sparse_requested:  # warn only now: the memory check picks the fallback
            fallback = (
                "conjugate-gradient solver (tr_solver='lsmr') because the memory "
                "check rejected the dense one"
                if tr_solver == "lsmr"
                else "dense exact (SVD) solver"
            )
            warn(
                f"tr_solver='sparse' is not implemented; using the {fallback}.",
                UserWarning,
                stacklevel=2,
            )
        # Step 10: Create stable wrappers for residual and Jacobian functions
        rfunc, jac_func = self._create_stable_wrappers(rfunc, jac_func)

        # Step 11: Run TRF optimization
        with x64_restored():  # runs the user model
            result = self._run_trf_optimization(
                rfunc,
                jac_func,
                xdata,
                ydata,
                data_mask,
                transform,
                x0,
                f0,
                J0,
                lb,
                ub,
                ftol,
                xtol,
                gtol,
                max_nfev,
                f_scale,
                x_scale,
                loss_function,
                tr_options,
                verbose,
                timeit,
                tr_solver,
                method,
                loss,
                n,
                m,
                initial_cost,
                # x0 evaluation times join the timeit profile (consumed by trf())
                {**timeout_kwargs, "initial_times": tuple(initial_times)}
                if initial_times
                else timeout_kwargs,
                callback,
            )

        # Step 12: Process optimization result
        result = self._process_optimization_result(result, initial_cost, verbose)

        # Step 13: Add sparsity diagnostics to result (Task 6.5)
        # "solver" names the linear algebra that ran: always dense (see Step 8.5)
        result.sparsity_detected = {
            "detected": is_sparse_problem,
            "ratio": float(sparsity_ratio),
            "solver": "dense",
            "n_residuals": m,
            "n_params": n,
        }

        # Log sparsity info in debug mode
        self.logger.debug(
            f"Sparsity diagnostics: detected={is_sparse_problem}, "
            f"ratio={sparsity_ratio:.1%}, solver=dense",
        )

        return result

    def _bind_traced_wrappers(
        self, fun: Callable, xdata: Any, ydata: Any, x0: np.ndarray, mode: str
    ) -> bool:
        """Bind autodiff wrappers built from `fun`'s traced jaxpr, cached.

        Returns False when `fun` is not cacheable (see `_trace_model`); the
        caller then builds wrappers from `fun` as before.
        """
        traced = _trace_model(fun, xdata, ydata, x0, mode)
        if traced is None:
            return False
        key, private, in_keys = traced
        # Serialise bind: it reads back self.func_*/jac_* that a concurrent
        # bind on the same instance could overwrite, which would cache one
        # model's (or one width's) wrappers under another model's key.
        with _bind_lock:
            if key != self._wrapper_key:
                with _wrapper_cache_lock:
                    bundle = _wrapper_cache.get(key)
                    if bundle is not None:
                        _wrapper_cache.move_to_end(key)
                if bundle is None:
                    # Build from locals only: threads sharing this instance write
                    # self.n and self.func_* outside _bind_lock, and a read-back
                    # would cache one width's Jacobian under another model's key.
                    n = int(np.size(x0))
                    funcs = self.update_function(_model_from_jaxpr(private, in_keys))
                    adjs = (self.adjn, self.adj1d, self.adj2d)
                    bundle = (
                        *funcs,
                        *(
                            ad.create_ad_jacobian(f, n, mode=mode)
                            for ad, f in zip(adjs, funcs, strict=True)
                        ),
                    )
                    with _wrapper_cache_lock:
                        _wrapper_cache[key] = bundle
                        while len(_wrapper_cache) > _WRAPPER_CACHE_SIZE:
                            _wrapper_cache.popitem(last=False)
                (
                    self.func_none,
                    self.func_1d,
                    self.func_2d,
                    self.jac_none,
                    self.jac_1d,
                    self.jac_2d,
                ) = bundle
                self._wrapper_key = key
        self.f = fun
        self.jac = None
        return True

    def autdiff_jac(self, jac: None, mode: str = "fwd") -> None:
        """We do this for all three sigma transformed functions such
        that if sigma is changed from none to 1D to covariance sigma then no
        retracing is needed.

        Parameters
        ----------
        jac : None
            Passed in to maintain compatibility with the user defined Jacobian
            function.
        mode : str, optional
            Jacobian mode ('fwd' or 'rev'), by default 'fwd'
        """
        self.jac_none = self.adjn.create_ad_jacobian(self.func_none, self.n, mode=mode)
        self.jac_1d = self.adj1d.create_ad_jacobian(self.func_1d, self.n, mode=mode)
        self.jac_2d = self.adj2d.create_ad_jacobian(self.func_2d, self.n, mode=mode)
        # jac is
        self.jac = jac

    def update_function(self, func: Callable) -> tuple[Callable, Callable, Callable]:
        """Wraps the given fit function to be a residual function using the
        data. The wrapped function is in a JAX JIT compatible format which
        is purely functional. This requires that both the data mask and the
        uncertainty transform are passed to the function. Even for the case
        where the data mask is all True and the uncertainty transform is None
        we still need to pass these arguments to the function due JAX's
        functional nature.

        Parameters
        ----------
        func : Callable
            The fit function to wrap.

        Returns
        -------
        tuple of Callable
            The (no-transform, 1-D, 2-D) residual wrappers, also stored on self.
        """

        # Note: Uses @jit (not cached_jit) because this closure captures 'func'
        # which changes each call, so caching based on source wouldn't work
        @jit
        def masked_residual_func(
            args: jnp.ndarray,
            xdata: jnp.ndarray,
            ydata: jnp.ndarray,
            data_mask: jnp.ndarray,
        ) -> jnp.ndarray:
            """Compute the residual of the function evaluated at `args` with
            respect to the data.

            This function computes the residual of the user fit function
            evaluated at `args` with respect to the data `(xdata, ydata)`,
            masked by `data_mask`. The residual is defined as the difference
            between the function evaluation and the data. The masked residual
            is obtained by setting the residual to 0 wherever the corresponding
            element of `data_mask` is 0.

            Parameters
            ----------
            args : jnp.ndarray
                The parameters of the function.
            xdata : jnp.ndarray
                The independent variable data.
            ydata : jnp.ndarray
                The dependent variable data.
            data_mask : jnp.ndarray
                The mask for the data.

            Returns
            -------
            jnp.ndarray
                The masked residual of the function evaluated at `args` with respect to the data.
            """
            # JAX 0.8.0+ handles tuple unpacking efficiently without TracerArrayConversionError
            # This replaces the previous 100-line if-elif chain (Optimization #2)
            # See: OPTIMIZATION_QUICK_REFERENCE.md for performance analysis
            func_eval = (
                model_output(func(_safe_coords(xdata, data_mask), *args)) - ydata
            )
            return jnp.where(data_mask, func_eval, 0)

        # need to define a separate function for each of the different
        # sigma/covariance cases as the uncertainty transform is different
        # for each case. In future could remove the no transfore bit by setting
        # the uncertainty transform to all ones in the case where there is no
        # uncertainty transform.

        @jit
        def func_no_transform(
            args: jnp.ndarray,
            xdata: jnp.ndarray,
            ydata: jnp.ndarray,
            data_mask: jnp.ndarray,
            atransform: jnp.ndarray,
        ) -> jnp.ndarray:
            """The residual function when there is no uncertainty transform.
            The atranform argument is not used in this case, but is included
            for consistency with the other cases."""
            return masked_residual_func(args, xdata, ydata, data_mask)

        @jit
        def func_1d_transform(
            args: jnp.ndarray,
            xdata: jnp.ndarray,
            ydata: jnp.ndarray,
            data_mask: jnp.ndarray,
            atransform: jnp.ndarray,
        ) -> jnp.ndarray:
            """The residual function when there is a 1D uncertainty transform,
            that is when only the diagonal elements of the inverse covariance
            matrix are used."""
            # OPT-11: Inlined masked_residual_func for XLA fusion optimization
            # XLA can better fuse operations when they're in the same JIT scope
            func_eval = (
                model_output(func(_safe_coords(xdata, data_mask), *args)) - ydata
            )
            # Zero the weight of excluded rows too: reverse-mode AD otherwise
            # propagates 0 * inf from a masked row with sigma == 0 (weight inf).
            weight = jnp.where(data_mask, atransform, 0)
            return jnp.where(data_mask, weight * func_eval, 0)

        @jit
        def func_2d_transform(
            args: jnp.ndarray,
            xdata: jnp.ndarray,
            ydata: jnp.ndarray,
            data_mask: jnp.ndarray,
            atransform: jnp.ndarray,
        ) -> jnp.ndarray:
            """The residual function when there is a 2D uncertainty transform,
            that is when the full covariance matrix is given."""
            # OPT-11: Inlined masked_residual_func for XLA fusion optimization
            func_eval = (
                model_output(func(_safe_coords(xdata, data_mask), *args)) - ydata
            )
            masked_residual = jnp.where(data_mask, func_eval, 0)
            return jax_solve_triangular(atransform, masked_residual, lower=True)

        self.func_none = func_no_transform
        self.func_1d = func_1d_transform
        self.func_2d = func_2d_transform
        self.f = func
        return func_no_transform, func_1d_transform, func_2d_transform

    def wrap_jac(self, jac: Callable) -> None:
        """Wraps an user defined Jacobian function to allow for data masking
        and uncertainty transforms. The wrapped function is in a JAX JIT
        compatible format which is purely functional. This requires that both
        the data mask and the uncertainty transform are passed to the function.

        Using an analytical Jacobian of the fit function is equivalent to
        the Jacobian of the residual function.

        Also note that the analytical Jacobian doesn't require the independent
        ydata, but we still need to pass it to the function to maintain
        compatibility with autdiff version which does require the ydata.

        Parameters
        ----------
        jac : Callable
            The Jacobian function to wrap.

        Raises
        ------
        ValueError
            Raised by the wrapped Jacobian when it is traced or called, if
            ``jac`` returns a 2-D array whose shape is neither
            ``(n_params, m)`` nor ``(m, n_params)``, or a 1-D array for a
            one-parameter model whose length differs from the number of
            observations.

        Notes
        -----
        Returns nothing: stores the wrapped functions on ``self`` as ``jac_none``,
        ``jac_1d`` and ``jac_2d`` (one per ``sigma`` transform) and the user's
        ``jac`` as ``self.jac``. Each wrapped function returns the masked
        Jacobian evaluated at ``args``.
        """

        # Note: Uses @jit (not cached_jit) because these closures capture 'jac'
        # which changes each call, so caching based on source wouldn't work
        @jit
        def jac_func(coords: jnp.ndarray, args: jnp.ndarray) -> jnp.ndarray:
            # Create individual arguments from the array for JAX compatibility
            # This avoids the TracerArrayConversionError with dynamic unpacking
            if args.size == 1:
                jac_fwd = jac(coords, args[0])
            elif args.size == 2:
                jac_fwd = jac(coords, args[0], args[1])
            elif args.size == 3:
                jac_fwd = jac(coords, args[0], args[1], args[2])
            elif args.size == 4:
                jac_fwd = jac(coords, args[0], args[1], args[2], args[3])
            elif args.size == 5:
                jac_fwd = jac(coords, args[0], args[1], args[2], args[3], args[4])
            elif args.size == 6:
                jac_fwd = jac(
                    coords,
                    args[0],
                    args[1],
                    args[2],
                    args[3],
                    args[4],
                    args[5],
                )
            else:
                # For more parameters, use a more generic approach
                args_list = [args[i] for i in range(args.size)]
                jac_fwd = jac(coords, *args_list)
            return model_output(jnp.array(jac_fwd))

        @jit
        def masked_jac(
            coords: jnp.ndarray,
            args: jnp.ndarray,
            data_mask: jnp.ndarray,
        ) -> jnp.ndarray:
            """Compute the wrapped Jacobian but masks out the padded elements
            with 0s"""
            Jt = jac_func(coords, args)
            # Native convention is (n_params, m). Accept SciPy's (m, n) too when
            # unambiguous (m != n); shapes are static at trace time. For m == n
            # the native (n_params, m) reading is kept.
            if Jt.ndim == 2:
                m_rows, n_par = data_mask.shape[0], args.size
                if Jt.shape == (n_par, m_rows):
                    if n_par == m_rows:
                        # shape is static, so this fires once per trace
                        warn(
                            f"`jac` returned a square ({n_par}, {n_par}) array: "
                            "orientation is ambiguous and is read as NLSQ's "
                            "native (n_params, m). A SciPy-style (m, n_params) "
                            "Jacobian must be transposed, or drop `jac` to use "
                            "automatic differentiation.",
                            UserWarning,
                            stacklevel=2,
                        )
                elif Jt.shape == (m_rows, n_par):
                    Jt = Jt.T
                else:
                    raise ValueError(
                        f"`jac` returned shape {Jt.shape}; expected "
                        f"(n_params, m) = ({n_par}, {m_rows}) or SciPy-style "
                        f"(m, n_params) = ({m_rows}, {n_par})."
                    )
            elif Jt.ndim == 1 and args.size == 1:
                if Jt.shape[0] != data_mask.shape[0]:
                    # a length-one vector would otherwise broadcast to every point
                    raise ValueError(
                        f"`jac` returned shape {Jt.shape}; expected one derivative "
                        f"per observation ({data_mask.shape[0]},)."
                    )
                Jt = Jt[None, :]  # SciPy-style (m,) column of a one-parameter model
            return jnp.where(data_mask, Jt, 0).T

        @jit
        def jac_no_transform(
            args: jnp.ndarray,
            coords: jnp.ndarray,
            ydata: jnp.ndarray,
            data_mask: jnp.ndarray,
            atransform: jnp.ndarray,
        ) -> jnp.ndarray:
            """The wrapped Jacobian function when there is no
            uncertainty transform."""
            return jnp.atleast_2d(masked_jac(coords, args, data_mask))

        @jit
        def jac_1d_transform(
            args: jnp.ndarray,
            coords: jnp.ndarray,
            ydata: jnp.ndarray,
            data_mask: jnp.ndarray,
            atransform: jnp.ndarray,
        ) -> jnp.ndarray:
            """The wrapped Jacobian function when there is a 1D uncertainty
            transform, that is when only the diagonal elements of the inverse
            covariance matrix are used."""
            J = masked_jac(coords, args, data_mask)
            return jnp.atleast_2d(
                jnp.where(
                    data_mask[:, jnp.newaxis],
                    atransform[:, jnp.newaxis] * jnp.asarray(J),
                    0,
                )
            )

        @jit
        def jac_2d_transform(
            args: jnp.ndarray,
            coords: jnp.ndarray,
            ydata: jnp.ndarray,
            data_mask: jnp.ndarray,
            atransform: jnp.ndarray,
        ) -> jnp.ndarray:
            """The wrapped Jacobian function when there is a 2D uncertainty
            transform, that is when the full covariance matrix is given."""

            J = masked_jac(coords, args, data_mask)
            return jnp.atleast_2d(
                jax_solve_triangular(atransform, jnp.asarray(J), lower=True),
            )

        # we need all three versions of the Jacobian function to allow for
        # changing the sigma transform from none to 1D to 2D without having
        # to retrace the function
        self.jac_none = jac_no_transform
        self.jac_1d = jac_1d_transform
        self.jac_2d = jac_2d_transform
        self.jac = jac
