"""Numerical stability management for NLSQ optimization.

This module provides comprehensive numerical stability monitoring and correction
capabilities for the NLSQ package, ensuring robust optimization even with
ill-conditioned problems or extreme parameter values.

Stability Modes
===============

The stability parameter in curve_fit() controls numerical stability behavior:

- ``stability=False`` (default): No stability checks. Maximum performance.
- ``stability='check'``: Check for issues and warn, but don't modify data.
- ``stability='auto'``: As ``'check'``, and also warn when data rescaling or
  ``p0`` normalization would have applied. ``curve_fit`` never modifies
  ``xdata``/``ydata``/``p0`` in this mode (see item 3 below).

In ``curve_fit`` both modes examine the data and ``p0`` only. The Jacobian
check, algorithm selection and ``x_scale`` selection belong to
``CurveFit(enable_stability=True)``.

Key Design Decisions (v0.3.0)
=============================

1. **Initialization-only Jacobian checks**: Stability checks on the Jacobian are
   performed only at optimization initialization, not per-iteration. Per-iteration
   Jacobian modification was found to cause optimization divergence due to
   accumulated numerical perturbations. (commit 8028a03)

2. **SVD skip for large Jacobians**: For Jacobians exceeding max_jacobian_elements_for_svd
   (default 10M elements), SVD computation is skipped to avoid O(min(m,n)^2 * max(m,n))
   overhead. Only O(n) NaN/Inf checking is performed.

3. **rescale_data parameter**: Applications requiring unit preservation can
   set rescale_data=False to preserve physical units. The default (True) rescales
   data to [0, 1] when ill-conditioning is detected. ``curve_fit`` never uses
   this: it forces ``rescale_data=False`` and ``replace_nonfinite=False``
   because the rescale cannot be inverted for an arbitrary model.

Module Constants
================

MAX_JACOBIAN_ELEMENTS_FOR_SVD : int = 10_000_000
    Default maximum Jacobian elements for SVD computation. For Jacobians
    exceeding this threshold, SVD is skipped to avoid excessive computation.

    Performance characteristics:
    - 10M element Jacobian: ~1.5GB RAM, ~5 seconds (GPU)
    - SVD per iteration can exceed total optimization time
    - For large datasets (1M points x 3 params = 3M), SVD is computed
    - For large datasets (10M points x 3 params = 30M), SVD is skipped

CONDITION_THRESHOLD : float = 1e12
    Default of ``NumericalStabilityGuard.condition_threshold`` (an instance
    attribute, not a module constant). Condition numbers above it trigger
    warnings and, in ``check_and_fix_jacobian``, a diagonal shift.

REGULARIZATION_FACTOR : float = 1e-10
    Default of ``NumericalStabilityGuard.regularization_factor`` (instance
    attribute). ``check_and_fix_jacobian`` adds ``factor * max_sv`` to the
    diagonal of the (rectangular) Jacobian itself; this is a diagonal
    perturbation, not a Tikhonov term ``J^T J + lambda I``.

See Also
--------
NumericalStabilityGuard : Main class for stability operations
apply_automatic_fixes : Function to apply stability fixes to data
check_problem_stability : Pre-flight stability check for optimization
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable

import numpy as np

from nlsq.config import JAXConfig

_jax_config = JAXConfig()

import jax
import jax.numpy as jnp
from jax import jit, lax

from nlsq.config import require_x64, to_float64

# Module-level cached constants (avoid repeated np.finfo lookups)
_FLOAT64_INFO = np.finfo(np.float64)
_EPS = _FLOAT64_INFO.eps
_MAX_FLOAT = _FLOAT64_INFO.max
_MIN_FLOAT = _FLOAT64_INFO.tiny


def _storage_eps(x) -> float:
    """Round-off of the precision ``x`` arrived in, never below float64's.

    Arithmetic is float64, but widening float32 input adds no information, so
    rank, clamp and zero-spread tolerances must be taken from it beforehand.
    """
    dtype = getattr(x, "dtype", None)
    if dtype is None or not jnp.issubdtype(dtype, jnp.inexact):
        return float(_EPS)
    return max(float(_EPS), float(jnp.finfo(dtype).eps))


__all__ = [
    "NumericalStabilityGuard",
    "apply_automatic_fixes",
    "check_problem_stability",
    "detect_collinearity",
    "detect_parameter_scale_mismatch",
    "estimate_condition_number",
    "solve_with_cholesky_fallback",
    "stability_guard",
]


def solve_with_cholesky_fallback(
    A: jnp.ndarray,
    b: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Solve linear system Ax = b using Cholesky with eigenvalue fallback.

    This function attempts Cholesky decomposition first (O(n³/3)) and falls back
    to eigenvalue decomposition (O(n³)) only if Cholesky fails. The fallback
    is detected via NaN check, making this function JAX JIT-compatible.

    Parameters
    ----------
    A : jnp.ndarray
        Symmetric matrix (n × n). Should be positive definite for Cholesky to succeed.
    b : jnp.ndarray
        Right-hand side vector (n,).

    Returns
    -------
    x : jnp.ndarray
        Solution vector (n,).
    used_cholesky : jnp.ndarray
        Boolean mask indicating whether Cholesky was used (True) or the
        eigenvalue fallback was needed (False).

    Notes
    -----
    For positive definite matrices (e.g., J^T J + λI with λ > 0), Cholesky is
    cheaper than eigenvalue decomposition. The JAX-compatible
    fallback pattern uses NaN detection instead of Python try/except.

    Non-finite ``A`` or ``b`` give a NaN solution with ``used_cholesky=False``.

    Extreme magnitudes (entries above ``sqrt(finfo.max)``) are handled by
    Jacobi equilibration for the Cholesky attempt and by one uniform scale plus
    a two-band split of ``b`` in the eigenvalue fallback. Each band gets its own
    power-of-two scale so that neither ``V^T b`` nor the eigen-coefficients
    ``(V^T b)/lambda`` overflow; ordinary magnitudes are bit-identical to the
    unscaled computation. Remaining dynamic-range limits:

    1. A result component outside the dtype's range overflows to ``inf`` or
       flushes to zero/subnormal (the answer itself is unrepresentable).
    2. In the fallback, ``A`` entries smaller than ``max|A| * tiny`` flush to
       zero when ``A`` is scaled down (their eigenvalues are below the
       regularization floor ``eps * max|lambda|`` anyway).
    3. Two magnitude bands only: when an amplification-driven scale (large
       ``1/min|lambda|``) is applied to a band, a component of that same band
       smaller than ``scale * tiny`` flushes to zero; components in different
       bands do not interact.
    4. The bands are summed, so an answer that is finite only through
       cancellation between two overflowing bands is not resolved.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> A = jnp.array([[4.0, 2.0], [2.0, 3.0]])  # Positive definite
    >>> b = jnp.array([1.0, 2.0])
    >>> x, used_cholesky = solve_with_cholesky_fallback(A, b)
    >>> bool(used_cholesky)
    True
    """
    require_x64()
    eps_a = _storage_eps(A)
    A = to_float64(A, integers=True)
    b = to_float64(b, integers=True)
    # Entries near the dtype's maximum break both A + A.T (overflow) and LAPACK's
    # Cholesky even when the true factor is finite. Under jit XLA also reassociates
    # 0.5*A + 0.5*A.T into 0.5*(A + A.T), so scaling must come BEFORE symmetrizing.
    # Two scalings, each active only above sqrt(finfo.max) (else exactly x1, so
    # ordinary matrices are bit-identical to the unscaled computation):
    #  * Cholesky attempt: Jacobi equilibration D_i = 1/sqrt(A_ii) when every
    #    diagonal entry is finite and positive, keeping independently scaled
    #    rows/RHS entries from underflowing.
    #  * eigenvalue fallback: one uniform scale s (eigenvectors unchanged), with
    #    the regularization clamp evaluated in the ORIGINAL units.
    finite_input = jnp.all(jnp.isfinite(A)) & jnp.all(jnp.isfinite(b))
    peak = jnp.max(jnp.abs(A))
    extreme = finite_input & (peak > jnp.sqrt(jnp.finfo(A.dtype).max))
    one = jnp.ones((), A.dtype)

    diag = jnp.diagonal(A)
    all_positive = jnp.all(jnp.isfinite(diag) & (diag > 0))
    root = jnp.sqrt(jnp.where(diag > 0, diag, 1.0))  # sqrt first: no overflow
    d_vec = jnp.where(extreme & all_positive, 1.0 / root, one)
    A_c = (A * d_vec[:, None]) * d_vec[None, :]
    A_c = 0.5 * (A_c + A_c.T)  # ensure symmetry

    # Try Cholesky decomposition
    L = jnp.linalg.cholesky(A_c)
    x_chol = jax.scipy.linalg.cho_solve((L, True), b * d_vec) * d_vec

    # Cholesky succeeded only with a finite factor with a positive diagonal AND
    # a finite solution (an infinite factor can yield a finite wrong solution).
    cholesky_valid = (
        jnp.all(jnp.isfinite(L))
        & jnp.all(jnp.diagonal(L) > 0)
        & jnp.all(jnp.isfinite(x_chol))
    )

    # Eigenvalue fallback
    def eigenvalue_solve():
        s = jnp.where(extreme, peak, one)
        A_u = A / s
        A_u = 0.5 * (A_u + A_u.T)
        eigvals, eigvecs = jnp.linalg.eigh(A_u)  # eigenvalues are lambda / s
        # Regularize small/negative eigenvalues with a purely relative tolerance
        # (eps * max|lambda|); 1/s stands in only for an all-zero matrix, where
        # max|lambda| = 0 would make eps 0 and divide by zero (NaN instead of a
        # damped solution). Genuinely negative eigenvalues keep their sign, so an
        # indefinite nonsingular A is still solved exactly at any scale instead of
        # returning a ~1/eps-sized (or wrong) vector.
        lam_max = jnp.max(jnp.abs(eigvals))
        eps = eps_a * jnp.where(lam_max > 0, lam_max, 1.0 / s)
        # Within n*eps*max (rank-style tolerance, as rounding noise of a
        # rank-deficient Gram matrix exceeds a bare eps) the HEAD clamp
        # max(lambda, eps) applies; only larger |lambda| keep their sign.
        tol = A.shape[0] * eps
        eigvals_safe = jnp.where(
            jnp.abs(eigvals) <= tol, jnp.maximum(eigvals, eps), eigvals
        )
        # The solve is linear in b, so b is split into two magnitude bands that
        # are projected separately and summed in original units: components above
        # thr = max/(2 n2) go in one band, the rest in the other, so a small
        # component is never flushed by a scale chosen for a huge one. Each band
        # is scaled by its own power of two c <= 1 chosen (in exponent
        # arithmetic) so that neither V^T b nor the eigen-coefficients
        # (V^T b)/lambda can exceed finfo.max/2:
        #   n2 * max|b_band| * c / min(min|lambda_safe|, 1) <= finfo.max/2.
        # c is undone after V @ y (y alone can exceed the dtype maximum when x
        # does not). b / s is never formed (it would underflow representable
        # components); s divides only after the eigenvalue division. When the
        # bound already holds (ordinary magnitudes) c = 1 and the result is
        # bit-identical to the unscaled formula.
        n2 = 2.0 ** math.ceil(math.log2(max(b.size, 1)))
        finfo = jnp.finfo(A.dtype)
        thr = finfo.max / (2.0 * n2)
        high = jnp.abs(b) > thr
        lam_floor = jnp.minimum(jnp.min(jnp.abs(eigvals_safe)), 1.0)

        def project(b_band):
            peak_b = jnp.max(jnp.abs(b_band))
            # log2 of the largest admissible c; +inf for an all-zero band
            headroom = (
                math.log2(float(finfo.max) / 2.0)
                - math.log2(n2)
                - jnp.log2(peak_b)
                + jnp.log2(lam_floor)
            )
            k = jnp.clip(jnp.floor(headroom), finfo.minexp, 0).astype(jnp.int32)
            scale = jnp.ldexp(one, k)
            y = (eigvecs.T @ (b_band * scale) / eigvals_safe) / s
            return (eigvecs @ y) / scale

        return project(jnp.where(high, 0.0, b)) + project(jnp.where(high, b, 0.0))

    # Use lax.cond for JIT-compatible conditional
    x = lax.cond(cholesky_valid, lambda: x_chol, eigenvalue_solve)

    # Invalid (non-finite) input must not be turned into a plausible solution.
    x = jnp.where(finite_input, x, jnp.nan)
    return x, cholesky_valid & finite_input


def _zero_mad_outliers(deviation: np.ndarray, eps: float) -> np.ndarray:
    """Outlier mask when the MAD is zero (at least half the points equal the median).

    Ties and counts are ordinary data, so only a point far beyond the *other*
    off-median points is flagged: the cutoff is the regular 5-sigma rule
    (5 * 1.4826 * scale) with the scale taken as the median of the other
    nonzero deviations, so a candidate cannot inflate its own cutoff. A lone
    off-median point has no other spread to compare with and is flagged: at
    tiny n, ``[0, 0, 0, -1, 0]`` is indistinguishable from ``[0, 0, 0, 100]``.
    """
    mask = np.zeros(deviation.shape, dtype=bool)
    nz = np.sort(deviation[deviation > 0])
    k = nz.size
    if k == 0 or nz[-1] < eps:
        return mask
    if k == 1:
        return deviation > 0

    # Median of the nonzero deviations with element i left out, for every i
    # (vectorised over sorted positions; m = k - 1 elements remain).
    pos = np.arange(k)
    m = k - 1

    def left_out(j: int) -> np.ndarray:  # j-th smallest of the remaining m
        return np.where(pos > j, nz[j], nz[min(j + 1, k - 1)])

    if m % 2:
        med = left_out(m // 2)
    else:
        med = 0.5 * (left_out(m // 2 - 1) + left_out(m // 2))
    cutoff_per_pos = 5 * 1.4826 * med
    # Each deviation value takes its own cutoff (ties share a value, and
    # removing either of two equal values leaves the same multiset).
    idx = np.searchsorted(nz, deviation, side="left")
    return (deviation > 0) & (deviation > cutoff_per_pos[np.clip(idx, 0, k - 1)])


class NumericalStabilityGuard:
    """Comprehensive numerical stability monitoring and correction.

    This class provides methods to detect and correct numerical issues that
    can arise during optimization, including:
    - NaN/Inf detection and correction
    - Ill-conditioning detection and regularization
    - Overflow/underflow protection
    - Safe mathematical operations

    Attributes
    ----------
    eps : float
        Machine epsilon for float64
    max_float : float
        Maximum representable float64 value
    min_float : float
        Minimum positive float64 value
    condition_threshold : float
        Threshold for detecting ill-conditioned matrices
    regularization_factor : float
        Default regularization factor for ill-conditioned problems
    """

    __slots__ = (
        "_check_gradient_jit",
        "_check_jacobian_fast_jit",
        "_safe_divide_jit",
        "_safe_exp_jit",
        "_safe_log_jit",
        "_safe_norm_jit",
        "_safe_sqrt_jit",
        "condition_threshold",
        "eps",
        "max_exp_arg",
        "max_float",
        "max_jacobian_elements_for_svd",
        "min_exp_arg",
        "min_float",
        "regularization_factor",
    )

    def __init__(self, max_jacobian_elements_for_svd: int = 10_000_000):
        """Initialize stability guard with numerical constants.

        Parameters
        ----------
        max_jacobian_elements_for_svd : int, default 10_000_000
            Maximum number of elements in Jacobian (m × n) for which SVD
            will be computed. For larger Jacobians, SVD is skipped to avoid
            excessive computation time. Default is 10M elements, which
            corresponds to e.g., a (1M × 10) or (100K × 100) matrix.
        """
        # Use cached module-level constants for fast initialization
        self.eps = _EPS
        self.max_float = _MAX_FLOAT
        self.min_float = _MIN_FLOAT
        self.condition_threshold = 1e12
        self.regularization_factor = 1e-10
        self.max_exp_arg = 700  # log(max_float) ≈ 709
        self.min_exp_arg = -700
        self.max_jacobian_elements_for_svd = max_jacobian_elements_for_svd

        # Create JIT-compiled versions of key functions
        self._create_jit_functions()

    def _create_jit_functions(self):
        """Create JIT-compiled versions of numerical operations."""

        @jit
        def _safe_exp_jit(x):
            """JIT-compiled safe exponential."""
            # Limits follow the dtype computed in (float64 through safe_exp).
            x = jnp.asarray(x, dtype=jnp.result_type(x, float))
            limit = min(
                float(self.max_exp_arg), float(np.log(jnp.finfo(x.dtype).max)) - 1
            )
            return jnp.exp(jnp.clip(x, max(float(self.min_exp_arg), -limit), limit))

        @jit
        def _safe_log_jit(x):
            """JIT-compiled safe logarithm."""
            x = jnp.asarray(x, dtype=jnp.result_type(x, float))
            x_safe = jnp.maximum(x, max(self.min_float, float(jnp.finfo(x.dtype).tiny)))
            return jnp.log(x_safe)

        @jit
        def _safe_divide_jit(numerator, denominator):
            """JIT-compiled safe division."""
            # Preserve the denominator's sign (0 counts as positive).
            safe_denom = jnp.where(
                jnp.abs(denominator) < self.eps,
                jnp.where(denominator < 0, -self.eps, self.eps),
                denominator,
            )
            return numerator / safe_denom

        @jit
        def _safe_sqrt_jit(x):
            """JIT-compiled safe square root."""
            x_safe = jnp.maximum(x, 0.0)
            return jnp.sqrt(x_safe)

        self._safe_exp_jit = _safe_exp_jit
        self._safe_log_jit = _safe_log_jit
        self._safe_divide_jit = _safe_divide_jit
        self._safe_sqrt_jit = _safe_sqrt_jit

        # JIT-compiled fast Jacobian check (for large Jacobians - NaN/Inf only)
        @jit
        def _check_jacobian_fast_jit(J):
            """Fast NaN/Inf check for large Jacobians.

            Computes has_nan/has_inf independently *inside* the JIT region so
            the caller needs only one host sync (via the returned arrays)
            instead of separately syncing on jnp.any(isnan)/jnp.any(isinf).
            """
            has_nan = jnp.any(jnp.isnan(J))
            has_inf = jnp.any(jnp.isinf(J))
            J_fixed = jnp.where(jnp.isfinite(J), J, 0.0)
            return J_fixed, has_nan, has_inf

        # JIT-compiled gradient checking
        @jit
        def _check_gradient_jit(gradient, max_grad_norm):
            """JIT-compiled gradient checking."""
            is_finite_mask = jnp.isfinite(gradient)
            gradient_clean = jnp.where(is_finite_mask, gradient, 0.0)
            # The direct L2 norm overflows to inf for large finite entries, and
            # max_grad_norm / inf = 0 would zero the gradient. Use the direct
            # formula whenever it is finite (bit-for-bit as before), and a
            # max-scaled norm only when it overflows.
            direct_norm = jnp.linalg.norm(gradient_clean)
            g_max = jnp.max(jnp.abs(gradient_clean))
            unit = gradient_clean / jnp.where(g_max > 0, g_max, 1.0)
            unit_norm = jnp.linalg.norm(unit)  # in [1, sqrt(n)] when g_max > 0
            direct_ok = jnp.isfinite(direct_norm)
            grad_norm = jnp.where(direct_ok, direct_norm, unit_norm * g_max)
            needs_clipping = grad_norm > max_grad_norm
            clipped = jnp.where(
                direct_ok,
                gradient_clean * (max_grad_norm / direct_norm),
                unit * (max_grad_norm / unit_norm),
            )
            gradient_fixed = jnp.where(needs_clipping, clipped, gradient_clean)
            has_invalid = jnp.any(~is_finite_mask)
            return gradient_fixed, has_invalid, needs_clipping, grad_norm

        # JIT-compiled safe norm (L2 only — ord is not a valid traced arg for jnp.linalg.norm)
        @jit
        def _safe_norm_jit(x, scale_factor):
            """JIT-compiled safe norm with pre-computed scale (L2 norm)."""
            x_scaled = x / scale_factor
            return jnp.linalg.norm(x_scaled) * scale_factor

        self._check_jacobian_fast_jit = _check_jacobian_fast_jit
        self._check_gradient_jit = _check_gradient_jit
        self._safe_norm_jit = _safe_norm_jit

    def check_and_fix_jacobian(self, J: jnp.ndarray) -> tuple[jnp.ndarray, dict]:
        """Check Jacobian for numerical issues and fix them.

        This method performs several checks and corrections:
        1. Detects and replaces NaN/Inf values
        2. Computes condition number (skipped for large Jacobians)
        3. Applies regularization if ill-conditioned
        4. Checks for near-zero singular values

        For large Jacobians (> max_jacobian_elements_for_svd elements), SVD
        computation is skipped to avoid excessive computation time. Only NaN/Inf
        checking is performed.

        Parameters
        ----------
        J : jnp.ndarray
            Jacobian matrix to check and fix

        Returns
        -------
        J_fixed : jnp.ndarray
            Fixed Jacobian matrix
        issues : dict
            Dictionary with 'has_nan', 'has_inf', 'condition_number', etc.

        Raises
        ------
        ValueError
            If ``J`` is not 2-D.
        """
        require_x64()
        eps = max(self.eps, _storage_eps(J))
        J = to_float64(J)
        J = jnp.asarray(J)
        if not jnp.issubdtype(J.dtype, jnp.inexact):
            J = J.astype(jnp.result_type(J, float))
        if J.ndim != 2:
            raise ValueError(
                f"Jacobian must be a 2-D (m, n) array, got shape {tuple(J.shape)}"
            )
        m, n = J.shape
        n_elements = m * n

        # Skip SVD for large Jacobians to avoid excessive computation time
        # SVD of (m, n) matrix is O(min(m,n)^2 * max(m,n)) which is very expensive
        # for large matrices (e.g., 10^6 x 7 = 7M elements)
        if n_elements > self.max_jacobian_elements_for_svd:
            # Fast path: JIT-compiled NaN/Inf check only (10-50x faster).
            # has_nan/has_inf are computed inside the jit'd function so this
            # is a single host sync, not three.
            J_fixed, has_nan, has_inf = self._check_jacobian_fast_jit(J)
            has_nan = bool(has_nan)
            has_inf = bool(has_inf)
            if has_nan or has_inf:
                warnings.warn(
                    "Jacobian contains NaN or Inf values, replacing with zeros",
                )
            issues: dict[str, object] = {
                "has_nan": has_nan,
                "has_inf": has_inf,
                "is_ill_conditioned": False,
                "condition_number": None,
                "regularized": False,
                "svd_skipped": True,
                "svd_failed": False,
                "reason": f"Jacobian too large ({n_elements:,} > {self.max_jacobian_elements_for_svd:,} elements)",
            }
            return J_fixed, issues

        # Standard path: Check for NaN/Inf (tracked independently so that
        # detection isn't lost if remediation below turns the matrix into
        # something that no longer contains NaN/Inf, e.g. an all-NaN
        # Jacobian being zeroed and then hitting the all-zero branch).
        has_nan = bool(jnp.any(jnp.isnan(J)))
        has_inf = bool(jnp.any(jnp.isinf(J)))
        has_invalid = has_nan or has_inf
        if has_invalid:
            warnings.warn("Jacobian contains NaN or Inf values, replacing with zeros")
            J = jnp.where(jnp.isfinite(J), J, 0.0)

        # Check if matrix is all zeros. Exact test: an absolute tolerance
        # (jnp.allclose atol=1e-8) would call any Jacobian with SI-scale
        # entries (< 1e-8) "all zeros" although it is perfectly conditioned.
        if not bool(jnp.any(J != 0)):
            warnings.warn("Jacobian is all zeros, adding small perturbation")
            # Perturb the diagonal in place (same low-memory pattern used
            # below for regularization) rather than a uniform scalar add:
            # adding the same eps to every element makes every column
            # identical (rank 1), which is still singular for n > 1 and
            # doesn't actually fix conditioning.
            diag_indices = jnp.arange(min(m, n))
            J = J.at[diag_indices, diag_indices].add(jnp.asarray(eps, J.dtype))
            return J, {
                "has_nan": has_nan,
                "has_inf": has_inf,
                "is_ill_conditioned": True,
                "condition_number": np.inf,
                "regularized": True,
                "svd_skipped": False,
                "svd_failed": False,
            }

        # Compute singular values for condition number
        condition_number: float | None = np.inf
        svd_failed = False  # "we could not measure" -- distinct from "cond is inf"
        min_sv_cached = None  # Cache min singular value (avoid recomputation)
        try:
            # Singular values come from the R factor of a QR decomposition
            # rather than from a direct SVD of J. J = QR with orthonormal Q, so
            # R carries exactly the singular values of J (to floating-point
            # round-off), but R is (k, k) with k = min(m, n) while XLA's
            # svdvals on an (m, n) input allocates an m x m workspace. On the
            # CPU backend that is 11.5 TB for a (1_200_000, 7) Jacobian -- the
            # common curve-fitting shape -- which raises RESOURCE_EXHAUSTED,
            # lands in the `except` below, and used to report a perfectly
            # conditioned matrix as inf. Transposing first covers wide
            # Jacobians, which blow up identically (a (7, 300_000) input asks
            # for 720 GB); singular values are invariant under transposition.
            A = J if m >= n else J.T
            svd_vals = jnp.linalg.svdvals(jnp.linalg.qr(A, mode="r"))

            # Handle empty or invalid SVD. Currently unreachable (a zero-size
            # Jacobian is caught by the all-zeros branch above), but return the
            # full key set so a caller reading .get("regularized") can't
            # silently read None as False if that ordering ever changes.
            if len(svd_vals) == 0:
                return J, {
                    "has_nan": has_nan,
                    "has_inf": has_inf,
                    "is_ill_conditioned": True,
                    "condition_number": np.inf,
                    "regularized": False,
                    "svd_skipped": False,
                    "svd_failed": False,
                }

            # svdvals returns sorted descending, use direct indexing O(1)
            max_sv = svd_vals[0]
            min_sv_cached = svd_vals[-1]

            # Numerical-rank cutoff (numpy.linalg.matrix_rank convention).
            # A bare eps * max_sv sits inside the rounding noise of the
            # R factor: an exactly duplicated float32 column left
            # s_min / s_max at 0.5-0.8 eps, so whether it fell below the
            # cutoff depended on the platform's LAPACK. float32 cannot reach
            # condition_threshold on its own, so this cutoff is its only
            # rank-deficiency signal.
            rank_tol = max(m, n) * eps * max_sv
            if min_sv_cached < rank_tol:
                condition_number = np.inf
            else:
                condition_number = float(max_sv / min_sv_cached)

        except Exception as e:
            # A failed measurement is not evidence of ill-conditioning. Keeping
            # condition_number = inf here would trip the regularization branch
            # below and silently perturb a Jacobian whose conditioning was
            # never actually measured, so report the failure instead.
            warnings.warn(f"Could not compute SVD for condition number: {e}")
            svd_failed = True
            condition_number = None

        # Apply fixes based on condition number
        regularized = False
        k = min(m, n)  # Diagonal size
        diag_indices = jnp.arange(k)

        is_ill_conditioned = (
            condition_number is not None and condition_number > self.condition_threshold
        )
        if is_ill_conditioned:
            warnings.warn(
                f"Ill-conditioned Jacobian (condition number: {condition_number:.2e})",
            )
            # Efficient diagonal regularization - 99% memory reduction vs jnp.eye(m, n)
            # Relative to max_sv: cond is scale-invariant, so the shift must be too.
            J = J.at[diag_indices, diag_indices].add(
                jnp.asarray(self.regularization_factor * max_sv, J.dtype)
            )
            regularized = True

        # Check for near-zero singular values (use cached value)
        # Relative to max_sv: an absolute cutoff would regularise a perfectly
        # conditioned small-scale Jacobian (e.g. 1e-16 * [1, x]).
        if min_sv_cached is not None and min_sv_cached < eps * 10 * max_sv:
            # Efficient diagonal regularization
            J = J.at[diag_indices, diag_indices].add(
                jnp.asarray(eps * 10 * max_sv, J.dtype)
            )
            regularized = True

        issues = {
            "has_nan": has_nan,
            "has_inf": has_inf,
            "is_ill_conditioned": is_ill_conditioned,
            "condition_number": condition_number,
            "regularized": regularized,
            "svd_skipped": False,
            "svd_failed": svd_failed,
        }
        return J, issues

    def check_parameters(self, params: jnp.ndarray) -> jnp.ndarray:
        """Check and fix parameter values.

        Parameters
        ----------
        params : jnp.ndarray
            Parameter vector to check

        Returns
        -------
        params_fixed : jnp.ndarray
            Fixed parameter vector
        """
        require_x64()
        params = to_float64(params)
        # Check for NaN/Inf
        has_invalid = jnp.any(~jnp.isfinite(params))
        if has_invalid:
            warnings.warn("Parameters contain NaN or Inf values")
            # Replace with reasonable defaults
            params = jnp.where(jnp.isfinite(params), params, 1.0)

        # Check for extreme values
        max_param = jnp.max(jnp.abs(params))
        if max_param > 1e10:
            warnings.warn(f"Parameters have extreme values (max: {max_param:.2e})")
            # Scale down if needed
            params = params / (max_param / 1e10)

        return params

    def safe_exp(self, x: jnp.ndarray) -> jnp.ndarray:
        """Exponential with overflow/underflow protection.

        Parameters
        ----------
        x : jnp.ndarray
            Input array

        Returns
        -------
        result : jnp.ndarray
            exp(x) with values clipped to prevent overflow
        """
        require_x64()
        x = to_float64(x)
        return self._safe_exp_jit(x)

    def safe_log(self, x: jnp.ndarray) -> jnp.ndarray:
        """Logarithm with domain protection.

        Parameters
        ----------
        x : jnp.ndarray
            Input array (must be positive)

        Returns
        -------
        result : jnp.ndarray
            log(x) with values clipped to ensure positive domain
        """
        require_x64()
        x = to_float64(x)
        return self._safe_log_jit(x)

    def safe_divide(
        self,
        numerator: jnp.ndarray,
        denominator: jnp.ndarray,
    ) -> jnp.ndarray:
        """Division with zero-protection.

        Parameters
        ----------
        numerator : jnp.ndarray
            Numerator array
        denominator : jnp.ndarray
            Denominator array

        Returns
        -------
        result : jnp.ndarray
            numerator/denominator with small values in denominator replaced
        """
        require_x64()
        numerator = to_float64(numerator)
        denominator = to_float64(denominator)
        return self._safe_divide_jit(numerator, denominator)

    def safe_sqrt(self, x: jnp.ndarray) -> jnp.ndarray:
        """Square root with domain protection.

        Parameters
        ----------
        x : jnp.ndarray
            Input array

        Returns
        -------
        result : jnp.ndarray
            sqrt(x) with negative values set to 0
        """
        require_x64()
        x = to_float64(x)
        return self._safe_sqrt_jit(x)

    def safe_power(self, base: jnp.ndarray, exponent: float) -> jnp.ndarray:
        """Safe power operation.

        Parameters
        ----------
        base : jnp.ndarray
            Base array
        exponent : float
            Power exponent

        Returns
        -------
        result : jnp.ndarray
            base^exponent, saturated to the finite float range; NaN for a
            negative base with a non-integer exponent
        """
        require_x64()
        base = to_float64(base)
        exponent = to_float64(exponent)
        # jnp.power gives NaN for a negative base with a non-integer exponent
        # (like numpy). Over/underflow (incl. 0**negative) saturates at +-max_float.
        # float base: integer ** negative int raises TypeError
        base = jnp.asarray(base)
        result = jnp.power(base.astype(jnp.result_type(base, 1.0)), exponent)
        # float32 saturates at its own max, not float64's (which clips nothing)
        limit = min(self.max_float, float(jnp.finfo(result.dtype).max))
        return jnp.clip(result, -limit, limit)

    def check_gradient(self, gradient: jnp.ndarray) -> jnp.ndarray:
        """Check and fix gradient values.

        Parameters
        ----------
        gradient : jnp.ndarray
            Gradient vector

        Returns
        -------
        gradient_fixed : jnp.ndarray
            Fixed gradient with clipping applied if needed
        """
        require_x64()
        gradient = to_float64(gradient)
        max_grad_norm = 1e6

        # Use JIT-compiled gradient checking (5-15x faster)
        gradient_fixed, has_invalid, needs_clipping, grad_norm = (
            self._check_gradient_jit(gradient, max_grad_norm)
        )

        # Warnings outside JIT (side effects not allowed in JIT)
        if has_invalid:
            warnings.warn("Gradient contains NaN or Inf values")
        if needs_clipping:
            warnings.warn(f"Gradient norm too large ({float(grad_norm):.2e}), clipping")

        return gradient_fixed

    def regularize_hessian(
        self,
        H: jnp.ndarray,
        min_eigenvalue: float = 1e-8,
    ) -> jnp.ndarray:
        """Regularize Hessian to ensure positive definiteness.

        Parameters
        ----------
        H : jnp.ndarray
            Hessian or Hessian approximation matrix
        min_eigenvalue : float
            Minimum eigenvalue to ensure

        Returns
        -------
        H_reg : jnp.ndarray
            Regularized Hessian, float64

        Notes
        -----
        An eigenvalue floor below the rounding level of the matrix cannot be
        represented, so a shifted matrix gets the floor
        ``max(min_eigenvalue, n * eps * max|eigenvalue|)``, with ``eps`` taken
        from the precision ``H`` arrived in (see ``_storage_eps``). A matrix whose computed eigenvalues are at
        least ``min_eigenvalue`` and which Cholesky factors is not shifted.

        If the eigendecomposition fails or yields non-finite eigenvalues, a
        warning is issued and ``min_eigenvalue`` is added to the diagonal
        instead; no exception is raised for that case.
        """
        require_x64()
        eps_h = _storage_eps(H)
        H = to_float64(H)
        n = H.shape[0]

        # Ensure symmetry
        H = 0.5 * H + 0.5 * H.T  # halves first: no overflow of the sum

        try:
            # Check minimum eigenvalue
            eigenvalues = jnp.linalg.eigvalsh(H)
            min_eig = jnp.min(eigenvalues)

            if not bool(jnp.all(jnp.isfinite(eigenvalues))):
                raise ValueError("Hessian has non-finite eigenvalues")

            rounding = n * eps_h
            floor = max(min_eigenvalue, rounding * float(jnp.max(jnp.abs(eigenvalues))))
            # A matrix above min_eigenvalue that Cholesky factors is left alone.
            if min_eig < min_eigenvalue or (
                min_eig < floor
                and not bool(jnp.all(jnp.isfinite(jnp.linalg.cholesky(H))))
            ):
                # Add diagonal to ensure positive definiteness
                shift = jnp.asarray(floor - min_eig + self.eps, H.dtype)
                H = H + shift * jnp.eye(n, dtype=H.dtype)

        except Exception as e:
            warnings.warn(
                f"regularize_hessian: eigendecomposition failed ({e}), applying fallback diagonal shift",
            )
            # Half precision always lands here (no eigh) and cannot hold the
            # shift: widen it.
            dtype = H.dtype if H.dtype.itemsize >= 4 else jnp.float64
            H = H + min_eigenvalue * jnp.eye(n, dtype=dtype)

        return H

    def check_residuals(self, residuals: jnp.ndarray) -> tuple[jnp.ndarray, bool]:
        """Check residuals for numerical issues and outliers.

        Parameters
        ----------
        residuals : jnp.ndarray
            Residual vector

        Returns
        -------
        residuals_fixed : jnp.ndarray
            Fixed residuals
        has_outliers : bool
            Whether outliers were detected
        """
        require_x64()
        eps_r = _storage_eps(residuals)
        residuals = to_float64(residuals)
        residuals = jnp.asarray(residuals)
        if not jnp.issubdtype(residuals.dtype, jnp.floating):
            residuals = residuals.astype(jnp.result_type(residuals, float))
        # Check for NaN/Inf
        if jnp.any(~jnp.isfinite(residuals)):
            warnings.warn("Residuals contain NaN or Inf values")
            residuals = jnp.where(jnp.isfinite(residuals), residuals, 0.0)

        # Detect outliers using MAD (Median Absolute Deviation)
        median_res = jnp.median(residuals)
        mad = jnp.median(jnp.abs(residuals - median_res))

        # Robust standard deviation estimate
        robust_std = 1.4826 * mad

        deviation = jnp.abs(residuals - median_res)
        # Relative to the residual scale: an absolute floor misreads tiny-unit data.
        tiny = eps_r * float(jnp.max(jnp.abs(residuals)))
        if robust_std <= tiny:
            outlier_mask = _zero_mad_outliers(np.asarray(deviation, dtype=float), tiny)
        else:
            # Detect outliers (more than 5 robust std from median)
            outlier_mask = deviation > 5 * robust_std
        has_outliers = jnp.any(outlier_mask)

        if has_outliers:
            n_outliers = jnp.sum(outlier_mask)
            warnings.warn(f"Detected {n_outliers} outliers in residuals")

        return residuals, bool(has_outliers)

    def safe_norm(self, x: jnp.ndarray, ord: float = 2) -> float:
        """Compute norm with overflow protection.

        Parameters
        ----------
        x : jnp.ndarray
            Input vector or matrix
        ord : float
            Order of the norm

        Returns
        -------
        norm_value : float
            Norm of x with overflow protection
        """
        require_x64()
        x = to_float64(x)
        x = jnp.asarray(x)
        if not jnp.issubdtype(x.dtype, jnp.floating):
            x = x.astype(jnp.result_type(x, float))
        if x.size == 0:
            return 0.0  # the norm of an empty vector is zero (max() would raise)
        # Scale if needed to prevent overflow
        max_val = jnp.max(jnp.abs(x))

        # Inf/NaN entries: scaling would produce NaN; defer to the true norm (inf/NaN)
        if not bool(jnp.isfinite(max_val)):
            return float(jnp.linalg.norm(x, ord=ord))

        # ord=0 counts nonzeros: it is not homogeneous, so scaling would corrupt it.
        if ord == 0:
            return float(jnp.linalg.norm(x, ord=0))

        # Scale thresholds follow the dtype: squaring 1e30 already overflows float32.
        finfo = jnp.finfo(x.dtype)
        hi = min(1e100, 0.1 * float(np.sqrt(finfo.max)))
        lo = max(1e-100, 10 * float(np.sqrt(finfo.tiny)))
        if max_val == 0:
            return 0.0
        # Vector p-norms with p > 2 or p < 0 overflow/underflow in x**p long before
        # |x| nears the L2 limits above, so they are always evaluated scaled.
        numeric_ord = isinstance(ord, (int, float)) and not isinstance(ord, bool)
        vector_p = numeric_ord and x.ndim == 1 and (ord < 0 or ord > 2)
        if vector_p or max_val > hi or (max_val < lo and max_val > 0):
            # JIT path is the vector L2 norm only (for a matrix it would give the
            # Frobenius norm, not the spectral norm that ord=2 means).
            if ord == 2 and x.ndim == 1:
                result = float(self._safe_norm_jit(x, max_val))
                if np.isfinite(result):
                    return result
            # Negative vector orders are dominated by the smallest entry: scaling by
            # the max would overflow its reciprocal power, so scale by the min instead.
            scale = max_val
            if numeric_ord and ord < 0 and x.ndim == 1:
                min_val = jnp.min(jnp.abs(x))
                if min_val > 0:
                    scale = min_val
            # Multiply in Python floats: the norm itself may exceed the dtype's max.
            return float(jnp.linalg.norm(x / scale, ord=ord)) * float(scale)
        return float(jnp.linalg.norm(x, ord=ord))

    def detect_numerical_issues(self, x: jnp.ndarray) -> dict:
        """Detect numerical issues in array.

        Parameters
        ----------
        x : jnp.ndarray
            Array to check

        Returns
        -------
        issues : dict
            Dictionary with keys 'has_nan', 'has_inf', 'has_negative'
        """
        require_x64()
        x = to_float64(x)
        return {
            "has_nan": bool(jnp.any(jnp.isnan(x))),
            "has_inf": bool(jnp.any(jnp.isinf(x))),
            "has_negative": bool(jnp.any(x < 0)) if x.size > 0 else False,
        }


# Create a global instance for convenience
stability_guard = NumericalStabilityGuard()


# ==============================================================================
# Pre-flight Stability Checks (Day 18 - Phase 3)
# ==============================================================================


def estimate_condition_number(xdata: np.ndarray) -> float:
    """
    Estimate the condition number of the data matrix.

    This checks if the independent variable data is well-conditioned for
    least squares fitting. High condition numbers indicate numerical instability.

    Parameters
    ----------
    xdata : array_like
        Independent variable data (can be 1D or 2D)

    Returns
    -------
    condition_number : float
        Estimated condition number. Values > 1e10 indicate potential problems.

    Notes
    -----
    For 1D data, constructs a Vandermonde-like matrix with [1, x, x^2].
    For multidimensional data, computes the condition number directly.
    """
    require_x64()
    xdata = to_float64(xdata)
    xdata = np.asarray(xdata, dtype=np.float64)  # int dtypes overflow in x**2

    # Handle 1D data
    if xdata.ndim == 1:
        # Create a simple design matrix [1, x, x^2]
        X = np.column_stack([np.ones_like(xdata), xdata, xdata**2])
    else:
        # Use data directly for multidimensional case; >2-D (points on the
        # last axis) is flattened to (features, n_points) since cond() of a
        # stack would be batched.
        X = xdata.reshape(-1, xdata.shape[-1]) if xdata.ndim > 2 else xdata

    # Compute condition number
    try:
        cond = np.linalg.cond(X)
        return float(cond)
    except (np.linalg.LinAlgError, ValueError) as e:
        # Signal the failure: an unannounced inf is indistinguishable from a
        # measured inf, and callers escalate severity on it.
        warnings.warn(f"Could not estimate condition number: {e}")
        return np.inf


def detect_parameter_scale_mismatch(
    p0: np.ndarray,
    threshold: float = 1e6,
) -> tuple[bool, float]:
    """
    Detect if parameter scales differ by too many orders of magnitude.

    Large scale differences can cause numerical issues and slow convergence.

    Parameters
    ----------
    p0 : array_like
        Initial parameter guess
    threshold : float, optional
        Ratio threshold for detecting mismatch. Default: 1e6

    Returns
    -------
    has_mismatch : bool
        True if parameter scales differ by more than threshold
    scale_ratio : float
        Ratio of largest to smallest parameter magnitude

    Examples
    --------
    >>> p0 = np.array([1e-3, 1e3, 1.0])
    >>> has_mismatch, ratio = detect_parameter_scale_mismatch(p0)
    >>> print(f"Mismatch: {has_mismatch}, Ratio: {ratio:.2e}")
    Mismatch: False, Ratio: 1.00e+06
    """
    require_x64()
    p0 = to_float64(p0)
    p0 = np.asarray(p0)

    # Get absolute values (ignore sign)
    abs_p0 = np.abs(p0)

    # Handle zero parameters
    nonzero_p0 = abs_p0[abs_p0 > 0]
    if len(nonzero_p0) == 0:
        return False, 1.0

    max_val = np.max(nonzero_p0)
    min_val = np.min(nonzero_p0)

    scale_ratio = max_val / min_val
    has_mismatch = scale_ratio > threshold

    return bool(has_mismatch), float(scale_ratio)


def detect_collinearity(
    xdata: np.ndarray,
    threshold: float = 0.95,
) -> tuple[bool, list]:
    """
    Detect collinearity in multidimensional input data.

    Collinearity occurs when predictors are highly correlated, leading to
    unstable parameter estimates.

    Parameters
    ----------
    xdata : array_like
        Independent variable data (multidimensional)
    threshold : float, optional
        Correlation threshold for detecting collinearity. Default: 0.95

    Returns
    -------
    has_collinearity : bool
        True if any pair of variables is highly correlated
    collinear_pairs : list of tuple
        List of (i, j, correlation) for collinear variable pairs

    Examples
    --------
    >>> x1 = np.linspace(0, 10, 100)
    >>> x2 = 2 * x1 + 0.01 * np.random.randn(100)  # Nearly collinear
    >>> xdata = np.vstack([x1, x2])  # (k, N) or (N, k): short axis = variables
    >>> has_coll, pairs = detect_collinearity(xdata)
    >>> print(f"Collinear: {has_coll}")
    Collinear: True
    """
    require_x64()
    xdata = to_float64(xdata)
    xdata = np.asarray(xdata)

    # Only makes sense for multidimensional data
    # Layout may be (k, N) (curve_fit convention) or (N, k); variables are the
    # short axis. A single variable (or single point) has nothing to correlate.
    if xdata.ndim != 2 or min(xdata.shape) < 2:
        return False, []

    # Compute correlation matrix
    try:
        corr_matrix = np.corrcoef(xdata, rowvar=xdata.shape[0] <= xdata.shape[1])
    except (ValueError, np.linalg.LinAlgError) as e:
        warnings.warn(f"Could not compute correlation matrix: {e}")
        return False, []

    # Find highly correlated pairs - vectorized (10-50x faster than nested loop)
    n_vars = corr_matrix.shape[0]

    # Get upper triangular indices (excluding diagonal)
    i_idx, j_idx = np.triu_indices(n_vars, k=1)

    # Extract upper triangular correlations (vectorized)
    upper_corr = np.abs(corr_matrix[i_idx, j_idx])

    # Find indices where correlation exceeds threshold
    mask = upper_corr > threshold
    high_corr_i = i_idx[mask]
    high_corr_j = j_idx[mask]
    high_corr_vals = upper_corr[mask]

    # Build result list (only for pairs exceeding threshold)
    collinear_pairs = [
        (int(i), int(j), float(c))
        for i, j, c in zip(high_corr_i, high_corr_j, high_corr_vals, strict=False)
    ]

    has_collinearity = len(collinear_pairs) > 0
    return bool(has_collinearity), collinear_pairs


def check_problem_stability(
    xdata: np.ndarray,
    ydata: np.ndarray,
    p0: np.ndarray | None = None,
    f: Callable | None = None,
) -> dict:
    """
    Comprehensive pre-flight stability check for optimization problem.

    Identifies potential numerical issues before optimization begins,
    providing warnings and recommendations for fixes.

    Parameters
    ----------
    xdata : array_like
        Independent variable data
    ydata : array_like
        Dependent variable data
    p0 : array_like, optional
        Initial parameter guess
    f : callable, optional
        Model function (currently unused, reserved for future checks)

    Returns
    -------
    report : dict
        Stability report with keys:
        - 'issues': list of (issue_type, message, severity) tuples
        - 'condition_number': float
        - 'parameter_scale_ratio': float or None
        - 'has_collinearity': bool
        - 'recommendations': list of str
        - 'severity': str ('ok', 'warning', 'critical')

    Examples
    --------
    >>> x = np.linspace(0, 1e6, 100)
    >>> y = 2.0 * x + 1.0
    >>> p0 = [2.0, 1.0]
    >>> report = check_problem_stability(x, y, p0)
    >>> print(f"Severity: {report['severity']}")
    >>> for issue_type, message, severity in report['issues']:
    ...     print(f"{severity}: {message}")
    """
    require_x64()
    xdata = to_float64(xdata)
    ydata = to_float64(ydata)
    p0 = to_float64(p0)
    xdata = np.asarray(xdata)
    ydata = np.asarray(ydata)
    if p0 is not None:
        p0 = np.atleast_1d(np.asarray(p0))

    issues = []
    recommendations = []

    # Check 1: Data validity
    if np.any(~np.isfinite(xdata)):
        issues.append(("invalid_xdata", "xdata contains NaN or Inf values", "critical"))
        recommendations.append("Remove or interpolate NaN/Inf values in xdata")

    if np.any(~np.isfinite(ydata)):
        issues.append(("invalid_ydata", "ydata contains NaN or Inf values", "critical"))
        recommendations.append("Remove or interpolate NaN/Inf values in ydata")

    # Statistics use the finite entries (Check 1 reports the others): one NaN
    # hides a large or zero range, one Inf invents one.
    x_finite = xdata[np.isfinite(xdata)]
    y_finite = ydata[np.isfinite(ydata)]

    # Check 2: Condition number
    # shortcut: N-D xdata is not filtered (needs the points axis).
    cond = estimate_condition_number(
        x_finite if xdata.ndim == 1 and x_finite.size else xdata
    )
    if cond > 1e12:
        issues.append(
            (
                "ill_conditioned_data",
                f"xdata is ill-conditioned (cond={cond:.2e})",
                "critical",
            ),
        )
        recommendations.append(
            "Rescale xdata to a smaller range (e.g., [0, 1] or [-1, 1])",
        )
    elif cond > 1e10:
        issues.append(
            (
                "poor_conditioning",
                f"xdata has poor conditioning (cond={cond:.2e})",
                "warning",
            ),
        )
        recommendations.append("Consider rescaling xdata")

    # Check 3: Data range issues
    x_range = np.ptp(x_finite) if x_finite.size else np.nan
    y_range = np.ptp(y_finite) if y_finite.size else np.nan

    if x_range == 0:
        issues.append(("constant_xdata", "xdata has zero range", "critical"))
        recommendations.append("xdata must vary to fit a model")

    if y_range == 0:
        issues.append(("constant_ydata", "ydata has zero range", "warning"))
        recommendations.append("ydata is constant - model fit may be trivial")

    # Extreme ranges
    if x_range > 1e6:
        issues.append(
            ("large_x_range", f"xdata spans large range ({x_range:.2e})", "warning"),
        )
        recommendations.append("Consider normalizing xdata")

    if y_range > 1e6:
        issues.append(
            ("large_y_range", f"ydata spans large range ({y_range:.2e})", "warning"),
        )
        recommendations.append("Consider normalizing ydata")

    # Check 4: Parameter scale mismatch
    param_scale_ratio = None
    if p0 is not None and len(p0) > 1:
        has_mismatch, param_scale_ratio = detect_parameter_scale_mismatch(p0)
        if has_mismatch:
            issues.append(
                (
                    "parameter_scale_mismatch",
                    f"Parameter scales differ by {param_scale_ratio:.2e}",
                    "warning",
                ),
            )
            recommendations.append(
                "Use x_scale parameter or rescale p0 to similar magnitudes",
            )

    # Check 5: Collinearity (for multidimensional data)
    has_collinearity = False
    collinear_pairs: list[tuple[int, int, float]] = []
    if xdata.ndim == 2 and min(xdata.shape) > 1:
        has_collinearity, collinear_pairs = detect_collinearity(xdata)
        if has_collinearity:
            pair_info = ", ".join(
                [f"({i},{j}): {corr:.3f}" for i, j, corr in collinear_pairs[:3]],
            )
            issues.append(
                (
                    "collinear_data",
                    f"Collinear predictors detected: {pair_info}",
                    "warning",
                ),
            )
            recommendations.append(
                "Remove or combine highly correlated predictors, or use regularization",
            )

    # Determine overall severity
    if any(sev == "critical" for _, _, sev in issues):
        severity = "critical"
    elif any(sev == "warning" for _, _, sev in issues):
        severity = "warning"
    else:
        severity = "ok"

    return {
        "issues": issues,
        "condition_number": cond,
        "parameter_scale_ratio": param_scale_ratio,
        "has_collinearity": has_collinearity,
        "collinear_pairs": collinear_pairs,
        "recommendations": recommendations,
        "severity": severity,
    }


def apply_automatic_fixes(
    xdata: np.ndarray,
    ydata: np.ndarray,
    p0: np.ndarray | None = None,
    stability_report: dict | None = None,
    rescale_data: bool = True,
    replace_nonfinite: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict]:
    """
    Automatically apply fixes for detected stability issues.

    This function applies common fixes such as rescaling data and parameters
    based on the stability report.

    Parameters
    ----------
    xdata : array_like
        Independent variable data
    ydata : array_like
        Dependent variable data
    p0 : array_like, optional
        Initial parameter guess
    stability_report : dict, optional
        Report from check_problem_stability(). If None, will be computed.
    rescale_data : bool, optional
        If True (default), rescale xdata/ydata to [0, 1] when ill-conditioned
        or large range is detected. Set to False for applications requiring
        unit preservation where data must maintain physical units (e.g.,
        time in seconds, frequency in Hz). NaN/Inf replacement follows
        ``replace_nonfinite``; p0 normalization always runs on the returned copy.
        Default: True.
    replace_nonfinite : bool, optional
        If True (default), replace NaN/Inf in xdata/ydata with the mean of the
        finite values. ``curve_fit`` passes False so ``nan_policy`` /
        ``check_finite`` decide what happens to non-finite data.

    Returns
    -------
    xdata_fixed : ndarray
        Fixed xdata
    ydata_fixed : ndarray
        Fixed ydata
    p0_fixed : ndarray or None
        Fixed p0
    fix_info : dict
        Information about applied fixes with keys:
        - 'applied_fixes': list of str
        - 'x_scale': float
        - 'y_scale': float
        - 'x_offset': float
        - 'y_offset': float

    Examples
    --------
    >>> x = np.linspace(0, 1e6, 100)
    >>> y = 2.0 * x + 1.0
    >>> x_fixed, y_fixed, p0_fixed, info = apply_automatic_fixes(x, y, [2.0, 1.0])
    >>> print(f"Applied fixes: {info['applied_fixes']}")

    >>> # For applications requiring unit preservation, disable rescaling
    >>> x_fixed, y_fixed, p0_fixed, info = apply_automatic_fixes(
    ...     x, y, [2.0, 1.0], rescale_data=False
    ... )
    """
    require_x64()
    xdata = to_float64(xdata)
    ydata = to_float64(ydata)
    p0 = to_float64(p0)
    xdata = np.asarray(xdata, dtype=np.float64)
    ydata = np.asarray(ydata, dtype=np.float64)
    if p0 is not None:
        p0 = np.asarray(p0, dtype=np.float64)

    applied_fixes: list[str] = []
    fix_info: dict[str, float | list[str]] = {
        "x_scale": 1.0,
        "y_scale": 1.0,
        "x_offset": 0.0,
        "y_offset": 0.0,
    }

    # Get stability report if not provided
    if stability_report is None:
        stability_report = check_problem_stability(xdata, ydata, p0)

    # Fix 1: Rescale xdata if ill-conditioned or large range (only if rescale_data=True)
    if rescale_data:
        cond = stability_report["condition_number"]
        # Ranges over the finite entries: one NaN/Inf must not disable rescaling.
        x_finite = xdata[np.isfinite(xdata)]
        x_min, x_max = (
            (np.min(x_finite), np.max(x_finite)) if x_finite.size else (0.0, 0.0)
        )
        x_range = x_max - x_min

        if cond > 1e10 or x_range > 1e4:
            # Normalize to [0, 1]
            # Check for finite range to avoid division warnings with inf data
            if x_range > 0 and np.isfinite(x_range):
                xdata = (xdata - x_min) / x_range
                fix_info["x_scale"] = x_range
                fix_info["x_offset"] = x_min
                applied_fixes.append(
                    f"Rescaled xdata from [{x_min:.2e}, {x_max:.2e}] to [0, 1]",
                )

        # Fix 2: Rescale ydata if large range
        y_finite = ydata[np.isfinite(ydata)]
        y_min, y_max = (
            (np.min(y_finite), np.max(y_finite)) if y_finite.size else (0.0, 0.0)
        )
        y_range = y_max - y_min
        if y_range > 1e4 and np.isfinite(y_range):
            # Normalize to similar scale as x
            ydata = (ydata - y_min) / y_range
            fix_info["y_scale"] = y_range
            fix_info["y_offset"] = y_min
            applied_fixes.append(
                f"Rescaled ydata from [{y_min:.2e}, {y_max:.2e}] to [0, 1]",
            )

    # Fix 3: Replace NaN/Inf in data
    if replace_nonfinite and np.any(~np.isfinite(xdata)):
        # Use mean of finite values only (nanmean doesn't ignore inf)
        finite_mean = (
            np.mean(xdata[np.isfinite(xdata)]) if np.any(np.isfinite(xdata)) else 0.0
        )
        xdata = np.where(np.isfinite(xdata), xdata, finite_mean)
        applied_fixes.append("Replaced NaN/Inf in xdata with mean")

    if replace_nonfinite and np.any(~np.isfinite(ydata)):
        # Use mean of finite values only (nanmean doesn't ignore inf)
        finite_mean = (
            np.mean(ydata[np.isfinite(ydata)]) if np.any(np.isfinite(ydata)) else 0.0
        )
        ydata = np.where(np.isfinite(ydata), ydata, finite_mean)
        applied_fixes.append("Replaced NaN/Inf in ydata with mean")

    # Fix 4: Adjust p0 scales if needed
    p0_fixed = p0
    if (
        p0 is not None
        and stability_report["parameter_scale_ratio"]
        and stability_report["parameter_scale_ratio"] > 1e6
    ):
        # Normalize each parameter independently to order of magnitude 1
        p0_fixed = np.copy(p0)
        for i in range(len(p0_fixed)):
            if np.isfinite(p0_fixed[i]) and p0_fixed[i] != 0:
                # Get order of magnitude
                order = 10 ** np.floor(np.log10(abs(p0_fixed[i])))
                p0_fixed[i] = p0_fixed[i] / order
        applied_fixes.append("Normalized p0 to unit order of magnitude")

    fix_info["applied_fixes"] = applied_fixes

    return xdata, ydata, p0_fixed, fix_info
