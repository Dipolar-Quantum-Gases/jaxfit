"""JIT-compiled functions for Trust Region Reflective optimization.

This module contains JAX JIT-compiled helper functions for the TRF algorithm,
providing GPU/TPU-accelerated implementations of core mathematical operations.

XLA Memory Optimization
-----------------------
All JIT functions are defined at module level as singletons. This ensures each
function is compiled only once per unique input shape, regardless of how many
TrustRegionJITFunctions instances are created. Previously, each instance created
10+ new @jit closures, causing unbounded XLA compilation cache growth.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import jit, lax
from jax.scipy.linalg import svd as jax_svd

from nlsq.common_jax import check_termination_jax, update_tr_radius_jax
from nlsq.core import device_policy
from nlsq.stability.svd_fallback import compute_svd_with_fallback, is_gpu_error

__all__ = ["TrustRegionJITFunctions"]

# Algorithm constants
LOSS_FUNCTION_COEFF = 0.5  # Coefficient for loss function (0.5 * ||f||^2)
NUMERICAL_ZERO_THRESHOLD = 1e-14  # Threshold for values considered numerically zero
_CG_TINY = 1e-300  # CG division guard (not a tolerance; keeps CG scale-invariant)
DEFAULT_TOLERANCE = 1e-8  # Default tolerance for iterative solvers (matches outer ftol/gtol/xtol defaults)
# Fixed CG iteration limit — prevents shape-dependent recompilation.
# The while_loop convergence check provides early exit for small problems.
CG_MAX_ITERATIONS = 100


# ---------------------------------------------------------------------------
# Module-level JIT-compiled functions (singletons — compiled once per shape)
# ---------------------------------------------------------------------------


@jit
def _default_loss_func(f: jnp.ndarray) -> jnp.ndarray:
    """Default loss: 0.5 * ||f||^2."""
    return LOSS_FUNCTION_COEFF * jnp.dot(f, f)


@jit
def _compute_grad(J: jnp.ndarray, f: jnp.ndarray) -> jnp.ndarray:
    """Compute gradient of loss function: f^T J."""
    return f.dot(J)


@jit
def _compute_grad_hat(g: jnp.ndarray, d: jnp.ndarray) -> jnp.ndarray:
    """Compute gradient in hat space: d * g."""
    return d * g


@jit
def _svd_no_bounds_jit(
    J: jnp.ndarray,
    d: jnp.ndarray,
    f: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    J_h = J * d
    U, s, Vt = jax_svd(J_h, full_matrices=False)
    uf = U.T.dot(f)
    return J_h, U, s, Vt.T, uf


@jit
def _svd_hat_jit(
    J_h: jnp.ndarray,
    f: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """SVD of an already-scaled ``J_h`` (the host-device half of A3)."""
    U, s, Vt = jax_svd(J_h, full_matrices=False)
    return U, s, Vt.T, U.T.dot(f)


@jit
def _svd_bounds_jit(
    f: jnp.ndarray,
    J: jnp.ndarray,
    d: jnp.ndarray,
    J_diag: jnp.ndarray,
    f_zeros: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    J_h = J * d
    J_augmented = jnp.concatenate([J_h, J_diag])
    f_augmented = jnp.concatenate([f, f_zeros])
    U, s, Vt = jax_svd(J_augmented, full_matrices=False)
    uf = U.T.dot(f_augmented)
    return J_h, U, s, Vt.T, uf


@jit
def _conjugate_gradient_solve(
    J: jnp.ndarray,
    f: jnp.ndarray,
    d: jnp.ndarray,
    alpha: float = 0.0,
    tol: float = DEFAULT_TOLERANCE,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Solve (J^T J + alpha*I) p = -J^T f using CG.

    Uses jax.lax.while_loop.

    Parameters
    ----------
    J : jnp.ndarray
        Jacobian matrix (m x n)
    f : jnp.ndarray
        Residual vector (m,)
    d : jnp.ndarray
        Scaling diagonal (n,)
    alpha : float
        Regularization parameter
    tol : float
        Convergence tolerance

    Returns
    -------
    p : jnp.ndarray
        Solution vector (n,)
    residual_norm : jnp.ndarray
        Final residual norm
    n_iter : jnp.ndarray
        Number of CG iterations (traced scalar)

    Notes
    -----
    Uses fixed CG_MAX_ITERATIONS (100) to prevent shape-dependent XLA
    recompilation. The while_loop convergence check exits early for
    small problems (n < 100).
    """
    J_scaled = J * d[None, :]
    return _cg_core(J_scaled, -J_scaled.T @ f, alpha, tol)


def _cg_core(
    J_scaled: jnp.ndarray, b: jnp.ndarray, alpha: float | jnp.ndarray, tol: float
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """CG for (J_scaled^T J_scaled + alpha*I) x = b (traced inside callers' jit).

    ``alpha`` may also be a length-n vector, added as ``diag(alpha)``.
    """
    n = J_scaled.shape[1]
    # One working dtype: a stronger-typed (e.g. float64) alpha would otherwise
    # promote the loop carry produced by later iterations.
    alpha = jnp.asarray(alpha, dtype=b.dtype)

    # Solve for a normalized RHS: otherwise the CG curvature p^T A p
    # squares the magnitude of b as well as J and can underflow even when
    # A, b and the true solution are all representable. Restore the solution
    # and residual norm to the original RHS scale after the iteration.
    b_scale = jnp.max(jnp.abs(b))
    b_scale = jnp.where(b_scale > 0, b_scale, 1.0)
    b = b / b_scale

    # Jacobi preconditioner diag(A)^-1: Jacobian columns of very different
    # magnitude (e.g. y scaled by 1e8 with x_scale=1) square into cond(J^T J)
    # far beyond 1/eps, where unpreconditioned CG returns a garbage step.
    diag_A = jnp.sum(J_scaled * J_scaled, axis=0) + alpha
    m_inv = jnp.where(diag_A > 0, 1.0 / jnp.where(diag_A > 0, diag_A, 1.0), 1.0)

    x0 = jnp.zeros(n, dtype=b.dtype)
    r0 = b
    z0 = m_inv * r0
    p0 = z0
    rz0 = jnp.dot(r0, z0)
    rsold0 = jnp.dot(r0, r0)
    # The float64 floor underflows to zero for float32 inputs. Keep a
    # representable positive divisor without changing the float64 guard.
    cg_tiny = max(_CG_TINY, float(jnp.finfo(b.dtype).tiny))
    # Relative to ||J^T f||^2 so the stopping rule is invariant to the scale of f
    tol_sq = tol * tol * rsold0

    init_state = (x0, r0, p0, rz0, rsold0, 0)

    def cond_fn(state):
        _x, _r, _p, _rz, rsold, i = state
        return (i < CG_MAX_ITERATIONS) & (rsold > tol_sq)

    def body_fn(state):
        x, r, p, rz, _rsold, i = state

        Jp = J_scaled @ p
        JTJp = J_scaled.T @ Jp
        Ap = JTJp + alpha * p

        pAp = jnp.dot(p, Ap)
        # Positivity guard only: an absolute floor would be scale dependent
        safe_pAp = jnp.where(pAp > cg_tiny, pAp, cg_tiny)
        alpha_cg = rz / safe_pAp

        x_new = x + alpha_cg * p
        r_new = r - alpha_cg * Ap
        z_new = m_inv * r_new
        rz_new = jnp.dot(r_new, z_new)
        rsnew = jnp.dot(r_new, r_new)

        safe_rz = jnp.where(rz > cg_tiny, rz, 1.0)
        beta = jnp.where(rz > cg_tiny, rz_new / safe_rz, 0.0)
        p_new = z_new + beta * p

        return (x_new, r_new, p_new, rz_new, rsnew, i + 1)

    final_state = lax.while_loop(cond_fn, body_fn, init_state)
    x_final, _r_final, _p_final, _rz_final, rsold_final, n_iter = final_state

    return x_final * b_scale, jnp.sqrt(rsold_final) * b_scale, jnp.asarray(n_iter)


@jit
def _seed_lm_alpha(g_norm: jnp.ndarray, alpha: float, Delta: float) -> jnp.ndarray:
    """Standard LM initial damping estimate (||J^T f|| / Delta, per More 1978).

    Used only when alpha is not already positive. With alpha unset it is an
    upper bound on the boundary damping (||p(g_norm/Delta)|| <= Delta), the
    safeguard for the CG trust-region Newton iteration below.
    """
    seed_alpha = jnp.where(Delta > 0, g_norm / Delta, 0.0)
    return jnp.where(alpha > 0, alpha, seed_alpha)


TR_NEWTON_MAX_ITERATIONS = 10  # More-Hebden iterations for the boundary step
TR_NEWTON_RTOL = 0.1  # stop once ||p|| <= (1 + rtol) * Delta


def _cg_trust_region_step(
    J_scaled: jnp.ndarray,
    f: jnp.ndarray,
    Delta: float | jnp.ndarray,
    tol: float,
    diag_sq: float | jnp.ndarray = 0.0,
) -> jnp.ndarray:
    """argmin ||J_scaled p + f||^2 + p^T diag(diag_sq) p s.t. ||p|| <= Delta.

    CG inner solves; ``diag_sq`` is a per-parameter vector (or 0).

    Gauss-Newton step if it fits; otherwise More-Hebden Newton on
    1/||p(alpha)|| - 1/Delta from alpha=0, which approaches the boundary
    damping from below (||p|| >= Delta), then the step is put on the boundary.
    A single damped solve lands inside the region and the radius never grows.
    """
    b = -J_scaled.T @ f
    Delta = jnp.asarray(Delta, dtype=b.dtype)  # keep the while_loop carry one dtype
    p_gn, _, _ = _cg_core(J_scaled, b, jnp.asarray(0.0, b.dtype) + diag_sq, tol)
    p_gn_norm = jnp.linalg.norm(p_gn)
    alpha_upper = _seed_lm_alpha(jnp.linalg.norm(b), 0.0, Delta)

    def boundary_step():
        def cond_fn(state):
            _alpha, _p, p_norm, i = state
            return (i < TR_NEWTON_MAX_ITERATIONS) & (
                p_norm > (1.0 + TR_NEWTON_RTOL) * Delta
            )

        def body_fn(state):
            alpha, p, p_norm, i = state
            # q = (A + alpha I)^-1 p
            q, _, _ = _cg_core(J_scaled, p, alpha + diag_sq, tol)
            pq = jnp.dot(p, q)
            # pq > 0 for a nonzero p; the guard only keeps a degenerate case finite
            ratio = jnp.where(pq > 0, p_norm**2 / jnp.where(pq > 0, pq, 1.0), 0.0)
            alpha_new = alpha + ratio * (p_norm - Delta) / Delta
            # Newton from the left increases alpha toward alpha* <= alpha_upper;
            # inexact CG solves can break that, so fall back to the safe bound
            alpha_new = jnp.where(
                alpha_new > alpha, jnp.minimum(alpha_new, alpha_upper), alpha_upper
            )
            p_new, _, _ = _cg_core(J_scaled, b, alpha_new + diag_sq, tol)
            return alpha_new, p_new, jnp.linalg.norm(p_new), i + 1

        init = (jnp.asarray(0.0, b.dtype), p_gn, p_gn_norm, 0)
        _alpha, p, p_norm, _i = lax.while_loop(cond_fn, body_fn, init)
        # Shrink onto the boundary only: lengthening a safeguard step can raise the model
        return p * jnp.minimum(
            1.0, Delta / jnp.maximum(p_norm, jnp.finfo(p.dtype).tiny)
        )

    return lax.cond(p_gn_norm <= Delta, lambda: p_gn, boundary_step)


@jit
def _solve_tr_subproblem_cg(
    J: jnp.ndarray,
    f: jnp.ndarray,
    d: jnp.ndarray,
    Delta: float,
    alpha: float = 0.0,
    tol: float = DEFAULT_TOLERANCE,
) -> jnp.ndarray:
    """Solve trust region subproblem using conjugate gradient."""
    del alpha  # boundary damping is solved for each call; see _cg_trust_region_step
    return _cg_trust_region_step(J * d[None, :], f, Delta, tol)


@jit
def _solve_tr_subproblem_cg_bounds(
    J: jnp.ndarray,
    f: jnp.ndarray,
    d: jnp.ndarray,
    J_diag: jnp.ndarray,
    f_zeros: jnp.ndarray,
    Delta: float,
    alpha: float = 0.0,
    tol: float = DEFAULT_TOLERANCE,
) -> jnp.ndarray:
    """Solve trust region subproblem with bounds using conjugate gradient.

    ``J_diag`` is the square root of the Coleman-Li diagonal. As a vector it is
    applied matrix-free (``f_zeros``, zero by construction, is then unused); a
    square matrix is appended to the Jacobian as extra rows.
    """
    del alpha  # see _solve_tr_subproblem_cg
    J_scaled = J * d[None, :]
    if J_diag.ndim == 1:  # static shape, resolved at trace time
        return _cg_trust_region_step(J_scaled, f, Delta, tol, J_diag**2)
    J_augmented = jnp.concatenate([J_scaled, J_diag])
    f_augmented = jnp.concatenate([f, f_zeros])
    return _cg_trust_region_step(J_augmented, f_augmented, Delta, tol)


@jit
def _calculate_cost(rho: jnp.ndarray, data_mask: jnp.ndarray) -> jnp.ndarray:
    """Calculate cost: 0.5 * sum(masked rho[0])."""
    cost_array = jnp.where(data_mask, rho[0], 0)
    return LOSS_FUNCTION_COEFF * jnp.sum(cost_array)


@jit
def _check_isfinite(f_new: jnp.ndarray) -> jnp.ndarray:
    """Check if all residuals (or a scalar cost) are finite."""
    return jnp.all(jnp.isfinite(f_new))


# Fused step-acceptance scalars (A2). Positions in the vector returned by
# `accept_step_scalars`; the host reads it with a single device-to-host transfer.
ACC_FINITE = 0
ACC_REDUCTION = 1
ACC_TERM = 2
ACC_DELTA = 3
ACC_ALPHA = 4
ACC_STEP_H_NORM = 5
ACC_STEP_NORM = 6
TR_BOUNDARY_THRESHOLD = 0.95  # step counts as "on the boundary" above this fraction


@jit
def accept_step_scalars(
    f_new: jnp.ndarray,
    cost_new: jnp.ndarray,
    cost: jnp.ndarray,
    Delta: jnp.ndarray,
    alpha: jnp.ndarray,
    predicted_reduction: jnp.ndarray,
    step_h: jnp.ndarray,
    step: jnp.ndarray,
    x: jnp.ndarray,
    ftol: float,
    xtol: float,
) -> jnp.ndarray:
    """All scalar math of one trust-region attempt, as one float64 vector.

    Same formulas as the sequential path (``update_tr_radius_jax``,
    ``check_termination_jax``, alpha rescaling). The other entries are ignored by
    the host when the residuals or the trial cost are not finite (entry
    ``ACC_FINITE`` is 0), so the loss may be evaluated before the finiteness check.

    Parameters
    ----------
    f_new : jnp.ndarray
        Residuals at the trial point.
    cost_new : jnp.ndarray
        Cost at the trial point.
    cost : jnp.ndarray
        Cost at the current point.
    Delta : jnp.ndarray
        Current trust-region radius.
    alpha : jnp.ndarray
        Current ``alpha``; returned rescaled by ``Delta / Delta_new``.
    predicted_reduction : jnp.ndarray
        Cost reduction predicted by the quadratic model.
    step_h : jnp.ndarray
        Step in the scaled (hat) space; its norm is compared with ``Delta``.
    step : jnp.ndarray
        Step in parameter space; its norm enters the termination test.
    x : jnp.ndarray
        Current parameter vector.
    ftol : float
        Cost tolerance for the termination test.
    xtol : float
        Parameter tolerance for the termination test.

    Returns
    -------
    jnp.ndarray
        float64 vector indexed by the ``ACC_*`` constants: ``ACC_FINITE``
        (1 if ``f_new`` and ``cost_new`` are finite), ``ACC_REDUCTION`` (actual
        cost reduction), ``ACC_TERM`` (termination status from
        ``check_termination_jax``), ``ACC_DELTA`` (new radius), ``ACC_ALPHA``
        (rescaled ``alpha``), ``ACC_STEP_H_NORM`` and ``ACC_STEP_NORM``.
    """
    finite = jnp.all(jnp.isfinite(f_new)) & jnp.isfinite(cost_new)
    actual_reduction = cost - cost_new
    step_h_norm = jnp.linalg.norm(step_h)
    step_norm = jnp.linalg.norm(step)
    Delta_new, ratio = update_tr_radius_jax(
        Delta,
        actual_reduction,
        predicted_reduction,
        step_h_norm,
        step_h_norm > TR_BOUNDARY_THRESHOLD * Delta,
    )
    term = check_termination_jax(
        actual_reduction, cost, step_norm, jnp.linalg.norm(x), ratio, ftol, xtol
    )
    raw_alpha = alpha * Delta / Delta_new
    alpha_new = jnp.where(
        Delta_new > 0,
        jnp.minimum(jnp.where(jnp.isfinite(raw_alpha), raw_alpha, 1e30), 1e30),
        alpha,
    )
    return jnp.stack(
        [
            finite,
            actual_reduction,
            term,
            Delta_new,
            alpha_new,
            step_h_norm,
            step_norm,
        ]
    ).astype(jnp.float64)


# ---------------------------------------------------------------------------
# Python wrappers for SVD with GPU/CPU fallback (can't be fully JIT-compiled)
# ---------------------------------------------------------------------------


def _svd_no_bounds_on_host(
    J: jnp.ndarray,
    d: jnp.ndarray,
    f: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """``_svd_no_bounds_jit`` with the SVD on the CPU device (A3).

    ``J_h`` stays on ``J``'s device; ``s``, ``V``, ``uf`` are returned there (they feed
    jitted solves, and committed arrays on two devices cannot mix). ``U`` stays on the
    host: no caller reads it.
    """
    (dev,) = J.devices()
    J_h = J * d
    host = device_policy.host_device()
    U, s, V, uf = _svd_hat_jit(jax.device_put(J_h, host), jax.device_put(f, host))
    s, V, uf = jax.device_put((s, V, uf), dev)
    return J_h, U, s, V, uf


def _on_device_of(J: jnp.ndarray, *arrays):
    """Move fallback factors back to ``J``'s device (committed arrays cannot mix)."""
    devices = J.devices()
    if len(devices) != 1:
        return arrays
    return jax.device_put(arrays, next(iter(devices)))


def _svd_no_bounds(
    J: jnp.ndarray,
    d: jnp.ndarray,
    f: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compute SVD of J in hat space (unbounded variant) with GPU fallback."""
    try:
        result = (
            _svd_no_bounds_on_host(J, d, f)
            if device_policy.use_host_svd_for(J)
            else None
        )
        if result is None:
            result = _svd_no_bounds_jit(J, d, f)
        # Force materialization so an async GPU/cuSolver failure is raised HERE,
        # inside this try, rather than later at a downstream blocking op where it
        # would bypass the CPU fallback below.
        jax.block_until_ready(result)
        return result
    except Exception as e:
        if is_gpu_error(e):
            J_h = J * d
            U, s, V = _on_device_of(
                J, *compute_svd_with_fallback(J_h, full_matrices=False)
            )
            uf = U.T.dot(f)
            return J_h, U, s, V, uf
        raise


def _svd_bounds(
    f: jnp.ndarray,
    J: jnp.ndarray,
    d: jnp.ndarray,
    J_diag: jnp.ndarray,
    f_zeros: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compute SVD of J in hat space (bounded variant) with GPU fallback."""
    try:
        result = _svd_bounds_jit(f, J, d, J_diag, f_zeros)
        # Force materialization so an async GPU/cuSolver failure is raised HERE,
        # inside this try, rather than later at a downstream blocking op where it
        # would bypass the CPU fallback below.
        jax.block_until_ready(result)
        return result
    except Exception as e:
        if is_gpu_error(e):
            J_h = J * d
            J_augmented = jnp.concatenate([J_h, J_diag])
            f_augmented = jnp.concatenate([f, f_zeros])
            U, s, V = _on_device_of(
                J, *compute_svd_with_fallback(J_augmented, full_matrices=False)
            )
            uf = U.T.dot(f_augmented)
            return J_h, U, s, V, uf
        raise


# ---------------------------------------------------------------------------
# Class interface (backward-compatible, delegates to module-level singletons)
# ---------------------------------------------------------------------------


class TrustRegionJITFunctions:
    """JIT-compiled functions for Trust Region Reflective optimization algorithm.

    All JIT functions are module-level singletons to prevent XLA compilation cache
    bloat. Each function is compiled once per unique input shape, shared across all
    TrustRegionJITFunctions instances.

    Core Operations
    ---------------
    - **Gradient Computation**: JAX-accelerated gradient calculation using J^T * f
    - **SVD Decomposition**: Singular value decomposition for trust region subproblems
    - **Conjugate Gradient**: Iterative solver for large-scale problems
    - **Cost Function Evaluation**: Loss function computation with masking support
    - **Hat Space Transformation**: Scaled variable transformations for bounds handling

    Performance Characteristics
    ---------------------------
    - **Small Problems**: Direct SVD solution O(mn^2 + n^3)
    - **Large Problems**: CG iteration O(k*mn) where k is iteration count
    - **GPU Memory**: Module-level singletons prevent per-instance recompilation
    - **Numerical Stability**: Double precision arithmetic with condition monitoring
    """

    def __init__(self):
        """Bind module-level JIT singletons to instance attributes."""
        self.default_loss_func = _default_loss_func
        self.compute_grad = _compute_grad
        self.compute_grad_hat = _compute_grad_hat
        self.svd_no_bounds = _svd_no_bounds
        self.svd_bounds = _svd_bounds
        self.conjugate_gradient_solve = _conjugate_gradient_solve
        self.solve_tr_subproblem_cg = _solve_tr_subproblem_cg
        self.solve_tr_subproblem_cg_bounds = _solve_tr_subproblem_cg_bounds
        self.calculate_cost = _calculate_cost
        self.check_isfinite = _check_isfinite
