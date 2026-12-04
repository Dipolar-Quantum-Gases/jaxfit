"""Parameter covariance from a Jacobian (SVD) or from the normal matrix (eigh).

Two bodies, originally ``CurveFit._compute_covariance`` and
``exact_lm.compute_covariance``. Their rank cutoffs deliberately differ and are NOT
unified: ``eps * max(n_eff, p) * s0`` on the singular values of the column-equilibrated
Jacobian versus
``p * eps * lambda_max`` on the eigenvalues of ``H = J^T J``.

Both take ``cost = 0.5 * sum(r^2)`` (``OptimizeResult.cost``) and apply the factor 2
once, internally: ``pcov = pinv * 2 * cost / (n_eff - p)`` unless ``absolute_sigma``.
Both return ``(pcov, fallback_fired)``; ``fallback_fired`` is True when the all-``inf``
fallback was used (and an ``OptimizeWarning`` emitted).
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Callable
from contextvars import ContextVar
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg
from scipy.sparse.csgraph import connected_components

from nlsq.result import OptimizeWarning
from nlsq.utils.logging import get_logger

_logger = get_logger("curve_fit")


@jax.jit
def _column_norms(J: Any) -> Any:
    """Column 2-norms of ``J``, on ``J``'s own device (max-scaled: no over/underflow).

    Only ``p`` scalars leave the device. Reducing a GPU ``J`` on the host copies all of
    it: measured 45.8 ms on the host against 0.9 ms here for a 1M x 3 float64 ``J``.
    """
    col_max = jnp.max(jnp.abs(J), axis=0, initial=0.0)
    return col_max * jnp.linalg.norm(J / jnp.where(col_max > 0, col_max, 1.0), axis=0)


def _column_norms_host(J: np.ndarray) -> np.ndarray:
    """``_column_norms`` in NumPy float64 (a jitted call would narrow to float32)."""
    with np.errstate(invalid="ignore"):
        col_max = np.max(np.abs(J), axis=0, initial=0.0)
        return col_max * np.linalg.norm(J / np.where(col_max > 0, col_max, 1.0), axis=0)


COND_WARN = 1e4  # warn when sqrt(cond(H)), the cond(J) estimate, exceeds this
# warnings point at the user's call site, whether exact_lm_fit or curve_fit_large was called
_NLSQ_DIR = (os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep,)

# multi-start filters its starts' warnings: it collects this one to repeat the winner's
rank_warning_sink: ContextVar[list[str] | None] = ContextVar(
    "nlsq_rank_warning_sink", default=None
)


# A rank-deficient pcov is rebuilt from r independent columns of J (pivoted QR of the
# equilibrated J): J = J_free @ B with B = [I_r, B_dep], and pinv(J^T J) = G G^T with
# G = B^+ F and F F^T = (J_free^T J_free)^-1. Working from B keeps exact dependencies
# exact; an SVD null space carries ~eps * s_1 / s_r noise that small column norms
# amplify without limit. G G^T is returned only if (otherwise all-inf plus a warning)
# (0) eps * s_1 / s_r (the retained equilibrated spectrum) and eps * kappa (kappa = max/min
#     norm of the nonzero columns) are <= _CONDITION_TOL: beyond the latter B^+ itself
#     is computed inaccurately, which (1) cannot see, and
# (1) no entry moves by more than _ACCURACY * sqrt(X_ii X_jj)
#     - when J loses what the rank cutoff discards (its component along the discarded
#       right singular vectors), which changes J_free and the dependency, or
#     - when B_dep is corrected by the residual J_dep - J_free @ B_dep, or additionally
#       perturbed at the rounding level of J (_PROBE_DRAWS seeded Gaussian draws: a
#       sampled check, not a bound).
_ACCURACY = 1e-4
_CONDITION_TOL = 1e-5
_NOISE_ULPS = 64.0  # smaller entries of the equilibrated dependency are QR rounding
_PROBE_ULPS = 4.0
_PROBE_DRAWS = 4


def _exact_multiple(x: np.ndarray, b: float, y: np.ndarray) -> bool:
    """Whether ``y == b * x`` holds exactly, not merely after rounding.

    Conservative: an overflowing or nonzero subnormal product counts as inexact.
    """

    def odd(v):  # odd part of the 53-bit significand (0 for 0)
        i = np.abs(np.ldexp(np.frexp(v)[0], 53)).astype(np.int64)
        return (i // np.maximum(i & -i, 1)).astype(np.float64)

    with np.errstate(over="ignore", under="ignore"):
        product = b * x
    # a product of odd integers is representable iff it is below 2**53
    return bool(
        np.array_equal(product, y)
        and np.isfinite(product).all()
        and np.all((np.abs(product) >= np.finfo(np.float64).tiny) | (x == 0) | (b == 0))
        and np.all(odd(x) * odd(b) < 2.0**53)
    )


def _solve_dependencies(
    J_free: np.ndarray,
    J_dep: np.ndarray,
    support: np.ndarray,
    D_free: np.ndarray,
    D_dep: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """``(B_dep, exact)`` with ``J_dep ~= J_free @ B_dep``, column by column.

    ``support[:, j]`` marks the independent columns in the dependency of column ``j``.
    ``exact[j]`` is ``True`` if that column is an exact multiple of a single one.
    """
    B_dep = np.zeros(support.shape)
    exact = np.zeros(J_dep.shape[1], dtype=bool)
    for j in range(J_dep.shape[1]):
        on = np.flatnonzero(support[:, j])
        if on.size == 1:
            i = on[0]
            row = np.argmax(np.abs(J_free[:, i]))
            B_dep[i, j] = J_dep[row, j] / J_free[row, i]
            exact[j] = _exact_multiple(J_free[:, i], B_dep[i, j], J_dep[:, j])
        elif on.size:
            coef = np.linalg.lstsq(
                J_free[:, on] / D_free[on], J_dep[:, j] / D_dep[j], rcond=None
            )[0]
            B_dep[on, j] = coef / D_free[on] * D_dep[j]
    return B_dep, exact


def _min_norm_factor(B_dep: np.ndarray, F: np.ndarray) -> np.ndarray:
    """``B^+ F`` for ``B = [I_r, B_dep]``, rows ordered like the columns of ``B``.

    Groups of columns that share no dependency are solved separately: one QR over all
    of them leaks the rounding error of a large variance into an unrelated small one.
    """
    r, k = B_dep.shape
    link = B_dep != 0
    n_groups, group = connected_components(
        (link @ link.T).astype(float), directed=False
    )
    G = np.zeros((r + k, r))
    for g in range(n_groups):
        free = np.flatnonzero(group == g)
        dep = np.flatnonzero(link[free].any(axis=0))
        if dep.size == 0:
            G[free] = F[free]
            continue
        A = np.hstack([np.eye(free.size), B_dep[np.ix_(free, dep)]]).T
        # sorted rows plus column pivoting keep the QR accurate for graded rows
        rows = np.argsort(-np.abs(A).max(axis=1), kind="stable")
        Q, R, cols = scipy.linalg.qr(
            A[rows], mode="economic", pivoting=True, check_finite=False
        )
        members = np.concatenate([free, r + dep])
        G[members[rows]] = Q @ scipy.linalg.solve_triangular(
            R, F[free][cols], trans="T", check_finite=False
        )
    return G


def _rank_deficient_factors(
    J: Any,
    s: np.ndarray,
    VT: np.ndarray,
    VT_null: np.ndarray,
    col_norm: np.ndarray,
    zero_cols: np.ndarray,
    eps: float,
) -> tuple[np.ndarray, bool]:
    """``G.T`` with ``pinv(J^T J) = G G^T``, and whether it is unresolvable.

    ``s, VT`` are the retained singular triplets of the equilibrated ``J`` and fix the
    rank ``r = len(s)``; ``VT_null`` holds the discarded right singular vectors. The covariance itself comes from ``J`` (see ``_ACCURACY``).
    Exactly zero Jacobian columns are structural: their row and column of ``pcov`` are
    exactly 0. A dependent column that is an exact multiple of one independent column
    carries no residual and is only perturbed in its coefficient.
    """
    r, p = len(s), VT.shape[1]
    nz = np.flatnonzero(~zero_cols)
    factors = np.zeros((r, p))
    if not eps * (s[0] / s[-1]) <= _CONDITION_TOL:  # also catches NaN
        return factors, True
    if r == nz.size:  # only the zero columns are dependent
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            factors[:, nz] = VT[:, nz] / s[:, None] / col_norm[nz]
        return factors, False
    D = col_norm[nz]
    with np.errstate(over="ignore"):
        spread = eps * (D.max() / D.min())
    if not spread <= _CONDITION_TOL:
        return factors, True

    J = np.asarray(J, dtype=np.float64)[:, nz]
    J_eq = J / D
    _, R, piv = scipy.linalg.qr(
        np.linalg.qr(J_eq, mode="r"), mode="economic", pivoting=True
    )
    free, dep = piv[:r], piv[r:]
    R11, R12 = R[:r, :r], R[:r, r:]
    if not np.all(np.diag(R11) != 0):
        return factors, True

    def solve(A, b, trans="N"):
        return scipy.linalg.solve_triangular(A, b, trans=trans, check_finite=False)

    # equilibrated dependency J_eq[:, dep] = J_eq[:, free] @ Z, up to QR rounding
    noise = (
        _NOISE_ULPS
        * eps
        * np.outer(
            np.linalg.norm(solve(R11, np.eye(r)), axis=1),
            np.maximum(np.linalg.norm(R12, axis=0), 1.0),
        )
    )
    support = np.abs(solve(R11, R12)) > noise

    try:
        # re-solve each dependency on its support, in the original coordinates
        J_free, J_dep = J[:, free], J[:, dep]
        with np.errstate(all="ignore"):
            B_dep, exact = _solve_dependencies(J_free, J_dep, support, D[free], D[dep])
            Q_free, R_free = np.linalg.qr(J_eq[:, free])
            F = solve(R_free, np.eye(r)) / D[free][:, None]

            def factor(B_d, F):  # the minimum-norm solution G of B G = F
                G = np.empty((nz.size, r))
                G[piv] = _min_norm_factor(B_d, F)
                return G

            G = factor(B_dep, F)
            X = G @ G.T
            d = np.sqrt(np.diag(X))
            # Parameters with zero (underflowed) variance have no scale to compare against.
            used = d > 0
            if not (np.isfinite(X).all() and used.any()):
                return factors, True
            allowed = _ACCURACY * np.outer(d[used], d[used])

            def close(G1):
                dev = np.abs(G1 @ G1.T - X)[np.ix_(used, used)]
                return bool(np.all(dev <= allowed))  # False for NaN

            def stable(residual, B_d):
                return close(factor(B_d + F @ (Q_free.T @ residual), F))

            residual = J_dep - J_free @ B_dep
            magnitude = np.abs(J_dep) + np.abs(J_free) @ np.abs(B_dep)
            residual[:, exact] = 0.0
            magnitude[:, exact] = 0.0
            ok = stable(residual, B_dep)
            if (
                ok
            ):  # the rank-r J: what the cutoff discards is removed from every column
                null = VT_null[:, nz]
                cut = (J_eq @ null.T) @ null
                # rounding-level components are the draws' job (exact columns stay exact)
                cut[:, np.linalg.norm(cut, axis=0) <= _NOISE_ULPS * eps] = 0.0
                cut *= D
                J_cut = J_free - cut[:, free]
                Q_cut, R_cut = np.linalg.qr(J_cut / D[free])
                F_cut = solve(R_cut, np.eye(r)) / D[free][:, None]
                B_cut = B_dep + F_cut @ (
                    Q_cut.T @ (J_dep - cut[:, dep] - J_cut @ B_dep)
                )
                ok = close(factor(B_cut, F_cut))
            rng = np.random.default_rng(0)
            amp = _PROBE_ULPS * eps
            for _ in range(_PROBE_DRAWS):
                if not ok:
                    break
                coef_noise = np.where(
                    exact, amp * rng.standard_normal(B_dep.shape), 0.0
                )
                data_noise = amp * magnitude * rng.standard_normal(magnitude.shape)
                ok = stable(residual + data_noise, B_dep * (1.0 + coef_noise))
    except np.linalg.LinAlgError:  # a factor became singular: not resolvable
        return factors, True

    factors[:, nz] = G.T
    return factors, not ok


def _numpy_svd(J: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Host float64 ``(s, VT)`` of ``J``, via QR as in ``CurveFit.covariance_svd``."""
    if not np.all(np.isfinite(J)):  # LAPACK raises; the JAX path yields NaN s
        k = min(J.shape)
        return np.full(k, np.nan), np.full((k, J.shape[1]), np.nan)
    _, s, VT = np.linalg.svd(np.linalg.qr(J, mode="r"), full_matrices=False)
    return s, VT


def _working_precision(J: Any, svd: Callable) -> tuple[Any, Callable, float]:
    """``(J, svd, eps)`` at float64 precision, or the widest JAX allows.

    A narrower J (float32) is upcast, its entries taken as exact: a float32 SVD has
    ~1e-7 roundoff that the float64 rank cutoff and acceptance checks would read as
    identifiable directions. With JAX x64 off a float64 J would be narrowed by the
    injected (JAX) SVD, so it is decomposed on the host in NumPy float64 instead.
    float64 inputs with x64 on pass through untouched.
    """
    wide = np.promote_types(J.dtype, np.float64)
    work = jax.dtypes.canonicalize_dtype(wide)
    if work != wide:
        return np.asarray(J, dtype=wide), _numpy_svd, float(np.finfo(wide).eps)
    if J.dtype != work:
        J = np.asarray(J, dtype=work)  # host widening: a device cast flushes subnormals
    return J, svd, float(np.finfo(work).eps)


def pcov_from_jacobian(
    J: Any,
    cost: float,
    n_eff: int,
    p: int,
    absolute_sigma: bool,
    svd: Callable[[Any], tuple[Any, Any]],
    logger: Any = None,
) -> tuple[np.ndarray, bool]:
    """Covariance from the SVD of ``J`` (Moore-Penrose, as ``scipy.optimize.curve_fit``).

    ``svd(J_eq) -> (s, VT)`` is injected so ``CurveFit.covariance_svd`` stays the hook;
    it is called on ``J_eq = J / column_norms`` (columns equilibrated to unit norm) and
    ``pcov`` is scaled back afterwards. ``n_eff`` is the true data count (``J`` may carry
    padded rows); it sets the singular-value cutoff
    ``eps * max(n_eff, J.shape[1]) * s[0]`` on the equilibrated ``s`` and the degrees of
    freedom ``n_eff - p``. When that cutoff finds ``J`` rank-deficient, ``pcov`` is the
    Moore-Penrose inverse in the original coordinates (``pinv(J.T @ J)``), rebuilt
    from independent columns of ``J`` and the linear dependency of the others. If that
    matrix fails the checks of ``_rank_deficient_factors`` it is not trusted:
    all-``inf`` with an ``OptimizeWarning`` instead. Fallback messages go to ``logger`` (default: the
    ``curve_fit`` module logger; ``CurveFit`` passes ``self.logger``). The warning is
    attributed to the first frame outside ``nlsq/``.

    Parameters
    ----------
    J : array_like, shape (m, p)
        Jacobian at the solution; ``m`` may include padded rows.
    cost : float
        Cost at the solution. With ``absolute_sigma=False`` the covariance is
        scaled by ``2 * cost / (n_eff - p)``.
    n_eff : int
        True number of data points (excluding padding).
    p : int
        Number of fit parameters.
    absolute_sigma : bool
        If ``True``, the covariance is not scaled by the residual variance.
    svd : callable
        ``svd(J_eq) -> (s, VT)``, returning the singular values and right
        singular vectors of the column-equilibrated Jacobian.
    logger : optional
        Logger for fallback messages; the module logger if ``None``.

    Returns
    -------
    pcov : ndarray, shape (p, p)
        Parameter covariance; all ``inf`` when it cannot be estimated. Exception:
        with ``absolute_sigma=False`` and a non-finite ``cost``, the scaled
        NaN/inf result is returned as is, without a warning.
    warn_cov : bool
        ``True`` if the all-``inf`` fallback was used (an ``OptimizeWarning``
        was emitted).
    """
    # Equilibrate columns to unit norm before the SVD so the rank cutoff sees
    # identifiability, not parameter units (x in 1e8 units made one direction look
    # "dropped" and its variance collapse); pcov is scaled back below. Departs from
    # SciPy's unscaled cutoff on purpose. Zero columns are left unscaled; if any
    # column norm is non-finite, no column is scaled.
    J, svd, eps = _working_precision(J, svd)
    col_norm = np.asarray(
        _column_norms_host(J) if svd is _numpy_svd else _column_norms(J)
    )
    if not np.all(np.isfinite(col_norm)):
        col_norm = np.ones_like(col_norm)
    zero_cols = col_norm == 0
    col_norm = np.where(zero_cols, 1.0, col_norm)
    # Do Moore-Penrose inverse discarding zero singular values
    outputs = svd(J / col_norm)
    # Convert JAX arrays to NumPy more efficiently using np.asarray
    s, VT = (np.asarray(output) for output in outputs)
    s = s.astype(np.result_type(s.dtype, np.float64), copy=False)

    n_params = J.shape[1]
    # NaN/Inf in J (e.g. a numerically unstable model at the solution)
    # propagates into s via SVD; without this check, the threshold below is
    # NaN and `s > threshold` is all-False, silently producing a deceptive
    # all-ZERO pcov (reads as "perfectly determined") instead of the correct
    # all-inf fallback.
    singular = len(s) == 0 or not np.all(np.isfinite(s))
    if not singular:
        # Use n_eff (true data count) not J.shape[0] (may be padded) for
        # the threshold, so padding doesn't cause over-aggressive SV truncation.
        threshold = eps * max(n_eff, J.shape[1]) * s[0]
        valid_mask = s > threshold
        s = s[valid_mask]
        VT_null = VT[~valid_mask]
        VT = VT[valid_mask]
        singular = len(s) == 0

    rank_deficient = not singular and len(s) < n_params
    unresolved = False
    if rank_deficient:
        # A pseudo-inverse is not invariant under the column equilibration, so the
        # equilibrated SVD only DETECTS the rank; pinv(J^T J) is rebuilt from J.
        VT, unresolved = _rank_deficient_factors(
            J, s, VT, VT_null, col_norm, zero_cols, eps
        )
        s = np.ones_like(s)
        col_norm = np.ones_like(col_norm)
        singular = unresolved
    warn_cov = False
    if singular:
        pcov = np.full((n_params, n_params), np.inf)
        warn_cov = True
        reason = "unresolved_rank_deficiency" if unresolved else "singular_jacobian"
    else:
        scaled_cost = (
            not absolute_sigma and n_eff > p and np.isfinite(cost) and cost >= 0
        )
        with np.errstate(all="ignore"):
            if scaled_cost:
                scale = np.sqrt(cost) * np.sqrt(2.0 / (n_eff - p))
                scaled = (VT * scale) / s[:, None]
            else:
                scaled = VT / s[:, None]
            scaled = scaled / col_norm  # undo the equilibration before squaring
            pcov = scaled.T @ scaled
        reason = None
        if not absolute_sigma:
            if n_eff > p:
                if cost < 0:  # negative variances are meaningless
                    pcov.fill(np.inf)
                    warn_cov = True
                    reason = "negative_cost"
                elif not scaled_cost:
                    with np.errstate(over="ignore", invalid="ignore"):
                        pcov = pcov * (2 * cost / (n_eff - p))
            else:
                pcov.fill(np.inf)
                warn_cov = True
                reason = "insufficient_data"
        # A non-finite cost with relative sigma keeps NaN/inf pcov, no warning: pinned
        # by tests/core/test_covariance_characterization.py (deliberate site difference).
        if (
            not warn_cov
            and (absolute_sigma or np.isfinite(cost))
            and not np.isfinite(pcov).all()
        ):
            pcov.fill(np.inf)
            warn_cov = True
            reason = "nonfinite_covariance"

    if rank_deficient:
        # Pseudo-inverse (SciPy-trf compatible) gives zero variance along the
        # null space, so unidentifiable parameters would read as known exactly.
        rank_msg = _rank_deficient_message(len(s), n_params)
        if (sink := rank_warning_sink.get()) is not None:
            sink.append(rank_msg)
        (_logger if logger is None else logger).warning(
            rank_msg, reason="rank_deficient"
        )
        warnings.warn(rank_msg, OptimizeWarning, skip_file_prefixes=_NLSQ_DIR)

    if unresolved:
        unresolved_msg = (
            "The rank-deficient covariance cannot be resolved in the original parameter "
            f"coordinates to {_ACCURACY:.0e}: the linear dependency between the Jacobian columns is "
            "not determined precisely enough at rounding level (nearly collinear "
            "columns or very different column norms); remove the redundant "
            "parameters or rescale them"
        )
        (_logger if logger is None else logger).warning(
            unresolved_msg, reason="unresolved_rank_deficiency"
        )
        warnings.warn(unresolved_msg, OptimizeWarning, skip_file_prefixes=_NLSQ_DIR)

    if warn_cov:
        (_logger if logger is None else logger).warning(
            "Covariance could not be estimated", reason=reason
        )
        warnings.warn(
            "Covariance of the parameters could not be estimated",
            OptimizeWarning,
            skip_file_prefixes=_NLSQ_DIR,
        )

    return pcov, warn_cov


def _rank_deficient_message(rank: int, n_params: int) -> str:
    return (
        f"Jacobian is rank-deficient (rank {rank} < {n_params} parameters); "
        "some parameters are not identifiable and their reported "
        "uncertainty is not meaningful"
    )


def warn_not_estimated() -> None:
    """Emit the all-``inf`` fallback ``OptimizeWarning``, attributed to the user's call site."""
    warnings.warn(
        "Covariance of the parameters could not be estimated",
        OptimizeWarning,
        skip_file_prefixes=_NLSQ_DIR,
    )


def _power_of_two_scale(H: np.ndarray) -> float:
    """A power of two ``s`` with ``max|H/s| < 2``: scaling is exact, and ``H + H.T`` of
    ``H/s`` cannot overflow (it would for ``|H| > 1e308 / 2``)."""
    top = np.max(np.abs(H))
    return float(np.ldexp(1.0, int(np.frexp(top)[1]) - 1)) if top > 0 else 1.0


def normal_condition(H: np.ndarray) -> float:
    """``sqrt(lambda_max / lambda_min)`` of symmetric ``H = J^T J``, the ``cond(J)`` estimate.

    Overflow-safe (eigenvalues of the power-of-two scaled ``H``). ``inf`` when ``H`` is
    non-finite or ``lambda_min <= 0``.

    Parameters
    ----------
    H : ndarray, shape (p, p)
        Symmetric normal matrix ``J^T J``.

    Returns
    -------
    float
        ``sqrt(lambda_max / lambda_min)``, or ``inf`` if ``H`` is non-finite
        or its smallest eigenvalue is not positive.
    """
    H = np.asarray(H, dtype=np.float64)
    if not np.isfinite(H).all():
        return np.inf
    Hs = H / _power_of_two_scale(H)
    w = np.linalg.eigvalsh((Hs + Hs.T) / 2)  # ascending
    if w[0] <= 0:
        return np.inf
    with np.errstate(over="ignore"):  # the ratio may overflow to inf
        return float(np.sqrt(w[-1] / w[0]))


def pcov_from_normal(
    H: np.ndarray,
    cost: float,
    n_eff: int,
    p: int,
    absolute_sigma: bool,
    cond_warn: bool = True,
) -> tuple[np.ndarray, bool]:
    """Covariance from ``H = J^T J`` with the ``nlsq.curve_fit`` contract.

    Inverse over the eigen-directions of the Jacobi-equilibrated ``H`` (unit diagonal,
    so independent of parameter units) when that matrix is full rank; otherwise the
    pseudo-inverse of ``H`` itself over ``lambda_i > p*eps*lambda_max`` (dropped
    directions give zero rows and columns), scaled by ``2*cost/(n_eff-p)`` unless
    ``absolute_sigma``. All-``inf`` with an :class:`OptimizeWarning` if no direction
    survives, any value is non-finite, or ``n_eff <= p`` without ``absolute_sigma``.
    A ``UserWarning`` is emitted when ``sqrt(cond(H)) > COND_WARN`` unless
    ``cond_warn`` is False (the hybrid optimizer, whose callers never got that warning).

    Parameters
    ----------
    H : ndarray, shape (p, p)
        Symmetric normal matrix ``J^T J``.
    cost : float
        Cost at the solution; used for the ``2 * cost / (n_eff - p)`` scaling.
    n_eff : int
        True number of data points.
    p : int
        Number of fit parameters.
    absolute_sigma : bool
        If ``True``, the covariance is not scaled by the residual variance.
    cond_warn : bool, optional
        Emit the ill-conditioning ``UserWarning``. Default ``True``.

    Returns
    -------
    pcov : ndarray, shape (p, p)
        Parameter covariance; all ``inf`` when it cannot be estimated.
    fired : bool
        ``True`` if the result contains ``inf`` (the all-``inf`` fallback) and
        the "could not be estimated" ``OptimizeWarning`` was emitted.
    """
    n = n_eff
    H = np.asarray(H, dtype=np.float64)
    pcov = np.full((p, p), np.inf)
    if np.isfinite(H).all():
        s = _power_of_two_scale(H)
        Hs = H / s
        # Jacobi-equilibrate so the rank cutoff sees identifiability, not parameter units
        # (columns of J in 1e9 units made well-determined directions look "dropped").
        # Divide by d twice (not by outer(d, d): denormal-safe); skip when the diagonal
        # is already within 1e8 (d within 1e4), keeping the cutoff exact for mild scales.
        dg = np.diag(Hs)
        d = np.sqrt(np.where(dg > 0, dg, 1.0))
        if d.max() <= 1e4 * d.min():
            d = np.ones_like(d)

        def _eig(dvec):
            Hn = (Hs / dvec[:, None]) / dvec[None, :]
            w, V = np.linalg.eigh((Hn + Hn.T) / 2)  # ascending
            return w, V, w > p * np.finfo(np.float64).eps * w[-1]

        w, V, keep = _eig(d)
        if not keep.all() and np.any(d != 1.0):
            # Rank-deficient even after equilibration: a pseudo-inverse is not
            # congruence-invariant (scaling changes its null space), so use the
            # unscaled Moore-Penrose semantics.
            d = np.ones_like(d)
            w, V, keep = _eig(d)
        if keep.any():
            if not keep.all():
                # same warning as pcov_from_jacobian: the pseudo-inverse gives zero
                # variance along dropped directions, which would read as "known exactly"
                warnings.warn(
                    _rank_deficient_message(int(keep.sum()), p),
                    OptimizeWarning,
                    skip_file_prefixes=_NLSQ_DIR,
                )
            if cond_warn and normal_condition(H) > COND_WARN:
                warnings.warn(
                    f"normal-equation Hessian is ill-conditioned (sqrt(cond(H)) > "
                    f"{COND_WARN:.0e}); the covariance may be inaccurate and the "
                    "parameters may stop short of the optimum: check the result",
                    UserWarning,
                    skip_file_prefixes=_NLSQ_DIR,
                )
            # pinv of H = D^-1 (pinv of Hn) D^-1
            Vk = V[:, keep] / d[:, None]
            # overflow is caught below as all-inf + OptimizeWarning; silence numpy's own
            with np.errstate(over="ignore", invalid="ignore"):
                if absolute_sigma:
                    # undo the scale on the factor, not on the product: Vk Vk^T can
                    # overflow although the covariance itself is representable
                    scaled = Vk / np.sqrt(w[keep]) / np.sqrt(s)
                    pcov = scaled @ scaled.T
                elif n > p:
                    if np.isfinite(cost) and cost >= 0:
                        scaled = Vk * (np.sqrt(cost) * np.sqrt(2.0 / (n - p)))
                        scaled = scaled / np.sqrt(w[keep]) / np.sqrt(s)
                        pcov = scaled @ scaled.T
                    # else: a negative or non-finite cost stays all-inf (fired below)
    if not np.isfinite(pcov).all():
        pcov = np.full((p, p), np.inf)
    fired = bool(np.isinf(pcov).any())
    if fired:
        warn_not_estimated()
    return pcov, fired
