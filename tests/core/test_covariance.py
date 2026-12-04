"""Unit tests for the shared covariance helpers (``nlsq.core.covariance``).

Behavior preservation against the old call sites is pinned by
``test_covariance_characterization.py``; these tests cover the helpers' own contract.
"""

from __future__ import annotations

import contextlib
import itertools
import warnings
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from nlsq.core import minpack
from nlsq.core.covariance import pcov_from_jacobian, pcov_from_normal
from nlsq.core.minpack import CurveFit, _covariance_svd
from nlsq.result import OptimizeWarning
from nlsq.streaming import exact_lm

N = 12
X = np.linspace(0.0, 3.0, N)
COST = 0.0002887827887097562  # 0.5 * sum(r^2)


def _jac():
    e = np.exp(-1.3 * X)
    return np.stack([e, -2.0 * X * e], axis=1)


def _svd(J):
    _, s, VT = np.linalg.svd(J, full_matrices=False)
    return s, VT


def _J_pcov(J, cost, n, p, absolute_sigma):
    return pcov_from_jacobian(J, cost, n, p, absolute_sigma, _svd)


def _H_pcov(J, cost, n, p, absolute_sigma):
    return pcov_from_normal(J.T @ J, cost, n, p, absolute_sigma)


FUNCS = [pytest.param(_J_pcov, id="jacobian"), pytest.param(_H_pcov, id="normal")]


def test_jacobian_and_normal_agree_when_well_conditioned():
    J = _jac()
    for absolute_sigma in (False, True):
        a, fa = _J_pcov(J, COST, N, 2, absolute_sigma)
        b, fb = _H_pcov(J, COST, N, 2, absolute_sigma)
        np.testing.assert_allclose(a, b, rtol=1e-8, atol=0)
        assert not fa
        assert not fb


@pytest.mark.parametrize(
    "h,cost,expected",
    [
        (1.0, 1e308, (1e308 / 3) * 2),
        (1e-300, 1e-300, 2 / 3),
        (1e300, 1e300, 2 / 3),
        (np.nextafter(0.0, 1.0), np.nextafter(0.0, 1.0), 2 / 3),
        (1e-300, 0.0, 0.0),
        (1e300, 0.0, 0.0),
    ],
)
def test_normal_relative_covariance_avoids_intermediate_overflow(h, cost, expected):
    pcov, fired = pcov_from_normal(np.array([[h]]), cost, 4, 1, False)
    assert not fired
    assert pcov[0, 0] == pytest.approx(expected, rel=1e-12, abs=0)


@pytest.mark.parametrize("absolute_sigma", [False, True])
def test_normal_covariance_is_invariant_to_parameter_units(absolute_sigma):
    """Rescaling a Jacobian column rescales pcov and must not drop directions."""
    rng = np.random.default_rng(0)
    J = rng.normal(size=(50, 3))
    scale = np.array([1.0, 1e9, 1.0])
    ref, _ = _H_pcov(J, 1.3, 50, 3, absolute_sigma)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # ill-conditioned H warning
        got, fired = _H_pcov(J * scale, 1.3, 50, 3, absolute_sigma)
        jac, _ = _J_pcov(J * scale, 1.3, 50, 3, absolute_sigma)
    assert not fired
    np.testing.assert_allclose(got * np.outer(scale, scale), ref, rtol=1e-6, atol=0)
    np.testing.assert_allclose(got, jac, rtol=1e-6, atol=0)


def test_jacobian_covariance_handles_extreme_singular_values():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pcov, fired = _J_pcov(np.array([[1e160], [2e160]]), 1, 2, 1, True)
    assert not fired
    assert pcov[0, 0] > 0
    assert pcov[0, 0] == pytest.approx(2e-321, rel=0.01, abs=0)

    with pytest.warns(OptimizeWarning):
        pcov, fired = _J_pcov(np.array([[1e-200], [2e-200]]), 1, 2, 1, True)
    assert fired
    assert np.isinf(pcov).all()


def test_float32_jacobian_covariance_does_not_overflow_float64():
    J = np.array([[1e-20], [2e-20]], dtype=np.float32)
    fit = CurveFit()
    pcov, fired = fit._compute_covariance(
        SimpleNamespace(jac=J, cost=1.0), 2, np.zeros(1), True
    )
    assert not fired
    assert pcov[0, 0] == pytest.approx(2e39, rel=1e-6)


@pytest.mark.parametrize(
    ("jac_scale", "cost", "expected"),
    [
        (1e200, 5e199, 2e-201),
        (1e-200, 5e-201, 2e199),
        (1e-200, 0, 0),
        (1.0, 1.5e308, 6e307),
    ],
)
def test_relative_covariance_preserves_extreme_scale(jac_scale, cost, expected):
    pcov, fired = _J_pcov(np.array([[jac_scale], [2 * jac_scale]]), cost, 2, 1, False)
    assert not fired
    assert pcov[0, 0] == pytest.approx(expected, rel=1e-12, abs=0)


@pytest.mark.parametrize("fn", FUNCS)
def test_duplicate_column_returns_finite_pseudoinverse(fn):
    J = _jac()
    J3 = np.column_stack([J[:, 0], J[:, 0], J[:, 1]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # exact flags singular H
        pcov, fired = fn(J3, COST, N, 3, False)
    assert np.isfinite(pcov).all()
    assert not fired
    assert np.linalg.matrix_rank(pcov) == 2
    np.testing.assert_allclose(pcov @ np.array([1.0, -1.0, 0.0]), 0.0, atol=1e-12)


@pytest.mark.parametrize("fn", FUNCS)
def test_fully_degenerate_returns_inf_and_warns_once(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pcov, fired = fn(np.zeros((N, 2)), COST, N, 2, False)
    assert np.isinf(pcov).all()
    assert fired
    assert [w.category for w in caught] == [OptimizeWarning]
    assert caught[0].filename == __file__


@pytest.mark.parametrize("fn", FUNCS)
def test_absolute_sigma_skips_scaling(fn):
    J = _jac()
    scaled, _ = fn(J, COST, N, 2, False)
    absolute, _ = fn(J, COST, N, 2, True)
    np.testing.assert_allclose(scaled, absolute * (2.0 * COST / (N - 2)), rtol=1e-12)
    # cost is never read under absolute_sigma, even with n <= p
    pcov, fired = fn(J, float("nan"), 2, 2, True)
    assert np.isfinite(pcov).all()
    assert not fired


def test_exact_compute_covariance_still_returns_ndarray():
    H = _jac().T @ _jac()
    out = exact_lm.compute_covariance(H, COST, N, 2, False)
    assert isinstance(out, np.ndarray)
    np.testing.assert_array_equal(out, pcov_from_normal(H, COST, N, 2, False)[0])


class _RecordingLogger:
    def __init__(self):
        self.calls = []

    def warning(self, msg, **fields):
        self.calls.append((msg, fields))


@pytest.mark.parametrize(
    ("J", "ysize", "reason"),
    [
        (np.zeros((N, 2)), N, "singular_jacobian"),
        (_jac(), 2, "insufficient_data"),
    ],
)
def test_fallback_logs_through_instance_logger(J, ysize, reason):
    fit = CurveFit()
    fit.logger = _RecordingLogger()
    res = SimpleNamespace(jac=J, cost=COST)
    with pytest.warns(OptimizeWarning):
        pcov, warn_cov = fit._compute_covariance(res, ysize, np.zeros(2), False)
    assert warn_cov
    assert np.isinf(pcov).all()
    assert fit.logger.calls == [
        ("Covariance could not be estimated", {"reason": reason})
    ]


def test_compute_covariance_uses_instance_svd_hook():
    J = _jac()
    calls = []

    def stub(jac):
        calls.append(jac)
        return _svd(np.asarray(jac) * 2.0)  # distinguishable from the default

    fit = CurveFit()
    fit.covariance_svd = stub
    res = SimpleNamespace(jac=J, cost=COST)
    pcov, warn_cov = fit._compute_covariance(res, N, np.zeros(2), True)
    assert len(calls) == 1
    # the hook now sees the column-equilibrated Jacobian
    np.testing.assert_allclose(
        calls[0], np.asarray(J) / np.linalg.norm(np.asarray(J), axis=0)
    )
    assert not warn_cov
    np.testing.assert_allclose(pcov, _J_pcov(J, COST, N, 2, True)[0] / 4.0, rtol=1e-10)


def test_pcov_from_normal_cond_warn_switch():
    """sqrt(cond(H)) = 1e5 warns by default; cond_warn=False suppresses only that."""
    H = np.diag([1.0, 1e-10])
    with pytest.warns(UserWarning, match="ill-conditioned"):
        loud, fired = pcov_from_normal(H, COST, N, 2, False)
    assert not fired
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quiet, fired_quiet = pcov_from_normal(H, COST, N, 2, False, cond_warn=False)
    assert not fired_quiet
    np.testing.assert_array_equal(loud, quiet)
    # the fallback warning is not governed by the switch
    with pytest.warns(OptimizeWarning):
        pcov_from_normal(np.zeros((2, 2)), COST, N, 2, False, cond_warn=False)


def _svd_ref(J):
    _, s, VT = np.linalg.svd(np.asarray(J), full_matrices=False)
    return s, VT


def _rel(a, b):
    d = np.sqrt(np.outer(np.diag(b), np.diag(b)))
    return np.max(np.abs(a - b) / np.where(d > 0, d, 1.0))


@pytest.mark.parametrize("shape,rank", [((200, 3), 3), ((200, 5), 3), ((50, 3), 2)])
def test_qr_covariance_matches_svd(shape, rank):
    rng = np.random.default_rng(0)
    J = jnp.asarray(
        rng.normal(size=(shape[0], rank)) @ rng.normal(size=(rank, shape[1]))
    )
    deficient = rank < shape[1]

    def ctx():  # a fresh context per use: a pytest.warns object is single-use
        return (
            pytest.warns(OptimizeWarning, match="rank-deficient")
            if deficient
            else contextlib.nullcontext()
        )

    with ctx():
        got, _ = pcov_from_jacobian(J, 0.7, shape[0], shape[1], False, _covariance_svd)
    with ctx():
        ref, _ = pcov_from_jacobian(J, 0.7, shape[0], shape[1], False, _svd_ref)
    assert _rel(got, ref) <= 1e-12


def test_qr_covariance_wide_absolute_sigma():
    rng = np.random.default_rng(1)
    J = jnp.asarray(rng.normal(size=(2, 4)))
    with pytest.warns(OptimizeWarning, match="rank-deficient"):
        got, _ = pcov_from_jacobian(J, 0.7, 2, 4, True, _covariance_svd)
    with pytest.warns(OptimizeWarning, match="rank-deficient"):
        ref, _ = pcov_from_jacobian(J, 0.7, 2, 4, True, _svd_ref)
    assert _rel(got, ref) <= 1e-12


def test_qr_covariance_wide_relative_sigma_is_inf():
    J = jnp.asarray(np.random.default_rng(2).normal(size=(2, 4)))
    with pytest.warns(OptimizeWarning):
        got, fired = pcov_from_jacobian(J, 0.7, 2, 4, False, _covariance_svd)
    assert fired and np.all(np.isinf(got))


def test_qr_covariance_kernel_uses_r_factor(monkeypatch):
    calls, real = [], jnp.linalg.qr
    monkeypatch.setattr(
        jnp.linalg,
        "qr",
        lambda a, mode="reduced": calls.append(mode) or real(a, mode=mode),
    )
    minpack._covariance_svd_body(jnp.ones((10, 2)) + jnp.eye(10, 2))
    assert calls == ["r"]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf], ids=["nan", "+inf", "-inf"])
def test_nan_jacobian_still_gives_inf_pcov(bad):
    J = jnp.asarray(np.array([[1.0, 0.0], [bad, 1.0], [0.0, 2.0]]))
    with pytest.warns(OptimizeWarning):
        pcov, fired = pcov_from_jacobian(J, 0.5, 3, 2, False, _covariance_svd)
    assert fired and np.all(np.isinf(pcov))


def _rank_and_pcov(kernel, J, n):
    """``(rank-deficiency warned, pcov)`` of ``J`` through ``kernel``."""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        pcov, _ = pcov_from_jacobian(J, 0.7, n, J.shape[1], False, kernel)
    return any(issubclass(w.category, OptimizeWarning) for w in rec), pcov


def test_qr_covariance_all_zero_column_matches_svd():
    J = np.random.default_rng(3).normal(size=(100, 4))
    J[:, 2] = 0.0
    qr_warned, got = _rank_and_pcov(_covariance_svd, jnp.asarray(J), 100)
    ref_warned, ref = _rank_and_pcov(_svd_ref, jnp.asarray(J), 100)
    assert qr_warned and ref_warned  # same rank decision: rank 3 < 4
    np.testing.assert_array_equal(
        got[2], 0.0
    )  # the unidentifiable direction is dropped
    np.testing.assert_array_equal(got == 0.0, ref == 0.0)
    assert _rel(got, ref) <= 1e-12


def test_qr_covariance_trailing_zero_padded_rows_match_svd():
    J = np.random.default_rng(4).normal(size=(80, 3))
    padded = np.vstack([J, np.zeros((20, 3))])
    qr_warned, got = _rank_and_pcov(_covariance_svd, jnp.asarray(padded), 100)
    ref_warned, ref = _rank_and_pcov(_svd_ref, jnp.asarray(padded), 100)
    assert not qr_warned and not ref_warned  # padding does not change the rank
    assert _rel(got, ref) <= 1e-12
    # zero rows add nothing to J^T J: same pcov as the unpadded Jacobian at the same n
    _, unpadded = _rank_and_pcov(_covariance_svd, jnp.asarray(J), 100)
    assert _rel(got, unpadded) <= 1e-12


def test_pcov_from_normal_singular_h_keeps_moore_penrose_semantics():
    """Equilibration must not change the null space of a rank-deficient H."""
    H = np.array([[1.0, 1e-9], [1e-9, 1e-18]])
    pcov, _ = pcov_from_normal(H, 1.0, 10, 2, True, False)
    np.testing.assert_allclose(pcov, np.linalg.pinv(H), rtol=1e-6, atol=1e-30)


class TestColumnNorms:
    """``_column_norms`` replaced a host-side NumPy reduction that copied all of a GPU J."""

    def test_matches_numpy_and_does_not_overflow(self):
        import jax.numpy as jnp
        import numpy as np

        from nlsq.core.covariance import _column_norms

        rng = np.random.default_rng(0)
        J = rng.normal(size=(50, 4)) * np.array([1.0, 1e-8, 1e8, 1.0])
        J[:, 3] = 0.0  # zero column stays zero (the caller then leaves it unscaled)
        np.testing.assert_allclose(
            np.asarray(_column_norms(jnp.asarray(J))),
            np.linalg.norm(J, axis=0),
            rtol=1e-12,
        )
        big = np.full((4, 1), 1e200)  # a plain sum of squares would overflow
        np.testing.assert_allclose(
            np.asarray(_column_norms(jnp.asarray(big))), [2e200], rtol=1e-12
        )

    def test_numpy_input_and_nonfinite_column(self):
        """A NumPy J (the exact-LM R factor) works; a NaN column stays NaN.

        ``pcov_from_jacobian`` relies on the NaN to fall back to unscaled columns.
        """
        import numpy as np

        from nlsq.core.covariance import _column_norms

        J = np.array([[3.0, np.nan], [4.0, 1.0]])
        out = np.asarray(_column_norms(J))
        assert out[0] == pytest.approx(5.0)
        assert np.isnan(out[1])


def _structured_reference(free, B):
    """``pinv(A.T @ A)`` for ``A = free @ B`` with independent ``free`` and known ``B``."""
    norm = np.linalg.norm(free, axis=0)
    Rf = np.linalg.qr(free / norm, mode="r")
    factor = (B.T @ np.linalg.inv(B @ B.T) / norm) @ np.linalg.inv(Rf)
    return factor @ factor.T


def _pcov_of(A, svd=_svd, n_eff=None):
    """``pcov_from_jacobian`` of a rank-deficient ``A``, which must always warn."""
    with pytest.warns(OptimizeWarning, match="rank-deficient"):
        return pcov_from_jacobian(
            jnp.asarray(A),
            1.0,
            n_eff or max(A.shape[0], 20),
            A.shape[1],
            True,
            svd,
        )


def _assert_accurate(pcov, ref):
    scale = np.sqrt(np.outer(np.diag(ref), np.diag(ref)))
    assert np.all(pcov[scale == 0] == 0)
    scale = np.where(scale == 0, 1.0, scale)
    np.testing.assert_array_less(np.abs(pcov - ref) / scale, 1e-4)


# Issue #94: column 4 = k * column 3, columns 0 and 2 small and nearly dependent on the
# rest, so a computed null vector carries SVD noise on columns 0 and 2.
_ISSUE_94_R = np.array(
    [
        [-6.8e-05, -2.6, -7.0e-05, 2.0, 0.0],
        [0.0, -0.28, -2.2e-07, 0.89, 0.0],
        [0.0, 0.0, 4.4e-10, -0.19, 0.0],
        [0.0, 0.0, 0.0, 3.9, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ]
)


@pytest.mark.parametrize("svd", [_covariance_svd, _svd], ids=["jax", "numpy"])
# -2**-7 makes column 4 an exact multiple (computable); the others only to round-off
@pytest.mark.parametrize("k", [-0.0089, 0.0089, -(2.0**-7)])
@pytest.mark.parametrize("order", [(0, 1, 2, 3, 4), (0, 1, 3, 4, 2)])
@pytest.mark.parametrize("rebuild", [True, False])
def test_issue_94_dependency_pcov_is_inf_or_accurate(svd, k, order, rebuild):
    rng = np.random.default_rng(0)
    order = list(order)
    eps = np.finfo(float).eps
    B = np.hstack([np.eye(4), np.zeros((4, 1))])
    B[3, 4] = k
    exact = k == -(2.0**-7)
    for trial in range(41):
        J = _ISSUE_94_R.copy()
        J[:, 4] = k * J[:, 3]
        A = np.vstack([J, np.zeros((15, 5))])
        if trial:  # change every entry by at most one ulp
            A = A * (1 + eps * rng.choice([-1.0, 0.0, 1.0], A.shape))
            if rebuild:
                A[:, 4] = k * A[:, 3]
        pcov, warn_cov = _pcov_of(A[:, order], svd)
        if exact and (rebuild or not trial):
            assert not warn_cov
        if warn_cov:
            assert np.isposinf(pcov).all()
            continue
        ref = _structured_reference(A[:, :4], B)[np.ix_(order, order)]
        _assert_accurate(pcov, ref)


@pytest.mark.parametrize("svd", [_covariance_svd, _svd], ids=["jax", "numpy"])
def test_exact_dyadic_dependencies_pcov_is_accurate(svd):
    """Two exact null directions, column-norm ratio 2.7e5: was finite but 3e-4 wrong."""
    F = np.array([[1, 5, 7, 6], [0, 1, 1, 6], [0, 0, 1 / 64, 1], [0, 0, 0, 3.0]])
    B = np.array(
        [
            [1 / 256, 0, 0, 0, 192, -4],
            [0, 1 / 64, 0, 0, 0, 0],
            [0, 0, 1 / 64, 0, 0, -4],
            [0, 0, 0, 64, -128, 8.0],
        ]
    )
    A = np.vstack([F @ B, np.zeros((16, 6))])
    pcov, warn_cov = _pcov_of(A, svd)
    assert not warn_cov
    _assert_accurate(pcov, _structured_reference(F, B))


@pytest.mark.parametrize("order", [(0, 1, 2, 3, 4), (2, 0, 4, 1, 3), (4, 3, 2, 1, 0)])
def test_disjoint_blocks_with_duplicate_and_zero_column(order):
    delta = 0.0010592537251772876
    A = np.zeros((20, 5))
    A[0, :2] = 1
    A[1, 1] = delta
    A[2, 2:4] = 1
    inv = np.array([[1.0, -1.0 / delta], [0.0, 1.0 / delta]])
    ref = np.zeros((5, 5))
    ref[:2, :2] = inv @ inv.T
    ref[2:4, 2:4] = 0.25
    order = list(order)
    pcov, warn_cov = _pcov_of(A[:, order])
    assert not warn_cov
    _assert_accurate(pcov, ref[np.ix_(order, order)])


def _gauss(x, mu, width):
    return np.exp(-0.5 * ((x - mu) / width) ** 2)


def _separated_gaussians():
    x = np.linspace(-10.0, 10.0, 401)
    peaks = [_gauss(x, -4.0, 0.8), _gauss(x, 4.0, 1.0), _gauss(x, 4.3, 1.0)]
    d_mu = [2.0 * peaks[1] * (x - 4.0), 1.5 * peaks[2] * (x - 4.3)]
    return np.stack([peaks[0], peaks[1], d_mu[0], peaks[2], d_mu[1]], axis=1)


def _odd_polynomial():
    x = np.linspace(-1.0, 1.0, 201)
    return np.stack([np.ones_like(x), x, x**3], axis=1)


@pytest.mark.parametrize("make", [_separated_gaussians, _odd_polynomial])
def test_duplicated_column_beside_weakly_coupled_columns_is_accurate(make):
    """``(c1 + c2) * f0 + ...``: the cross-covariances are tiny but well defined."""
    free = make()
    p = free.shape[1]
    B = np.hstack([np.eye(p)[:, :1], np.eye(p)])  # column 0 appears twice
    pcov, warn_cov = _pcov_of(free @ B)
    assert not warn_cov
    _assert_accurate(pcov, _structured_reference(free, B))


@pytest.mark.parametrize("svd", [_covariance_svd, _svd], ids=["jax", "numpy"])
def test_two_multi_term_dependencies_across_column_scales_are_accurate(svd):
    rng = np.random.default_rng(5)
    free = rng.integers(-8, 9, size=(30, 3)) * np.array([2.0**-20, 1.0, 2.0**12])
    B = np.array([[1, 0, 0, 2.0**20, 0], [0, 1, 0, 1, 3], [0, 0, 1, 0, -(2.0**-12)]])
    pcov, warn_cov = _pcov_of(free @ B, svd)
    assert not warn_cov
    _assert_accurate(pcov, _structured_reference(free, B))


@pytest.mark.parametrize("svd", [_covariance_svd, _svd], ids=["jax", "numpy"])
def test_zero_column_does_not_skip_the_spectrum_check(svd):
    """Two nearly parallel columns plus a zero column: was finite and 2e-3 wrong."""
    rng = np.random.default_rng(92)
    F = [rng.integers(-8, 9, size=(20, 2)) for _ in range(3)][-1].astype(float)
    F[:, 1] = F[:, 0] + 2.0**-43 * F[:, 1]
    pcov, warn_cov = _pcov_of(F @ np.array([[1.0, 0, 0], [0, 1, 0]]), svd)
    assert warn_cov
    assert np.isposinf(pcov).all()


@pytest.mark.parametrize("svd", [_covariance_svd, _svd], ids=["jax", "numpy"])
def test_discarded_direction_above_rounding_is_inf_or_accurate(svd):
    """A large n raises the rank cutoff: the discarded direction is not rounding."""
    A = np.array(
        [
            [-3.0, -2.999999998137355, -5.9999999985448085],
            [-2.0, -2.000000014901161, -4.000000015308615],
            [-6.0, -6.00000000372529, -12.00000000349246],
        ]
    )
    # pinv of the rank-2 truncation of the column-equilibrated A, in 80 digits
    mpmath = pytest.importorskip("mpmath")
    with mpmath.workdps(80):
        M = mpmath.matrix(A.tolist())
        D = [mpmath.norm(M[:, j]) for j in range(3)]
        E = mpmath.matrix([[M[i, j] / D[j] for j in range(3)] for i in range(3)])
        _, s, V = mpmath.svd_r(E)
        Mr = mpmath.matrix([[s[i] * V[i, j] * D[j] for j in range(3)] for i in (0, 1)])
        G = (Mr * Mr.T) ** -1
        X = Mr.T * G * G * Mr
        ref = np.array([[float(X[i, j]) for j in range(3)] for i in range(3)])
    pcov, warn_cov = _pcov_of(A, svd, n_eff=500_000)
    if warn_cov:
        assert np.isposinf(pcov).all()
    else:
        _assert_accurate(pcov, ref)


def test_ill_conditioned_pair_does_not_leak_into_a_duplicate_group():
    """Two nearly parallel columns beside a graded duplicate pair: was 3e-2 wrong."""
    u = np.array([0.0, 5, 3, 7, 6, 0, 5])
    v = np.array([0.0, -6, -7, 1, -5, -5, 4])
    w = np.array([-5.0, 2, 0, -4, -2, -7, -8])
    F = np.stack([u / 8, (u + 2.0**-30 * v) / 32, 128 * w], axis=1)
    B = np.array([[1.0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 64, 1]])
    pcov, warn_cov = _pcov_of(F @ B)
    assert not warn_cov
    _assert_accurate(pcov, _structured_reference(F, B))


@pytest.mark.parametrize("svd", [_covariance_svd, _svd], ids=["jax", "numpy"])
def test_singular_factor_after_the_cut_is_inf_not_an_error(svd):
    """Removing the discarded part leaves a singular matrix: used to raise."""
    d, c = 2.0**-33, 0.75 * 2.0**-33
    C = np.array(
        [
            [1.0, 1, 1, 1, 1, 1, 1],
            [0, d, -d, 0, 0, 0, 0],
            [0, 0, 0, c, -c, c, -c],
        ]
    )
    for order in itertools.permutations(range(3)):
        for n_eff in (2**16, 2**18, 2**21):
            pcov, warn_cov = _pcov_of(C[list(order)], svd, n_eff=n_eff)
            assert warn_cov == np.isposinf(pcov).all()
            assert warn_cov or np.isfinite(pcov).all()
