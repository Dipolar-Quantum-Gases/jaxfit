"""Regressions for review findings B2-core-solver-C01..C06 and r2 (2026-11-26)."""

import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from nlsq import LeastSquares
from nlsq.core._option_checks import validate_f_scale
from nlsq.core.least_squares import _retained_factor, prepare_bounds
from nlsq.core.loss_functions import LossFunctionsJIT
from nlsq.core.sparse_jacobian import (
    SparseJacobianComputer,
    detect_jacobian_sparsity,
)
from nlsq.core.trf_jit import _solve_tr_subproblem_cg_bounds

# --- C01: integer robust-loss scales ----------------------------------------

LOSSES = ["huber", "soft_l1", "cauchy", "arctan", "custom"]


def _custom_rho(z):
    t = 1 + z
    return jnp.stack([jnp.log(t), 1 / t, -1 / t**2])


@pytest.mark.parametrize("name", LOSSES)
@pytest.mark.parametrize(
    "scale",
    [256, np.int16(256), jnp.asarray(256, dtype=jnp.int16), np.float16(256)],
    ids=["int", "np.int16", "jax.int16", "np.float16"],
)
def test_loss_kernels_ignore_scale_dtype(name, scale):
    loss = LossFunctionsJIT().get_loss_function(
        _custom_rho if name == "custom" else name
    )
    f = jnp.array([64.0, 64.0, 64.0, -448.0])
    for cost_only in (False, True):
        expected = loss(f, 256.0, cost_only=cost_only)
        np.testing.assert_allclose(loss(f, scale, cost_only=cost_only), expected)
    assert float(loss(f, scale, cost_only=True)) > 0


@pytest.mark.parametrize("name", LOSSES[:-1])
def test_integer_scale_fit_matches_float_scale(name):
    def residual(p):
        return p[0] - jnp.array([0.0, 0.0, 0.0, 512.0])

    ref = LeastSquares().least_squares(residual, [64.0], loss=name, f_scale=256.0)
    got = LeastSquares().least_squares(
        residual, [64.0], loss=name, f_scale=np.int16(256)
    )
    assert got.status == ref.status
    assert got.cost == pytest.approx(float(ref.cost))
    np.testing.assert_allclose(got.x, ref.x)


@pytest.mark.parametrize("bad", [np.complex128(1 + 2j), 1 + 0j, np.array([1.0, 2.0])])
def test_f_scale_must_be_a_real_scalar(bad):
    with pytest.raises(ValueError, match="f_scale"):
        validate_f_scale(bad)


# --- C02: masked correlated weights -----------------------------------------


def _line(x, a, b):
    return a * x + b


def _line_jac(x, a, b):
    return jnp.stack([x, jnp.ones_like(x)])


@pytest.mark.parametrize("jac", [None, _line_jac], ids=["autodiff", "analytic"])
@pytest.mark.parametrize("excluded", [[2], [0, 3], [5]])
def test_masked_covariance_equals_dropping_the_observations(jac, excluded):
    rng = np.random.default_rng(0)
    m = 6
    x = np.linspace(0.0, 2.0, m)
    y = 1.5 * x - 0.5 + rng.normal(0, 0.3, m)
    y[excluded] = 99.0
    A = rng.normal(size=(m, m))
    cov = A @ A.T + 0.5 * np.eye(m)
    keep = np.ones(m, dtype=bool)
    keep[excluded] = False
    # lower=True semantics: entries above the diagonal must not matter
    factor = np.linalg.cholesky(cov) + np.triu(rng.normal(size=(m, m)), 1)

    got = LeastSquares().least_squares(
        _line,
        [1.0, 0.0],
        xdata=x,
        ydata=y,
        data_mask=keep,
        jac=jac,
        transform=factor,
    )
    ref = LeastSquares().least_squares(
        _line,
        [1.0, 0.0],
        xdata=x[keep],
        ydata=y[keep],
        jac=jac,
        transform=np.linalg.cholesky(cov[np.ix_(keep, keep)]),
    )

    np.testing.assert_allclose(got.x, ref.x, rtol=1e-9)
    assert got.cost == pytest.approx(float(ref.cost), rel=1e-9)
    np.testing.assert_allclose(np.asarray(got.fun)[keep], ref.fun, rtol=1e-7)
    np.testing.assert_allclose(np.asarray(got.jac)[keep], ref.jac, rtol=1e-9)
    np.testing.assert_array_equal(np.asarray(got.fun)[~keep], 0.0)
    np.testing.assert_array_equal(np.asarray(got.jac)[~keep], 0.0)


# --- C03: bounded CG keeps the Coleman-Li diagonal as a vector --------------


@pytest.mark.parametrize("Delta", [1e3, 0.05], ids=["interior", "boundary"])
def test_cg_bounds_vector_diagonal_matches_dense(Delta):
    rng = np.random.default_rng(1)
    J = jnp.asarray(rng.normal(size=(3, 6)))
    f = jnp.asarray(rng.normal(size=3))
    d = jnp.asarray(rng.uniform(0.5, 2.0, 6))
    diag = jnp.array([0.3, 0.0, 1.0, 0.2, 2.0, 0.7])
    zeros = jnp.zeros(6)

    dense = _solve_tr_subproblem_cg_bounds(J, f, d, jnp.diag(diag), zeros, Delta)
    vector = _solve_tr_subproblem_cg_bounds(J, f, d, diag, zeros, Delta)

    np.testing.assert_allclose(vector, dense, rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("solver", ["cg", "lsmr"])
def test_bounded_cg_never_builds_a_square_diagonal(solver):
    n = 64
    fit = LeastSquares()
    shapes = []
    solve = fit.trf.solve_tr_subproblem_cg_bounds

    def observe(J, f, d, J_diag, *args):
        shapes.append(J_diag.shape)
        return solve(J, f, d, J_diag, *args)

    fit.trf.solve_tr_subproblem_cg_bounds = observe
    target = jnp.array([1.0, 2.0, 3.0])
    result = fit.least_squares(
        lambda p: p[:3] - target, np.zeros(n), bounds=(-5.0, 5.0), tr_solver=solver
    )

    assert shapes
    assert set(shapes) == {(n,)}
    assert result.success
    np.testing.assert_allclose(result.x[:3], target, rtol=1e-6)


# --- C04: complex input is rejected, never truncated -------------------------

BOXED = np.array([np.complex128(1 + 2j)], dtype=object)


@pytest.mark.parametrize(
    ("x0", "options", "name"),
    [
        (BOXED, {}, "x0"),
        ([1.0], {"x_scale": np.array([1 + 2j])}, "x_scale"),
        ([1.0], {"x_scale": BOXED}, "x_scale"),
        ([1.0], {"bounds": (np.array([0 + 2j]), np.inf)}, "bounds"),
        ([1.0], {"bounds": (-np.inf, BOXED)}, "bounds"),
    ],
)
def test_least_squares_rejects_complex_options(x0, options, name):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match=name):
            LeastSquares().least_squares(lambda p: p[0] - jnp.ones(3), x0, **options)


def test_prepare_bounds_rejects_complex():
    with pytest.raises(ValueError, match="bounds"):
        prepare_bounds((0.0, np.complex128(1j)), 2)


def test_least_squares_rejects_complex_transform():
    x = np.arange(3.0)
    with pytest.raises(ValueError, match="transform"):
        LeastSquares().least_squares(
            lambda x, a: a * x, [1.0], xdata=x, ydata=x, transform=[1j, 1, 1]
        )


@pytest.mark.parametrize("state", [np.array([1 + 2j]), BOXED], ids=["array", "boxed"])
def test_sparse_helpers_reject_complex_parameters(state):
    x = np.linspace(0, 1, 5)

    def model(x, a):
        return a * jnp.asarray(x) ** 2

    computer = SparseJacobianComputer()
    calls = [
        lambda: computer.detect_sparsity_pattern(model, state, x),
        lambda: detect_jacobian_sparsity(model, state, x),
        lambda: computer.compute_sparse_jacobian(None, state, x, x, func=model),
        lambda: computer.compute_sparse_jacobian(
            lambda *a: np.ones((5, 1)), state, x, x
        ),
        lambda: computer._finite_diff_jacobian(model, state, x, x, np.ones(5, bool)),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for call in calls:
            with pytest.raises(ValueError, match="complex"):
                call()


# --- C05: diagnostics name the solver that ran -------------------------------


def _piecewise_fit(**options):
    x = np.linspace(0, 3, 10001)
    y = np.array([2.0, 3.0, 4.0])[np.minimum(x.astype(int), 2)]

    def model(x, a, b, c):
        return jnp.where(x < 1.0, a, jnp.where(x < 2.0, b, c))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = LeastSquares().least_squares(
            model, [1.0, 1.0, 1.0], xdata=x, ydata=y, **options
        )
    np.testing.assert_allclose(result.x, [2.0, 3.0, 4.0], rtol=1e-6)
    return result, [str(w.message) for w in caught if "sparse" in str(w.message)]


def test_auto_detected_sparsity_reports_the_dense_solver():
    result, messages = _piecewise_fit()
    assert result.sparsity_detected["detected"]
    assert result.sparsity_detected["ratio"] > 0.5
    assert result.sparsity_detected["solver"] == "dense"
    assert not messages


def test_explicit_sparse_solver_warns_about_dense_fallback():
    result, messages = _piecewise_fit(tr_solver="sparse")
    assert result.sparsity_detected["solver"] == "dense"
    assert len(messages) == 1
    assert "dense" in messages[0]


# --- C06: array-like transforms ----------------------------------------------


def _weighted_slope(transform):
    x = np.arange(3.0)
    return LeastSquares().least_squares(
        lambda x, a: a * x, [1.0], xdata=x, ydata=2 * x, transform=transform
    )


@pytest.mark.parametrize(
    "transform",
    [
        [1.0, 1.0, 2.0],
        (1, 1, 2),
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.5]],
        np.array([2.0]),  # a length-one weight broadcasts, as before
    ],
    ids=["list", "tuple", "nested-list", "length-one"],
)
def test_array_like_transform_fits(transform):
    np.testing.assert_allclose(_weighted_slope(transform).x, [2.0], rtol=1e-8)


@pytest.mark.parametrize(
    "transform",
    [2.0, [1.0, 1.0], np.ones((3, 2)), np.eye(2), np.ones((3, 3, 1))],
    ids=["scalar", "short", "not-square", "small-square", "3d"],
)
def test_malformed_transform_is_rejected(transform):
    with pytest.raises(ValueError, match="`transform` must have shape"):
        _weighted_slope(transform)


# --- r2-C01: float16 / bfloat16 residuals are widened to float64 ----------


def _narrow_rho(z):
    rho = jnp.stack([z, jnp.ones_like(z), jnp.zeros_like(z)])
    return rho.astype(jnp.float16)


@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16], ids=["f16", "bf16"])
@pytest.mark.parametrize("name", [*LOSSES, "narrow-rho"])
def test_narrow_float_robust_loss_is_widened(name, dtype):
    custom = {"custom": _custom_rho, "narrow-rho": _narrow_rho}
    loss = LossFunctionsJIT().get_loss_function(custom.get(name, name))
    # non-dyadic, so arithmetic rounded to the narrow dtype shows up
    f = jnp.asarray([64.1, -224.7, 100.3, 0.3], dtype=dtype)
    mask = jnp.array([True, True, False, True])
    for options in ({}, {"cost_only": True}, {"cost_only": True, "data_mask": mask}):
        got = loss(f, 255.3, **options)
        assert got.dtype == jnp.float64
        np.testing.assert_array_equal(
            got, loss(f.astype(jnp.float64), 255.3, **options)
        )

    # 256**2 and the sum of 70000 rho values both exceed the float16 maximum
    many = jnp.full(70000, 256.0, dtype=dtype)
    cost = loss(many, 256.0, cost_only=True)
    expected = loss(many.astype(jnp.float64), 256.0, cost_only=True)
    assert np.isfinite(cost)
    np.testing.assert_allclose(cost, expected, rtol=1e-6)

    if name == "huber":
        target = jnp.array([0, 0, 0, 256])
        fit = LeastSquares().least_squares(
            lambda p: (p[0] - target).astype(dtype),
            [32.0],
            f_scale=np.float16(256),
            loss="huber",
        )
        assert fit.success
        # the narrow residuals themselves limit the accuracy of the optimum
        np.testing.assert_allclose(fit.x, [64.0], rtol=1e-2)
        assert float(fit.cost) == pytest.approx(24576.0, rel=1e-2)


# --- r2-C02: masked whitening factors only the retained rows ------------------


@pytest.mark.parametrize(
    "keep",
    [
        np.arange(48) % 8 == 1,
        np.arange(48) == 17,
        np.arange(48) < 20,
        np.ones(48, dtype=bool),
    ],
    ids=["scattered", "one", "trailing-excluded", "all"],
)
def test_masked_whitening_factors_only_the_retained_rows(keep, monkeypatch):
    m, k = keep.size, int(keep.sum())
    x = np.linspace(0.0, 1.0, m)
    y = 1.5 * x - 0.5 + np.random.default_rng(0).normal(0, 0.3, m)
    y[~keep] = 99.0
    # long-range correlation plus a tiny nugget: cond(covariance) ~ 1e9
    cov = np.exp(-(((x[:, None] - x[None, :]) / 0.3) ** 2)) + 1e-8 * np.eye(m)
    factor = np.linalg.cholesky(cov)
    # reference: the rows physically dropped, without squaring the condition number
    R = np.linalg.qr(factor[keep].T, mode="r")
    reduced = R.T * np.sign(np.diag(R))
    np.testing.assert_allclose(reduced @ reduced.T, cov[np.ix_(keep, keep)])

    shapes = []
    qr = jnp.linalg.qr

    def observe(a, *args, **kwargs):
        shapes.append(a.shape)
        return qr(a, *args, **kwargs)

    monkeypatch.setattr(jnp.linalg, "qr", observe)

    def fit(x, y, transform, **options):
        return LeastSquares().least_squares(
            _line, [1.0, 0.0], xdata=x, ydata=y, transform=transform, **options
        )

    got = fit(x, y, factor, data_mask=keep)
    assert shapes == ([] if k == m else [(m, k)])
    monkeypatch.undo()
    ref = fit(x[keep], y[keep], reduced)

    # one observation cannot determine two parameters: compare the fitted value
    if k > 1:
        np.testing.assert_allclose(got.x, ref.x, rtol=1e-6)
        assert float(got.cost) == pytest.approx(float(ref.cost), rel=1e-6)
    np.testing.assert_allclose(got.fun[keep], ref.fun, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(got.jac[keep], ref.jac, rtol=1e-6)
    np.testing.assert_array_equal(np.asarray(got.fun)[~keep], 0.0)
    np.testing.assert_array_equal(np.asarray(got.jac)[~keep], 0.0)

    with pytest.raises(ValueError, match="excludes every observation"):
        fit(x, y, factor, data_mask=np.zeros(m, dtype=bool))

    # the covariance of the kept rows rounds to a singular matrix: closed form
    d = 1e-9
    tight = jnp.array([[1.0, 0.0, 0.0], [1.0, d, 0.0], [1.0, 0.0, d]])
    low = np.sqrt(1 + d**2)
    np.testing.assert_allclose(
        _retained_factor(tight, jnp.array([False, True, True])),
        [[1, 0, 0], [0, low, 0], [0, 1 / low, d * np.sqrt((2 + d**2) / (1 + d**2))]],
        rtol=1e-6,
    )
    nothing = jnp.zeros(3, dtype=bool)
    np.testing.assert_array_equal(_retained_factor(tight, nothing), np.eye(3))


# --- r2-C03: the sparse fallback warning names the solver that runs -----------


@pytest.mark.parametrize("fits", [True, False], ids=["dense", "memory-constrained"])
def test_sparse_fallback_warning_names_the_solver_that_runs(fits, monkeypatch):
    solver = LeastSquares(enable_stability=True)
    monkeypatch.setattr(
        solver.memory_manager,
        "check_memory_availability",
        lambda *args, **kwargs: (fits, "controlled by the test"),
    )
    ran = set()
    for label, name in [("cg", "solve_tr_subproblem_cg"), ("svd", "svd_no_bounds")]:
        kernel = getattr(solver.trf, name)

        def observe(*args, _kernel=kernel, _label=label, **kwargs):
            ran.add(_label)
            return _kernel(*args, **kwargs)

        monkeypatch.setattr(solver.trf, name, observe)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = solver.least_squares(
            lambda p: p[0] - jnp.array([1.0, 2.0, 3.0]), [0.0], tr_solver="sparse"
        )
    messages = [str(w.message) for w in caught if "sparse" in str(w.message)]

    assert result.success
    assert ran == ({"svd"} if fits else {"cg"})
    assert len(messages) == 1
    assert "not implemented" in messages[0]
    assert ("SVD" in messages[0]) == fits
    assert ("conjugate-gradient" in messages[0]) == (not fits)


@pytest.mark.parametrize("mask", [None, [False, True, True, True]])
def test_least_squares_accepts_plain_list_data(mask):
    """Lists are array_like: observations raised and masked predictors gave NaN."""
    from nlsq.core.least_squares import LeastSquares

    def residual_model(x, a):
        return a * jnp.sqrt(jnp.asarray(x)) ** 2

    x = [-1.0, 1.0, 2.0, 3.0]
    y = [-2.0, 2.0, 4.0, 6.0] if mask is None else [0.0, 2.0, 4.0, 6.0]
    model = (lambda x, a: a * jnp.asarray(x)) if mask is None else residual_model
    result = LeastSquares().least_squares(
        model,
        [1.0],
        xdata=x,
        ydata=y,
        data_mask=None if mask is None else np.array(mask),
        jacobian_mode="rev",
    )
    np.testing.assert_allclose(result.x, [2.0], rtol=1e-8)
    assert result.success


@pytest.mark.parametrize("channel", [np.asarray, np.ndarray.tolist])
@pytest.mark.parametrize("container", [tuple, list])
def test_least_squares_masks_coordinate_containers_in_reverse_mode(container, channel):
    """A masked ``log(0)`` in ``(X, Y)`` made the reverse-mode Jacobian non-finite."""
    x = np.arange(6.0)
    z = np.linspace(1.0, 2.0, 6)
    y = np.r_[0.0, 2 * np.log(x[1:]) + 3 * z[1:]]
    result = LeastSquares().least_squares(
        lambda xy, a, b: a * jnp.log(jnp.asarray(xy[0])) + b * jnp.asarray(xy[1]),
        [1.0, 1.0],
        xdata=container((channel(x), channel(z))),
        ydata=y,
        data_mask=np.arange(6) > 0,
        jacobian_mode="rev",
    )
    assert result.success
    np.testing.assert_allclose(result.x, [2.0, 3.0], atol=1e-6)


def test_least_squares_accepts_a_plain_tuple_of_numbers():
    result = LeastSquares().least_squares(
        lambda x, a: a * x,
        [1.0],
        xdata=(1.0, 2.0, 3.0, 4.0),
        ydata=(2.0, 4.0, 6.0, 8.0),
    )
    np.testing.assert_allclose(result.x, [2.0], atol=1e-8)


def test_least_squares_keeps_list_coordinate_channels_as_lists():
    """``xy[0] + xy[1]`` must stay list concatenation, not elementwise addition."""
    x = np.linspace(1.0, 2.0, 6)
    z = np.linspace(3.0, 1.0, 6) ** 2

    def model(xy, a, b):
        xj, zj = jnp.asarray(xy[0] + xy[1]).reshape(2, -1)
        return a * xj + b * zj

    result = LeastSquares().least_squares(
        model, [1.0, 1.0], xdata=(x.tolist(), z.tolist()), ydata=2 * x + 3 * z
    )
    np.testing.assert_allclose(result.x, [2.0, 3.0], atol=1e-6)
