"""Regression tests for the 2026-11-26 B6 (diagnostics/stability) review."""

import json
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from nlsq.core.minpack import CurveFit
from nlsq.diagnostics import DiagnosticsConfig, GradientMonitor, create_health_report
from nlsq.diagnostics.plugin import PluginRegistry, PluginResult, run_plugins
from nlsq.diagnostics.types import IssueCategory, IssueSeverity, ModelHealthIssue
from nlsq.stability.fallback import (
    AddParameterBoundsStrategy,
    FallbackOrchestrator,
    PerturbInitialGuessStrategy,
)
from nlsq.stability.guard import (
    NumericalStabilityGuard,
    apply_automatic_fixes,
    check_problem_stability,
    solve_with_cholesky_fallback,
)
from nlsq.stability.recovery import OptimizationRecovery

_X = np.linspace(0.0, 4.0, 40)
_Y = 2.5 * np.exp(-1.3 * _X) + 0.5


def _model(x, a, b, c):
    return a * jnp.exp(-b * x) + c


def _variadic(x, *p):
    return p[0] * jnp.exp(-x)


def _singular_normal_matrix():
    rng = np.random.default_rng(0)
    matrices = []
    for _ in range(20):
        J = rng.standard_normal((20, 3)) * 1e6
        J[:, 2] = J[:, 1]
        matrices.append(jnp.asarray(J.T @ J))
    return matrices


# a01
@pytest.mark.parametrize(
    "H",
    [
        jnp.diag(jnp.array([-1e9, 1.0])),
        jnp.diag(jnp.array([-1.0, 3.0], dtype=jnp.float32)),
        # rank-deficient J^T J whose rounding noise exceeds min_eigenvalue
        "singular",
    ],
    ids=["large-negative", "float32", "singular-large-norm"],
)
def test_regularize_hessian_is_positive_definite(H):
    guard = NumericalStabilityGuard()
    for matrix in _singular_normal_matrix() if isinstance(H, str) else [H]:
        H_reg = guard.regularize_hessian(matrix)
        assert H_reg.dtype == jnp.float64
        assert jnp.all(jnp.isfinite(jnp.linalg.cholesky(H_reg)))


def test_regularize_hessian_fallback_is_float64():
    H = jnp.array([[np.nan, 0.0], [0.0, 1.0]], dtype=jnp.float32)
    with pytest.warns(UserWarning, match="regularize_hessian"):
        assert NumericalStabilityGuard().regularize_hessian(H).dtype == jnp.float64


# a03
@pytest.mark.parametrize(
    "J",
    [
        np.zeros((3, 3)),
        np.ones((3, 2)),
        jnp.eye(2, dtype=jnp.int64),
        np.eye(2, dtype=int),
    ],
    ids=["np-zeros", "np-rank-deficient", "jnp-int", "np-int"],
)
def test_check_and_fix_jacobian_accepts_numpy_and_integer(J):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        J_fixed, issues = NumericalStabilityGuard().check_and_fix_jacobian(J)
    assert jnp.issubdtype(J_fixed.dtype, jnp.floating)
    assert not issues["svd_failed"]


# a04
@pytest.mark.parametrize("replace", [True, False])
def test_apply_automatic_fixes_rescales_data_with_nonfinite_entries(replace):
    x = np.array([0.0, np.nan, 1e8, 2e8])
    y = np.array([0.0, 1e6, np.inf, 2e6])
    xf, yf, _, info = apply_automatic_fixes(x, y, replace_nonfinite=replace)
    assert info["x_scale"] == 2e8 and info["y_scale"] == 2e6
    np.testing.assert_allclose(xf[[0, 2, 3]], [0.0, 0.5, 1.0])
    np.testing.assert_allclose(yf[[0, 1, 3]], [0.0, 0.5, 1.0])
    if replace:
        assert xf[1] == pytest.approx(0.5) and yf[2] == pytest.approx(0.5)
    else:
        assert np.isnan(xf[1]) and np.isinf(yf[2])


def test_apply_automatic_fixes_keeps_infinite_p0():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _, _, p0, _ = apply_automatic_fixes(
            _X,
            _Y,
            [200.0, np.inf, 1e-6],
            stability_report={"condition_number": 1.0, "parameter_scale_ratio": 1e8},
        )
    np.testing.assert_allclose(p0, [2.0, np.inf, 1.0])


# a05
def test_orchestrator_ignores_forwarded_fallback_options(monkeypatch):
    from nlsq.core import minpack

    real, calls = minpack.curve_fit, []

    def failing(*args, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("boom")

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    options = {"fallback": True, "max_fallback_attempts": 5, "fallback_verbose": True}
    monkeypatch.setattr(minpack, "curve_fit", spy)
    FallbackOrchestrator().fit_with_fallback(
        _model, _X, _Y, p0=[2.0, 1.0, 0.4], **options
    )
    monkeypatch.setattr(minpack, "curve_fit", failing)
    with pytest.raises(RuntimeError):
        FallbackOrchestrator(max_attempts=3).fit_with_fallback(
            _model, _X, _Y, **options
        )
    assert calls
    assert not any(set(options) & set(kwargs) for kwargs in calls)


# a06
@pytest.mark.parametrize("p0", [None, "auto"])
@pytest.mark.parametrize(
    "strategy", [PerturbInitialGuessStrategy, AddParameterBoundsStrategy]
)
def test_strategies_propose_nothing_without_a_usable_p0(strategy, p0):
    kwargs = {"p0": p0, "_xdata": _X, "_ydata": _Y}
    out = strategy().apply(kwargs)
    assert out.keys() == kwargs.keys() and out["p0"] is p0


@pytest.mark.parametrize("extra", [{}, {"p0": None}], ids=["omitted", "none"])
def test_fallback_never_invents_the_parameter_count(extra):
    # Used to return a 1-parameter fit (p0 omitted) or report a strategy error.
    # max_attempts=2: the original attempt plus the perturb_p0 slot.
    with pytest.raises(RuntimeError, match="number of fit parameters"):
        FallbackOrchestrator(max_attempts=2).fit_with_fallback(
            _variadic, _X, _Y, **extra
        )


# a07
def test_recovery_accepts_scalar_result_for_scalar_start():
    ok, result = OptimizationRecovery(max_retries=1).recover_from_failure(
        "convergence",
        {"params": 1.0},
        lambda params, **kw: {"success": True, "params": params, "cost": 0.0},
    )
    assert ok and isinstance(result["params"], float)


def test_recovery_still_rejects_scalar_result_for_vector_start():
    check = OptimizationRecovery()._check_recovery_success
    assert not check({"success": True, "x": 1.0}, None, (2,))
    assert not check({"success": True, "x": 1.0})


@pytest.mark.parametrize("start", [np.array([np.nan, 1.0]), np.array([np.inf, 1.0])])
def test_numerical_recovery_sanitizes_nonfinite_start(start):
    ok, result = OptimizationRecovery(max_retries=1).recover_from_failure(
        "numerical",
        {"p0": start},
        lambda p0, **kw: {"success": True, "x": p0, "cost": 0.0},
    )
    assert ok and np.all(np.isfinite(result["x"]))


def test_curve_fit_recovery_does_not_hide_nonfinite_p0():
    def model(x, a, b):
        return a * jnp.exp(-b * x)

    fitter = CurveFit(enable_stability=True, enable_recovery=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises((ValueError, RuntimeError)):
            fitter.curve_fit(model, _X, _Y, p0=[np.nan, 1.0])


# a08
@pytest.mark.parametrize("bad", [np.inf, np.nan])
@pytest.mark.parametrize("bad_first", [True, False])
def test_nonfinite_gradient_does_not_pollute_statistics(bad, bad_first):
    monitor = GradientMonitor(DiagnosticsConfig())
    good = [np.array([1.0, 1.0])] * 3
    bad_obs = [np.array([bad, bad])]
    for gradient in bad_obs + good if bad_first else good + bad_obs:
        monitor.record_gradient(gradient, cost=1.0)
    report = monitor.get_report()
    assert [issue.code for issue in report.issues] == ["GRAD-005"]
    assert report.n_iterations == 4
    assert report.mean_gradient_norm == pytest.approx(np.sqrt(2))
    assert report.final_gradient_norm == pytest.approx(np.sqrt(2))
    assert monitor._initial_gradient_norm == pytest.approx(np.sqrt(2))


def test_only_nonfinite_gradients_report_unknown_norms():
    monitor = GradientMonitor(DiagnosticsConfig())
    for _ in range(12):
        monitor.record_gradient([np.inf, 1.0], cost=1.0)
    report = monitor.get_report()
    assert [issue.code for issue in report.issues] == ["GRAD-005"]
    assert np.isnan(report.mean_gradient_norm)
    assert np.isnan(report.final_gradient_norm)


# a11
def test_invalid_plugin_issue_under_warnings_as_errors_keeps_valid_ones():
    good = ModelHealthIssue(
        category=IssueCategory.GRADIENT,
        severity=IssueSeverity.WARNING,
        code="X-001",
        message="m",
        affected_parameters=None,
        details={},
        recommendation="r",
    )

    class Plugin:
        name = "b6-bad-issue"

        def analyze(self, jacobian, parameters, residuals, **context):
            return PluginResult(plugin_name=self.name, issues=[good, "bad"])

    PluginRegistry.register(Plugin())
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = run_plugins(np.eye(2), np.ones(2), np.ones(2))[Plugin.name]
    finally:
        PluginRegistry.unregister(Plugin.name)
    assert result.available
    assert [issue.code for issue in result.issues] == ["X-001"]


# C01
@pytest.mark.parametrize("jitted", [False, True])
@pytest.mark.parametrize("scale", [1.0, 1e-37])
def test_cholesky_fallback_keeps_the_sign_of_small_eigenvalues(jitted, scale):
    solve = solve_with_cholesky_fallback
    if jitted:
        solve = jax.jit(solve)
    A = np.diag([-0.15, 1.0]).astype(np.float32) * np.float32(scale)
    x, _ = solve(jnp.asarray(A), jnp.asarray(np.diag(A).copy()))
    np.testing.assert_allclose(np.asarray(x), [1.0, 1.0], rtol=1e-5)


# C03
@pytest.mark.parametrize("strategy", ["_perturb_parameters", "_multi_start"])
@pytest.mark.parametrize(
    "bounds", [(0.0, 2.0), ([0.0], [2.0]), None], ids=["scalar", "list", "none"]
)
def test_scalar_start_stays_scalar_with_one_element_bounds(strategy, bounds):
    rec = OptimizationRecovery(max_retries=1, enable_diagnostics=False)
    rec.strategies = [getattr(rec, strategy)]
    seen = []

    def retry(p0, **kwargs):
        seen.append(p0)
        return {"success": True, "x": p0, "cost": 0.0}

    state = {"p0": 1.0} if bounds is None else {"p0": 1.0, "bounds": bounds}
    ok, _ = rec.recover_from_failure("convergence", state, retry)
    assert ok and isinstance(seen[0], float) and seen[0] != 1.0
    if bounds is not None:
        assert 0.0 <= seen[0] <= 2.0


# C05
@pytest.mark.parametrize(
    "pattern,stagnant",
    [("FN" * 5, False), ("FFFFNF", False), ("NFFFFF", True)],
)
def test_stagnation_needs_consecutive_finite_gradients(pattern, stagnant):
    monitor = GradientMonitor(DiagnosticsConfig(stagnation_window=5))
    for kind in pattern:
        monitor.record_gradient([1.0 if kind == "F" else np.nan, 1.0], cost=1.0)
    assert monitor.get_report().stagnation_detected is stagnant


# C06
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128, np.clongdouble])
def test_health_report_with_complex_plugin_data_is_strict_json(dtype):
    data = {
        "response": np.array([1.0 + 0.5j, complex(np.nan, 1.0)], dtype=dtype),
        "peak": dtype(2j),
    }
    plugin_result = PluginResult(plugin_name="b6-complex", data=data)
    table = create_health_report(plugin_results={"b6-complex": plugin_result}).to_dict()
    json.dumps(table, allow_nan=False)
    out = table["plugin_results"]["b6-complex"]["data"]
    assert out["response"][0] == {"real": 1.0, "imag": 0.5}
    assert out["response"][1] == {"real": None, "imag": 1.0}
    assert out["peak"] == {"real": 0.0, "imag": 2.0}


# half precision is widened, so the eigendecomposition no longer needs a fallback
@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16])
@pytest.mark.parametrize(
    "H", [[[0, 0], [0, 3]], [[0, 0], [0, 0]], [[1, 1], [1, 1]]], ids=str
)
def test_regularize_hessian_half_precision_stays_definite(dtype, H):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        H_reg = NumericalStabilityGuard().regularize_hessian(jnp.array(H, dtype=dtype))
    assert H_reg.dtype == jnp.float64
    assert jnp.all(jnp.isfinite(jnp.linalg.cholesky(H_reg)))


# stability report with non-finite entries
_BIG = np.linspace(0.0, 5e6, _X.size)


def _with_bad(values, bad):
    values = np.array(values, dtype=float)
    values[3] = bad
    return values


@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("name", ["x", "y"])
@pytest.mark.parametrize(
    "values,expected",
    [(_X, set()), (_BIG, {"large"}), (np.ones(_X.size), {"constant"})],
    ids=["small", "large", "constant"],
)
def test_stability_report_ranges_ignore_nonfinite_entries(bad, name, values, expected):
    data = {"x": _X, "y": _Y, name: _with_bad(values, bad)}
    codes = {
        code for code, _, _ in check_problem_stability(data["x"], data["y"])["issues"]
    }
    wanted = {"large": f"large_{name}_range", "constant": f"constant_{name}data"}
    assert codes & set(wanted.values()) == {wanted[key] for key in expected}


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_stability_report_condition_number_ignores_nonfinite_entries(bad):
    clean = check_problem_stability(_BIG, _Y)["condition_number"]
    dirty = check_problem_stability(_with_bad(_BIG, bad), _Y)["condition_number"]
    assert dirty == pytest.approx(clean, rel=0.1)


def test_numerical_recovery_forwards_a_repaired_scalar_start_as_float():
    """A repaired NaN scalar reached the method-switch retry as a 0-d array."""
    from nlsq.stability.recovery import OptimizationRecovery

    seen = []

    def optimize(p0, method="trf", **_):
        seen.append((method, type(p0)))
        if method != "lm":
            raise RuntimeError("needs lm")
        return {"success": True, "x": p0, "cost": 0.0}

    with pytest.warns(UserWarning, match="needs lm"):  # the trf retries fail first
        ok, _result = OptimizationRecovery(max_retries=1).recover_from_failure(
            "numerical", {"p0": float("nan"), "method": "trf"}, optimize
        )
    assert ok
    assert {kind for _, kind in seen} == {float}
