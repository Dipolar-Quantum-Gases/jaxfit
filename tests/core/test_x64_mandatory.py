"""64-bit precision is mandatory: it is restored if switched off, and narrow
float input is widened before NLSQ computes on it."""

import contextlib
import warnings

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.sparse import csr_matrix

import nlsq
import nlsq.global_optimization as go
from nlsq.caching.unified_cache import UnifiedCache, cached_jit
from nlsq.callbacks import StopOptimization, call_user_callback
from nlsq.cli.model_registry import ModelRegistry
from nlsq.cli.result_exporter import ResultExporter
from nlsq.config import model_output, require_x64, to_float64
from nlsq.core.loss_functions import LossFunctionsJIT
from nlsq.core.sparse_jacobian import SparseJacobianComputer, _real_to_float64
from nlsq.core.trf import BoundsContext, TrustRegionReflective
from nlsq.diagnostics import DiagnosticsConfig, GradientMonitor
from nlsq.diagnostics.plugin import PluginRegistry, run_plugins
from nlsq.diagnostics.types import PluginResult
from nlsq.global_optimization import (
    CMAESConfig,
    CMAESOptimizer,
    MultiStartOrchestrator,
)
from nlsq.global_optimization.checkpoint import (
    _EVOSAX_ARRAY_FIELDS,
    CMAESCheckpointState,
    HPCCheckpointManager,
    compute_fingerprint,
    deserialize_evosax_state,
    serialize_evosax_state,
)
from nlsq.global_optimization.config import GlobalOptimizationConfig
from nlsq.global_optimization.tournament import TournamentSelector
from nlsq.precision.algorithm_selector import auto_select_algorithm
from nlsq.precision.bound_inference import infer_bounds
from nlsq.precision.parameter_estimation import estimate_initial_parameters
from nlsq.precision.parameter_normalizer import (
    NormalizedModelWrapper,
    ParameterNormalizer,
)
from nlsq.result.curve_fit_result import CurveFitResult, call_model
from nlsq.stability.guard import solve_with_cholesky_fallback
from nlsq.stability.svd_fallback import compute_svd_with_fallback
from nlsq.streaming.exact_lm import check_model_contract, exact_lm_fit, tsqr_r_factor
from nlsq.streaming.hybrid_config import HybridStreamingConfig
from nlsq.streaming.large_dataset import LDMemoryConfig
from nlsq.streaming.normal_equations import (
    NormalEquations,
    make_chunk_stats,
    run_pass,
)
from nlsq.streaming.phases.checkpoint import (
    CheckpointManager,
    CheckpointState,
    read_checkpoint_array,
)
from nlsq.streaming.phases.gauss_newton import (
    GaussNewtonPhase,
    clip_to_radius,
    project_gradient,
    project_to_bounds,
)
from nlsq.streaming.phases.orchestrator import PhaseOrchestrator
from nlsq.streaming.phases.warmup import WarmupPhase, build_warmup_loss
from nlsq.streaming.specs import Chunked, Exact
from nlsq.streaming.strategy import normalize_p0_bounds
from nlsq.utils.diagnostics import ConvergenceMonitor, OptimizationDiagnostics

X = np.linspace(0.0, 1.0, 200, dtype=np.float32)
Y = np.asarray(2 * np.exp(-3 * X) + 0.5, dtype=np.float32)
P0 = np.array([1.0, 1.0, 0.0], dtype=np.float32)
BOUNDS = (np.full(3, -10.0, np.float32), np.full(3, 10.0, np.float32))


def _recording_model(seen):
    def model(x, a, b, c):
        seen.update(str(v.dtype) for v in (x, a, b, c))
        return a * jnp.exp(-b * x) + c

    return model


MODEL = _recording_model(set())


# one short run: these tests check dtypes and reads, not the search
SHORT_CMA = CMAESConfig(max_generations=5, popsize=8, restart_strategy="none", seed=0)


def _tournament(model):
    selector = TournamentSelector(
        np.stack([P0, P0 * np.float32(1.1)]),
        GlobalOptimizationConfig(elimination_rounds=1, batches_per_round=2),
    )
    batches = ((X[i : i + 50], Y[i : i + 50]) for i in range(0, 200, 50))
    return selector.run_tournament(batches, model, top_m=1)[0]


FITS = {
    "curve_fit": lambda m: nlsq.curve_fit(m, X, Y, p0=P0, bounds=BOUNDS).popt,
    "CurveFit": lambda m: nlsq.CurveFit().curve_fit(m, X, Y, p0=P0).popt,
    "fit_auto_global": lambda m: (
        nlsq.fit(m, X, Y, p0=P0, bounds=BOUNDS, workflow="auto_global").popt
    ),
    "cmaes": lambda m: CMAESOptimizer(config=SHORT_CMA).fit(
        m, X, Y, p0=P0, bounds=BOUNDS
    )["popt"],
    "multi_start": lambda m: (
        MultiStartOrchestrator().fit(m, X, Y, p0=P0, bounds=BOUNDS).popt
    ),
    "large_chunked": lambda m: nlsq.curve_fit_large(m, X, Y, p0=P0, strategy=Chunked())[
        0
    ],
    "large_exact": lambda m: nlsq.curve_fit_large(m, X, Y, p0=P0, strategy=Exact())[0],
    "exact_factory": lambda m: (
        exact_lm_fit(
            m,
            lambda n: ((X[i : i + n], Y[i : i + n]) for i in range(0, 200, n)),
            None,
            P0,
            chunk_size=100,
        ).x
    ),
    "least_squares": lambda m: (
        nlsq.LeastSquares().least_squares(m, P0, xdata=X, ydata=Y).x
    ),
    "large_dataset_fitter": lambda m: (
        nlsq.LargeDatasetFitter().fit(m, X, Y, p0=P0).popt
    ),
    # several chunks: the model is first called on a validation sample
    "large_dataset_multi_chunk": lambda m: (
        nlsq.LargeDatasetFitter(
            config=LDMemoryConfig(max_chunk_size=50, min_chunk_size=10)
        )
        .fit(m, X, Y, p0=P0)
        .popt
    ),
    "hybrid": lambda m: nlsq.AdaptiveHybridStreamingOptimizer().fit((X, Y), m, P0)["x"],
    "tournament": _tournament,
}


@pytest.fixture
def x64_off():
    jax.config.update("jax_enable_x64", False)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("name", FITS)
def test_narrow_float_input_is_computed_in_float64(name):
    seen: set[str] = set()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        popt = FITS[name](_recording_model(seen))
    assert np.asarray(popt).dtype == np.float64
    assert seen == {"float64"}


@pytest.mark.parametrize("name", FITS)
def test_fit_switches_x64_back_on(name, x64_off):
    seen: set[str] = set()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        popt = FITS[name](_recording_model(seen))
    assert jax.config.jax_enable_x64
    assert any("switched it back on" in str(w.message) for w in caught)
    assert np.asarray(popt).dtype == np.float64
    assert seen == {"float64"}


SIGMA_FITS = {
    "curve_fit": lambda s: nlsq.curve_fit(MODEL, X, Y, p0=P0, sigma=s).popt,
    "cmaes": lambda s: CMAESOptimizer(config=SHORT_CMA).fit(
        MODEL, X, Y, p0=P0, bounds=BOUNDS, sigma=s
    )["popt"],
    "large_exact": lambda s: nlsq.curve_fit_large(
        MODEL, X, Y, p0=P0, sigma=s, strategy=Exact()
    )[0],
}


@pytest.mark.parametrize("name", SIGMA_FITS)
def test_float32_sigma_is_widened_before_weighting(name):
    sigma = np.linspace(0.1, 0.3, 200, dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        narrow = SIGMA_FITS[name](sigma)
        wide = SIGMA_FITS[name](sigma.astype(np.float64))
    assert np.asarray(narrow).dtype == np.float64
    # the two calls see identical float64 weights
    np.testing.assert_allclose(narrow, wide, rtol=1e-12)


def test_require_x64_is_silent_when_on():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        require_x64()


def test_to_float64_widens_only_narrow_floats():
    tree = (X, [np.arange(3), 1.5], {"z": jnp.ones(2, jnp.float16), "n": None})
    wide = to_float64(tree)
    assert wide[0].dtype == np.float64
    assert wide[1][0].dtype == tree[1][0].dtype and wide[1][1] == 1.5
    assert wide[2]["z"].dtype == np.float64 and wide[2]["n"] is None
    complex_values = np.ones(2, np.complex64)
    assert to_float64(complex_values) is complex_values


def test_result_prediction_bands_widen_narrow_predictors():
    seen: set[str] = set()
    result = nlsq.curve_fit(_recording_model(seen), X, Y, p0=P0)
    seen.clear()
    band = result.confidence_band(X)
    assert seen == {"float64"}
    assert all(np.asarray(v).dtype == np.float64 for v in band)


@pytest.mark.parametrize(
    "call",
    [
        lambda g, v: g.safe_exp(v),
        lambda g, v: g.safe_log(v),
        lambda g, v: g.safe_sqrt(v),
        lambda g, v: g.safe_divide(v, v + 1),
        lambda g, v: g.check_gradient(v),
        lambda g, v: g.check_and_fix_jacobian(v.reshape(100, 2))[0],
        lambda g, v: g.regularize_hessian(jnp.outer(v[:3], v[:3])),
    ],
)
def test_stability_guard_computes_in_float64(call):
    out = call(nlsq.NumericalStabilityGuard(), jnp.asarray(X))
    out = out[0] if isinstance(out, tuple) else out
    assert out.dtype == np.float64


def test_float32_round_off_is_not_read_as_signal():
    """Zero-spread tolerances keep the precision the input arrived in."""
    guard = nlsq.NumericalStabilityGuard()
    residuals = np.ones(100, np.float32)
    residuals[0] += np.spacing(np.float32(1))  # one unit in the last place
    assert not guard.check_residuals(jnp.asarray(residuals))[1]
    with pytest.warns(UserWarning, match="outliers in residuals"):
        assert guard.check_residuals(jnp.asarray(residuals, jnp.float64))[1]


def test_local_jax_override_is_refused():
    """jax.enable_x64(False) wins over the global flag, so NLSQ must not compute."""
    with jax.enable_x64(False):
        for call in (
            lambda: nlsq.curve_fit(MODEL, X, Y, p0=P0),
            lambda: nlsq.config.enable_x64(True),
            require_x64,
        ):
            with pytest.raises(RuntimeError, match=r"jax\.enable_x64"):
                call()
    assert jax.config.jax_enable_x64


def _later_calls():
    """Public calls whose objects are built before x64 may be switched off."""
    unit = X[:2]
    seen: set[str] = set()
    result = nlsq.curve_fit(_recording_model(seen), X, Y, p0=P0)
    normalizer = ParameterNormalizer(P0, None)
    wrapper = NormalizedModelWrapper(MODEL, normalizer)
    loss = LossFunctionsJIT().get_loss_function("huber")
    custom = LossFunctionsJIT().get_loss_function(lambda z: jnp.stack([z, z, z]))
    zero, one = np.zeros(2, np.float32), np.ones(2, np.float32)

    def predictions():
        seen.clear()
        result.predictions  # noqa: B018 - evaluates the model
        assert seen == {"float64"}
        return result.residuals

    return {
        "predictions": predictions,
        "normalize": lambda: normalizer.normalize(P0),
        "denormalize": lambda: normalizer.denormalize(P0),
        "transform_bounds": lambda: normalizer.transform_bounds()[0],
        "wrapper": lambda: wrapper(X, *P0),
        "loss": lambda: loss(X, 1.0),
        "custom_loss": lambda: custom(X, 1.0),
        "builtin_model": lambda: nlsq.functions.exponential_decay(X, *P0),
        "to_bounds": lambda: go.transform_to_bounds(unit, zero, one),
        "from_bounds": lambda: go.transform_from_bounds(unit, zero, one),
        "latin_hypercube": lambda: go.latin_hypercube_sample(4, 2),
        "sobol": lambda: go.sobol_sample(4, 2),
        "halton": lambda: go.halton_sample(4, 2),
        "scale_samples": lambda: go.scale_samples_to_bounds(
            np.stack([unit, unit]), zero, one
        ),
        "center_samples": lambda: go.center_samples_around_p0(
            np.stack([unit, unit]), one, 0.5, zero, one
        ),
        "to_float64": lambda: to_float64(X),
    }


LATER = [
    "predictions",
    "normalize",
    "denormalize",
    "transform_bounds",
    "wrapper",
    "loss",
    "custom_loss",
    "builtin_model",
    "to_bounds",
    "from_bounds",
    "latin_hypercube",
    "sobol",
    "halton",
    "scale_samples",
    "center_samples",
    "to_float64",
]


@pytest.mark.parametrize("switched_off", [False, True])
@pytest.mark.parametrize("name", LATER)
def test_later_public_calls_stay_in_float64(name, switched_off):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        call = _later_calls()[name]
        if switched_off:
            jax.config.update("jax_enable_x64", False)
        try:
            assert call().dtype == np.float64
            assert jax.config.jax_enable_x64
        finally:
            jax.config.update("jax_enable_x64", True)


BUILTINS = {
    "linear": 2,
    "exponential_decay": 3,
    "exponential_growth": 3,
    "gaussian": 3,
    "lorentzian": 3,
    "sigmoid": 4,
    "power_law": 2,
}


@pytest.mark.parametrize("x_dtype", [np.int16, np.int32, np.uint8, np.float32])
@pytest.mark.parametrize("name", [*BUILTINS, "polynomial"])
def test_builtin_models_compute_narrow_parameters_in_float64(name, x_dtype):
    model = (
        nlsq.functions.polynomial(2)
        if name == "polynomial"
        else getattr(nlsq.functions, name)
    )
    narrow = np.linspace(0.3, 0.7, BUILTINS.get(name, 3), dtype=np.float32)
    x = np.arange(1, 6, dtype=x_dtype)
    for convert in (np.asarray, jnp.asarray):
        out = model(convert(x), *(convert(v) for v in narrow))
        assert out.dtype == np.float64
        np.testing.assert_allclose(
            out, model(x.astype(np.float64), *narrow.astype(np.float64)), rtol=1e-14
        )


def test_gaussian_with_a_tiny_float32_sigma_does_not_underflow():
    sigma = np.float32(1e-23)  # sigma**2 is zero in float32
    x = np.array([0.0, float(sigma)])
    out = nlsq.functions.gaussian(x, 1.0, 0.0, sigma)
    np.testing.assert_allclose(out, [1.0, np.exp(-0.5)], rtol=1e-14)


@pytest.mark.parametrize("switched_off", [False, True])
@pytest.mark.parametrize("name", ["huber", "soft_l1", "cauchy", "arctan"])
def test_public_rho_methods_compute_in_float64(name, switched_off):
    losses = LossFunctionsJIT()
    z = np.linspace(0.1, 3.0, 7, dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if switched_off:
            jax.config.update("jax_enable_x64", False)
        try:
            rho = getattr(losses, name)(z, cost_only=False)
            assert jax.config.jax_enable_x64
        finally:
            jax.config.update("jax_enable_x64", True)
    assert rho.dtype == np.float64
    np.testing.assert_array_equal(
        rho, getattr(losses, name)(z.astype(np.float64), cost_only=False)
    )


@pytest.mark.parametrize("dtype", [np.int32, np.uint8, np.bool_])
@pytest.mark.parametrize("name", [*BUILTINS, "polynomial"])
def test_builtin_models_compute_integer_input_in_float64(name, dtype):
    model = (
        nlsq.functions.polynomial(2)
        if name == "polynomial"
        else getattr(nlsq.functions, name)
    )
    count = BUILTINS.get(name, 3)
    x = np.array([1, 0, 1], dtype=dtype)
    expected = model(x.astype(np.float64), *[1.0] * count)
    for params in ([1] * count, [dtype(1)] * count):
        for data in (x, jnp.asarray(x), x.tolist()):
            out = model(data, *params)
            assert out.dtype == np.float64
            np.testing.assert_allclose(out, expected, rtol=1e-14)


def test_exponential_growth_of_an_integer_grid_does_not_overflow_float32():
    out = nlsq.functions.exponential_growth(np.array([0, 90], np.int32), 1, 1, 0)
    np.testing.assert_allclose(out, [1.0, np.exp(90.0)], rtol=1e-14)


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint8])
@pytest.mark.parametrize("name", ["huber", "soft_l1", "cauchy", "arctan"])
def test_public_rho_methods_compute_integer_input_in_float64(name, dtype):
    rho = getattr(LossFunctionsJIT(), name)
    z = np.array([0, 1, 200 if dtype is np.uint8 else 50_000], dtype=dtype)
    out = rho(z, cost_only=False)
    assert out.dtype == np.float64
    np.testing.assert_array_equal(out, rho(z.astype(np.float64), cost_only=False))


@pytest.mark.parametrize("dtype", [np.float32, np.int32, np.bool_])
def test_svd_of_a_narrow_or_integer_matrix_is_computed_in_float64(dtype):
    J = np.array([[1, 1], [0, 1], [1, 0], [1, 1]], dtype=dtype)
    _, s, _ = compute_svd_with_fallback(J)
    assert s.dtype == np.float64
    np.testing.assert_array_equal(s, compute_svd_with_fallback(J.astype(np.float64))[1])


@pytest.mark.parametrize("dtype", [np.float32, np.int32, np.bool_])
def test_sparse_products_of_narrow_or_integer_input_are_float64(dtype):
    J = np.array([[1, 1], [0, 1], [1, 0], [1, 1]], dtype=dtype)
    v = np.array([1, 1], dtype=dtype)
    f = np.array([1, 0, 1, 1], dtype=dtype)
    computer = SparseJacobianComputer()
    wide, v64 = J.astype(np.float64), v.astype(np.float64)
    product = computer.sparse_matrix_vector_product(csr_matrix(J), v)
    matvec, rhs = computer.sparse_normal_equations(csr_matrix(J), f)
    for got, expected in (
        (product, wide @ v64),
        (matvec(v), wide.T @ (wide @ v64)),
        (rhs, -wide.T @ f.astype(np.float64)),
    ):
        assert got.dtype == np.float64
        np.testing.assert_array_equal(got, expected)


def test_sparse_products_do_not_copy_float64_operands():
    J = csr_matrix(np.eye(3))
    v = np.ones(3)
    assert _real_to_float64(J) is J
    assert _real_to_float64(v) is v


@pytest.mark.parametrize("dtype", [np.int32, np.bool_, np.float32])
def test_cholesky_solver_accepts_integer_and_narrow_systems(dtype):
    A = np.array([[1, 0], [0, 1]], dtype=dtype)
    b = np.array([1, 0], dtype=dtype)
    solution = solve_with_cholesky_fallback(jnp.asarray(A), jnp.asarray(b))[0]
    assert solution.dtype == np.float64
    np.testing.assert_allclose(solution, [1.0, 0.0], rtol=1e-12)


def test_diagnostics_norms_of_float32_gradients_are_computed_in_float64():
    gradient = np.array([100000.0, 100003.0], dtype=np.float32)
    diagnostics = OptimizationDiagnostics()
    diagnostics.start_optimization(gradient.astype(np.float64))
    diagnostics.record_iteration(1, gradient, 1.0, gradient)
    monitor = ConvergenceMonitor()
    monitor.update(1.0, gradient, gradient)
    data = diagnostics.iteration_data[-1]
    assert data["gradient_norm"] == np.linalg.norm(gradient.astype(np.float64))
    assert data["parameters"].dtype == np.float64
    assert monitor.param_history[-1].dtype == np.float64


@pytest.mark.parametrize("dtype", [np.int32, np.float32])
def test_normalize_p0_bounds_returns_float64(dtype):
    p0 = normalize_p0_bounds(MODEL, np.ones(2, dtype), (-np.inf, np.inf))[0]
    assert p0.dtype == np.float64


@pytest.mark.parametrize(
    "dtype", [np.float16, jnp.bfloat16.dtype, np.float32, np.int32, np.bool_]
)
@pytest.mark.parametrize("name", [*BUILTINS, "polynomial"])
def test_builtin_estimate_p0_computes_in_float64(name, dtype):
    model = (
        nlsq.functions.polynomial(2)
        if name == "polynomial"
        else getattr(nlsq.functions, name)
    )
    x = (np.arange(1, 9) / 3).astype(dtype)
    y = np.array([2, 3, 5, 9, 12, 20, 31, 50]).astype(dtype) / 1
    y = y.astype(dtype)
    wide = (x.astype(np.float64), y.astype(np.float64))

    def outcome(data):
        try:
            return model.estimate_p0(*data)
        except ValueError as e:  # degenerate data is rejected the same way
            return str(e)

    assert outcome((x, y)) == outcome(wide)


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_monitors_keep_cost_histories_in_float64(dtype):
    huge = np.finfo(dtype).max
    costs = [dtype(huge * f) for f in (0.9, 0.8, 0.7, 0.6, 0.5)]
    gradient = np.ones(2)
    monitor = ConvergenceMonitor()
    wide = ConvergenceMonitor()
    diagnostics = OptimizationDiagnostics()
    diagnostics.start_optimization(gradient)
    health = GradientMonitor(DiagnosticsConfig())
    for i, cost in enumerate(costs):
        monitor.update(cost, gradient, gradient, dtype(0.5))
        wide.update(float(cost), gradient, gradient, 0.5)
        diagnostics.record_iteration(i, gradient, cost, gradient, step_size=dtype(1))
        health.record_gradient(gradient, cost)
    assert monitor.detect_stagnation() == wide.detect_stagnation()
    assert diagnostics.convergence_monitor.detect_stagnation() == (
        wide.detect_stagnation()
    )
    for history in (
        monitor.cost_history,
        monitor.step_size_history,
        health._cost_history,
    ):
        assert all(np.asarray(v).dtype == np.float64 for v in history)


def test_quiet_diagnostics_do_not_widen_an_unused_jacobian(monkeypatch):
    jacobian = np.ones((8, 2), dtype=np.float32)
    widened = []

    def recording(tree, **kwargs):
        widened.extend(x for x in jax.tree_util.tree_leaves(tree) if x is jacobian)
        return to_float64(tree, **kwargs)

    monkeypatch.setattr("nlsq.utils.diagnostics.to_float64", recording)
    for verbosity, expected in ((0, 0), (1, 1)):
        diagnostics = OptimizationDiagnostics(verbosity=verbosity)
        diagnostics.start_optimization(np.ones(2))
        diagnostics.record_iteration(1, np.ones(2), 1.0, None, jacobian)
        assert len(widened) == expected


def test_float64_data_is_not_copied_before_estimation():
    x = np.arange(4.0)
    assert to_float64((x, x), integers=True)[0] is x
    assert _real_to_float64(x) is x
    narrow = np.arange(4, dtype=jnp.bfloat16.dtype)
    assert _real_to_float64(narrow).dtype == np.float64


@pytest.mark.parametrize("dtype", [jnp.bfloat16.dtype, np.float16, np.int32])
def test_estimate_initial_parameters_computes_in_float64(dtype):
    x = np.arange(1, 7).astype(dtype)
    y = (np.arange(1, 7) ** 2).astype(dtype)
    wide = (x.astype(np.float64), y.astype(np.float64))
    auto = estimate_initial_parameters(MODEL, x, y, "auto")
    assert auto.dtype == np.float64
    np.testing.assert_array_equal(
        auto, estimate_initial_parameters(MODEL, *wide, "auto")
    )
    given = estimate_initial_parameters(MODEL, x, y, x[:2])
    assert given.dtype == np.float64


@pytest.mark.parametrize("dtype", [np.uint32, np.uint64, np.int8])
def test_monitors_do_not_wrap_integer_values(dtype):
    costs = [3, 4, 3, 4, 4]

    def outcome(convert):
        gradient = convert(np.array([1, 1]))
        monitor = ConvergenceMonitor(window_size=5)
        diagnostics = OptimizationDiagnostics()
        diagnostics.start_optimization(np.ones(2))
        diagnostics.convergence_monitor.window_size = 5
        health = GradientMonitor(DiagnosticsConfig())
        for i, cost in enumerate(costs):
            monitor.update(convert(cost), gradient, gradient, convert(1))
            diagnostics.record_iteration(i, gradient, convert(cost), gradient)
            health.record_gradient(gradient, convert(cost))
        summary = diagnostics.get_summary_statistics()
        return (
            monitor.detect_oscillation(),
            diagnostics.convergence_monitor.detect_oscillation(),
            summary["cost_reduction"],
            list(health._cost_history),
        )

    assert outcome(lambda v: np.asarray(v, dtype)[()]) == outcome(
        lambda v: np.asarray(v, np.float64)[()]
    )


def test_gradient_maximum_at_the_int8_limit_is_positive():
    diagnostics = OptimizationDiagnostics()
    diagnostics.start_optimization(np.ones(1))
    diagnostics.record_iteration(1, np.ones(1), 1.0, np.array([-128], np.int8))
    assert diagnostics.iteration_data[-1]["gradient_max"] == 128.0


# Direct entry points below the public fits; each switches x64 back on by itself.


def _line(x, a):
    return a * x


def _line_data():
    x = np.linspace(0.0, 1.0, 50, dtype=np.float32)
    return x, 2 * x, np.array([1.0], dtype=np.float32)


def _trf_driver(bounds):
    def run(tmp_path):
        x, y, p0 = _line_data()
        mask = np.ones(x.size, bool)

        def fun(p, xd, yd, m, t):
            return _line(xd, *p) - yd

        def jac(p, xd, yd, m, t):
            return xd[:, None] * jnp.ones(1)

        arguments = {
            "fun": fun,
            "xdata": x,
            "ydata": y,
            "jac": jac,
            "data_mask": mask,
            "transform": None,
            "x0": p0,
            "f0": fun(p0, x, y, mask, None),
            "J0": jac(p0, x, y, mask, None),
            "lb": np.full(1, -bounds),
            "ub": np.full(1, bounds),
            "ftol": 1e-8,
            "xtol": 1e-8,
            "gtol": 1e-8,
            "max_nfev": 100,
            "f_scale": 1.0,
            "x_scale": np.ones(1),
            "loss_function": None,
            "tr_options": {},
            "verbose": 0,
        }
        return lambda: TrustRegionReflective().trf(**arguments).x

    return run


def _phase(cls):
    def run(tmp_path):
        x, y, p0 = _line_data()
        phase = cls(HybridStreamingConfig(), _line)
        return lambda: phase.run((x, y), p0, [], {})["best_params"]

    return run


def _orchestrator(tmp_path):
    x, y, p0 = _line_data()
    orchestrator = PhaseOrchestrator(HybridStreamingConfig())

    def call():
        orchestrator.initialize_phases(_line, None)
        return orchestrator.run((x, y), p0)["final_params"]

    return call


def _streaming_checkpoint(tmp_path):
    manager = CheckpointManager(HybridStreamingConfig())
    path = tmp_path / "c.h5"
    manager.save(
        path,
        CheckpointState(
            current_phase=2,
            normalized_params=jnp.ones(1),
            phase1_optimizer_state=None,
            phase2_JTJ_accumulator=None,
            phase2_JTr_accumulator=None,
            best_params_global=jnp.ones(1),
            best_cost_global=1.0,
            phase_history=[],
            normalizer=None,
            tournament_selector=None,
            multistart_candidates=None,
        ),
    )
    return lambda: manager.load(path).normalized_params


def _evosax_state():
    from evosax.algorithms import CMA_ES

    es = CMA_ES(population_size=8, solution=jnp.zeros(3))
    return es.init(jax.random.key(0), jnp.zeros(3), es.default_params)


def _evosax_restore(tmp_path):
    state = _evosax_state()
    saved = serialize_evosax_state(state)
    return lambda: deserialize_evosax_state(saved, state).mean


def _cmaes_checkpoint(tmp_path):
    saved = serialize_evosax_state(_evosax_state())
    saved.pop("generation_counter")
    state = CMAESCheckpointState(
        generation_counter=1, **saved, key_data=np.array([1, 2], dtype=np.uint32)
    )
    fingerprint = compute_fingerprint(
        model_id="m",
        xdata=np.arange(3.0),
        ydata=np.arange(3.0),
        sigma=None,
        bounds=(np.zeros(3), np.ones(3)),
        config_fields={},
    )
    manager = HPCCheckpointManager()
    path = tmp_path / "c.h5"
    manager.save(path, state, fingerprint)
    return lambda: manager.load(path, fingerprint).mean


def _optimizer_weights(tmp_path):
    optimizer = nlsq.AdaptiveHybridStreamingOptimizer(HybridStreamingConfig())

    def call():
        optimizer.set_residual_weights(np.array([1.0, 2.0]))
        return optimizer._residual_weights_jax

    return call


def _phase_weights(tmp_path):
    phase = WarmupPhase(HybridStreamingConfig(), _line)

    def call():
        phase.set_residual_weights(np.array([1.0, 2.0]))
        return phase._residual_weights

    return call


def _kernel_inputs():
    x, y, _ = _line_data()
    return x, y, np.array([1.0])


def _bounds_context(tmp_path):
    return lambda: BoundsContext.from_bounds(np.zeros(1), np.ones(1)).lb


def _run_pass(tmp_path):
    x, y, theta = _kernel_inputs()
    stats = make_chunk_stats(_line, weighted=False)
    return lambda: run_pass(stats, theta, (x, y, None), x.size)[2]


def _tsqr(tmp_path):
    x, y, theta = _kernel_inputs()
    return lambda: tsqr_r_factor(_line, theta, (x, y, None), x.size, weighted=False)


def _chunk_stats(tmp_path):
    x, y, theta = _kernel_inputs()
    equations = NormalEquations(_line, chunk=x.size)
    return lambda: equations.chunk_stats(theta, x, y, np.ones(x.size, bool))[2]


def _model_contract(tmp_path):
    x, _, theta = _kernel_inputs()

    def call():
        seen: set[str] = set()

        def model(xb, a):
            seen.update((str(xb.dtype), str(a.dtype)))
            return a * xb

        check_model_contract(model, theta, x)
        assert seen == {"float64"}
        return theta  # the probe returns nothing

    return call


def _warmup_loss(tmp_path):
    x, y, theta = _kernel_inputs()

    def call():
        loss = build_warmup_loss(
            lambda p, xb: p[0] * xb,
            denormalize=lambda p: p,
            var_reg_enabled=False,
            var_lambda=0.0,
            var_indices=None,
        )
        return jax.tree_util.tree_leaves(loss(theta, x, y))[0]

    return call


def _checkpoint_array(tmp_path):
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("a", data=np.ones(2))

    def call():
        with h5py.File(path, "r") as f:
            return read_checkpoint_array(f["a"], "a")

    return call


ENTRY_POINTS = {
    "bounds_context": _bounds_context,
    "run_pass": _run_pass,
    "tsqr_r_factor": _tsqr,
    "normal_equations_chunk_stats": _chunk_stats,
    "check_model_contract": _model_contract,
    "build_warmup_loss": _warmup_loss,
    "clip_to_radius": lambda tmp_path: lambda: clip_to_radius(np.array([3.0]), 1.0),
    "project_to_bounds": lambda tmp_path: lambda: project_to_bounds(np.ones(1), None),
    "read_checkpoint_array": _checkpoint_array,
    "infer_bounds": lambda tmp_path: lambda: infer_bounds(*_kernel_inputs())[0],
    "auto_select_algorithm": lambda tmp_path: (
        lambda: auto_select_algorithm(_line, *_kernel_inputs()[:2]) and np.ones(1)
    ),
    "cached_jit": lambda tmp_path: lambda: cached_jit(lambda a: a * a)(np.ones(1)),
    "list_model_output": lambda tmp_path: lambda: model_output([0.1, 0.2]),
    "optimizer_residual_weights": _optimizer_weights,
    "phase_residual_weights": _phase_weights,
    "trf": _trf_driver(np.inf),
    "trf_bounded": _trf_driver(10.0),
    "warmup_phase": _phase(WarmupPhase),
    "gauss_newton_phase": _phase(GaussNewtonPhase),
    "phase_orchestrator": _orchestrator,
    "streaming_checkpoint_load": _streaming_checkpoint,
    "evosax_state_restore": _evosax_restore,
    "cmaes_checkpoint_load": _cmaes_checkpoint,
}


@pytest.mark.parametrize("name", ENTRY_POINTS)
def test_direct_entry_points_switch_x64_back_on(name, tmp_path):
    call = ENTRY_POINTS[name](tmp_path)  # set up with x64 on
    jax.config.update("jax_enable_x64", False)
    try:
        with pytest.warns(UserWarning, match="switched it back on"):
            out = call()
        assert jax.config.jax_enable_x64
        assert out.dtype == np.float64
    finally:
        jax.config.update("jax_enable_x64", True)


NARROW = np.ones(1, np.float32)
NARROW_HELPERS = {
    "bounds_context": lambda: (
        BoundsContext.from_bounds(0 * NARROW, NARROW, NARROW).lb_scaled
    ),
    "clip_to_radius": lambda: clip_to_radius(jnp.asarray(NARROW), 10.0),
    "project_gradient": lambda: project_gradient(
        jnp.asarray(NARROW), jnp.asarray(NARROW), None
    )[1],
}


@pytest.mark.parametrize("name", NARROW_HELPERS)
def test_helpers_widen_narrow_input(name):
    assert NARROW_HELPERS[name]().dtype == np.float64


def test_checkpoint_arrays_are_widened_but_integers_are_not(tmp_path):
    with h5py.File(tmp_path / "a.h5", "w") as f:
        f.create_dataset("narrow", data=NARROW)
        f.create_dataset("count", data=np.arange(2, dtype=np.int32))
    with h5py.File(tmp_path / "a.h5", "r") as f:
        assert read_checkpoint_array(f["narrow"], "narrow").dtype == np.float64
        assert read_checkpoint_array(f["count"], "count").dtype == np.int32


def test_restored_tournament_losses_are_float64():
    config = GlobalOptimizationConfig()
    state = TournamentSelector(np.stack([P0, P0]), config).to_checkpoint()
    state["cumulative_losses"] = state["cumulative_losses"].astype(np.float32)
    restored = TournamentSelector.from_checkpoint(state, config)
    assert restored.cumulative_losses.dtype == np.float64


def test_list_output_keeps_its_digits_when_x64_is_off(x64_off):
    with pytest.warns(UserWarning, match="switched it back on"):
        out = model_output([0.1, np.float64(1e-50)])
    assert out.tolist() == [0.1, 1e-50]


# User code that runs during a fit can switch the flag off; NLSQ restores it.


def _switch_off(*args, **kwargs):
    jax.config.update("jax_enable_x64", False)


def _batches(hook):
    for i in range(0, 200, 50):
        yield X[i : i + 50], Y[i : i + 50]
        hook()


def _exact_from_factory(hook):
    return exact_lm_fit(MODEL, lambda n: _batches(hook), None, P0, chunk_size=50).x


def _tournament_from_batches(hook):
    selector = TournamentSelector(
        np.stack([P0, P0 * np.float32(1.1)]),
        GlobalOptimizationConfig(elimination_rounds=1, batches_per_round=2),
    )
    return selector.run_tournament(_batches(hook), MODEL, top_m=1)[0]


def _fit_with_callback(**options):
    return lambda hook: nlsq.curve_fit(
        MODEL, X, Y, p0=P0, callback=lambda *a, **k: hook(), **options
    )


MID_FIT = {
    "callback_trf": lambda hook: _fit_with_callback()(hook)[0],
    "callback_bounded": lambda hook: _fit_with_callback(bounds=BOUNDS)(hook)[0],
    "callback_lm": lambda hook: _fit_with_callback(method="lm")(hook)[0],
    "callback_return_eval": lambda hook: _fit_with_callback(return_eval=True)(hook)[2],
    "callback_least_squares": lambda hook: (
        nlsq.LeastSquares()
        .least_squares(MODEL, P0, xdata=X, ydata=Y, callback=lambda *a, **k: hook())
        .x
    ),
    "chunk_factory": _exact_from_factory,
    "tournament_batches": _tournament_from_batches,
}


@pytest.mark.parametrize("name", MID_FIT)
def test_switching_x64_off_during_a_fit_does_not_change_it(name):
    expected = MID_FIT[name](lambda: None)
    try:
        with pytest.warns(UserWarning, match="switched it back on"):
            got = MID_FIT[name](_switch_off)
        assert jax.config.jax_enable_x64
    finally:
        jax.config.update("jax_enable_x64", True)
    np.testing.assert_array_equal(got, expected)


# User code that raises after switching the flag off: the flag comes back and the
# user's exception is the one that propagates, even with warnings escalated.


def _off_and_raise(*args, **kwargs):
    _switch_off()
    raise KeyError("user code")


def _failing_batches(*args):
    yield X[:50], Y[:50]
    _off_and_raise()


class _Estimating:
    def __call__(self, x, a):
        return a * x

    estimate_p0 = staticmethod(_off_and_raise)


RAISING = {
    "model_curve_fit": lambda: nlsq.curve_fit(_off_and_raise, X, Y, p0=P0),
    "model_least_squares": lambda: nlsq.LeastSquares().least_squares(
        _off_and_raise, P0, xdata=X, ydata=Y
    ),
    "model_trf": lambda: _trf_driver_with(_off_and_raise),
    "model_exact": lambda: nlsq.curve_fit_large(
        _off_and_raise, X, Y, p0=P0, strategy=Exact()
    ),
    "model_hybrid": lambda: nlsq.AdaptiveHybridStreamingOptimizer().fit(
        (X, Y), _off_and_raise, P0
    ),
    "model_cmaes": lambda: CMAESOptimizer().fit(
        _off_and_raise, X, Y, p0=P0, bounds=BOUNDS
    ),
    "model_multistart": lambda: MultiStartOrchestrator().fit(
        _off_and_raise, X, Y, p0=P0, bounds=BOUNDS
    ),
    "model_tournament": lambda: _tournament(_off_and_raise),
    "model_result": lambda: call_model(_off_and_raise, X, P0),
    "chunk_factory": lambda: exact_lm_fit(
        MODEL, _failing_batches, None, P0, chunk_size=50
    ),
    "tournament_batches": lambda: TournamentSelector(
        np.stack([P0, P0]),
        GlobalOptimizationConfig(elimination_rounds=1, batches_per_round=2),
    ).run_tournament(_failing_batches(), MODEL, top_m=1),
    "estimate_p0": lambda: nlsq.curve_fit(_Estimating(), X, Y, p0="auto"),
    "callback": lambda: call_user_callback(_off_and_raise, 0, 1.0, P0, {}),
}


def _trf_driver_with(fun):
    x, y = X.astype(float), Y.astype(float)
    return TrustRegionReflective().trf(
        fun=fun,
        xdata=x,
        ydata=y,
        jac=fun,
        data_mask=np.ones(x.size, bool),
        transform=None,
        x0=P0.astype(float),
        f0=y,
        J0=np.ones((x.size, 3)),
        lb=np.full(3, -np.inf),
        ub=np.full(3, np.inf),
        ftol=1e-8,
        xtol=1e-8,
        gtol=1e-8,
        max_nfev=20,
        f_scale=1.0,
        x_scale=np.ones(3),
        loss_function=None,
        tr_options={},
        verbose=0,
    )


# these paths turn a failing model into a fallback or their own error
SWALLOWING = {
    "model_hybrid",
    "model_cmaes",
    "model_multistart",
    "model_tournament",
    "estimate_p0",
}


@pytest.mark.parametrize("name", RAISING)
def test_x64_is_restored_when_user_code_raises(name):
    expected = (
        contextlib.suppress(Exception)
        if name in SWALLOWING
        else pytest.raises(KeyError, match="user code")
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with expected:
                RAISING[name]()
        assert jax.config.jax_enable_x64
    finally:
        jax.config.update("jax_enable_x64", True)


def test_stop_optimization_is_not_replaced_by_the_restore_warning():
    def callback(*args, **kwargs):
        _switch_off()
        raise StopOptimization("done")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(StopOptimization):
                call_user_callback(callback, 0, 1.0, P0, {})
        assert jax.config.jax_enable_x64
    finally:
        jax.config.update("jax_enable_x64", True)


def test_model_returning_float64_after_switching_off_is_restored():
    def model(x, a):
        _switch_off()
        return np.asarray(x) * a

    try:
        with pytest.warns(UserWarning, match="switched it back on"):
            result = CurveFitResult(xdata=np.arange(4.0), popt=[2.0], model=model)
            assert result.predictions.dtype == np.float64
        assert jax.config.jax_enable_x64
    finally:
        jax.config.update("jax_enable_x64", True)


def test_a_plugin_cannot_narrow_the_next_one():
    seen = []

    class Switch:
        name = "switch"

        def analyze(self, jacobian, parameters, residuals, **context):
            _switch_off()
            return PluginResult(plugin_name=self.name, available=True)

    class Observe:
        name = "observe"

        def analyze(self, jacobian, parameters, residuals, **context):
            seen.append(jnp.asarray(residuals) ** 2)
            return PluginResult(plugin_name=self.name, available=True)

    saved = dict(PluginRegistry._plugins)
    PluginRegistry.clear()
    try:
        PluginRegistry.register(Switch())
        PluginRegistry.register(Observe())
        with pytest.warns(UserWarning, match="switched it back on"):
            run_plugins(np.ones((2, 1)), np.ones(1), np.full(2, 1e20))
        assert jax.config.jax_enable_x64
        assert seen[0].dtype == np.float64 and np.isfinite(seen[0]).all()
    finally:
        PluginRegistry._plugins.clear()
        PluginRegistry._plugins.update(saved)
        jax.config.update("jax_enable_x64", True)


def test_loading_a_custom_model_restores_x64(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # model files must be under the working directory
    path = tmp_path / "model.py"
    path.write_text(
        "import jax\n"
        "jax.config.update('jax_enable_x64', False)\n"
        "def model(x, a):\n"
        "    return a * x\n"
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ModelRegistry().get_model(
                "model",
                {
                    "type": "custom",
                    "path": str(path),
                    "function": "model",
                    "trusted": True,
                },
            )
        assert jax.config.jax_enable_x64
    finally:
        jax.config.update("jax_enable_x64", True)


# Narrow data is widened before NLSQ computes statistics or saves it.

HUGE = np.array([0.0, -1e20, 1e20], np.float32)


def test_r_squared_of_narrow_observations():
    result = CurveFitResult(ydata=HUGE, fun=HUGE / 2)
    assert result.r_squared == pytest.approx(0.75)
    exported = ResultExporter()._calculate_statistics({"fun": HUGE / 2, "ydata": HUGE})
    assert exported["r_squared"] == pytest.approx(0.75)


def test_exported_r_squared_is_omitted_when_the_total_overflows():
    huge = np.array([0.0, -1e200, 1e200])
    with np.errstate(over="ignore"):
        exported = ResultExporter()._calculate_statistics(
            {"fun": huge / 2, "ydata": huge}
        )
    assert "r_squared" not in exported


def test_confidence_intervals_of_a_narrow_covariance():
    pcov = np.full((1, 1), 0.1, np.float32)
    narrow = CurveFitResult(ydata=np.arange(5.0), popt=[1.0], pcov=pcov)
    wide = CurveFitResult(ydata=np.arange(5.0), popt=[1.0], pcov=pcov.astype(float))
    np.testing.assert_array_equal(
        narrow.confidence_intervals(), wide.confidence_intervals()
    )


def test_chunk_stats_widens_its_inputs():
    equations = NormalEquations(lambda x, a: a * x * x, chunk=2)
    x = jnp.array([1e20, 1.5e20], jnp.float32)
    out = equations.chunk_stats(
        jnp.ones(1, jnp.float32), x, jnp.zeros(2, jnp.float32), jnp.ones(2, bool)
    )
    assert all(np.isfinite(np.asarray(v)).all() for v in out)


def test_hybrid_checkpoint_is_written_in_float64(tmp_path, x64_off):
    state = CheckpointState(
        current_phase=2,
        normalized_params=NARROW,
        phase1_optimizer_state=None,
        phase2_JTJ_accumulator=np.eye(1, dtype=np.float32),
        phase2_JTr_accumulator=NARROW,
        best_params_global=NARROW,
        best_cost_global=np.float32(1.25),
        phase_history=[],
        normalizer=None,
        tournament_selector=None,
        multistart_candidates=np.ones((2, 1), np.float32),
    )
    with pytest.warns(UserWarning, match="switched it back on"):
        CheckpointManager(HybridStreamingConfig()).save(tmp_path / "a.h5", state)
    assert jax.config.jax_enable_x64
    names = []
    with h5py.File(tmp_path / "a.h5", "r") as f:
        f.visititems(
            lambda name, item: (
                names.append((name, item.dtype))
                if isinstance(item, h5py.Dataset) and item.dtype.kind == "f"
                else None
            )
        )
    assert names and {d for _, d in names} == {np.dtype(np.float64)}, names


def test_serialized_cmaes_state_is_float64():
    state = CMAESCheckpointState(
        **{name: np.ones(1, np.float32) for name in _EVOSAX_ARRAY_FIELDS},
        generation_counter=1,
        key_data=np.zeros(2, np.uint32),
        key_impl=None,
        popsize=4,
        fitness_history=[],
    )
    out = serialize_evosax_state(state)
    assert {v.dtype for v in out.values() if hasattr(v, "dtype")} == {
        np.dtype(np.float64)
    }


def test_direct_cache_call_restores_x64():
    values = np.array([1e20])
    compiled = UnifiedCache().get_or_compile(lambda a: a * a, (values,), {})
    jax.config.update("jax_enable_x64", False)
    try:
        with pytest.warns(UserWarning, match="switched it back on"):
            out = compiled(values)
        assert out.dtype == np.float64 and np.isfinite(out).all()
    finally:
        jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("stage", ["eval_shape", "lower", "trace"])
def test_cached_function_staging_methods_restore_x64(stage):
    values = np.array([1e20])
    compiled = UnifiedCache().get_or_compile(lambda a: a * a, (values,), {})
    jax.config.update("jax_enable_x64", False)
    try:
        with pytest.warns(UserWarning, match="switched it back on"):
            staged = getattr(compiled, stage)(values)
        assert jax.config.jax_enable_x64
        if stage == "eval_shape":
            assert staged.dtype == np.float64
    finally:
        jax.config.update("jax_enable_x64", True)


def test_widened_covariance_still_takes_edits():
    result = CurveFitResult(x=np.ones(2), pcov=np.eye(2, dtype=np.float32))
    result.pcov[0, 0] = 3.0
    assert result.pcov[0, 0] == 3.0
    assert result["pcov"].dtype == np.float64


def test_gui_state_holds_observations_in_float64():
    pytest.importorskip("PySide6")
    from nlsq.gui_qt.app_state import AppState

    state = AppState()
    wide = np.linspace(0.0, 1.0, 3)
    state.set_data(wide, NARROW.repeat(3), None)
    assert state.state.xdata is wide  # the data page compares identity
    assert state.state.ydata.dtype == np.float64
    assert state.state.sigma is None
    state.set_data(wide, wide * 1j, None)
    assert np.iscomplexobj(state.state.ydata)  # never silently dropped
