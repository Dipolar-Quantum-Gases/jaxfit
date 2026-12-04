"""Regression tests for review 2026-11-26, batch B5 (global optimization, precision)."""

import warnings
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from nlsq.global_optimization import (
    CMAESConfig,
    CMAESOptimizer,
    GlobalOptimizationConfig,
    TournamentSelector,
)
from nlsq.global_optimization.bounds_transform import transform_to_bounds
from nlsq.global_optimization.checkpoint import (
    CMAESCheckpointState,
    HPCCheckpointManager,
    compute_fingerprint,
    deserialize_key,
    serialize_key,
)
from nlsq.global_optimization.cmaes_config import is_evosax_available
from nlsq.global_optimization.method_selector import MethodSelector
from nlsq.global_optimization.multi_start import MultiStartOrchestrator
from nlsq.precision.algorithm_selector import auto_select_algorithm
from nlsq.precision.bound_inference import analyze_bounds_quality
from nlsq.precision.parameter_normalizer import ParameterNormalizer
from nlsq.result import OptimizeWarning


def _constant(x, a):
    return jnp.ones_like(x) * a


def test_c01_transform_stays_inside_wide_ratio_bounds():
    lb = jnp.array([-1e12, 0.0])
    ub = jnp.array([-1e-6, 1.0])
    z = jnp.array([[40.0, 40.0], [1e3, -1e3], [-1e3, 1e3]])
    out = transform_to_bounds(z, lb, ub)
    assert bool(jnp.all((out >= lb) & (out <= ub)))


@pytest.mark.parametrize("rounds", [0, 2])
def test_c02_zero_weight_batch_neither_counts_nor_eliminates(rounds):
    x = np.arange(8.0)
    good = (x, np.full(8, 5.0), np.ones(8))
    scalar_inf = (x, np.full(8, 50.0), np.inf)
    all_inf = (x, np.full(8, 50.0), np.full(8, np.inf))
    config = GlobalOptimizationConfig(
        n_starts=2,
        elimination_rounds=rounds,
        elimination_fraction=0.5,
        batches_per_round=1,
    )
    # Elimination breaks ties against the first row, the initial round for it.
    candidates = [[5.0], [0.0]] if rounds else [[0.0], [5.0]]
    selector = TournamentSelector(np.array(candidates), config)
    best = selector.run_tournament(iter([scalar_inf, all_inf, good]), _constant)
    assert best[0][0] == 5.0
    assert selector.total_batches_evaluated == 1


def test_c02_partly_weighted_batch_counts_only_weighted_rows():
    x = np.arange(4.0)
    sigma = np.array([1.0, 1.0, np.inf, np.inf])
    config = GlobalOptimizationConfig(
        n_starts=2, elimination_rounds=0, batches_per_round=1
    )
    selector = TournamentSelector(np.array([[0.0], [1.0]]), config)
    selector.run_tournament(iter([(x, np.full(4, 3.0), sigma)]), _constant)
    np.testing.assert_array_equal(selector.obs_counts, [2.0, 2.0])
    np.testing.assert_allclose(selector.cumulative_losses, [9.0, 4.0])


def test_c03_zero_p0_gets_positive_scale():
    for bounds in (None, ([-1.0, 0.0], [np.inf, np.inf])):
        normalizer = ParameterNormalizer(np.array([0.0, 1.0]), bounds)
        normalized = normalizer.normalize(np.array([0.0, 1.0]))
        assert bool(jnp.all(normalizer.scales > 0))
        assert bool(jnp.all(jnp.isfinite(normalized)))


def _checkpoint(tmp_path, key, **extra):
    fingerprint = compute_fingerprint(
        "m", np.arange(3.0), np.arange(3.0), None, (np.zeros(1), np.ones(1)), {}
    )
    vec, mat = jnp.zeros(1), jnp.eye(1)
    state = CMAESCheckpointState(
        generation_counter=1,
        mean=vec,
        std=jnp.array(0.5),
        p_std=vec,
        p_c=vec,
        C=mat,
        B=mat,
        D=vec,
        best_solution=vec,
        best_fitness=1.0,
        key_data=serialize_key(key),
        popsize=4,
        **extra,
    )
    manager = HPCCheckpointManager()
    manager.save(tmp_path / "c.h5", state, fingerprint)
    return manager.load(tmp_path / "c.h5", fingerprint)


@pytest.mark.parametrize("impl", ["rbg", "unsafe_rbg", "threefry2x32"])
def test_c04_checkpoint_keeps_prng_implementation(tmp_path, impl):
    key = jax.random.key(42, impl=impl)
    loaded = _checkpoint(tmp_path, key, key_impl=impl)
    restored = deserialize_key(loaded.key_data, loaded.key_impl)
    assert jax.random.key_impl(restored) == impl
    np.testing.assert_array_equal(
        jax.random.key_data(jax.random.split(restored)),
        jax.random.key_data(jax.random.split(key)),
    )


def test_c04_checkpoint_without_implementation_loads_with_default(tmp_path):
    key = jax.random.key(42)
    loaded = _checkpoint(tmp_path, key)  # the layout older versions wrote
    assert loaded.key_impl is None
    restored = deserialize_key(loaded.key_data, loaded.key_impl)
    assert jax.random.key_impl(restored) == jax.random.key_impl(key)


@pytest.mark.skipif(not is_evosax_available(), reason="evosax not installed")
def test_c04_resume_under_another_default_matches_uninterrupted(tmp_path):
    x = np.arange(6.0)

    def history(generations, **checkpoint):
        config = CMAESConfig(
            seed=7,
            popsize=4,
            max_generations=generations,
            restart_strategy="none",
            refine_with_nlsq=False,
            **checkpoint,
        )
        result = CMAESOptimizer(config).fit(
            _constant, x, 2 * np.ones_like(x), bounds=(-10.0, 10.0)
        )
        return result["cmaes_diagnostics"]["fitness_history"]

    opts = {
        "checkpoint_dir": str(tmp_path),
        "run_id": "resume",
        "model_id": "constant",
        "checkpoint_interval": 1,
    }
    default = jax.config.jax_default_prng_impl
    try:
        jax.config.update("jax_default_prng_impl", "rbg")
        expected = history(5)
        history(1, **opts)
        jax.config.update("jax_default_prng_impl", "unsafe_rbg")
        resumed = history(5, **opts)
    finally:
        jax.config.update("jax_default_prng_impl", default)
    np.testing.assert_allclose(resumed, expected)


def test_c05_integer_bounds_are_analyzed_like_float_bounds():
    analysis = analyze_bounds_quality(
        (np.array([-100], dtype=np.int8), np.array([100], dtype=np.int8)),
        np.array([1], dtype=np.int8),
    )
    np.testing.assert_allclose(analysis["bound_ratios"], [200.0])
    assert analysis["loose_parameters"] == [0]
    assert analysis["tight_parameters"] == []


def test_c06_explicit_cmaes_fallback_warns_and_auto_does_not():
    with patch(
        "nlsq.global_optimization.method_selector.is_evosax_available",
        return_value=False,
    ):
        with pytest.warns(UserWarning, match="evosax"):
            assert MethodSelector().select("cmaes", [-1.0], [1.0]) == "multi-start"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert MethodSelector().select("auto", [0, 0], [1, 1e6]) == "multi-start"


def test_multistart_p0_estimate_skips_zero_weight_rows():
    """Saturated rows with sigma=inf drove the p0=None estimate to a wrong fit."""
    from nlsq import curve_fit
    from nlsq.core.functions import gaussian

    x = np.r_[-6.0, -5.9, np.linspace(0.0, 6.0, 21)]
    y = 2.0 * np.exp(-0.5 * ((x - 3.0) / 0.25) ** 2)
    y[:2] = 1e6
    sigma = np.r_[np.inf, np.inf, np.ones(21)]
    result = curve_fit(gaussian, x, y, sigma=sigma, check_finite=False, multistart=True)
    np.testing.assert_allclose(result.popt, [2.0, 3.0, 0.25], rtol=1e-6)


def test_r2_c01_transform_resolves_values_next_to_upper_bound():
    lb, ub, target = -1e12, -1e-6, -5e-6
    logit = np.log((target - lb) / (ub - target))
    out = transform_to_bounds(jnp.array([logit]), jnp.array([lb]), jnp.array([ub]))
    np.testing.assert_allclose(out, [target], rtol=1e-6)


@pytest.mark.parametrize("rounds", [0, 1])
@pytest.mark.parametrize(
    ("x", "y"),
    [
        ([1.0, 1.0, -1.0, 1.0], [5.0, 5.0, 5.0, 5.0]),  # model is NaN on the row
        ([1.0, 1.0, 1.0, 1.0], [5.0, 5.0, np.nan, 5.0]),  # y is NaN on the row
    ],
)
def test_r2_c02_nonfinite_zero_weight_row_does_not_disqualify(rounds, x, y):
    config = GlobalOptimizationConfig(
        n_starts=2, elimination_rounds=rounds, batches_per_round=1
    )
    selector = TournamentSelector(np.array([[0.0], [5.0]]), config)
    batch = (np.array(x), np.array(y), np.array([1.0, 1.0, np.inf, 1.0]))
    best = selector.run_tournament(iter([batch]), lambda x, a: a * jnp.sqrt(x))
    assert best[0][0] == 5.0
    assert selector.numerical_failures == 0


def _weighted_cmaes(x, y, sigma):
    config = CMAESConfig(
        seed=42,
        popsize=8,
        max_generations=40,
        restart_strategy="none",
        refine_with_nlsq=False,
    )
    return CMAESOptimizer(config).fit(
        _constant, x, y, p0=[2.0], bounds=(-10.0, 10.0), sigma=sigma
    )


@pytest.mark.skipif(not is_evosax_available(), reason="evosax not installed")
@pytest.mark.parametrize("shape", [(6, 1, 1), (1, 6, 1), (1, 1, 1)])
def test_r2_c03_cmaes_rejects_sigma_that_would_broadcast(shape):
    with pytest.raises(ValueError, match="sigma must"):
        _weighted_cmaes(np.arange(6.0), np.arange(6.0), np.full(shape, 2.0))


@pytest.mark.skipif(not is_evosax_available(), reason="evosax not installed")
def test_r2_c03_cmaes_keeps_sigma_shaped_like_nd_ydata():
    shape = (2, 3, 2)
    result = _weighted_cmaes(np.zeros(shape), np.full(shape, 3.0), np.ones(shape))
    np.testing.assert_allclose(result["popt"], [3.0], rtol=1e-3)


def test_r2_c04_feasibility_is_checked_on_the_integer_values():
    ref = 2**53  # ref + 1 rounds down to ref in float64
    analysis = analyze_bounds_quality(
        (np.array([ref + 1], np.int64), np.array([ref + 2], np.int64)),
        np.array([ref], np.int64),
    )
    assert analysis["is_feasible"] is False


@pytest.mark.parametrize("chunk", [None, 1024])
def test_cmaes_accepts_a_length_one_constant_model(chunk):
    """curve_fit broadcasts a (1,) model output; method="cmaes" raised."""
    from nlsq import curve_fit
    from nlsq.global_optimization import CMAESConfig

    x = np.linspace(0.0, 1.0, 3000)
    result = curve_fit(
        lambda x, a: jnp.atleast_1d(a),
        x,
        np.full(x.size, 3.0),
        method="cmaes",
        bounds=([-10.0], [10.0]),
        cmaes_config=CMAESConfig(
            max_generations=20,
            popsize=8,
            restart_strategy="none",
            data_chunk_size=chunk,
            seed=0,
        ),
    )
    np.testing.assert_allclose(result.popt, [3.0], rtol=1e-6)
    assert result.success


@pytest.mark.parametrize("wrap", [jnp.asarray, jnp.atleast_1d])
def test_cmaes_chunking_rejects_a_batch_dependent_size_one_model(wrap):
    """A mean-of-x model returns one value per block, so chunking changes it."""
    from nlsq import curve_fit
    from nlsq.global_optimization import CMAESConfig

    x = np.linspace(0.0, 25.0, 4096)
    with pytest.raises(ValueError, match="batch-dependent"):
        curve_fit(
            lambda x, a: wrap(a * jnp.mean(x)),
            x,
            np.full(x.size, 40.0),
            method="cmaes",
            bounds=([0.0], [10.0]),
            cmaes_config=CMAESConfig(max_generations=5, data_chunk_size=1024),
        )


@pytest.mark.skipif(not is_evosax_available(), reason="evosax not installed")
def test_a01_bipop_unmeasurable_spread_is_not_ftol_convergence():
    """Five generations with < 2 finite candidates reported ftol and success=True."""

    def band(x, a, b):
        return jnp.where((a > 0.49) & (a < 0.51), a * x + b, jnp.nan)

    x = np.linspace(0.0, 5.0, 30)
    cfg = CMAESConfig(
        popsize=4,
        max_generations=20,
        sigma=2.0,
        restart_strategy="bipop",
        max_restarts=0,
        seed=1,
        refine_with_nlsq=False,
    )
    with pytest.warns(OptimizeWarning, match="without converging"):
        result = CMAESOptimizer(cfg).fit(
            band, x, 0.2 * x + 1.0, p0=[1.0, 1.0], bounds=([0, -10], [100, 10])
        )
    diagnostics = result["cmaes_diagnostics"]
    # the best point is finite and the run still ends after the 5-generation streak
    assert np.isfinite(diagnostics["best_fitness"])
    assert diagnostics["total_generations"] == 5
    assert diagnostics["convergence_reason"] == "max_restarts"
    assert not result["success"]


def test_a03_tournament_accepts_a_length_one_constant_model():
    x = np.arange(8.0)
    config = GlobalOptimizationConfig(
        n_starts=2,
        elimination_rounds=1,
        elimination_fraction=0.5,
        batches_per_round=1,
    )
    selector = TournamentSelector(np.array([[0.0], [5.0]]), config)
    best = selector.run_tournament(
        iter([(x, np.full(8, 5.0))]), lambda x, a: jnp.atleast_1d(a)
    )
    assert best[0][0] == 5.0
    assert selector.numerical_failures == 0


@pytest.mark.parametrize(
    "bounds", [(-np.inf, np.inf), (-np.inf, 10.0), (-10.0, np.inf)]
)
def test_a04_infinite_bound_at_zero_p0_is_loose_not_nan(bounds):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        analysis = analyze_bounds_quality(
            (np.array([bounds[0]]), np.array([bounds[1]])), np.array([0.0])
        )
    assert analysis["bound_ratios"][0] == np.inf
    assert analysis["loose_parameters"] == [0]


@pytest.mark.parametrize("x", [[0, 1, -1], jnp.array([0, 1, -1])], ids=["list", "int"])
def test_a06_transform_to_bounds_accepts_lists_and_integers(x):
    lb, ub = jnp.zeros(3), jnp.array([1.0, 10.0, 100.0])
    expected = transform_to_bounds(jnp.array([0.0, 1.0, -1.0]), lb, ub)
    np.testing.assert_allclose(transform_to_bounds(x, lb, ub), expected)


@pytest.mark.parametrize("n_starts", [0, 2])
def test_a07_multistart_timeit_result_carries_diagnostics(n_starts):
    x = np.linspace(0.0, 1.0, 20)
    orchestrator = MultiStartOrchestrator(GlobalOptimizationConfig(n_starts=n_starts))
    out = orchestrator.fit(
        lambda x, a: a * x, x, 2.0 * x, p0=[1.0], bounds=([0], [5]), timeit=True
    )
    assert out[2]["multistart_diagnostics"]["n_starts_configured"] == n_starts


def test_a08_one_nan_does_not_change_the_data_recommendations():
    x = np.linspace(0.0, 10.0, 101)
    y = 2.0 * x + 1.0
    y[::5] += 500.0
    x_nan, y_nan = np.append(x, [11.0, np.nan]), np.append(y, [np.nan, 1.0])

    def line(x, a, b):
        return a * x + b

    clean = auto_select_algorithm(line, x, y)
    assert clean["loss"] != "linear"
    assert auto_select_algorithm(line, x_nan, y_nan) == clean


def test_a09_tournament_checkpoint_docstrings_use_binary_files():
    # safe_dumps returns bytes: a text-mode write raises TypeError
    assert "'wb') as f" in TournamentSelector.to_checkpoint.__doc__
    assert "'rb') as f" in TournamentSelector.from_checkpoint.__doc__


def test_cmaes_keeps_an_interior_start_inside_wide_bounds():
    """A valid p0 within 1% of a bound was moved to where the model is NaN."""
    x = np.linspace(0.2, 1.0, 40)
    config = CMAESConfig(
        max_generations=100,
        restart_strategy="none",
        refine_with_nlsq=False,
        sigma=0.05,
        seed=0,
    )
    result = CMAESOptimizer(config).fit(
        lambda x, onset: jnp.sqrt(x - onset),
        x,
        np.sqrt(x - 0.1),
        p0=np.array([0.09]),
        bounds=(np.array([0.0]), np.array([100.0])),
    )
    np.testing.assert_allclose(np.asarray(result["popt"]), [0.1], atol=1e-6)
