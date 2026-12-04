"""Regressions for the 2026-11-26 utils/caching/result/root review (batch B7)."""

import warnings

import numpy as np
import pytest

import nlsq
from nlsq.caching.memory_manager import MemoryManager
from nlsq.config import JAXConfig, LargeDatasetConfig, configure_for_large_datasets
from nlsq.utils.error_messages import analyze_failure
from nlsq.utils.logging import get_logger
from nlsq.utils.validators import InputValidator, validate_inputs


def _line(x, a, b):
    return a * x + b


def test_fit_hpc_forwards_sampler_options():
    x = np.linspace(0, 1, 30)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        res = nlsq.fit(
            _line,
            x,
            2 * x + 1,
            p0=[1.0, 0.0],
            bounds=([0.0, -5.0], [5.0, 5.0]),
            workflow="hpc",
            n_starts=3,
            sampler="sobol",
            center_on_p0=False,
        )
    assert not [w for w in seen if "are not used when `workflow`" in str(w.message)]
    assert res.multistart_diagnostics["sampler"] == "sobol"


def test_prediction_interval_of_exact_fit_with_zero_weight_row():
    x = np.arange(6.0)
    sigma = np.array([1.0, 1.0, 1.0, 1.0, 1.0, np.inf])
    res = nlsq.curve_fit(
        _line, x, 2 * x + 1, p0=[2.0, 1.0], sigma=sigma, check_finite=False
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        band = np.asarray(res.prediction_interval())
    assert not np.isnan(band).any()


@pytest.mark.parametrize("fit", [nlsq.fit, nlsq.curve_fit])
def test_zero_dimensional_xdata_is_a_value_error(fit):
    with pytest.raises(ValueError, match="at least 1-dimensional"):
        fit(_line, np.array(1.0), np.array([1.0]))


def test_input_validator_edge_inputs():
    validator = InputValidator(fast_mode=False)
    x = list(np.linspace(0, 1, 20))
    errors, *_ = validator.validate_curve_fit_inputs(
        lambda x, a: a * x[0] + x[1], (x, x), np.ones(20), p0=[1.0]
    )
    assert errors == []
    validator.validate_curve_fit_inputs(
        lambda x, a: a * x, np.arange(20.0), np.arange(20) * 1j, p0=[1.0]
    )
    errors, _ = validator._validate_bounds(([0, 0], [1, 1]), 2, [0.5, 0.5, 0.5])
    assert errors == []
    assert validator._validate_tolerances(0, 1e-8, 1e-8) == ([], [])

    @validate_inputs("least_squares")
    def solve(fun, x0, **kwargs):
        return True

    assert solve(lambda p, a, b: p - a, np.zeros(2), args=np.ones(2))


def test_memory_manager_negative_pool_size_and_long_ttl():
    manager = MemoryManager(memory_cache_ttl=30.0, adaptive_ttl=True)
    manager.memory_pool[(1,)] = np.zeros(1)
    manager.optimize_memory_pool(max_arrays=-1)
    assert not manager.memory_pool
    manager._call_frequency_tracker.extend([5.0, 5.0])
    assert manager._get_effective_ttl() == 30.0


def test_save_iteration_data_with_array_column(tmp_path, monkeypatch):
    monkeypatch.setenv("NLSQ_SAVE_ITERATIONS", str(tmp_path))
    logger = get_logger("b7_save")
    assert logger is get_logger("nlsq.b7_save")
    logger.optimization_history.clear()
    logger.optimization_step(0, 1.0, vec=np.array([1.0, 2.0]))
    logger.optimization_step(1, 0.5)
    logger.optimization_step(2, 0.2, other=np.ones(2))
    logger.optimization_step(3, 0.1, other=np.ones(3))
    logger.save_iteration_data(str(tmp_path))
    saved = np.load(next(tmp_path.glob("*.npz")))
    assert saved["vec"].shape == (4, 2)
    assert np.isnan(saved["vec"][1]).all()
    assert saved["other_3"].shape == (3,)


def test_analyze_failure_without_max_nfev():
    result = type("R", (), {"nfev": 3, "grad": None, "x": None, "cost": None})()
    analyze_failure(result, 1e-8, 1e-8, 1e-8, None)


def test_large_dataset_context_does_not_leak_memory_config():
    before = JAXConfig.get_memory_config().memory_limit_gb
    with JAXConfig.large_dataset_context(LargeDatasetConfig()):
        configure_for_large_datasets(memory_limit_gb=12.0)
        assert JAXConfig.get_memory_config().memory_limit_gb == 12.0
    assert JAXConfig.get_memory_config().memory_limit_gb == before


def test_saved_history_treats_an_explicit_none_metric_as_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("NLSQ_SAVE_ITERATIONS", str(tmp_path))
    logger = get_logger("b7_save_none")
    logger.optimization_history.clear()
    logger.optimization_step(0, 1.0, val_loss=None, never=None)
    logger.optimization_step(1, 0.5, val_loss=0.5, never=None)
    logger.save_iteration_data(str(tmp_path))
    saved = np.load(next(tmp_path.glob("*.npz")))
    np.testing.assert_array_equal(saved["val_loss"], [np.nan, 0.5])
    assert np.isnan(saved["never"]).all()


def test_result_evaluates_a_jax_only_model_on_numpy_predictors():
    """``x.at`` fitted fine but result.predictions raised AttributeError."""
    x = np.linspace(1.0, 2.0, 20)
    y = 2.0 * x + 1e-3 * np.cos(7.0 * x)
    result = nlsq.curve_fit(lambda x, a: x.at[:].multiply(a), x, y, p0=[1.0])
    np.testing.assert_allclose(result.predictions, result.popt[0] * x)
    np.testing.assert_allclose(result.residuals, y - result.popt[0] * x)
    assert np.all(np.isfinite(result.prediction_interval()))
    assert np.all(np.isfinite(np.asarray(result.confidence_band(x=x[:3]))))
