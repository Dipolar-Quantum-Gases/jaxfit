"""Regression tests for the 2026-11-26 B7 review findings."""

import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from nlsq import curve_fit
from nlsq.config import (
    JAXConfig,
    LargeDatasetConfig,
    MemoryConfig,
    configure_for_large_datasets,
    get_large_dataset_config,
    large_dataset_context,
    memory_context,
    set_memory_limits,
)
from nlsq.result import CurveFitResult
from nlsq.utils.logging import get_logger
from nlsq.utils.validators import InputValidator


def _limit():
    return JAXConfig.get_memory_config().memory_limit_gb


def _auto():
    return get_large_dataset_config().enable_automatic_solver_selection


@pytest.mark.parametrize("setter", [configure_for_large_datasets, set_memory_limits])
def test_nested_contexts_restore_parent_memory_config(setter):
    with memory_context(MemoryConfig(memory_limit_gb=2.0)):
        with large_dataset_context(LargeDatasetConfig()):
            setter(memory_limit_gb=12.0)
            assert _limit() == 12.0
        assert _limit() == 2.0
        with pytest.raises(KeyError), large_dataset_context(LargeDatasetConfig()):
            setter(memory_limit_gb=12.0)
            raise KeyError("boom")
        assert _limit() == 2.0


@pytest.mark.parametrize("raises", [False, True])
def test_nested_contexts_restore_parent_large_dataset_config(raises):
    before = _limit(), _auto()
    outer = LargeDatasetConfig(enable_automatic_solver_selection=False)
    with large_dataset_context(outer):
        try:
            with memory_context(MemoryConfig(memory_limit_gb=2.0)):
                configure_for_large_datasets(memory_limit_gb=12.0)
                assert _auto()
                if raises:
                    raise KeyError("boom")
        except KeyError:
            pass
        assert not _auto()
    assert (_limit(), _auto()) == before


@pytest.mark.parametrize("context", ["memory", "large_dataset"])
def test_same_kind_nesting_restores_both_configs(context):
    def enter():
        if context == "memory":
            return memory_context(MemoryConfig())
        return large_dataset_context(LargeDatasetConfig())

    with enter():
        set_memory_limits(memory_limit_gb=2.0)
        JAXConfig.set_large_dataset_config(
            LargeDatasetConfig(enable_automatic_solver_selection=False)
        )
        with enter():
            configure_for_large_datasets(memory_limit_gb=12.0)
        assert (_limit(), _auto()) == (2.0, False)


def test_iteration_archive_keeps_every_column_on_name_collisions(tmp_path):
    logger = get_logger("b7_codex_archive")
    logger.optimization_history.clear()
    rows = [
        {"x": np.array([1.0]), "x_": np.array([10.0]), "x_0": 9.0, "file": 5.0},
        {
            "x": np.array([2.0, 3.0]),
            "x_": np.array([20.0, 30.0]),
            "x_0": 8.0,
            "file": 6.0,
        },
    ]
    for row in rows:
        row.update({"x__0": 7.0, "file_": 4.0, "allow_pickle": 3.0})
        logger.optimization_history.append(row)
    logger.save_iteration_data(str(tmp_path))
    with np.load(next(tmp_path.glob("*.npz"))) as saved:
        data = {key: saved[key].tolist() for key in saved.files}
    assert data == {
        # real columns keep their names
        "x_0": [9.0, 8.0],
        "x__0": [7.0, 7.0],
        "file_": [4.0, 4.0],
        # np.savez parameter names are suffixed until unused
        "file__": [5.0, 6.0],
        "allow_pickle_": [3.0, 3.0],
        # ragged rows are suffixed until unused: x row 0, x row 1, x_ rows
        "x_0_": [1.0],
        "x_1": [2.0, 3.0],
        "x__0_": [10.0],
        "x__1": [20.0, 30.0],
    }


def _compact_result(sigma, **extra):
    return CurveFitResult(
        x=np.array([2.0]),
        pcov=np.array([[0.25]]),
        ydata=np.array([2.0, 4.0, 6.0]),
        fun=np.zeros(3),
        model=lambda x, a: a * x,
        absolute_sigma=True,
        sigma=sigma,
        **extra,
    )


@pytest.mark.parametrize("sigma", [2.0, np.array([2.0, 2.0, np.inf])])
def test_prediction_interval_constant_sigma_without_xdata(sigma):
    intervals = _compact_result(sigma).prediction_interval(np.array([4.0, 5.0]))
    np.testing.assert_allclose(
        intervals, [[2.45638, 13.54362], [3.72505, 16.27495]], rtol=1e-5
    )


def test_prediction_interval_varying_sigma_without_xdata():
    result = _compact_result(np.array([1.0, 2.0, 3.0]))
    xq = np.array([4.0, 5.0, 6.0])
    with pytest.warns(RuntimeWarning, match="xdata"):
        intervals = result.prediction_interval(xq)
    half = 1.959963984540054 * np.sqrt(0.25 * xq**2 + np.mean([1.0, 4.0, 9.0]))
    np.testing.assert_allclose(
        intervals, np.column_stack([2 * xq - half, 2 * xq + half]), rtol=1e-6
    )


def test_full_validation_accepts_boolean_observations():
    x = np.arange(20.0)
    y = x >= 18

    def run(observations):
        return InputValidator(fast_mode=False).validate_curve_fit_inputs(
            lambda x, a: a * x, x, observations, p0=[0.1]
        )[:2]

    errors, warnings = run(y)
    assert errors == []
    assert any("2 outliers" in w for w in warnings)
    assert (errors, warnings) == run(y.astype(float))


@pytest.mark.parametrize("as_tuple", [False, True])
def test_reused_validator_probes_new_data(as_tuple):
    def model(x, a):  # needs two channels
        return x[0][:] + a * x[1][:]

    x = np.arange(8.0)
    y = x + 2 * x**2
    good = (x, x**2) if as_tuple else np.vstack([x, x**2])
    bad = (x,) if as_tuple else x
    validator = InputValidator(fast_mode=False)

    def errors(v, data):
        return v.validate_curve_fit_inputs(model, data, y, p0=[2.0])[0]

    assert errors(validator, good) == []
    fresh = errors(InputValidator(fast_mode=False), bad)
    assert fresh
    assert errors(validator, bad) == fresh


def test_reused_validator_repeats_probe_warnings():
    def model(x, a):
        return a * x[:3]

    x = np.arange(8.0)
    validator = InputValidator(fast_mode=False)
    first, second = (
        validator.validate_curve_fit_inputs(model, x, x, p0=[1.0])[1] for _ in range(2)
    )
    assert any("doesn't match" in w for w in first)
    assert first == second


@pytest.mark.parametrize("shape", [(), (1,)])
def test_constant_model_output_is_broadcast_over_the_points(shape):
    y = np.array([2.0, 4.0, 6.0])
    result = CurveFitResult(
        x=np.array([4.0]),
        pcov=np.array([[0.25]]),
        xdata=np.arange(3.0),
        ydata=y,
        model=lambda x, c: jnp.broadcast_to(c, shape),
    )
    xq = np.arange(5.0)
    assert result.predictions.shape == (3,)
    np.testing.assert_allclose(result.residuals, y - 4.0)
    for bound in result.confidence_band(xq):
        assert bound.shape == (5,)
    assert result.prediction_interval(xq).shape == (5, 2)
    assert result.prediction_interval().shape == (3, 2)
    with pytest.warns(RuntimeWarning, match="Underdetermined"):
        result["ydata"], result["xdata"] = y[:1], np.arange(1.0)
        assert np.isnan(result.prediction_interval(xq)).sum() == 10


def test_zero_weight_row_in_compact_result_does_not_poison_intervals():
    def compact(sigma):
        return CurveFitResult(
            x=np.array([2.0]),
            pcov=np.array([[0.0]]),
            ydata=np.array([2.0, 4.0, 100.0]),
            fun=np.array([0.1, -0.1, 0.0]),
            model=lambda x, a: a * x,
            sigma=np.array(sigma),
            absolute_sigma=False,
        )

    xq = np.array([4.0, 5.0])
    result = compact([1.0, 1.0, np.inf])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        intervals = result.prediction_interval(xq)
        residuals = result.residuals
    half = 12.706204736 * np.sqrt(0.02)  # t(0.975, dof=1), chi-square = 0.02
    np.testing.assert_allclose(
        intervals, np.column_stack([2 * xq - half, 2 * xq + half])
    )
    np.testing.assert_allclose(residuals[:2], [-0.1, 0.1])
    assert np.isnan(residuals[2])  # unavailable without the model's xdata
    # the pooled-variance fallback skips the inactive row too
    with pytest.warns(RuntimeWarning, match="Stored sigma"):
        assert np.isfinite(compact([0.0, 1.0, np.inf]).prediction_interval(xq)).all()


def test_validator_probe_key_distinguishes_predictor_container():
    def model(predictors, slope):
        (x,) = predictors
        return slope * x

    x = np.arange(8.0)

    def errors(validator, data):
        return validator.validate_curve_fit_inputs(model, data, 2 * x, p0=[2.0])[0]

    validator = InputValidator(fast_mode=False)
    assert errors(validator, (x,)) == []
    fresh = errors(InputValidator(fast_mode=False), x)
    assert fresh
    assert errors(validator, x) == fresh


def test_validator_probe_key_includes_the_mask():
    def model(x, a):
        return a * x.compressed()

    y = np.arange(8.0)
    validator = InputValidator(fast_mode=False)

    def probe_warnings(mask):
        x = np.ma.array(np.arange(8.0), mask=mask)
        return validator.validate_curve_fit_inputs(model, x, y, p0=[1.0])[1]

    assert not any("doesn't match" in w for w in probe_warnings([False] * 8))
    assert any("doesn't match" in w for w in probe_warnings([True] + [False] * 7))


def test_zero_weight_predictor_keeps_its_sigma_in_any_query_order():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    result = curve_fit(
        lambda x, a: a * x,
        x,
        np.array([2.0, 4.0, 6.0, 100.0]),
        p0=[2.0],
        sigma=np.array([1.0, 1.0, 1.0, np.inf]),
        absolute_sigma=False,
        check_finite=False,
    )
    fitted = result.prediction_interval()
    assert np.isinf(fitted[-1]).all()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        np.testing.assert_allclose(result.prediction_interval(x[::-1]), fitted[::-1])
