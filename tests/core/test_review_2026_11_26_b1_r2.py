"""Regression tests for the 2026-11-26 core-fit review, round 2."""

import logging
import tracemalloc
from array import array

import jax.numpy as jnp
import numpy as np
import pytest

from nlsq import CurveFit, curve_fit, fit
from nlsq.core.functions import gaussian, linear, polynomial
from nlsq.core.problem import reject_all_zero_weight, rows_used_by_fit
from nlsq.core.workflow import MemoryBudget, MemoryBudgetSelector
from nlsq.streaming import HybridStreamingConfig
from nlsq.streaming.large_dataset import LargeDatasetFitter


def _slope(x, a):
    return a * x


def _line(x, a, b):
    return a * x + b


def test_auto_bounds_ignore_rows_omitted_for_nan_sigma():
    x = np.linspace(-8, 8, 161)
    y = np.array(gaussian(x, 2.0, 3.0, 0.25))
    y[[20, 21]] = 1e6
    sigma = np.ones_like(y)
    sigma[[20, 21]] = np.nan

    popt, _ = curve_fit(
        gaussian,
        x,
        y,
        p0="auto",
        sigma=sigma,
        nan_policy="omit",
        auto_bounds=True,
    )

    np.testing.assert_allclose(popt, [2.0, 3.0, 0.25], rtol=1e-5)


def test_chunked_plan_limits_the_engine_chunk_size():
    n, p = 200_000, 64
    route, config = MemoryBudgetSelector(safety_factor=0.75).select(
        n, p, memory_limit_gb=0.5, bounded=True
    )
    assert route == "chunked"

    stats = LargeDatasetFitter(config=config).estimate_requirements(n, p)

    assert stats.recommended_chunk_size <= config.streaming_batch_size < n
    assert stats.n_chunks >= 2


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"full_output": True},
        {"return_eval": True},
        {"timeit": True},
        {"fallback": True},
    ],
    ids=["object", "full_output", "return_eval", "timeit", "fallback"],
)
def test_callback_stop_prevents_the_auto_bounds_refit(options):
    x = np.arange(1.0, 21.0)
    stops = []

    def stop(iteration, cost, params, info):
        stops.append(bool(np.asarray(params)[0] < 1e-6))
        return stops[-1]

    with pytest.warns(UserWarning, match="callback stopped the fit"):
        curve_fit(
            _slope, x, -2 * x, p0=[1.0], auto_bounds=True, callback=stop, **options
        )

    assert stops.index(True) == len(stops) - 1


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_row_filter_does_not_copy_a_covariance_sigma(dtype):
    n = 300
    x = np.arange(float(n))
    sigma = np.eye(n, dtype=dtype)

    tracemalloc.start()
    try:
        x_used, y_used = rows_used_by_fit(x, 2 * x, sigma)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert x_used is x
    assert peak < n * n  # a float64 copy is 8 * n * n bytes
    assert y_used.shape == (n,)


def test_zero_weight_check_does_not_copy_a_covariance_sigma():
    n = 300
    sigma = np.eye(n)

    tracemalloc.start()
    try:
        reject_all_zero_weight(sigma)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < n * n


@pytest.mark.parametrize("flag", [False, np.bool_(False)])
def test_configured_hybrid_rejects_any_false_compute_covariance(flag):
    x = np.arange(1.0, 9.0)
    config = HybridStreamingConfig(enable_checkpoints=False, verbose=0)

    with pytest.raises(ValueError, match="compute_covariance=False"):
        fit(_slope, x, 2 * x, p0=[1.0], workflow=config, compute_covariance=flag)


@pytest.mark.parametrize(
    "grid",
    [range(1, 4), array("d", [1, 2, 3]), memoryview(array("d", [1, 2, 3]))],
    ids=["range", "array", "memoryview"],
)
def test_builtin_models_accept_numeric_sequences(grid):
    np.testing.assert_allclose(linear(grid, 2.0, 1.0), [3.0, 5.0, 7.0])
    np.testing.assert_allclose(
        gaussian(grid, 1.0, 2.0, 1.0), gaussian(np.arange(1.0, 4.0), 1.0, 2.0, 1.0)
    )
    np.testing.assert_allclose(polynomial(1)(grid, 2.0, 1.0), [3.0, 5.0, 7.0])


@pytest.mark.parametrize(
    ("slope", "bad", "expected"),
    [(3e6, np.nan, True), (2.0, np.inf, False)],
    ids=["large-range-with-nan", "small-range-with-inf"],
)
def test_skipped_rescaling_warning_uses_the_finite_range(slope, bad, expected):
    x = np.linspace(0, 10, 50)
    y = _line(x, slope, 1.0)
    y[3] = bad
    messages = []

    class Collect(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    logger, handler = logging.getLogger("nlsq.minpack"), Collect()
    logger.addHandler(handler)
    try:
        curve_fit(
            _line,
            x,
            y,
            p0=[1.0, 1.0],
            stability="auto",
            rescale_data=True,
            nan_policy="omit",
        )
    finally:
        logger.removeHandler(handler)

    assert any("Data rescaling was NOT applied" in m for m in messages) is expected


@pytest.mark.parametrize("route", ["multistart", "multistart_masked", "auto_chunked"])
def test_return_eval_of_a_constant_model_has_one_value_per_row(route, monkeypatch):
    def constant(x, a):
        return jnp.array([1.0]) * a

    x = np.linspace(0, 1, 20)
    y = np.full(20, 3.0)
    if route == "auto_chunked":

        def force_chunked(self, n_points, n_params, **kwargs):
            budget = MemoryBudget.compute(n_points=n_points, n_params=n_params)
            return self._create_chunked_config(budget, n_params, None, n_points)

        monkeypatch.setattr(MemoryBudgetSelector, "select", force_chunked)
        fitted = CurveFit().curve_fit(
            constant, x, y, p0=[1.0], method="auto", return_eval=True
        )
    else:
        mask = np.arange(20) >= 3 if route == "multistart_masked" else None
        fitted = curve_fit(
            constant,
            x,
            y,
            p0=[1.0],
            bounds=([0.0], [10.0]),
            multistart=True,
            n_starts=3,
            data_mask=mask,
            return_eval=True,
        )

    np.testing.assert_allclose(fitted[2], y, rtol=1e-6)
    assert fitted[2].shape == y.shape
