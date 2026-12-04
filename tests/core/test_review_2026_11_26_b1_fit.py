"""Regression tests for the 2026-11-26 B1 core-fit review (C01-C05)."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.optimize

from nlsq import curve_fit, fit
from nlsq.core import functions
from nlsq.core.workflow import MemoryBudgetSelector
from nlsq.streaming import HybridStreamingConfig
from nlsq.streaming.large_dataset import LDMemoryConfig


def _constant(x, a):
    return a * jnp.ones_like(x)


def _two_level_data():
    """Twenty points, half 2 and half 10, shuffled: the full-data estimate is 6."""
    x = np.arange(20.0)
    order = np.random.default_rng(0).permutation(20)
    y = np.empty(20)
    y[order[:10]], y[order[10:]] = 2.0, 10.0
    return x, y


def _force_strategy(monkeypatch, name, config):
    monkeypatch.setattr(
        MemoryBudgetSelector, "select", lambda self, *a, **k: (name, config)
    )


# C01 -------------------------------------------------------------------------


@pytest.mark.parametrize("route", ["config", "auto", "auto_global"])
def test_c01_chunked_workflow_without_covariance_keeps_combined_estimate(
    monkeypatch, route
):
    x, y = _two_level_data()
    config = LDMemoryConfig(max_chunk_size=10, min_chunk_size=1)
    kwargs = {"workflow": config}
    if route != "config":
        _force_strategy(monkeypatch, "chunked", config)
        kwargs = {"workflow": route}
    if route == "auto_global":
        kwargs.update(method="multi-start", n_starts=2, bounds=([0.0], [20.0]))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = fit(
            _constant, x, y, p0=[1.0], compute_covariance=False, **dict(kwargs)
        )

    np.testing.assert_allclose(result.popt, [6.0])
    assert result.pcov is None


# C02 -------------------------------------------------------------------------


def _saturated_peak():
    """A Gaussian peak with two saturated readings carrying zero weight."""
    x = np.linspace(-8, 8, 161)
    y = np.array(functions.gaussian(x, 2.0, 3.0, 0.25))
    sigma = np.ones_like(y)
    y[[20, 21]] = 1e6
    sigma[[20, 21]] = np.inf
    return x, y, sigma


@pytest.mark.parametrize(
    "runner",
    [
        lambda *a, **k: curve_fit(*a, p0="auto", **k),
        lambda *a, **k: curve_fit(*a, p0="auto", auto_bounds=True, **k),
        lambda *a, **k: fit(*a, workflow="auto", **k),
    ],
    ids=["p0_auto", "auto_bounds", "workflow_estimate_p0"],
)
def test_c02_zero_weight_rows_do_not_drive_initialization(runner):
    x, y, sigma = _saturated_peak()

    result = runner(functions.gaussian, x, y, sigma=sigma, check_finite=False)

    np.testing.assert_allclose(result.popt, [2.0, 3.0, 0.25], atol=1e-6)


def test_c02_all_zero_weight_still_reports_the_weight_error():
    x, y, _ = _saturated_peak()

    with pytest.raises(ValueError, match="sigma is infinite for every observation"):
        curve_fit(
            functions.gaussian,
            x,
            y,
            p0="auto",
            sigma=np.full_like(y, np.inf),
            check_finite=False,
        )


# C03 -------------------------------------------------------------------------

_MODELS = [
    (functions.linear, (2.0, 1.0)),
    (functions.exponential_decay, (2.0, 1.0, 1.0)),
    (functions.exponential_growth, (2.0, 1.0, 1.0)),
    (functions.gaussian, (2.0, 1.0, 1.0)),
    (functions.lorentzian, (2.0, 1.0, 1.0)),
    (functions.sigmoid, (2.0, 1.0, 1.0, 0.0)),
    (functions.power_law, (2.0, 1.0)),
    (functions.polynomial(1), (2.0, 1.0)),
]


@pytest.mark.parametrize(
    ("model", "coeffs"), _MODELS, ids=[m.__name__ for m, _ in _MODELS]
)
@pytest.mark.parametrize("container", [list, tuple])
def test_c03_builtin_models_accept_sequences(model, coeffs, container):
    grid = [1.0, 2.0, 3.0]
    expected = np.asarray(model(np.asarray(grid), *coeffs))

    np.testing.assert_allclose(model(container(grid), *coeffs), expected)
    np.testing.assert_allclose(
        jax.jit(lambda x: model(x, *coeffs))(jnp.asarray(grid)), expected
    )


@pytest.mark.parametrize("model", [functions.linear, functions.lorentzian])
def test_c03_numpy_input_still_returns_numpy(model):
    coeffs = (2.0, 1.0) if model is functions.linear else (2.0, 1.0, 1.0)

    assert isinstance(model(np.arange(3.0), *coeffs), np.ndarray)


# C04 -------------------------------------------------------------------------


@pytest.mark.parametrize("flag", ["return_eval", "timeit"])
def test_c04_hybrid_workflow_rejects_output_flags(flag):
    x, y = _two_level_data()
    config = HybridStreamingConfig(enable_checkpoints=False, verbose=0)

    with pytest.raises(ValueError, match=f"{flag}=True is not supported"):
        fit(_constant, x, y, p0=[1.0], workflow=config, **{flag: True})


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("return_eval", True),
        ("timeit", True),
        ("full_output", True),
        ("compute_covariance", False),
    ],
)
def test_c04_streaming_multistart_rejects_output_flags(monkeypatch, flag, value):
    x, y = _two_level_data()
    _force_strategy(
        monkeypatch,
        "streaming",
        HybridStreamingConfig(enable_checkpoints=False, verbose=0),
    )

    with pytest.raises(ValueError, match=f"{flag}={value} is not supported"):
        fit(
            _constant,
            x,
            y,
            p0=[1.0],
            workflow="auto_global",
            method="multi-start",
            n_starts=2,
            bounds=([0.0], [20.0]),
            **{flag: value},
        )


def test_c04_hybrid_workflow_accepts_disabled_flags():
    x, y = _two_level_data()
    config = HybridStreamingConfig(enable_checkpoints=False, verbose=0)

    result = fit(
        _constant,
        x,
        y,
        p0=[1.0],
        workflow=config,
        return_eval=False,
        timeit=False,
        full_output=False,
        compute_covariance=True,
    )

    np.testing.assert_allclose(result.popt, [6.0], atol=1e-6)


# C05 -------------------------------------------------------------------------


def test_c05_2d_sigma_reads_the_lower_triangle_as_scipy_does():
    x = np.arange(3.0)
    y = np.array([0.0, 2.0, 4.0])
    asymmetric = np.array([[1.0, 1.5, 0.0], [-0.5, 1.0, 0.5], [0.0, -0.5, 1.0]])
    lower = np.tril(asymmetric) + np.tril(asymmetric, -1).T

    def numpy_constant(x, a):
        return a * np.ones_like(x)

    scipy_popt = scipy.optimize.curve_fit(
        numpy_constant, x, y, p0=[1.0], sigma=asymmetric
    )[0]
    for sigma in (asymmetric, lower):
        popt = curve_fit(_constant, x, y, p0=[1.0], sigma=sigma).popt
        np.testing.assert_allclose(popt, scipy_popt, rtol=1e-7)
    assert "lower triangle" in curve_fit.__doc__


def _line(x, a, b):
    return a * x + b


def test_chunked_fit_raises_instead_of_returning_p0_on_hard_failure():
    x = np.linspace(0.0, 1.0, 50)
    y = 2 * x + 1
    y[3] = np.nan
    with pytest.raises(RuntimeError, match="chunked fit failed"):
        fit(_line, x, y, p0=[1.0, 1.0], workflow=LDMemoryConfig())


@pytest.mark.parametrize(
    ("workflow", "option"),
    [
        (LDMemoryConfig(), "compute_diagnostics"),
        (HybridStreamingConfig(), "compute_diagnostics"),
        (HybridStreamingConfig(), "auto_bounds"),
        (HybridStreamingConfig(), "fallback"),
        (HybridStreamingConfig(), "multistart"),
    ],
)
def test_fit_warns_for_options_a_large_data_workflow_ignores(workflow, option):
    x = np.linspace(0.0, 1.0, 50)
    with pytest.warns(UserWarning, match=option):
        fit(_line, x, 2 * x + 1, p0=[1.0, 1.0], workflow=workflow, **{option: True})


def test_removed_cmaes_preset_snippet_is_valid():
    from nlsq.core.minpack import REMOVED_PRESETS
    from nlsq.global_optimization import CMAESConfig

    assert "CMAESConfig(max_generations=200)" in REMOVED_PRESETS["cmaes-global"]
    CMAESConfig(max_generations=200)
