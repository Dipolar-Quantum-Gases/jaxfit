"""Regressions from the PR #95 review: options and warnings that went missing."""

import dataclasses
import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from nlsq import curve_fit, fit
from nlsq.core.minpack import _fit_global_multistart
from nlsq.global_optimization import CMAESConfig, CMAESOptimizer, multi_start
from nlsq.result import OptimizeWarning
from nlsq.streaming.hybrid_config import HybridStreamingConfig

X = np.linspace(0.0, 4.0, 60)
BOUNDS = ([0.0, 0.0], [5.0, 5.0])
CMA = CMAESConfig(max_generations=3, popsize=8, seed=0, restart_strategy="none")


def _line(x, a, b):
    return a * x + b


def _degenerate(x, a, b, c):
    return (a + b) * jnp.exp(-c * x)


SHORT_HYBRID = HybridStreamingConfig(
    warmup_iterations=5, max_warmup_iterations=5, gauss_newton_max_iterations=5
)


def _hybrid_fit(**extra):
    return fit(_line, X, 2 * X + 1, p0=[1, 1], workflow=SHORT_HYBRID, **extra)


def _hybrid_multi_start(**extra):
    return _fit_global_multistart(
        f=_line,
        xdata=X,
        ydata=2 * X + 1,
        p0=np.ones(2),
        sigma=None,
        absolute_sigma=False,
        check_finite=True,
        bounds=tuple(map(np.asarray, BOUNDS)),
        strategy="streaming",
        memory_config=None,
        n_starts=2,
        workflow_name="auto_global",
        **extra,
    )


@pytest.mark.parametrize("run", [_hybrid_fit, _hybrid_multi_start])
def test_hybrid_routes_warn_once_about_ignored_kwargs(run):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run(kwargs={"z": 1.0})
    ours = [w for w in caught if "`kwargs` ignored" in str(w.message)]
    assert [w.category for w in ours] == [OptimizeWarning]


@pytest.mark.parametrize("run", [_hybrid_fit, _hybrid_multi_start])
def test_hybrid_routes_reject_args(run):
    with pytest.raises(ValueError, match="'args' is not a supported"):
        run(args=(1.0,))


@pytest.mark.parametrize("refine", [True, False])
@pytest.mark.parametrize(
    ("extra", "match"),
    [
        ({"args": (1.0,)}, "'args' is not a supported"),
        ({"loss": "hubr"}, "`loss` must be one of"),
    ],
)
def test_cmaes_raises_caller_errors(refine, extra, match):
    config = dataclasses.replace(CMA, refine_with_nlsq=refine)
    with pytest.raises(ValueError, match=match):
        CMAESOptimizer(config=config).fit(_line, X, 2 * X + 1, bounds=BOUNDS, **extra)
    with pytest.raises(ValueError, match=match):
        curve_fit(
            _line,
            X,
            2 * X + 1,
            bounds=BOUNDS,
            method="cmaes",
            cmaes_config=config,
            **extra,
        )


# the threaded case runs JAX fits in a pool: keep it off the shared xdist workers
@pytest.mark.parametrize("workers", [1, pytest.param(4, marks=pytest.mark.serial)])
def test_multi_start_repeats_the_winners_rank_warning(workers, monkeypatch):
    monkeypatch.setattr(multi_start, "_select_worker_count", lambda n: workers)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        curve_fit(
            _degenerate,
            X,
            2 * np.exp(-0.7 * X),
            p0=[1, 1, 1],
            bounds=([0, 0, 0], [5, 5, 5]),
            multistart=True,
            n_starts=2,
        )
    ours = [w for w in caught if "rank-deficient" in str(w.message)]
    assert [(w.category, w.filename) for w in ours] == [(OptimizeWarning, __file__)]
