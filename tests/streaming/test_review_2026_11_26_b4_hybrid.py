"""Regression tests for the 2026-11-26 codebase review, batch B4 (streaming hybrid)."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from scipy.optimize import Bounds

from nlsq import curve_fit
from nlsq.precision.parameter_normalizer import (
    NormalizedModelWrapper,
    ParameterNormalizer,
)
from nlsq.streaming.adaptive_hybrid import AdaptiveHybridStreamingOptimizer
from nlsq.streaming.hybrid_config import HybridStreamingConfig
from nlsq.streaming.phases.checkpoint import CheckpointManager
from nlsq.streaming.phases.gauss_newton import GaussNewtonPhase
from nlsq.streaming.phases.orchestrator import PhaseOrchestrator
from nlsq.streaming.phases.warmup import (
    WarmupPhase,
    build_warmup_loss,
    chunked_loss_fn,
    lbfgs_step_fns,
)
from nlsq.streaming.telemetry import DefenseLayerTelemetry, get_defense_telemetry

_X = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0])


def _cfg(**kw):
    base = {
        "warmup_iterations": 0,
        "max_warmup_iterations": 1,
        "gauss_newton_max_iterations": 20,
        "enable_checkpoints": False,
        "normalize": False,
        "verbose": 0,
    }
    return HybridStreamingConfig(**{**base, **kw})


def _line(x, a):
    return a * x


def _affine(x, a, b):
    return a * x + b


def _centered(x, a):
    return a * (x - jnp.mean(x))


def _wrap(model, p0):
    return NormalizedModelWrapper(
        model, ParameterNormalizer(jnp.asarray(p0), strategy="none")
    )


def _tracker():
    return {"best_params_global": None, "best_cost_global": float("inf")}


def _ssr(model, params, x, y):
    return float(jnp.sum((model(x, *params) - y) ** 2))


# --- C01: scan and loop evaluate the same chunk objective ----------------------


@pytest.mark.parametrize("chunk", [4, 16], ids=["ragged-tail", "tail-only"])
@pytest.mark.parametrize("strategy", ["loop", "scan"])
def test_c01_scan_tail_matches_chunk_objective(strategy, chunk):
    x = _X
    y = jnp.concatenate([_centered(x[s : s + chunk], 2.0) for s in range(0, 7, chunk)])
    opt = AdaptiveHybridStreamingOptimizer(
        _cfg(chunk_size=chunk, loop_strategy=strategy)
    )
    r = opt.fit((x, y), _centered, jnp.array([1.9]), verbose=0)
    assert opt._compute_cost_only(jnp.array([2.0]), x, y) == pytest.approx(0, abs=1e-20)
    np.testing.assert_allclose(np.asarray(r["x"]), [2.0], rtol=1e-8)
    assert r["success"]


# --- C02: standalone Gauss-Newton parameters and statistics agree --------------


def test_c02_standalone_gn_uses_real_rows():
    y = _centered(_X, 2.0)
    phase = GaussNewtonPhase(_cfg(chunk_size=8), _wrap(_centered, [1.9]))
    out = phase.run((_X, y), jnp.array([1.9]), [], _tracker())
    np.testing.assert_allclose(np.asarray(out["final_params"]), [2.0], rtol=1e-8)
    assert float(out["residual_sum_sq"]) == pytest.approx(
        _ssr(_centered, out["final_params"], _X, y), abs=1e-20
    )


def test_c02_gn_statistics_describe_returned_point_after_rejected_trial():
    y = 2.0 * _X
    phase = GaussNewtonPhase(
        _cfg(chunk_size=4, gauss_newton_max_iterations=1), _wrap(_line, [1.0])
    )
    # a rejected trial that nevertheless scores below the start (evaluation noise)
    phase._gauss_newton_iteration = lambda data, p, radius: {
        "new_params": jnp.array([1.5]),
        "new_cost": 0.0,
        "gradient_norm": 1.0,
        "actual_reduction": 0.0,
        "trust_radius": radius,
    }
    out = phase.run((_X, y), jnp.array([1.0]), [], _tracker())
    assert float(out["residual_sum_sq"]) == pytest.approx(
        _ssr(_line, out["final_params"], _X, y)
    )


def test_c02_orchestrator_statistics_describe_returned_point():
    y = 2.0 * _X
    orch = PhaseOrchestrator(_cfg(chunk_size=4))
    orch.initialize_phases(_wrap(_line, [1.0]))
    run = orch.gn_phase.run

    def run_then_prefer_other_point(**kw):
        out = run(**kw)
        kw["best_tracker"].update(
            best_params_global=jnp.array([1.5]), best_cost_global=0.0
        )
        return out

    orch.gn_phase.run = run_then_prefer_other_point
    out = orch.run((_X, y), jnp.array([1.0]))
    np.testing.assert_allclose(np.asarray(out["normalized_params"]), [1.5])
    assert float(out["residual_sum_sq"]) == pytest.approx(_ssr(_line, [1.5], _X, y))
    np.testing.assert_allclose(np.asarray(out["JTJ_final"]), [[jnp.sum(_X**2)]])


# --- C03: a reused optimizer writes a loadable checkpoint ----------------------


def test_c03_reused_optimizer_checkpoint_holds_only_its_own_state(tmp_path):
    config = _cfg(
        enable_checkpoints=True,
        checkpoint_frequency=1,
        checkpoint_dir=str(tmp_path / "first"),
    )
    opt = AdaptiveHybridStreamingOptimizer(config)
    x = jnp.arange(1.0, 9.0)
    a = opt.fit((x, 3 * x + 2), _affine, jnp.array([1.0, 0.0]), verbose=0)
    assert a["streaming_diagnostics"]["phase_iterations"]["phase1"] > 0
    config.checkpoint_dir = str(tmp_path / "second")
    b = opt.fit((x, 2 * x), _line, jnp.array([2.0]), verbose=0)
    assert b["streaming_diagnostics"]["phase_iterations"]["phase1"] == 0
    files = sorted((tmp_path / "second").glob("*.h5"))
    assert files
    for path in files:
        state = CheckpointManager(config).load(path)
        assert state.phase1_optimizer_state is None


def test_c03_fit_drops_prior_tournament_state():
    opt = AdaptiveHybridStreamingOptimizer(_cfg())
    opt.multistart_candidates = jnp.ones((3, 2))
    opt.tournament_selector = object()
    opt.multistart_best_candidate = jnp.ones(2)
    opt.multistart_diagnostics = {"stale": True}
    opt.fit((_X, 2 * _X), _line, jnp.array([2.0]), verbose=0)
    assert opt.multistart_candidates is None
    assert opt.tournament_selector is None
    assert opt.multistart_best_candidate is None
    assert opt.multistart_diagnostics is None


# --- C04: standalone warmup honours configured residual weights ----------------


def test_c04_warmup_phase_applies_configured_residual_weights():
    x = jnp.column_stack([jnp.array([0.0, 1.0, 0.0, 1.0]), jnp.arange(4.0)])
    y = jnp.array([0.0, 10.0, 0.0, 10.0])
    config = _cfg(
        enable_residual_weighting=True,
        residual_weights=[1.0, 100.0],
        enable_warm_start_detection=False,
        enable_step_clipping=False,
    )

    def constant(x, c):
        return c + 0 * x[:, 1]

    phase = WarmupPhase(config, _wrap(constant, [5.0]))
    out = phase.run((x, y), jnp.array([5.0]), [], _tracker())
    assert float(out["final_params"][0]) > 5.0


# --- C05: complex input is rejected before any narrowing cast ------------------

_XR = np.arange(1.0, 5.0)
_COMPLEX = {
    "ydata": ((_XR, 2 * _XR + 3j * _XR), np.array([1.0])),
    "xdata": ((_XR + 1j * _XR, 2 * _XR), np.array([1.0])),
    "p0": ((_XR, 2 * _XR), np.array([1.0 + 3j])),
}


@pytest.mark.parametrize("entry", ["adaptive", "orchestrator", "warmup", "gn"])
@pytest.mark.parametrize("name", list(_COMPLEX))
def test_c05_complex_input_rejected(name, entry):
    data, p0 = _COMPLEX[name]
    with warnings.catch_warnings():
        warnings.simplefilter("error", np.exceptions.ComplexWarning)
        with pytest.raises(ValueError, match=f"`{name}` must be real-valued"):
            if entry == "adaptive":
                AdaptiveHybridStreamingOptimizer(_cfg()).fit(data, _line, p0, verbose=0)
            elif entry == "orchestrator":
                orch = PhaseOrchestrator(_cfg())
                orch.initialize_phases(_wrap(_line, [1.0]))
                orch.run(data, p0)
            else:
                cls = WarmupPhase if entry == "warmup" else GaussNewtonPhase
                cls(_cfg(), _wrap(_line, [1.0])).run(data, p0, [], _tracker())


def test_c05_curve_fit_rejects_complex_array_p0():
    with pytest.raises(ValueError, match="`p0` must be real-valued"):
        curve_fit(
            _line,
            _XR,
            2 * _XR,
            p0=np.array([1.0 + 3j]),
            method="hybrid_streaming",
            config=_cfg(),
        )


# --- C06: pointwise tensor predictors work with both strategies ----------------


@pytest.mark.parametrize("strategy", ["loop", "scan"])
def test_c06_tensor_predictors(strategy):
    x = jnp.arange(1.0, 29.0).reshape(7, 2, 2)

    def model(x, a):
        return a * jnp.sum(x, axis=(1, 2))

    opt = AdaptiveHybridStreamingOptimizer(_cfg(chunk_size=4, loop_strategy=strategy))
    r = opt.fit((x, model(x, 2.0)), model, [1.9], verbose=0)
    assert r["success"], r["message"]
    np.testing.assert_allclose(np.asarray(r["x"]), [2.0], rtol=1e-8)


# --- C07: callback cost is 0.5 * SSR even with a regularized objective ---------


def test_c07_callback_cost_excludes_group_variance_penalty():
    x = jnp.tile(jnp.array([0.0, 1.0]), 4)
    y = 1 + 2 * x
    opt = AdaptiveHybridStreamingOptimizer(
        _cfg(
            callback_frequency=1,
            enable_warm_start_detection=False,
            enable_group_variance_regularization=True,
            group_variance_lambda=0.5,
            group_variance_indices=[(0, 2)],
        )
    )
    seen = []

    def callback(it, cost, params, info):
        seen.append((info["phase"], cost, 0.5 * _ssr(_affine, params, x, y)))

    opt.fit((x, y), _affine, jnp.array([2.0, 0.0]), callback=callback, verbose=0)
    assert {phase for phase, _, _ in seen} == {1, 2}
    for phase, cost, expected in seen:
        assert cost == pytest.approx(expected, rel=1e-10), (phase, seen)


# --- C08: telemetry numerators and denominators share the reset boundary -------


def test_c08_reset_counts_in_flight_warmups_in_the_denominator():
    t = DefenseLayerTelemetry()
    old = t.record_warmup_start()
    finished = t.record_warmup_start()
    t.record_warmup_end(finished)
    t.reset()
    new = t.record_warmup_start()
    for token in (old, new):
        t.record_layer1_trigger(relative_loss=0.0, threshold=0.01)
        t.record_warmup_end(token)
    assert t.total_warmup_calls == 2
    assert t.get_trigger_rates()["layer1_warm_start_rate"] == pytest.approx(100.0)
    t.reset()
    assert t.total_warmup_calls == 0


@pytest.mark.parametrize("entry", ["adaptive", "warmup"])
def test_c08_reset_during_a_fit_keeps_rates_in_range(entry, monkeypatch):
    t = DefenseLayerTelemetry()
    for module in ("adaptive_hybrid", "phases.warmup"):
        monkeypatch.setattr(f"nlsq.streaming.{module}.get_defense_telemetry", lambda: t)
    start = t.record_warmup_start

    def start_then_reset():
        token = start()
        t.reset()  # a concurrent reset while this warmup is in flight
        return token

    monkeypatch.setattr(t, "record_warmup_start", start_then_reset)
    if entry == "adaptive":
        AdaptiveHybridStreamingOptimizer(_cfg()).fit(
            (_X, 2 * _X), _line, [2.0], verbose=0
        )
    else:
        WarmupPhase(_cfg(), _wrap(_line, [2.0])).run(
            (_X, 2 * _X), jnp.array([2.0]), [], _tracker()
        )
    assert t.total_warmup_calls == 1
    assert t.get_trigger_rates()["layer1_warm_start_rate"] == pytest.approx(100.0)


# --- C09: the memory shortcut keeps the chunk-local objective ------------------


def test_c09_full_and_chunked_warmup_loss_agree_for_batch_dependent_model():
    chunk = 4
    y = jnp.concatenate([_centered(_X[:4], 2.0), _centered(_X[4:], 2.0)])
    loss = build_warmup_loss(
        _centered,
        denormalize=lambda p: p,
        var_reg_enabled=False,
        var_lambda=1.0,
        var_indices=None,
    )
    p = jnp.array([1.7])
    results = []
    for full in (False, True):
        fn = chunked_loss_fn(loss, chunk, full_batch_fits=lambda n, k, f=full: f)
        results.append(jax.value_and_grad(fn)(p, _X, y))
        assert float(fn(jnp.array([2.0]), _X, y)) == pytest.approx(0, abs=1e-20)
    np.testing.assert_allclose(results[0][0], results[1][0], rtol=1e-12)
    np.testing.assert_allclose(results[0][1], results[1][1], rtol=1e-12)

    value_and_grad, update = lbfgs_step_fns(loss, optax.lbfgs(), chunk)
    for full in (False, True):
        v, g = value_and_grad(p, _X, y, full=full)
        np.testing.assert_allclose(v, results[0][0], rtol=1e-12)
        np.testing.assert_allclose(g, results[0][1], rtol=1e-12)
        update(g, optax.lbfgs().init(p), p, v, _X, y, full=full)


def test_c09_midwarmup_loss_rebuild_scores_in_chunks():
    opt = AdaptiveHybridStreamingOptimizer(
        _cfg(
            chunk_size=4,
            warmup_iterations=3,
            max_warmup_iterations=3,
            enable_warm_start_detection=False,
            enable_residual_weighting=True,
            residual_weights=[1.0, 1.0],
        )
    )

    def model(x, a):
        assert x.shape[0] <= 4, f"model called on {x.shape[0]} rows"
        return a * x[:, 1]

    x = jnp.column_stack([jnp.zeros(7), _X])
    step = opt._lbfgs_step
    calls = []

    def step_then_reweight(*args, **kw):
        out = step(*args, **kw)
        if not calls:
            opt.set_residual_weights([2.0, 1.0])
        calls.append(1)
        return out

    opt._lbfgs_step = step_then_reweight
    r = opt.fit((x, 2 * _X), model, [7.0], verbose=0)
    assert len(calls) > 1
    assert "Fell back" not in r["message"], r["message"]
    assert "model called on" not in r["message"], r["message"]


@pytest.mark.parametrize("host_part", ["model", "derivative"])
@pytest.mark.parametrize("full", [False, True])
def test_warmup_loss_accepts_a_model_that_cannot_be_vmapped(full, host_part):
    """Regression: the whole-batch path vmapped over chunks, which skipped Phase 1."""

    def host(u):
        shape = jax.ShapeDtypeStruct(u.shape, u.dtype)
        return jax.pure_callback(np.asarray, shape, u)

    @jax.custom_jvp
    def model(x, a):
        return a * (host(x) if host_part == "model" else x)

    @model.defjvp
    def model_jvp(primals, tangents):
        (x, a), (dx, da) = primals, tangents
        return model(x, a), da * host(x) + a * dx

    loss = build_warmup_loss(
        model,
        denormalize=lambda p: p,
        var_reg_enabled=False,
        var_lambda=1.0,
        var_indices=None,
    )
    x = jnp.arange(1.0, 8.0)
    y = 2.0 * x
    p = jnp.array([1.0])
    fn = chunked_loss_fn(loss, 3, full_batch_fits=lambda n, k: full)
    value_and_grad, update = lbfgs_step_fns(loss, optax.lbfgs(), 3)
    for evaluate in (
        jax.value_and_grad(fn),
        lambda q, u, v: value_and_grad(q, u, v, full=full),
    ):
        value, grad = evaluate(p, x, y)
        np.testing.assert_allclose(value, 20.0)
        np.testing.assert_allclose(grad, [-40.0])
    update(grad, optax.lbfgs().init(p), p, value, x, y, full=full)


def test_clip_rate_stays_within_percent_range_across_reset():
    telemetry = DefenseLayerTelemetry()
    telemetry.record_lbfgs_iteration()
    telemetry.reset()
    telemetry.record_layer4_clip(2.0, 1.0)
    telemetry.record_lbfgs_iteration()
    telemetry.record_layer4_clip(2.0, 1.0)
    assert telemetry.get_trigger_rates()["layer4_clip_rate"] == 100.0


# --- r3-C01: a mid-warmup replacement must cover every group in the data -------


def test_r3_c01_mid_warmup_weights_missing_a_group_are_rejected():
    """Regression: JAX clamped group 1 to the only weight of the replacement."""
    groups = jnp.tile(jnp.array([0.0, 1.0]), 4)
    x = jnp.column_stack([groups, jnp.arange(8.0)])
    y = 1.0 + 8.0 * groups
    opt = AdaptiveHybridStreamingOptimizer(
        _cfg(
            chunk_size=4,
            warmup_iterations=2,
            max_warmup_iterations=2,
            enable_warm_start_detection=False,
            enable_cost_guard=False,
            active_switching_criteria=[],
            callback_frequency=1,
            enable_residual_weighting=True,
            residual_weights=[1.0, 9.0],
        )
    )
    rejected = []

    def callback(iteration, cost, params, info):
        if info["phase"] == 1 and iteration == 1:
            try:
                opt.set_residual_weights([4.0])
            except ValueError as exc:
                rejected.append(str(exc))

    opt.fit(
        (x, y),
        lambda x, a: jnp.full(x.shape[0], a),
        jnp.array([5.0]),
        callback=callback,
        verbose=0,
    )
    assert len(rejected) == 1 and "[0, 1)" in rejected[0]
    np.testing.assert_array_equal(opt._residual_weights_jax, [1.0, 9.0])
    # outside a warmup there is no data to check against; the next fit() does it
    opt.set_residual_weights([4.0])


# --- r3-C02: a reset during a step drops that step's clip too ------------------


@pytest.mark.parametrize("engine", ["phase", "adaptive"])
def test_r3_c02_clip_of_a_step_counted_before_reset_is_dropped(engine, monkeypatch):
    config = _cfg(
        chunk_size=4, enable_warm_start_detection=False, max_warmup_step_size=1e-4
    )
    y = 3.0 * _X
    p0 = jnp.array([1.0])

    def warmup():
        if engine == "phase":
            phase = WarmupPhase(config, _wrap(_line, p0))
            phase.run((_X, y), p0, [], _tracker())
        else:
            opt = AdaptiveHybridStreamingOptimizer(config)
            opt._run_phase1_warmup((_X, y), _line, p0)

    telemetry = get_defense_telemetry()
    record = telemetry.record_layer4_clip

    def reset_then_record(*args, **kwargs):
        telemetry.reset()  # lands between the step count and its clip
        record(*args, **kwargs)

    telemetry.reset()
    with monkeypatch.context() as patch:
        patch.setattr(telemetry, "record_layer4_clip", reset_then_record)
        warmup()
    assert (telemetry.total_lbfgs_iterations, telemetry.layer4_clip_triggers) == (0, 0)
    warmup()
    assert (telemetry.total_lbfgs_iterations, telemetry.layer4_clip_triggers) == (1, 1)


# --- r3-C03: the reported gradient describes the returned parameters -----------


def _run_gn(engine, config, model, y, p0, bounds=None):
    p0 = jnp.asarray(p0)
    if engine == "standalone":
        phase = GaussNewtonPhase(config, _wrap(model, p0), bounds)
        return phase.run((_X, y), p0, [], _tracker())
    opt = AdaptiveHybridStreamingOptimizer(config)
    opt._setup_normalization(model, p0, bounds)
    return opt._run_phase2_gauss_newton((_X, y), p0, verbose=0)


@pytest.mark.parametrize("case", ["free", "active-bound", "group-penalty"])
@pytest.mark.parametrize("engine", ["standalone", "adaptive"])
def test_r3_c03_final_gradient_is_at_the_returned_point(engine, case):
    kw = {
        "chunk_size": 4,
        "gauss_newton_max_iterations": 1,
        "trust_region_initial": 10.0,
        "regularization_factor": 0.0,
    }
    model, y, p0, bounds = _line, 2.0 * _X, [1.0], None
    if case == "active-bound":
        bounds = (jnp.array([0.0]), jnp.array([1.5]))  # J^T r != 0 at 1.5
    elif case == "group-penalty":
        model, y, p0 = _affine, 2.0 * _X + 1.0, [1.0, 0.0]
        kw.update(
            enable_group_variance_regularization=True,
            group_variance_indices=[(0, 2)],
            group_variance_lambda=1.0,
        )
    out = _run_gn(engine, _cfg(**kw), model, y, p0, bounds)
    q = out["final_params"]
    if case != "free":  # the data gradient alone does not vanish here
        residuals = y - model(_X, *q)
        assert abs(float(_X @ residuals)) > 1e-2
    assert out["gradient_norm"] == pytest.approx(0.0, abs=1e-9)
    assert out["convergence_reason"] == "Gradient norm below tolerance"


def test_r3_c03_retry_exhaustion_does_not_report_a_zero_gradient():
    opt = AdaptiveHybridStreamingOptimizer(
        _cfg(gauss_newton_max_iterations=1, max_retries_per_batch=0)
    )
    p0 = jnp.array([1.0])
    opt._setup_normalization(_line, p0, None)
    opt._gauss_newton_iteration = lambda data, p, radius: {
        "new_params": p,
        "new_cost": float("nan"),
        "gradient_norm": 1.0,
        "actual_reduction": 0.0,
        "trust_radius": radius,
    }
    out = opt._run_phase2_gauss_newton((_X, 2.0 * _X), p0, verbose=0)
    assert out["gradient_norm"] == pytest.approx(float(_X @ _X))


def test_r3_c03_stop_before_phase2_reports_the_projected_gradient():
    opt = AdaptiveHybridStreamingOptimizer(
        _cfg(enable_warm_start_detection=False, callback_frequency=1)
    )
    r = opt.fit(
        (_X, 2.0 * _X),
        _line,
        jnp.array([1.5]),
        bounds=(jnp.array([0.0]), jnp.array([1.5])),
        callback=lambda iteration, cost, params, info: True,
        verbose=0,
    )
    diagnostics = r["streaming_diagnostics"]
    assert diagnostics["phase_iterations"]["phase2"] == 0
    assert diagnostics["gauss_newton_diagnostics"]["gradient_norm"] == 0.0


@pytest.mark.parametrize("trust_radius", [10.0, 0.1], ids=["accepted", "clipped"])
def test_r3_c03_phase2_callback_gradient_matches_its_params(trust_radius):
    """Regression: the callback got the new point with the previous gradient."""
    y = 2.0 * _X
    opt = AdaptiveHybridStreamingOptimizer(
        _cfg(
            chunk_size=4,
            trust_region_initial=trust_radius,
            regularization_factor=0.0,
            callback_frequency=1,
        )
    )
    p0 = jnp.array([1.0])
    opt._setup_normalization(_line, p0, None)
    seen = []
    opt._fit_callback = lambda it, cost, params, info: seen.append(
        (float(params[0]), cost, info["gradient_norm"])
    )
    opt._run_phase2_gauss_newton((_X, y), p0, verbose=0)
    assert seen
    for a, cost, gradient_norm in seen:
        residuals = y - a * _X
        assert cost == pytest.approx(0.5 * float(residuals @ residuals), abs=1e-12)
        assert gradient_norm == pytest.approx(abs(float(_X @ residuals)), abs=1e-9)


def test_r3_c03_rejected_trial_is_not_reported_to_the_callback():
    opt = AdaptiveHybridStreamingOptimizer(
        _cfg(gauss_newton_max_iterations=1, callback_frequency=1)
    )
    p0 = jnp.array([1.0])
    opt._setup_normalization(_line, p0, None)
    opt._gauss_newton_iteration = lambda data, p, radius: {
        "new_params": jnp.array([9.0]),
        "new_cost": 1e30,
        "gradient_norm": float(_X @ _X),
        "actual_reduction": float(_X @ _X) - 1e30,
        "trust_radius": radius,
    }
    seen = []
    opt._fit_callback = lambda it, cost, params, info: seen.append(
        (float(params[0]), cost, info["gradient_norm"])
    )
    opt._run_phase2_gauss_newton((_X, 2.0 * _X), p0, verbose=0)
    ssr = float(_X @ _X)
    assert seen == [(1.0, pytest.approx(0.5 * ssr), pytest.approx(ssr))]


# --- r3-C04: phase entry points accept array-like starting parameters ----------


@pytest.mark.parametrize("bounds", [None, (jnp.array([0.0]), jnp.array([5.0]))])
@pytest.mark.parametrize("phase_type", [GaussNewtonPhase, WarmupPhase])
def test_r3_c04_phases_accept_a_list_start(phase_type, bounds):
    config = _cfg(chunk_size=4, enable_warm_start_detection=False)
    data = (_X, 2.0 * _X)
    runs = [
        phase_type(config, _wrap(_line, [1.0]), bounds).run(data, p0, [], _tracker())
        for p0 in (jnp.array([1.0]), [1])
    ]
    np.testing.assert_allclose(runs[1]["best_params"], runs[0]["best_params"])


def test_r3_c04_orchestrator_accepts_a_list_start():
    orch = PhaseOrchestrator(_cfg(chunk_size=4, enable_warm_start_detection=False))
    orch.initialize_phases(_wrap(_line, [1.0]))
    out = orch.run((_X, 2.0 * _X), [1.0])
    np.testing.assert_allclose(out["normalized_params"], [2.0], rtol=1e-8)


@pytest.mark.parametrize(
    "bounds", [Bounds([0, 0], [10, 10]), Bounds(0, 10)], ids=["arrays", "scalars"]
)
def test_hybrid_optimizer_accepts_scipy_bounds(bounds):
    x = np.linspace(0.0, 5.0, 200)

    def line(x, a, b):
        return a * x + b

    result = AdaptiveHybridStreamingOptimizer().fit(
        (x, 2 * x + 3), line, np.array([1.0, 1.0]), bounds=bounds, verbose=0
    )
    np.testing.assert_allclose(result["x"], [2.0, 3.0], atol=1e-6)


def test_hybrid_optimizer_rejects_complex_bounds():
    x = np.linspace(0.0, 5.0, 20)
    bounds = (np.array([2j, 0.0]), np.array([10.0, 10.0]))
    with pytest.raises(ValueError, match="`bounds` must be real-valued"):
        AdaptiveHybridStreamingOptimizer().fit(
            (x, x), lambda x, a, b: a * x + b, np.ones(2), bounds=bounds, verbose=0
        )
