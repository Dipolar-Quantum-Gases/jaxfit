"""Regressions for the 2026-11-26 B3 streaming review (C01-C06, round 2 r2-C01..C04)."""

import warnings
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import Bounds

from nlsq import curve_fit, curve_fit_large
from nlsq.result import OptimizeWarning
from nlsq.streaming import (
    Auto,
    Chunked,
    Exact,
    InMemory,
    LargeDatasetFitter,
    LDMemoryConfig,
)
from nlsq.streaming import exact_lm as lm
from nlsq.streaming.normal_equations import FactorySource


def line(x, a):
    return a * x


def constant(x, a):
    return a + 0 * x


def _fitter(chunk: int, cls: type = LargeDatasetFitter) -> LargeDatasetFitter:
    return cls(config=LDMemoryConfig(max_chunk_size=chunk))


# --- C01: the damping placeholder must not become measured curvature ------------------


def test_c01_late_informative_column_does_not_depend_on_units():
    def physical(x, a, b):
        return a * x + a * (1e-10 * b) * x**2

    x = np.linspace(0.1, 1, 90)
    y = physical(x, 2.0, 1e10)
    out = lm.exact_lm_fit(
        physical, x, y, [0.0, 0.0], chunk_size=30, compute_covariance=False
    )
    assert out.success
    np.testing.assert_allclose(out.x * [1.0, 1e-10], [2.0, 1.0], rtol=1e-8)


# --- C02: one fitter, one active chunked fit ------------------------------------------


def test_c02_overlapping_chunked_fits_cannot_mix_accumulators():
    x = np.arange(1.0, 17.0)
    overlap = []

    class Overlapping(LargeDatasetFitter):
        def _update_parameters_convergence(self, *args, **kwargs):
            out = super()._update_parameters_convergence(*args, **kwargs)
            if not overlap:  # a second fit between two aggregation updates
                overlap.append(None)
                with pytest.raises(RuntimeError, match="already running") as err:
                    self.fit(line, x, 10 * x, p0=[1.0])
                overlap[0] = err.value
            return out

    fitter = _fitter(8, Overlapping)
    first = fitter.fit(line, x, 2 * x, p0=[1.0], absolute_sigma=True)
    assert overlap[0] is not None
    np.testing.assert_allclose(first.popt, [2.0])
    # the guard is released: the same fitter is reusable afterwards
    np.testing.assert_allclose(fitter.fit(line, x, 10 * x, p0=[1.0]).popt, [10.0])


# --- C03: pooled SSR keeps the linear term --------------------------------------------


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize("sigma_value", [None, 2.0])
def test_c03_bounded_chunks_pool_the_ssr_at_the_returned_estimate(retry, sigma_value):
    x = np.arange(20.0)
    order = np.random.default_rng(0).permutation(len(x))  # the chunker's shuffle
    y = np.empty_like(x)
    y[order[:10]], y[order[10:]] = 0.0, 4.0
    sigma = None if sigma_value is None else np.full(20, sigma_value)
    fitter = _fitter(10)
    if retry:  # the second chunk fails once and goes through the retry path
        inner, calls = fitter.curve_fit.curve_fit, []

        def flaky(*args, **kwargs):
            calls.append(None)
            if len(calls) == 2:
                raise FloatingPointError("transient")
            return inner(*args, **kwargs)

        fitter.curve_fit.curve_fit = flaky
    out = fitter.fit(constant, x, y, p0=[2.0], bounds=([1.0], [3.0]), sigma=sigma)
    assert out.n_chunks == 2 and out.success_rate == 1.0
    np.testing.assert_allclose(out.popt, [2.0], rtol=1e-6)
    # SSR(2) = 80 over 19 dof, (J^T J)^-1 = 1/20 (sigma cancels in the scaled pcov)
    np.testing.assert_allclose(out.pcov, [[80 / 19 / 20]], rtol=1e-6)


# --- C04: complex input is rejected, never truncated ----------------------------------

_X = np.arange(1.0, 7.0)
_COMPLEX = {
    "xdata": _X + 1j * _X,
    "ydata": 2 * _X + 3j * _X,
    "sigma": np.full(6, 1 + 1j),
}
_STRATEGIES = {
    "exact": Exact(chunk_size=2),
    "auto": Auto(size_threshold=1, exact=Exact(chunk_size=2)),
    "chunked": Chunked(chunk_size=3),
}


@pytest.mark.parametrize("as_list", [False, True])
@pytest.mark.parametrize("name", list(_COMPLEX))
@pytest.mark.parametrize("strategy", ["exact", "auto"])
def test_c04_complex_data_is_rejected(strategy, name, as_list):
    data = {"xdata": _X, "ydata": 2 * _X, "sigma": None}
    data[name] = _COMPLEX[name].tolist() if as_list else _COMPLEX[name]
    with pytest.raises(ValueError, match=f"`{name}` must be real-valued"):
        curve_fit_large(line, p0=[1.0], strategy=_STRATEGIES[strategy], **data)


@pytest.mark.parametrize("as_list", [False, True])
@pytest.mark.parametrize("strategy", list(_STRATEGIES))
def test_c04_complex_p0_is_rejected(strategy, as_list):
    p0 = [1 + 3j] if as_list else np.array([1 + 3j])
    with pytest.raises(TypeError, match="`p0` must be real-valued"):
        curve_fit_large(line, _X, 2 * _X, p0=p0, strategy=_STRATEGIES[strategy])


def test_c04_direct_exact_lm_complex_p0_is_rejected():
    with pytest.raises(TypeError, match="`p0` must be real-valued"):
        lm.exact_lm_fit(line, _X, 2 * _X, np.array([1 + 3j]))


@pytest.mark.parametrize("part", [0, 1, 2])
@pytest.mark.parametrize("bad_block", [0, 1])
def test_c04_complex_factory_block_is_rejected(part, bad_block):
    def factory(chunk):
        for i, s in enumerate(range(0, 6, chunk)):
            block = [_X[s : s + chunk], 2 * _X[s : s + chunk], np.ones(chunk)]
            if i == bad_block:
                block[part] = block[part] + 1j
            yield tuple(block)

    name = ("xdata", "ydata", "sigma")[part]
    with pytest.raises(ValueError, match=f"`{name}` must be real-valued"):
        lm.exact_lm_fit(line, factory, None, [1.0], chunk_size=2)


def test_c04_complex_data_is_rejected_before_accelerator_placement(monkeypatch):
    monkeypatch.setattr(lm, "_free_device_bytes", lambda: 2**40)
    with pytest.raises(ValueError, match="`ydata` must be real-valued"):
        lm.exact_lm_fit(line, _X, _COMPLEX["ydata"], [1.0])


# --- C05: factory iterators are closed after any failure ------------------------------


@pytest.mark.parametrize("bad_block", [0, 1, 2])
def test_c05_head_and_pass_failures_close_the_factory_file(tmp_path, bad_block):
    path = Path(tmp_path) / "data.txt"
    path.write_text("x")
    handles = []

    def factory(chunk):
        with path.open() as handle:
            handles.append(handle)
            if bad_block:
                yield _X[:1], 2 * _X[:1]  # head needs a second block
            if bad_block == 2:
                yield _X[:2], 2 * _X[:2]  # fails after the head, inside pass 1
            yield np.ones(2), np.ones(1)
            yield _X[:2], 2 * _X[:2]

    # pytest.raises keeps the traceback alive, so only an explicit close() closes it
    with pytest.raises(ValueError, match="equal lengths") as err:
        lm.exact_lm_fit(line, factory, None, [1.0], chunk_size=2)
    assert [h.closed for h in handles] == [True], err.traceback


def test_c05_tsqr_pass_failure_closes_the_factory_file(tmp_path):
    path = Path(tmp_path) / "data.txt"
    path.write_text("x")
    handles = []
    x = np.linspace(0.1, 1.0, 12)

    def collinear(x, a, b):  # nearly collinear: pcov takes the TSQR pass
        return a * x + b * (x + 1e-4 * x * x)

    y = np.asarray(collinear(x, 1.0, 1.0))

    def factory(chunk):
        with path.open() as handle:
            handles.append(handle)
            cut = 0 if len(handles) == 1 else 1  # exact at p0: pass 2 is TSQR
            for s in range(0, 12, chunk):
                yield x[s : s + chunk], y[s : s + chunk - cut]

    with pytest.raises(ValueError, match="equal lengths") as err:
        lm.exact_lm_fit(collinear, factory, None, [1.0, 1.0], chunk_size=3)
    assert [h.closed for h in handles] == [True, True], err.traceback


# --- C06: a callback stop ends the chunked fit ----------------------------------------


@pytest.mark.parametrize("stop_at_chunk", [0, 1])
def test_c06_callback_stop_ends_the_chunked_fit(stop_at_chunk):
    x = np.arange(1.0, 31.0)
    y = 15 * x + np.sin(x)  # every chunk has its own optimum, so each one iterates
    starts = []

    def stop(iteration, cost, params, info):
        if iteration == 1:
            starts.append(None)
        return len(starts) == stop_at_chunk + 1

    with pytest.warns(OptimizeWarning, match="callback"):
        out = _fitter(10).fit(line, x, y, p0=[1.0], callback=stop)
    assert len(starts) == stop_at_chunk + 1  # no further chunk was scheduled
    assert out.success is False and out.status == -2
    assert "callback" in out.message
    assert out.success_rate == pytest.approx(stop_at_chunk / 3)
    assert [r["success"] for r in out.chunk_results] == [True] * stop_at_chunk + [False]
    assert out.chunk_results[-1]["stopped_by_callback"] is True
    assert out.failure_summary["total_failures"] == 0
    assert np.isfinite(out.popt).all()
    if stop_at_chunk:
        np.testing.assert_allclose(out.popt, [15.0], rtol=1e-2)
        assert np.isfinite(out.pcov).all()
    else:
        assert np.isinf(out.pcov).all()


def test_c06_callback_stop_during_a_retry_ends_the_chunked_fit():
    x = np.arange(1.0, 31.0)
    fitter = _fitter(10)
    inner, calls = fitter.curve_fit.curve_fit, []

    def flaky(*args, **kwargs):
        calls.append(None)
        if len(calls) == 2:
            raise FloatingPointError("transient")
        if len(calls) == 3:
            kwargs["callback"] = lambda **_: True
        return inner(*args, **kwargs)

    fitter.curve_fit.curve_fit = flaky
    with pytest.warns(OptimizeWarning, match="callback"):
        out = fitter.fit(line, x, 15 * x, p0=[1.0], callback=lambda **_: False)
    assert len(calls) == 3
    assert out.status == -2 and out.success is False
    np.testing.assert_allclose(out.popt, [15.0])


def test_c06_curve_fit_large_returns_the_best_point_on_a_stop():
    x = np.arange(1.0, 31.0)
    with pytest.warns(OptimizeWarning, match="callback"):
        popt, pcov = curve_fit_large(
            line,
            x,
            15 * x,
            p0=[1.0],
            strategy=Chunked(chunk_size=10, options={"callback": lambda **_: True}),
        )
    assert popt.shape == (1,) and pcov.shape == (1, 1)


# --- r2-C01: a one-chunk callback stop is identifiable -------------------------------


def test_r2_c01_single_chunk_callback_stop_keeps_status_and_message():
    x = np.arange(1.0, 21.0)
    stop = {"p0": [1.0], "callback": lambda **_: True}
    reference = curve_fit(line, x, 6 * x, **stop)
    with pytest.warns(OptimizeWarning, match="callback"):
        out = _fitter(20).fit(line, x, 6 * x, **stop)
    assert out.status == reference.status == -2
    assert out.message == reference.message
    assert out.success is reference.success is True  # as the in-memory solver reports
    assert out.nonconverged is False
    np.testing.assert_allclose(out.popt, reference.popt)

    # curve_fit_large returns only (popt, pcov): the warning is the one signal there
    chunked = Chunked(chunk_size=20, options={"callback": stop["callback"]})
    with pytest.warns(OptimizeWarning, match="callback"):
        popt, _ = curve_fit_large(line, x, 6 * x, p0=[1.0], strategy=chunked)
    np.testing.assert_allclose(popt, reference.popt)


# --- r2-C02: every exhausted factory iterator is closed ------------------------------


class _Blocks:
    """A closeable one-pass iterator over ``(x, 3x)`` blocks."""

    def __init__(self, x: np.ndarray, chunk: int):
        self.items = iter(_pairs(x, chunk))
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.items)

    def close(self) -> None:
        self.closed = True


def _pairs(x: np.ndarray, chunk: int) -> list:
    return [(x[i : i + chunk], 3 * x[i : i + chunk]) for i in range(0, x.size, chunk)]


@pytest.mark.parametrize("max_nfev", [None, 1])
def test_r2_c02_exhausted_factory_iterators_are_closed(max_nfev):
    x = np.arange(1.0, 9.0)
    opened: list[_Blocks] = []

    def factory(chunk):
        assert all(it.closed for it in opened)  # closed before the next pass opens
        opened.append(_Blocks(x, chunk))
        return opened[-1]

    out = lm.exact_lm_fit(line, factory, None, [1.0], chunk_size=2, max_nfev=max_nfev)
    assert opened and all(it.closed for it in opened)

    source = FactorySource(factory, 2, x.size)  # the TSQR covariance pass
    for _ in range(2):
        lm.tsqr_r_factor(line, out.x, source, 2, weighted=False)
        assert all(it.closed for it in opened)

    class Reiterable:  # one object for every call: only its fresh iterators are closed
        closed = False

        def __iter__(self):
            return _Blocks(x, 2)

        def close(self) -> None:
            self.closed = True

    shared = Reiterable()
    for iterator_source in (shared, _pairs(x, 2)):  # a list iterator has no close()
        res = lm.exact_lm_fit(
            line, lambda _, s=iterator_source: s, None, [1.0], chunk_size=2
        )
        np.testing.assert_allclose(res.x, [3.0])
    assert not shared.closed


# --- r2-C03: device placement never casts complex object arrays ----------------------


@pytest.mark.parametrize("complex_type", [np.complex64, complex])
@pytest.mark.parametrize("name", ["xdata", "ydata", "sigma", "scalar sigma"])
def test_r2_c03_placement_rejects_complex_object_arrays(
    monkeypatch, name, complex_type
):
    monkeypatch.setattr(lm, "_free_device_bytes", lambda: 2**40)
    x = np.arange(1.0, 7.0)
    data = {"xdata": x, "ydata": 3 * x, "sigma": np.ones(6)}
    ok = lm.exact_lm_fit(  # real object arrays still fit
        line,
        x.astype(object),
        (3 * x).astype(object),
        [1.0],
        sigma=np.ones(6, dtype=object),
        chunk_size=2,
    )
    np.testing.assert_allclose(ok.x, [3.0])

    key = name.split()[-1]
    values = [complex_type(v + 2j) for v in data[key]]
    data[key] = np.array(values[0] if name == "scalar sigma" else values, dtype=object)
    with warnings.catch_warnings():
        warnings.simplefilter("error", np.exceptions.ComplexWarning)
        with pytest.raises(ValueError, match=f"`{key}` must be real"):
            lm.exact_lm_fit(
                line,
                data["xdata"],
                data["ydata"],
                [1.0],
                sigma=data["sigma"],
                chunk_size=2,
            )


# --- r2-C04: the direct exact path rejects complex bounds ----------------------------


@pytest.mark.parametrize("factory", [False, True])
@pytest.mark.parametrize(
    "bounds",
    [(np.array([0 + 2j]), np.array([1 + 3j])), (0.0, 5 + 1j)],
    ids=["arrays", "scalar"],
)
def test_r2_c04_direct_exact_fit_rejects_complex_bounds(bounds, factory):
    x = np.arange(1.0, 7.0)
    data = (lambda chunk: iter(_pairs(x, chunk)), None) if factory else (x, 3 * x)
    with warnings.catch_warnings():
        warnings.simplefilter("error", np.exceptions.ComplexWarning)
        with pytest.raises(ValueError, match="`bounds` must be real"):
            lm.exact_lm_fit(line, *data, [0.5], bounds=bounds, chunk_size=2)


# --- skipping the covariance keeps the combined estimate ------------------------------


def test_r2_compute_covariance_false_keeps_the_combined_estimate():
    def decay(x, a, b):
        return a * jnp.exp(-b * x)

    x = np.linspace(0, 3, 4000)
    y = 2.5 * np.exp(-1.3 * x) + np.random.default_rng(0).normal(0, 0.01, x.size)
    full = _fitter(1000).fit(decay, x, y, p0=[1.0, 1.0])
    skipped = _fitter(1000).fit(decay, x, y, p0=[1.0, 1.0], compute_covariance=False)
    assert skipped.n_chunks == 4 and skipped.success
    np.testing.assert_allclose(skipped.popt, full.popt, rtol=1e-12)
    np.testing.assert_allclose(skipped.x, full.popt, rtol=1e-12)
    assert skipped.pcov is None and np.isfinite(full.pcov).all()


def test_r2_c04_in_memory_large_fit_does_not_elide_complex_infinite_bounds():
    x = np.arange(1.0, 7.0)
    bounds = (np.array([-np.inf + 2j]), np.array([np.inf + 3j]))
    with warnings.catch_warnings():
        warnings.simplefilter("error", np.exceptions.ComplexWarning)
        with pytest.raises(ValueError, match="`bounds` must be real"):
            curve_fit_large(line, x, 3 * x, p0=[0.5], bounds=bounds)


@pytest.mark.parametrize(
    "model",
    [lambda x, a: x.at[:].multiply(a), lambda x, a: jnp.array([a])],
    ids=["jax-array-method", "length-one-constant"],
)
def test_chunked_preflight_accepts_what_curve_fit_accepts(model):
    """The preflight passed NumPy predictors and rejected a (1,) output."""
    from nlsq import curve_fit_large
    from nlsq.streaming.specs import Chunked

    x = np.linspace(1.0, 2.0, 40)
    constant = model(jnp.asarray(x), 1.0).shape == (1,)
    y = np.full(x.size, 3.0) if constant else 3.0 * x
    popt, _ = curve_fit_large(model, x, y, p0=[1.0], strategy=Chunked(chunk_size=10))
    np.testing.assert_allclose(popt, [3.0], rtol=1e-6)


def _line2(x, a, b):
    return a * x + b


@pytest.mark.parametrize(
    "strategy",
    [
        Auto(size_threshold=10),
        Exact(chunk_size=20),
        Chunked(chunk_size=20),
        InMemory(),
    ],
)
def test_large_fit_estimates_auto_p0_like_curve_fit(strategy):
    x = np.linspace(0.0, 5.0, 60)
    popt, _ = curve_fit_large(_line2, x, 2 * x + 3, p0="auto", strategy=strategy)
    np.testing.assert_allclose(popt, [2.0, 3.0], atol=1e-6)


@pytest.mark.parametrize("container", [tuple, list])
def test_large_dataset_fitter_chunks_coordinate_containers(container):
    x1 = np.linspace(0.0, 5.0, 60)
    x2 = np.cos(x1)

    def plane(x, a, b):
        return a * x[0] + b * x[1]

    result = _fitter(20).fit(
        plane, container((x1, x2)), list(2 * x1 + 3 * x2), p0=[1.0, 1.0]
    )
    assert result.n_chunks == 3
    np.testing.assert_allclose(result.popt, [2.0, 3.0], atol=1e-6)


@pytest.mark.parametrize("chunk", [20, 1000])
def test_large_dataset_fitter_accepts_scipy_bounds(chunk):
    x = np.linspace(0.0, 5.0, 60)
    result = _fitter(chunk).fit(
        _line2, x, 2 * x + 3, p0=[1.0, 1.0], bounds=Bounds([0, 0], [10, 10])
    )
    np.testing.assert_allclose(result.popt, [2.0, 3.0], atol=1e-6)


def test_exact_lm_fit_accepts_scipy_bounds():
    x = np.linspace(0.0, 5.0, 60)
    result = lm.exact_lm_fit(
        _line2, x, 2 * x + 3, [1.0, 1.0], bounds=Bounds(0, 10), chunk_size=20
    )
    np.testing.assert_allclose(result.x, [2.0, 3.0], atol=1e-6)


def _min_start(x, a):
    return x * 0 + jnp.sqrt(a)


_min_start.estimate_p0 = lambda x, y: [float(np.min(y))]


@pytest.mark.parametrize(
    "strategy",
    [
        lambda options: Chunked(chunk_size=20, options=options),
        lambda options: Auto(
            size_threshold=10, exact=None, chunked=Chunked(options=options)
        ),
    ],
)
def test_auto_p0_ignores_rows_masked_in_strategy_options(strategy):
    x = np.linspace(0.0, 5.0, 60)
    y = np.full(60, 2.0)
    y[0] = -100.0
    mask = y > 0
    popt, _ = curve_fit_large(
        _min_start, x, y, p0="auto", strategy=strategy({"data_mask": mask})
    )
    np.testing.assert_allclose(popt, [4.0], rtol=1e-6)


@pytest.mark.parametrize("source", ["memmap", "factory"])
def test_auto_p0_rejects_sources_it_would_read_whole(tmp_path, source):
    x = np.linspace(0.0, 5.0, 60)
    if source == "memmap":
        xdata = np.memmap(tmp_path / "x", dtype=float, mode="w+", shape=60)
        xdata[:] = x
        ydata = 2 * x + 3
    else:
        xdata, ydata = (lambda chunk: iter([(x, 2 * x + 3)])), None
    with pytest.raises(ValueError, match="p0='auto' needs"):
        curve_fit_large(_line2, xdata, ydata, p0="auto", strategy=Exact(chunk_size=60))
