"""Reading a user's array must never leave 64-bit precision off.

Every public fit entry point is run with every array-like argument wrapped in a
:class:`Watched` container. One container switches ``jax_enable_x64`` off while it
is read; no other read, and no JAX conversion made by NLSQ, may then see it off.
"""

import inspect
import sys
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import nlsq
from nlsq.config import read_host
from nlsq.core.least_squares import LeastSquares
from nlsq.core.minpack import CurveFit
from nlsq.core.minpack import fit as minpack_fit
from nlsq.global_optimization import (
    CMAESConfig,
    CMAESOptimizer,
    MultiStartOrchestrator,
)
from nlsq.stability.fallback import FallbackOrchestrator
from nlsq.streaming.adaptive_hybrid import AdaptiveHybridStreamingOptimizer
from nlsq.streaming.exact_lm import exact_lm_fit
from nlsq.streaming.large_dataset import LargeDatasetFitter, fit_large_dataset
from nlsq.streaming.large_fit import fit_with_strategy
from nlsq.streaming.specs import Chunked, Exact

# none of these values survives a round trip through float32
SLOPE = 1.0 + 2.0**-25
X = np.linspace(1.0, 2.0, 40) + 2.0**-25
INPUTS = {
    "xdata": X,
    "ydata": SLOPE * X,
    "p0": np.array([SLOPE]),
    "sigma": np.full(40, SLOPE),
    "lower": np.array([1.0 + 2.0**-26]),
    "upper": np.array([1.0 + 2.0**-24]),
    "data_mask": np.ones(40, bool),
    "x_scale": np.array([SLOPE]),
    "transform": np.full(40, SLOPE),
}
# values that differ for one entry: here a 2-D covariance factor
OVERRIDES = {"least_squares_covariance_factor": {"transform": np.eye(40) * SLOPE}}
# extra coverage of one argument form; the audit below runs on the main entry
VARIANTS = {"least_squares_prepared", "least_squares_covariance_factor"}


def _input(entry, name):
    return OVERRIDES.get(entry, {}).get(name, INPUTS[name])


def line(x, a):
    return a * x


class ReadFailed(OSError):
    """Raised only by a read that was told to fail."""


class Watched:
    """An array container that records whether 64-bit was on at each read."""

    def __init__(self, data, log, mode=None):
        self._data, self._log, self._mode = data, log, mode
        self.shape, self.ndim = data.shape, data.ndim
        self.dtype, self.size = data.dtype, data.size

    def __len__(self):
        return len(self._data)

    def _read(self):
        self._log.append(jax.config.jax_enable_x64)
        if self._mode is not None:
            jax.config.update("jax_enable_x64", False)
            if self._mode == "raise":
                raise ReadFailed("read failed")

    def __getitem__(self, key):
        self._read()
        return self._data[key]

    def __array__(self, dtype=None, copy=None):
        self._read()
        return np.array(self._data, dtype=dtype)


def _bounds(v):
    return (v["lower"], v["upper"]) if "lower" in v else (-np.inf, np.inf)


def _rest(v, *named):
    """The arguments of ``v`` that a call does not pass by position or as bounds."""
    return {k: a for k, a in v.items() if k not in (*named, "lower", "upper")}


def _call(fn, v, **extra):
    with warnings.catch_warnings():
        # data_mask is a documented reason for curve_fit_large to leave exact streaming
        warnings.filterwarnings(
            "ignore", message="curve_fit_large: exact streaming not used"
        )
        return fn(
            line,
            v["xdata"],
            v["ydata"],
            bounds=_bounds(v),
            **_rest(v, "xdata", "ydata"),
            **extra,
        )


# one short run: these tests check dtypes and reads, not the search
SHORT_CMA = CMAESConfig(max_generations=5, popsize=8, restart_strategy="none", seed=0)

ALL = ("xdata", "ydata", "p0", "sigma", "lower", "upper", "data_mask", "x_scale")
NO_SCALE = ALL[:-1]
PLAIN = ALL[:-2]
UNWEIGHTED = ("xdata", "ydata", "p0", "lower", "upper")

# name: (callable whose signature is audited, arguments exercised, call)
ENTRIES = {
    "curve_fit": (nlsq.curve_fit, ALL, lambda v: _call(nlsq.curve_fit, v)),
    "curve_fit_multistart": (
        nlsq.curve_fit,
        NO_SCALE,
        lambda v: _call(nlsq.curve_fit, v, multistart=True, n_starts=2),
    ),
    "curve_fit_cmaes": (
        nlsq.curve_fit,
        NO_SCALE,
        lambda v: _call(nlsq.curve_fit, v, method="cmaes", cmaes_config=SHORT_CMA),
    ),
    "curve_fit_hybrid": (
        nlsq.curve_fit,
        UNWEIGHTED,
        lambda v: _call(nlsq.curve_fit, v, method="hybrid_streaming"),
    ),
    "CurveFit.curve_fit": (
        CurveFit.curve_fit,
        ALL,
        lambda v: _call(CurveFit().curve_fit, v),
    ),
    "fit": (nlsq.fit, PLAIN, lambda v: _call(nlsq.fit, v)),
    "fit_global": (
        nlsq.fit,
        PLAIN,
        lambda v: _call(nlsq.fit, v, workflow="auto_global"),
    ),
    "minpack.fit": (minpack_fit, PLAIN, lambda v: _call(minpack_fit, v)),
    "large_exact": (
        nlsq.curve_fit_large,
        PLAIN,
        lambda v: _call(nlsq.curve_fit_large, v, strategy=Exact(chunk_size=16)),
    ),
    "large_chunked": (
        nlsq.curve_fit_large,
        PLAIN,
        lambda v: _call(nlsq.curve_fit_large, v, strategy=Chunked()),
    ),
    "large_auto_masked": (
        nlsq.curve_fit_large,
        (*PLAIN, "data_mask"),
        lambda v: _call(nlsq.curve_fit_large, v, size_threshold=10),
    ),
    "large_auto": (
        nlsq.curve_fit_large,
        PLAIN,
        lambda v: _call(nlsq.curve_fit_large, v, size_threshold=10),
    ),
    "fit_with_strategy": (
        fit_with_strategy,
        PLAIN,
        lambda v: fit_with_strategy(
            Chunked(),
            line,
            v["xdata"],
            v["ydata"],
            v["p0"],
            sigma=v["sigma"],
            absolute_sigma=False,
            bounds=_bounds(v),
            check_finite=True,
            memory_limit_gb=None,
            show_progress=False,
            compute_covariance=True,
            kwargs={},
        ),
    ),
    "exact_lm_fit": (
        exact_lm_fit,
        PLAIN,
        lambda v: exact_lm_fit(
            line,
            v["xdata"],
            v["ydata"],
            v["p0"],
            sigma=v["sigma"],
            bounds=_bounds(v),
            chunk_size=16,
        ),
    ),
    "least_squares": (
        LeastSquares.least_squares,
        (
            "xdata",
            "ydata",
            "p0",
            "lower",
            "upper",
            "data_mask",
            "x_scale",
            "transform",
        ),
        lambda v: LeastSquares().least_squares(
            line,
            v["p0"],
            bounds=_bounds(v),
            **_rest(v, "p0"),
        ),
    ),
    "least_squares_prepared": (
        LeastSquares.least_squares,
        ("xdata", "ydata", "p0", "lower", "upper"),
        lambda v: LeastSquares().least_squares(
            line,
            v["p0"],
            prepared_bounds=_bounds(v),
            **_rest(v, "p0"),
        ),
    ),
    "least_squares_covariance_factor": (
        LeastSquares.least_squares,
        ("xdata", "ydata", "p0", "transform"),
        lambda v: LeastSquares().least_squares(line, v["p0"], **_rest(v, "p0")),
    ),
    "multistart": (
        MultiStartOrchestrator.fit,
        NO_SCALE,
        lambda v: _call(MultiStartOrchestrator().fit, v),
    ),
    "cmaes": (
        CMAESOptimizer.fit,
        NO_SCALE,
        lambda v: _call(CMAESOptimizer(config=SHORT_CMA).fit, v),
    ),
    "hybrid": (
        AdaptiveHybridStreamingOptimizer.fit,
        UNWEIGHTED,
        lambda v: AdaptiveHybridStreamingOptimizer().fit(
            (v["xdata"], v["ydata"]), line, p0=v["p0"], bounds=_bounds(v)
        ),
    ),
    "fallback": (
        FallbackOrchestrator.fit_with_fallback,
        NO_SCALE,
        lambda v: _call(FallbackOrchestrator().fit_with_fallback, v),
    ),
    "LargeDatasetFitter.fit": (
        LargeDatasetFitter.fit,
        ("xdata", "ydata", "p0", "sigma", "lower", "upper"),
        lambda v: _call(LargeDatasetFitter().fit, v),
    ),
    "LargeDatasetFitter.fit_with_progress": (
        LargeDatasetFitter.fit_with_progress,
        UNWEIGHTED,
        lambda v: _call(LargeDatasetFitter().fit_with_progress, v),
    ),
    "fit_large_dataset": (
        fit_large_dataset,
        ("xdata", "ydata", "p0"),
        lambda v: fit_large_dataset(line, v["xdata"], v["ydata"], v["p0"]),
    ),
}

CASES = [(e, a) for e, (_, args, _call_) in ENTRIES.items() for a in args]


def _popt(result):
    if isinstance(result, tuple):
        return np.asarray(result[0])
    if hasattr(result, "popt"):
        return np.asarray(result.popt)
    return np.asarray(result["x"] if "x" in result else result["popt"])


_controls: dict = {}


def _control(entry):
    if entry not in _controls:
        _, args, call = ENTRIES[entry]
        _controls[entry] = _popt(call({a: _input(entry, a) for a in args}))
    return _controls[entry]


@pytest.fixture
def conversions_with_x64_off(monkeypatch):
    """Record every ``jnp.asarray``/``jnp.array`` NLSQ makes while 64-bit is off."""
    seen = []
    for name in ("asarray", "array"):
        original = getattr(jnp, name)

        def spy(*args, _original=original, **kwargs):
            caller = sys._getframe(1).f_code.co_filename.replace("\\", "/")
            if "/nlsq/" in caller and not jax.config.jax_enable_x64:
                seen.append(caller)
            return _original(*args, **kwargs)

        monkeypatch.setattr(jnp, name, spy)
    yield seen
    jax.config.update("jax_enable_x64", True)


def _assert_read_failed(error):
    seen = []
    while error is not None and error not in seen:
        seen.append(error)
        error = error.__cause__ or error.__context__
    assert any(isinstance(e, ReadFailed) for e in seen), seen


@pytest.mark.parametrize(("entry", "flipping"), CASES)
def test_one_read_cannot_narrow_the_next(entry, flipping, conversions_with_x64_off):
    control = _control(entry)
    _, args, call = ENTRIES[entry]
    log: list = []
    values = {
        a: Watched(_input(entry, a), log, "flip" if a == flipping else None)
        for a in args
    }
    with warnings.catch_warnings():
        # JAX says so when it narrows a float64 request
        warnings.filterwarnings("error", message=".*[Ee]xplicitly requested dtype")
        popt = _popt(call(values))

    assert log, "no input was read"
    assert all(log), f"an input was read with 64-bit off: {log}"
    assert conversions_with_x64_off == []
    assert jax.config.jax_enable_x64
    tolerance = 1e-9 if "cmaes" in entry or entry == "fit_global" else 1e-12
    np.testing.assert_allclose(popt, control, rtol=0, atol=tolerance)
    if "lower" in args:
        assert INPUTS["lower"][0] <= popt[0] <= INPUTS["upper"][0]


@pytest.mark.parametrize(("entry", "failing"), CASES)
def test_a_failing_read_leaves_x64_on(entry, failing, conversions_with_x64_off):
    _, args, call = ENTRIES[entry]
    log: list = []
    values = {
        a: Watched(_input(entry, a), log, "raise" if a == failing else None)
        for a in args
    }
    with pytest.raises(Exception) as caught:
        call(values)
    # only the chosen argument raises this, so its read is what ended the call
    _assert_read_failed(caught.value)
    assert jax.config.jax_enable_x64, caught.value
    assert all(log), f"an input was read with 64-bit off: {log}"
    assert conversions_with_x64_off == []


class Bare:
    """A slice that offers ``__array__`` and nothing else: no shape, no dtype."""

    def __init__(self, data, log, mode):
        self._data, self._log, self._mode = data, log, mode

    def __array__(self, dtype=None, copy=None):
        self._log.append(jax.config.jax_enable_x64)
        if self._mode == "raise":
            jax.config.update("jax_enable_x64", False)
            raise ReadFailed("read failed")
        # convert through JAX first: a second read under one guard would narrow
        data = np.asarray(jnp.asarray(self._data))
        if self._mode == "flip":
            jax.config.update("jax_enable_x64", False)
        return np.array(data, dtype=dtype)


class Deferred:
    """A lazy source whose slices convert (and switch 64-bit off) only later."""

    def __init__(self, data, log, mode, block):
        self._data, self._log, self._mode = data, log, mode
        self._block = block
        self.shape, self.ndim = data.shape, data.ndim
        self.dtype, self.size = data.dtype, data.size

    def __len__(self):
        return len(self._data)

    def __getitem__(self, key):
        return self._block(self._data[key], self._log, self._mode)

    def __array__(self, dtype=None, copy=None):
        return np.array(self._data, dtype=dtype)


# how an exact fit of lazy sources is reached
LAZY_ROUTES = {
    "exact": {"strategy": Exact(chunk_size=16)},
    "auto": {"size_threshold": 10},
    # the default route first scans the sources for non-finite values itself
    "auto_unchecked": {"size_threshold": 10, "check_finite": False},
}
# a ``Watched`` source switches the flag in ``__getitem__``, the others afterwards
LAZY_SOURCES = {
    "slice": Watched,
    "block": lambda data, log, mode: Deferred(data, log, mode, Watched),
    "bare_block": lambda data, log, mode: Deferred(data, log, mode, Bare),
}


def _fit_lazy(route, kind, chosen, mode):
    log: list = []
    sources = {
        a: LAZY_SOURCES[kind](INPUTS[a], log, mode if a == chosen else None)
        for a in ("xdata", "ydata", "sigma")
    }
    result = nlsq.curve_fit_large(
        line,
        sources["xdata"],
        sources["ydata"],
        p0=INPUTS["p0"],
        sigma=sources["sigma"],
        **LAZY_ROUTES[route],
    )
    return _popt(result), log


@pytest.mark.parametrize("flipping", ["xdata", "ydata", "sigma"])
@pytest.mark.parametrize("kind", LAZY_SOURCES)
@pytest.mark.parametrize("route", LAZY_ROUTES)
def test_a_lazy_read_cannot_narrow_an_exact_fit(
    route, kind, flipping, conversions_with_x64_off
):
    popt, log = _fit_lazy(route, kind, flipping, "flip")
    assert log and all(log), log
    assert conversions_with_x64_off == []
    assert jax.config.jax_enable_x64
    np.testing.assert_allclose(popt, [SLOPE], rtol=0, atol=1e-12)


@pytest.mark.parametrize("failing", ["xdata", "ydata", "sigma"])
@pytest.mark.parametrize("kind", LAZY_SOURCES)
@pytest.mark.parametrize("route", LAZY_ROUTES)
def test_a_failing_lazy_read_leaves_x64_on(
    route, kind, failing, conversions_with_x64_off
):
    with pytest.raises(Exception) as caught:
        _fit_lazy(route, kind, failing, "raise")
    _assert_read_failed(caught.value)
    assert jax.config.jax_enable_x64
    assert conversions_with_x64_off == []


SHAPELESS_ROUTES = {
    **{
        name: lambda v, route=route: nlsq.curve_fit_large(
            line, v["xdata"], v["ydata"], p0=v["p0"], sigma=v["sigma"], **route
        )
        for name, route in LAZY_ROUTES.items()
    },
    "exact_lm_fit": lambda v: exact_lm_fit(
        line, v["xdata"], v["ydata"], v["p0"], sigma=v["sigma"], chunk_size=16
    ),
}


@pytest.mark.parametrize("flipping", ["xdata", "ydata", "p0", "sigma"])
@pytest.mark.parametrize("route", SHAPELESS_ROUTES)
def test_inputs_without_a_shape_are_read_once(
    route, flipping, conversions_with_x64_off
):
    log: list = []
    values = {
        a: Bare(INPUTS[a], log, "flip" if a == flipping else None)
        for a in ("xdata", "ydata", "p0", "sigma")
    }
    popt = _popt(SHAPELESS_ROUTES[route](values))
    np.testing.assert_allclose(popt, [SLOPE], rtol=0, atol=1e-12)
    assert log == [True] * 4, log
    assert conversions_with_x64_off == []
    assert jax.config.jax_enable_x64


@pytest.mark.parametrize("flipping", [0, 1])
def test_a_deferred_factory_block_cannot_narrow_the_next(
    flipping, conversions_with_x64_off
):
    log: list = []

    def factory(chunk):
        for s in range(0, len(X), chunk):
            yield tuple(
                Watched(a[s : s + chunk], log, "flip" if i == flipping else None)
                for i, a in enumerate((INPUTS["xdata"], INPUTS["ydata"]))
            )

    popt = nlsq.curve_fit_large(
        line, factory, None, p0=INPUTS["p0"], strategy=Exact(chunk_size=16)
    )[0]
    assert log and all(log), log
    assert conversions_with_x64_off == []
    assert jax.config.jax_enable_x64
    np.testing.assert_allclose(popt, [SLOPE], rtol=0, atol=1e-12)


class Nullable:
    """Converts to float when asked for it, and to objects otherwise."""

    def __array__(self, dtype=None, copy=None):
        return np.array([1.0, 2.0], dtype=dtype or object)


@jax.tree_util.register_pytree_node_class
class Tagged:
    def __init__(self, data):
        self.data = data

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.data, dtype=dtype)

    def tree_flatten(self):
        return (self.data,), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


@pytest.mark.parametrize("value", [Nullable(), Tagged(np.ones(2))])
def test_read_host_keeps_what_a_later_step_must_see(value):
    assert read_host(value) is value
    assert read_host((value, 1.0))[0] is value


def test_a_long_list_of_numbers_is_passed_on_unchanged():
    values = [1.0, 2, np.float64(3.0)]
    assert read_host(values) is values


# parameter names that carry user arrays, and the argument of ``ENTRIES`` they take
_ARRAY_PARAMETERS = {
    "xdata": "xdata",
    "x": "xdata",
    "data_source": "xdata",  # the hybrid optimizer takes (xdata, ydata)
    "ydata": "ydata",
    "y": "ydata",
    "p0": "p0",
    "x0": "p0",
    "sigma": "sigma",
    "bounds": "lower",
    "prepared_bounds": "lower",
    "data_mask": "data_mask",
    "x_scale": "x_scale",
    "transform": "transform",
}
# every other parameter: a function, an option, a scalar or a config object; the
# last line is passed on to the model or ignored, never converted by NLSQ
_NOT_ARRAYS = set(
    """
    self f fun func model jac callback logger
    absolute_sigma auto_bounds auto_size_detection batch_size bounds_safety_factor
    center_on_p0 check_finite chunk_size compute_covariance compute_diagnostics
    fallback fallback_verbose ftol full_output f_scale global_search goal gtol
    jacobian_mode loss max_fallback_attempts max_jacobian_elements_for_svd max_nfev
    memory_limit_gb method multistart n_points n_starts rescale_data return_eval
    sampler scale_factor show_progress size_threshold solver stability timeit
    tr_options tr_solver verbose workflow xtol
    cmaes_config diagnostics_config diagnostics_level strategy
    args kwargs timeout_kwargs diff_step jac_sparsity
    """.split()  # noqa: SIM905
)
# arguments a signature names but this route rejects
_REJECTED = {
    "curve_fit_hybrid": {"sigma"},
    "hybrid": {"sigma"},
    "LargeDatasetFitter.fit_with_progress": {"sigma"},
}


@pytest.mark.parametrize("entry", sorted(set(ENTRIES) - VARIANTS))
def test_every_parameter_is_classified_and_exercised(entry):
    parameters = set(inspect.signature(ENTRIES[entry][0]).parameters)
    assert parameters - _NOT_ARRAYS - set(_ARRAY_PARAMETERS) == set()
    named = {_ARRAY_PARAMETERS[p] for p in parameters if p in _ARRAY_PARAMETERS}
    exercised = set(ENTRIES[entry][1])
    assert named - exercised <= _REJECTED.get(entry, set()), named - exercised
