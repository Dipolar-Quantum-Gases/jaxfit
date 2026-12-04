"""NLSQ computes in float64 whatever precision a model or Jacobian returns.

Each case runs a public entry point twice: with callables returning float32, and with
the same rounded values returned as float64. NLSQ's own arithmetic is float64 exactly
when the two agree, including at a magnitude whose squares overflow float32.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from nlsq import curve_fit, curve_fit_large, fit
from nlsq.config import ComplexOutputError, model_output, to_float64
from nlsq.core.least_squares import AutoDiffJacobian, LeastSquares
from nlsq.core.sparse_jacobian import SparseJacobianComputer, SparseOptimizer
from nlsq.core.trf import TrustRegionReflective
from nlsq.global_optimization import GlobalOptimizationConfig, TournamentSelector
from nlsq.streaming import specs
from nlsq.streaming.hybrid_config import HybridStreamingConfig

X = np.linspace(0.0, 4.0, 200)
TRUE = np.array([2.5, 1.3, 0.5])
P0 = np.array([2.0, 1.0, 0.0])
BOUNDS = (np.array([0.0, 0.0, -5.0]), np.array([10.0, 10.0, 5.0]))
NOISE = 0.01 * np.random.default_rng(0).standard_normal(X.size)


def _clean(x, a, b, c):
    return a * jnp.exp(-b * x) + c


def _callables(dtype, scale):
    def f(x, a, b, c):
        return (scale * _clean(x, a, b, c)).astype(jnp.float32).astype(dtype)

    def jac(x, a, b, c):
        e = jnp.exp(-b * x)
        columns = jnp.stack([e, -a * x * e, jnp.ones_like(x)], axis=1)
        return (scale * columns).astype(jnp.float32).astype(dtype)

    y = scale * (np.asarray(_clean(jnp.asarray(X), *TRUE)) + NOISE)
    return f, jac, y


def _residual(f, x, p):
    """A residual rounded once, like ``f`` and in its dtype: subtracting two rounded
    model values would round in float32 in one run only."""
    scale = jnp.max(jnp.abs(f(x, *TRUE))) / jnp.max(jnp.abs(_clean(x, *TRUE)))
    r = scale * (_clean(x, *p) - _clean(x, *TRUE))
    return r.astype(jnp.float32).astype(f(x, *TRUE).dtype)


def _curve_fit(**options):
    def run(f, jac, y):
        kwargs = dict(options)
        if kwargs.pop("analytic", False):
            kwargs["jac"] = jac
        popt, pcov = curve_fit(f, X, y, p0=P0, **kwargs)
        return popt, pcov

    return run


# the dtype comparison needs a few steps, not convergence
SHORT_HYBRID = HybridStreamingConfig(
    warmup_iterations=5, max_warmup_iterations=5, gauss_newton_max_iterations=5
)


def _large(strategy):
    def run(f, jac, y):
        result = curve_fit_large(f, X, y, p0=P0, strategy=strategy)
        if isinstance(result, tuple):
            return result[0], result[1]
        return result.popt, result.pcov

    return run


def _direct(analytic, **options):
    def run(f, jac, y):
        x = jnp.asarray(X)
        kwargs = dict(options)
        if analytic:
            kwargs["jac"] = lambda p: jac(x, *p)
        r = LeastSquares().least_squares(lambda p: _residual(f, x, p), P0, **kwargs)
        return r.x, r.cost, r.jac, r.fun, r.grad

    return run


def _predictor(f, jac, y):
    r = LeastSquares().least_squares(
        f, P0, xdata=jnp.asarray(X), ydata=jnp.asarray(y), jac=jac
    )
    return r.x, r.cost, r.jac, r.fun


def _trf(bounds):
    def run(f, jac, y):
        x = jnp.asarray(X)
        mask = jnp.ones(X.size, bool)
        p0 = jnp.asarray(P0)

        def fun(p, xd, yd, m, t):
            return _residual(f, xd, p)

        def J(p, xd, yd, m, t):
            return jac(xd, *p)

        lb, ub = bounds
        r = TrustRegionReflective().trf(
            fun, x, jnp.asarray(y), J, mask, None, p0,
            fun(p0, x, None, mask, None), J(p0, x, None, mask, None),
            lb, ub, 1e-8, 1e-8, 1e-8, 100, 1.0, np.ones(3), None, {}, 0,
        )  # fmt: skip
        return r.x, r.cost, r.jac, r.fun, r.grad

    return run


def _autodiff(mode):
    def run(f, jac, y):
        g = AutoDiffJacobian().create_ad_jacobian(
            lambda p, xd, yd, m, t: f(xd, *p), 3, masked=True, mode=mode
        )
        params = jnp.asarray(P0, jnp.float32)
        return (g(params, jnp.asarray(X), None, None, None),)

    return run


def _sparse(f, jac, y):
    computer = SparseJacobianComputer()
    x, yj = jnp.asarray(X), jnp.asarray(y)
    J = computer.compute_sparse_jacobian(lambda p, xd, *a: jac(xd, *p), P0, x, yj)
    _, sparsity = computer.detect_sparsity_pattern(f, P0, x)
    optimized = SparseOptimizer().optimize_with_sparsity(f, P0, x, yj)
    popt = optimized["x"] if isinstance(optimized, dict) else optimized.x
    return J.toarray(), sparsity, popt


def _result_methods(f, jac, y):
    r = fit(f, X, y, p0=P0)
    return r.popt, r.pcov, r.predictions, r.prediction_interval()


def _custom_loss(f, jac, y):
    """A loss returning the dtype of the callables, alongside a float64 model."""
    dtype = f(jnp.asarray(X), *TRUE).dtype

    def loss(z):
        rho = jnp.stack([2 * (jnp.sqrt(1 + z) - 1), (1 + z) ** -0.5,
                         -0.5 * (1 + z) ** -1.5])  # fmt: skip
        return rho.astype(jnp.float32).astype(dtype)

    return curve_fit(_clean, X, y / np.max(np.abs(y)), p0=P0, loss=loss)[:2]


CASES = {
    "trf": _curve_fit(),
    "trf-jac": _curve_fit(analytic=True),
    "trf-jac-bounded": _curve_fit(analytic=True, bounds=BOUNDS),
    "lm-jac": _curve_fit(analytic=True, method="lm"),
    "robust-jac": _curve_fit(analytic=True, loss="soft_l1"),
    "return-eval": lambda f, jac, y: curve_fit(f, X, y, p0=P0, full_output=True)[:2],
    "large-exact": _large(specs.Exact()),
    "large-hybrid": _large(specs.Hybrid(SHORT_HYBRID)),
    "large-chunked": _large(specs.Chunked()),
    "direct": _direct(False),
    "direct-jac": _direct(True),
    "direct-bounded": _direct(False, bounds=BOUNDS),
    "direct-jac-lm": _direct(True, method="lm"),
    "direct-mask": _direct(True, data_mask=jnp.arange(X.size) % 2 == 0),
    "predictor-jac": _predictor,
    "trf-driver": _trf((np.full(3, -np.inf), np.full(3, np.inf))),
    "trf-driver-bounded": _trf(BOUNDS),
    "autodiff-fwd": _autodiff("fwd"),
    "autodiff-rev": _autodiff("rev"),
    "sparse": _sparse,
    "result-methods": _result_methods,
    "custom-loss": _custom_loss,
}


@pytest.mark.parametrize("scale", [1.0, 1e20])
@pytest.mark.parametrize("name", CASES)
def test_narrow_outputs_are_computed_in_float64(name, scale):
    narrow = CASES[name](*_callables(jnp.float32, scale))
    wide = CASES[name](*_callables(jnp.float64, scale))
    assert len(narrow) == len(wide)
    for pair in zip(narrow, wide, strict=True):
        got, want = map(np.asarray, pair)
        assert got.dtype == want.dtype
        if got.dtype.kind == "f":
            assert got.dtype == np.float64
            np.testing.assert_allclose(got, want, rtol=1e-9, atol=0)


def _complex_model(x, a):
    return a * x * (1 + 1j)


def _complex_loss(z):
    return jnp.stack([z + 1j, jnp.ones_like(z), jnp.zeros_like(z)])


def _tournament():
    config = GlobalOptimizationConfig(
        n_starts=3, elimination_rounds=1, batches_per_round=1
    )
    selector = TournamentSelector(np.array([[1.0], [2.0], [3.0]]), config)
    return selector.run_tournament(iter([(X, X)] * 5), _complex_model, top_m=1)


@pytest.mark.parametrize(
    "run",
    [
        lambda: LeastSquares().least_squares(
            lambda p: p[0] * jnp.asarray(X) * 1j, np.array([1.0])
        ),
        lambda: LeastSquares().least_squares(
            lambda p: p[0] * jnp.asarray(X),
            np.array([1.0]),
            jac=lambda p: jnp.asarray(X)[:, None] * 1j,
        ),
        lambda: curve_fit(_complex_model, X, X, p0=[1.0]),
        lambda: curve_fit(
            lambda x, a: a * x, X, X, p0=[1.0], jac=lambda x, a: x[:, None] * 1j
        ),
        lambda: curve_fit_large(
            _complex_model, X, X, p0=np.array([1.0]), strategy=specs.Exact()
        ),
        lambda: curve_fit_large(
            _complex_model, X, X, p0=np.array([1.0]), strategy=specs.Hybrid()
        ),
        lambda: curve_fit(lambda x, a: a * x, X, X, p0=[1.0], loss=_complex_loss),
        lambda: curve_fit(
            lambda x, a: a * x,
            X,
            X,
            p0=[1.0],
            loss=_complex_loss,
            bounds=([0.0], [5.0]),
        ),
        _tournament,
    ],
)
def test_complex_outputs_are_refused_with_a_clear_message(run):
    with pytest.raises(ComplexOutputError, match="fits real residuals"):
        run()


def test_a_custom_loss_may_return_a_tuple():
    def loss(z):
        return z, jnp.ones_like(z), jnp.zeros_like(z)

    popt, _ = curve_fit(lambda x, a: a * x, X, 2 * X, p0=[1.0], loss=loss)
    np.testing.assert_allclose(popt, [2.0])


@pytest.mark.parametrize(
    "strategy", [specs.Exact(chunk_size=3), specs.Chunked(chunk_size=3)]
)
def test_a_model_may_return_a_tuple_of_predictions(strategy):
    x = np.arange(1.0, 7.0)

    def model(x, a):
        return tuple(a * x[i] for i in range(x.shape[0]))

    result = curve_fit_large(model, x, 2 * x, p0=np.array([1.0]), strategy=strategy)
    popt = result[0] if isinstance(result, tuple) else result.popt
    np.testing.assert_allclose(popt, [2.0])


@jax.tree_util.register_pytree_node_class
class _Predictors:
    """A container that reports the dtype of only one of its arrays."""

    def __init__(self, x, scale):
        self.x, self.scale = x, scale

    dtype = property(lambda self: self.scale.dtype)

    def tree_flatten(self):
        return (self.x, self.scale), None

    @classmethod
    def tree_unflatten(cls, _, children):
        return cls(*children)


@jax.tree_util.register_pytree_node_class
class _ArrayPredictors(np.ndarray):
    """A registered ``ndarray`` subclass whose arrays are attributes."""

    def __new__(cls, x, scale):
        self = super().__new__(cls, ())
        self.x, self.scale = x, scale
        return self

    tree_flatten = _Predictors.tree_flatten
    tree_unflatten = classmethod(_Predictors.tree_unflatten.__func__)


@pytest.mark.parametrize("container", [_Predictors, _ArrayPredictors])
@pytest.mark.parametrize("widen", [to_float64, model_output])
def test_arrays_inside_a_container_with_a_dtype_are_widened(widen, container):
    tree = container(jnp.ones(3, jnp.float32), jnp.ones(()))
    assert widen(tree).x.dtype == np.float64
