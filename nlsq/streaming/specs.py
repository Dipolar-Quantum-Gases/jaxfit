"""Strategy specifications for large-dataset fitting.

Frozen dataclasses describing how a large fit is run. This module itself imports
no engines; it only declares configuration. (Importing it still runs
``nlsq/streaming/__init__.py``, which loads the engines; ``import nlsq`` alone
loads none of them.)
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any, Literal

from nlsq.core._option_checks import (
    require_usable_tolerances,
    validate_max_nfev,
    validate_tolerance,
)
from nlsq.streaming.validators import (
    coerce_integral_fields,
    validate_non_negative_int,
    validate_positive,
    validate_positive_int,
)

if TYPE_CHECKING:
    from nlsq.streaming.hybrid_config import HybridStreamingConfig

# nlsq.types.MethodLiteral omits "lm"; "hybrid_streaming" and "exact_streaming"
# are selected by strategy type and never reach these specs.
FitMethod = Literal["trf", "lm", "auto", "cmaes", "multi-start"]

# Keys that nlsq.streaming.large_fit assigns after merging ``options`` with the call
# kwargs (and the multistart/method/bounds keywords it passes explicitly); a colliding
# key in ``options`` would be silently overwritten, so it is rejected up front.
_COMMON_RESERVED = frozenset(
    {
        "sigma",
        "bounds",
        "p0",
        "global_search",
        "absolute_sigma",
        "check_finite",
        "multistart",
        "n_starts",
        "sampler",
        "center_on_p0",
        "scale_factor",
        "method",
        "compute_covariance",
    }
)
_IN_MEMORY_RESERVED = _COMMON_RESERVED | {
    "stability",
    "rescale_data",
    "max_jacobian_elements_for_svd",
}
_CHUNKED_RESERVED = _COMMON_RESERVED | {"chunk_size", "show_progress"}


def _freeze_options(obj: Any, reserved: frozenset[str]) -> None:
    """Reject keys of ``obj.options`` that the strategy owns; store a private copy."""
    clash = sorted(set(obj.options) & reserved)
    if clash:
        raise TypeError(
            f"{type(obj).__name__}.options must not contain {clash}: set them on "
            f"{type(obj).__name__} or pass them to curve_fit_large directly."
        )
    object.__setattr__(obj, "options", dict(obj.options))


def _validate_chunk_size(chunk_size: Any) -> None:
    """``chunk_size`` must be ``None`` or an integer >= 1 (bool/NaN/fractional rejected)."""
    if chunk_size is not None:
        validate_positive_int(chunk_size, "chunk_size")


def reject_owned_kwargs(strategy: Any, kwargs: Mapping[str, Any]) -> None:
    """Raise ``TypeError`` if ``kwargs`` set a key that ``strategy`` owns.

    Used by ``fit_with_strategy``, whose caller keywords are merged over (or
    forwarded beside) the strategy's own settings; an owned key would otherwise
    be silently overwritten (or bypass a check). ``Hybrid`` is not covered.

    Parameters
    ----------
    strategy : object
        The strategy spec. Only ``InMemory``, ``Chunked`` and ``Exact`` instances
        are checked; any other object returns without checking.
    kwargs : Mapping[str, Any]
        Caller keyword arguments. Keys in ``strategy.options`` are checked too.

    Raises
    ------
    TypeError
        If a key of ``kwargs`` or of ``strategy.options`` is one the strategy
        owns.
    """
    if isinstance(strategy, InMemory):
        reserved: frozenset[str] = _IN_MEMORY_RESERVED
    elif isinstance(strategy, Chunked):
        reserved = _CHUNKED_RESERVED
    elif isinstance(strategy, Exact):
        reserved = frozenset(f.name for f in fields(strategy))
    else:
        return
    # options is checked again here: the frozen spec exposes its private dict, so it can
    # be mutated after construction
    clash = sorted((set(kwargs) | set(getattr(strategy, "options", ()))) & reserved)
    if clash:
        raise TypeError(
            f"fit_with_strategy keyword(s) {clash} are owned by "
            f"{type(strategy).__name__}: set them on {type(strategy).__name__}."
        )


@dataclass(frozen=True)
class Multistart:
    """Multi-start settings.

    Parameters
    ----------
    n_starts : int
        Number of starting points.
    sampler : {"lhs", "sobol", "halton"}
        Sampling scheme.
    center_on_p0 : bool
        Center the samples on the initial guess.
    scale_factor : float
        Scale of the sampling region.
    enabled : bool
        Whether multi-start is active.
    """

    n_starts: int = 10
    sampler: Literal["lhs", "sobol", "halton"] = "lhs"
    center_on_p0: bool = True
    scale_factor: float = 1.0
    enabled: bool = True

    def __post_init__(self) -> None:
        validate_non_negative_int(self.n_starts, "n_starts")
        coerce_integral_fields(self, ("n_starts",))
        if str(self.sampler).lower() not in ("lhs", "sobol", "halton"):
            raise ValueError(
                f"sampler must be one of ('lhs', 'sobol', 'halton'), got {self.sampler!r}"
            )
        validate_positive(self.scale_factor, "scale_factor")


@dataclass(frozen=True)
class InMemory:
    """Fit with the whole dataset resident in memory.

    Parameters
    ----------
    method : FitMethod or None
        Optimizer method; ``None`` uses the default.
    stability : {"auto", "check", False}
        Numerical stability mode.
    rescale_data : bool
        Reserved: data rescaling is currently disabled in ``curve_fit``; with
        ``stability="auto"`` it only warns when rescaling would have applied.
    max_jacobian_elements_for_svd : int
        Forwarded to ``curve_fit``, where it has no effect: ``curve_fit`` does
        not run the Jacobian guard, and warns about a non-default value.
    multistart : Multistart
        Multi-start settings (disabled by default).
    options : Mapping
        Extra keyword options forwarded to the fit. Keys that this class or
        the fit sets itself (its fields, ``sigma``, ``bounds``, ``p0``,
        ``global_search``, ``absolute_sigma``, ``check_finite`` and the
        multi-start keywords) raise ``TypeError``. Stored as a private copy (so the spec stays picklable and
        deep-copyable).

    Notes
    -----
    Instances are immutable but, because ``options`` is a mapping, not
    hashable.
    """

    method: FitMethod | None = None
    stability: Literal["auto", "check", False] | None = False
    rescale_data: bool = True
    max_jacobian_elements_for_svd: int = 10_000_000
    multistart: Multistart = field(default_factory=lambda: Multistart(enabled=False))
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.stability not in (False, None, "auto", "check"):
            raise ValueError(
                f"stability must be False, 'auto' or 'check', got {self.stability!r}"
            )
        _freeze_options(self, _IN_MEMORY_RESERVED)


@dataclass(frozen=True)
class Chunked:
    """Fit by processing the data in chunks.

    Parameters
    ----------
    chunk_size : int or None
        Points per chunk; ``None`` chooses automatically.
    method : FitMethod or None
        Optimizer method; ``None`` uses the default.
    multistart : Multistart
        Multi-start settings (disabled by default).
    options : Mapping
        Extra keyword options forwarded to the fit. Keys that this class or
        the fit sets itself (its fields, ``sigma``, ``bounds``, ``p0``,
        ``global_search``, ``absolute_sigma``, ``check_finite`` and the
        multi-start keywords) raise ``TypeError``. Stored as a private copy (so the spec stays picklable and
        deep-copyable).

    Notes
    -----
    Instances are immutable but, because ``options`` is a mapping, not
    hashable.
    """

    chunk_size: int | None = None
    method: FitMethod | None = None
    multistart: Multistart = field(default_factory=lambda: Multistart(enabled=False))
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_chunk_size(self.chunk_size)
        coerce_integral_fields(self, ("chunk_size",))
        _freeze_options(self, _CHUNKED_RESERVED)


@dataclass(frozen=True)
class Hybrid:
    """Adaptive hybrid streaming fit.

    Parameters
    ----------
    config : HybridStreamingConfig or None
        Hybrid streaming configuration; ``None`` uses the defaults.
    verbose : int or None
        Verbosity level (0 silent; 1 progress; 2 debug). ``None`` (default) uses
        ``config.verbose`` when a config is given and is silent otherwise. With a
        config, the effective level is ``min(verbose, config.verbose)``; without
        one, ``verbose`` is used as given.
    """

    config: HybridStreamingConfig | None = None
    verbose: int | None = None


@dataclass(frozen=True)
class Exact:
    """Exact chunk-accumulated Levenberg-Marquardt fit.

    Parameters
    ----------
    chunk_size : int or None
        Points per chunk; ``None`` chooses automatically.
    ftol, xtol, gtol : float
        Termination tolerances.
    max_nfev : int or None
        Maximum number of function evaluations.
    n_points : int or None
        Total number of points, when the data source cannot report it.
    """

    chunk_size: int | None = None
    ftol: float = 1e-8
    xtol: float = 1e-8
    gtol: float = 1e-8
    max_nfev: int | None = None
    n_points: int | None = None

    def __post_init__(self) -> None:
        _validate_chunk_size(self.chunk_size)
        coerce_integral_fields(self, ("chunk_size",))
        object.__setattr__(self, "max_nfev", validate_max_nfev(self.max_nfev))
        # the solver's own check, at construction; its sub-epsilon warning is left to fit time
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tols = [
                validate_tolerance(name, getattr(self, name), strict=True)
                for name in ("ftol", "xtol", "gtol")
            ]
        require_usable_tolerances(*tols)


@dataclass(frozen=True)
class Auto:
    """Choose the fit path by dataset size.

    Parameters
    ----------
    size_threshold : int
        Point count at and above which the large path (``exact``, else ``chunked``)
        is used.
    auto_size_detection : bool
        If False, always take the large path: exact, except that engine-only
        options fall back to chunked with a warning and other ineligible input
        raises ``ValueError``.
    in_memory : InMemory
        Strategy used below the threshold.
    chunked : Chunked
        Large-path strategy when ``exact`` is None, or when the input asks for a
        chunked-engine feature (``method``, multistart, or options other than
        ``ftol``, ``xtol``, ``gtol`` and ``max_nfev``): that falls back with a
        ``UserWarning``. Its ``chunk_size`` and tolerance options also reach ``exact``
        for each field ``exact`` leaves at its default value.
    exact : Exact or None
        Large-path strategy (the default): the exact chunk-accumulated LM fit, which
        is full-batch equivalent. Requires 1-D ``xdata`` and a pointwise model
        (``f(x, *p)[i]`` depends only on ``x[i]`` and ``p``); otherwise
        ``curve_fit_large`` raises ``ValueError`` naming ``strategy=Chunked()``.
        None gives the chunked GLS fit, an approximation for nonlinear models.
    """

    size_threshold: int = 1_000_000
    auto_size_detection: bool = True
    in_memory: InMemory = field(default_factory=InMemory)
    chunked: Chunked = field(default_factory=Chunked)
    exact: Exact | None = field(default_factory=Exact)

    def __post_init__(self) -> None:
        validate_non_negative_int(self.size_threshold, "size_threshold")
        coerce_integral_fields(self, ("size_threshold",))
        if self.exact is not None and not isinstance(self.exact, Exact):
            raise TypeError(f"Auto.exact must be Exact or None, got {self.exact!r}")

    def resolve(self, n_points: int) -> InMemory | Chunked | Exact:
        """Return the concrete strategy for ``n_points`` data points (count only).

        Parameters
        ----------
        n_points : int
            Number of data points.

        Returns
        -------
        InMemory or Chunked or Exact
            ``in_memory`` if ``auto_size_detection`` is True and ``n_points`` is
            below ``size_threshold``; otherwise ``exact`` if it is not None, else
            ``chunked``.
        """
        if self.auto_size_detection and n_points < self.size_threshold:
            return self.in_memory
        return self.exact if self.exact is not None else self.chunked


LargeStrategy = Auto | InMemory | Chunked | Hybrid | Exact
