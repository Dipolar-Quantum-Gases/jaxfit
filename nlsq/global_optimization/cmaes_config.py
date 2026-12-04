"""CMA-ES configuration for global optimization.

This module provides configuration dataclasses and utilities for CMA-ES
optimization using the evosax library.
"""

from __future__ import annotations

import logging
import math
import warnings
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from nlsq.core._option_checks import _unwrap_scalar, is_integral

__all__ = [
    "CMAES_PRESETS",
    "CMAESConfig",
    "auto_configure_cmaes_memory",
    "estimate_cmaes_memory_gb",
    "get_evosax_import_error",
    "is_evosax_available",
]

logger = logging.getLogger(__name__)


def _require_integral(name: str, value: object) -> None:
    """Reject bool, NaN/inf and fractional values; accept ints and ``100.0``."""
    if not is_integral(value):
        raise ValueError(f"{name} must be an integer, got {_unwrap_scalar(value)!r}")


# Global cache for evosax availability check
_EVOSAX_AVAILABLE: bool | None = None
_EVOSAX_IMPORT_ERROR: str | None = None


def is_evosax_available() -> bool:
    """Check if evosax is available for import.

    Uses lazy import pattern to avoid import overhead until needed.
    Caches the result for subsequent calls.

    Returns
    -------
    bool
        True if evosax can be imported successfully, False otherwise.
    """
    global _EVOSAX_AVAILABLE, _EVOSAX_IMPORT_ERROR  # noqa: PLW0603

    if _EVOSAX_AVAILABLE is None:
        try:
            # Import to verify package is available and functional
            # We need to test actual imports, not just find_spec, because
            # evosax may be installed but have missing dependencies
            import evosax.algorithms  # type: ignore[import-not-found,import-untyped]
            import evosax.core.restart  # type: ignore[import-not-found,import-untyped]

            _EVOSAX_AVAILABLE = True
            _EVOSAX_IMPORT_ERROR = None
        except ImportError as e:
            _EVOSAX_AVAILABLE = False
            _EVOSAX_IMPORT_ERROR = str(e)
            logger.info(
                "evosax not available - CMA-ES will fall back to multi-start. "
                "Install with: pip install evosax",
            )

    return _EVOSAX_AVAILABLE


def get_evosax_import_error() -> str | None:
    """Get the import error message if evosax is not available.

    Returns
    -------
    str | None
        The import error message, or None if evosax is available.
    """
    is_evosax_available()  # Ensure availability check has been performed
    return _EVOSAX_IMPORT_ERROR


@dataclass(slots=True)
class CMAESConfig:
    """Configuration for CMA-ES global optimization.

    Attributes
    ----------
    popsize : int | None
        Population size. If None, uses CMA-ES default: int(4 + 3 * log(n)).
    max_generations : int
        Maximum number of generations before stopping. Default: 100.
    sigma : float
        Initial step size (standard deviation). Default: 0.5.
    tol_fun : float
        BIPOP stagnation tolerance: a run restarts after 5 consecutive
        generations whose fitness spread (max - min) is below ``tol_fun``
        times the generation's best finite fitness (relative, so it is
        data-scale invariant). Not used when
        ``restart_strategy='none'``. Default: 1e-8.
    tol_x : float
        Parameter tolerance for convergence. Default: 1e-8.
    restart_strategy : Literal['none', 'bipop']
        Restart strategy. Default: 'bipop'.
    max_restarts : int
        Maximum restart attempts for BIPOP. Default: 9.
    max_total_evaluations : int | None
        Optional budget of fitness evaluations (``popsize`` per generation)
        for the whole search (all BIPOP runs, or the single run). It is checked after each
        generation, so it can be exceeded by less than one generation. When it
        stops the search before the best run converged, an ``OptimizeWarning``
        is emitted and the diagnostics' ``convergence_reason`` is
        ``'max_evaluations'``; if the best run had converged the search ends
        silently with that run's reason. ``budget_exhausted`` in the diagnostics
        is ``True`` either way. Default: None (unlimited). Without a
        budget the large population doubles on every large restart (up to
        32x), so a full 9-restart schedule costs roughly 5x more evaluations
        than a fixed 2x large population.
    population_batch_size : int | None
        Batch size for population evaluation. If None, evaluates all candidates
        in parallel. Set to smaller values (e.g., 4) to reduce memory usage.
    data_chunk_size : int | None
        Chunk size for data streaming. If None, processes full dataset at once.
        Set to smaller values (e.g., 50000) for datasets >10M points to avoid OOM.
        Must be >= 1024 for numerical stability. The model must be per-sample
        (prediction ``i`` depends only on ``x[i]``): a batch statistic such as
        ``mean(x)`` would change the objective. A best-effort probe at several
        in-bounds parameter points raises ``ValueError`` for visible batch
        dependence; it cannot certify a model (dependence that vanishes at the probe
        points or appears only in unprobed chunks goes undetected).
    refine_with_nlsq : bool
        Whether to refine best solution with NLSQ TRF. Default: True.
    seed : int | None
        Random seed for reproducibility. If None, uses random seed.
    checkpoint_dir : str | None
        Directory to save checkpoints. If set, requires seed, model_id, run_id,
        and restart_strategy='none'. Default: None.
    checkpoint_interval : int
        Number of generations between checkpoints. Default: 10.
    run_id : str | None
        Stable string identifying this run (required for checkpointing).
        Default: None.
    model_id : str | None
        Stable string identifying the model function (required for checkpointing).
        Default: None.

    Examples
    --------
    >>> config = CMAESConfig(popsize=32, max_generations=200)
    >>> config = CMAESConfig.from_preset('cmaes-global')

    Memory-efficient configuration for large datasets:

    >>> config = CMAESConfig(
    ...     population_batch_size=4,  # Evaluate 4 candidates at a time
    ...     data_chunk_size=50000,    # Process 50K points per chunk
    ... )
    """

    # Population and generations
    popsize: int | None = None  # None = auto: int(4 + 3 * log(n))
    max_generations: int = 100

    # Step size and tolerances
    sigma: float = 0.5
    tol_fun: float = 1e-8
    tol_x: float = 1e-8

    # Restart strategy (BIPOP enabled by default per spec)
    restart_strategy: Literal["none", "bipop"] = "bipop"
    max_restarts: int = 9
    max_total_evaluations: int | None = None

    # Memory management
    population_batch_size: int | None = None
    data_chunk_size: int | None = None

    # NLSQ refinement
    refine_with_nlsq: bool = True

    # Reproducibility
    seed: int | None = None

    # Checkpoint/resume (CMA-ES with restart_strategy="none" only -- see
    # docs/superpowers/plans/2026-08-27-cmaes-checkpoint-resume-spec.md)
    checkpoint_dir: str | None = None
    checkpoint_interval: int = 10
    run_id: str | None = None
    model_id: str | None = None

    def __post_init__(self) -> None:
        """Validate configuration after initialization."""
        self._validate()

    def _validate_integral_fields(self) -> None:
        """Reject bool/NaN/inf/fractional counts and seed; store ``100.0`` as ``100``.

        Runs before the range checks: such values would otherwise pass the
        comparisons and crash later inside evosax/JAX/SeedSequence.
        """
        # local: nlsq.streaming imports this package back at module load
        from nlsq.streaming.validators import coerce_integral_fields

        names = (
            "popsize",
            "max_generations",
            "max_restarts",
            "max_total_evaluations",
            "population_batch_size",
            "data_chunk_size",
            "checkpoint_interval",
            "seed",
        )
        for name in names:
            value = getattr(self, name)
            if value is not None:
                _require_integral(name, value)
        coerce_integral_fields(self, names)

    def _validate(self) -> None:
        """Validate configuration parameters.

        Raises
        ------
        ValueError
            If any parameter is invalid.
        """
        self._validate_integral_fields()

        # NumPy SeedSequence (BIPOP) rejects negatives; JAX PRNG keys overflow int64.
        if self.seed is not None and not 0 <= self.seed < 2**63:
            raise ValueError(f"seed must be in [0, 2**63), got {self.seed}")

        # NaN passes every `<= 0` comparison, so require finiteness explicitly.
        for name in ("sigma", "tol_fun", "tol_x"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite, got {getattr(self, name)}")

        if self.popsize is not None and self.popsize < 4:
            raise ValueError(f"popsize must be >= 4, got {self.popsize}")

        if self.max_generations < 1:
            raise ValueError(
                f"max_generations must be >= 1, got {self.max_generations}",
            )

        if self.sigma <= 0:
            raise ValueError(f"sigma must be > 0, got {self.sigma}")

        if self.tol_fun <= 0:
            raise ValueError(f"tol_fun must be > 0, got {self.tol_fun}")

        if self.tol_x <= 0:
            raise ValueError(f"tol_x must be > 0, got {self.tol_x}")

        if self.max_restarts < 0:
            raise ValueError(f"max_restarts must be >= 0, got {self.max_restarts}")

        if self.max_total_evaluations is not None and self.max_total_evaluations < 1:
            raise ValueError(
                f"max_total_evaluations must be >= 1, got {self.max_total_evaluations}"
            )

        if self.checkpoint_interval < 1:
            raise ValueError(
                f"checkpoint_interval must be >= 1, got {self.checkpoint_interval}",
            )

        if self.restart_strategy not in ("none", "bipop"):
            raise ValueError(
                f"restart_strategy must be 'none' or 'bipop', "
                f"got '{self.restart_strategy}'",
            )

        self._validate_checkpoint()

        if self.population_batch_size is not None and self.population_batch_size < 1:
            raise ValueError(
                f"population_batch_size must be >= 1, got {self.population_batch_size}",
            )

        if self.data_chunk_size is not None and self.data_chunk_size < 1024:
            raise ValueError(
                f"data_chunk_size must be >= 1024 for numerical stability, "
                f"got {self.data_chunk_size}",
            )

    def _validate_checkpoint(self) -> None:
        """Validate checkpoint configuration parameters.

        Raises
        ------
        ValueError
            If checkpoint_dir is set but required fields are missing.
        NotImplementedError
            If checkpoint_dir is used with bipop restart strategy.
        """
        if self.checkpoint_dir is not None:
            if self.seed is None:
                raise ValueError(
                    "checkpoint_dir requires a fixed seed for reproducible "
                    "resume; set seed=<int>.",
                )
            if self.model_id is None:
                raise ValueError(
                    "checkpoint_dir requires model_id (a stable string "
                    "identifying the model function) -- the closure cannot "
                    "be safely fingerprinted automatically.",
                )
            if self.run_id is None:
                raise ValueError(
                    "checkpoint_dir requires run_id (a stable string identifying "
                    "this run) -- an unset run_id would silently collide with "
                    "unrelated runs sharing the same checkpoint_dir.",
                )
            if self.restart_strategy == "bipop":
                raise NotImplementedError(
                    "Checkpoint/resume is not implemented for "
                    "restart_strategy='bipop' yet. Set restart_strategy="
                    "'none' to use checkpointing.",
                )

    @classmethod
    def from_preset(cls, preset_name: str) -> CMAESConfig:
        """Create a CMAESConfig from a named preset.

        Parameters
        ----------
        preset_name : str
            Name of the preset. One of 'cmaes-fast', 'cmaes', 'cmaes-global'.

        Returns
        -------
        CMAESConfig
            Configuration for the specified preset.

        Raises
        ------
        ValueError
            If preset_name is not recognized.

        Examples
        --------
        >>> config = CMAESConfig.from_preset('cmaes-fast')
        >>> config.max_generations
        50
        """
        if preset_name not in CMAES_PRESETS:
            available = ", ".join(sorted(CMAES_PRESETS.keys()))
            raise ValueError(
                f"Unknown preset '{preset_name}'. Available presets: {available}",
            )

        preset_config = CMAES_PRESETS[preset_name]
        return cls(**preset_config)


# CMA-ES presets - source of truth for CMA-ES preset configurations
CMAES_PRESETS: dict[str, dict] = {
    "cmaes-fast": {
        "popsize": None,  # auto
        "max_generations": 50,
        "restart_strategy": "none",
        "max_restarts": 0,
    },
    "cmaes": {
        "popsize": None,  # auto
        "max_generations": 100,
        "restart_strategy": "bipop",
        "max_restarts": 9,
    },
    "cmaes-global": {
        "popsize": None,  # Will be doubled in optimizer (2x auto)
        "max_generations": 200,
        "restart_strategy": "bipop",
        "max_restarts": 9,
    },
}


def estimate_cmaes_memory_gb(
    n_data: int,
    popsize: int,
    population_batch_size: int | None = None,
    data_chunk_size: int | None = None,
) -> float:
    """Estimate peak GPU memory usage for CMA-ES in GB.

    Parameters
    ----------
    n_data : int
        Number of data points.
    popsize : int
        Population size.
    population_batch_size : int | None, optional
        Batch size for population evaluation. If None, uses full popsize.
    data_chunk_size : int | None, optional
        Chunk size for data streaming. If None, uses full dataset.

    Returns
    -------
    float
        Estimated peak memory usage in GB.

    Examples
    --------
    >>> estimate_cmaes_memory_gb(10_000_000, popsize=16)
    3.725290298461914

    >>> estimate_cmaes_memory_gb(10_000_000, popsize=16, population_batch_size=4)
    1.043081283569336

    >>> estimate_cmaes_memory_gb(10_000_000, popsize=16, data_chunk_size=50000)
    0.16689300537109375
    """
    eff_pop = population_batch_size if population_batch_size is not None else popsize
    eff_data = data_chunk_size if data_chunk_size is not None else n_data

    # Memory per candidate during fitness evaluation:
    # - predictions array: eff_data * 8 bytes (float64)
    # - residuals array: eff_data * 8 bytes (float64)
    # - intermediate computations: ~eff_data * 8 bytes
    bytes_per_candidate = eff_data * 8 * 3  # 3 arrays
    peak_bytes = eff_pop * bytes_per_candidate

    # The full xdata + ydata stay resident even when the fitness is chunked
    # (the chunked fitness builds reshaped/padded copies of the whole dataset).
    peak_bytes += n_data * 8 * 2

    return peak_bytes / (1024**3)


def cmaes_resident_bytes(xdata: Any, ydata: Any, sigma: Any = None) -> tuple[int, int]:
    """Split the fit's resident float64 arrays into ``(data_bytes, fixed_bytes)``.

    ``data_bytes`` covers xdata, ydata and a non-2-D sigma: per-point arrays that
    data chunking pads and copies. A 2-D sigma is a covariance matrix that CMA-ES
    whitens with its Cholesky factor, applied whole; the matrix and the factor
    (``2 * 8 * N**2`` bytes) are ``fixed_bytes``, which chunking cannot shrink.

    Parameters
    ----------
    xdata : array_like
        Independent variable data.
    ydata : array_like
        Dependent variable data.
    sigma : array_like or None, optional
        Uncertainties. A 2-D array is counted in ``fixed_bytes``; any other
        shape is counted in ``data_bytes``. Default is None.

    Returns
    -------
    data_bytes : int
        ``8 *`` the total number of elements of ``xdata``, ``ydata`` and a
        non-2-D ``sigma``.
    fixed_bytes : int
        ``2 * 8 *`` the number of elements of a 2-D ``sigma``; 0 otherwise.
    """
    fixed = 0
    arrays = [xdata, ydata]
    if sigma is not None:
        if np.ndim(sigma) == 2:
            fixed = 2 * 8 * int(np.size(sigma))
        else:
            arrays.append(sigma)
    return 8 * sum(int(np.size(a)) for a in arrays if a is not None), fixed


def auto_configure_cmaes_memory(
    n_data: int,
    popsize: int,
    available_memory_gb: float = 8.0,
    safety_factor: float = 0.7,
    data_bytes: int | None = None,
    fixed_bytes: int = 0,
) -> tuple[int | None, int | None]:
    """Auto-configure batch sizes to fit in available memory.

    The resident data arrays (``data_bytes``) are subtracted from the budget first,
    so a returned configuration whose ``estimate_cmaes_memory_gb`` is non-chunked
    never exceeds ``available_memory_gb * safety_factor``. When data chunking is
    chosen the arrays are counted twice (the padded chunk copy). ``fixed_bytes``
    (a dense 2-D sigma and its Cholesky factor, see :func:`cmaes_resident_bytes`)
    is subtracted once in both cases: chunking cannot shrink it.

    Parameters
    ----------
    n_data : int
        Number of data points.
    popsize : int
        Population size.
    available_memory_gb : float, optional
        Available GPU/CPU memory in GB. Default: 8.0.
    safety_factor : float, optional
        Safety factor for memory allocation (0-1). Default: 0.7.
    data_bytes : int | None, optional
        Bytes held by xdata + ydata (+ sigma) in float64. Default: ``n_data * 16``
        (xdata and ydata, as ``estimate_cmaes_memory_gb`` counts them).
    fixed_bytes : int, optional
        Resident bytes that data chunking neither pads nor shrinks. Default: 0.

    Returns
    -------
    tuple[int | None, int | None]
        (population_batch_size, data_chunk_size) configuration.
        None means no batching/chunking needed for that dimension.
        If even the smallest configuration ``(1, 1024)`` exceeds the budget
        a ``UserWarning`` is emitted and that configuration is returned.

    Examples
    --------
    >>> auto_configure_cmaes_memory(1_000_000, popsize=16, available_memory_gb=8.0)
    (None, None)  # No batching needed

    >>> auto_configure_cmaes_memory(100_000_000, popsize=16, available_memory_gb=8.0)
    (1, None)  # 1.5 GiB of data leaves room for one full-length candidate only
    """
    target_memory_bytes = available_memory_gb * safety_factor * (1024**3)
    bytes_per_point_per_candidate = 8 * 3  # float64, 3 arrays
    if data_bytes is None:
        data_bytes = n_data * 16

    # Try full data, full population first, then population batching (halving)
    unchunked_budget = target_memory_bytes - data_bytes - fixed_bytes
    if n_data * popsize * bytes_per_point_per_candidate <= unchunked_budget:
        return None, None  # No batching needed
    for pop_batch in [popsize // 2, popsize // 4, popsize // 8, 1]:
        if pop_batch < 1:
            continue
        if n_data * pop_batch * bytes_per_point_per_candidate <= unchunked_budget:
            return pop_batch, None

    # Need data chunking: pop_batch=1, the padded chunk copy doubles the resident data
    chunk_budget = target_memory_bytes - 2 * data_bytes - fixed_bytes
    max_chunk = int(chunk_budget / bytes_per_point_per_candidate)

    # Use power-of-2 bucket sizes for JIT cache efficiency
    # These match CHUNK_BUCKETS from nlsq/streaming/large_dataset.py
    chunk_buckets = (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072)

    # Find largest bucket that fits
    data_chunk = 1024  # Minimum
    for bucket in chunk_buckets:
        if bucket <= max_chunk:
            data_chunk = bucket

    if max_chunk < data_chunk:
        warnings.warn(
            f"CMA-ES data ({data_bytes / 1024**3:.2f} GB, doubled when chunked, plus "
            f"{fixed_bytes / 1024**3:.2f} GB of covariance sigma) exceeds "
            f"the {target_memory_bytes / 1024**3:.2f} GB memory budget; using the "
            f"smallest configuration (population_batch_size=1, data_chunk_size="
            f"{data_chunk}) which may still run out of memory",
            UserWarning,
            stacklevel=2,
        )
    return 1, data_chunk
