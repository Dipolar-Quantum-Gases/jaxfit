"""Large Dataset Fitting Module for NLSQ.

This module provides utilities for efficiently fitting curve parameters to very large datasets
(>10M points) with intelligent memory management, automatic chunking, and progress reporting.
"""

# mypy: disable-error-code="assignment,arg-type,var-annotated,misc,attr-defined,index"
# Note: mypy errors are mostly assignment/index issues from dict-based result
# accumulation in chunked fitting. These require deeper refactoring.

from __future__ import annotations

import gc
import logging
import threading
import time
import warnings
from collections import defaultdict
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from logging import Logger
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import jax
import numpy as np
import psutil

# Initialize JAX configuration through central config
from nlsq.caching._closure_serial import closure_serial
from nlsq.config import (
    JAXConfig,
    model_output,
    read_host,
    read_host_options,
    require_x64,
    to_float64,
)
from nlsq.core._option_checks import check_sigma_values
from nlsq.core.covariance import _NLSQ_DIR

_jax_config = JAXConfig()

import jax.numpy as jnp

from nlsq.result import OptimizeResult, OptimizeWarning
from nlsq.streaming.normal_equations import as_real_p0
from nlsq.streaming.strategy import build_large_strategy
from nlsq.utils.logging import get_logger

# Type-only imports to avoid circular dependencies
if TYPE_CHECKING:
    from nlsq.core.minpack import CurveFit

# Default fallback memory in GB when detection fails (per requirements)
_DEFAULT_FALLBACK_MEMORY_GB = 16.0

# Power-of-2 bucket sizes for static array shapes during chunked processing
# This eliminates JIT recompilation overhead by ensuring all chunks pad to
# a fixed set of sizes, enabling efficient compilation cache reuse.
# See research.md for rationale on power-of-2 buckets.
CHUNK_BUCKETS: tuple[int, ...] = (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072)


# Module-level device cache for performance (FR-004)
# Use functools.cache for clean caching without global statement
@cache
def get_cached_devices() -> list:
    """Get cached JAX devices, computing once on first call.

    Returns
    -------
    list
        The result of ``jax.devices()`` from the first call.
    """
    return jax.devices()


def get_bucket_size(chunk_size: int) -> int:
    """Get the smallest bucket size that can contain the given chunk.

    Parameters
    ----------
    chunk_size : int
        Actual chunk size in data points.

    Returns
    -------
    int
        Bucket size from CHUNK_BUCKETS that is >= chunk_size.
        If chunk_size exceeds max bucket, returns chunk_size unchanged.

    Examples
    --------
    >>> get_bucket_size(1000)
    1024
    >>> get_bucket_size(5000)
    8192
    >>> get_bucket_size(200000)
    200000
    """
    for bucket in CHUNK_BUCKETS:
        if bucket >= chunk_size:
            return bucket
    # Chunk exceeds largest bucket - return unchanged (will cause recompilation
    # but only for very large chunks which are less common)
    return chunk_size


class _ChunkFit(NamedTuple):
    """One usable chunk fit kept for the pooled residual variance."""

    theta: np.ndarray
    precision: np.ndarray  # C_k^-1, unscaled
    ssr: float
    grad: np.ndarray | None = None  # J_k^T r_k of the cost 0.5*SSR at theta


@dataclass(slots=True)
class ChunkBuffer:
    """Pre-allocated static-shaped buffer for chunked data processing.

    Eliminates JIT recompilation by padding data to power-of-2 bucket sizes.
    The mask field allows filtering out padded elements when computing results.

    Attributes
    ----------
    data : np.ndarray
        Padded data array with shape (bucket_size,) or (bucket_size, features).
    valid_length : int
        Actual number of valid samples (before padding).
    bucket_size : int
        Static buffer size from CHUNK_BUCKETS.
    mask : np.ndarray
        Boolean mask where True indicates valid elements.

    Examples
    --------
    >>> import numpy as np
    >>> chunk = np.array([1.0, 2.0, 3.0])
    >>> buffer = ChunkBuffer.from_array(chunk)
    >>> buffer.bucket_size
    1024
    >>> buffer.valid_length
    3
    >>> np.sum(buffer.mask)
    3
    """

    data: np.ndarray
    valid_length: int
    bucket_size: int
    mask: np.ndarray

    @classmethod
    def from_array(cls, arr: np.ndarray, pad_value: float = 0.0) -> ChunkBuffer:
        """Create a ChunkBuffer from an array, padding to the appropriate bucket size.

        Parameters
        ----------
        arr : np.ndarray
            Input array to pad.
        pad_value : float, optional
            Value to use for padding (default: 0.0).

        Returns
        -------
        ChunkBuffer
            Buffer with data padded to bucket size.
        """
        valid_length = len(arr)
        bucket_size = get_bucket_size(valid_length)

        # Create mask for valid elements
        mask = np.zeros(bucket_size, dtype=bool)
        mask[:valid_length] = True

        # Pad data to bucket size
        if valid_length == bucket_size:
            padded_data = arr
        elif arr.ndim == 1:
            padded_data = np.full(bucket_size, pad_value, dtype=arr.dtype)
            padded_data[:valid_length] = arr
        else:
            # Multi-dimensional: pad along first axis
            pad_shape = (bucket_size - valid_length, *arr.shape[1:])
            padding = np.full(pad_shape, pad_value, dtype=arr.dtype)
            padded_data = np.concatenate([arr, padding], axis=0)

        return cls(
            data=padded_data,
            valid_length=valid_length,
            bucket_size=bucket_size,
            mask=mask,
        )

    def get_valid_data(self) -> np.ndarray:
        """Return only the valid (non-padded) portion of the data.

        Returns
        -------
        np.ndarray
            ``data[:valid_length]``.
        """
        return self.data[: self.valid_length]


def _scipy_x(x):
    """Return multi-dimensional x in scipy's (k, M) layout.

    LargeDatasetFitter works points-first, (M, k), internally so that sizing,
    shuffling and chunking run along the points axis; every call into the
    model or the per-chunk ``curve_fit`` converts back. No-op for 1-D x.
    """
    return x.T if getattr(x, "ndim", 1) > 1 else x


class ChunkBufferPool:
    """Pre-allocated buffer pool for streaming chunk operations (FR-006).

    Reduces memory allocation overhead by reusing buffers across chunks.
    This is particularly beneficial for large dataset processing where
    many chunks of similar size are processed sequentially.

    Parameters
    ----------
    chunk_size : int
        Size of each chunk buffer
    dtype : np.dtype
        Data type for buffers (default: np.float64)

    Examples
    --------
    >>> pool = ChunkBufferPool(chunk_size=10000)
    >>> x_buf, y_buf = pool.get_buffers(5000)
    >>> x_buf.shape
    (5000,)
    >>> # Buffers can be reused without reallocation
    >>> x_buf2, y_buf2 = pool.get_buffers(8000)
    >>> x_buf2.shape
    (8000,)
    """

    def __init__(
        self,
        chunk_size: int,
        dtype: np.dtype = np.float64,
        x_feature_shape: tuple[int, ...] = (),
    ) -> None:
        """Initialize buffer pool with pre-allocated arrays.

        Parameters
        ----------
        chunk_size : int
            Size of each chunk buffer
        dtype : np.dtype
            Data type for buffers
        x_feature_shape : tuple[int, ...], optional
            Trailing dimensions of xdata beyond the point axis (e.g. `(k,)`
            for `k` independent variables per point, shape `(N, k)`).
            Empty for plain 1D xdata. The x buffer is allocated with shape
            `(chunk_size, *x_feature_shape)` so it matches xdata's per-point
            shape; without this, copying a multi-feature chunk into a 1D
            buffer raises a broadcast error.
        """
        self._x_buffer = np.empty((chunk_size, *x_feature_shape), dtype=dtype)
        self._y_buffer = np.empty(chunk_size, dtype=dtype)
        self._chunk_size = chunk_size
        self._dtype = dtype
        self._x_feature_shape = x_feature_shape

    def get_buffers(self, size: int) -> tuple[np.ndarray, np.ndarray]:
        """Get buffer views of the specified size.

        Parameters
        ----------
        size : int
            Actual size needed (must be <= chunk_size)

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Views into the pre-allocated x and y buffers
        """
        if size > self._chunk_size:
            # Fallback: allocate new if larger than pool
            return (
                np.empty((size, *self._x_feature_shape), dtype=self._dtype),
                np.empty(size, dtype=self._dtype),
            )
        return self._x_buffer[:size], self._y_buffer[:size]

    @property
    def chunk_size(self) -> int:
        """Return the pool's chunk size.

        Returns
        -------
        int
            Number of points per pre-allocated buffer.
        """
        return self._chunk_size

    @property
    def dtype(self) -> np.dtype:
        """Return the pool's data type.

        Returns
        -------
        np.dtype
            Data type of the buffers.
        """
        return self._dtype

    @property
    def x_feature_shape(self) -> tuple[int, ...]:
        """Return the pool's xdata trailing feature shape.

        Returns
        -------
        tuple[int, ...]
            Trailing dimensions of the x buffer beyond the point axis.
        """
        return self._x_feature_shape


# One conditioning limit for both the per-chunk precision (correlation-scaled)
# and the accumulated information (Jacobi-scaled); the GLS covariance is not
# trusted beyond it (NumericalStabilityGuard's 1e12).
_MAX_SCALED_COND = 1e12


class _ChunkNotConverged(RuntimeError):
    """A chunk's inner fit returned ``success=False`` (counts as a failed chunk)."""


class _DefaultMinChunk(int):
    """Marks the untouched ``min_chunk_size`` default (an explicit 1000 is a plain int)."""


@dataclass(slots=True)
class LDMemoryConfig:  # Renamed to avoid conflict with config.py
    """Configuration for memory management in large dataset fitting.

    Attributes
    ----------
    memory_limit_gb : float
        Maximum memory to use in GB (default: 8.0)
    safety_factor : float
        Safety factor for memory calculations, in (0, 1] (default: 0.8)
    min_chunk_size : int
        Minimum chunk size in data points (default: 1000)
    max_chunk_size : int
        Maximum chunk size in data points (default: 1000000)
    use_streaming : bool
        Reserved (default: True): ``LargeDatasetFitter`` always uses its single-chunk
        or precision-weighted chunked route and never selects hybrid streaming from
        this flag. Pass ``strategy=Hybrid()`` to ``curve_fit_large`` for streaming.
    streaming_batch_size : int
        Not used by ``LargeDatasetFitter``; the CMA-ES route of ``nlsq.fit`` reads
        it as its data chunk size (default: 50000)
    streaming_max_epochs : int
        Reserved: validated, but nothing reads it (default: 10)
    min_success_rate : float
        Minimum success rate for chunked fitting (default: 0.5)
        If success rate falls below this threshold, fitting is considered failed
    save_diagnostics : bool
        Whether to compute and save detailed diagnostic statistics (default: False)
        When False, skips statistical computations for successful chunks
    gc_chunk_interval : int
        Chunks between memory checks (default: 10, FR-007)
        Sets how often resident memory is sampled during chunked processing;
        ``gc.collect()`` runs only when RSS has grown by more than 10% of
        ``memory_limit_gb`` since the last collection.
    """

    memory_limit_gb: float = 8.0
    safety_factor: float = 0.8
    min_chunk_size: int = _DefaultMinChunk(1000)
    max_chunk_size: int = 1_000_000
    use_streaming: bool = True
    streaming_batch_size: int = 50000
    streaming_max_epochs: int = 10
    min_success_rate: float = 0.5
    save_diagnostics: bool = False
    gc_chunk_interval: int = 10

    def __post_init__(self) -> None:
        """Validate configuration after initialization."""
        # Local import: nlsq.streaming.validators has no heavy deps, but keeps
        # this module's import graph unchanged.
        from nlsq.streaming.validators import (
            coerce_integral_fields,
            validate_positive,
            validate_positive_int,
            validate_range,
        )

        validate_positive(self.memory_limit_gb, "memory_limit_gb")
        validate_positive(self.safety_factor, "safety_factor")
        validate_range(self.safety_factor, 0.0, 1.0, "safety_factor")
        validate_positive_int(self.min_chunk_size, "min_chunk_size")
        validate_positive_int(self.max_chunk_size, "max_chunk_size")
        validate_positive_int(self.streaming_batch_size, "streaming_batch_size")
        validate_positive_int(self.streaming_max_epochs, "streaming_max_epochs")
        validate_positive_int(self.gc_chunk_interval, "gc_chunk_interval")
        validate_range(self.min_success_rate, 0.0, 1.0, "min_success_rate")
        untouched_min = isinstance(self.min_chunk_size, _DefaultMinChunk)
        if untouched_min:
            # untouched default: follow a lowered max_chunk_size instead of
            # raising on a value the user never set (an explicit 1000 raises)
            self.min_chunk_size = _DefaultMinChunk(
                min(self.min_chunk_size, self.max_chunk_size)
            )
        if self.min_chunk_size > self.max_chunk_size:
            raise ValueError(
                f"min_chunk_size ({self.min_chunk_size}) must not exceed "
                f"max_chunk_size ({self.max_chunk_size})"
            )
        coerce_integral_fields(
            self,
            (
                "min_chunk_size",
                "max_chunk_size",
                "streaming_batch_size",
                "streaming_max_epochs",
                "gc_chunk_interval",
            ),
        )
        if untouched_min:
            # coerce_integral_fields stores a plain int; keep the provenance so
            # dataclasses.replace()/copy/pickle still see the untouched default
            self.min_chunk_size = _DefaultMinChunk(self.min_chunk_size)


@dataclass(slots=True)
class DatasetStats:
    """Statistics and information about a dataset.

    Attributes
    ----------
    n_points : int
        Total number of data points
    n_params : int
        Number of parameters to fit
    memory_per_point_bytes : float
        Estimated memory usage per data point in bytes
    total_memory_estimate_gb : float
        Estimated total memory requirement in GB
    recommended_chunk_size : int
        Recommended chunk size for processing
    n_chunks : int
        Number of chunks needed
    """

    n_points: int
    n_params: int
    memory_per_point_bytes: float
    total_memory_estimate_gb: float
    recommended_chunk_size: int
    n_chunks: int


class GPUMemoryEstimator:
    """Utilities for estimating GPU memory availability.

    This class provides GPU memory detection via JAX's device API,
    handling multiple GPUs and graceful fallback for CPU-only environments.

    Examples
    --------
    >>> from nlsq.streaming.large_dataset import GPUMemoryEstimator
    >>> estimator = GPUMemoryEstimator()
    >>> available_gb = estimator.get_available_gpu_memory_gb()
    >>> print(f"Available GPU memory: {available_gb:.2f} GB")
    """

    def __init__(self) -> None:
        """Initialize GPUMemoryEstimator."""
        self._logger = get_logger(__name__)

    def get_available_gpu_memory_gb(self) -> float:
        """Get available GPU memory in GB.

        Queries GPU memory via `jax.devices()[i].memory_stats()` and returns the
        smallest per-device free memory. Returns 0 for CPU-only environments.

        Returns
        -------
        float
            Available GPU memory in GB, or 0.0 if no GPU or detection fails.

        Notes
        -----
        - Re-evaluates on each call (no caching) per requirements.
        - Multiple GPUs: the minimum free memory of one device, because a fit (and
          each multi-start worker) keeps its working arrays on a single device;
          summing would size chunks that overflow it.
        - Returns 0.0 gracefully for CPU-only environments or when detection fails.
        """
        per_device_bytes: list[float] = []

        try:
            devices = get_cached_devices()

            for device in devices:
                # Skip CPU devices
                platform = getattr(device, "platform", "cpu")
                if platform == "cpu":
                    continue

                try:
                    # Query memory stats from GPU device
                    memory_stats = device.memory_stats()

                    if memory_stats is not None:
                        # Calculate available memory: limit - in_use
                        bytes_limit = memory_stats.get("bytes_limit", 0)
                        bytes_in_use = memory_stats.get("bytes_in_use", 0)
                        available = bytes_limit - bytes_in_use

                        if available > 0:
                            per_device_bytes.append(available)
                            self._logger.debug(
                                f"GPU device {device}: "
                                f"{available / (1024**3):.2f} GB available "
                                f"({bytes_in_use / (1024**3):.2f} GB in use)",
                            )
                except Exception as e:
                    # Individual device query failed - continue with others
                    self._logger.debug(
                        f"GPU memory query failed for device {device}: {e}",
                    )
                    continue

        except Exception as e:
            # Complete device enumeration failed
            self._logger.debug(f"GPU device enumeration failed: {e}")
            return 0.0

        return min(per_device_bytes, default=0.0) / (1024**3)

    def get_total_gpu_memory_gb(self) -> float:
        """Get total GPU memory capacity in GB.

        Returns
        -------
        float
            Total GPU memory capacity in GB, or 0.0 if no GPU.
        """
        total_capacity_bytes = 0.0

        try:
            devices = get_cached_devices()

            for device in devices:
                platform = getattr(device, "platform", "cpu")
                if platform == "cpu":
                    continue

                try:
                    memory_stats = device.memory_stats()
                    if memory_stats is not None:
                        bytes_limit = memory_stats.get("bytes_limit", 0)
                        total_capacity_bytes += bytes_limit
                except Exception:
                    continue

        except Exception:
            return 0.0

        return total_capacity_bytes / (1024**3)

    def has_gpu(self) -> bool:
        """Check if any GPU is available.

        Returns
        -------
        bool
            True if at least one GPU device is available.
        """
        try:
            devices = get_cached_devices()
            for device in devices:
                platform = getattr(device, "platform", "cpu")
                if platform != "cpu":
                    return True
        except Exception:
            pass
        return False


class MemoryEstimator:
    """Utilities for estimating memory usage and optimal chunk sizes.

    This class provides CPU memory detection via psutil, with fallback to 16GB
    when detection fails (e.g., containerized environments with cgroups).
    """

    @staticmethod
    def estimate_memory_per_point(n_params: int, use_jacobian: bool = True) -> float:
        """Estimate memory usage per data point in bytes.

        Parameters
        ----------
        n_params : int
            Number of parameters
        use_jacobian : bool, optional
            Whether Jacobian computation is needed (default: True)

        Returns
        -------
        float
            Estimated memory usage per point in bytes
        """
        # Estimate memory per data point
        base_memory = 3 * 8  # x, y, residual (float64)
        jacobian_memory = n_params * 8 if use_jacobian else 0
        work_memory = n_params * 2 * 8  # optimization workspace
        jax_overhead = 50  # XLA + GPU overhead
        return base_memory + jacobian_memory + work_memory + jax_overhead

    @staticmethod
    def get_available_memory_gb() -> float:
        """Get available system memory in GB.

        Returns
        -------
        float
            Available memory in GB. Falls back to 16GB if detection fails.

        Notes
        -----
        - Re-evaluates on each call (no caching) per requirements.
        - Falls back to 16GB when detection fails (containerized environments).
        """
        try:
            memory = psutil.virtual_memory()
            return memory.available / (1024**3)  # Convert to GB
        except Exception:
            # Fallback estimate: 16GB per requirements (updated from 4GB)
            return _DEFAULT_FALLBACK_MEMORY_GB

    @staticmethod
    def get_total_available_memory_gb() -> float:
        """Get total available memory (CPU + GPU) in GB.

        Combines available CPU memory from psutil with available GPU memory
        from JAX device API. Re-evaluates on each call (no caching).

        Returns
        -------
        float
            Total available memory (CPU + GPU) in GB.

        Notes
        -----
        - CPU memory: Uses psutil.virtual_memory().available
        - GPU memory: Uses JAX device API via GPUMemoryEstimator
        - Falls back to 16GB for CPU if detection fails
        - Returns 0 for GPU if detection fails or no GPU present
        """
        # Get CPU memory
        cpu_memory_gb = MemoryEstimator.get_available_memory_gb()

        # Get GPU memory
        gpu_estimator = GPUMemoryEstimator()
        gpu_memory_gb = gpu_estimator.get_available_gpu_memory_gb()

        return cpu_memory_gb + gpu_memory_gb

    @staticmethod
    def estimate_maximum_memory_usage_gb(
        n_points: int,
        n_params: int,
        safety_factor: float = 1.2,
    ) -> float:
        """Estimate maximum memory usage to prevent crashes.

        Parameters
        ----------
        n_points : int
            Number of data points
        n_params : int
            Number of parameters
        safety_factor : float, optional
            Safety factor for memory estimation (default: 1.2)

        Returns
        -------
        float
            Estimated maximum memory usage in GB.

        Notes
        -----
        This method estimates the peak memory usage during optimization,
        which is useful for workflow selection to prevent out-of-memory crashes.
        """
        memory_per_point = MemoryEstimator.estimate_memory_per_point(n_params)
        total_bytes = n_points * memory_per_point * safety_factor
        return total_bytes / (1024**3)

    @staticmethod
    def calculate_optimal_chunk_size(
        n_points: int,
        n_params: int,
        memory_config: LDMemoryConfig,
    ) -> tuple[int, DatasetStats]:
        """Calculate optimal chunk size based on memory constraints.

        Parameters
        ----------
        n_points : int
            Total number of data points
        n_params : int
            Number of parameters
        memory_config : LDMemoryConfig
            Memory configuration

        Returns
        -------
        tuple[int, DatasetStats]
            Optimal chunk size and dataset statistics

        Raises
        ------
        ValueError
            If n_points is 0. Without this guard, n_points <= chunk_size
            (always true for an empty dataset) sets chunk_size = n_points = 0,
            which later hits a ZeroDivisionError in chunk-count math.
        """
        if n_points == 0:
            raise ValueError("xdata/ydata must not be empty (n_points=0)")

        estimator = MemoryEstimator()

        # Estimate memory per point
        memory_per_point = estimator.estimate_memory_per_point(n_params)

        # Calculate available memory for processing
        available_memory_gb = (
            min(memory_config.memory_limit_gb, estimator.get_available_memory_gb())
            * memory_config.safety_factor
        )

        available_memory_bytes = available_memory_gb * (1024**3)

        # Calculate optimal chunk size
        theoretical_chunk_size = int(available_memory_bytes / memory_per_point)

        # Apply constraints
        chunk_size = max(
            memory_config.min_chunk_size,
            min(memory_config.max_chunk_size, theoretical_chunk_size),
        )

        # If we can fit all data in memory, use all points
        if n_points <= chunk_size:
            chunk_size = n_points
            n_chunks = 1
        else:
            n_chunks = (n_points + chunk_size - 1) // chunk_size
            # Each chunk is fit on its own, so it needs more points than
            # parameters; enlarge the chunks rather than fit an underdetermined one
            # (skipped when the whole dataset has fewer points than parameters).
            max_determined = max(1, n_points // (n_params + 1))
            if n_points > n_params and n_chunks > max_determined:
                requested = chunk_size
                chunk_size = (n_points + max_determined - 1) // max_determined
                logging.getLogger("nlsq").warning(
                    "requested chunk size %d is too small for %d parameters "
                    "(underdetermined); raised to effective chunk size %d "
                    "(%d chunk(s) instead of %d). Chunks of only a few points "
                    "make the precision-weighted (GLS) combination unreliable "
                    "and the estimate can be heavily biased.",
                    requested,
                    n_params,
                    chunk_size,
                    max_determined,
                    n_chunks,
                )
                n_chunks = (n_points + chunk_size - 1) // chunk_size

        # Calculate total memory estimate
        total_memory_gb = (n_points * memory_per_point) / (1024**3)

        stats = DatasetStats(
            n_points=n_points,
            n_params=n_params,
            memory_per_point_bytes=memory_per_point,
            total_memory_estimate_gb=total_memory_gb,
            recommended_chunk_size=chunk_size,
            n_chunks=n_chunks,
        )

        return chunk_size, stats


def _rss_bytes() -> int:
    """Resident set size of this process in bytes (monkeypatchable in tests)."""
    return psutil.Process().memory_info().rss


# Options of ``CurveFit.curve_fit`` (minpack.py) that drop rows or change the shape
# of the result, so ``res.cost`` would no longer be the cost of the chunk's rows:
# ``data_mask`` drops rows, ``nan_policy`` other than "raise" drops/imputes rows, and
# the output flags (``return_eval``/``full_output``/``timeit``) return something other
# than a ``CurveFitResult``. A robust ``loss`` is not a blocker: ``res.cost`` is then
# the robust cost and ``_chunk_ssr`` evaluates the same loss on the fallback path.
# Verified NOT to change ``res.cost``: bounds, x_scale, jac, solver, batch_size,
# max_nfev, ftol/xtol/gtol, tr_solver, callback, diagnostics*, absolute_sigma,
# check_finite, p0. ``sigma`` is fine: ``_fit_chunked`` slices it per chunk and
# ``res.cost`` is then 0.5 * sum(((y - f) / sigma) ** 2), as ``_chunk_ssr`` computes.
_SSR_REUSE_BLOCKERS = ("data_mask", "return_eval", "full_output", "timeit")


def _safe_rss() -> int | None:
    """RSS in bytes, or None when it cannot be read (psutil may raise)."""
    try:
        return _rss_bytes()
    except Exception:
        return None


def _collect_if_rss_grew(last_rss: int | None, growth_bytes: float) -> int | None:
    """gc.collect() if RSS grew by more than ``growth_bytes`` since ``last_rss``.

    Returns the RSS baseline for the next check (re-read after a collection).
    If RSS is unreadable (now or at the baseline) this collects unconditionally,
    the pre-gating behaviour, so a psutil failure never aborts or skips cleanup.
    """
    now = _safe_rss()
    if last_rss is not None and now is not None and now - last_rss <= growth_bytes:
        return last_rss
    gc.collect()
    return _safe_rss()


def _unfitted_params(f, current_params):
    """Best parameter vector for a failed fit: the running estimate, else NaN of
    the model's own width (read from the signature), else a 2-vector of ones."""
    if current_params is not None:
        return current_params
    try:
        import inspect

        # only positional parameters after x are fitted (not *args/**kw/kw-only)
        pos = (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
        n = sum(p.kind in pos for p in inspect.signature(f).parameters.values()) - 1
        if n >= 1:
            return np.full(n, np.nan)
    except (TypeError, ValueError):
        pass
    return np.ones(2)


def _ssr_reuse_eligible(kwargs: dict) -> bool:
    """True when ``2 * res.cost`` of a chunk fit can stand in for the chunk SSR.

    Checked options: ``nan_policy``
    (absent or "raise"), and ``data_mask`` / ``return_eval`` / ``full_output`` /
    ``timeit`` (any set to a value other than None/False makes it ineligible).
    """
    # A robust ``loss`` is allowed: 2*res.cost is then the robust cost, which is
    # what curve_fit's own covariance scaling (2*cost/(n-p)) uses.
    if kwargs.get("nan_policy", "raise") != "raise":
        return False
    return not any(
        kwargs.get(k) is not None and kwargs[k] is not False
        for k in _SSR_REUSE_BLOCKERS
    )


def _weighted_rows(sigma: Any, n: int) -> int:
    """``n`` less the rows with ``sigma=inf``: zero weight, so not observations (as in
    ``curve_fit``, whose dof and pcov scale exclude them). Only a 1-D sigma has such rows."""
    from nlsq.core.problem import _real_weights

    s = None if sigma is None else _real_weights(sigma)
    if s is None or s.ndim != 1 or s.shape[0] != n:
        return n
    return n - int(np.isinf(s).sum())


def _chunk_ssr_from_result(res, n_valid: int) -> float | None:
    """``2 * res.cost`` when no rows were dropped and the cost is finite, else None."""
    cost = getattr(res, "cost", None)
    ydata = getattr(res, "ydata", None)
    if cost is None or ydata is None or len(ydata) != n_valid:
        return None
    ssr = 2.0 * float(cost)
    return ssr if np.isfinite(ssr) else None


def _stopped_by_callback(res) -> bool:
    """True for a chunk fit ended by the user's callback (``status=-2``, which still
    reports ``success=True``)."""
    return getattr(res, "status", None) == -2


def cleanup_memory() -> None:
    """Perform memory cleanup between workflow phases.

    This function clears both Python garbage and JAX compilation caches,
    designed to be called between workflow phases to free memory.

    Notes
    -----
    - Calls gc.collect() to trigger Python garbage collection
    - Calls jax.clear_caches() to clear JAX JIT compilation caches
    - Handles errors gracefully (does not raise exceptions)

    Examples
    --------
    >>> from nlsq.streaming.large_dataset import cleanup_memory
    >>> # After completing a workflow phase
    >>> cleanup_memory()
    """
    logger = get_logger(__name__)

    # Python garbage collection
    try:
        gc.collect()
    except Exception as e:
        logger.debug(f"gc.collect() failed (non-critical): {e}")

    # JAX cache cleanup
    try:
        jax.clear_caches()
    except Exception as e:
        logger.debug(f"jax.clear_caches() failed (non-critical): {e}")


class ProgressReporter:
    """Progress reporting for long-running fits."""

    def __init__(self, total_chunks: int, logger=None):
        """Initialize progress reporter.

        Parameters
        ----------
        total_chunks : int
            Total number of chunks to process
        logger : optional
            Logger instance for reporting progress
        """
        self.total_chunks = total_chunks
        self.logger = logger or get_logger(__name__)
        self.start_time = time.perf_counter()
        self.completed_chunks = 0

    def update(self, chunk_idx: int, chunk_result: dict | None = None):
        """Update progress.

        Parameters
        ----------
        chunk_idx : int
            Index of completed chunk
        chunk_result : dict, optional
            Results from chunk processing
        """
        self.completed_chunks = chunk_idx + 1
        elapsed = time.perf_counter() - self.start_time

        if self.completed_chunks > 0:
            avg_time_per_chunk = elapsed / self.completed_chunks
            remaining_chunks = self.total_chunks - self.completed_chunks
            eta = avg_time_per_chunk * remaining_chunks
        else:
            eta = 0

        progress_pct = (self.completed_chunks / self.total_chunks) * 100

        self.logger.info(
            f"Progress: {self.completed_chunks}/{self.total_chunks} chunks "
            f"({progress_pct:.1f}%) - ETA: {eta:.1f}s",
        )

        if chunk_result:
            self.logger.debug(f"Chunk {chunk_idx} result: {chunk_result}")


class DataChunker:
    """Utility for creating and managing data chunks."""

    @staticmethod
    def chunk_bounds(n_points: int, chunk_size: int) -> list[tuple[int, int]]:
        """(start, end) of each chunk: ceil(n / chunk_size) chunks of near-equal size.

        A ragged tail (1000 + 1 points, or 4 + 4 + 2 for three parameters) is
        rank-deficient and skews the precision-weighted combination of chunk
        fits, so sizes differ by at most one and never exceed ``chunk_size``.

        Parameters
        ----------
        n_points : int
            Total number of points.
        chunk_size : int
            Maximum chunk size.

        Returns
        -------
        list[tuple[int, int]]
            ``(start, end)`` index pairs, one per chunk; empty if ``n_points``
            is 0.
        """
        if n_points == 0:
            return []
        n_chunks = (n_points + chunk_size - 1) // chunk_size
        base, extra = divmod(n_points, n_chunks)
        bounds = []
        start = 0
        for i in range(n_chunks):
            end = start + base + (i < extra)
            bounds.append((start, end))
            start = end
        return bounds

    @staticmethod
    def create_chunks(
        xdata: np.ndarray,
        ydata: np.ndarray,
        chunk_size: int,
        shuffle: bool = False,
        random_seed: int | None = None,
        buffer_pool: ChunkBufferPool | None = None,
        indices: np.ndarray | None = None,
    ) -> Generator[tuple[np.ndarray, np.ndarray, int, int]]:
        """Create data chunks for processing.

        Parameters
        ----------
        xdata : np.ndarray
            Independent variable data
        ydata : np.ndarray
            Dependent variable data
        chunk_size : int
            Size of each chunk
        shuffle : bool, optional
            Whether to shuffle data before chunking (default: False)
        random_seed : int, optional
            Random seed for shuffling
        buffer_pool : ChunkBufferPool, optional
            Pre-allocated buffer pool for chunk reuse (FR-006).
            If provided, chunks are written into pooled buffers to reduce
            allocation overhead.
        indices : np.ndarray, optional
            Row order to use instead of ``np.arange(n)``; chunk ``i`` is
            ``xdata[indices[start:end]]``, gathered per chunk so no full-size
            permuted copy is made. Mutually exclusive with ``shuffle``. Padding
            rows of the last chunk gather ``xdata[0]`` and must not be read.

        Yields
        ------
        tuple[np.ndarray, np.ndarray, int, int]
            (x_chunk, y_chunk, chunk_index, valid_length)
            where valid_length is the actual number of data points (before padding)

        Raises
        ------
        ValueError
            If both ``indices`` and ``shuffle=True`` are given, if ``indices``
            is not a 1-D integer array, if its length differs from
            ``len(xdata)``, or if it has values outside ``[0, len(xdata))``.
            Raised when the generator is first iterated.

        Notes
        -----
        Uses power-of-2 bucket sizes from CHUNK_BUCKETS for JIT cache efficiency.
        This ensures consistent array shapes across chunks, enabling JAX to reuse
        compiled kernels and avoiding recompilation overhead.
        """
        n_points = len(xdata)
        if indices is not None:
            if shuffle:
                raise ValueError("pass either `indices` or shuffle=True, not both")
            indices = np.asarray(indices)
            if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
                raise ValueError(
                    "indices must be a 1-D integer array (got "
                    f"ndim={indices.ndim}, dtype={indices.dtype})"
                )
            if len(indices) != n_points:
                raise ValueError(
                    f"indices length ({len(indices)}) must equal len(xdata) ({n_points})"
                )
            if n_points and (indices.min() < 0 or indices.max() >= n_points):
                raise ValueError(f"indices must lie in [0, {n_points})")
        else:
            indices = np.arange(n_points)

        if shuffle:
            rng = np.random.default_rng(random_seed)
            rng.shuffle(indices)

        for i, (start_idx, end_idx) in enumerate(
            DataChunker.chunk_bounds(n_points, chunk_size)
        ):
            chunk_indices = indices[start_idx:end_idx]

            # PERFORMANCE FIX: Pad to power-of-2 bucket sizes for JIT cache efficiency
            # Uses CHUNK_BUCKETS to ensure consistent shapes across different chunk sizes,
            # enabling JAX to reuse compiled kernels. This is more cache-efficient than
            # padding to chunk_size (which may vary) because power-of-2 buckets mean
            # fewer unique shapes and thus fewer JIT compilations.
            current_chunk_size = len(chunk_indices)
            bucket_size = get_bucket_size(current_chunk_size)

            if current_chunk_size < bucket_size:
                # Zero-pad indices to bucket size for JIT cache efficiency.
                # The yielded valid_length lets consumers use only real data points.
                pad_indices = np.zeros(bucket_size, dtype=chunk_indices.dtype)
                pad_indices[:current_chunk_size] = chunk_indices
                chunk_indices = pad_indices

            # FR-006: Use buffer pool if provided to reduce allocation overhead
            if buffer_pool is not None:
                x_buf, y_buf = buffer_pool.get_buffers(bucket_size)
                np.copyto(x_buf[:bucket_size], xdata[chunk_indices[:bucket_size]])
                np.copyto(y_buf[:bucket_size], ydata[chunk_indices[:bucket_size]])
                yield x_buf[:bucket_size], y_buf[:bucket_size], i, current_chunk_size
            else:
                yield xdata[chunk_indices], ydata[chunk_indices], i, current_chunk_size


def _normalize_inputs(
    f: Callable,
    xdata: Any,
    ydata: Any,
    p0: Any,
    bounds: Any,
    kwargs: dict[str, Any],
) -> tuple[Any, Any, Any, Any]:
    """Accept the data, ``p0`` and ``bounds`` forms that ``curve_fit`` accepts."""
    from nlsq.core.minpack import _bounds_as_tuple, _resolve_auto_p0
    from nlsq.core.problem import _is_auto_p0

    # read each input once, here: a later conversion would run its __array__ again
    xdata, ydata, p0, bounds = map(read_host, (xdata, ydata, p0, bounds))
    read_host_options(kwargs)
    # array_like data: a tuple (x1, x2) is a (k, M) array
    if isinstance(xdata, (list, tuple)):
        xdata = np.asarray(xdata)
    if isinstance(ydata, (list, tuple)):
        ydata = np.asarray(ydata)
    if _is_auto_p0(p0):
        p0 = _resolve_auto_p0(f, xdata, ydata, kwargs.get("sigma"), kwargs)
    return xdata, ydata, p0, _bounds_as_tuple(bounds)


class LargeDatasetFitter:
    """Large dataset curve fitting with automatic memory management and chunking.

    This class handles datasets too large to fit in one pass. It splits them into chunks
    sized from the available memory, fits each chunk and combines the chunk estimates.
    The combined result is exact only in the linear case (see Performance
    Characteristics).

    Core Capabilities
    -----------------
    - Automatic memory estimation based on data size and parameter count
    - Dynamic chunk size calculation considering available system memory
    - Each chunk fit starts from the running combined estimate
    - Real-time progress monitoring with ETA for long-running fits
    - Full integration with NLSQ optimization algorithms and GPU acceleration
    - Multi-start optimization for global search (uses full data)

    Memory Management Algorithm
    ---------------------------
    1. Estimates total memory requirements from dataset size and parameter count
    2. Calculates optimal chunk sizes considering available memory and safety margins
    3. Monitors actual memory usage during processing to prevent overflow

    Processing Strategies
    ---------------------
    - **Single Pass**: For datasets fitting within memory limits
    - **Sequential Chunking**: Processes data in optimal-sized chunks with parameter propagation

    Multi-Start Optimization
    ------------------------
    When ``multistart=True`` and the dataset needs more than one chunk, multi-start
    optimization explores ``n_starts`` starting points on the full data, and the best
    starting point seeds the chunked optimization. A dataset that fits in a single
    chunk bypasses the exploration (``bypass_reason="single_chunk_dataset"``).

    Performance Characteristics
    ---------------------------
    - Combines per-chunk fits by precision weighting; exact only for linear models with
      the default linear loss and no bounds (a robust loss, a nonlinear model or a bound
      makes it an approximation)
    - Bounds memory use by processing the data in chunks sized from the available memory
    - Provides linear time complexity with respect to chunk count

    Thread Safety
    -------------
    A fitter is single-owner: it keeps per-fit chunk-combination state, so do not
    run two ``fit`` calls on one instance concurrently; use one fitter per thread.

    Model Validation Caching
    ------------------------
    Model functions are validated once per unique function identity using a cache
    keyed by (id(func), id(func.__code__)). This avoids redundant validation
    across chunks.

    Parameters
    ----------
    memory_limit_gb : float or None, default 8.0
        Maximum memory usage in GB. Available system memory is auto-detected if None
        (ignored when ``config`` is given).
    config : LDMemoryConfig, optional
        Advanced configuration for fine-tuning memory management behavior.
    curve_fit_class : nlsq.core.minpack.CurveFit, optional
        Custom CurveFit instance for specialized fitting requirements.
    multistart : bool, default False
        Enable multi-start optimization for global search.
    n_starts : int, default 10
        Number of starting points for multi-start optimization.
    sampler : str, default 'lhs'
        Sampling strategy for multi-start: 'lhs', 'sobol', or 'halton'.

    Attributes
    ----------
    config : LDMemoryConfig
        Active memory management configuration
    curve_fitter : nlsq.core.minpack.CurveFit
        Internal curve fitting engine with JAX acceleration
    logger : Logger
        Internal logging for performance monitoring and debugging

    Methods
    -------
    fit : Main fitting method with automatic memory management
    fit_with_progress : Fitting with real-time progress reporting and ETA
    get_memory_recommendations : Pre-fitting memory analysis and strategy recommendations

    Important: Chunking-Compatible Model Functions
    -----------------------------------------------
    When using chunked processing (for datasets > memory limit), your model function
    MUST respect the size of xdata. During chunking, xdata will be a subset of the
    full dataset, and your model must return output matching that subset size.

    **INCORRECT - Model ignores xdata size (will cause shape mismatch errors):**

    >>> def bad_model(xdata, a, b):
    ...     # WRONG: Always returns full array, ignoring xdata size
    ...     t_full = jnp.arange(10_000_000)  # Fixed size!
    ...     return a * jnp.exp(-b * t_full)  # Shape mismatch during chunking

    **CORRECT - Model respects xdata size:**

    >>> def good_model(xdata, a, b):
    ...     # CORRECT: Uses xdata as indices to return only requested subset
    ...     indices = xdata.astype(jnp.int32)
    ...     return a * jnp.exp(-b * indices)  # Shape matches xdata

    **Alternative - Direct computation on xdata:**

    >>> def direct_model(xdata, a, b):
    ...     # CORRECT: Operates directly on xdata
    ...     return a * jnp.exp(-b * xdata)  # Shape automatically matches

    Examples
    --------
    Basic usage with automatic configuration:

    >>> import numpy as np
    >>> import jax.numpy as jnp
    >>>
    >>> # 10 million data points
    >>> x = np.linspace(0, 10, 10_000_000)
    >>> y = 2.5 * jnp.exp(-1.3 * x) + 0.1 + np.random.normal(0, 0.05, len(x))
    >>>
    >>> fitter = LargeDatasetFitter(memory_limit_gb=4.0)
    >>> result = fitter.fit(
    ...     lambda x, a, b, c: a * jnp.exp(-b * x) + c,
    ...     x, y, p0=[2, 1, 0]
    ... )
    >>> print(f"Parameters: {result.popt}")
    >>> print(f"Chunks used: {result.n_chunks}")

    Multi-start optimization:

    >>> fitter = LargeDatasetFitter(
    ...     memory_limit_gb=4.0,
    ...     multistart=True,
    ...     n_starts=10,
    ...     sampler='lhs',
    ... )
    >>> result = fitter.fit(
    ...     lambda x, a, b, c: a * jnp.exp(-b * x) + c,
    ...     x, y, p0=[2, 1, 0],
    ...     bounds=([0, 0, 0], [10, 5, 10])
    ... )

    Advanced configuration with progress monitoring:

    >>> config = LDMemoryConfig(
    ...     memory_limit_gb=8.0,
    ...     min_chunk_size=10000,
    ...     max_chunk_size=1000000,
    ... )
    >>> fitter = LargeDatasetFitter(config=config)
    >>>
    >>> # Fit with progress bar for long-running operation
    >>> result = fitter.fit_with_progress(
    ...     exponential_model, x_huge, y_huge, p0=[2, 1, 0]
    ... )

    Memory analysis before processing:

    >>> recommendations = fitter.get_memory_recommendations(len(x), n_params=3)
    >>> print(f"Strategy: {recommendations['processing_strategy']}")
    >>> rec = recommendations["recommendations"]
    >>> print(f"Memory estimate: {rec['total_memory_estimate_gb']:.2f} GB")
    >>> print(f"Recommended chunks: {rec['n_chunks']}")

    See Also
    --------
    curve_fit_large : High-level function with automatic dataset size detection
    LDMemoryConfig : Configuration class for memory management parameters
    estimate_memory_requirements : Standalone function for memory estimation

    Notes
    -----
    There is no subsampling (removed in v0.2.0) and no early stopping on
    convergence: all chunks are processed unless a callback stops the fit. A chunk
    that still fails after its retries is left out of the combined result (see
    ``min_success_rate``).

    This class does not use the ``use_streaming``, ``streaming_batch_size`` or
    ``streaming_max_epochs`` fields of ``LDMemoryConfig`` and never selects a
    streaming optimizer. For a full-batch fit of very large data, use ``curve_fit_large``,
    which by default runs exact streaming Levenberg-Marquardt at or above
    ``size_threshold`` (1-D ``xdata`` and a pointwise model).
    """

    def __init__(
        self,
        memory_limit_gb: float | None = 8.0,
        config: LDMemoryConfig | None = None,
        curve_fit_class: CurveFit | None = None,
        logger: Logger | None = None,
        # Multi-start parameters
        multistart: bool = False,
        n_starts: int = 10,
        sampler: Literal["lhs", "sobol", "halton"] = "lhs",
    ) -> None:
        """Initialize LargeDatasetFitter.

        Parameters
        ----------
        memory_limit_gb : float or None, optional
            Memory limit in GB (default: 8.0); None auto-detects available memory.
        config : LDMemoryConfig, optional
            Custom memory configuration
        curve_fit_class : nlsq.core.minpack.CurveFit, optional
            Custom CurveFit instance to use
        logger : logging.Logger, optional
            External logger instance for integration with application logging.
            If None, uses NLSQ's internal logger. This allows chunk failure
            warnings to appear in your application's logs.
        multistart : bool, optional
            Enable multi-start optimization for global search (default: False).
            When enabled, explores multiple starting points on full data
            before running the full chunked optimization.
        n_starts : int, optional
            Number of starting points for multi-start optimization (default: 10).
            Set to 0 to disable multi-start even when multistart=True.
        sampler : str, optional
            Sampling strategy for generating starting points (default: 'lhs').
            Options: 'lhs' (Latin Hypercube), 'sobol', 'halton'.
        """
        if config is None:
            if memory_limit_gb is None:  # documented: auto-detect system memory
                memory_limit_gb = MemoryEstimator.get_available_memory_gb()
            config = LDMemoryConfig(memory_limit_gb=memory_limit_gb)

        self.config = config
        self.logger = logger or get_logger(__name__)
        # Per-run chunk-combination state; (re)initialised by each _fit_chunked run.
        self._accum_chunks: list[_ChunkFit] = []
        self._accum_n = 0
        self._accum_information: np.ndarray | None = None
        self._accum_info_vector: np.ndarray | None = None
        self._n_unusable_cov_chunks = 0  # chunks left out of the GLS combination
        # Neutral outside a fit (unscaled covariance); each run sets the caller's choice.
        self._absolute_sigma = True
        # That state and the buffer pool allow one chunked fit at a time.
        self._chunked_fit_lock = threading.Lock()

        # Multi-start configuration
        self.multistart = multistart
        # Ensure enough starts for robust exploration on large datasets
        # Only enforce minimum when multistart is enabled AND n_starts > 0
        # (n_starts=0 explicitly disables multistart exploration)
        self.n_starts = max(n_starts, 8) if (multistart and n_starts > 0) else n_starts
        self.sampler = sampler

        # Create GlobalOptimizationConfig if multi-start is enabled
        self._multistart_config = None
        if self.multistart and self.n_starts > 0:
            from nlsq.global_optimization import GlobalOptimizationConfig

            self._multistart_config = GlobalOptimizationConfig(
                n_starts=self.n_starts,
                sampler=self.sampler,
                center_on_p0=True,
                scale_factor=1.0,
            )

        # Initialize curve fitting backend
        if curve_fit_class is None:
            # Deferred import to avoid circular dependency
            from nlsq.core.minpack import CurveFit

            self.curve_fit = CurveFit()
        else:
            self.curve_fit = curve_fit_class

        # Statistics tracking
        self.last_stats: DatasetStats | None = None
        self.fit_history: list[dict] = []
        self._error_log_timestamps: defaultdict[str, list[float]] = defaultdict(list)

        # Model validation caching
        # Cache validated functions by (id(func), id(func.__code__)) to avoid
        # redundant validation across chunks. Provides 1-5% performance gain.
        self._validated_functions: dict[
            int, int | None
        ] = {}  # key -> len(p0) validated

        # FR-006: Buffer pool for chunk reuse (initialized lazily)
        self._buffer_pool: ChunkBufferPool | None = None

    def _get_or_create_buffer_pool(
        self,
        chunk_size: int,
        dtype: np.dtype = np.float64,
        x_feature_shape: tuple[int, ...] = (),
    ) -> ChunkBufferPool:
        """Get existing buffer pool or create new one if size or dtype changed.

        Parameters
        ----------
        chunk_size : int
            Required chunk size
        dtype : np.dtype
            Data type the pooled buffers must match (e.g. the input data's
            dtype). A pool allocated for the wrong dtype would silently
            upcast/downcast every chunk copied into it.
        x_feature_shape : tuple[int, ...], optional
            Trailing shape of xdata beyond the point axis (empty for plain
            1D xdata). A pool allocated for the wrong feature shape would
            crash (or silently misalign) when copying multi-feature chunks.

        Returns
        -------
        ChunkBufferPool
            Buffer pool with appropriate size, dtype, and feature shape
        """
        bucket_size = get_bucket_size(chunk_size)
        if (
            self._buffer_pool is None
            or self._buffer_pool.chunk_size < bucket_size
            or self._buffer_pool.dtype != dtype
            or self._buffer_pool.x_feature_shape != x_feature_shape
        ):
            self._buffer_pool = ChunkBufferPool(
                bucket_size,
                dtype=dtype,
                x_feature_shape=x_feature_shape,
            )
        return self._buffer_pool

    def _should_log_error(self, error_signature: str, current_time: float) -> bool:
        """Rate-limit error logging to prevent log flooding (max once per 60s per error type).

        Parameters
        ----------
        error_signature : str
            Unique signature identifying the error type
        current_time : float
            Current timestamp

        Returns
        -------
        bool
            True if error should be logged, False if rate-limited
        """
        cutoff_time = current_time - 60.0
        recent_timestamps = self._error_log_timestamps[error_signature]
        # Remove timestamps older than 60 seconds
        self._error_log_timestamps[error_signature] = [
            t for t in recent_timestamps if t > cutoff_time
        ]
        # Allow logging only if no recent occurrence in the last 60 seconds
        return len(self._error_log_timestamps[error_signature]) == 0

    def _log_validation_error(self, error: Exception) -> None:
        """Log validation error with rate limiting.

        Parameters
        ----------
        error : Exception
            The validation error to log
        """
        error_signature = f"{type(error).__name__}"
        current_time = time.time()

        if self._should_log_error(error_signature, current_time):
            self.logger.error(f"Model function validation failed: {error}")
            # Track timestamp for this error type
            self._error_log_timestamps[error_signature].append(current_time)

            # Cleanup old timestamps (older than 5 minutes)
            cutoff_time = current_time - 300
            self._error_log_timestamps[error_signature] = [
                t
                for t in self._error_log_timestamps[error_signature]
                if t > cutoff_time
            ]

    def _compute_chunk_stats(
        self,
        x_chunk: np.ndarray,
        y_chunk: np.ndarray,
    ) -> dict[str, float]:
        """Compute diagnostic statistics for a data chunk.

        Parameters
        ----------
        x_chunk : np.ndarray
            Chunk of independent variable data
        y_chunk : np.ndarray
            Chunk of dependent variable data

        Returns
        -------
        dict
            Dictionary containing statistical measures
        """
        return {
            "x_mean": float(np.mean(x_chunk)),
            "x_std": float(np.std(x_chunk)),
            "y_mean": float(np.mean(y_chunk)),
            "y_std": float(np.std(y_chunk)),
        }

    def _compute_failed_chunk_stats(
        self,
        x_chunk: np.ndarray,
        y_chunk: np.ndarray,
    ) -> dict[str, float | tuple]:
        """Compute detailed statistics for failed chunks (includes ranges).

        Parameters
        ----------
        x_chunk : np.ndarray
            Chunk of independent variable data
        y_chunk : np.ndarray
            Chunk of dependent variable data

        Returns
        -------
        dict
            Dictionary containing detailed statistical measures
        """
        return {
            "x_mean": float(np.mean(x_chunk)),
            "x_std": float(np.std(x_chunk)),
            "x_range": (float(np.min(x_chunk)), float(np.max(x_chunk))),
            "y_mean": float(np.mean(y_chunk)),
            "y_std": float(np.std(y_chunk)),
            "y_range": (float(np.min(y_chunk)), float(np.max(y_chunk))),
        }

    def _validate_model_function(
        self,
        f: Callable,
        xdata: np.ndarray,
        ydata: np.ndarray,
        p0: np.ndarray | list | None,
        *,
        bounds: tuple | None = None,
        row_mask: np.ndarray | None = None,
    ) -> None:
        """Validate model function shape compatibility before chunked processing.

        Tests the model function with a small subset of data to catch shape
        mismatches early with clear error messages. The probe point is ``p0`` (or the
        feasible default) clipped into ``bounds`` and the rows are the ones ``row_mask``
        keeps, so the model is never evaluated outside the domain the fit uses.

        Parameters
        ----------
        f : callable
            The model function to validate
        xdata : np.ndarray
            Independent variable data
        ydata : np.ndarray
            Dependent variable data
        p0 : np.ndarray | list | None
            Initial parameter guess
        bounds : tuple, optional
            Parameter bounds; ``p0`` (or the default probe point) is clipped
            into them before the model is called.
        row_mask : np.ndarray, optional
            Boolean mask of the rows the fit keeps; the probe uses the first
            100 rows it selects.

        Raises
        ------
        ValueError
            If model function fails execution or returns wrong shape
        TypeError
            If model function returns non-array type

        Notes
        -----
        Uses validation caching by function content.
        Validation is skipped for functions that have already been validated,
        using content-based key (name, bytecode, consts) for cache lookup.
        Provides 1-5% performance gain in chunked processing.
        """
        # Check validation cache
        # Use closure_serial(f) rather than (name, __code__.co_code,
        # __code__.co_consts): two closures built by the same factory share
        # identical bytecode/consts but capture different free variables
        # (in __closure__, not co_consts), so a code-only key would let the
        # second closure silently skip validation on a false cache hit --
        # exactly the bug class unified_cache guards against (see its
        # closure_serial usage). Plain id(f) is unsafe too: CPython can
        # reuse a GC'd object's address.
        # closure_serial keys each live object by identity through a weakref
        # registry, so it covers plain functions, functools.partial and
        # callable class instances (no __code__ required). Callables that
        # cannot be weakly referenced (``__slots__`` without ``__weakref__``,
        # ufuncs) raise TypeError: validate them every time, uncached.
        try:
            func_key: int | None = closure_serial(f)
        except TypeError:
            func_key = None
        # The check also depends on the parameter count, so a different p0 re-validates.
        n_p0 = None if p0 is None else len(p0)
        if (
            func_key is not None
            and func_key in self._validated_functions
            and self._validated_functions[func_key] == n_p0
        ):
            self.logger.debug("Model validation skipped (cached)")
            return

        self.logger.debug("Validating model function shape compatibility...")

        try:
            # Test with the first 100 retained points to avoid expensive computation
            if row_mask is None:
                test_idx = slice(0, min(100, len(xdata)))
            else:
                test_idx = np.flatnonzero(row_mask)[:100]
            x_test = xdata[test_idx]
            y_test = ydata[test_idx]

            # Get initial parameters for testing
            if p0 is None:
                # Try to infer from function signature
                try:
                    from nlsq.streaming.strategy import normalize_p0_bounds

                    p0_test = normalize_p0_bounds(
                        f, None, (-np.inf, np.inf) if bounds is None else bounds
                    )[0]
                except Exception:
                    # Fallback to 2 parameters
                    p0_test = np.ones(2)
                    self.logger.warning(
                        "Could not infer parameter count, using 2 parameters for validation",
                    )
            else:
                p0_test = np.array(p0)
                if bounds is not None:
                    from nlsq.core.least_squares import prepare_bounds

                    lb, ub = prepare_bounds(bounds, len(p0_test))
                    if (
                        lb.shape == ub.shape == p0_test.shape
                    ):  # else curve_fit reports it
                        p0_test = np.clip(p0_test, lb, ub)

            # Call model function with test data
            try:
                # the per-chunk fits hand the model JAX arrays
                output_test = f(
                    to_float64(jnp.asarray(_scipy_x(x_test))), *to_float64(p0_test)
                )
            except Exception as e:
                raise ValueError(
                    f"Model function failed on test data: {type(e).__name__}: {e}\n"
                    f"\n"
                    f"Model function must be callable as f(xdata, *params) and return array.\n"
                    f"Ensure your model:\n"
                    f"  1. Uses JAX operations (jax.numpy, not numpy)\n"
                    f"  2. Doesn't use Python control flow that breaks JIT\n"
                    f"  3. Returns numeric array, not scalar or other type\n",
                ) from e
            output_test = model_output(output_test)  # a tuple or list is a result too

            # Validate return type - check if it's array-like (numpy or JAX)
            is_array = isinstance(output_test, np.ndarray) or (
                hasattr(output_test, "shape") and hasattr(output_test, "dtype")
            )
            if not is_array:
                raise TypeError(
                    f"Model function must return array, got {type(output_test)}\n"
                    f"\n"
                    f"Your model returned: {type(output_test).__name__}\n"
                    f"Expected: numpy.ndarray or jax.Array\n",
                )

            # Validate shapes match
            # a size-1 output broadcasts (curve_fit accepts a constant model)
            if output_test.shape not in (y_test.shape, (), (1,)):
                raise ValueError(
                    f"Model function SHAPE MISMATCH detected!\n"
                    f"\n"
                    f"  Input xdata shape:  {x_test.shape}\n"
                    f"  Input ydata shape:  {y_test.shape}\n"
                    f"  Model output shape: {output_test.shape}\n"
                    f"  Expected shape:     {y_test.shape}\n"
                    f"\n"
                    f"ERROR: Model output must match ydata size.\n"
                    f"\n"
                    f"When using curve_fit_large with chunking, your model function\n"
                    f"MUST respect the size of xdata. During chunked processing, xdata\n"
                    f"will be a subset (e.g., 1M points) of the full dataset.\n"
                    f"\n"
                    f"Common cause:\n"
                    f"  Your model ignores xdata size and always returns the full array.\n"
                    f"\n"
                    f"Fix: Use xdata as indices to return only the requested subset:\n"
                    f"\n"
                    f"  def model(xdata, *params):\n"
                    f"      # Compute full output if needed\n"
                    f"      y_full = compute_full_model(*params)  # e.g., shape (N,)\n"
                    f"      \n"
                    f"      # Return only requested indices for chunking compatibility\n"
                    f"      indices = xdata.astype(jnp.int32)  # Use JAX operations\n"
                    f"      return y_full[indices]  # Shape matches xdata\n"
                    f"\n"
                    f"See NLSQ documentation for more details on chunking-compatible models.\n",
                )

            self.logger.debug(
                f"Model validation passed: "
                f"f({x_test.shape}, {len(p0_test)} params) -> {output_test.shape}",
            )

            # Cache successful validation
            if func_key is not None:
                self._validated_functions[func_key] = n_p0

        except (ValueError, TypeError) as e:
            # Re-raise validation errors with context (rate-limited logging)
            self._log_validation_error(e)
            raise

        except Exception as e:
            # Unexpected error during validation
            self.logger.warning(
                f"Model validation encountered unexpected error: {type(e).__name__}: {e}\n"
                f"Proceeding with chunked fitting, but errors may occur.",
            )
            # Don't fail here - let chunking proceed and catch real errors

    def _run_multistart_exploration(
        self,
        f: Callable,
        xdata: np.ndarray,
        ydata: np.ndarray,
        p0: np.ndarray | None,
        bounds: tuple,
        **kwargs,
    ) -> tuple[np.ndarray, dict]:
        """Run multi-start exploration on full data to find best starting point.

        Uses MultiStartOrchestrator to evaluate multiple starting points
        generated by LHS/Sobol/Halton sampling and returns the best one.

        Parameters
        ----------
        f : Callable
            Model function f(x, *params) -> y
        xdata : np.ndarray
            Full independent variable data
        ydata : np.ndarray
            Full dependent variable data
        p0 : np.ndarray | None
            Initial parameter guess (used for centering if center_on_p0=True)
        bounds : tuple
            Parameter bounds (lower, upper)
        **kwargs
            Additional arguments passed to curve_fit

        Returns
        -------
        tuple[np.ndarray, dict]
            (best_starting_point, multistart_diagnostics)
            - best_starting_point: Best parameters found from exploration
            - multistart_diagnostics: Dictionary with exploration details
        """
        from nlsq.global_optimization import MultiStartOrchestrator

        exploration_start_time = time.perf_counter()

        # Create orchestrator with our config
        orchestrator = MultiStartOrchestrator(
            config=self._multistart_config,
            curve_fit_instance=self.curve_fit,
        )

        self.logger.info(
            f"Running multi-start exploration with {self.n_starts} starting points "
            f"on {len(xdata):,} points using {self.sampler} sampling",
        )

        # Run exploration on full data
        result = orchestrator.fit(
            f=f,
            xdata=_scipy_x(xdata),
            ydata=ydata,
            p0=p0,
            bounds=bounds,
            **kwargs,
        )

        exploration_time = time.perf_counter() - exploration_start_time

        # Extract diagnostics from result
        diagnostics = result.get("multistart_diagnostics", {})
        diagnostics["exploration_time_seconds"] = exploration_time
        diagnostics["dataset_size"] = len(xdata)

        # Get the best starting point
        best_params = result.popt if hasattr(result, "popt") else result.get("popt", p0)

        self.logger.info(
            f"Multi-start exploration completed in {exploration_time:.2f}s. "
            f"Best loss: {diagnostics.get('best_loss', 'N/A')}",
        )

        return np.asarray(best_params), diagnostics

    def estimate_requirements(self, n_points: int, n_params: int) -> DatasetStats:
        """Estimate memory requirements and processing strategy.

        Parameters
        ----------
        n_points : int
            Number of data points
        n_params : int
            Number of parameters to fit

        Returns
        -------
        DatasetStats
            Detailed statistics and recommendations
        """
        _, stats = MemoryEstimator.calculate_optimal_chunk_size(
            n_points,
            n_params,
            self.config,
        )

        self.last_stats = stats

        # Log recommendations
        self.logger.info(
            f"Dataset analysis for {n_points:,} points, {n_params} parameters:",
        )
        self.logger.info(
            f"  Estimated memory per point: {stats.memory_per_point_bytes:.1f} bytes",
        )
        self.logger.info(
            f"  Total memory estimate: {stats.total_memory_estimate_gb:.2f} GB",
        )
        self.logger.info(f"  Recommended chunk size: {stats.recommended_chunk_size:,}")
        self.logger.info(f"  Number of chunks: {stats.n_chunks}")

        return stats

    def fit(
        self,
        f: Callable,
        xdata: np.ndarray,
        ydata: np.ndarray,
        p0: np.ndarray | list | None = None,
        bounds: tuple = (-np.inf, np.inf),
        method: str = "trf",
        solver: str = "auto",
        **kwargs,
    ) -> OptimizeResult:
        """Fit curve to large dataset with automatic memory management.

        Parameters
        ----------
        f : callable
            The model function f(x, \\*params) -> y
        xdata : np.ndarray
            Independent variable data
        ydata : np.ndarray
            Dependent variable data
        p0 : array-like, optional
            Initial parameter guess
        bounds : tuple, optional
            Parameter bounds (lower, upper)
        method : str, optional
            Optimization method (default: 'trf')
        solver : str, optional
            Solver type (default: 'auto')
        **kwargs
            Additional arguments passed to curve_fit

        Returns
        -------
        OptimizeResult
            Optimization result with fitted parameters and statistics. Also
            carries ``equivalent_to_full_batch`` (bool): ``True`` only when the
            data fit in a single chunk; ``False`` marks a precision-weighted
            combination of per-chunk fits that is not equivalent to a
            full-batch fit for nonlinear models.

        Raises
        ------
        RuntimeError
            If this fitter is already running a chunked fit (use one fitter per
            concurrent fit).
        TypeError
            If ``p0`` is complex.

        Notes
        -----
        A ``callback`` that stops one chunk fit ends a chunked fit: the result
        has ``success=False`` and ``status=-2``, and no further chunk runs. When
        the data fit in one chunk, a stopped fit has ``status=-2`` and the stop
        message, with ``success=True`` as :func:`~nlsq.curve_fit` reports it.
        Both cases emit an :class:`~nlsq.result.OptimizeWarning`.

        ``compute_covariance=False`` returns ``pcov=None``; a multi-chunk fit still
        computes the per-chunk covariances that weight the combination.
        """
        require_x64()
        return self._fit_implementation(
            f,
            xdata,
            ydata,
            p0,
            bounds,
            method,
            solver,
            show_progress=False,
            **kwargs,
        )

    def fit_with_progress(
        self,
        f: Callable,
        xdata: np.ndarray,
        ydata: np.ndarray,
        p0: np.ndarray | list | None = None,
        bounds: tuple = (-np.inf, np.inf),
        method: str = "trf",
        solver: str = "auto",
        **kwargs,
    ) -> OptimizeResult:
        """Fit curve with progress reporting for long-running fits.

        Parameters
        ----------
        f : callable
            The model function f(x, \\*params) -> y
        xdata : np.ndarray
            Independent variable data
        ydata : np.ndarray
            Dependent variable data
        p0 : array-like, optional
            Initial parameter guess
        bounds : tuple, optional
            Parameter bounds (lower, upper)
        method : str, optional
            Optimization method (default: 'trf')
        solver : str, optional
            Solver type (default: 'auto')
        **kwargs
            Additional arguments passed to curve_fit

        Returns
        -------
        OptimizeResult
            Optimization result with fitted parameters and statistics. Also
            carries ``equivalent_to_full_batch`` (bool): ``True`` only when the
            data fit in a single chunk; ``False`` marks a precision-weighted
            combination of per-chunk fits that is not equivalent to a
            full-batch fit for nonlinear models.

        Raises
        ------
        RuntimeError
            If this fitter is already running a chunked fit (use one fitter per
            concurrent fit).
        TypeError
            If ``p0`` is complex.

        Notes
        -----
        A ``callback`` that stops one chunk fit ends a chunked fit: the result
        has ``success=False`` and ``status=-2``, and no further chunk runs. When
        the data fit in one chunk, a stopped fit has ``status=-2`` and the stop
        message, with ``success=True`` as :func:`~nlsq.curve_fit` reports it.
        Both cases emit an :class:`~nlsq.result.OptimizeWarning`.

        ``compute_covariance=False`` returns ``pcov=None``; a multi-chunk fit still
        computes the per-chunk covariances that weight the combination.
        """
        require_x64()
        return self._fit_implementation(
            f,
            xdata,
            ydata,
            p0,
            bounds,
            method,
            solver,
            show_progress=True,
            **kwargs,
        )

    def _fit_implementation(
        self,
        f: Callable,
        xdata: np.ndarray,
        ydata: np.ndarray,
        p0: np.ndarray | list | None,
        bounds: tuple,
        method: str,
        solver: str,
        show_progress: bool,
        **kwargs,
    ) -> OptimizeResult:
        """Internal implementation of fitting algorithm."""

        fit_start_time = time.perf_counter()
        for key in ("full_output", "return_eval", "timeit"):
            if kwargs.get(key):  # curve_fit would return more than (popt, pcov)
                raise TypeError(
                    f"LargeDatasetFitter: {key}=True is not supported (the chunk fits "
                    "need curve_fit to return only (popt, pcov))"
                )
        xdata, ydata, p0, bounds = _normalize_inputs(
            f, xdata, ydata, p0, bounds, kwargs
        )
        if getattr(xdata, "ndim", 1) > 1:
            # scipy layout (k, M) -> points-first (M, k); see _scipy_x.
            xdata = np.asarray(xdata).T
        n_points = len(xdata)

        # Normalize initial guess (a scalar p0 is a one-parameter guess)
        if p0 is not None:
            p0 = np.atleast_1d(as_real_p0(p0))

        # Estimate number of parameters from function signature or p0
        if p0 is not None:
            n_params = len(p0)
        else:
            # Try to infer from function signature
            try:
                from nlsq.core.problem import _n_params_from_signature

                n_params = _n_params_from_signature(f)
            except Exception:
                n_params = 2  # Conservative default

        # Get processing statistics and strategy
        stats = self.estimate_requirements(n_points, n_params)

        # Determine if chunking is needed
        needs_chunking = stats.n_chunks > 1
        # The chunk combiner weights by the per-chunk covariances: they are always
        # computed and only the returned result drops pcov. One chunk skips it itself.
        compute_covariance = (
            kwargs.pop("compute_covariance", True) if needs_chunking else True
        )
        # A single chunk fails gracefully inside curve_fit; chunk slicing would
        # silently drop the unmatched tail of the longer array.
        if needs_chunking and len(ydata) != n_points:
            raise ValueError(
                f"`xdata` and `ydata` must have the same length: {n_points} vs "
                f"{len(ydata)}."
            )

        # Initialize multi-start diagnostics
        multistart_diagnostics = {
            "n_starts_configured": self.n_starts if self.multistart else 0,
            "sampler": self.sampler,
            "bypassed": False,
        }

        # Run multi-start exploration if enabled and chunking is needed
        # (for single-chunk datasets, multi-start overhead isn't worth it)
        if self.multistart and self.n_starts > 0 and needs_chunking:
            self.logger.info("Multi-start optimization enabled for chunked dataset")

            # Run multi-start exploration on full data (no subsampling)
            best_p0, exploration_diagnostics = self._run_multistart_exploration(
                f=f,
                xdata=xdata,
                ydata=ydata,
                p0=np.array(p0) if p0 is not None else None,
                bounds=bounds,
                **kwargs,
            )

            # Update p0 with best starting point
            p0 = best_p0
            multistart_diagnostics.update(exploration_diagnostics)
            multistart_diagnostics["best_starting_point"] = (
                best_p0.tolist() if hasattr(best_p0, "tolist") else list(best_p0)
            )

            self.logger.info(
                f"Using best starting point from multi-start exploration: {best_p0}",
            )
        elif self.multistart and self.n_starts == 0:
            # Multi-start enabled but n_starts=0 means skip
            multistart_diagnostics["bypassed"] = True
            multistart_diagnostics["n_starts_evaluated"] = 0
            self.logger.debug("Multi-start disabled (n_starts=0)")
        elif self.multistart and not needs_chunking:
            # Single chunk dataset - skip multi-start overhead
            multistart_diagnostics["bypassed"] = True
            multistart_diagnostics["bypass_reason"] = "single_chunk_dataset"
            self.logger.debug("Multi-start skipped for single-chunk dataset")

        # Handle datasets that fit in memory
        if stats.n_chunks == 1:
            result = self._fit_single_chunk(
                f,
                xdata,
                ydata,
                p0,
                bounds,
                method,
                solver,
                **kwargs,
            )
            if result.get("status") == -2:
                # As a chunked stop: curve_fit_large returns only (popt, pcov). Outside
                # _fit_single_chunk, whose handler would turn -W error into a failed fit.
                warnings.warn(
                    result.message, OptimizeWarning, skip_file_prefixes=_NLSQ_DIR
                )
            # Add multi-start diagnostics to result
            result["multistart_diagnostics"] = multistart_diagnostics
            return self._annotate_equivalence(result, stats.n_chunks)

        # Handle chunked processing
        # Non-blocking: a callback or model calling back in would deadlock a wait.
        if not self._chunked_fit_lock.acquire(blocking=False):
            raise RuntimeError(
                "this LargeDatasetFitter is already running a chunked fit; use one "
                "fitter per concurrent fit"
            )
        try:
            result = self._fit_chunked(
                f,
                xdata,
                ydata,
                p0,
                bounds,
                method,
                solver,
                show_progress,
                stats,
                **kwargs,
            )
        finally:
            self._chunked_fit_lock.release()

        # Add multi-start diagnostics and timing to result
        multistart_diagnostics["total_fit_time_seconds"] = (
            time.perf_counter() - fit_start_time
        )
        result["multistart_diagnostics"] = multistart_diagnostics
        if not compute_covariance:
            result["pcov"] = None

        return self._annotate_equivalence(result, stats.n_chunks)

    def _annotate_equivalence(
        self, result: OptimizeResult, n_chunks: int
    ) -> OptimizeResult:
        """Record whether the fit equals a full-batch fit (one chunk only).

        Multi-chunk results are a precision-weighted combination of per-chunk
        fits (see ``_update_parameters_convergence``), which is exact only for
        linear models with the default linear loss and no bounds, so they are
        flagged and warned about once per fit.
        """
        equivalent = n_chunks == 1
        result["equivalent_to_full_batch"] = equivalent
        if not equivalent:
            self.logger.warning(
                f"Fit used {n_chunks} chunks and is not equivalent to a "
                "full-batch fit; the combined estimate is a precision-weighted "
                "combination of per-chunk fits, exact only for linear models with "
                "the default linear loss and no bounds, and an approximation for "
                "nonlinear models, robust losses and bounded fits."
            )
        return result

    def _fit_single_chunk(
        self,
        f: Callable,
        xdata: np.ndarray,
        ydata: np.ndarray,
        p0: np.ndarray | list | None,
        bounds: tuple,
        method: str,
        solver: str,
        **kwargs,
    ) -> OptimizeResult:
        """Fit data that can be processed in a single chunk."""

        self.logger.info("Fitting dataset in single chunk")

        try:
            inner = self.curve_fit.curve_fit(
                f,
                _scipy_x(xdata),
                ydata,
                p0=p0,
                bounds=bounds,
                method=method,
                solver=solver,
                **kwargs,
            )
            popt, _pcov = inner

            # Carry the inner fit's own verdict: a max_nfev stop is not success.
            converged = bool(getattr(inner, "success", True))
            nfev = getattr(inner, "nfev", None)
            result = OptimizeResult(
                x=popt,
                success=converged,
                fun=None,  # Could compute final residuals if needed
                nfev=int(nfev) if nfev is not None else 1,
                message=(
                    "Single-chunk fit completed successfully"
                    if converged
                    else "Single-chunk fit did not converge: "
                    f"{getattr(inner, 'message', '')}"
                ),
            )
            # popt is still the best point found (curve_fit warns, not raises)
            result["nonconverged"] = not converged
            if _stopped_by_callback(inner):  # success stays curve_fit's own verdict
                result["status"] = -2
                result["message"] = str(inner.message)

            # Add covariance matrix and parameters
            result["pcov"] = _pcov
            result["popt"] = popt

            return result

        except Exception as e:
            self.logger.error(f"Single-chunk fit failed: {e}")
            result = OptimizeResult(
                x=p0 if p0 is not None else _unfitted_params(f, None),
                success=False,
                message=f"Fit failed: {e}",
            )
            # popt here is just the unfitted p0, not a real optimum -- pcov
            # must read as "not estimated" (all-inf, the convention used
            # everywhere else in this codebase, e.g. _compute_covariance's
            # singular/NaN fallback), not identity, which looks like a
            # legitimate unit-variance/zero-correlation result and could be
            # used downstream by a caller that doesn't check `.success`.
            result["popt"] = result.x
            result["pcov"] = np.full((len(result.x), len(result.x)), np.inf)
            return result

    @staticmethod
    def _chunk_precision(
        pcov_chunk: np.ndarray | None,
        n_params: int,
    ) -> np.ndarray | None:
        """Compute a usable precision (inverse-covariance) matrix for a chunk.

        Returns None when the chunk covariance is missing, wrong-shaped,
        non-finite, or not numerically positive definite (singular/indefinite).

        Parameters
        ----------
        pcov_chunk : np.ndarray | None
            Per-chunk parameter covariance from curve_fit, or None.
        n_params : int
            Expected number of parameters.

        Returns
        -------
        np.ndarray | None
            An (n_params, n_params) precision matrix, or None if unusable.
        """
        if pcov_chunk is None:
            return None
        pcov = np.asarray(pcov_chunk, dtype=float)
        if pcov.shape != (n_params, n_params):
            return None

        if not np.all(np.isfinite(pcov)):
            return None
        pcov = 0.5 * (pcov + pcov.T)
        # np.linalg.inv of a singular PSD matrix does not raise: it returns a
        # finite indefinite ~1e16+ matrix. Require numerical positive
        # definiteness so such chunks are counted and warned about instead.
        # Test the correlation-scaled matrix so the verdict does not depend on
        # the parameter units (diag(pcov) can legitimately span 1e16).
        d = np.sqrt(np.diag(pcov)) if np.all(np.diag(pcov) > 0) else None
        if d is None:
            return None
        w = np.linalg.eigvalsh(pcov / np.outer(d, d))
        if w[0] <= w[-1] / _MAX_SCALED_COND:
            return None
        prec = np.linalg.inv(pcov)
        prec = 0.5 * (prec + prec.T)
        return prec if np.all(np.isfinite(prec)) else None

    def _update_parameters_convergence(
        self,
        current_params: np.ndarray | None,
        popt_chunk: np.ndarray,
        pcov_chunk: np.ndarray | None,
        param_history: list,
        convergence_metric: float,
        chunk_idx: int,
        n_chunks: int,
        chunk_ssr: float | None = None,
        chunk_n: int = 0,
        chunk_grad: np.ndarray | None = None,
    ) -> tuple[np.ndarray, list, float, bool]:
        """Combine the chunk fit into the full-dataset precision-weighted estimate.

        Each chunk yields an estimate ``theta_k`` with covariance ``C_k``. The
        full-dataset estimate is the precision-weighted (BLUE/GLS) combination
        ``theta = (sum_k C_k^{-1})^{-1} (sum_k C_k^{-1} theta_k)``, which equals
        the exact full-batch least-squares solution for a linear model under the
        default linear loss and is the standard Laplace approximation for a nonlinear
        model or a robust loss (so chunked != full-batch in general there). The ``C_k`` must be *unscaled*
        (``absolute_sigma=True``): a covariance rescaled by each chunk's own
        residual variance would over-weight low-residual chunks. The pooled
        residual variance is applied once to the combined covariance instead
        (see ``_compute_covariance_from_history``). This replaces the old
        "last chunk wins" overwrite, which discarded every chunk but the last.

        When a chunk has no usable covariance, it contributes no information to
        the precision-weighted accumulators; until the first usable covariance
        arrives the latest chunk fit is used as the running estimate (never the
        initial guess, which would silently discard every fitted chunk). No
        early stopping is done: all chunks are processed so the full dataset
        informs the result.

        Parameters
        ----------
        current_params : np.ndarray | None
            Running combined estimate (None on first chunk).
        popt_chunk : np.ndarray
            Newly fitted parameters from current chunk.
        pcov_chunk : np.ndarray | None
            Covariance of the current chunk fit, or None.
        param_history : list
            List of combined estimates from previous chunks.
        convergence_metric : float
            Current convergence metric value.
        chunk_idx : int
            Index of current chunk (0-based).
        n_chunks : int
            Total number of chunks.
        chunk_ssr : float | None
            Chunk's (sigma-weighted) sum of squared residuals at
            ``popt_chunk``, used for the pooled residual variance.
        chunk_n : int
            Number of points behind ``chunk_ssr``.
        chunk_grad : np.ndarray | None
            Gradient ``J^T r`` of ``chunk_ssr / 2`` at ``popt_chunk``; nonzero
            when the chunk optimum sits on a bound. None counts as zero.

        Returns
        -------
        tuple
            (updated_params, updated_history, new_convergence_metric, should_stop)
        """
        popt_chunk = np.asarray(popt_chunk, dtype=float)
        n_params = len(popt_chunk)

        # Accumulate this chunk's information (inverse covariance).
        prec = self._chunk_precision(pcov_chunk, n_params)
        if prec is None:
            self._n_unusable_cov_chunks += 1
        else:
            contrib_vec = prec @ popt_chunk
            if self._accum_information is None:
                self._accum_information = prec.copy()
                self._accum_info_vector = contrib_vec.copy()
            else:
                self._accum_information = self._accum_information + prec
                self._accum_info_vector = self._accum_info_vector + contrib_vec
            if chunk_ssr is not None and not self._absolute_sigma:
                # Kept per chunk (not folded into running totals) so the pooled
                # SSR can use the subtraction-free form in _pooled_variance, which
                # absolute_sigma never reads (it would retain one p x p matrix per chunk).
                grad = None
                if chunk_grad is not None:
                    grad = np.array(chunk_grad, dtype=float)
                self._accum_chunks.append(
                    _ChunkFit(popt_chunk.copy(), prec, chunk_ssr, grad)
                )
                self._accum_n += chunk_n

        # Combined full-dataset estimate from all usable chunks so far.
        if self._accum_information is not None:
            try:
                combined = np.linalg.solve(
                    self._accum_information,
                    self._accum_info_vector,
                )
            except np.linalg.LinAlgError:
                combined = popt_chunk.copy()
            if not np.all(np.isfinite(combined)):
                combined = popt_chunk.copy()
        else:
            # No usable covariance from any chunk yet: fall back to the latest
            # chunk fit. Using ``current_params`` here would discard every
            # fitted ``popt_chunk`` whenever a user-supplied p0 is present and
            # all successful chunks have unusable covariance (common for
            # rank-deficient / underdetermined chunks), returning p0 as a
            # "successful" fit.
            combined = popt_chunk.copy()

        # Initialize history on the first chunk.
        if current_params is None:
            return combined, [combined.copy()], np.inf, False

        previous_params = np.asarray(current_params, dtype=float)
        updated_history = [*param_history, combined.copy()]

        new_convergence_metric = convergence_metric
        if len(updated_history) > 2:
            param_change = np.linalg.norm(combined - previous_params)
            relative_change = param_change / (np.linalg.norm(combined) + 1e-10)
            new_convergence_metric = relative_change

        # No early stopping: stopping before all chunks are processed would
        # silently discard data and bias the result toward early chunks.
        return combined, updated_history, new_convergence_metric, False

    def _initialize_chunked_fit_state(
        self,
        p0: np.ndarray | list | None,
        show_progress: bool,
        stats: DatasetStats,
    ) -> tuple[
        ProgressReporter | None,
        np.ndarray | None,
        list,
        list,
        float,
    ]:
        """Initialize state variables for chunked fitting.

        Parameters
        ----------
        p0 : np.ndarray | list | None
            Initial parameter guess
        show_progress : bool
            Whether to show progress updates
        stats : DatasetStats
            Dataset statistics including chunk count

        Returns
        -------
        progress : ProgressReporter | None
            Progress reporter instance or None
        current_params : np.ndarray | None
            Initial parameters
        chunk_results : list
            Empty list for accumulating chunk results
        param_history : list
            Empty list for tracking parameter evolution
        convergence_metric : float
            Initial convergence metric (infinity)
        """
        # Initialize progress reporter
        progress = (
            ProgressReporter(stats.n_chunks, self.logger) if show_progress else None
        )

        # Initialize parameters
        current_params = np.array(p0) if p0 is not None else None

        # Initialize tracking lists
        chunk_results = []
        param_history = []
        convergence_metric = np.inf

        return (
            progress,
            current_params,
            chunk_results,
            param_history,
            convergence_metric,
        )

    def _create_chunk_result(
        self,
        chunk_idx: int,
        x_chunk: np.ndarray,
        y_chunk: np.ndarray,
        chunk_duration: float,
        success: bool = True,
        popt_chunk: np.ndarray | None = None,
        is_retry: bool = False,
        error: Exception | None = None,
        current_params: np.ndarray | None = None,
    ) -> dict:
        """Create a standardized chunk result dictionary.

        Parameters
        ----------
        chunk_idx : int
            Index of the chunk
        x_chunk : np.ndarray
            Input data for this chunk
        y_chunk : np.ndarray
            Output data for this chunk
        chunk_duration : float
            Time taken to process this chunk
        success : bool
            Whether the chunk fitting succeeded
        popt_chunk : np.ndarray | None
            Fitted parameters (if successful)
        is_retry : bool
            Whether this was a retry attempt
        error : Exception | None
            Exception that occurred (if failed)
        current_params : np.ndarray | None
            Current parameter estimates (for failure diagnostics)

        Returns
        -------
        dict
            Standardized chunk result with metadata
        """
        # Base result structure
        result = {
            "chunk_idx": chunk_idx,
            "n_points": len(x_chunk),
            "success": success,
            "timestamp": time.time(),
            "duration": chunk_duration,
        }

        if success:
            # Success case
            result["parameters"] = popt_chunk
            if is_retry:
                result["retry"] = True

            # Add diagnostics if enabled (5-10% performance gain when disabled)
            if self.config.save_diagnostics:
                result["data_stats"] = self._compute_chunk_stats(x_chunk, y_chunk)
        else:
            # Failure case
            result["error"] = str(error)
            result["error_type"] = type(error).__name__
            result["initial_params"] = (
                current_params.tolist() if current_params is not None else None
            )
            # Always compute detailed stats for failed chunks (debugging critical)
            result["data_stats"] = self._compute_failed_chunk_stats(x_chunk, y_chunk)

        return result

    def _retry_failed_chunk(
        self,
        f: Callable,
        x_chunk: np.ndarray,
        y_chunk: np.ndarray,
        chunk_idx: int,
        chunk_start_time: float,
        chunk_times: list,
        current_params: np.ndarray | None,
        initial_error: Exception,
        bounds: tuple,
        method: str,
        solver: str,
        valid_length: int | None = None,
        **kwargs,
    ) -> tuple[dict, np.ndarray | None]:
        """Retry a failed chunk with perturbed parameters.

        Parameters
        ----------
        f : Callable
            Model function
        x_chunk : np.ndarray
            Input data for this chunk (may be zero-padded to a
            DataChunker bucket boundary)
        y_chunk : np.ndarray
            Output data for this chunk (may be zero-padded)
        chunk_idx : int
            Index of the chunk
        chunk_start_time : float
            Start time of chunk processing
        chunk_times : list
            List to append chunk duration to
        current_params : np.ndarray | None
            Current parameter estimates
        initial_error : Exception
            The exception that caused the initial failure
        bounds : tuple
            Parameter bounds
        method : str
            Optimization method
        solver : str
            Solver type
        valid_length : int | None
            Number of real (non-padding) points at the start
            of x_chunk/y_chunk. Required to avoid fitting the retry
            against DataChunker's zero-padding. Defaults to the full
            chunk length when not provided.
        **kwargs
            Additional curve_fit arguments.

        Returns
        -------
        tuple
            (chunk_result dict, raw retry popt or None). On success,
            chunk_result also carries "pcov_chunk" so the caller can fold
            this chunk into its precision-weighted accumulator the same
            way every other successful chunk does.
        """
        if valid_length is None:
            valid_length = len(x_chunk)
        x_valid = x_chunk[:valid_length]
        y_valid = y_chunk[:valid_length]
        # Only retry if we have current parameter estimates
        if current_params is None:
            chunk_duration = time.perf_counter() - chunk_start_time
            chunk_times.append(chunk_duration)
            chunk_result = self._create_chunk_result(
                chunk_idx=chunk_idx,
                x_chunk=x_valid,
                y_chunk=y_valid,
                chunk_duration=chunk_duration,
                success=False,
                error=initial_error,
                current_params=current_params,
            )
            return chunk_result, None

        # Attempt retry with perturbed parameters
        try:
            self.logger.info(f"Retrying chunk {chunk_idx} with current parameters")
            # Add small perturbation to avoid local minima
            perturbed_params = current_params * (
                1
                + 0.01
                * np.random.default_rng(chunk_idx).standard_normal(len(current_params))
            )
            retry_res = self.curve_fit.curve_fit(
                f,
                _scipy_x(x_valid),
                y_valid,
                p0=perturbed_params,
                bounds=bounds,
                method=method,
                solver=solver,
                **kwargs,
            )
            if _stopped_by_callback(retry_res):
                chunk_times.append(time.perf_counter() - chunk_start_time)
                return self._stopped_chunk_result(
                    chunk_idx, x_valid, y_valid, chunk_times[-1], retry_res
                ), None
            if not getattr(retry_res, "success", True):
                # Same rule as the main path: a max_nfev stop is not success,
                # so its popt must not be folded into the GLS accumulator.
                raise _ChunkNotConverged(
                    f"retry did not converge: {getattr(retry_res, 'message', '')}"
                )
            popt_chunk, pcov_chunk = retry_res

            chunk_duration = time.perf_counter() - chunk_start_time
            chunk_times.append(chunk_duration)

            chunk_result = self._create_chunk_result(
                chunk_idx=chunk_idx,
                x_chunk=x_valid,
                y_chunk=y_valid,
                chunk_duration=chunk_duration,
                success=True,
                popt_chunk=popt_chunk,
                is_retry=True,
            )
            # Stash the retry's own covariance so the caller can fold this
            # chunk into the same precision-weighted accumulator every
            # other successful chunk goes through (_update_parameters_
            # convergence), instead of it being silently dropped once
            # _accum_information has started accumulating.
            chunk_result["pcov_chunk"] = pcov_chunk
            chunk_result["ssr_chunk"] = self._chunk_ssr(
                f,
                x_valid,
                y_valid,
                popt_chunk,
                kwargs.get("sigma"),
                kwargs.get("loss", "linear"),
                kwargs.get("f_scale", 1.0),
            )
            chunk_result["n_chunk"] = _weighted_rows(kwargs.get("sigma"), len(y_valid))
            chunk_result["grad_chunk"] = getattr(retry_res, "grad", None)

            return chunk_result, popt_chunk

        except Exception as retry_e:
            # Retry also failed
            self.logger.warning(f"Retry for chunk {chunk_idx} also failed: {retry_e}")
            chunk_duration = time.perf_counter() - chunk_start_time
            chunk_times.append(chunk_duration)

            chunk_result = self._create_chunk_result(
                chunk_idx=chunk_idx,
                x_chunk=x_valid,
                y_chunk=y_valid,
                chunk_duration=chunk_duration,
                success=False,
                error=initial_error,
                current_params=current_params,
            )

            # None (not current_params): the caller folds non-None results into
            # the history, which would append a duplicate entry for a failed chunk.
            return chunk_result, None

    @staticmethod
    def _chunk_ssr(f, x, y, popt, sigma=None, loss="linear", f_scale=1.0) -> float:
        """``2 *`` the cost the chunk fit minimises at ``popt``: the sum of squared
        (sigma-weighted) residuals, or its robust ``loss`` counterpart (what
        ``2 * res.cost`` gives on the reuse path, and what ``curve_fit`` scales pcov by)."""
        predicted = np.asarray(model_output(f(_scipy_x(x), *popt)))
        r = np.asarray(y, dtype=float) - predicted
        if sigma is not None:
            r = r / np.asarray(sigma, dtype=float)
        if loss is None or (isinstance(loss, str) and loss == "linear"):
            return float(r @ r)
        import jax.numpy as jnp

        from nlsq.core.loss_functions import LossFunctionsJIT

        cost = LossFunctionsJIT().get_loss_function(loss)(
            jnp.asarray(r), f_scale, cost_only=True
        )
        return 2.0 * float(cost)

    def _create_failure_summary(
        self,
        chunk_results: list,
        chunk_times: list,
    ) -> dict:
        """Create comprehensive failure summary for diagnostics.

        Parameters
        ----------
        chunk_results : list
            List of all chunk result dictionaries
        chunk_times : list
            List of chunk processing durations

        Returns
        -------
        dict
            Failure summary with error types, timing stats, and common errors
        """
        failed_chunks = [r for r in chunk_results if not r.get("success", False)]

        failure_summary = {
            "total_failures": len(failed_chunks),
            "failure_rate": len(failed_chunks) / len(chunk_results)
            if chunk_results
            else 0.0,
            "failed_chunk_indices": [r["chunk_idx"] for r in failed_chunks],
            "error_types": {},
            "common_errors": [],
            "timing_stats": {
                "mean_chunk_time": float(np.mean(chunk_times)) if chunk_times else 0.0,
                "median_chunk_time": float(np.median(chunk_times))
                if chunk_times
                else 0.0,
                "failed_chunk_times": [r.get("duration", 0.0) for r in failed_chunks],
                "mean_failed_chunk_time": float(
                    np.mean([r.get("duration", 0.0) for r in failed_chunks]),
                )
                if failed_chunks
                else 0.0,
            },
        }

        # Aggregate error types
        for failed_chunk in failed_chunks:
            error_type = failed_chunk.get("error_type", "Unknown")
            failure_summary["error_types"][error_type] = (
                failure_summary["error_types"].get(error_type, 0) + 1
            )

        # Identify most common errors (top 3)
        if failure_summary["error_types"]:
            sorted_errors = sorted(
                failure_summary["error_types"].items(),
                key=lambda x: x[1],
                reverse=True,
            )
            failure_summary["common_errors"] = [
                {"type": err_type, "count": count}
                for err_type, count in sorted_errors[:3]
            ]

        return failure_summary

    @staticmethod
    def _require_valid_sigma(
        kwargs: dict, sigma: np.ndarray, xdata: np.ndarray, ydata: np.ndarray
    ) -> None:
        # Otherwise only the chunk holding the bad entry fails (and is dropped
        # while above min_success_rate), silently discarding its data.
        if sigma.ndim != 1:
            return  # 2-D covariance sigma gets its own, clearer error below
        if kwargs.get("nan_policy") == "omit":
            valid_x = np.isfinite(xdata).reshape(len(xdata), -1).all(axis=1)
            sigma = sigma[valid_x & np.isfinite(ydata) & np.isfinite(sigma)]
        check_sigma_values(
            sigma,
            require_finite=(
                kwargs.get("nan_policy") != "omit"
                and kwargs.get("check_finite") is not False
            ),
        )

    @staticmethod
    def _require_finite(kwargs: dict, xdata: np.ndarray, ydata: np.ndarray) -> None:
        # Otherwise a bad chunk is dropped (while above min_success_rate) and
        # the fit still reports success.
        # check_finite=False is an explicit opt-out (failed chunks are dropped
        # with a warning), but an explicit nan_policy="raise" must still raise.
        if (
            kwargs.get("nan_policy") != "omit"
            # curve_fit's own default is check_finite=True, so a missing key is
            # not an opt-out (only an explicit False is).
            and (
                kwargs.get("check_finite") is not False
                or kwargs.get("nan_policy") == "raise"
            )
            and not (np.isfinite(xdata).all() and np.isfinite(ydata).all())
        ):
            raise ValueError("x and y must be finite (found NaN or inf)")

    def _warn_if_bounded(self, bounds: tuple | None) -> bool:
        """Return True (and warn) when any bound is finite.

        The precision-weighted chunk combination ignores bounds, so the caller
        clips the combined estimate; that is only approximate for bounded fits.
        """
        active = bounds is not None and any(
            np.any(np.isfinite(np.asarray(b, dtype=float))) for b in bounds
        )
        if active:
            self.logger.warning(
                "Chunked fitting combines per-chunk optima by precision "
                "weighting, which ignores parameter bounds; the combined "
                "estimate is clipped into the bounds and is only approximate "
                "for bounded fits. Use the hybrid streaming optimizer for "
                "exact bounded results.",
            )
        return active

    def _pooled_variance(
        self, pcov: np.ndarray, center: np.ndarray | None = None
    ) -> float:
        """Pooled residual variance ``SSR_total / (n - p)`` for ``pcov``.

        ``SSR_total`` is evaluated at ``center`` (the returned estimate, which a
        bounded fit clips away from the unconstrained GLS combination); ``None``
        uses the GLS combination. Each chunk's SSR is expanded to second order
        about its own fit, ``SSR_k + 2 d.g_k + d' H_k d``: exact for a linear
        model under the linear loss, and a Gauss-Newton approximation for a
        nonlinear model or a robust loss.

        Matches ``curve_fit(absolute_sigma=False)`` semantics. Returns 1.0 when
        the caller asked for ``absolute_sigma=True`` (chunks are fitted
        unscaled, see ``_update_parameters_convergence``). Returns ``inf`` when
        ``n <= p`` (no residual degrees of freedom, as SciPy does), after a
        warning.
        """
        n = self._accum_n
        p = pcov.shape[0]
        if self._absolute_sigma:
            return 1.0
        if n <= p:
            self.logger.warning(
                f"Only {n} residual points for {p} parameters: the covariance "
                "cannot be scaled by the residual variance and is reported as inf.",
            )
            return float("inf")
        # SSR_total(theta) = sum_k [SSR_k + 2 g_k' d_k + d_k' H_k d_k] with
        # d_k = theta - theta_k and H_k = C_k^-1 (the unscaled chunk precision).
        # g_k vanishes only at an unconstrained optimum, not on an active bound.
        # Shifts about theta_k, unlike the expanded form
        # (sum theta_k' H_k theta_k - b' A^-1 b), do not cancel catastrophically
        # when |theta| is large relative to its uncertainty.
        theta = pcov @ self._accum_info_vector
        if center is not None:
            center = np.asarray(center, dtype=float)
            if center.shape == theta.shape and np.all(np.isfinite(center)):
                theta = center
        ssr = 0.0
        for theta_k, prec_k, ssr_k, grad_k in self._accum_chunks:
            d = theta - theta_k
            shift = max(float(d @ prec_k @ d), 0.0)
            if grad_k is not None:
                shift += 2.0 * float(grad_k @ d)
            ssr += max(ssr_k + shift, 0.0)  # a sum of squares
        return ssr / (n - p)

    def _compute_covariance_from_history(
        self,
        param_history: list,
        current_params: np.ndarray,
    ) -> np.ndarray:
        """Compute the final covariance matrix for a chunked fit.

        Prefers the precision-weighted GLS covariance
        ``(sum_k C_k^{-1})^{-1}`` accumulated in ``self._accum_information``
        during ``_update_parameters_convergence`` -- the same accumulator
        that already determines the final *parameters* -- so the reported
        uncertainty is consistent with how the parameters were actually
        combined, rather than a cruder proxy from parameter-history variance.

        ``_accum_information`` is a sum of per-chunk PSD precision matrices,
        so it is essentially never exactly singular (that would require every
        chunk to be singular in the same direction) -- the realistic failure
        mode is instead a high condition number, which np.linalg.inv "solves"
        without error, returning finite but numerically meaningless entries.
        A plain finiteness check would silently accept that confident-looking
        garbage, so this also gates on condition number, using the 1e12
        threshold of NumericalStabilityGuard and the same symmetrize step as
        ``_chunk_precision``.

        Parameters
        ----------
        param_history : list
            List of parameter estimates from previous chunks
        current_params : np.ndarray
            Final parameter estimates

        Returns
        -------
        np.ndarray
            Covariance matrix
        """
        accum_information = self._accum_information
        if accum_information is not None:
            # Gate on the condition number after diagonal (Jacobi) scaling so
            # the check does not depend on parameter units: diag(1, 1e14) is a
            # perfectly well-posed information matrix for parameters of very
            # different scale.
            diag = np.diag(accum_information)
            if np.all(np.isfinite(diag)) and np.all(diag > 0):
                inv_d = 1.0 / np.sqrt(diag)
            else:
                inv_d = np.ones_like(diag)
            scaled = (accum_information * inv_d[:, None]) * inv_d[None, :]
            singular_values = np.linalg.svd(scaled, compute_uv=False)
            condition_number = (
                float(singular_values[0] / singular_values[-1])
                if singular_values[-1] > 0
                else np.inf
            )
            if condition_number <= _MAX_SCALED_COND:
                try:
                    with np.errstate(over="ignore", invalid="ignore"):
                        pcov = (np.linalg.inv(scaled) * inv_d[:, None]) * inv_d[None, :]
                except np.linalg.LinAlgError:
                    pcov = None
                if pcov is not None:
                    pcov = 0.5 * (pcov + pcov.T)  # symmetrize
                    if np.all(np.isfinite(pcov)):
                        scale = self._pooled_variance(pcov, current_params)
                        # inf, not pcov * inf: exact zeros would become nan
                        return (
                            np.full_like(pcov, np.inf)
                            if np.isinf(scale)
                            else pcov * scale
                        )
            self._warn_pcov_not_estimated(
                f"the accumulated information matrix is ill-conditioned or "
                f"singular (scaled condition number {condition_number:.2e} > "
                f"{_MAX_SCALED_COND:.0e})"
            )
        else:
            self._warn_pcov_not_estimated(
                "no chunk contributed a usable covariance to the "
                "precision-weighted combination"
            )
        # Not-estimated convention (all-inf), never a proxy built from how far
        # the running estimates moved or from |p|: those are not estimator
        # covariances and would look like confident uncertainties.
        return np.full((len(current_params), len(current_params)), np.inf)

    @staticmethod
    def _warn_pcov_not_estimated(reason: str) -> None:
        warnings.warn(
            f"Chunked fit covariance was not estimated ({reason}); pcov is "
            "reported as inf. Use the exact full-data solver (Auto, the "
            "curve_fit_large default) for a reliable covariance.",
            OptimizeWarning,
            skip_file_prefixes=_NLSQ_DIR,
        )

    def _finalize_chunked_results(
        self,
        current_params: np.ndarray,
        chunk_results: list,
        param_history: list,
        success_rate: float,
        stats: DatasetStats,
        chunk_times: list,
    ) -> OptimizeResult:
        """Assemble final optimization result from chunked fitting.

        Parameters
        ----------
        current_params : np.ndarray
            Final optimized parameters
        chunk_results : list
            List of all chunk result dictionaries
        param_history : list
            History of parameter estimates across chunks
        success_rate : float
            Fraction of successful chunks
        stats : DatasetStats
            Dataset statistics including chunk count
        chunk_times : list
            Processing durations for each chunk

        Returns
        -------
        OptimizeResult
            Final optimization result with parameters, covariance, and diagnostics
        """
        # Log completion
        self.logger.info(f"Chunked fit completed with {success_rate:.1%} success rate")

        # Create failure summary for diagnostics
        failure_summary = self._create_failure_summary(chunk_results, chunk_times)
        if failure_summary["total_failures"]:
            n_dropped = sum(
                r.get("n_points", 0) for r in chunk_results if not r.get("success")
            )
            warnings.warn(
                f"{failure_summary['total_failures']} of {len(chunk_results)} "
                f"chunks failed and were dropped from the fit "
                f"({n_dropped} points; indices {failure_summary['failed_chunk_indices']}); "
                "the result uses the remaining data only.",
                OptimizeWarning,
                skip_file_prefixes=_NLSQ_DIR,
            )

        n_unusable = self._n_unusable_cov_chunks
        # shortcut: a rank-deficient chunk is dropped (counted and warned) rather than
        # combined through its pseudo-inverse: that is exact only for linear models and
        # was measured to yield a wrong "successful" fit for a*b*x. The exact solver
        # (the curve_fit_large default) combines chunks without this limit.
        if n_unusable:
            msg = (
                f"{n_unusable} of {stats.n_chunks} chunks had unusable covariance "
                "(not numerically positive definite (singular, indefinite or "
                "non-finite), e.g. an unidentifiable parameter) and were excluded "
                "from the precision-weighted combination. If the chunks only "
                "jointly identify every parameter, use the exact full-data "
                "solver (Auto, the curve_fit_large default)."
            )
            if self._accum_information is None:
                msg += (
                    " No chunk contributed, so the result is the LAST chunk's fit "
                    "alone and pcov is reported as inf (not estimated)."
                )
            warnings.warn(msg, OptimizeWarning, skip_file_prefixes=_NLSQ_DIR)

        # Assemble result
        result = OptimizeResult(
            x=current_params,
            # min_success_rate=0 admits an all-failed fit; that is not success.
            success=success_rate > 0,
            message=f"Chunked fit completed ({stats.n_chunks} chunks, {success_rate:.1%} success)",
        )
        result["popt"] = current_params

        # Create approximate covariance matrix from parameter history
        result["pcov"] = self._compute_covariance_from_history(
            param_history,
            current_params,
        )

        # Add diagnostic information
        result["chunk_results"] = chunk_results
        result["n_chunks"] = stats.n_chunks
        result["success_rate"] = success_rate
        result["failure_summary"] = failure_summary

        return result

    def _stopped_chunk_result(
        self,
        chunk_idx: int,
        x_chunk: np.ndarray,
        y_chunk: np.ndarray,
        chunk_duration: float,
        res,
    ) -> dict:
        """The record of a chunk fit that the user's callback stopped.

        Parameters
        ----------
        chunk_idx : int
            Index of the chunk.
        x_chunk, y_chunk : np.ndarray
            The rows the chunk fit used.
        chunk_duration : float
            Time taken by the chunk.
        res : CurveFitResult
            The stopped chunk fit (``status=-2``).

        Returns
        -------
        dict
            Chunk result with ``success=False`` and ``stopped_by_callback=True``;
            ``parameters`` is the point reached at the stop.
        """
        result = self._create_chunk_result(
            chunk_idx=chunk_idx,
            x_chunk=x_chunk,
            y_chunk=y_chunk,
            chunk_duration=chunk_duration,
            success=True,
            popt_chunk=np.asarray(res.x, dtype=float),
        )
        result.update(
            success=False,
            stopped_by_callback=True,
            message=str(getattr(res, "message", "Stopped by `callback`.")),
        )
        return result

    def _create_stopped_result(
        self,
        chunk_results: list,
        current_params: np.ndarray | None,
        param_history: list,
        stats: DatasetStats,
        chunk_times: list,
    ) -> OptimizeResult:
        """Outer result of a chunked fit cancelled by the user's callback.

        Parameters
        ----------
        chunk_results : list
            Chunk results; the last one is the stopped chunk.
        current_params : np.ndarray | None
            Combination of the converged chunks, if any.
        param_history : list
            History of parameter updates.
        stats : DatasetStats
            Dataset statistics.
        chunk_times : list
            Processing time for each chunk.

        Returns
        -------
        OptimizeResult
            ``success=False``, ``status=-2``. ``popt`` and ``pcov`` come from the
            converged chunks; with none, ``popt`` is the stopped chunk's point and
            ``pcov`` is all inf. ``success_rate`` is the converged share of all
            ``n_chunks``; ``nonconverged=True`` marks ``popt`` as a best-so-far
            point rather than a hard failure.
        """
        stopped = chunk_results[-1]
        n_done = sum(r["success"] for r in chunk_results)
        source = (
            "the result combines them only"
            if n_done
            else "popt is the point reached in the stopped chunk"
        )
        message = (
            f"{stopped['message']} Chunked fit stopped in chunk "
            f"{stopped['chunk_idx']} with {n_done} of {stats.n_chunks} chunks "
            f"completed; {source}."
        )
        warnings.warn(message, OptimizeWarning, skip_file_prefixes=_NLSQ_DIR)
        popt = current_params if n_done else stopped["parameters"]
        result = OptimizeResult(x=popt, success=False, status=-2, message=message)
        result["popt"] = popt
        result["pcov"] = (
            self._compute_covariance_from_history(param_history, popt)
            if n_done
            else np.full((len(popt), len(popt)), np.inf)
        )
        result["nonconverged"] = True
        result["chunk_results"] = chunk_results
        result["n_chunks"] = stats.n_chunks
        result["success_rate"] = n_done / stats.n_chunks
        result["failure_summary"] = self._create_failure_summary(
            chunk_results[:-1], chunk_times[:-1]
        )
        return result

    def _check_success_rate_and_create_result(
        self,
        f: Callable,
        chunk_results: list,
        current_params: np.ndarray | None,
        param_history: list,
        stats: DatasetStats,
        chunk_times: list,
    ) -> OptimizeResult:
        """Check success rate and create appropriate result (success or failure).

        Parameters
        ----------
        f : Callable
            Model function; used to build the unfitted-parameter fallback when
            too many chunks failed.
        chunk_results : list
            List of chunk processing results
        current_params : np.ndarray | None
            Final parameter estimates
        param_history : list
            History of parameter updates
        stats : DatasetStats
            Dataset statistics
        chunk_times : list
            Processing time for each chunk

        Returns
        -------
        OptimizeResult
            OptimizeResult with success or failure status based on success rate
        """
        if chunk_results[-1].get("stopped_by_callback"):
            # A user stop, not a failure rate: min_success_rate does not apply.
            return self._create_stopped_result(
                chunk_results, current_params, param_history, stats, chunk_times
            )

        # Compute final statistics
        successful_chunks = [r for r in chunk_results if r.get("success", False)]
        success_rate = len(successful_chunks) / len(chunk_results)

        if success_rate < self.config.min_success_rate:
            self.logger.error(
                f"Too many chunks failed ({success_rate:.1%} success rate, "
                f"minimum required: {self.config.min_success_rate:.1%})",
            )
            fallback = _unfitted_params(f, current_params)
            result = OptimizeResult(
                x=fallback,
                success=False,
                message=f"Chunked fit failed: {success_rate:.1%} success rate",
            )
            # Add empty popt and pcov for consistency
            result["popt"] = fallback
            # Not-estimated convention: all-inf, not identity, which would look
            # like a spuriously precise covariance.
            result["pcov"] = np.full((len(result["popt"]), len(result["popt"])), np.inf)
            # Keep the per-chunk records: they say which chunks failed and why.
            result["chunk_results"] = chunk_results
            result["n_chunks"] = stats.n_chunks
            result["success_rate"] = success_rate
            result["failure_summary"] = self._create_failure_summary(
                chunk_results, chunk_times
            )
            return result

        # Success - assemble final result
        return self._finalize_chunked_results(
            current_params=current_params,
            chunk_results=chunk_results,
            param_history=param_history,
            success_rate=success_rate,
            stats=stats,
            chunk_times=chunk_times,
        )

    def _fit_chunked(  # noqa: C901 - chunk processing, retries and aggregation
        self,
        f: Callable,
        xdata: np.ndarray,
        ydata: np.ndarray,
        p0: np.ndarray | list | None,
        bounds: tuple,
        method: str,
        solver: str,
        show_progress: bool,
        stats: DatasetStats,
        **kwargs,
    ) -> OptimizeResult:
        """Fit dataset using chunked processing with parameter refinement."""

        self.logger.info(f"Fitting dataset using {stats.n_chunks} chunks")

        # sigma is aligned with the full xdata/ydata, not any one chunk -- pop
        # it out and re-slice per chunk below instead of forwarding it whole
        # via **kwargs (which would raise a per-chunk shape mismatch).
        full_sigma = kwargs.pop("sigma", None)
        full_mask = kwargs.pop("data_mask", None)
        if full_mask is not None:
            full_mask = np.asarray(full_mask, dtype=bool)
            if full_mask.shape != (len(xdata),):
                raise ValueError("Data mask doesn't match data lengths.")
            if not full_mask.any():
                raise ValueError("Data mask excludes all data points.")

        # Validate model function shape compatibility
        self._validate_model_function(
            f, xdata, ydata, p0, bounds=bounds, row_mask=full_mask
        )
        # Chunks are fitted with absolute_sigma=True so their covariances are
        # unscaled and combine as true information; the caller's choice is
        # honoured once, on the combined covariance (_pooled_variance).
        self._absolute_sigma = bool(kwargs.pop("absolute_sigma", False))
        kwargs["absolute_sigma"] = True
        self._accum_chunks = []  # (theta_k, C_k^-1, SSR_k) per usable chunk
        self._accum_n = 0
        if full_sigma is not None:
            from nlsq.core.problem import coerce_real_sigma

            # an object column of real numbers is real weights, as on the standard route
            full_sigma = coerce_real_sigma(np.asarray(full_sigma))
            if full_sigma.ndim == 0:
                full_sigma = np.broadcast_to(full_sigma, (len(xdata),))
            if full_sigma.ndim != 1:
                # A 2-D (m, m) covariance matrix happens to satisfy the
                # length check below (len() on it equals m, same as
                # len(xdata)), but the per-chunk gather further down
                # (full_sigma[shuffle_idx[start:end]]) only handles 1-D sigma
                # correctly: it selects rows only (corrupting row/column
                # correspondence) and yields a non-square (valid_length, m)
                # array. Reject explicitly here instead of failing later
                # with a shape error that hides the real cause.
                raise ValueError(
                    "2-D covariance sigma is not supported for chunked "
                    f"large-dataset fitting (got shape {full_sigma.shape}); "
                    "pass a 1-D sigma of per-point uncertainties instead.",
                )
            if len(full_sigma) != len(xdata):
                raise ValueError(
                    f"sigma length ({len(full_sigma)}) does not match "
                    f"xdata length ({len(xdata)})",
                )
            # Validate only the retained rows: masked-out observations are never
            # fitted, so a zero sigma / NaN there must not reject the fit.
            if full_mask is None:
                self._require_valid_sigma(kwargs, full_sigma, xdata, ydata)
            else:
                self._require_valid_sigma(
                    kwargs,
                    full_sigma[full_mask],
                    np.asarray(xdata)[full_mask],
                    np.asarray(ydata)[full_mask],
                )
            # Whole-problem contract shared with every other route: a fit with no
            # weighted row at all is rejected here, so the chunk loop below may skip
            # a chunk without one (it holds no observations) instead of failing it.
            from nlsq.core.problem import reject_all_zero_weight

            reject_all_zero_weight(full_sigma, full_mask)

        # Contiguous chunking biases fits on ordered/monotonic x (each chunk
        # covers only a narrow x-window, so per-chunk local optima can land
        # on different points of a degenerate manifold for weakly-identified
        # models). Permute once (fixed seed for reproducibility) so every
        # chunk is a representative sample of the full x-range. The permutation
        # is handed to create_chunks, which gathers each chunk (and its sigma,
        # below) with the same index slice, so no shuffled full-size copies exist.
        n_points = len(xdata)
        xdata = np.asarray(xdata)
        ydata = np.asarray(ydata)
        if full_mask is None:
            self._require_finite(kwargs, xdata, ydata)
        else:
            self._require_finite(kwargs, xdata[full_mask], ydata[full_mask])
        shuffle_idx = np.random.default_rng(0).permutation(n_points)
        self.logger.debug(
            f"Shuffled {n_points} points before chunking (seed=0) to avoid "
            "biased per-chunk fits on ordered x",
        )

        chunk_bounds = DataChunker.chunk_bounds(n_points, stats.recommended_chunk_size)
        # Initialize state variables
        (
            progress,
            current_params,
            chunk_results,
            param_history,
            convergence_metric,
        ) = self._initialize_chunked_fit_state(p0, show_progress, stats)
        chunk_times = []  # Track processing time per chunk

        bounds_active = self._warn_if_bounded(bounds)

        # Precision-weighted accumulators for full-dataset parameter estimation.
        # Each chunk contributes its inverse-covariance (information) so the final
        # estimate combines ALL chunks rather than keeping the last chunk's fit.
        self._accum_information = None  # Sum_k C_k^{-1}  (n_params x n_params)
        self._accum_info_vector = None  # Sum_k C_k^{-1} theta_k  (n_params,)
        self._n_unusable_cov_chunks = 0

        # Get gc_chunk_interval from config (FR-007)
        gc_chunk_interval = self.config.gc_chunk_interval
        # B4: collect only when RSS grew by > 10% of the memory limit since the
        # last collection (an unconditional collect is ~5% of a 100M-point fit).
        gc_growth_bytes = 0.1 * self.config.memory_limit_gb * 1024**3
        gc_last_rss = _safe_rss()
        # B3 applies only to the plain-least-squares trf/lm chunk fit.
        reuse_ssr = method in (None, "trf", "lm") and _ssr_reuse_eligible(kwargs)

        # FR-006: Initialize buffer pool for chunk reuse
        xdata_arr = np.asarray(xdata)
        buffer_pool = self._get_or_create_buffer_pool(
            stats.recommended_chunk_size,
            # The pool uses one dtype for both buffers; retain y precision
            # as well (integer x with fractional y is a common input).
            dtype=np.result_type(xdata_arr.dtype, np.asarray(ydata).dtype),
            x_feature_shape=xdata_arr.shape[1:],
        )

        try:
            # Process dataset in chunks with sequential parameter refinement
            for x_chunk, y_chunk, chunk_idx, valid_length in DataChunker.create_chunks(
                xdata,
                ydata,
                stats.recommended_chunk_size,
                buffer_pool=buffer_pool,
                indices=shuffle_idx,
            ):
                chunk_start_time = time.perf_counter()
                chunk_kwargs = kwargs
                sigma_valid = None
                # Tripwire: sigma below is gathered by chunk_bounds, so the
                # chunker must have yielded exactly the same chunk span.
                start_idx, end_idx = chunk_bounds[chunk_idx]
                if valid_length != end_idx - start_idx:
                    raise RuntimeError(
                        f"chunk {chunk_idx}: valid_length {valid_length} != "
                        f"chunk_bounds span {end_idx - start_idx}"
                    )
                try:
                    # Use only valid data points (exclude zero-padding)
                    x_valid = x_chunk[:valid_length]
                    y_valid = y_chunk[:valid_length]
                    mask_valid = (
                        None
                        if full_mask is None
                        else full_mask[shuffle_idx[start_idx:end_idx]]
                    )
                    if mask_valid is not None and not mask_valid.any():
                        continue
                    if full_sigma is not None:
                        # Same shuffle_idx slice create_chunks used for x/y.
                        sigma_valid = full_sigma[
                            shuffle_idx[start_idx : start_idx + valid_length]
                        ]
                    if kwargs.get("nan_policy") == "omit":
                        from nlsq.core.problem import (
                            _finite_points,
                            _omit_nonfinite_rows,
                        )

                        finite = np.isfinite(y_valid) & _finite_points(x_valid, False)
                        if sigma_valid is not None:
                            finite &= np.isfinite(sigma_valid)
                        if not finite.any():
                            continue

                        x_valid, y_valid, sigma_valid, _, omit_mask = (
                            _omit_nonfinite_rows(
                                x_valid, y_valid, sigma_valid, x_valid.ndim, False
                            )
                        )
                        if mask_valid is not None:
                            mask_valid = mask_valid[omit_mask]
                    if mask_valid is not None:
                        if not mask_valid.any():
                            continue
                        x_valid, y_valid = x_valid[mask_valid], y_valid[mask_valid]
                        if sigma_valid is not None:
                            sigma_valid = sigma_valid[mask_valid]
                    if sigma_valid is not None:
                        if _weighted_rows(sigma_valid, len(y_valid)) == 0:
                            continue  # no weighted row: no observation, like a masked chunk
                        chunk_kwargs = {**kwargs, "sigma": sigma_valid}
                    chunk_res = self.curve_fit.curve_fit(
                        f,
                        _scipy_x(x_valid),
                        y_valid,
                        p0=current_params,
                        bounds=bounds,
                        method=method,
                        solver=solver,
                        **chunk_kwargs,
                    )
                    if _stopped_by_callback(chunk_res):
                        # A partial solve: not combined, and no further chunk runs.
                        chunk_times.append(time.perf_counter() - chunk_start_time)
                        chunk_results.append(
                            self._stopped_chunk_result(
                                chunk_idx,
                                x_valid,
                                y_valid,
                                chunk_times[-1],
                                chunk_res,
                            )
                        )
                        break
                    if not getattr(chunk_res, "success", True):
                        # A max_nfev stop is not success (as in the single-chunk
                        # path): count it as failed, don't combine its popt.
                        raise _ChunkNotConverged(
                            "chunk fit did not converge: "
                            f"{getattr(chunk_res, 'message', '')}"
                        )
                    popt_chunk, pcov_chunk = chunk_res
                    # B3: res.cost is already 0.5 * SSR at popt; re-evaluating
                    # the model on the chunk is the fallback.
                    chunk_ssr = (
                        _chunk_ssr_from_result(chunk_res, valid_length)
                        if reuse_ssr
                        else None
                    )
                    if chunk_ssr is None:
                        chunk_ssr = self._chunk_ssr(
                            f,
                            x_valid,
                            y_valid,
                            popt_chunk,
                            sigma_valid,
                            chunk_kwargs.get("loss", "linear"),
                            chunk_kwargs.get("f_scale", 1.0),
                        )

                    # Build the chunk result BEFORE accumulating: anything raising
                    # after the accumulator update would send the chunk to the
                    # retry path and fold it in a second time.
                    chunk_duration = time.perf_counter() - chunk_start_time
                    chunk_times.append(chunk_duration)

                    # Create successful chunk result. n_points/data_stats
                    # must reflect the real (valid_length) points, not the
                    # zero-padded DataChunker bucket.
                    chunk_result = self._create_chunk_result(
                        chunk_idx=chunk_idx,
                        x_chunk=x_valid,
                        y_chunk=y_valid,
                        chunk_duration=chunk_duration,
                        success=True,
                        popt_chunk=popt_chunk,
                    )

                    # Accumulate this chunk's information into the full-dataset
                    # precision-weighted estimate and check convergence.
                    (
                        current_params,
                        param_history,
                        convergence_metric,
                        should_stop,
                    ) = self._update_parameters_convergence(
                        current_params,
                        popt_chunk,
                        pcov_chunk,
                        param_history,
                        convergence_metric,
                        chunk_idx,
                        stats.n_chunks,
                        chunk_ssr=chunk_ssr,
                        chunk_n=_weighted_rows(sigma_valid, len(y_valid)),
                        chunk_grad=getattr(chunk_res, "grad", None),
                    )

                    # Early stopping if parameters converged
                    if should_stop:
                        break

                except Exception as e:
                    self.logger.warning(f"Chunk {chunk_idx} failed: {e}")
                    if isinstance(e, _ChunkNotConverged):
                        # The inner fit ran to its own stop; a retry from a
                        # perturbed start would just double the cost.
                        chunk_duration = time.perf_counter() - chunk_start_time
                        chunk_times.append(chunk_duration)
                        chunk_result = self._create_chunk_result(
                            chunk_idx=chunk_idx,
                            x_chunk=x_valid,
                            y_chunk=y_valid,
                            chunk_duration=chunk_duration,
                            success=False,
                            error=e,
                            current_params=current_params,
                        )
                        retry_params = None
                    else:
                        # Retry chunk with helper method
                        chunk_result, retry_params = self._retry_failed_chunk(
                            f=f,
                            x_chunk=x_valid,
                            y_chunk=y_valid,
                            chunk_idx=chunk_idx,
                            chunk_start_time=chunk_start_time,
                            chunk_times=chunk_times,
                            current_params=current_params,
                            initial_error=e,
                            bounds=bounds,
                            method=method,
                            solver=solver,
                            valid_length=len(y_valid),
                            **chunk_kwargs,
                        )
                    # Fold a successful retry into the same precision-weighted
                    # accumulator every other successful chunk goes through
                    # (_update_parameters_convergence), instead of only
                    # adopting it when _accum_information hasn't started yet
                    # and silently dropping it for every later chunk.
                    if retry_params is not None:
                        (
                            current_params,
                            param_history,
                            convergence_metric,
                            _should_stop,
                        ) = self._update_parameters_convergence(
                            current_params,
                            retry_params,
                            chunk_result.get("pcov_chunk"),
                            param_history,
                            convergence_metric,
                            chunk_idx,
                            stats.n_chunks,
                            chunk_ssr=chunk_result.get("ssr_chunk"),
                            chunk_n=chunk_result.get("n_chunk", 0),
                            chunk_grad=chunk_result.get("grad_chunk"),
                        )

                chunk_results.append(chunk_result)

                if progress:
                    progress.update(chunk_idx, chunk_result)
                if chunk_result.get("stopped_by_callback"):  # stopped during a retry
                    break

                # Memory cleanup - conditional based on gc_chunk_interval (FR-007)
                if chunk_idx % gc_chunk_interval == 0:
                    gc_last_rss = _collect_if_rss_grew(gc_last_rss, gc_growth_bytes)

            if current_params is not None and bounds_active:
                current_params = np.clip(
                    current_params, *(np.asarray(b, dtype=float) for b in bounds)
                )

            # Check success rate and create final result
            if not chunk_results:
                raise ValueError(
                    "No observations remain after applying mask and nan_policy"
                )
            return self._check_success_rate_and_create_result(
                f,
                chunk_results=chunk_results,
                current_params=current_params,
                param_history=param_history,
                stats=stats,
                chunk_times=chunk_times,
            )

        except Exception as e:
            self.logger.error(f"Chunked fitting failed: {e}")
            fallback = _unfitted_params(f, current_params)
            result = OptimizeResult(
                x=fallback,
                success=False,
                message=f"Chunked fit failed: {e}",
            )
            # Add empty popt and pcov for consistency
            result["popt"] = fallback
            # Not-estimated convention: all-inf, not identity, which would look
            # like a spuriously precise covariance.
            result["pcov"] = np.full((len(result["popt"]), len(result["popt"])), np.inf)
            return result

    @contextmanager
    def memory_monitor(self):
        """Context manager for monitoring memory usage during fits.

        Yields
        ------
        None
            Logs the process resident memory at entry and exit at debug level.
        """

        try:
            process = psutil.Process()
            initial_memory = process.memory_info().rss / (1024**3)  # GB
            self.logger.debug(f"Initial memory usage: {initial_memory:.2f} GB")
            yield
        finally:
            try:
                final_memory = process.memory_info().rss / (1024**3)  # GB
                memory_delta = final_memory - initial_memory
                self.logger.debug(
                    f"Final memory usage: {final_memory:.2f} GB (delta: {memory_delta:+.2f} GB)",
                )
            except Exception as e:
                # Memory monitoring is best effort - log but don't fail
                self.logger.debug(f"Memory monitoring failed (non-critical): {e}")

    def get_memory_recommendations(self, n_points: int, n_params: int) -> dict:
        """Get memory usage recommendations for a dataset.

        Parameters
        ----------
        n_points : int
            Number of data points
        n_params : int
            Number of parameters

        Returns
        -------
        dict
            Recommendations and memory analysis
        """
        stats = self.estimate_requirements(n_points, n_params)

        return {
            "dataset_stats": stats,
            "memory_limit_gb": self.config.memory_limit_gb,
            "processing_strategy": "single_chunk" if stats.n_chunks == 1 else "chunked",
            "recommendations": {
                "chunk_size": stats.recommended_chunk_size,
                "n_chunks": stats.n_chunks,
                "memory_per_point_bytes": stats.memory_per_point_bytes,
                "total_memory_estimate_gb": stats.total_memory_estimate_gb,
            },
        }


# Convenience functions
def fit_large_dataset(
    f: Callable,
    xdata: np.ndarray,
    ydata: np.ndarray,
    p0: np.ndarray | list | None = None,
    memory_limit_gb: float = 8.0,
    show_progress: bool = False,
    logger: Logger | None = None,
    # Multi-start parameters
    multistart: bool = False,
    n_starts: int = 10,
    sampler: Literal["lhs", "sobol", "halton"] = "lhs",
    **kwargs,
) -> OptimizeResult:
    """Convenience function for fitting large datasets.

    Parameters
    ----------
    f : callable
        The model function f(x, \\*params) -> y
    xdata : np.ndarray
        Independent variable data
    ydata : np.ndarray
        Dependent variable data
    p0 : array-like, optional
        Initial parameter guess
    memory_limit_gb : float, optional
        Memory limit in GB (default: 8.0)
    show_progress : bool, optional
        Whether to show progress (default: False)
    logger : logging.Logger, optional
        External logger for application integration (default: None)
    multistart : bool, optional
        Enable multi-start optimization for global search (default: False).
        When enabled, explores multiple starting points on full data
        before running the full chunked optimization.
    n_starts : int, optional
        Number of starting points for multi-start optimization (default: 10).
        Set to 0 to disable multi-start even when multistart=True.
    sampler : str, optional
        Sampling strategy for generating starting points (default: 'lhs').
        Options: 'lhs' (Latin Hypercube), 'sobol', 'halton'.
    **kwargs
        Additional arguments passed to curve_fit

    Returns
    -------
    OptimizeResult
        Optimization result. Also carries ``equivalent_to_full_batch``
        (bool): ``True`` only when the data fit in a single chunk; ``False``
        marks a precision-weighted combination of per-chunk fits that is not
        equivalent to a full-batch fit for nonlinear models.

    Examples
    --------
    >>> from nlsq.streaming.large_dataset import fit_large_dataset
    >>> import numpy as np
    >>> import jax.numpy as jnp
    >>>
    >>> # Generate large dataset
    >>> x_large = np.linspace(0, 10, 5_000_000)
    >>> y_large = 2.5 * np.exp(-1.3 * x_large) + np.random.normal(0, 0.1, len(x_large))
    >>>
    >>> # Fit with automatic memory management
    >>> result = fit_large_dataset(
    ...     lambda x, a, b: a * jnp.exp(-b * x),
    ...     x_large, y_large,
    ...     p0=[2.0, 1.0],
    ...     memory_limit_gb=4.0,
    ...     show_progress=True
    ... )
    >>> print(f"Fitted parameters: {result.popt}")
    >>> print(f"Success rate: {result.success_rate:.1%}")
    >>>
    >>> # Fit with multi-start optimization
    >>> result = fit_large_dataset(
    ...     lambda x, a, b: a * jnp.exp(-b * x),
    ...     x_large, y_large,
    ...     p0=[2.0, 1.0],
    ...     bounds=([0, 0], [10, 5]),
    ...     multistart=True,
    ...     n_starts=10,
    ...     sampler='lhs'
    ... )
    >>>
    >>> # Check failure diagnostics if some chunks failed
    >>> if result.failure_summary['total_failures'] > 0:
    ...     print(f"Failed chunks: {result.failure_summary['failed_chunk_indices']}")
    ...     print(f"Common errors: {result.failure_summary['common_errors']}")
    """
    strategy = build_large_strategy(
        "chunked",
        None,
        show_progress=show_progress,
        memory_limit_gb=memory_limit_gb,
        logger=logger,
        multistart=multistart,
        n_starts=n_starts,
        sampler=sampler,
    )
    return strategy.fit(f, xdata, ydata, p0, **kwargs)


def estimate_memory_requirements(n_points: int, n_params: int) -> DatasetStats:
    """Estimate memory requirements for a dataset.

    Parameters
    ----------
    n_points : int
        Number of data points
    n_params : int
        Number of parameters

    Returns
    -------
    DatasetStats
        Memory requirements and processing recommendations

    Examples
    --------
    >>> from nlsq.streaming.large_dataset import estimate_memory_requirements
    >>>
    >>> # Estimate requirements for 50M points, 3 parameters
    >>> stats = estimate_memory_requirements(50_000_000, 3)
    >>> print(f"Estimated memory: {stats.total_memory_estimate_gb:.2f} GB")
    >>> print(f"Recommended chunk size: {stats.recommended_chunk_size:,}")
    >>> print(f"Number of chunks: {stats.n_chunks}")
    """
    config = LDMemoryConfig()
    _, stats = MemoryEstimator.calculate_optimal_chunk_size(n_points, n_params, config)
    return stats


__all__ = [
    "ChunkBufferPool",
    "DataChunker",
    "DatasetStats",
    "GPUMemoryEstimator",
    "LDMemoryConfig",
    "LargeDatasetFitter",
    "MemoryEstimator",
    "ProgressReporter",
    "cleanup_memory",
    "estimate_memory_requirements",
    "fit_large_dataset",
    "get_cached_devices",
]
