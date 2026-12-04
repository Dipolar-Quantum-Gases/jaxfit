"""Comprehensive logging system for NLSQ package.

This module provides structured logging for monitoring package operations,
error tracking, and debugging. Key features:

- Operation tracking with unique IDs for tracing
- Structured logging with consistent formats
- Performance metrics and timing
- Memory usage monitoring
- Error context with actionable suggestions

Environment Variables
---------------------
NLSQ_DEBUG : str
    Set to "1" to enable debug mode with detailed logging
NLSQ_VERBOSE : str
    Set to "1" to enable verbose mode (INFO level)
NLSQ_LOG_DIR : str
    Directory for debug log files (default: current directory)
NLSQ_TRACE_JAX : str
    Set to "1" to trace JAX compilation events
NLSQ_SAVE_ITERATIONS : str
    Directory to save optimization iteration history. A boolean flag value
    (1/true/yes) enables recording and saves into NLSQ_LOG_DIR (default: ".")

Example
-------
>>> from nlsq.utils.logging import get_logger
>>> logger = get_logger("my_module")
>>> with logger.operation("curve_fit", n_points=1000, n_params=3):
...     # Your fitting code here
...     logger.info("Fitting completed successfully")
"""

import logging
import os
import sys
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager
from datetime import datetime
from enum import IntEnum
from pathlib import Path
from threading import local
from typing import Any

import numpy as np

_MISSING = object()  # marks an absent history field


def _format_range(a: Any, spec: str) -> str:
    """``[min, max]`` of ``a`` (``empty`` for no elements) in format ``spec``."""
    a = np.asarray(a)
    if a.size == 0:
        return "empty"
    return f"[{np.min(a):{spec}}, {np.max(a):{spec}}]"


class LogLevel(IntEnum):
    """Custom log levels for NLSQ."""

    DEBUG = logging.DEBUG  # 10
    INFO = logging.INFO  # 20
    PERFORMANCE = 25  # Custom level for performance logs
    WARNING = logging.WARNING  # 30
    ERROR = logging.ERROR  # 40
    CRITICAL = logging.CRITICAL  # 50


# Thread-local storage for operation context
_context = local()


def _get_operation_id() -> str | None:
    """Get current operation ID from thread-local context."""
    return getattr(_context, "operation_id", None)


def _format_kwargs(kwargs: dict[str, Any]) -> str:
    """Format kwargs for log message, handling special types."""
    parts = []
    for k, v in kwargs.items():
        if isinstance(v, float):
            if abs(v) < 1e-3 or abs(v) > 1e4:
                parts.append(f"{k}={v:.4e}")
            else:
                parts.append(f"{k}={v:.4f}")
        elif isinstance(v, np.floating):
            fv = float(v)
            parts.append(f"{k}={fv:.6g}")
        elif isinstance(v, (list, tuple)) and len(v) > 5:
            parts.append(f"{k}=[{len(v)} items]")
        elif isinstance(v, np.ndarray):
            parts.append(f"{k}=array{v.shape}")
        else:
            parts.append(f"{k}={v}")
    return " | ".join(parts)


def _save_iterations_setting() -> str | None:
    """Return NLSQ_SAVE_ITERATIONS, or None when unset or explicitly disabled."""
    val = os.getenv("NLSQ_SAVE_ITERATIONS")
    if val is None or val.strip().lower() in ("", "0", "false", "no", "off"):
        return None
    return val


class _History(deque):
    """Bounded iteration history that counts the entries it had to drop."""

    dropped = 0

    def append(self, item):
        if self.maxlen is not None and len(self) == self.maxlen:
            self.dropped += 1
        super().append(item)

    def clear(self):
        super().clear()
        self.dropped = 0


class _StderrUnlessRootConfigured(logging.StreamHandler):
    """Console handler that stands down once the application configures logging.

    Records propagate to the root logger, so an app calling
    ``logging.basicConfig()`` after ``import nlsq`` would otherwise see every
    line twice.
    """

    def emit(self, record: logging.LogRecord) -> None:
        if logging.getLogger().handlers:
            return
        super().emit(record)


class NLSQLogger:
    """Comprehensive logger for NLSQ optimization routines.

    Features:
    - Operation tracking with unique IDs
    - Structured logging with consistent formats
    - Performance tracking and timing
    - Memory usage monitoring
    - JAX compilation event logging
    - Debug mode with detailed tracing

    Examples
    --------
    >>> logger = NLSQLogger("curve_fit")
    >>> with logger.operation("fit", dataset_size=10000):
    ...     logger.info("Starting optimization")
    ...     # ... fitting code ...
    ...     logger.fit_complete(iterations=50, final_cost=1.2e-6)
    """

    def __init__(self, name: str, level: int | LogLevel | None = None):
        """Initialize NLSQ logger.

        Parameters
        ----------
        name : str
            Logger name, typically the module name
        level : int | LogLevel | None
            Initial logging level. None (default) means WARNING, or INFO when
            NLSQ_VERBOSE=1. NLSQ_DEBUG=1 always forces DEBUG.
        """
        self.name = f"nlsq.{name}" if not name.startswith("nlsq.") else name
        self.logger = logging.getLogger(self.name)

        # Library default is quiet: INFO records would otherwise reach any
        # root handler the application installs (e.g. logging.basicConfig()).
        if os.getenv("NLSQ_DEBUG", "0").strip().lower() in {"1", "true", "yes", "on"}:
            level = LogLevel.DEBUG
        elif level is None:
            verbose = os.getenv("NLSQ_VERBOSE", "0") == "1"
            level = LogLevel.INFO if verbose else LogLevel.WARNING

        self.logger.setLevel(level)

        # Performance tracking
        self.timers: dict[str, float] = {}

        # Optimization tracking: one history per thread (a fit runs in one
        # thread), so concurrent fits sharing this logger do not clear or save
        # each other's iterations.
        self._history_tls = threading.local()

        # Register custom log level
        if not hasattr(logging, "PERFORMANCE"):
            logging.addLevelName(LogLevel.PERFORMANCE, "PERFORMANCE")

        # Shared handlers on the root 'nlsq' logger
        self._setup_global_handlers()

    @property
    def optimization_history(self) -> deque[dict[str, Any]]:
        """Iteration history of the calling thread.

        The history is per thread (a fit runs in one thread): read or save it
        from the thread that ran the fit.

        Returns
        -------
        deque[dict[str, Any]]
            The calling thread's history; created empty (``maxlen=10000``) on
            first access from a thread.
        """
        hist = getattr(self._history_tls, "history", None)
        if hist is None:
            hist = self._history_tls.history = _History(maxlen=10000)
        return hist

    @optimization_history.setter
    def optimization_history(self, value) -> None:
        self._history_tls.history = value

    def _setup_global_handlers(self, force: bool = False):
        """Setup shared handlers on the root 'nlsq' logger.

        First initialisation stands down if the application already attached
        handlers to 'nlsq'. ``force`` (used by ``enable_debug_mode``) re-creates
        NLSQ's own handlers regardless, leaving the application's in place.
        """
        root_nlsq = logging.getLogger("nlsq")

        if force:
            if any(getattr(h, "_nlsq_owned", False) for h in root_nlsq.handlers):
                return  # already has NLSQ's handlers: never duplicate them
        elif getattr(root_nlsq, "_nlsq_initialized", False) or root_nlsq.handlers:
            return

        # Console handler on stderr: stdout is reserved for program output
        # (e.g. `nlsq fit --stdout` JSON). Skipped when the application has
        # configured the root logger, since records propagate there and would
        # otherwise print twice.
        console_handler = _StderrUnlessRootConfigured(sys.stderr)

        # Check modes
        debug_mode = os.getenv("NLSQ_DEBUG", "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        verbose_mode = os.getenv("NLSQ_VERBOSE", "0") == "1"

        if debug_mode:
            console_handler.setLevel(logging.DEBUG)
            formatter = logging.Formatter(
                "%(asctime)s [%(levelname)s] %(name)s:%(lineno)d - %(message)s",
                datefmt="%H:%M:%S",
            )
        elif verbose_mode:
            console_handler.setLevel(logging.INFO)
            formatter = logging.Formatter("[%(levelname)s] %(name)s - %(message)s")
        else:
            console_handler.setLevel(logging.WARNING)
            formatter = logging.Formatter("[%(levelname)s] %(message)s")

        console_handler.setFormatter(formatter)
        console_handler._nlsq_owned = True  # type: ignore[attr-defined]
        if not logging.getLogger().handlers:
            root_nlsq.addHandler(console_handler)

        # Optional file handler for debug mode
        if debug_mode:
            log_dir = Path(os.getenv("NLSQ_LOG_DIR", "."))
            # Use a more specific timestamp or process ID to avoid collisions
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_file = log_dir / f"nlsq_debug_{timestamp}.log"
            try:
                log_dir.mkdir(parents=True, exist_ok=True)
                file_handler = logging.FileHandler(log_file)
            except OSError as e:
                # Import must not fail because the log dir is unwritable.
                root_nlsq.warning(f"NLSQ_DEBUG file log disabled: {e}")
            else:
                file_handler.setLevel(logging.DEBUG)
                file_formatter = logging.Formatter(
                    "%(asctime)s [%(levelname)s] %(name)s:%(funcName)s:%(lineno)d - %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S",
                )
                file_handler.setFormatter(file_formatter)
                file_handler._nlsq_owned = True  # type: ignore[attr-defined]
                root_nlsq.addHandler(file_handler)

                # Log this only once
                root_nlsq.info(f"Debug logging enabled (Session): {log_file}")

        root_nlsq._nlsq_initialized = True  # type: ignore[attr-defined]
        root_nlsq.propagate = True

        # Ensure individual logger propagates (standard, but explicit here)
        self.logger.propagate = True

    def _format_message(self, message: str, **kwargs) -> str:
        """Format message with operation context and kwargs."""
        parts = [message]

        # Add operation ID if present
        op_id = _get_operation_id()
        if op_id:
            parts.insert(0, f"[op:{op_id[:8]}]")

        # Add structured kwargs
        if kwargs:
            parts.append(_format_kwargs(kwargs))

        return " ".join(parts)

    def debug(self, message: str, **kwargs):
        """Log debug message with optional structured data.

        Parameters
        ----------
        message : str
            Message text.
        **kwargs
            Structured key/value data appended to the message.
        """
        if self.logger.isEnabledFor(logging.DEBUG):
            self.logger.debug(self._format_message(message, **kwargs))

    def info(self, message: str, **kwargs):
        """Log info message with optional structured data.

        Parameters
        ----------
        message : str
            Message text.
        **kwargs
            Structured key/value data appended to the message.
        """
        if self.logger.isEnabledFor(logging.INFO):
            self.logger.info(self._format_message(message, **kwargs))

    def warning(self, message: str, exc_info: bool = False, **kwargs):
        """Log warning message with optional structured data.

        Parameters
        ----------
        message : str
            Message text.
        exc_info : bool, optional
            Attach the current exception information. Default is False.
        **kwargs
            Structured key/value data appended to the message.
        """
        if self.logger.isEnabledFor(logging.WARNING):
            self.logger.warning(
                self._format_message(message, **kwargs),
                exc_info=exc_info,
            )

    def error(self, message: str, exc_info: bool = False, **kwargs):
        """Log error message with optional exception info.

        Parameters
        ----------
        message : str
            Message text.
        exc_info : bool, optional
            Attach the current exception information. Default is False.
        **kwargs
            Structured key/value data appended to the message.
        """
        self.logger.error(self._format_message(message, **kwargs), exc_info=exc_info)

    def critical(self, message: str, exc_info: bool = True, **kwargs):
        """Log critical error with exception info.

        Parameters
        ----------
        message : str
            Message text.
        exc_info : bool, optional
            Attach the current exception information. Default is True.
        **kwargs
            Structured key/value data appended to the message.
        """
        self.logger.critical(self._format_message(message, **kwargs), exc_info=exc_info)

    def performance(self, message: str, **kwargs):
        """Log performance-related message.

        Parameters
        ----------
        message : str
            Message text.
        **kwargs
            Structured key/value data appended to the message.
        """
        if not self.logger.isEnabledFor(LogLevel.PERFORMANCE):
            return
        self.logger.log(LogLevel.PERFORMANCE, self._format_message(message, **kwargs))

    @contextmanager
    def operation(self, name: str, **context):
        """Context manager for tracking operations with unique IDs.

        Provides operation-level context for all log messages within the block,
        including timing and memory usage tracking.

        Parameters
        ----------
        name : str
            Name of the operation (e.g., "curve_fit", "jacobian")
        **context
            Additional context to log (e.g., n_points, n_params)

        Yields
        ------
        str
            The operation ID (a UUID hex string) attached to log messages
            inside the block.

        Examples
        --------
        >>> with logger.operation("curve_fit", n_points=10000, n_params=5):
        ...     # All logs within this block include operation context
        ...     logger.info("Starting optimization")
        """
        op_id = uuid.uuid4().hex
        # Per-thread stack: operations may interleave (e.g. generator-based),
        # so on exit drop this id and fall back to the newest still-open one.
        stack = _context.__dict__.setdefault("op_stack", [])
        stack.append(op_id)
        _context.operation_id = op_id
        start_time = time.perf_counter()

        # Log operation start
        context_str = _format_kwargs(context) if context else ""
        self.info(f"START {name} | {context_str}" if context_str else f"START {name}")

        try:
            yield op_id
        except Exception as e:
            elapsed = time.perf_counter() - start_time
            self.error(
                f"FAILED {name} after {elapsed:.3f}s: {type(e).__name__}: {e}",
                exc_info=True,
            )
            raise
        finally:
            elapsed = time.perf_counter() - start_time
            self.timers[f"{name}_{op_id[:8]}"] = elapsed
            # Cap timers dict to prevent unbounded growth
            if len(self.timers) > 10_000:
                # Remove oldest entries (first inserted)
                keys = list(self.timers)
                for k in keys[: len(keys) // 2]:
                    self.timers.pop(k, None)  # another thread may have removed it
            self.info(f"END {name}", elapsed=f"{elapsed:.3f}s")
            if op_id in stack:
                stack.remove(op_id)
            _context.operation_id = stack[-1] if stack else None

    def fit_start(
        self,
        n_points: int,
        n_params: int,
        method: str = "trf",
        bounds: str = "none",
        **kwargs,
    ):
        """Log the start of a fitting operation.

        Parameters
        ----------
        n_points : int
            Number of data points
        n_params : int
            Number of parameters to fit
        method : str
            Optimization method
        bounds : str
            Bounds type ("none", "bounded", "semi-bounded")
        **kwargs
            Extra key-value pairs added to the log record.
        """
        self.info(
            "Fit started",
            n_points=n_points,
            n_params=n_params,
            method=method,
            bounds=bounds,
            **kwargs,
        )

    def fit_complete(
        self,
        success: bool = True,
        iterations: int | None = None,
        final_cost: float | None = None,
        termination: str | None = None,
        **kwargs,
    ):
        """Log completion of a fitting operation.

        Parameters
        ----------
        success : bool
            Whether the fit converged successfully
        iterations : int, optional
            Number of iterations taken
        final_cost : float, optional
            Final cost/residual value
        termination : str, optional
            Termination reason
        **kwargs
            Extra key-value pairs added to the log record.
        """
        status = "SUCCESS" if success else "FAILED"
        metrics: dict[str, str | int | float] = {"status": status}
        if iterations is not None:
            metrics["iterations"] = iterations
        if final_cost is not None:
            metrics["final_cost"] = final_cost
        if termination:
            metrics["termination"] = termination
        metrics.update(kwargs)

        if success:
            self.info("Fit complete", **metrics)
        else:
            self.warning("Fit incomplete", **metrics)

    def records_iterations(self) -> bool:
        """True when per-iteration metrics are kept: PERFORMANCE level or
        NLSQ_SAVE_ITERATIONS set.

        Returns
        -------
        bool
            ``True`` if the logger is enabled for the PERFORMANCE level or the
            ``NLSQ_SAVE_ITERATIONS`` setting is truthy.
        """
        return self.logger.isEnabledFor(LogLevel.PERFORMANCE) or bool(
            _save_iterations_setting()
        )

    def optimization_step(
        self,
        iteration: int,
        cost: float,
        gradient_norm: float | None = None,
        step_size: float | None = None,
        nfev: int | None = None,
        **kwargs,
    ):
        """Log optimization iteration details.

        Parameters
        ----------
        iteration : int
            Current iteration number
        cost : float
            Current cost/loss value
        gradient_norm : float, optional
            Norm of the gradient
        step_size : float, optional
            Size of the step taken
        nfev : int, optional
            Number of function evaluations
        **kwargs
            Additional metrics to log
        """
        # OPT-17: Guard to prevent unnecessary work when logging is disabled
        # This avoids building metrics dict and history append when not logging
        # NLSQ_SAVE_ITERATIONS opts into history even at the quiet default level.
        if not self.records_iterations():
            return

        metrics: dict[str, Any] = {
            "iter": iteration,
            "cost": cost,
        }

        if gradient_norm is not None:
            metrics["grad_norm"] = gradient_norm

        if step_size is not None:
            metrics["step"] = step_size

        if nfev is not None:
            metrics["nfev"] = nfev

        metrics.update(kwargs)

        # Store in history
        self.optimization_history.append({"timestamp": time.time(), **metrics})

        # Format and log
        self.performance("Iteration", **metrics)

    def convergence(
        self,
        reason: str,
        iterations: int,
        final_cost: float,
        time_elapsed: float | None = None,
        **kwargs,
    ):
        """Log convergence information.

        Parameters
        ----------
        reason : str
            Reason for convergence
        iterations : int
            Total iterations
        final_cost : float
            Final cost value
        time_elapsed : float, optional
            Total time taken
        **kwargs
            Additional convergence metrics
        """
        metrics = {
            "reason": reason,
            "iterations": iterations,
            "final_cost": final_cost,
        }

        if time_elapsed is not None:
            metrics["elapsed"] = f"{time_elapsed:.3f}s"

        metrics.update(kwargs)
        self.info("Convergence", **metrics)

    def numerical_issue(
        self,
        issue_type: str,
        details: str,
        suggestion: str | None = None,
        **kwargs,
    ):
        """Log numerical issues with actionable suggestions.

        Parameters
        ----------
        issue_type : str
            Type of issue (e.g., "ill-conditioned", "overflow", "nan")
        details : str
            Description of the issue
        suggestion : str, optional
            Suggested fix or action
        **kwargs
            Extra key-value pairs added to the log record.
        """
        msg = f"Numerical issue ({issue_type}): {details}"
        if suggestion:
            msg += f" | Suggestion: {suggestion}"
        self.warning(msg, **kwargs)

    def memory_usage(self, label: str = "current"):
        """Log current memory usage.

        Parameters
        ----------
        label : str
            Label for this memory checkpoint
        """
        try:
            import psutil

            process = psutil.Process()
            mem_info = process.memory_info()
            mem_gb = mem_info.rss / (1024**3)
            self.debug(f"Memory ({label})", rss_gb=mem_gb)
        except ImportError:
            pass  # psutil not available

    def jax_compilation(
        self,
        function_name: str,
        input_shape: tuple | None = None,
        compilation_time: float | None = None,
        **kwargs,
    ):
        """Log JAX compilation events.

        Parameters
        ----------
        function_name : str
            Name of function being compiled
        input_shape : tuple, optional
            Shape of input data
        compilation_time : float, optional
            Time taken to compile
        **kwargs
            Additional compilation details
        """
        if os.getenv("NLSQ_TRACE_JAX") != "1":
            return

        metrics = {"function": function_name}

        if input_shape is not None:
            metrics["shape"] = str(input_shape)

        if compilation_time is not None:
            metrics["time"] = f"{compilation_time:.3f}s"

        metrics.update(kwargs)
        # PERFORMANCE (not DEBUG): enable_performance_tracking() raises the
        # threshold to PERFORMANCE, which would drop a DEBUG record.
        self.performance("JAX compilation", **metrics)

    @contextmanager
    def timer(self, name: str, log_result: bool = True):
        """Context manager for timing code sections.

        Parameters
        ----------
        name : str
            Name of the timed section
        log_result : bool
            Whether to log the timing result

        Yields
        ------
        None
            Nothing is yielded; the elapsed time is stored in ``self.timers[name]``
            on exit.

        Examples
        --------
        >>> with logger.timer('jacobian_computation'):
        ...     J = compute_jacobian(x)
        """
        start_time = time.perf_counter()
        self.timers[name] = start_time

        try:
            yield
        finally:
            elapsed = time.perf_counter() - start_time
            self.timers[name] = elapsed

            if log_result:
                self.performance(f"Timer: {name}", elapsed=f"{elapsed:.6f}s")

    def matrix_info(
        self,
        name: str,
        matrix: np.ndarray,
        compute_condition: bool = False,
    ):
        """Log information about a matrix.

        Parameters
        ----------
        name : str
            Name of the matrix
        matrix : np.ndarray
            The matrix to analyze
        compute_condition : bool
            Whether to compute condition number (expensive)
        """
        info: dict[str, Any] = {
            "shape": matrix.shape,
            "dtype": str(matrix.dtype),
            "range": _format_range(matrix, ".2e"),
        }

        if compute_condition and matrix.ndim == 2:
            try:
                cond = np.linalg.cond(matrix)
                info["condition"] = cond
                if cond > 1e10:
                    self.warning(
                        f"Matrix {name} is ill-conditioned",
                        condition=cond,
                        suggestion="Consider rescaling parameters or data",
                    )
            except (np.linalg.LinAlgError, ValueError):
                info["condition"] = "failed"

        self.debug(f"Matrix {name}", **info)

    def data_summary(
        self,
        x: np.ndarray,
        y: np.ndarray,
        sigma: np.ndarray | None = None,
    ):
        """Log summary statistics of input data.

        Parameters
        ----------
        x : np.ndarray
            Independent variable data
        y : np.ndarray
            Dependent variable data
        sigma : np.ndarray, optional
            Uncertainty/weights
        """
        info = {
            "n_points": len(x) if np.ndim(x) else 1,
            "x_range": _format_range(x, ".4g"),
            "y_range": _format_range(y, ".4g"),
        }

        # Check for potential issues
        if np.any(~np.isfinite(x)):
            self.warning("Input x contains non-finite values")
        if np.any(~np.isfinite(y)):
            self.warning("Input y contains non-finite values")

        if sigma is not None:
            info["sigma_range"] = _format_range(sigma, ".4g")
            if np.any(sigma <= 0):
                self.warning("Sigma contains non-positive values")

        self.debug("Data summary", **info)

    def parameter_update(
        self,
        params: np.ndarray,
        param_names: list[str] | None = None,
    ):
        """Log parameter values during optimization.

        Parameters
        ----------
        params : np.ndarray
            Current parameter values
        param_names : list[str], optional
            Names for each parameter
        """
        if param_names and len(param_names) == len(params):
            param_dict = dict(zip(param_names, params, strict=True))
            if {"self", "message"} & set(param_dict):
                # Those names collide with debug()'s own arguments.
                self.debug("Parameters", values=param_dict)
            else:
                self.debug("Parameters", **param_dict)
        else:
            self.debug("Parameters", values=params.tolist())

    def save_iteration_data(self, output_dir: str | None = None):
        """Save the calling thread's optimization history to file.

        The history is per thread: call this from the thread that ran the fit
        (a different thread sees an empty history and writes nothing).

        Parameters
        ----------
        output_dir : str, optional
            Directory to save data. Uses NLSQ_SAVE_ITERATIONS env var if not provided.

        Notes
        -----
        The ``.npz`` file has one entry per metric. A metric whose array shape
        changes between iterations is stored as ``<metric>_<row>`` entries. An
        entry name that is already in use, or that ``np.savez`` reserves
        (``file``, ``allow_pickle``), gets trailing underscores until unique.
        """
        if not self.optimization_history:
            return

        save_dir = output_dir or _save_iterations_setting()
        if not save_dir:
            return
        # A boolean flag (as set by enable_performance_tracking) is not a path.
        if save_dir.strip().lower() in ("1", "true", "yes", "on"):
            save_dir = os.getenv("NLSQ_LOG_DIR", ".")

        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        # Microseconds + random suffix: same-second saves must not overwrite
        timestamp = f"{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid.uuid4().hex[:6]}"
        filename = save_path / f"optimization_history_{self.name}_{timestamp}.npz"

        # Convert history to arrays
        data: dict[str, np.ndarray] = {}
        # Union of keys (insertion order): iteration 0 has no step size, so the
        # first entry alone would drop that column for the whole fit.
        columns = dict.fromkeys(k for entry in self.optimization_history for k in entry)
        # "file" and "allow_pickle" are np.savez's own parameters, not entry names.
        savez_params = ("file", "allow_pickle")
        # All real column names are taken up front: a generated name never reuses one.
        taken = {*columns, *savez_params}

        def unused(name: str) -> str:
            while name in taken:
                name += "_"
            taken.add(name)
            return name

        for key in columns:
            name = unused(key) if key in savez_params else key
            raw = [  # an explicit None is a missing value, not an object column
                _MISSING if entry.get(key) is None else entry[key]
                for entry in self.optimization_history
            ]
            values: list[Any] = []
            labels = False  # a column holding a non-numeric string is kept as text
            for item in raw:
                val = np.nan if item is _MISSING else item
                if isinstance(val, str):
                    try:
                        val = float(val.replace("e", "E"))
                    except ValueError:
                        labels = True
                values.append(val)
            if labels:
                # Original strings (no float round trip); only missing rows are "".
                data[name] = np.array(["" if v is _MISSING else str(v) for v in raw])
                continue
            shapes = {
                np.shape(v)
                for v, r in zip(values, raw, strict=True)
                if r is not _MISSING
            }
            if len(shapes) <= 1:
                shape = shapes.pop() if shapes else ()
                data[name] = np.array(
                    [
                        np.full(shape, np.nan) if r is _MISSING else v
                        for v, r in zip(values, raw, strict=True)
                    ]
                )
            else:  # array shape changes between iterations: one entry per row
                for i, (v, r) in enumerate(zip(values, raw, strict=True)):
                    if r is not _MISSING:
                        data[unused(f"{key}_{i}")] = np.asarray(v)

        np.savez(str(filename), **data)  # type: ignore[arg-type]
        self.info(f"Saved optimization history to {filename}")
        dropped = getattr(self.optimization_history, "dropped", 0)
        if dropped:
            self.warning(
                f"Optimization history was truncated: the {dropped} earliest "
                "iterations were dropped (only the most recent are saved)",
            )


# Module-level convenience functions
_loggers: dict[str, NLSQLogger] = {}
_loggers_lock = threading.Lock()
# Level set by set_global_level(); loggers created later start at it.
_global_level: int | LogLevel | None = None


def get_logger(name: str, level: int | LogLevel | None = None) -> NLSQLogger:
    """Get or create a logger for the given name (thread-safe).

    Parameters
    ----------
    name : str
        Logger name (will be prefixed with "nlsq." if not already)
    level : int | LogLevel | None
        Logging level; None uses the environment default (see NLSQLogger)

    Returns
    -------
    NLSQLogger
        Logger instance

    Examples
    --------
    >>> logger = get_logger("my_module")
    >>> logger.info("Processing started", n_items=100)
    """
    if not name.startswith("nlsq."):  # the name NLSQLogger will use
        name = f"nlsq.{name}"
    logger = _loggers.get(name)  # Fast path (no lock); single lookup survives clear()
    if logger is not None:
        return logger
    with _loggers_lock:
        if name not in _loggers:  # Double-check under lock
            if len(_loggers) >= 1000:
                # Safety cap: evict all entries if an unexpectedly large number of
                # distinct logger names accumulates (e.g. dynamic name generation).
                _loggers.clear()
            _loggers[name] = NLSQLogger(
                name, level if level is not None else _global_level
            )
        return _loggers[name]


def set_global_level(level: int | LogLevel):
    """Set logging level for all NLSQ loggers.

    Parameters
    ----------
    level : int | LogLevel
        New logging level
    """
    global _global_level  # noqa: PLW0603 - module-level default for new loggers
    with _loggers_lock:
        _global_level = level
        loggers_snapshot = list(_loggers.values())
    for logger in loggers_snapshot:
        logger.logger.setLevel(level)

    # Also set for root NLSQ logger
    root_logger = logging.getLogger("nlsq")
    root_logger.setLevel(level)

    # The console handler has its own threshold fixed at creation; keep it in
    # step or enable_verbose_mode() would still print nothing below WARNING.
    for handler in root_logger.handlers:
        # Only NLSQ's own console handler: leave application handlers alone.
        if getattr(handler, "_nlsq_owned", False) and not isinstance(
            handler, logging.FileHandler
        ):
            handler.setLevel(level)


def enable_debug_mode():
    """Enable debug mode with detailed logging.

    Sets NLSQ_DEBUG=1 and configures all loggers for DEBUG level output.
    """
    os.environ["NLSQ_DEBUG"] = "1"
    set_global_level(LogLevel.DEBUG)

    # Recreate global handlers
    root_nlsq = logging.getLogger("nlsq")
    for handler in list(root_nlsq.handlers):
        if not getattr(handler, "_nlsq_owned", False):
            continue  # an application's own handler
        root_nlsq.removeHandler(handler)
        handler.close()  # releases the debug log file
    root_nlsq._nlsq_initialized = False  # type: ignore[attr-defined]

    # Force setup on next logger access
    if _loggers:
        next(iter(_loggers.values()))._setup_global_handlers(force=True)


def enable_verbose_mode():
    """Enable verbose mode with INFO level logging.

    Sets NLSQ_VERBOSE=1 for detailed operational messages.
    """
    os.environ["NLSQ_VERBOSE"] = "1"
    set_global_level(LogLevel.INFO)


def enable_performance_tracking():
    """Enable performance tracking mode.

    Enables JAX tracing and iteration history saving.
    """
    os.environ["NLSQ_TRACE_JAX"] = "1"
    os.environ["NLSQ_SAVE_ITERATIONS"] = "1"
    set_global_level(LogLevel.PERFORMANCE)
