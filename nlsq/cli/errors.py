"""CLI-specific exceptions and logging infrastructure for NLSQ.

This module provides:
- CLI-specific exception classes with actionable error messages
- Dual logging system (file + console)
- Structured JSON logging support
- Log rotation support
- Verbosity level control

Exception Hierarchy
-------------------

- CLIError (base)

  - ConfigError (YAML configuration issues)
  - DataLoadError (data file loading failures)
  - ModelError (model resolution issues)
  - FitError (curve fitting failures)

Logging System
--------------
The dual logging system provides:
- File logging: Python logging module to configurable log file
- Console logging: Formatted output with colored severity levels
- Structured logging: JSON format for external tool ingestion
- Log rotation: Automatic rotation with configurable size and backup count

Verbosity Levels
----------------
- 0: Silent (errors only)
- 1: Progress (default, warnings and progress messages)
- 2: Detailed (info-level messages)
- 3: Debug (debug-level messages)
"""

import json
import logging
import sys
import threading
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, ClassVar

# =============================================================================
# ANSI Color Codes for Console Output
# =============================================================================


class Colors:
    """ANSI color codes for console output."""

    RESET = "\033[0m"
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"
    BOLD = "\033[1m"

    @classmethod
    def is_terminal(cls) -> bool:
        """Check if stdout is a terminal (supports colors).

        Returns
        -------
        bool
            ``True`` if ``sys.stdout`` has an ``isatty`` method that returns
            ``True``.
        """
        return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


# =============================================================================
# CLI-Specific Exception Classes
# =============================================================================


def beside_workflow_file(workflow_path: str | Path, value: str) -> Path | None:
    """The relative file ``value`` as found next to the workflow YAML, else ``None``.

    A relative ``data.input_file`` / ``model.path`` next to the YAML wins over a
    same-named file in the CWD (matches the GUI). ``fit`` reads it from here and
    ``batch`` guards it from being overwritten, so both must use this one lookup.

    Parameters
    ----------
    workflow_path : str or Path
        Path to the workflow YAML file.
    value : str
        File path as written in the workflow config.

    Returns
    -------
    Path or None
        ``workflow_path``'s parent directory joined with ``value`` if ``value``
        is relative and that file exists, otherwise ``None``.
    """
    path = Path(value)
    beside = Path(workflow_path).resolve().parent / path
    return beside if not path.is_absolute() and beside.is_file() else None


def cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    """``cfg.get(key, default)`` that also returns *default* for a bare YAML key.

    A bare ``key:`` parses to ``None``, which ``dict.get`` would pass through.

    Parameters
    ----------
    cfg : Any
        Mapping-like object with a ``get`` method.
    key : str
        Key to look up.
    default : Any, optional
        Value returned when ``cfg.get(key)`` is ``None``.

    Returns
    -------
    Any
        ``cfg.get(key)`` if it is not ``None``, otherwise ``default``.
    """
    value = cfg.get(key)
    return default if value is None else value


def cfg_bool(cfg: Any, key: str, default: bool, section: str) -> bool:
    """``cfg_get`` that requires a real YAML boolean (``"false"`` is truthy).

    Parameters
    ----------
    cfg : Any
        Mapping-like object with a ``get`` method.
    key : str
        Key to look up.
    default : bool
        Value used when the key is missing or ``None``.
    section : str
        Config section name, used in the error message.

    Returns
    -------
    bool
        The configured value, or ``default``.

    Raises
    ------
    CLIError
        If the value is not a ``bool``.
    """
    value = cfg_get(cfg, key, default)
    if not isinstance(value, bool):
        raise CLIError(
            f"{section}.{key} must be true or false, got {value!r}",
            suggestion=f"Use an unquoted YAML boolean: `{key}: true`.",
        )
    return value


class CLIError(Exception):
    """Base exception class for NLSQ CLI errors.

    All CLI-specific exceptions inherit from this class, allowing users
    to catch all CLI errors with a single except clause.

    Attributes
    ----------
    message : str
        Human-readable error message.
    context : dict
        Additional context information for debugging.
    suggestion : str, optional
        Actionable suggestion for resolving the error.
    """

    def __init__(
        self,
        message: str,
        context: dict[str, Any] | None = None,
        suggestion: str | None = None,
        **named_context: Any,
    ):
        """Initialize CLIError.

        Parameters
        ----------
        message : str
            Human-readable error message.
        context : dict, optional
            Additional context information for debugging.
        suggestion : str, optional
            Actionable suggestion for resolving the error.
        **named_context
            Extra keyword arguments (e.g. ``file_path=``, ``model_name=``)
            merged into ``context`` — subclasses accept these without
            needing their own ``__init__``.

        Raises
        ------
        TypeError
            If ``context`` is not a dict (e.g. a positional argument meant for
            a removed per-subclass constructor).
        """
        if context is not None and not isinstance(context, dict):
            raise TypeError(
                f"{type(self).__name__}'s second positional argument is "
                f"'context' (a dict), got {type(context).__name__}. The "
                "per-subclass positional constructors (e.g. "
                "ConfigError(message, config_file, key)) were removed -- "
                "pass named fields as keyword arguments instead, e.g. "
                f"{type(self).__name__}(message, config_file=...).",
            )
        self.message = message
        merged = {**(context or {}), **named_context}
        # Stringify Path values (e.g. config_file=, file_path=) so context
        # stays JSON-serializable, matching the old per-subclass behavior.
        self.context = {
            k: str(v) if isinstance(v, Path) else v for k, v in merged.items()
        }
        self.suggestion = suggestion
        super().__init__(self._format_message())

    def _format_message(self) -> str:
        """Format the error message with context and suggestion."""
        parts = [self.message]

        if self.context:
            context_str = ", ".join(f"{k}={v!r}" for k, v in self.context.items())
            parts.append(f"Context: {context_str}")

        if self.suggestion:
            parts.append(f"Suggestion: {self.suggestion}")

        return "\n".join(parts)

    def to_dict(self) -> dict[str, Any]:
        """Convert exception to dictionary for JSON serialization.

        Returns
        -------
        dict
            Dictionary with keys ``error_type`` (class name), ``message``,
            ``context`` and ``suggestion``.
        """
        return {
            "error_type": self.__class__.__name__,
            "message": self.message,
            "context": self.context,
            "suggestion": self.suggestion,
        }


class ConfigError(CLIError):
    """Exception raised for YAML configuration issues.

    Raised when:
    - YAML file cannot be parsed (syntax errors)
    - Required configuration keys are missing
    - Configuration values are invalid
    - Configuration file does not exist

    Accepts the same keyword arguments as `CLIError`, plus any named
    extras (e.g. ``config_file=``, ``key=``) which are merged into
    `context`.

    Examples
    --------
    >>> raise ConfigError(
    ...     "Missing required key 'data.input_file'",
    ...     config_file="workflow.yaml",
    ...     suggestion="Add 'input_file' under the 'data' section"
    ... )
    """


class DataLoadError(CLIError):
    """Exception raised for data file loading failures.

    Raised when:
    - Data file does not exist
    - Data file format cannot be detected
    - Data file cannot be parsed
    - Required columns are missing
    - Data contains invalid values (NaN/Inf when not allowed)

    Accepts the same keyword arguments as `CLIError`, plus any named
    extras (e.g. ``file_path=``, ``file_format=``) which are merged into
    `context`.

    Examples
    --------
    >>> raise DataLoadError(
    ...     "Column 'time' not found in data.csv",
    ...     file_path="data/experiment.csv",
    ...     context={"available_columns": ["x", "y", "sigma"]},
    ...     suggestion="Use one of the available columns: x, y, sigma"
    ... )
    """


class ModelError(CLIError):
    """Exception raised for model resolution issues.

    Raised when:
    - Builtin model name is not recognized
    - Custom model file does not exist
    - Custom model function cannot be found
    - Model function signature is invalid
    - Polynomial degree is invalid

    Accepts the same keyword arguments as `CLIError`, plus any named
    extras (e.g. ``model_name=``, ``model_type=``) which are merged into
    `context`.

    Examples
    --------
    >>> raise ModelError(
    ...     "Model 'exponential_growth' not found in builtin models",
    ...     model_name="exponential_growth",
    ...     context={"available_models": ["linear", "exponential_decay", "gaussian"]},
    ...     suggestion="Did you mean 'exponential_decay'?"
    ... )
    """


class FitError(CLIError):
    """Exception raised for curve fitting failures.

    Raised when:
    - curve_fit() fails to converge
    - Covariance matrix cannot be estimated
    - Fit produces invalid results (NaN/Inf)
    - Maximum iterations exceeded

    Accepts the same keyword arguments as `CLIError`, plus any named
    extras (e.g. ``model_name=``) which are merged into `context`.

    Examples
    --------
    >>> raise FitError(
    ...     "Curve fitting failed to converge",
    ...     context={"iterations": 1000, "final_cost": 1e10},
    ...     suggestion="Try different initial parameters or relax tolerances"
    ... )
    """


# =============================================================================
# Logging Infrastructure
# =============================================================================


class JsonFormatter(logging.Formatter):
    """JSON formatter for structured logging.

    Outputs log records as single-line JSON objects for easy parsing
    by external tools (log aggregators, monitoring systems, etc.).
    """

    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON.

        Parameters
        ----------
        record : logging.LogRecord
            The log record to format.

        Returns
        -------
        str
            JSON-formatted log line.
        """
        log_data = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # Add exception info if present
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)

        # Add extra fields from record
        for key in ("context", "file_path", "config_file", "model_name"):
            if hasattr(record, key):
                log_data[key] = getattr(record, key)

        # lazy: result_exporter imports this module
        from nlsq.cli.result_exporter import _sanitize_nonfinite

        return json.dumps(_sanitize_nonfinite(log_data), default=str, allow_nan=False)


class ColoredConsoleFormatter(logging.Formatter):
    """Console formatter with colored severity levels.

    Applies ANSI color codes based on log level for better
    visibility in terminal output.
    """

    LEVEL_COLORS: ClassVar[dict[int, str]] = {
        logging.DEBUG: Colors.CYAN,
        logging.INFO: Colors.GREEN,
        logging.WARNING: Colors.YELLOW,
        logging.ERROR: Colors.RED,
        logging.CRITICAL: Colors.BOLD + Colors.RED,
    }

    def __init__(self, use_colors: bool = True):
        """Initialize ColoredConsoleFormatter.

        Parameters
        ----------
        use_colors : bool
            Whether to use ANSI color codes.
        """
        super().__init__(
            fmt="%(levelname)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        self.use_colors = use_colors and Colors.is_terminal()

    def format(self, record: logging.LogRecord) -> str:
        """Format log record with optional colors.

        Parameters
        ----------
        record : logging.LogRecord
            The log record to format.

        Returns
        -------
        str
            Formatted log line.
        """
        message = super().format(record)

        if self.use_colors:
            color = self.LEVEL_COLORS.get(record.levelno, "")
            if color:
                message = f"{color}{message}{Colors.RESET}"

        return message


class CLILogger:
    """Logger wrapper providing dual logging (file + console).

    This class manages the logging infrastructure for the CLI,
    supporting both file and console output with configurable
    formats and verbosity levels.
    """

    def __init__(self, name: str = "nlsq.cli"):
        """Initialize CLILogger.

        Parameters
        ----------
        name : str
            Logger name.
        """
        self.logger = logging.getLogger(name)
        self._file_handler: logging.Handler | None = None
        self._console_handler: logging.Handler | None = None
        self._verbosity = 1

    @property
    def verbosity(self) -> int:
        """Get current verbosity level.

        Returns
        -------
        int
            Verbosity level (0=silent, 1=progress, 2=detailed, 3=debug).
        """
        return self._verbosity

    @verbosity.setter
    def verbosity(self, level: int) -> None:
        """Set verbosity level and update logger level.

        Parameters
        ----------
        level : int
            Verbosity level (0=silent, 1=progress, 2=detailed, 3=debug).
        """
        self._verbosity = max(0, min(3, level))  # Clamp to 0-3

        # Map verbosity to logging level
        level_map = {
            0: logging.ERROR,
            1: logging.WARNING,
            2: logging.INFO,
            3: logging.DEBUG,
        }
        level_value = level_map[self._verbosity]
        if self._console_handler is not None:
            self._console_handler.setLevel(level_value)
        # a file handler is promised every record, so the logger must pass them
        self.logger.setLevel(logging.DEBUG if self._file_handler else level_value)

    _LOG_METHODS: ClassVar[frozenset[str]] = frozenset(
        {"debug", "info", "warning", "error", "critical", "exception", "log"},
    )

    def __getattr__(self, name: str) -> Any:
        """Delegate to the wrapped Logger.

        Log-level methods (debug/info/warning/...) route extra keyword
        arguments through ``extra=`` so JsonFormatter can surface them as
        structured fields on the LogRecord, matching the wrapped Logger's
        own kwarg contract. Everything else (handlers, level, ...) passes
        through unchanged.
        """
        attr = getattr(self.logger, name)
        if name not in self._LOG_METHODS:
            return attr

        def wrapper(message: str, *args: Any, **kwargs: Any) -> None:
            # These are Logger.log() kwargs, not structured fields; putting them
            # in extra= raises KeyError("Attempt to overwrite ...").
            real = {
                k: kwargs.pop(k)
                for k in ("exc_info", "stack_info", "stacklevel")
                if k in kwargs
            }
            # logging's own ``extra=`` mapping is merged, not nested under a field
            # literally named "extra"
            fields = {**(kwargs.pop("extra", None) or {}), **kwargs}
            attr(message, *args, extra=fields or None, **real)

        return wrapper


# Global logger instance
_cli_logger: CLILogger | None = None
# Serialises handler swaps: `nlsq batch` calls setup_logging from worker threads.
_setup_lock = threading.Lock()


def setup_logging(
    log_file: str | Path | None = None,
    console: bool = True,
    verbosity: int = 1,
    structured: bool = False,
    rotation_enabled: bool = False,
    max_bytes: int = 10485760,  # 10 MB
    backup_count: int = 5,
    use_colors: bool = True,
) -> CLILogger:
    """Set up dual logging system.

    Configures both file and console logging handlers based on
    the provided configuration options.

    Parameters
    ----------
    log_file : str or Path, optional
        Path to log file. If None, file logging is disabled.
    console : bool
        Whether to enable console logging.
    verbosity : int
        Verbosity level (0=silent, 1=progress, 2=detailed, 3=debug).
    structured : bool
        Whether to use structured JSON format for file logging.
    rotation_enabled : bool
        Whether to enable log rotation.
    max_bytes : int
        Maximum bytes per log file before rotation (default: 10 MB).
    backup_count : int
        Number of backup files to keep (default: 5).
    use_colors : bool
        Whether to use ANSI colors in console output.

    Returns
    -------
    CLILogger
        Configured logger instance.

    Examples
    --------
    >>> logger = setup_logging(
    ...     log_file="logs/workflow.log",
    ...     console=True,
    ...     verbosity=2,
    ...     structured=False,
    ...     rotation_enabled=True,
    ... )
    >>> logger.info("Starting workflow")
    """
    global _cli_logger  # noqa: PLW0603

    with _setup_lock:
        # Build and validate the replacement handlers BEFORE touching the live
        # logger: a failure (unwritable path) must leave the old setup intact.
        file_handler: logging.Handler | None = None
        console_handler: logging.Handler | None = None
        try:
            if log_file is not None:
                log_path = Path(log_file)
                log_path.parent.mkdir(parents=True, exist_ok=True)

                if rotation_enabled:
                    file_handler = RotatingFileHandler(
                        log_path,
                        maxBytes=max_bytes,
                        backupCount=backup_count,
                        encoding="utf-8",
                    )
                else:
                    file_handler = logging.FileHandler(log_path, encoding="utf-8")

                # Set formatter based on structured option
                if structured:
                    file_handler.setFormatter(JsonFormatter())
                else:
                    file_handler.setFormatter(
                        logging.Formatter(
                            fmt="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S",
                        ),
                    )
                file_handler.setLevel(logging.DEBUG)  # File gets all messages

            if console:
                console_handler = logging.StreamHandler(sys.stderr)
                console_handler.setFormatter(
                    ColoredConsoleFormatter(use_colors=use_colors)
                )
        except BaseException:
            if file_handler is not None:
                file_handler.close()
            raise

        logger = CLILogger()
        logger.verbosity = verbosity

        # Remove and close existing handlers (avoids leaking file descriptors)
        for old in list(logger.logger.handlers):
            logger.logger.removeHandler(old)
            old.close()

        level_map = {
            0: logging.ERROR,
            1: logging.WARNING,
            2: logging.INFO,
            3: logging.DEBUG,
        }
        if file_handler is not None:
            logger.logger.addHandler(file_handler)
            logger._file_handler = file_handler
        if console_handler is not None:
            # Console threshold comes from verbosity; the logger itself must pass
            # every record the file handler is promised.
            console_handler.setLevel(level_map[logger.verbosity])
            logger.logger.addHandler(console_handler)
            logger._console_handler = console_handler
        if file_handler is not None:
            logger.logger.setLevel(logging.DEBUG)

        # Prevent propagation to root logger
        logger.logger.propagate = False

        _cli_logger = logger
    return logger


def get_logger() -> CLILogger:
    """Get the global CLI logger instance.

    If logging has not been set up, initializes with default settings.

    Returns
    -------
    CLILogger
        The global CLI logger instance.

    Examples
    --------
    >>> logger = get_logger()
    >>> logger.info("Processing file")
    """
    global _cli_logger  # noqa: PLW0603
    if _cli_logger is None:
        _cli_logger = setup_logging()
    return _cli_logger


def setup_logging_from_config(logging_config: dict[str, Any]) -> CLILogger:
    """Set up logging from a configuration dictionary.

    Parameters
    ----------
    logging_config : dict
        Configuration dictionary with keys:
        - log_file: str - Path to log file
        - console: bool - Enable console logging
        - structured.enabled: bool - Enable JSON format
        - rotation.enabled: bool - Enable log rotation
        - rotation.max_bytes: int - Max bytes per file
        - rotation.backup_count: int - Number of backups

    Returns
    -------
    CLILogger
        Configured logger instance.

    Examples
    --------
    >>> config = {
    ...     "log_file": "workflow.log",
    ...     "console": True,
    ...     "structured": {"enabled": False},
    ...     "rotation": {"enabled": True, "max_bytes": 10485760, "backup_count": 5},
    ... }
    >>> logger = setup_logging_from_config(config)
    """
    structured_config = logging_config.get("structured") or {}
    rotation_config = logging_config.get("rotation") or {}

    return setup_logging(
        log_file=logging_config.get("log_file"),
        console=cfg_get(logging_config, "console", True),
        verbosity=cfg_get(logging_config, "verbosity", 1),
        structured=cfg_get(structured_config, "enabled", False),
        rotation_enabled=cfg_get(rotation_config, "enabled", False),
        max_bytes=cfg_get(rotation_config, "max_bytes", 10485760),
        backup_count=cfg_get(rotation_config, "backup_count", 5),
    )
