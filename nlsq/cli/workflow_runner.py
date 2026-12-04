"""Workflow runner module for NLSQ CLI.

This module provides the WorkflowRunner class that orchestrates the complete
curve fitting workflow: data loading, model resolution, parameter extraction,
fitting execution, and result export.

Example Usage
-------------
>>> from nlsq.cli.workflow_runner import WorkflowRunner
>>>
>>> config = {
...     "data": {"input_file": "data.txt", "format": "ascii"},
...     "model": {"type": "builtin", "name": "exponential_decay"},
...     "fitting": {"p0": "auto", "method": "trf"},
...     "export": {"results_file": "results.json", "format": "json"},
... }
>>> runner = WorkflowRunner()
>>> result = runner.run(config)
>>> print(result["popt"])
"""

import difflib
import logging
from typing import Any

import numpy as np

from nlsq.cli.data_loaders import DataLoader
from nlsq.cli.errors import (
    CLIError,
    ConfigError,
    DataLoadError,
    FitError,
    ModelError,
    cfg_get,
)
from nlsq.cli.model_registry import ModelRegistry, _describe_range, fit_param_range
from nlsq.cli.result_exporter import ResultExporter
from nlsq.config import x64_restored
from nlsq.core._option_checks import coerce_absolute_sigma
from nlsq.core.problem import rows_used_by_fit

logger = logging.getLogger("nlsq.cli.workflow_runner")

_KNOWN_TOP_LEVEL_KEYS = (
    "data",
    "model",
    "fitting",
    "export",
    "metadata",
    "validation",
    "visualization",
    "hybrid_streaming",
)

_MAPPING_SECTIONS = (
    "data",
    "model",
    "fitting",
    "export",
    "metadata",
    "validation",
    "visualization",
)


def validate_config_sections(
    config: dict[str, Any], config_file: str | None = None
) -> None:
    """Raise ConfigError unless every present workflow section is a mapping or null.

    Parameters
    ----------
    config : dict[str, Any]
        Workflow configuration. Each of the sections ``data``, ``model``,
        ``fitting``, ``export``, ``metadata``, ``validation`` and
        ``visualization`` that is present must be a ``dict`` or ``None``.
    config_file : str or None, optional
        Config file path attached to the raised ``ConfigError`` for context.

    Raises
    ------
    ConfigError
        If a present section is neither ``None`` nor a ``dict``.
    """
    for key in _MAPPING_SECTIONS:
        value = config.get(key)
        if value is not None and not isinstance(value, dict):
            raise ConfigError(
                f"Config section '{key}' must be a mapping, got {type(value).__name__}",
                config_file=config_file,
                suggestion=f"Write '{key}:' followed by indented key: value pairs",
            )


_KNOWN_FITTING_KEYS = (
    "p0",
    "bounds",
    "method",
    "ftol",
    "xtol",
    "gtol",
    "max_nfev",
    "loss",
    "absolute_sigma",
    "check_finite",
)


def _bound_array(value: Any, which: str) -> np.ndarray:
    """Bound as float array; PyYAML reads ``1e-3``/``inf`` (no dot/sign) as str."""
    try:
        arr = np.asarray(value, dtype=float)  # None -> nan
    except (TypeError, ValueError) as exc:
        raise ConfigError(
            f"fitting.bounds {which} must contain only numbers, got {value!r}"
        ) from exc
    if np.isnan(arr).any():
        raise ConfigError(
            f"fitting.bounds {which} must not contain null/NaN, got {value!r}",
            suggestion="Use -inf / inf for an unbounded side.",
        )
    return arr


class WorkflowRunner:
    """Runner for curve fitting workflows.

    Orchestrates the complete workflow execution:
    1. Load data using DataLoader
    2. Resolve model using ModelRegistry
    3. Extract fitting parameters from config
    4. Execute curve fit using nlsq.curve_fit()
    5. Export results using ResultExporter

    Attributes
    ----------
    data_loader : DataLoader
        Instance of DataLoader for data file loading.
    model_registry : ModelRegistry
        Instance of ModelRegistry for model resolution.
    result_exporter : ResultExporter
        Instance of ResultExporter for result export.

    Methods
    -------
    run(config)
        Execute complete workflow and return result dict.

    Examples
    --------
    >>> runner = WorkflowRunner()
    >>> config = {
    ...     "data": {"input_file": "data.txt", "format": "ascii"},
    ...     "model": {"type": "builtin", "name": "linear"},
    ...     "fitting": {"p0": [1.0, 0.0]},
    ...     "export": {"results_file": "results.json"},
    ... }
    >>> result = runner.run(config)
    >>> print(f"Fitted parameters: {result['popt']}")
    """

    def __init__(self) -> None:
        """Initialize WorkflowRunner with component instances."""
        self.data_loader = DataLoader()
        self.model_registry = ModelRegistry()
        self.result_exporter = ResultExporter()
        # Cached by run() so _generate_visualization can reuse the loaded data
        # without a second file read. Semantics: reflects the most recent run()
        # call only — do not rely on this across multiple run() invocations.
        self.last_data: tuple[np.ndarray, np.ndarray, np.ndarray | None] | None = None
        # Same contract for the model resolved by run(): visualization reuses it
        # so a custom model file is not read, validated and executed twice.
        self.last_model: Any = None

    def run(self, config: dict[str, Any]) -> dict[str, Any]:
        """Execute complete curve fitting workflow.

        Parameters
        ----------
        config : dict
            Workflow configuration dictionary containing:
            - data: Data loading configuration
            - model: Model configuration
            - fitting: Fitting parameters (p0, bounds, method, etc.)
            - export: Export configuration (optional)
            - metadata: Workflow metadata (optional)
            - validation: Data validation settings (optional)

        Returns
        -------
        dict
            Fit result dictionary containing:
            - popt: Fitted parameters (list)
            - pcov: Covariance matrix (list of lists)
            - success: bool indicating fit success
            - message: Convergence message
            - nfev: Number of function evaluations
            - Additional statistics and metadata

        Raises
        ------
        DataLoadError
            If data loading fails.
        ModelError
            If model resolution fails.
        FitError
            If curve fitting fails.
        CLIError
            If any other workflow error occurs.
        """
        validate_config_sections(config)
        # Fail before the fit runs: ResultExporter.export would only reject it after
        export_config = config.get("export") or {}
        fmt = export_config.get("format")
        if (
            export_config.get("results_file") is not None
            and fmt is not None
            and str(fmt).lower() not in ("json", "csv")
        ):
            raise CLIError(
                f"Unsupported export format: {fmt}",
                context={"format": fmt},
                suggestion="Supported formats are: json, csv",
            )
        for key in config:
            if key not in _KNOWN_TOP_LEVEL_KEYS:
                close = difflib.get_close_matches(
                    str(key), _KNOWN_TOP_LEVEL_KEYS, n=1, cutoff=0.5
                )
                logger.warning(
                    "Unknown top-level config key %r is ignored%s. Valid keys: %s",
                    key,
                    f" (did you mean {close[0]!r}?)" if close else "",
                    ", ".join(_KNOWN_TOP_LEVEL_KEYS),
                )

        if config.get("hybrid_streaming"):
            logger.warning(
                "'hybrid_streaming' section is accepted but NOT applied by the CLI; "
                "the fit runs with its defaults."
            )

        # Step 1: Load data
        xdata, ydata, sigma = self._load_data(config)
        self.last_data = (xdata, ydata, sigma)

        # Step 2: Resolve model
        model = self._resolve_model(config)
        self.last_model = model

        # Step 3: Extract fitting parameters
        p0, bounds, fit_kwargs = self._extract_fit_params(
            config, xdata, ydata, model, sigma
        )

        # Step 4: Execute curve fit
        result = self._execute_fit(
            model=model,
            xdata=xdata,
            ydata=ydata,
            p0=p0,
            sigma=sigma,
            bounds=bounds,
            **fit_kwargs,
        )

        # Step 5: Export results if configured
        if "export" in config:
            self.result_exporter.export(
                result, self._with_model_parameter_names(config, model, result)
            )

        return result

    @staticmethod
    def _with_model_parameter_names(
        config: dict[str, Any], model: Any, result: dict[str, Any]
    ) -> dict[str, Any]:
        """Fill model.parameter_names from the model file's ``parameter_names()``.

        YAML wins; the file's list is used only when it is a list of strings
        whose length matches the fitted parameter count, otherwise ignored.
        """
        model_cfg = config.get("model") or {}
        fn = getattr(model, "parameter_names", None)
        if model_cfg.get("parameter_names") or not callable(fn):
            return config
        try:
            names = fn()
            n = np.size(result.get("popt", result.get("x", [])))
            if (
                isinstance(names, (list, tuple))
                and len(names) == n
                and all(isinstance(v, str) for v in names)
            ):
                return {
                    **config,
                    "model": {**model_cfg, "parameter_names": list(names)},
                }
        except Exception as exc:
            logger.warning(
                f"Ignoring parameter_names() of the model file: it raised "
                f"{type(exc).__name__}: {exc}"
            )
            return config
        logger.warning(
            "Ignoring parameter_names() of the model file: it must return one "
            "string per fitted parameter"
        )
        return config

    def _load_data(
        self,
        config: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Load data from configured source.

        Parameters
        ----------
        config : dict
            Workflow configuration with data section.

        Returns
        -------
        tuple[ndarray, ndarray, ndarray | None]
            Tuple of (xdata, ydata, sigma).

        Raises
        ------
        DataLoadError
            If data loading fails.
        CLIError
            If data configuration is missing.
        """
        data_config = config.get("data") or {}
        input_file = data_config.get("input_file")

        if not input_file:
            raise CLIError(
                "No input file specified",
                suggestion="Set data.input_file in workflow configuration",
            )

        # Extract validation config and merge into data_config
        validation_config = config.get("validation") or {}
        data_config_with_validation = {**data_config, "validation": validation_config}

        try:
            xdata, ydata, sigma = self.data_loader.load(
                input_file,
                data_config_with_validation,
            )
            return xdata, ydata, sigma
        except DataLoadError:
            raise
        except Exception as e:
            raise DataLoadError(
                f"Unexpected error loading data: {e}",
                file_path=input_file,
                suggestion="Check data file format and configuration",
            ) from e

    def _resolve_model(self, config: dict[str, Any]) -> Any:
        """Resolve model function from configuration.

        Parameters
        ----------
        config : dict
            Workflow configuration with model section.

        Returns
        -------
        callable
            Model function f(x, *params).

        Raises
        ------
        ModelError
            If model resolution fails.
        CLIError
            If model configuration is missing.
        """
        model_config = config.get("model") or {}

        if not model_config:
            raise CLIError(
                "No model specified",
                suggestion="Add model section to workflow configuration",
            )

        model_type = cfg_get(model_config, "type", "builtin")
        model_name = cfg_get(model_config, "name", cfg_get(model_config, "path", ""))

        try:
            return self.model_registry.get_model(model_name, model_config)
        except ModelError:
            raise
        except Exception as e:
            raise ModelError(
                f"Unexpected error resolving model: {e}",
                model_name=model_name,
                model_type=model_type,
                suggestion="Check model configuration",
            ) from e

    def _extract_fit_params(
        self,
        config: dict[str, Any],
        xdata: np.ndarray,
        ydata: np.ndarray,
        model: Any,
        sigma: np.ndarray | None = None,
    ) -> tuple[np.ndarray | None, tuple | None, dict[str, Any]]:
        """Extract fitting parameters from configuration.

        Parameters
        ----------
        config : dict
            Workflow configuration with fitting section.
        xdata : ndarray
            X data for auto-estimation.
        ydata : ndarray
            Y data for auto-estimation.
        model : callable
            Model function (may have estimate_p0 method).
        sigma : ndarray, optional
            Fit uncertainties; ``sigma=inf`` rows are hidden from the estimator.

        Returns
        -------
        tuple
            (p0, bounds, fit_kwargs) where:
            - p0: Initial parameter array or None
            - bounds: Bounds tuple or None
            - fit_kwargs: Additional kwargs for curve_fit
        """
        fitting_config = config.get("fitting") or {}

        for key in fitting_config:
            if key not in _KNOWN_FITTING_KEYS:
                close = difflib.get_close_matches(
                    str(key), _KNOWN_FITTING_KEYS, n=1, cutoff=0.5
                )
                logger.warning(
                    "Unknown fitting key %r is ignored%s. Valid keys: %s",
                    key,
                    f" (did you mean {close[0]!r}?)" if close else "",
                    ", ".join(_KNOWN_FITTING_KEYS),
                )

        # Extract p0
        p0: Any = fitting_config.get("p0")
        if isinstance(p0, str) and p0.strip().lower() == "auto":
            p0 = "auto"
        if (isinstance(p0, str) and p0 == "auto") or p0 is None:
            # Try to estimate from model's estimate_p0 method
            if hasattr(model, "estimate_p0"):
                try:
                    # zero-weight (sigma=inf) rows must not steer the start
                    with x64_restored():  # user code
                        p0 = model.estimate_p0(*rows_used_by_fit(xdata, ydata, sigma))
                    if p0 is not None:
                        p0 = np.asarray(p0)
                except Exception as e:
                    logger.warning(
                        "estimate_p0() of model '%s' failed (%s: %s); "
                        "using the default initial guess",
                        getattr(model, "__name__", "?"),
                        type(e).__name__,
                        e,
                    )
                    p0 = None
        elif isinstance(p0, (list, tuple)):
            try:  # PyYAML reads `1e0` (no dot) as a string
                p0 = np.asarray([float(v) for v in p0])
            except (TypeError, ValueError) as exc:
                raise ConfigError(
                    f"fitting.p0 must contain only numbers, got {list(p0)!r}"
                ) from exc
        elif isinstance(p0, (str, bytes, dict)):
            raise ConfigError(
                f"fitting.p0 must be a list of numbers or 'auto', got {p0!r}"
            )
        else:  # YAML scalar or ndarray from Python callers
            p0 = np.atleast_1d(np.asarray(p0))

        n_range = fit_param_range(model)
        if p0 is not None and not isinstance(p0, str) and n_range is not None:
            if not n_range[0] <= np.size(p0) <= n_range[1]:
                expected = _describe_range(n_range)
                raise ConfigError(
                    f"fitting.p0 has {np.size(p0)} value(s) but model "
                    f"'{getattr(model, '__name__', '?')}' takes {expected} "
                    "parameter(s)",
                    suggestion=f"Give {expected} initial values in "
                    "fitting.p0, or use `p0: auto`.",
                )

        # Extract bounds
        bounds_config = fitting_config.get("bounds")
        bounds: tuple | None = None

        if bounds_config is not None:
            if isinstance(bounds_config, dict):
                lower = cfg_get(bounds_config, "lower", -np.inf)
                upper = cfg_get(bounds_config, "upper", np.inf)
                bounds = (_bound_array(lower, "lower"), _bound_array(upper, "upper"))
            elif isinstance(bounds_config, (list, tuple)) and len(bounds_config) == 2:
                bounds = (
                    _bound_array(bounds_config[0], "lower"),
                    _bound_array(bounds_config[1], "upper"),
                )
            else:
                raise ConfigError(
                    "fitting.bounds must be {lower, upper} or [lower, upper], "
                    f"got {bounds_config!r}",
                    suggestion="Use `bounds: {lower: [...], upper: [...]}`.",
                )
        elif hasattr(model, "bounds") and fitting_config.get("method") != "lm":
            # Use model's default bounds if no bounds specified (not for
            # method='lm', which cannot handle bounds)
            try:
                with x64_restored():  # user code
                    model_bounds = model.bounds()
                if model_bounds:
                    bounds = (np.asarray(model_bounds[0]), np.asarray(model_bounds[1]))
                    logger.info(
                        "No fitting.bounds given; applied the default bounds of "
                        "model '%s'. Set fitting.bounds explicitly (e.g. "
                        "[-.inf, .inf]) to override.",
                        getattr(model, "__name__", "?"),
                    )
            except Exception as e:
                # A user-defined bounds() that fails is a user error; silently
                # dropping it would run an unconstrained fit.
                raise ModelError(
                    f"bounds() of model '{getattr(model, '__name__', '?')}' failed: "
                    f"{type(e).__name__}: {e}",
                    model_name=getattr(model, "__name__", None),
                    model_type="custom",
                    suggestion="Fix bounds() or remove it, or set fitting.bounds explicitly",
                ) from e

        # Extract additional fit kwargs
        fit_kwargs: dict[str, Any] = {}

        # Method
        method = fitting_config.get("method")
        if method:
            fit_kwargs["method"] = method

        # Tolerances (convert strings to float to handle scientific notation)
        for tol_key in ["ftol", "xtol", "gtol"]:
            tol_val = fitting_config.get(tol_key)
            if tol_val is not None:
                # YAML may parse scientific notation as strings (e.g., '1e-10')
                try:
                    fit_kwargs[tol_key] = float(tol_val)
                except (TypeError, ValueError) as exc:
                    raise ConfigError(
                        f"fitting.{tol_key} must be a number, got {tol_val!r}"
                    ) from exc

        # Max iterations
        max_nfev = fitting_config.get("max_nfev")
        if max_nfev is not None:
            # YAML may deliver '100' (quoted) or 100.0; require a positive integer
            try:
                nfev = int(max_nfev)
                if isinstance(max_nfev, bool) or nfev != float(max_nfev) or nfev <= 0:
                    raise ValueError(max_nfev)
            except (TypeError, ValueError, OverflowError) as e:
                raise ConfigError(
                    f"fitting.max_nfev must be a positive integer, got {max_nfev!r}",
                    suggestion="Use e.g. max_nfev: 100",
                ) from e
            fit_kwargs["max_nfev"] = nfev

        # Loss function
        loss = fitting_config.get("loss")
        if loss is not None:
            fit_kwargs["loss"] = loss

        # Sigma handling
        absolute_sigma = cfg_get(fitting_config, "absolute_sigma", False)
        # Same rule as curve_fit: bool / np.bool_ / the integers 0 and 1 only.
        try:
            absolute_sigma = coerce_absolute_sigma(absolute_sigma)
        except TypeError:
            raise ConfigError(
                f"fitting.absolute_sigma must be true or false, got {absolute_sigma!r}",
                suggestion="Use an unquoted YAML boolean: `absolute_sigma: true`.",
            ) from None
        fit_kwargs["absolute_sigma"] = bool(absolute_sigma)

        # Check finite
        check_finite = cfg_get(fitting_config, "check_finite", True)
        if not isinstance(check_finite, bool):
            raise ConfigError(
                f"fitting.check_finite must be true or false, got {check_finite!r}",
                suggestion="Use an unquoted YAML boolean: `check_finite: true`.",
            )
        fit_kwargs["check_finite"] = check_finite

        if method == "hybrid_streaming":
            self._drop_unsupported_hybrid_options(fit_kwargs)

        return p0, bounds, fit_kwargs

    @staticmethod
    def _drop_unsupported_hybrid_options(fit_kwargs: dict[str, Any]) -> None:
        """Drop the options ``method: hybrid_streaming`` cannot honour.

        The hybrid engine has no ``ftol``/``xtol``/``gtol``/``max_nfev`` (its
        stopping rules are Gauss-Newton iteration/tolerance settings with
        different semantics, so there is no exact mapping) and always minimises
        the plain least-squares cost. The options are dropped with a warning;
        a robust ``loss`` would change the objective, so it is rejected.
        """
        loss = fit_kwargs.get("loss", "linear")
        if loss != "linear":
            raise ConfigError(
                f"fitting.loss={loss!r} is not supported by method "
                "'hybrid_streaming' (it minimises the linear least-squares cost)",
                suggestion="Use method: trf for a robust loss, or loss: linear.",
            )
        fit_kwargs.pop("loss", None)
        dropped = [k for k in ("ftol", "xtol", "gtol", "max_nfev") if k in fit_kwargs]
        for key in dropped:
            del fit_kwargs[key]
        if dropped:
            logger.warning(
                "method 'hybrid_streaming' has no equivalent of fitting.%s; "
                "ignored. It stops on its own Gauss-Newton settings.",
                ", fitting.".join(dropped),
            )

    def _execute_fit(
        self,
        model: Any,
        xdata: np.ndarray,
        ydata: np.ndarray,
        p0: np.ndarray | None,
        sigma: np.ndarray | None,
        bounds: tuple | None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Execute curve fit and return result dict.

        Parameters
        ----------
        model : callable
            Model function. For 1D: f(x, *params). For 2D: f(xy, *params).
        xdata : ndarray
            Independent variable data. For 1D: shape (n,). For 2D: shape (2, n).
        ydata : ndarray
            Dependent variable data. Shape (n,) for both 1D and 2D.
        p0 : ndarray or None
            Initial parameter guess.
        sigma : ndarray or None
            Uncertainties in ydata.
        bounds : tuple or None
            Parameter bounds as (lower, upper).
        **kwargs
            Additional keyword arguments for curve_fit.

        Returns
        -------
        dict
            Result dictionary with popt, pcov, success, message, etc.

        Raises
        ------
        FitError
            If curve fitting fails.
        """
        import nlsq

        # Determine number of data points (accounting for 2D xdata)
        if xdata.ndim == 2:
            n_points = xdata.shape[1]
        else:
            n_points = len(xdata)

        try:
            # Build curve_fit arguments
            fit_args: dict[str, Any] = {
                "f": model,
                "xdata": xdata,
                "ydata": ydata,
            }

            if p0 is not None:
                fit_args["p0"] = p0

            if sigma is not None:
                fit_args["sigma"] = sigma

            if bounds is not None:
                fit_args["bounds"] = bounds

            # Add remaining kwargs
            fit_args.update(kwargs)

            if kwargs.get("method") == "hybrid_streaming":
                from nlsq.streaming.strategy import scipy_layout_to_points_first

                # that engine takes multi-dimensional x points-first (n, k); the
                # loader (like scipy) hands over (k, n). No-op for 1-D x.
                fit_args["f"], fit_args["xdata"] = scipy_layout_to_points_first(
                    model, xdata
                )

            # Execute fit
            result = nlsq.curve_fit(**fit_args)

            # Handle tuple return (popt, pcov) vs CurveFitResult
            if isinstance(result, tuple):
                popt, pcov = result
                result_dict = {
                    "popt": np.asarray(popt).tolist(),
                    "pcov": np.asarray(pcov).tolist(),
                    "success": True,
                    "message": "Optimization converged",
                    "nfev": 0,  # Not available in tuple return
                    # Needed by ResultExporter._calculate_statistics for
                    # r_squared; the CurveFitResult branch below already
                    # sets this, so omitting it here silently drops
                    # r_squared only for callers that get a plain tuple back.
                    "ydata": ydata.tolist(),
                    "absolute_sigma": bool(kwargs.get("absolute_sigma", False)),
                }
            else:
                # CurveFitResult object
                result_dict = {
                    "popt": np.asarray(result.popt).tolist(),
                    "pcov": np.asarray(result.pcov).tolist()
                    if result.pcov is not None
                    else [],
                    "success": getattr(result, "success", True),
                    "message": getattr(result, "message", "Optimization converged"),
                    "nfev": getattr(result, "nfev", 0),
                    "nit": getattr(result, "nit", None),
                    "njev": getattr(result, "njev", 0),
                    "cost": getattr(result, "cost", None),
                }

                # Add residuals if available
                if hasattr(result, "fun") and result.fun is not None:
                    result_dict["fun"] = np.asarray(result.fun).tolist()

                # Store ydata for statistics calculation
                result_dict["ydata"] = ydata.tolist()
                # Noise-scale flag, needed to pick the confidence-band quantile
                result_dict["absolute_sigma"] = bool(
                    kwargs.get("absolute_sigma", False)
                )

                # `fun` above is sigma-weighted; the exporter needs sigma to
                # recover data-scale residuals for rmse and r_squared.
                if sigma is not None:
                    result_dict["sigma"] = np.asarray(sigma).tolist()

            return result_dict

        except ValueError as e:
            error_msg = str(e)

            # Check for underdetermined system
            if (
                "underdetermined" in error_msg.lower()
                or "fewer data points" in error_msg.lower()
            ):
                raise FitError(
                    "Curve fitting failed: insufficient data points for number of parameters",
                    context={"n_points": n_points, "error": error_msg},
                    suggestion="Provide more data points or use a simpler model with fewer parameters",
                ) from e

            # Check for convergence failure
            if "covariance" in error_msg.lower() or "singular" in error_msg.lower():
                raise FitError(
                    "Curve fitting failed: could not estimate covariance",
                    context={"error": error_msg},
                    suggestion="Try different initial parameters or check that the model is appropriate for the data",
                ) from e

            raise FitError(
                f"Curve fitting failed: {e}",
                suggestion="Check initial parameters and bounds",
            ) from e

        except RuntimeError as e:
            error_msg = str(e)

            # Only the explicit option names: a bare "max" also matches
            # unrelated errors (e.g. "exceeds xmax of the lookup table").
            if "maxfev" in error_msg.lower() or "max_nfev" in error_msg.lower():
                raise FitError(
                    "Curve fitting failed: maximum function evaluations exceeded",
                    context={"error": error_msg},
                    suggestion="Increase max_nfev or improve initial parameter guess",
                ) from e

            raise FitError(
                f"Curve fitting failed: {e}",
                suggestion="Check model function and input data",
            ) from e

        except Exception as e:
            raise FitError(
                f"Unexpected error during curve fitting: {e}",
                suggestion="Check model function, data, and configuration",
            ) from e
