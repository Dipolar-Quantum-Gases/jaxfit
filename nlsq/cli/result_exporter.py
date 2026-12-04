"""Result exporter module for NLSQ CLI.

This module provides the ResultExporter class for exporting curve fitting
results in multiple formats (JSON, CSV, stdout).

Supported Export Formats
------------------------
- JSON: Full metadata with nested structure
- CSV: Flattened parameter name/value/uncertainty rows
- stdout: JSON format for piping to other tools

Example Usage
-------------
>>> from nlsq.cli.result_exporter import ResultExporter
>>>
>>> exporter = ResultExporter()
>>> result = {"popt": [1.0, 0.5], "pcov": [[0.01, 0], [0, 0.02]], ...}
>>> config = {"export": {"results_file": "output.json", "format": "json"}}
>>> exporter.export(result, config)
"""

import csv
import io
import json
import math
import os
import secrets
import stat
from pathlib import Path
from typing import Any

import numpy as np

from nlsq.cli.errors import CLIError, cfg_bool, cfg_get


def _as_numpy(obj: Any) -> Any:
    """Convert array-likes that are not numpy (e.g. ``jax.Array``) to ndarray."""
    if not isinstance(obj, (np.ndarray, np.generic)) and hasattr(obj, "__array__"):
        return np.asarray(obj)
    return obj


def _sanitize_nonfinite(obj: Any) -> Any:
    """Recursively replace non-finite floats with None for spec-compliant JSON.

    JSON RFC 8259 does not allow NaN or Infinity literals. Python's json module
    emits them by default (allow_nan=True), which breaks strict parsers.

    Handles: Python float, numpy scalars (np.floating), numpy arrays (converted
    to list first so elements are walked), dicts, lists, and tuples (as lists).
    Does not handle other numpy types (np.integer etc.) — those serialize cleanly.
    Non-numpy array-likes (``jax.Array``) are converted via ``np.asarray`` first.
    """
    obj = _as_numpy(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    # numpy scalar floats (np.float32, np.float64, …)
    if isinstance(obj, np.floating) and not math.isfinite(float(obj)):
        return None
    # numpy arrays — convert to list so element-level walk applies
    if isinstance(obj, np.ndarray):
        return _sanitize_nonfinite(obj.tolist())
    if isinstance(obj, dict):
        return {k: _sanitize_nonfinite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_nonfinite(v) for v in obj]
    return obj


def _atomic_write(path: Path, text: str, newline: str | None = None) -> None:
    """Write ``text`` to a temp file beside ``path`` then ``os.replace`` it."""
    # os.open(0o666) lets the kernel apply the umask; toggling os.umask is process-wide
    # and races with other threads (batch ThreadPoolExecutor).
    # shortcut: mode is sampled by stat() then applied before replace(); an uncoordinated
    # second process chmod/replacing the destination in between wins or loses the mode.
    # Upgrade to a shared lock file (or always-0600 exports) if exports become sensitive.
    # not derived from path.name: a name near NAME_MAX would make the temp name too long
    tmp = str(path.parent / f".nlsq-{secrets.token_hex(8)}.tmp")
    try:
        existing_mode = stat.S_IMODE(path.stat().st_mode)
    except FileNotFoundError:
        existing_mode = None
    fd = os.open(
        tmp,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
        0o600 if existing_mode is not None else 0o666,
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline=newline) as f:
            f.write(text)
        if existing_mode is not None:
            os.chmod(tmp, existing_mode)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _dumps(data: dict[str, Any]) -> str:
    """Serialize to strict JSON *before* any file is touched; CLIError on failure."""
    try:
        return json.dumps(
            _sanitize_nonfinite(data),
            cls=NumpyJSONEncoder,
            indent=2,
            allow_nan=False,
        )
    except (TypeError, ValueError) as e:
        raise CLIError(f"Failed to serialize export data: {e}") from e


class NumpyJSONEncoder(json.JSONEncoder):
    """Custom JSON encoder that handles numpy arrays and types."""

    def default(self, obj: Any) -> Any:
        """Convert numpy types to JSON-serializable types.

        Parameters
        ----------
        obj : Any
            Object to convert.

        Returns
        -------
        Any
            JSON-serializable object.
        """
        obj = _as_numpy(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer, np.int_)):
            return int(obj)
        if isinstance(obj, (np.floating, np.float64)):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)


class ResultExporter:
    """Exporter for curve fitting results.

    Exports fit results to JSON, CSV, or stdout formats with full
    metadata including parameters, covariance, uncertainties, statistics,
    and convergence information.

    Attributes
    ----------
    None

    Methods
    -------
    export(result, config)
        Export fit result to configured format(s).

    Examples
    --------
    >>> exporter = ResultExporter()
    >>> result = {"popt": [1.0, 0.5], "pcov": [[0.01, 0], [0, 0.02]]}
    >>> config = {"export": {"results_file": "results.json", "format": "json"}}
    >>> exporter.export(result, config)
    """

    def export(self, result: dict[str, Any], config: dict[str, Any]) -> None:
        """Export fit result to configured format(s).

        Parameters
        ----------
        result : dict
            Fit result dictionary containing:
            - popt: Fitted parameters (ndarray or list)
            - pcov: Covariance matrix (ndarray or list)
            - success: bool indicating fit success
            - message: str with convergence message
            - nfev: Number of function evaluations
            - njev: Number of Jacobian evaluations (optional)
            - cost: Final cost value (optional)
            - fun: Residual vector (optional)
        config : dict
            Export configuration containing:
            - export.results_file: Output file path
            - export.format: "json" or "csv"
            - export.stdout: bool to output to stdout
            - export.skip_file_on_stdout: bool to skip file when stdout active
            - metadata: Workflow metadata (optional)
            - model: Model configuration (optional)

        Raises
        ------
        CLIError
            If export fails due to file or format issues.
        """
        export_config = config.get("export") or {}
        fmt = export_config.get("format")
        if fmt is None:
            # No explicit format (absent or bare YAML key): infer from suffix
            suffix = Path(str(export_config.get("results_file") or "")).suffix.lower()
            fmt = "csv" if suffix == ".csv" else "json"
        output_format = str(fmt).lower()
        stdout_mode = cfg_bool(export_config, "stdout", False, "export")
        skip_file = cfg_bool(export_config, "skip_file_on_stdout", False, "export")

        # Prepare export data
        export_data = self._prepare_export_data(result, config)

        # Export to stdout if requested
        if stdout_mode:
            self._export_stdout(export_data)

            # Skip file writing if configured
            if skip_file:
                return

        # Get output file path
        results_file = export_config.get("results_file")
        if results_file is None and not stdout_mode:
            raise CLIError(
                "No output file specified for export",
                suggestion="Set export.results_file in config or use export.stdout: true",
            )

        if results_file is not None:
            output_path = Path(results_file)
            input_file = (config.get("data") or {}).get("input_file")
            if input_file and output_path.resolve() == Path(input_file).resolve():
                raise CLIError("Results file must not overwrite the input data file")
            model_config = config.get("model") or {}
            model_file = (
                model_config.get("path")
                if model_config.get("type") == "custom"
                else None
            )
            if model_file and output_path.resolve() == Path(model_file).resolve():
                raise CLIError("Results file must not overwrite the custom model file")

            # Ensure parent directory exists
            try:
                output_path.parent.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                raise CLIError(
                    f"Cannot create results directory: {e}",
                    context={"output_path": str(output_path)},
                ) from e

            # Export based on format
            if output_format == "json":
                self._export_json(export_data, output_path)
            elif output_format == "csv":
                self._export_csv(export_data, output_path)
            else:
                raise CLIError(
                    f"Unsupported export format: {output_format}",
                    context={"format": output_format},
                    suggestion="Supported formats are: json, csv",
                )

    def _prepare_export_data(
        self,
        result: dict[str, Any],
        config: dict[str, Any],
    ) -> dict[str, Any]:
        """Prepare export data with full metadata.

        Parameters
        ----------
        result : dict
            Fit result dictionary.
        config : dict
            Export configuration.

        Returns
        -------
        dict
            Prepared export data with all metadata.
        """
        # Extract parameters
        # atleast_1d: a 0-d popt (np.float64) would otherwise break len() in CSV
        popt = np.atleast_1d(
            _as_numpy(result.get("popt", result.get("x", [])))
        ).tolist()

        pcov = _as_numpy(result.get("pcov", []))
        if isinstance(pcov, np.ndarray):
            pcov = pcov.tolist()

        # Calculate uncertainties from covariance diagonal
        uncertainties: list[float] = []
        uncertainty_warnings: list[str] = []
        if pcov is not None:
            pcov_arr = np.asarray(pcov)
            # `if pcov:` on an ndarray raises ValueError — use explicit None check.
            # Also guard against singular/negative-diagonal covariance (produces NaN).
            if pcov_arr.ndim == 2 and pcov_arr.size > 0:
                diag = np.diag(pcov_arr).astype(float)
                # inf variance (singular fit) stays inf; negative/NaN -> NaN.
                valid = diag >= 0
                uncertainties = np.sqrt(np.where(valid, diag, np.nan)).tolist()
                uncertainty_warnings = [
                    f"invalid variance (negative or NaN) for parameter {i}"
                    for i in np.flatnonzero(~valid)
                ]
                # An all-inf covariance is how the library marks one it could not
                # estimate (n < p, singular Jacobian); it is exported as null. A
                # single inf entry (one unidentifiable parameter) is left as is.
                if np.isposinf(diag).all():
                    uncertainty_warnings.append(
                        "covariance could not be estimated (underdetermined fit "
                        "or singular Jacobian); parameter uncertainties are null"
                    )

        # Calculate statistics
        statistics = self._calculate_statistics(result)

        # Extract convergence info
        convergence = {
            # nit is optimizer iterations; nfev counts function evaluations
            # (reported separately below). None when the fit gave no nit.
            "iterations": result.get("nit"),
            "function_evals": result.get("nfev", 0),
            "jacobian_evals": result.get("njev", 0),
            "status": "success" if result.get("success", False) else "failed",
            "message": result.get("message", ""),
        }

        if "cost" in result:
            convergence["final_cost"] = (
                float(result["cost"]) if result["cost"] is not None else None
            )

        # Extract metadata from config
        metadata_config = config.get("metadata") or {}
        model_config = config.get("model") or {}

        # YAML may yield dates etc.; stringify non-JSON scalars so export can't fail.
        def _scalar(v: Any) -> Any:
            return v if v is None or isinstance(v, (str, int, float, bool)) else str(v)

        metadata = {
            "workflow_name": _scalar(
                cfg_get(metadata_config, "workflow_name", "unknown")
            ),
            "dataset_id": _scalar(cfg_get(metadata_config, "dataset_id", "unknown")),
            "model_id": _scalar(
                cfg_get(
                    model_config, "name", cfg_get(model_config, "function", "custom")
                )
            ),
        }

        # Build export data
        export_data = {
            "popt": popt,
            "pcov": pcov,
            "uncertainties": uncertainties,
            "statistics": statistics,
            "convergence": convergence,
            "metadata": metadata,
        }

        if uncertainty_warnings:
            export_data["uncertainty_warnings"] = uncertainty_warnings

        # Include parameter names if available
        param_names = (config.get("model") or {}).get("parameter_names")
        if param_names:
            export_data["parameter_names"] = param_names

        return export_data

    def _calculate_statistics(self, result: dict[str, Any]) -> dict[str, Any]:
        """Calculate fit statistics from result.

        Parameters
        ----------
        result : dict
            Fit result dictionary.

        Returns
        -------
        dict
            Statistics dictionary with r_squared, rmse, chi_squared, etc.
        """
        statistics: dict[str, Any] = {}

        # Get residuals if available
        fun = result.get("fun")
        if fun is not None:
            residuals = np.asarray(fun)
            if residuals.dtype.kind in "iubf":  # square in float64, not int32/float32
                residuals = residuals.astype(np.float64)

            if not np.all(np.isfinite(residuals)):
                statistics["statistics_warnings"] = (
                    "residuals contain non-finite values"
                )
            else:
                # Chi-squared is defined on the *weighted* residuals, which is
                # exactly what the optimizer's `fun` vector holds.
                statistics["chi_squared"] = float(np.sum(residuals**2))

                # RMSE and R^2 are goodness-of-fit measures in data units, so
                # they need the RAW residuals. With sigma weighting `fun` is
                # (model - ydata)/sigma, and mixing that against an unweighted
                # ss_tot deflates r_squared by roughly 1/sigma**2. Un-weight
                # first when the caller told us the sigma that was used.
                sigma = result.get("sigma")
                if sigma is not None:
                    sigma_arr = np.asarray(sigma, dtype=float)
                    # `fun` can be longer than sigma when the fit ran with a
                    # padded flength. We cannot un-weight in that case, and
                    # reporting the weighted values as if they were data-scale
                    # would be worse than reporting nothing, so skip these two
                    # statistics and say why. chi_squared above stays valid.
                    if sigma_arr.ndim and sigma_arr.shape != residuals.shape:
                        statistics["statistics_warnings"] = (
                            "sigma shape does not match residuals; "
                            "rmse and r_squared omitted"
                        )
                        return statistics
                    if sigma_arr.ndim:
                        # sigma=inf rows have zero weight: not part of the sample
                        used = ~np.isinf(sigma_arr)
                        residuals, sigma_arr = residuals[used], sigma_arr[used]
                        ydata = result.get("ydata")
                        if ydata is not None and np.shape(ydata) == used.shape:
                            result = {**result, "ydata": np.asarray(ydata)[used]}
                    residuals = residuals * sigma_arr

                # RMSE
                statistics["rmse"] = float(np.sqrt(np.mean(residuals**2)))

                # R-squared if ydata is available — gated here so NaN residuals
                # don't silently produce a NaN r_squared outside the warning path.
                ydata = result.get("ydata")
                if ydata is not None:
                    y = np.asarray(ydata, dtype=float)  # float32 sums overflow
                    ss_res = np.sum(residuals**2)
                    ss_tot = np.sum((y - np.mean(y)) ** 2)
                    if np.isfinite(ss_tot) and ss_tot > 0:
                        statistics["r_squared"] = float(1 - ss_res / ss_tot)

        # Copy any existing statistics
        if "r_squared" in result:
            statistics["r_squared"] = float(result["r_squared"])
        if "rmse" in result:
            statistics["rmse"] = float(result["rmse"])
        if "chi_squared" in result:
            statistics["chi_squared"] = float(result["chi_squared"])

        # Cost is related to sum of squared residuals
        if "cost" in result and result["cost"] is not None:
            # cost = 0.5 * sum(residuals**2) for least squares
            statistics["cost"] = float(result["cost"])

        return statistics

    def _export_json(self, data: dict[str, Any], output_path: Path) -> None:
        """Export data to JSON format.

        Parameters
        ----------
        data : dict
            Export data dictionary.
        output_path : Path
            Output file path.
        """
        text = _dumps(data)
        try:
            _atomic_write(output_path, text)
        except OSError as e:
            raise CLIError(
                f"Failed to write JSON file: {e}",
                context={"output_path": str(output_path)},
            ) from e

    def _export_csv(self, data: dict[str, Any], output_path: Path) -> None:
        """Export data to CSV format with flattened rows.

        Creates a CSV with parameter name/value/uncertainty rows,
        plus statistics as separate rows.

        Parameters
        ----------
        data : dict
            Export data dictionary.
        output_path : Path
            Output file path.
        """
        popt = np.atleast_1d(data.get("popt", [])).tolist()
        # Copy to avoid mutating the caller's dict in-place
        uncertainties = list(data.get("uncertainties", []))
        statistics = data.get("statistics", {})
        param_names = data.get("parameter_names", [])
        param_names = (
            [param_names] if isinstance(param_names, str) else list(param_names)
        )

        # Pad uncertainties to match popt length
        while len(uncertainties) < len(popt):
            uncertainties.append(float("nan"))

        if len(param_names) > len(popt):
            raise CLIError(
                f"{len(param_names)} parameter names given for {len(popt)} parameters",
                context={"output_path": str(output_path)},
            )

        # Extend (not replace) param names — preserve any names already provided
        while len(param_names) < len(popt):
            param_names.append(f"p{len(param_names)}")

        try:
            with io.StringIO(newline="") as f:
                writer = csv.writer(f, quoting=csv.QUOTE_MINIMAL)

                # Write header
                writer.writerow(["name", "value", "uncertainty", "type"])

                # Write parameter rows
                for i, (name, value, uncertainty) in enumerate(
                    zip(param_names, popt, uncertainties, strict=False),
                ):
                    writer.writerow([name, value, uncertainty, "parameter"])

                # Write statistics rows
                for stat_name, stat_value in statistics.items():
                    writer.writerow([stat_name, stat_value, "", "statistic"])

                # Write metadata
                metadata = data.get("metadata", {})
                for meta_name, meta_value in metadata.items():
                    writer.writerow([meta_name, meta_value, "", "metadata"])

                # Write convergence info
                convergence = data.get("convergence", {})
                for conv_name, conv_value in convergence.items():
                    writer.writerow([conv_name, conv_value, "", "convergence"])

                _atomic_write(output_path, f.getvalue(), newline="")

        except OSError as e:
            raise CLIError(
                f"Failed to write CSV file: {e}",
                context={"output_path": str(output_path)},
            ) from e

    def _export_stdout(self, data: dict[str, Any]) -> None:
        """Export data to stdout in JSON format.

        Parameters
        ----------
        data : dict
            Export data dictionary.
        """
        print(_dumps(data))
