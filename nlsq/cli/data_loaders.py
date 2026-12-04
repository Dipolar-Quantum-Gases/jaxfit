"""Data loading module for NLSQ CLI.

This module provides a DataLoader class for loading data from multiple formats:
- ASCII text files (.txt, .dat, .asc)
- CSV files (.csv)
- NumPy compressed archives (.npz)
- HDF5 files (.h5, .hdf5)

The module supports:
- Automatic format detection from file extension
- Configurable column/key selection
- Optional sigma/uncertainty loading
- Data validation (NaN/Inf rejection, minimum points)
- Both 1D (x, y, sigma) and 2D/3D surface (x, y, z, sigma) data

Example Usage
-------------
1D Data (curve fitting):
>>> from nlsq.cli.data_loaders import DataLoader
>>> loader = DataLoader()
>>> config = {
...     "format": "auto",
...     "columns": {"x": 0, "y": 1, "sigma": 2},
...     "ascii": {"comment_char": "#"},
... }
>>> xdata, ydata, sigma = loader.load("data.txt", config)

2D Data (surface fitting):
>>> config = {
...     "format": "auto",
...     "columns": {"x": 0, "y": 1, "z": 2, "sigma": 3},  # z present = 2D mode
... }
>>> xdata, ydata, sigma = loader.load("surface.txt", config)
>>> # xdata shape: (2, n_points) - stacked x, y coordinates
>>> # ydata shape: (n_points,) - z values (dependent variable)
"""

import csv
import itertools
import logging
import math
import numbers
import os
import zipfile
from collections.abc import Iterable, Iterator
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from nlsq.cli.errors import DataLoadError, cfg_get

# CLI default per-array cap. HDF5 sizes are checked from metadata before any
# allocation, so this only needs to stop absurd/compressed-bomb headers while
# keeping the documented 100M+ point workflows loadable.
_DEFAULT_MAX_LOAD_ELEMENTS = 2_000_000_000

logger = logging.getLogger("nlsq.cli.data_loaders")


def _max_load_elements(file_path: Path, file_format: str) -> int:
    """Per-array element cap for HDF5/NPZ loads (env ``NLSQ_MAX_LOAD_ELEMENTS``)."""
    raw = os.environ.get("NLSQ_MAX_LOAD_ELEMENTS")
    if raw is None:
        return _DEFAULT_MAX_LOAD_ELEMENTS
    try:
        limit = int(raw)
        if limit < 1:
            raise ValueError
    except ValueError:
        raise DataLoadError(
            f"NLSQ_MAX_LOAD_ELEMENTS must be a positive integer, got {raw!r}",
            file_path=file_path,
            file_format=file_format,
        ) from None
    return limit


def _check_load_size(
    n: int, name: str, file_path: Path, file_format: str, limit: int
) -> None:
    if n > limit:
        raise DataLoadError(
            f"Array '{name}' declares {n:,} elements, above the load limit of "
            f"{limit:,}",
            file_path=file_path,
            file_format=file_format,
            suggestion="Raise NLSQ_MAX_LOAD_ELEMENTS if this file is trusted.",
        )


# =============================================================================
# Format Extension Mappings
# =============================================================================

EXTENSION_FORMAT_MAP: dict[str, str] = {
    ".txt": "ascii",
    ".dat": "ascii",
    ".asc": "ascii",
    ".csv": "csv",
    ".npz": "npz",
    ".h5": "hdf5",
    ".hdf5": "hdf5",
}

SUPPORTED_FORMATS = {"ascii", "csv", "npz", "hdf5"}


# =============================================================================
# DataLoader Class
# =============================================================================


def _real_float(arr: np.ndarray, key: str, file_path: Path) -> np.ndarray:
    """float64 view of ``arr``; complex data would silently lose its imaginary part."""
    if np.iscomplexobj(arr) and np.any(arr.imag != 0):
        raise DataLoadError(
            f"Array '{key}' is complex; only real-valued data can be fitted",
            file_path=file_path,
            file_format="npz",
        )
    return np.real(arr).astype(np.float64, copy=False)


def _flatten_recording(
    shapes: dict[str, tuple[int, ...]], name: str, arr: np.ndarray
) -> np.ndarray:
    """Flatten ``arr``, recording its stored shape under ``name`` for _check_aligned."""
    shapes[name] = arr.shape
    return arr.reshape(-1)


def _check_aligned(
    shapes: dict[str, tuple[int, ...]], file_path: Path, fmt: str
) -> None:
    """Reject arrays whose stored shapes differ, before they are flattened.

    Flattening erases a (2, 3) vs (3, 2) mismatch and would pair observations
    wrongly. Singleton axes are ignored, so (n,) and (n, 1) still align.
    """
    squeezed = {k: tuple(d for d in v if d != 1) for k, v in shapes.items()}
    if len(set(squeezed.values())) > 1:
        raise DataLoadError(
            "Arrays have incompatible shapes: "
            + ", ".join(f"{k}={shapes[k]}" for k in shapes),
            file_path=file_path,
            file_format=fmt,
            suggestion="x, y (and sigma) must be stored with the same shape.",
        )


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _scan_line(line: str, delimiter: str, state: int = 0) -> tuple[str, int]:
    """Cut ``line`` at the first ``#`` outside a quoted field, following the
    ``csv`` module's quoting rule: a quote opens a field only at its start, so a
    quote inside an unquoted field (``5" tube``) is literal.

    States: 0 start of field, 1 inside an unquoted field, 2 inside a quoted
    field, 3 a quote seen inside a quoted field. Returns ``(kept, end_state)``.
    """
    for i, ch in enumerate(line):
        if state == 2:
            if ch == '"':
                state = 3
            continue
        if ch == "#":
            return line[:i], 0
        if ch == delimiter:
            state = 0
        elif (state == 0 and ch == '"') or (state == 3 and ch == '"'):
            state = 2
        else:
            state = 1
    return line, state


def _strip_unquoted_comment(line: str, delimiter: str = ",") -> str:
    """Cut ``line`` at the first ``#`` that is not inside a quoted field."""
    return _scan_line(line, delimiter)[0]


def _logical_records(lines: Iterable[str], delimiter: str = ",") -> Iterator[str]:
    """Yield comment-stripped CSV records; quoted fields may span lines.

    This is the one record parser for header detection and data rows. If a
    quoted field is still open at EOF, the pending physical lines are yielded one
    by one (each scanned on its own), so an unbalanced quote cannot swallow the
    following rows.
    """
    pending: list[str] = []
    raws: list[str] = []
    state = 0
    for raw in lines:
        line = raw.rstrip("\r\n")
        raws.append(line)
        kept, state = _scan_line(line, delimiter, 0 if state in (0, 1, 3) else state)
        pending.append(kept)
        if state != 2:
            yield "\n".join(pending)
            pending, raws, state = [], [], 0
    for line in raws:  # quote still open at EOF
        yield _strip_unquoted_comment(line, delimiter)


# Declared element count above which unallocated HDF5 chunks are rejected.
_HDF5_SPARSE_CHECK_MIN_ELEMENTS = 10_000_000


class DataLoader:
    """Data loader supporting multiple file formats and data dimensions.

    Loads data from ASCII, CSV, NPZ, and HDF5 formats with automatic
    format detection and configurable column/key selection. Supports both
    1D curve fitting data (x, y, sigma) and 2D surface fitting data
    (x, y, z, sigma).

    Data Modes
    ----------
    1D Mode (default):
        - Columns: x, y, sigma (optional)
        - xdata: 1D array of shape (n_points,)
        - ydata: 1D array of shape (n_points,)
        - Model signature: ``f(x, *params)``

    2D Mode (when z column is specified):
        - Columns: x, y, z, sigma (optional)
        - xdata: 2D array of shape (2, n_points) where xdata[0]=x, xdata[1]=y
        - ydata: 1D array of shape (n_points,) containing z values
        - Model signature: ``f(xy, *params)`` where xy[0]=x, xy[1]=y

    Methods
    -------
    load(file_path, config)
        Load data from file and return (xdata, ydata, sigma) tuple.
    detect_format(file_path, config)
        Detect file format from extension or config.
    is_2d_data(config)
        Check if configuration specifies 2D surface data.

    Examples
    --------
    1D data (curve fitting):
    >>> loader = DataLoader()
    >>> config = {
    ...     "format": "csv",
    ...     "columns": {"x": "time", "y": "signal", "sigma": None},
    ...     "csv": {"header": True, "delimiter": ","},
    ... }
    >>> x, y, sigma = loader.load("experiment.csv", config)

    2D data (surface fitting):
    >>> config = {
    ...     "format": "csv",
    ...     "columns": {"x": "pos_x", "y": "pos_y", "z": "intensity", "sigma": "error"},
    ... }
    >>> xy, z, sigma = loader.load("surface.csv", config)
    >>> # xy.shape = (2, n_points), z.shape = (n_points,)
    """

    def is_2d_data(
        self, config: dict[str, Any], file_format: str | None = None
    ) -> bool:
        """Check if configuration specifies 2D surface data.

        2D mode is enabled when a 'z' column/key is specified in the
        configuration. In 2D mode, x and y are independent variables
        (coordinates) and z is the dependent variable.

        Parameters
        ----------
        config : dict
            Configuration dictionary.
        file_format : str, optional
            ``"ascii"``, ``"csv"``, ``"npz"`` or ``"hdf5"``: only that format's
            section is consulted. ``None`` consults every section.

        Returns
        -------
        bool
            True if 2D surface data mode, False for 1D curve data.
        """
        return any(
            (config.get(section) or {}).get(key) is not None
            for section, key, formats in (
                ("columns", "z", ("ascii", "csv")),
                ("npz", "z_key", ("npz",)),
                ("hdf5", "z_path", ("hdf5",)),
            )
            if file_format is None or file_format in formats
        )

    def load(
        self,
        file_path: str | Path,
        config: dict[str, Any],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64] | None]:
        """Load data from file.

        Parameters
        ----------
        file_path : str or Path
            Path to the data file.
        config : dict
            Configuration dictionary containing format-specific options.
            Required keys depend on format:
            - All formats: "format" (or "auto" for detection)
            - ASCII/CSV: "columns" dict with "x", "y", "z" (optional), "sigma" keys
            - NPZ: "npz" dict with "x_key", "y_key", "z_key" (optional), "sigma_key"
            - HDF5: "hdf5" dict with "x_path", "y_path", "z_path" (optional), "sigma_path"

        Returns
        -------
        tuple[ndarray, ndarray, ndarray | None]
            For 1D data: (xdata, ydata, sigma) where xdata/ydata are 1D arrays.
            For 2D data: (xdata, ydata, sigma) where xdata is shape (2, n_points)
            with xdata[0]=x, xdata[1]=y and ydata is shape (n_points,) containing
            z values. sigma may be None if not provided.

        Raises
        ------
        DataLoadError
            If file cannot be loaded or data is invalid.
        """
        file_path = Path(file_path)

        # Check file exists
        if not file_path.exists():
            raise DataLoadError(
                f"Data file not found: {file_path}",
                file_path=file_path,
                suggestion="Check that the file path is correct and the file exists.",
            )

        # Detect or get format
        file_format = self.detect_format(file_path, config)

        # a `columns:` heading with nothing under it parses as None; rejected for
        # every format, like the desktop import, and before anything reads it
        blank = config.get("columns", {})
        if blank is None or (isinstance(blank, str) and not blank.strip()):
            raise DataLoadError(
                "data.columns is blank, so no data was loaded",
                file_path=file_path,
                suggestion="List the columns under it as a mapping (for example x: 0 "
                "and y: 1), or delete the 'columns:' line to use the default columns.",
            )

        # Determine if this is 2D surface data
        is_2d = self.is_2d_data(config, file_format)

        # YAML `x: yes` parses to True; bool is an int subclass and would index
        # numpy as a boolean mask instead of a column.
        # only the text loaders read `columns`; it is inactive for NPZ/HDF5
        columns = config.get("columns") if file_format in ("ascii", "csv") else None
        for key, col in (columns or {}).items():
            if isinstance(col, bool):
                raise DataLoadError(
                    f"columns.{key} must be a column index or name, got boolean {col}",
                    file_path=file_path,
                    suggestion="Quote YAML values such as yes/no/on/off, or use an integer index.",
                )
            # A negative index would silently select a trailing column (e.g. sigma).
            if isinstance(col, numbers.Integral) and col < 0:
                raise DataLoadError(
                    f"columns.{key} must be a non-negative column index, got {col}",
                    file_path=file_path,
                    suggestion="Use a zero-based column index or a header name.",
                )

        # Load data based on format
        if file_format == "ascii":
            xdata, ydata, sigma = self._load_ascii(file_path, config, is_2d)
        elif file_format == "csv":
            xdata, ydata, sigma = self._load_csv(file_path, config, is_2d)
        elif file_format == "npz":
            xdata, ydata, sigma = self._load_npz(file_path, config, is_2d)
        elif file_format == "hdf5":
            xdata, ydata, sigma = self._load_hdf5(file_path, config, is_2d)
        else:
            raise DataLoadError(
                f"Unsupported format: {file_format}",
                file_path=file_path,
                file_format=file_format,
                suggestion=f"Supported formats are: {', '.join(sorted(SUPPORTED_FORMATS))}",
            )

        # Validate data
        self._validate_data(xdata, ydata, sigma, file_path, config, is_2d)

        return xdata, ydata, sigma

    def detect_format(self, file_path: Path, config: dict[str, Any]) -> str:
        """Detect file format from extension or config.

        Parameters
        ----------
        file_path : Path
            Path to the data file.
        config : dict
            Configuration dictionary with optional "format" key.

        Returns
        -------
        str
            Detected format string ("ascii", "csv", "npz", "hdf5").

        Raises
        ------
        DataLoadError
            If format cannot be determined.
        """
        config_format = cfg_get(config, "format", "auto")

        if config_format != "auto":
            if config_format not in SUPPORTED_FORMATS:
                raise DataLoadError(
                    f"Unknown format: {config_format}",
                    file_path=file_path,
                    file_format=config_format,
                    suggestion=f"Supported formats are: {', '.join(sorted(SUPPORTED_FORMATS))}",
                )
            return config_format

        # Auto-detect from extension
        suffix = file_path.suffix.lower()
        if suffix not in EXTENSION_FORMAT_MAP:
            raise DataLoadError(
                f"Cannot auto-detect format for extension '{suffix}'",
                file_path=file_path,
                context={"extension": suffix},
                suggestion=f"Supported extensions are: {', '.join(sorted(EXTENSION_FORMAT_MAP.keys()))}",
            )

        return EXTENSION_FORMAT_MAP[suffix]

    # =========================================================================
    # ASCII Format Loader
    # =========================================================================

    def _load_ascii(
        self,
        file_path: Path,
        config: dict[str, Any],
        is_2d: bool = False,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64] | None]:
        """Load ASCII format file (.txt, .dat, .asc).

        Uses numpy.loadtxt() with configurable delimiter, comment char,
        and header skipping. Supports both 1D and 2D data.

        Parameters
        ----------
        file_path : Path
            Path to the ASCII file.
        config : dict
            Configuration with:
            - "columns": {"x": int, "y": int, "z": int | None, "sigma": int | None}
            - "ascii": {"delimiter": str | None, "comment_char": str, "skip_header": int}
        is_2d : bool
            If True, load as 2D surface data (x, y, z, sigma).

        Returns
        -------
        tuple[ndarray, ndarray, ndarray | None]
            For 1D: (xdata, ydata, sigma) where xdata/ydata are 1D.
            For 2D: (xdata, ydata, sigma) where xdata is (2, n), ydata is (n,).
        """
        ascii_config = config.get("ascii") or {}
        columns_config = config.get("columns") or {
            "x": 0,
            "y": 1,
            "z": None,
            "sigma": None,
        }

        delimiter = cfg_get(ascii_config, "delimiter", None)  # None = whitespace
        comment_char = cfg_get(ascii_config, "comment_char", "#")
        skip_header = cfg_get(ascii_config, "skip_header", 0)
        skip_footer = cfg_get(ascii_config, "skip_footer", 0)
        dtype = cfg_get(ascii_config, "dtype", "float64")

        try:
            narrow_float = np.dtype(dtype).kind == "f" and np.dtype(dtype).itemsize < 8
            is_complex = np.dtype(dtype).kind == "c"
        except TypeError:
            narrow_float = is_complex = False  # loadtxt reports the invalid dtype below
        if is_complex:
            # the float64 cast below would silently drop the imaginary parts
            raise DataLoadError(
                f"ascii.dtype {dtype!r} is complex; observations must be real",
                file_path=file_path,
                file_format="ascii",
                suggestion="Use ascii.dtype: float64 (the default).",
            )
        if narrow_float:
            # float32/float16 would silently round the data before the float64 cast
            raise DataLoadError(
                f"ascii.dtype {dtype!r} would round the data to reduced precision",
                file_path=file_path,
                file_format="ascii",
                suggestion="Use ascii.dtype: float64 (the default).",
            )
        for key, col in (config.get("columns") or {}).items():
            if col is not None and not isinstance(col, numbers.Integral):
                raise DataLoadError(
                    f"columns.{key} must be a 0-based integer column index for "
                    f"ASCII files, got {col!r}",
                    file_path=file_path,
                    file_format="ascii",
                    suggestion="ASCII files have no header names; use e.g. `x: 0`.",
                )

        try:
            if skip_footer > 0:
                # Drop footer rows ourselves, then parse with loadtxt so malformed
                # cells raise exactly as in the skip_footer == 0 path ("nan"
                # tokens still load; genfromtxt would silently turn junk into NaN).
                with open(file_path, encoding="utf-8-sig") as fh:
                    lines = fh.read().splitlines()[skip_header:]
                rows = [
                    ln
                    for ln in lines
                    if (ln.split(comment_char)[0] if comment_char else ln).strip()
                ]
                data = np.loadtxt(
                    rows[:-skip_footer],
                    delimiter=delimiter,
                    comments=comment_char,
                    dtype=dtype,
                    ndmin=2,
                )
            else:
                data = np.loadtxt(
                    file_path,
                    delimiter=delimiter,
                    comments=comment_char,
                    skiprows=skip_header,
                    dtype=dtype,
                    ndmin=2,
                    encoding="utf-8-sig",  # tolerate a UTF-8 BOM
                )

        except (ValueError, OSError) as e:
            raise DataLoadError(
                f"Failed to parse ASCII file: {e}",
                file_path=file_path,
                file_format="ascii",
                suggestion="Check that the file format matches the configuration "
                "(delimiter, comment character, etc.)",
            ) from e

        # Extract columns
        x_col = cfg_get(columns_config, "x", 0)
        y_col = cfg_get(columns_config, "y", 1)
        z_col = columns_config.get("z")
        sigma_col = columns_config.get("sigma")

        try:
            if is_2d and z_col is not None:
                # 2D surface data: x, y are coordinates, z is dependent variable
                x_coords = data[:, x_col].astype(np.float64)
                y_coords = data[:, y_col].astype(np.float64)
                # Stack x, y into shape (2, n_points) for curve_fit
                xdata = np.vstack([x_coords, y_coords])
                # z values become ydata
                ydata = data[:, z_col].astype(np.float64)
            else:
                # 1D curve data (original behavior)
                xdata = data[:, x_col].astype(np.float64)
                ydata = data[:, y_col].astype(np.float64)

            sigma = (
                data[:, sigma_col].astype(np.float64) if sigma_col is not None else None
            )
        except IndexError as e:
            cols_requested = [x_col, y_col]
            if is_2d and z_col is not None:
                cols_requested.append(z_col)
            if sigma_col is not None:
                cols_requested.append(sigma_col)
            max_col = max(cols_requested)
            raise DataLoadError(
                f"Column index {max_col} out of range (file has {data.shape[1]} columns)",
                file_path=file_path,
                file_format="ascii",
                context={
                    "num_columns": data.shape[1],
                    "requested_columns": cols_requested,
                    "is_2d": is_2d,
                },
                suggestion="Check that column indices are correct (0-based indexing).",
            ) from e

        return xdata, ydata, sigma

    # =========================================================================
    # CSV Format Loader
    # =========================================================================

    def _load_csv(
        self,
        file_path: Path,
        config: dict[str, Any],
        is_2d: bool = False,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64] | None]:
        """Load CSV format file.

        Uses numpy.genfromtxt() with header detection, encoding,
        and missing value handling. Supports both 1D and 2D data.

        Parameters
        ----------
        file_path : Path
            Path to the CSV file.
        config : dict
            Configuration with:
            - "columns": {"x": str|int, "y": str|int, "z": str|int|None, "sigma": str|int|None}
            - "csv": {"delimiter": str, "header": bool, "encoding": str, "missing_values": list}
        is_2d : bool
            If True, load as 2D surface data (x, y, z, sigma).

        Returns
        -------
        tuple[ndarray, ndarray, ndarray | None]
            For 1D: (xdata, ydata, sigma) where xdata/ydata are 1D.
            For 2D: (xdata, ydata, sigma) where xdata is (2, n), ydata is (n,).
        """
        csv_config = config.get("csv") or {}
        columns_config = config.get("columns") or {
            "x": 0,
            "y": 1,
            "z": None,
            "sigma": None,
        }

        delimiter = cfg_get(csv_config, "delimiter", ",")
        has_header = cfg_get(csv_config, "header", True)
        if not isinstance(has_header, bool):
            # "false" (a quoted YAML string) is truthy and would silently drop
            # the first data row as a header
            raise DataLoadError(
                f"csv.header must be true or false, got {has_header!r}",
                file_path=file_path,
                suggestion="Use an unquoted YAML boolean: `header: false`.",
            )
        encoding = cfg_get(csv_config, "encoding", "utf-8")
        if encoding.lower().replace("_", "-") == "utf-8":
            encoding = "utf-8-sig"  # strips a BOM, otherwise identical to utf-8
        missing_values = cfg_get(
            csv_config, "missing_values", ["", "NA", "null", "NaN"]
        )
        skip_header = cfg_get(csv_config, "skip_header", 0)
        missing_markers = {
            str(m)
            for m in (
                [missing_values]
                if isinstance(missing_values, str)
                else missing_values or []
            )
        }

        def _cell(c: str) -> str:
            # genfromtxt applies a list of markers per column and ignores a marker
            # that parses as a number (-9999), which would then enter the fit
            return "nan" if c.strip() in missing_markers else c

        # Read header names if present
        header_names: list[str] | None = None
        n_preamble = 0  # blank / comment-only lines between skip_header and header
        if has_header:
            try:
                with open(file_path, encoding=encoding, newline="") as f:
                    # Skip additional header lines if specified
                    for _ in range(skip_header):
                        f.readline()
                    if len(delimiter) == 1:
                        # same record parser as the data rows (quoted fields
                        # may span lines; the header may too)
                        record = next(
                            (r for r in _logical_records(f, delimiter) if r.strip()),
                            None,
                        )
                        if record is None:
                            raise DataLoadError(
                                "CSV file contains no data rows (empty or only "
                                "comment lines)",
                                file_path=file_path,
                                file_format="csv",
                            )
                        header_cells = next(
                            csv.reader([record], delimiter=delimiter), []
                        )
                    else:  # csv.reader needs 1 char; split like the data rows
                        line = f.readline()
                        while line and not _strip_unquoted_comment(line).strip():
                            n_preamble += 1
                            line = f.readline()
                        if not line:
                            raise DataLoadError(
                                "CSV file contains no data rows (empty or only "
                                "comment lines)",
                                file_path=file_path,
                                file_format="csv",
                            )
                        header_cells = (
                            _strip_unquoted_comment(line.rstrip("\r\n"))
                            .replace('"', "")
                            .split(delimiter)
                        )
                    header_names = [col.strip() for col in header_cells]
            except UnicodeDecodeError as e:
                raise DataLoadError(
                    f"Cannot decode CSV file with encoding {encoding!r}: {e}",
                    file_path=file_path,
                    file_format="csv",
                    suggestion="Set csv.encoding (e.g. latin-1) to match the file.",
                ) from e
            if (
                header_names
                and csv_config.get("header") is None  # an explicit header: true wins
                # a missing-value marker ("NA") is a data cell, not a column name;
                # an all-marker row is data too, so require_finite reports it
                # instead of the row vanishing as a "header"
                and all(_is_number(c) or c in missing_markers for c in header_names)
            ):
                # A header-less file read with the default has_header=True would
                # silently lose its first data row.
                logger.warning(
                    "CSV 'header' row %r has only numbers/missing markers; "
                    "treating it as data "
                    "(set csv.header: false to silence this, or csv.header: true "
                    "explicitly to keep it as the header).",
                    header_names,
                )
                has_header = False
                header_names = None

        try:
            # Calculate skip rows: additional skip_header + 1 for header row
            total_skip = skip_header + n_preamble + (1 if has_header else 0)

            # genfromtxt does not understand quoting; numeric cells quoted by
            # Excel/pandas ("1.0","2.0") would otherwise all become NaN.
            def _unquoted_rows(fh):
                # csv.reader unquotes properly. A quoted field containing the
                # delimiter ("1,000", "a, b") stays ONE column but is no longer
                # numeric, so it loads as NaN instead of splitting the row.
                if len(delimiter) != 1:
                    for i, line in enumerate(fh):
                        text = _strip_unquoted_comment(line.rstrip("\r\n"))
                        if i >= total_skip and text.strip():
                            text = delimiter.join(
                                _cell(c) for c in text.replace('"', "").split(delimiter)
                            )
                        yield text.replace('"', "") + "\n"
                    return
                # "skip_header" lines are physical; everything after is parsed by
                # the same logical-record parser as the header (blank/comment
                # records are dropped, then the accepted header record).
                for _ in range(skip_header):
                    fh.readline()
                header_pending = has_header
                for record in _logical_records(fh, delimiter):
                    if not record.strip():
                        continue  # blank or comment-only line
                    if header_pending:
                        header_pending = False
                        continue
                    row = next(csv.reader([record], delimiter=delimiter), [])
                    yield delimiter.join(
                        _cell(
                            " ".join(c.replace(delimiter, " ").split("\n")).replace(
                                "\r", " "
                            )
                        )
                        for c in row
                    )

            with open(file_path, encoding=encoding, newline="") as fh:
                data = np.genfromtxt(  # type: ignore[call-overload]  # numpy stubs lack the generator + encoding overload
                    _unquoted_rows(fh),
                    delimiter=delimiter,
                    skip_header=total_skip if len(delimiter) != 1 else 0,
                    comments="#" if len(delimiter) != 1 else None,  # type: ignore[arg-type]
                    missing_values=missing_values,
                    filling_values=np.nan,
                    dtype=np.float64,
                    ndmin=2,  # one data row stays a row, one column a column
                )

            if (
                data.ndim == 2
                and header_names is not None
                and len(header_names) != data.shape[1]
            ):
                raise DataLoadError(
                    f"CSV header has {len(header_names)} columns but data has "
                    f"{data.shape[1]}",
                    file_path=file_path,
                    file_format="csv",
                    context={"header_names": header_names},
                    suggestion="Check the delimiter and that header fields are "
                    "quoted consistently.",
                )

            # Ensure 2D array
            if data.ndim == 1:
                data = data.reshape(-1, 1)

        except (ValueError, OSError) as e:
            raise DataLoadError(
                f"Failed to parse CSV file: {e}",
                file_path=file_path,
                file_format="csv",
                suggestion="Check that the file format matches the configuration "
                "(delimiter, encoding, etc.)",
            ) from e

        # Extract columns by name or index
        x_col = cfg_get(columns_config, "x", 0)
        y_col = cfg_get(columns_config, "y", 1)
        z_col = columns_config.get("z")
        sigma_col = columns_config.get("sigma")

        # Convert column names to indices if needed
        x_idx = self._resolve_column_index(x_col, header_names, file_path)
        y_idx = self._resolve_column_index(y_col, header_names, file_path)
        z_idx = (
            self._resolve_column_index(z_col, header_names, file_path)
            if z_col is not None
            else None
        )
        sigma_idx = (
            self._resolve_column_index(sigma_col, header_names, file_path)
            if sigma_col is not None
            else None
        )

        try:
            if is_2d and z_idx is not None:
                # 2D surface data: x, y are coordinates, z is dependent variable
                x_coords = data[:, x_idx].astype(np.float64)
                y_coords = data[:, y_idx].astype(np.float64)
                # Stack x, y into shape (2, n_points) for curve_fit
                xdata = np.vstack([x_coords, y_coords])
                # z values become ydata
                ydata = data[:, z_idx].astype(np.float64)
            else:
                # 1D curve data (original behavior)
                xdata = data[:, x_idx].astype(np.float64)
                ydata = data[:, y_idx].astype(np.float64)

            sigma = (
                data[:, sigma_idx].astype(np.float64) if sigma_idx is not None else None
            )
        except IndexError as e:
            raise DataLoadError(
                "Column index out of range",
                file_path=file_path,
                file_format="csv",
                context={
                    "num_columns": data.shape[1] if data.ndim > 1 else 1,
                    "is_2d": is_2d,
                },
                suggestion="Check that column indices or names are correct.",
            ) from e

        return xdata, ydata, sigma

    def _resolve_column_index(
        self,
        col: str | int,
        header_names: list[str] | None,
        file_path: Path,
    ) -> int:
        """Resolve column name to index.

        Parameters
        ----------
        col : str or int
            Column name or index.
        header_names : list of str, optional
            Header names from CSV file.
        file_path : Path
            Path for error reporting.

        Returns
        -------
        int
            Column index.

        Raises
        ------
        DataLoadError
            If column name not found.
        """
        if isinstance(col, numbers.Integral) and not isinstance(col, bool):
            return col

        if header_names is None:
            raise DataLoadError(
                f"Cannot use column name '{col}' without header row",
                file_path=file_path,
                file_format="csv",
                suggestion="Set csv.header: true or use column indices instead. "
                "A header written as a '#' comment (np.savetxt default) is not a "
                'header row: write it with comments="" or use column indices.',
            )

        if header_names.count(str(col)) > 1:
            raise DataLoadError(
                f"Column name '{col}' appears {header_names.count(str(col))} times "
                "in the CSV header",
                file_path=file_path,
                file_format="csv",
                context={"available_columns": header_names},
                suggestion="Select the column by its integer index instead of its name.",
            )
        try:
            return header_names.index(str(col))
        except ValueError:
            raise DataLoadError(
                f"Column '{col}' not found in CSV header",
                file_path=file_path,
                file_format="csv",
                context={"available_columns": header_names},
                suggestion=f"Available columns are: {', '.join(header_names)}",
            ) from None

    # =========================================================================
    # NPZ Format Loader
    # =========================================================================

    def _load_npz(
        self,
        file_path: Path,
        config: dict[str, Any],
        is_2d: bool = False,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64] | None]:
        """Load NPZ format file.

        Uses numpy.load() with configurable array keys. Supports both 1D and 2D data.

        Parameters
        ----------
        file_path : Path
            Path to the NPZ file.
        config : dict
            Configuration with:
            - "npz": {"x_key": str, "y_key": str, "z_key": str | None, "sigma_key": str | None}
        is_2d : bool
            If True, load as 2D surface data (x, y, z, sigma).

        Returns
        -------
        tuple[ndarray, ndarray, ndarray | None]
            For 1D: (xdata, ydata, sigma) where xdata/ydata are 1D.
            For 2D: (xdata, ydata, sigma) where xdata is (2, n), ydata is (n,).
        """
        npz_config = config.get("npz") or {}

        x_key = cfg_get(npz_config, "x_key", "x")
        y_key = cfg_get(npz_config, "y_key", "y")
        z_key = npz_config.get("z_key")
        sigma_key = npz_config.get("sigma_key")

        try:
            limit = _max_load_elements(file_path, "npz")
            if not zipfile.is_zipfile(file_path):
                # np.load would read a bare .npy named .npz in full, past the cap
                raise DataLoadError(
                    "Not a valid .npz archive (a bare .npy file cannot be loaded as npz)",
                    file_path=file_path,
                    file_format="npz",
                )
            with np.load(file_path) as data:
                available_keys = list(data.keys())

                def _check(key: str) -> None:
                    # Header only: a compressed member can declare far more than it stores.
                    member = key if key in data.zip.namelist() else key + ".npy"
                    if member not in data.zip.namelist():
                        return
                    with data.zip.open(member) as fh:
                        version = np.lib.format.read_magic(fh)
                        reader = (
                            np.lib.format.read_array_header_1_0
                            if version == (1, 0)
                            else np.lib.format.read_array_header_2_0
                        )
                        shape, _, dtype = reader(fh)
                        payload = data.zip.getinfo(member).file_size - fh.tell()
                    _check_load_size(math.prod(shape), key, file_path, "npz", limit)
                    # Also bound the member's real uncompressed payload (header can lie).
                    _check_load_size(
                        payload // max(dtype.itemsize, 1), key, file_path, "npz", limit
                    )

                shapes: dict[str, tuple[int, ...]] = {}

                _flat = partial(_flatten_recording, shapes)

                # Load x data
                if x_key not in data:
                    raise DataLoadError(
                        f"Array key '{x_key}' not found in NPZ archive",
                        file_path=file_path,
                        file_format="npz",
                        context={"available_keys": available_keys},
                        suggestion=f"Available keys are: {', '.join(available_keys)}",
                    )
                _check(x_key)
                x_arr = _flat("x", _real_float(data[x_key], x_key, file_path))

                # Load y data
                if y_key not in data:
                    raise DataLoadError(
                        f"Array key '{y_key}' not found in NPZ archive",
                        file_path=file_path,
                        file_format="npz",
                        context={"available_keys": available_keys},
                        suggestion=f"Available keys are: {', '.join(available_keys)}",
                    )
                _check(y_key)
                y_arr = _flat("y", _real_float(data[y_key], y_key, file_path))

                # Handle 2D vs 1D data
                if is_2d and z_key is not None:
                    # Load z data for 2D mode
                    if z_key not in data:
                        raise DataLoadError(
                            f"Array key '{z_key}' not found in NPZ archive",
                            file_path=file_path,
                            file_format="npz",
                            context={"available_keys": available_keys},
                            suggestion=f"Available keys are: {', '.join(available_keys)}",
                        )
                    _check(z_key)
                    z_arr = _flat("z", _real_float(data[z_key], z_key, file_path))

                    # 2D surface data: x, y are coordinates, z is dependent variable
                    # Stack x, y into shape (2, n_points)
                    xdata = np.vstack([x_arr, y_arr])
                    ydata = z_arr
                else:
                    # 1D curve data (original behavior)
                    xdata = x_arr
                    ydata = y_arr

                # Load sigma data if key specified
                sigma: NDArray[np.float64] | None = None
                if sigma_key is not None:
                    if sigma_key not in data:
                        raise DataLoadError(
                            f"Array key '{sigma_key}' not found in NPZ archive",
                            file_path=file_path,
                            file_format="npz",
                            context={"available_keys": available_keys},
                            suggestion=f"Available keys are: {', '.join(available_keys)}",
                        )
                    _check(sigma_key)
                    sigma = _flat(
                        "sigma", _real_float(data[sigma_key], sigma_key, file_path)
                    )

                _check_aligned(shapes, file_path, "npz")

        except DataLoadError:
            raise
        except (ValueError, OSError, TypeError, zipfile.BadZipFile) as e:
            raise DataLoadError(
                f"Failed to load NPZ file: {e}",
                file_path=file_path,
                file_format="npz",
                suggestion="Check that the file is a valid NumPy NPZ archive.",
            ) from e

        return xdata, ydata, sigma

    # =========================================================================
    # HDF5 Format Loader
    # =========================================================================

    def _load_hdf5(
        self,
        file_path: Path,
        config: dict[str, Any],
        is_2d: bool = False,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64] | None]:
        """Load HDF5 format file.

        Uses h5py.File() with dataset path specification. Supports both 1D and 2D data.

        Parameters
        ----------
        file_path : Path
            Path to the HDF5 file.
        config : dict
            Configuration with:
            - "hdf5": {"x_path": str, "y_path": str, "z_path": str | None, "sigma_path": str | None}
        is_2d : bool
            If True, load as 2D surface data (x, y, z, sigma).

        Returns
        -------
        tuple[ndarray, ndarray, ndarray | None]
            For 1D: (xdata, ydata, sigma) where xdata/ydata are 1D.
            For 2D: (xdata, ydata, sigma) where xdata is (2, n), ydata is (n,).
        """
        try:
            import h5py  # type: ignore[import-untyped,import-not-found]
        except ImportError:
            raise DataLoadError(
                "h5py package required for HDF5 file loading",
                file_path=file_path,
                file_format="hdf5",
                suggestion="Install h5py: pip install h5py",
            ) from None

        hdf5_config = config.get("hdf5") or {}

        x_path = cfg_get(hdf5_config, "x_path", "/data/x")
        y_path = cfg_get(hdf5_config, "y_path", "/data/y")
        z_path = hdf5_config.get("z_path")
        sigma_path = hdf5_config.get("sigma_path")

        try:
            limit = _max_load_elements(file_path, "hdf5")

            def _read(f: Any, path: str) -> NDArray[np.float64]:
                # Untrusted file: no external links / virtual datasets, size
                # checked from metadata before anything is allocated.
                if isinstance(f.get(path, getlink=True), h5py.ExternalLink):
                    raise DataLoadError(
                        f"Dataset '{path}' is an external link; external links are not followed",
                        file_path=file_path,
                        file_format="hdf5",
                    )
                dset = f[path]
                if not isinstance(dset, h5py.Dataset):
                    raise DataLoadError(
                        f"'{path}' is not a dataset",
                        file_path=file_path,
                        file_format="hdf5",
                    )
                if getattr(dset, "file", f).filename != f.filename:
                    raise DataLoadError(
                        f"Dataset '{path}' resolves into another file via an external link",
                        file_path=file_path,
                        file_format="hdf5",
                    )
                if getattr(dset, "is_virtual", False):
                    raise DataLoadError(
                        f"Dataset '{path}' is a virtual dataset; virtual datasets are not supported",
                        file_path=file_path,
                        file_format="hdf5",
                    )
                if dset.external:
                    raise DataLoadError(
                        f"Dataset '{path}' uses external storage; external storage is not supported",
                        file_path=file_path,
                        file_format="hdf5",
                    )
                if dset.dtype.kind not in "biuf":
                    # h5py cannot convert complex/string/compound data to float64
                    # and its OSError would read as a corrupt file.
                    raise DataLoadError(
                        f"Dataset '{path}' has unsupported dtype {dset.dtype}; "
                        "only real numeric datasets can be fitted",
                        file_path=file_path,
                        file_format="hdf5",
                    )
                if dset.shape is None:  # h5py.Empty: null dataspace
                    raise DataLoadError(
                        f"Dataset '{path}' is empty (null dataspace)",
                        file_path=file_path,
                        file_format="hdf5",
                    )
                _check_load_size(math.prod(dset.shape), path, file_path, "hdf5", limit)
                if (
                    math.prod(dset.shape) > 0
                    and dset.id.get_storage_size() == 0
                    and not (
                        math.prod(dset.shape) <= _HDF5_SPARSE_CHECK_MIN_ELEMENTS
                        and dset.id.get_create_plist().fill_value_defined()
                        == h5py.h5d.FILL_VALUE_USER_DEFINED
                    )
                ):
                    # Declared but never written: reading would allocate the whole
                    # declared shape (tiny file, huge array) and yield fill values.
                    # A small dataset with an explicit fill value is intentional.
                    raise DataLoadError(
                        f"Dataset '{path}' has no stored data (declared shape "
                        f"{tuple(dset.shape)}, 0 bytes on disk)",
                        file_path=file_path,
                        file_format="hdf5",
                    )
                if dset.chunks is not None and (
                    math.prod(dset.shape) > _HDF5_SPARSE_CHECK_MIN_ELEMENTS
                ):
                    # Sparse chunked dataset: unwritten chunks read back as fill
                    # values, so a ~10KB file can still expand to GBs. Small
                    # datasets (<= 80 MB as float64) may legitimately leave chunks
                    # at the fill value, so only large declared sizes are checked.
                    expected = math.prod(
                        -(-s // c) for s, c in zip(dset.shape, dset.chunks, strict=True)
                    )
                    if dset.id.get_num_chunks() < expected:
                        raise DataLoadError(
                            f"Dataset '{path}' has unallocated chunks "
                            f"({dset.id.get_num_chunks()} of {expected} written); "
                            "sparse datasets are not supported",
                            file_path=file_path,
                            file_format="hdf5",
                        )
                return np.asarray(dset, dtype=np.float64)

            shapes: dict[str, tuple[int, ...]] = {}

            _flat = partial(_flatten_recording, shapes)

            with h5py.File(file_path, "r") as f:
                # Load x data
                if x_path not in f:
                    available_paths = self._list_hdf5_datasets(f)
                    raise DataLoadError(
                        f"Dataset path '{x_path}' not found in HDF5 file",
                        file_path=file_path,
                        file_format="hdf5",
                        context={"available_paths": available_paths},
                        suggestion=f"Available dataset paths are: {', '.join(available_paths)}",
                    )
                x_arr = _flat("x", _read(f, x_path))

                # Load y data
                if y_path not in f:
                    available_paths = self._list_hdf5_datasets(f)
                    raise DataLoadError(
                        f"Dataset path '{y_path}' not found in HDF5 file",
                        file_path=file_path,
                        file_format="hdf5",
                        context={"available_paths": available_paths},
                        suggestion=f"Available dataset paths are: {', '.join(available_paths)}",
                    )
                y_arr = _flat("y", _read(f, y_path))

                # Handle 2D vs 1D data
                if is_2d and z_path is not None:
                    # Load z data for 2D mode
                    if z_path not in f:
                        available_paths = self._list_hdf5_datasets(f)
                        raise DataLoadError(
                            f"Dataset path '{z_path}' not found in HDF5 file",
                            file_path=file_path,
                            file_format="hdf5",
                            context={"available_paths": available_paths},
                            suggestion=f"Available dataset paths are: {', '.join(available_paths)}",
                        )
                    z_arr = _flat("z", _read(f, z_path))

                    # 2D surface data: x, y are coordinates, z is dependent variable
                    # Stack x, y into shape (2, n_points)
                    xdata = np.vstack([x_arr, y_arr])
                    ydata = z_arr
                else:
                    # 1D curve data (original behavior)
                    xdata = x_arr
                    ydata = y_arr

                # Load sigma data if path specified
                sigma: NDArray[np.float64] | None = None
                if sigma_path is not None:
                    if sigma_path not in f:
                        available_paths = self._list_hdf5_datasets(f)
                        raise DataLoadError(
                            f"Dataset path '{sigma_path}' not found in HDF5 file",
                            file_path=file_path,
                            file_format="hdf5",
                            context={"available_paths": available_paths},
                            suggestion=f"Available dataset paths are: {', '.join(available_paths)}",
                        )
                    sigma = _flat("sigma", _read(f, sigma_path))
                _check_aligned(shapes, file_path, "hdf5")

        except DataLoadError:
            raise
        except (ValueError, OSError, KeyError) as e:
            raise DataLoadError(
                f"Failed to load HDF5 file: {e}",
                file_path=file_path,
                file_format="hdf5",
                suggestion="Check that the file is a valid HDF5 file.",
            ) from e

        return xdata, ydata, sigma

    def _list_hdf5_datasets(self, h5_file: Any) -> list[str]:
        """List all dataset paths in an HDF5 file.

        Parameters
        ----------
        h5_file : h5py.File
            Open HDF5 file handle.

        Returns
        -------
        list of str
            List of dataset paths.
        """
        import h5py

        datasets: list[str] = []

        def visitor(name: str, obj: Any) -> None:
            if isinstance(obj, h5py.Dataset):
                datasets.append(f"/{name}")

        h5_file.visititems(visitor)
        return datasets

    # =========================================================================
    # Data Validation
    # =========================================================================

    def _validate_data(
        self,
        xdata: NDArray[np.float64],
        ydata: NDArray[np.float64],
        sigma: NDArray[np.float64] | None,
        file_path: Path,
        config: dict[str, Any],
        is_2d: bool = False,
    ) -> None:
        """Validate loaded data.

        Parameters
        ----------
        xdata : ndarray
            X data array. For 1D: shape (n,). For 2D: shape (2, n).
        ydata : ndarray
            Y data array. Shape (n,) for both 1D and 2D.
        sigma : ndarray or None
            Sigma data array. Shape (n,) if provided.
        file_path : Path
            Path for error reporting.
        config : dict
            Configuration with validation settings.
        is_2d : bool
            If True, validate as 2D surface data.

        Raises
        ------
        DataLoadError
            If data fails validation.
        """
        validation_config = config.get("validation") or {}
        require_finite = cfg_get(validation_config, "require_finite", True)
        min_points = cfg_get(validation_config, "min_points", 2)

        # Loaders must hand back 1-D y (and 1-D x, or (k, n) x for 2-D surfaces)
        if ydata.ndim != 1 or xdata.ndim != (2 if is_2d else 1):
            raise DataLoadError(
                f"Unexpected data shapes: xdata {xdata.shape}, ydata {ydata.shape}",
                file_path=file_path,
                context={"x_shape": xdata.shape, "y_shape": ydata.shape},
                suggestion="Check the column/key selection; each must yield a 1-D array.",
            )

        # Get number of data points (accounting for 2D xdata shape)
        if is_2d and xdata.ndim == 2:
            # xdata shape is (2, n_points)
            n_points = xdata.shape[1]
        else:
            # xdata shape is (n_points,)
            n_points = len(xdata)

        # Check array lengths match
        if len(ydata) != n_points:
            raise DataLoadError(
                f"Array length mismatch: xdata has {n_points} points, ydata has {len(ydata)}",
                file_path=file_path,
                context={
                    "x_points": n_points,
                    "y_points": len(ydata),
                    "is_2d": is_2d,
                },
                suggestion="Ensure all data arrays have the same number of points.",
            )

        if sigma is not None and len(sigma) != n_points:
            raise DataLoadError(
                f"Array length mismatch: sigma has {len(sigma)} points, expected {n_points}",
                file_path=file_path,
                context={
                    "sigma_points": len(sigma),
                    "expected_points": n_points,
                    "is_2d": is_2d,
                },
                suggestion="Ensure sigma data has the same number of points as other data.",
            )

        # Check minimum points. sigma=inf rows have zero weight, so they are not
        # observations (with require_finite they are rejected as non-finite below)
        n_zero_weight = 0
        if sigma is not None and not require_finite:
            n_zero_weight = int(np.sum(np.isposinf(sigma)))
        n_used = n_points - n_zero_weight
        if n_used < min_points:
            message = (
                f"Insufficient data points: got {n_used}, "
                f"minimum required is {min_points}"
            )
            if n_zero_weight:
                message += f" ({n_zero_weight} rows with sigma=inf are not counted)"
            raise DataLoadError(
                message,
                file_path=file_path,
                context={"num_points": n_used, "min_points": min_points},
                suggestion="Provide more data points or reduce validation.min_points.",
            )

        if sigma is not None:
            sigma_arr = np.asarray(sigma)
            if sigma_arr.ndim == 1 and np.any(sigma_arr <= 0):
                raise DataLoadError(
                    f"sigma must be positive: {int(np.sum(sigma_arr <= 0))} "
                    "value(s) are <= 0",
                    file_path=file_path,
                    context={
                        "sigma_nonpositive": int(np.sum(sigma_arr <= 0)),
                        "is_2d": is_2d,
                    },
                    suggestion="Provide strictly positive sigma (uncertainties) or remove the sigma column.",
                )

        # Check for NaN/Inf values
        if require_finite:
            x_nan = np.sum(~np.isfinite(xdata))
            y_nan = np.sum(~np.isfinite(ydata))
            sigma_nan = np.sum(~np.isfinite(sigma)) if sigma is not None else 0

            total_nonfinite = x_nan + y_nan + sigma_nan

            if total_nonfinite > 0:
                details = []
                if x_nan > 0:
                    details.append(f"xdata: {x_nan}")
                if y_nan > 0:
                    details.append(f"ydata: {y_nan}")
                if sigma_nan > 0:
                    details.append(f"sigma: {sigma_nan}")

                raise DataLoadError(
                    f"Data contains {total_nonfinite} non-finite values (NaN or Inf)",
                    file_path=file_path,
                    context={
                        "x_nonfinite": int(x_nan),
                        "y_nonfinite": int(y_nan),
                        "sigma_nonfinite": int(sigma_nan),
                        "is_2d": is_2d,
                    },
                    suggestion="Remove or repair the rows containing NaN/Inf in the input file; "
                    "the CLI has no option to drop non-finite rows.",
                )
