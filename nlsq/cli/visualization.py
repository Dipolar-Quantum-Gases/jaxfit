"""Publication-quality visualization module for NLSQ CLI.

This module provides the FitVisualizer class for generating publication-quality
plots of curve fitting results, including:
- Combined main plot + residuals layout
- Separate histogram of residuals
- Confidence bands from covariance matrix error propagation
- Multiple style presets (publication, presentation, nature, science, minimal)
- Multi-format output (PDF vector, PNG raster)
- Fit statistics annotation (R-squared, RMSE)
- Colorblind-safe palette support

Example Usage
-------------
>>> from nlsq.cli.visualization import FitVisualizer
>>>
>>> visualizer = FitVisualizer()
>>> result = {"popt": [1.0, 0.5, 0.1], "pcov": [[0.01, 0, 0], [0, 0.02, 0], [0, 0, 0.005]], ...}
>>> data = {"xdata": x, "ydata": y, "sigma": sigma}
>>> config = {"visualization": {"enabled": True, "output_dir": "figures", ...}}
>>> output_paths = visualizer.generate(result, data, model, config)
"""

import logging
import threading
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for CLI use

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from nlsq.cli.errors import ConfigError, cfg_get
from nlsq.result.curve_fit_result import call_model

# =============================================================================
# Style Presets Dictionary
# =============================================================================

STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "publication": {
        # Clean serif fonts, 300 DPI, standard figure size
        "font_family": "serif",
        "font_size": 10,
        "math_fontset": "cm",
        "dpi": 300,
        "figure_size": [6.0, 4.5],
        "grid": True,
        "grid_alpha": 0.3,
        "spine_visibility": {"top": True, "right": True, "bottom": True, "left": True},
        "linewidth": 1.5,
    },
    "presentation": {
        # Larger sans-serif fonts, lower DPI for slides
        "font_family": "sans-serif",
        "font_size": 14,
        "math_fontset": "dejavusans",
        "dpi": 150,
        "figure_size": [10.0, 7.5],
        "grid": True,
        "grid_alpha": 0.4,
        "spine_visibility": {"top": True, "right": True, "bottom": True, "left": True},
        "linewidth": 2.0,
    },
    "nature": {
        # Nature journal specs: 3.5" width (single column), Arial font
        "font_family": "sans-serif",
        "font_size": 8,
        "math_fontset": "dejavusans",
        "dpi": 300,
        "figure_size": [3.5, 2.625],  # Single column width, 4:3 aspect
        "grid": False,
        "grid_alpha": 0.0,
        "spine_visibility": {
            "top": False,
            "right": False,
            "bottom": True,
            "left": True,
        },
        "linewidth": 1.0,
    },
    "science": {
        # Science journal specifications
        "font_family": "sans-serif",
        "font_size": 9,
        "math_fontset": "dejavusans",
        "dpi": 300,
        "figure_size": [3.5, 2.625],
        "grid": False,
        "grid_alpha": 0.0,
        "spine_visibility": {
            "top": False,
            "right": False,
            "bottom": True,
            "left": True,
        },
        "linewidth": 1.0,
    },
    "minimal": {
        # No top/right spines, no grid, clean look
        "font_family": "sans-serif",
        "font_size": 10,
        "math_fontset": "dejavusans",
        "dpi": 300,
        "figure_size": [6.0, 4.5],
        "grid": False,
        "grid_alpha": 0.0,
        "spine_visibility": {
            "top": False,
            "right": False,
            "bottom": True,
            "left": True,
        },
        "linewidth": 1.5,
    },
}


# =============================================================================
# FitVisualizer Class
# =============================================================================


logger = logging.getLogger("nlsq.cli.visualization")

_DRAW_LOCK = threading.RLock()


def normalize_formats(formats: Any) -> Any:
    """Wrap a bare string (``formats: pdf``) in a list; iterating it splits chars.

    Parameters
    ----------
    formats : Any
        Value of ``visualization.formats``: a string, list or tuple of file
        extensions.

    Returns
    -------
    list or tuple
        ``[formats]`` if ``formats`` is a string, otherwise ``formats`` unchanged.

    Raises
    ------
    ConfigError
        If ``formats`` is neither a string, a list nor a tuple.
    """
    if isinstance(formats, str):
        return [formats]
    if not isinstance(formats, (list, tuple)):
        raise ConfigError(
            f"visualization.formats must be a list of file extensions, got {formats!r}",
            suggestion="Use e.g. formats: [png, pdf]",
        )
    return formats


def check_filename_prefix(prefix: Any) -> None:
    """Reject prefixes that could write outside ``output_dir``.

    Parameters
    ----------
    prefix : Any
        Value of ``visualization.filename_prefix`` (converted with ``str``).

    Raises
    ------
    ConfigError
        If the prefix contains ``/`` or ``\\``, or is empty, ``.`` or ``..``.
    """
    text = str(prefix)
    if "/" in text or "\\" in text or text in ("", ".", ".."):
        raise ConfigError(
            f"visualization.filename_prefix must be a plain file name, got {text!r}",
            suggestion="Remove path separators and '..'; use output_dir for folders",
        )


def _broadcast_constant(y: Any, shape: tuple[int, ...]) -> np.ndarray:
    """Spread a size-1 model output over ``shape``, as the optimizer does.

    Parameters
    ----------
    y : array_like
        Model output.
    shape : tuple of int
        Shape of the points the model was evaluated at.

    Returns
    -------
    numpy.ndarray
        ``y`` broadcast to ``shape`` when it holds one value, else unchanged.
    """
    arr = np.asarray(y)
    return np.broadcast_to(arr.reshape(()), shape) if arr.size == 1 else arr


def _field(result: Any, key: str) -> Any:
    """Read ``key`` from a result dict or a CurveFitResult (attribute-only fields)."""
    value = getattr(result, key, None)
    if value is None and hasattr(result, "get"):
        value = result.get(key)
    return value


class FitVisualizer:
    """Visualizer for curve fitting results.

    Generates publication-quality plots including combined fit + residuals
    layouts, histograms, and confidence bands.

    Attributes
    ----------
    None

    Methods
    -------
    generate(result, data, model, config)
        Generate all configured visualizations and save to files.

    Examples
    --------
    >>> visualizer = FitVisualizer()
    >>> result = {"popt": [1.0, 0.5], "pcov": [[0.01, 0], [0, 0.02]], ...}
    >>> data = {"xdata": x, "ydata": y}
    >>> config = {"visualization": {"enabled": True, "output_dir": "figures"}}
    >>> output_paths = visualizer.generate(result, data, model, config)
    """

    def generate(
        self,
        result: dict[str, Any],
        data: dict[str, Any],
        model: Callable,
        config: dict[str, Any],
    ) -> list[str]:
        """Generate visualizations based on configuration.

        Parameters
        ----------
        result : dict
            Fit result dictionary containing:
            - popt: Fitted parameters
            - pcov: Covariance matrix
            - fun: Residuals (optional)
            - statistics: Dict with r_squared, rmse, etc.
        data : dict
            Data dictionary containing:
            - xdata: Independent variable array
            - ydata: Dependent variable array
            - sigma: Uncertainties (optional)
        model : callable
            Model function ``f(x, *params)``.
        config : dict
            Configuration dictionary with visualization section.

        Returns
        -------
        list[str]
            List of output file paths that were generated.

        Raises
        ------
        ValueError
            If ``data["xdata"]`` has more than one dimension.
        ConfigError
            If ``visualization.filename_prefix`` is not a plain file name, or if
            ``visualization.formats`` is not a string, list or tuple.
        """
        vis_config = config.get("visualization") or {}

        if not cfg_get(vis_config, "enabled", True):
            return []

        xdata = np.asarray(data.get("xdata", []))
        if xdata.ndim > 1:
            raise ValueError(
                f"Automatic visualization only supports a 1D independent "
                f"variable; got xdata.shape={xdata.shape}. Multi-dimensional "
                f"fits (e.g. 2D surfaces) need custom plotting code - see "
                f"examples/scripts/04_gallery/physics/surface_fitting_2d.py."
            )

        output_paths: list[str] = []
        filename_prefix = cfg_get(vis_config, "filename_prefix", "fit")
        check_filename_prefix(filename_prefix)
        output_dir = Path(cfg_get(vis_config, "output_dir", "figures"))
        output_dir.mkdir(parents=True, exist_ok=True)

        formats = normalize_formats(cfg_get(vis_config, "formats", ["pdf", "png"]))

        # rc_context mutates global rcParams, so serialize drawing across
        # batch threads; each figure sees only its own style and it is restored.
        rc: Any = self._style_rc_params(
            vis_config
        )  # matplotlib stubs want Literal keys
        with _DRAW_LOCK, plt.rc_context(rc=rc):
            # figures built before a failure (plot() raising mid-construction)
            # are never reached by the per-figure finally blocks below
            open_before = set(plt.get_fignums())
            try:
                # Generate combined plot (main + residuals)
                fig_combined = self._create_combined_figure(
                    result, data, model, vis_config
                )
                try:
                    output_paths.extend(
                        self._save_figure(
                            fig_combined,
                            output_dir,
                            f"{filename_prefix}_combined",
                            formats,
                            vis_config,
                        )
                    )
                finally:
                    plt.close(fig_combined)

                # Generate histogram if enabled
                histogram_config = vis_config.get("histogram")
                # a bare bool (`histogram: true`) is not a section: disabled, as
                # in `nlsq fit` / `nlsq batch`
                if histogram_config is True:
                    logger.warning(
                        "visualization.histogram: true is ignored; use "
                        "`histogram: {enabled: true}`."
                    )
                if isinstance(histogram_config, dict) and cfg_get(
                    histogram_config, "enabled", False
                ):
                    residuals = self._get_residuals(result, data, model)
                    if residuals is not None:
                        fig_hist = self._create_histogram_figure(residuals, vis_config)
                        try:
                            output_paths.extend(
                                self._save_figure(
                                    fig_hist,
                                    output_dir,
                                    f"{filename_prefix}_histogram",
                                    formats,
                                    vis_config,
                                )
                            )
                        finally:
                            plt.close(fig_hist)
            except BaseException:
                for num in set(plt.get_fignums()) - open_before:
                    plt.close(num)
                raise

        return output_paths

    def _style_rc_params(self, config: dict[str, Any]) -> dict[str, Any]:
        """Build matplotlib rc overrides for the configured style preset.

        Parameters
        ----------
        config : dict
            Visualization configuration containing style preset name.
        """
        style_name = cfg_get(config, "style", "publication")
        preset = STYLE_PRESETS.get(style_name, STYLE_PRESETS["publication"])

        rc: dict[str, Any] = {
            "font.family": preset.get("font_family", "serif"),
            "font.size": preset.get("font_size", 10),
            "mathtext.fontset": preset.get("math_fontset", "cm"),
            "lines.linewidth": preset.get("linewidth", 1.5),
        }

        # Override with config-specific font settings if provided
        font_config = config.get("font") or {}
        if font_config.get("family") is not None:
            rc["font.family"] = font_config["family"]
        if font_config.get("size") is not None:
            rc["font.size"] = font_config["size"]
        if font_config.get("math_fontset") is not None:
            rc["mathtext.fontset"] = font_config["math_fontset"]
        return rc

    def _get_color_scheme(self, config: dict[str, Any]) -> dict[str, str]:
        """Get the active color scheme from configuration.

        Parameters
        ----------
        config : dict
            Visualization configuration.

        Returns
        -------
        dict
            Dictionary mapping element names to hex colors.
        """
        active_scheme = cfg_get(config, "active_scheme", "default")
        color_schemes = config.get("color_schemes") or {}

        # Default fallback colors
        default_colors = {
            "data": "#1f77b4",
            "fit": "#d62728",
            "residuals": "#2ca02c",
            "confidence": "#ff7f0e",
        }

        return color_schemes.get(active_scheme, default_colors)

    def _create_combined_figure(
        self,
        result: dict[str, Any],
        data: dict[str, Any],
        model: Callable,
        config: dict[str, Any],
    ) -> plt.Figure:
        """Create combined figure with main plot and residuals.

        Parameters
        ----------
        result : dict
            Fit result dictionary.
        data : dict
            Data dictionary.
        model : callable
            Model function.
        config : dict
            Visualization configuration.

        Returns
        -------
        matplotlib.figure.Figure
            The combined figure with two subplots.
        """
        style_name = cfg_get(config, "style", "publication")
        preset = STYLE_PRESETS.get(style_name, STYLE_PRESETS["publication"])

        # Get figure size from config or preset
        figure_size = cfg_get(
            config, "figure_size", preset.get("figure_size", [6.0, 4.5])
        )

        # Check if residuals plot is enabled
        residuals_config = config.get("residuals_plot") or {}
        show_residuals = cfg_get(residuals_config, "enabled", True)

        if show_residuals:
            # Create figure with 2 subplots (3:1 height ratio)
            # Use constrained layout for better handling of shared axes
            fig, (ax_main, ax_residuals) = plt.subplots(
                2,
                1,
                figsize=figure_size,
                gridspec_kw={"height_ratios": [3, 1], "hspace": 0.1},
                sharex=True,
                layout="constrained",
            )
        else:
            fig, ax_main = plt.subplots(figsize=figure_size, layout="constrained")
            ax_residuals = None

        # Get color scheme
        colors = self._get_color_scheme(config)

        # Extract data
        xdata = np.asarray(data.get("xdata", []))
        ydata = np.asarray(data.get("ydata", []))
        sigma = data.get("sigma")
        if sigma is not None:
            sigma = np.asarray(sigma)

        popt_raw = _field(result, "popt")
        popt = np.asarray([] if popt_raw is None else popt_raw, dtype=float)
        pcov = _field(result, "pcov")
        if pcov is not None:
            pcov = np.asarray(pcov)

        # Plot main figure
        self._plot_main(
            ax_main,
            xdata,
            ydata,
            sigma,
            popt,
            pcov,
            model,
            config,
            colors,
            result,
        )

        # Plot residuals if enabled
        if ax_residuals is not None:
            residuals = self._get_residuals(result, data, model)
            if residuals is not None:
                self._plot_residuals(ax_residuals, xdata, residuals, config, colors)

        # Apply spine visibility
        spine_vis = preset.get("spine_visibility") or {}
        for spine, visible in spine_vis.items():
            if spine in ax_main.spines:
                ax_main.spines[spine].set_visible(visible)
            if ax_residuals is not None and spine in ax_residuals.spines:
                ax_residuals.spines[spine].set_visible(visible)

        return fig

    def _plot_main(
        self,
        ax: plt.Axes,
        xdata: np.ndarray,
        ydata: np.ndarray,
        sigma: np.ndarray | None,
        popt: np.ndarray,
        pcov: np.ndarray | None,
        model: Callable,
        config: dict[str, Any],
        colors: dict[str, str],
        result: dict[str, Any],
    ) -> None:
        """Plot main fit data and curve.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The axes to plot on.
        xdata : ndarray
            X data points.
        ydata : ndarray
            Y data points.
        sigma : ndarray or None
            Y uncertainties.
        popt : ndarray
            Fitted parameters.
        pcov : ndarray or None
            Covariance matrix.
        model : callable
            Model function.
        config : dict
            Visualization configuration.
        colors : dict
            Color scheme dictionary.
        result : dict
            Fit result dictionary (for statistics annotation).
        """
        main_config = config.get("main_plot") or {}
        data_config = main_config.get("data") or {}
        fit_config = main_config.get("fit") or {}
        confidence_config = main_config.get("confidence_band") or {}

        # Get data color from config or color scheme
        data_color = cfg_get(data_config, "color", cfg_get(colors, "data", "#1f77b4"))
        fit_color = cfg_get(fit_config, "color", cfg_get(colors, "fit", "#d62728"))

        # Plot data points
        marker = cfg_get(data_config, "marker", "o")
        size = cfg_get(data_config, "size", 20)
        alpha = cfg_get(data_config, "alpha", 0.7)
        data_label = cfg_get(data_config, "label", "Data")

        if sigma is not None and cfg_get(data_config, "show_errorbars", True):
            ax.errorbar(
                xdata,
                ydata,
                yerr=sigma,
                fmt=marker,
                color=data_color,
                markersize=np.sqrt(size),
                alpha=alpha,
                label=data_label,
                capsize=cfg_get(data_config, "capsize", 2),
            )
        else:
            ax.scatter(
                xdata,
                ydata,
                marker=marker,
                s=size,
                c=data_color,
                alpha=alpha,
                label=data_label,
            )

        # Generate fit curve
        n_fit_points = cfg_get(fit_config, "n_points", 500)
        x_fit = np.linspace(xdata.min(), xdata.max(), n_fit_points)

        if len(popt) > 0:
            order = None  # set when drawn at the observed x (sorted for the line)
            x_eval = x_fit  # where the model (and its band) are evaluated
            try:
                y_fit = _broadcast_constant(call_model(model, x_fit, popt), x_fit.shape)
                if y_fit.shape != x_fit.shape:
                    raise ValueError("model output does not follow the grid")
            except Exception:
                # A model tied to the data length cannot run on a dense grid:
                # evaluate at the observed x locations (as the GUI does).
                order = np.argsort(xdata, kind="stable")
                x_eval = np.asarray(
                    xdata
                )  # observation order: the model may depend on it
                x_fit = x_eval[order]
                y_obs = _broadcast_constant(
                    call_model(model, np.asarray(xdata), popt), np.shape(xdata)
                )
                if y_obs.shape != np.shape(xdata):  # nothing sensible to draw
                    raise ValueError(
                        f"model returned shape {y_obs.shape} for {np.shape(xdata)} "
                        "observed points"
                    ) from None
                y_fit = y_obs[order]

            # Plot confidence band if enabled
            if cfg_get(confidence_config, "enabled", False) and pcov is not None:
                confidence_level = cfg_get(confidence_config, "level", 0.95)
                confidence_color = cfg_get(
                    confidence_config,
                    "color",
                    cfg_get(colors, "confidence", fit_color),
                )
                confidence_alpha = cfg_get(confidence_config, "alpha", 0.2)

                lower, upper = self._calculate_confidence_band(
                    model,
                    x_eval,
                    popt,
                    pcov,
                    confidence_level,
                    ndata=len(xdata),
                    sigma=sigma,
                    absolute_sigma=bool(_field(result, "absolute_sigma") or False),
                )
                if order is not None:  # same permutation as the fitted values
                    lower, upper = lower[order], upper[order]
                if np.isfinite(lower).all() and np.isfinite(upper).all():
                    ax.fill_between(
                        x_fit,
                        lower,
                        upper,
                        color=confidence_color,
                        alpha=confidence_alpha,
                        label=f"{confidence_level * 100:.0f}% CI",
                    )
                else:
                    logger.warning(
                        "Confidence band is undefined for this fit (no residual "
                        "degrees of freedom, a non-finite covariance or a "
                        "non-differentiable model); it is omitted from the plot."
                    )

            # Plot fit curve
            ax.plot(
                x_fit,
                y_fit,
                color=fit_color,
                linewidth=cfg_get(fit_config, "linewidth", 1.5),
                linestyle=cfg_get(fit_config, "linestyle", "-"),
                label=cfg_get(fit_config, "label", "Fit"),
            )

        # Set labels
        ax.set_xlabel(main_config.get("x_label") or "x")
        ax.set_ylabel(main_config.get("y_label") or "y")

        if main_config.get("title"):
            ax.set_title(main_config["title"])

        # Grid
        preset = STYLE_PRESETS.get(
            cfg_get(config, "style", "publication"), STYLE_PRESETS["publication"]
        )
        if cfg_get(main_config, "show_grid", preset["grid"]):
            # grid-less presets store alpha 0, which would hide a requested grid
            alpha = cfg_get(main_config, "grid_alpha", preset["grid_alpha"] or 0.3)
            ax.grid(True, alpha=alpha)
        else:  # the surrounding Matplotlib style may have turned it on
            ax.grid(False, which="both")

        # Legend
        legend_config = main_config.get("legend") or {}
        if cfg_get(legend_config, "enabled", True):
            ax.legend(
                loc=cfg_get(legend_config, "location", "best"),
                frameon=cfg_get(legend_config, "frameon", True),
                fontsize=legend_config.get("fontsize"),
            )

        # Annotation (fit statistics)
        annotation_config = main_config.get("annotation") or {}
        if cfg_get(annotation_config, "enabled", False):
            self._add_statistics_annotation(ax, result, annotation_config)

    def _plot_residuals(
        self,
        ax: plt.Axes,
        xdata: np.ndarray,
        residuals: np.ndarray,
        config: dict[str, Any],
        colors: dict[str, str],
    ) -> None:
        """Plot residuals subplot.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The axes to plot on.
        xdata : ndarray
            X data points.
        residuals : ndarray
            Residual values.
        config : dict
            Visualization configuration.
        colors : dict
            Color scheme dictionary.
        """
        residuals_config = config.get("residuals_plot") or {}

        # Get color from config or scheme
        residual_color = cfg_get(
            residuals_config,
            "color",
            cfg_get(colors, "residuals", "#2ca02c"),
        )

        # Plot residuals
        plot_type = cfg_get(residuals_config, "type", "scatter")
        marker = cfg_get(residuals_config, "marker", "o")
        size = cfg_get(residuals_config, "size", 15)
        alpha = cfg_get(residuals_config, "alpha", 0.7)

        if plot_type == "scatter":
            ax.scatter(
                xdata,
                residuals,
                marker=marker,
                s=size,
                c=residual_color,
                alpha=alpha,
            )
        elif plot_type == "stem":
            markerline, stemlines, baseline = ax.stem(xdata, residuals)
            plt.setp(markerline, color=residual_color, markersize=np.sqrt(size))
            plt.setp(stemlines, color=residual_color, alpha=alpha)
            plt.setp(baseline, visible=False)
        else:  # line
            ax.plot(xdata, residuals, marker=marker, color=residual_color, alpha=alpha)

        # Zero reference line
        if cfg_get(residuals_config, "show_zero_line", True):
            ax.axhline(
                0,
                linestyle=cfg_get(residuals_config, "zero_line_style", "--"),
                color=cfg_get(residuals_config, "zero_line_color", "gray"),
                linewidth=cfg_get(residuals_config, "zero_line_width", 1.0),
            )

        # Standard deviation bands
        std_config = residuals_config.get("std_bands") or {}
        if cfg_get(std_config, "enabled", False):
            std_residual = np.std(residuals)
            levels = cfg_get(std_config, "levels", [1, 2])
            band_colors = cfg_get(std_config, "colors", ["#fff3cd", "#ffe69c"])
            band_alpha = cfg_get(std_config, "alpha", 0.4)

            for i, level in enumerate(reversed(levels)):
                color = band_colors[min(i, len(band_colors) - 1)]
                ax.axhspan(
                    -level * std_residual,
                    level * std_residual,
                    color=color,
                    alpha=band_alpha,
                    zorder=0,
                )

        # Labels
        ax.set_xlabel(residuals_config.get("x_label") or "x")
        ax.set_ylabel(residuals_config.get("y_label") or "Residual")

        if residuals_config.get("title"):
            ax.set_title(residuals_config["title"])

    def _create_histogram_figure(
        self,
        residuals: np.ndarray,
        config: dict[str, Any],
    ) -> plt.Figure:
        """Create histogram of residuals.

        Parameters
        ----------
        residuals : ndarray
            Residual values.
        config : dict
            Visualization configuration.

        Returns
        -------
        matplotlib.figure.Figure
            The histogram figure.
        """
        style_name = cfg_get(config, "style", "publication")
        preset = STYLE_PRESETS.get(style_name, STYLE_PRESETS["publication"])
        figure_size = cfg_get(
            config, "figure_size", preset.get("figure_size", [6.0, 4.5])
        )

        # hist()/norm.fit() raise on NaN/Inf (e.g. a diverged fit).
        residuals = np.asarray(residuals)[np.isfinite(residuals)]

        fig, ax = plt.subplots(figsize=figure_size, layout="constrained")

        histogram_config = config.get("histogram") or {}

        # Get bins
        bins = cfg_get(histogram_config, "bins", "auto")
        if residuals.size == 0:  # e.g. a diverged fit: nothing to bin
            ax.text(
                0.5,
                0.5,
                "No finite residuals",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_xlabel(histogram_config.get("x_label") or "Residual")
            ax.set_ylabel(histogram_config.get("y_label") or "Density")
            return fig
        if bins == "sqrt":
            bins = int(np.sqrt(len(residuals)))
        elif bins == "sturges":
            bins = int(np.ceil(np.log2(len(residuals))) + 1)

        # Get colors
        colors = self._get_color_scheme(config)
        bar_color = cfg_get(
            histogram_config, "color", cfg_get(colors, "residuals", "#9467bd")
        )
        bar_alpha = cfg_get(histogram_config, "alpha", 0.7)
        edgecolor = cfg_get(histogram_config, "edgecolor", "white")

        # Plot histogram
        _n, _bin_edges, _patches = ax.hist(
            residuals,
            bins=bins,
            color=bar_color,
            alpha=bar_alpha,
            edgecolor=edgecolor,
            density=True,
        )

        # Overlay normal distribution fit
        if cfg_get(histogram_config, "show_normal_fit", True) and residuals.size:
            mu, std = stats.norm.fit(residuals)
            # Guard against std == 0 (e.g. perfect fit, all residuals identical),
            # which would cause norm.pdf to return inf/nan.
            if std > 0:
                x_norm = np.linspace(residuals.min(), residuals.max(), 100)
                y_norm = stats.norm.pdf(x_norm, mu, std)

                normal_color = cfg_get(
                    histogram_config,
                    "normal_color",
                    cfg_get(colors, "fit", "#d62728"),
                )
                ax.plot(
                    x_norm,
                    y_norm,
                    color=normal_color,
                    linewidth=2,
                    label="Normal fit",
                )
                ax.legend()

        # Labels
        ax.set_xlabel(histogram_config.get("x_label") or "Residual")
        ax.set_ylabel(histogram_config.get("y_label") or "Density")
        if histogram_config.get("title"):
            ax.set_title(histogram_config["title"])

        return fig

    def _calculate_confidence_band(
        self,
        model: Callable,
        x: np.ndarray,
        popt: np.ndarray,
        pcov: np.ndarray,
        confidence_level: float = 0.95,
        ndata: int | None = None,
        sigma: np.ndarray | None = None,
        absolute_sigma: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Calculate the confidence band of the mean response.

        Delegates to ``CurveFitResult.confidence_band`` so the CLI plot uses the
        library's quantile rule (normal for ``absolute_sigma=True``,
        Student-t with ``ndata - n_params`` degrees of freedom
        otherwise, NaN with a ``RuntimeWarning`` when there are none) and its
        domain-robust Jacobian (autodiff, adaptive finite-difference fallback).

        Parameters
        ----------
        model : callable
            Model function ``f(x, *params)``.
        x : ndarray
            X values for computing the band.
        popt : ndarray
            Fitted parameters.
        pcov : ndarray
            Parameter covariance matrix.
        confidence_level : float
            Confidence level (default 0.95 for 95% CI).
        ndata : int, optional
            Number of fitted data points. When omitted the noise is treated as
            estimated from a very large sample (quantile ~ normal); the plot
            code always passes it.
        sigma, absolute_sigma : optional
            The fit's weighting; ``absolute_sigma=True`` (with or without
            ``sigma``, which then defaults to 1) means the noise scale is known
            and selects the normal quantile.

        Returns
        -------
        tuple[ndarray, ndarray]
            Lower and upper bounds of the band; all NaN when it is undefined.
        """
        from nlsq.result import CurveFitResult

        popt = np.asarray(popt, dtype=float)
        n = 10**9 if ndata is None else int(ndata)
        result = CurveFitResult(
            {
                "popt": popt,
                "pcov": np.asarray(pcov, dtype=float),
                "model": model,
                "xdata": np.asarray(x),
                # only the length is used (degrees of freedom)
                "ydata": np.broadcast_to(0.0, (n,)),
                "sigma": sigma,
                "absolute_sigma": bool(absolute_sigma),
            }
        )
        try:
            lower, upper = result.confidence_band(np.asarray(x), confidence_level)
        except (FloatingPointError, ArithmeticError, ValueError, TypeError) as e:
            logger.warning("Confidence band is undefined: %s", e)
            nan = np.full(np.shape(x), np.nan)
            return nan, nan.copy()
        return np.asarray(lower), np.asarray(upper)

    def _get_residuals(
        self,
        result: dict[str, Any],
        data: dict[str, Any],
        model: Callable,
    ) -> np.ndarray | None:
        """Extract or compute residuals from result.

        Parameters
        ----------
        result : dict
            Fit result dictionary.
        data : dict
            Data dictionary.
        model : callable
            Model function.

        Returns
        -------
        ndarray or None
            Residual values, or None if cannot be computed.
        """
        # Data minus model, unweighted. result["fun"] is the sigma-weighted
        # (model - y)/sigma vector, so it is only a last-resort fallback.
        popt = _field(result, "popt")
        xdata = data.get("xdata")
        ydata = data.get("ydata")
        if popt is not None and xdata is not None and ydata is not None:
            try:
                y_fit = call_model(model, np.asarray(xdata), np.asarray(popt))
                return np.asarray(ydata) - np.asarray(y_fit)
            except Exception:
                pass

        fun = _field(result, "fun")
        return None if fun is None else np.asarray(fun)

    def _add_statistics_annotation(
        self,
        ax: plt.Axes,
        result: dict[str, Any],
        annotation_config: dict[str, Any],
    ) -> None:
        """Add fit statistics annotation to plot.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The axes to annotate.
        result : dict
            Fit result dictionary containing statistics.
        annotation_config : dict
            Annotation configuration.
        """
        lines = []

        statistics = _field(result, "statistics") or {}

        if cfg_get(annotation_config, "show_r_squared", True):
            r_squared = statistics.get("r_squared")
            if r_squared is not None:
                lines.append(f"$R^2 = {r_squared:.4f}$")

        if cfg_get(annotation_config, "show_rmse", False):
            rmse = statistics.get("rmse")
            if rmse is not None:
                lines.append(f"RMSE = {rmse:.4g}")

        if cfg_get(annotation_config, "show_chi_squared", False):
            chi_sq = statistics.get("chi_squared")
            if chi_sq is not None:
                lines.append(f"$\\chi^2 = {chi_sq:.4g}$")

        if not lines:
            return

        text = "\n".join(lines)
        fontsize = cfg_get(annotation_config, "fontsize", 9)
        location = cfg_get(annotation_config, "location", "upper right")

        # Map location string to axes coordinates
        location_map = {
            "upper right": (0.95, 0.95),
            "upper left": (0.05, 0.95),
            "lower right": (0.95, 0.05),
            "lower left": (0.05, 0.05),
            "center": (0.5, 0.5),
        }
        coords = location_map.get(location, (0.95, 0.95))

        # Determine alignment based on position
        ha = "right" if coords[0] > 0.5 else "left"
        va = "top" if coords[1] > 0.5 else "bottom"

        ax.text(
            coords[0],
            coords[1],
            text,
            transform=ax.transAxes,
            fontsize=fontsize,
            verticalalignment=va,
            horizontalalignment=ha,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.8},
        )

    def _save_figure(
        self,
        fig: plt.Figure,
        output_dir: Path,
        filename_base: str,
        formats: list[str],
        config: dict[str, Any],
    ) -> list[str]:
        """Save figure to multiple formats.

        Parameters
        ----------
        fig : matplotlib.figure.Figure
            The figure to save.
        output_dir : Path
            Output directory path.
        filename_base : str
            Base filename without extension.
        formats : list[str]
            List of format extensions (e.g., ["pdf", "png"]).
        config : dict
            Visualization configuration.

        Returns
        -------
        list[str]
            List of saved file paths.
        """
        style_name = cfg_get(config, "style", "publication")
        preset = STYLE_PRESETS.get(style_name, STYLE_PRESETS["publication"])
        dpi = cfg_get(config, "dpi", preset.get("dpi", 300))

        output_paths = []

        for fmt in formats:
            output_path = output_dir / f"{filename_base}.{fmt}"
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r".*Glyph 65534.*",
                    category=UserWarning,
                )
                fig.savefig(
                    output_path,
                    format=fmt,
                    dpi=dpi,
                    bbox_inches="tight",
                    facecolor="white",
                    edgecolor="none",
                )
            output_paths.append(str(output_path))

        return output_paths
