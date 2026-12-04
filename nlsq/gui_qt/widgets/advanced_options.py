"""
NLSQ Qt GUI Advanced Options Widget

This widget provides tabbed interface for advanced fitting options:
tolerances and multi-start.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

if TYPE_CHECKING:
    from nlsq.gui_qt.theme import ThemeConfig

from nlsq.gui_qt.session_state import MULTISTART_WORKFLOWS
from nlsq.gui_qt.widgets.param_config import _FloatEdit

__all__ = ["AdvancedOptionsWidget"]

logger = logging.getLogger(__name__)


class AdvancedOptionsWidget(QWidget):
    """Widget for advanced fitting options with tabbed interface.

    Provides tabs for:
    - Termination criteria (gtol, ftol, xtol, max_iter)
    - Multi-start configuration
    """

    # Signal emitted when options change
    options_changed = Signal(dict)

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize the advanced options widget.

        Parameters
        ----------
        parent : QWidget | None
            Parent widget
        """
        super().__init__(parent)
        # Non-auto workflows (e.g. "hpc") have no widget; carry them through.
        self._workflow = "auto"
        self._setup_ui()
        self._connect_signals()

    def _setup_ui(self) -> None:
        """Set up the widget UI."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # Create tab widget
        self._tabs = QTabWidget()

        # Termination tab
        self._tabs.addTab(self._create_termination_tab(), "Termination")

        # Multi-start tab
        self._tabs.addTab(self._create_multistart_tab(), "Multi-Start")

        layout.addWidget(self._tabs)

    def _create_termination_tab(self) -> QWidget:
        """Create the termination criteria tab."""
        widget = QWidget()
        layout = QFormLayout(widget)

        # gtol
        self._gtol_spin = _FloatEdit(1e-8, 0.0, 1.0)
        self._gtol_spin.setToolTip("Gradient tolerance for convergence")
        layout.addRow("Gradient Tolerance (gtol):", self._gtol_spin)

        # ftol
        self._ftol_spin = _FloatEdit(1e-8, 0.0, 1.0)
        self._ftol_spin.setToolTip("Function tolerance for convergence")
        layout.addRow("Function Tolerance (ftol):", self._ftol_spin)

        # xtol
        self._xtol_spin = _FloatEdit(1e-8, 0.0, 1.0)
        self._xtol_spin.setToolTip("Parameter tolerance for convergence")
        layout.addRow("Parameter Tolerance (xtol):", self._xtol_spin)

        # max_iterations
        self._max_iter_spin = QSpinBox()
        self._max_iter_spin.setRange(1, 10**9)
        self._max_iter_spin.setValue(200)
        self._max_iter_spin.setToolTip("Maximum number of iterations")
        layout.addRow("Max Iterations:", self._max_iter_spin)

        # max_function_evals
        self._max_fev_spin = QSpinBox()
        self._max_fev_spin.setRange(1, 10**9)
        self._max_fev_spin.setValue(2000)
        self._max_fev_spin.setToolTip("Maximum number of function evaluations")
        layout.addRow("Max Function Evals:", self._max_fev_spin)

        # absolute_sigma
        self._abs_sigma_check = QCheckBox("Absolute sigma")
        self._abs_sigma_check.setToolTip(
            "Checked: sigma holds true measurement errors and the covariance is "
            "used as is. Unchecked (default): sigma is relative and the "
            "covariance is rescaled by the reduced chi-square. Without a sigma "
            "column, unit sigma (sigma = 1) is assumed, and checking this keeps "
            "the covariance unscaled.",
        )
        layout.addRow("", self._abs_sigma_check)

        return widget

    def _create_multistart_tab(self) -> QWidget:
        """Create the multi-start options tab."""
        widget = QWidget()
        layout = QVBoxLayout(widget)

        # Enable checkbox
        self._multistart_check = QCheckBox("Enable Multi-Start Optimization")
        self._multistart_check.setToolTip(
            "Run optimization from multiple starting points",
        )
        layout.addWidget(self._multistart_check)

        # Options group (disabled when unchecked)
        self._multistart_group = QGroupBox("Multi-Start Options")
        self._multistart_group.setEnabled(False)
        group_layout = QFormLayout(self._multistart_group)

        # n_starts
        self._n_starts_spin = QSpinBox()
        self._n_starts_spin.setRange(1, 10**6)
        self._n_starts_spin.setValue(10)
        self._n_starts_spin.setToolTip("Number of starting points")
        group_layout.addRow("Number of Starts:", self._n_starts_spin)

        # sampler
        self._sampler_combo = QComboBox()
        self._sampler_combo.addItems(["lhs", "sobol", "halton"])
        self._sampler_combo.setToolTip("Sampling method for starting points")
        group_layout.addRow("Sampler:", self._sampler_combo)

        # center_on_p0
        self._center_check = QCheckBox("Center on initial guess")
        self._center_check.setChecked(True)
        group_layout.addRow("", self._center_check)

        # scale_factor
        self._scale_spin = QDoubleSpinBox()
        self._scale_spin.setRange(1e-6, 1e6)
        self._scale_spin.setValue(1.0)
        self._scale_spin.setDecimals(6)
        self._scale_spin.setToolTip("Scale factor for sampling region")
        # Exact value set by set_options: the spin box rounds to 6 decimals
        self._scale_exact: float | None = None
        self._scale_programmatic = False
        # connected before _emit_options so listeners never see a stale exact value
        self._scale_spin.valueChanged.connect(self._on_scale_edited)
        # typing/pasting the displayed number leaves valueChanged silent
        self._scale_spin.lineEdit().textEdited.connect(self._on_scale_edited)
        group_layout.addRow("Scale Factor:", self._scale_spin)

        layout.addWidget(self._multistart_group)
        layout.addStretch()

        # Connect enable checkbox
        self._multistart_check.toggled.connect(self._multistart_group.setEnabled)

        return widget

    def _connect_signals(self) -> None:
        """Connect internal signals to emit options_changed."""
        # Termination
        self._gtol_spin.valueChanged.connect(self._emit_options)
        self._ftol_spin.valueChanged.connect(self._emit_options)
        self._xtol_spin.valueChanged.connect(self._emit_options)
        self._max_iter_spin.valueChanged.connect(self._emit_options)
        self._max_fev_spin.valueChanged.connect(self._emit_options)
        self._abs_sigma_check.toggled.connect(self._emit_options)

        # Multi-start
        self._multistart_check.toggled.connect(self._on_multistart_toggled)
        self._multistart_check.toggled.connect(self._emit_options)
        self._n_starts_spin.valueChanged.connect(self._emit_options)
        self._sampler_combo.currentIndexChanged.connect(self._emit_options)
        self._center_check.toggled.connect(self._emit_options)
        self._scale_spin.valueChanged.connect(self._emit_options)

    def _on_multistart_toggled(self, checked: bool) -> None:
        self._workflow = "auto_global" if checked else "auto"

    def _emit_options(self) -> None:
        """Emit the current options."""
        self.options_changed.emit(self.get_options())

    def _on_scale_edited(self, _value: object = None) -> None:
        """A user edit retires the exact imported value for good."""
        if not self._scale_programmatic:
            self._scale_exact = None

    def _scale_value(self) -> float:
        """Scale factor; the imported exact value until the user edits the box."""
        shown = self._scale_spin.value()
        exact = self._scale_exact
        if exact is not None and shown == float(
            f"{exact:.{self._scale_spin.decimals()}f}"
        ):
            return exact
        return shown

    def get_options(self) -> dict[str, Any]:
        """Get the current options.

        Returns
        -------
        dict[str, Any]
            Dictionary with all option values.
        """
        return {
            # Termination
            "gtol": self._gtol_spin.value(),
            "ftol": self._ftol_spin.value(),
            "xtol": self._xtol_spin.value(),
            "max_iterations": self._max_iter_spin.value(),
            "max_function_evals": self._max_fev_spin.value(),
            "absolute_sigma": self._abs_sigma_check.isChecked(),
            # Multi-start
            "workflow": self._workflow,
            "n_starts": self._n_starts_spin.value(),
            "sampler": self._sampler_combo.currentText(),
            "center_on_p0": self._center_check.isChecked(),
            "scale_factor": self._scale_value(),
        }

    def set_options(self, options: dict[str, Any]) -> None:
        """Set the options.

        Parameters
        ----------
        options : dict[str, Any]
            Dictionary with option values; keys that are absent are left
            unchanged.
        """
        self._set_spinbox_options(options)
        self._set_checkbox_options(options)
        self._set_combo_options(options)

    def _set_spinbox_options(self, options: dict[str, Any]) -> None:
        """Set spinbox values from options dict."""
        spinbox_mapping = {
            "gtol": self._gtol_spin,
            "ftol": self._ftol_spin,
            "xtol": self._xtol_spin,
            "max_iterations": self._max_iter_spin,
            "max_function_evals": self._max_fev_spin,
            "n_starts": self._n_starts_spin,
            "scale_factor": self._scale_spin,
        }
        for key, spinbox in spinbox_mapping.items():
            if key in options:
                if spinbox is self._scale_spin:
                    self._scale_exact = float(options[key])
                    self._scale_programmatic = True
                try:
                    spinbox.setValue(options[key])
                finally:
                    self._scale_programmatic = False
                kept = (
                    self._scale_value()
                    if spinbox is self._scale_spin
                    else spinbox.value()
                )
                if kept != options[key]:
                    logger.warning(
                        "Advanced option %s=%r is outside the control's range; "
                        "adjusted to %r",
                        key,
                        options[key],
                        kept,
                    )

    def _set_checkbox_options(self, options: dict[str, Any]) -> None:
        """Set checkbox values from options dict."""
        # get_options() emits "workflow": "auto"/"auto_global" (matching the
        # presets in presets.py), never "enable_multistart" — that key was a
        # dead mapping entry no producer ever set, so presets like Robust/
        # Quality silently left the Multi-Start checkbox unchecked.
        if isinstance(options.get("workflow"), str):
            workflow = options["workflow"]
            changed = workflow != self._workflow
            # Blocked: the toggled handlers would emit, and keep, "auto" for "hpc"
            with QSignalBlocker(self._multistart_check):
                self._multistart_check.setChecked(workflow == "auto_global")
            self._workflow = workflow
            # hpc delegates to multi-start, so its options apply with the box off
            self._multistart_group.setEnabled(workflow in MULTISTART_WORKFLOWS)
            if changed:
                self._emit_options()

        checkbox_mapping = {
            "absolute_sigma": self._abs_sigma_check,
            "center_on_p0": self._center_check,
        }
        for key, checkbox in checkbox_mapping.items():
            if key in options:
                checkbox.setChecked(options[key])

    def _set_combo_options(self, options: dict[str, Any]) -> None:
        """Set combobox values from options dict."""
        combo_mapping = {
            "sampler": self._sampler_combo,
        }
        for key, combo in combo_mapping.items():
            if key in options:
                # the optimizer accepts any case ("SOBOL"); the items are lowercase
                idx = combo.findText(str(options[key]), Qt.MatchFlag.MatchFixedString)
                if idx >= 0:
                    combo.setCurrentIndex(idx)
                else:
                    logger.warning(
                        "Advanced option %s=%r is not available; keeping %r",
                        key,
                        options[key],
                        combo.currentText(),
                    )

    def set_theme(self, theme: ThemeConfig) -> None:
        """Apply theme to this widget.

        Parameters
        ----------
        theme : ThemeConfig
            Theme configuration. The method body does nothing: the theme is
            applied globally by ThemeManager (color scheme and application palette).
        """
        # Theme is applied globally by ThemeManager (color scheme and application palette)
