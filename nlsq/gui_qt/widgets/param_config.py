"""
NLSQ Qt GUI Parameter Configuration Widget

This widget allows users to configure parameter initial values and bounds
for curve fitting.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from PySide6.QtCore import QRegularExpression, Qt, Signal
from PySide6.QtGui import QRegularExpressionValidator
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

if TYPE_CHECKING:
    from nlsq.gui_qt.theme import ThemeConfig

__all__ = ["ParamConfigWidget"]

# Decimal or scientific notation, or +/-inf; no nan.
_FLOAT_RE = QRegularExpression(
    r"[+-]?(inf|(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?)",
    QRegularExpression.PatternOption.CaseInsensitiveOption,
)


class _FloatEdit(QLineEdit):
    """Line edit holding an exact float (repr round-trip, scientific, +/-inf).

    Unlike QDoubleSpinBox it never rounds to a fixed number of decimals.
    Values are clamped to [minimum, maximum].
    """

    valueChanged = Signal(float)

    def __init__(
        self, value: float, minimum: float = -math.inf, maximum: float = math.inf
    ) -> None:
        super().__init__()
        self._lo, self._hi = minimum, maximum
        self._value = value
        self.setText(repr(value))
        self.setValidator(QRegularExpressionValidator(_FLOAT_RE, self))
        self.editingFinished.connect(self._commit)

    def value(self) -> float:
        """Current value; text that does not parse leaves the last good value."""
        try:
            v = float(self.text())
        except ValueError:
            return self._value
        return self._value if math.isnan(v) else min(max(v, self._lo), self._hi)

    def setValue(self, value: float) -> None:
        value = float(value)
        self.setText(repr(value))
        self._commit()

    def focusOutEvent(self, event) -> None:
        # editingFinished is not emitted for half-typed ("1e") text, so commit
        # here to keep the displayed text and value() in agreement.
        super().focusOutEvent(event)
        self._commit()

    def _commit(self) -> None:
        v = self.value()
        self.setText(repr(v))
        if v != self._value:
            self._value = v
            self.valueChanged.emit(v)


class ParamConfigWidget(QWidget):
    """Widget for configuring parameter initial values and bounds.

    Provides:
    - Table with parameter names
    - Initial value inputs
    - Lower/upper bound inputs
    - Auto-estimate checkbox
    """

    # Signal emitted when configuration changes
    config_changed = Signal(list, tuple)  # p0, bounds

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize the parameter config widget.

        Parameters
        ----------
        parent : QWidget | None
            Parent widget
        """
        super().__init__(parent)
        self._param_names: list[str] = []
        self._setup_ui()
        self._connect_signals()

    def _setup_ui(self) -> None:
        """Set up the widget UI."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # Auto-estimate checkbox
        auto_row = QHBoxLayout()
        self._auto_p0_check = QCheckBox("Auto-estimate initial values")
        self._auto_p0_check.setChecked(True)
        self._auto_p0_check.setToolTip(
            "Use model's built-in p0 estimation if available",
        )
        auto_row.addWidget(self._auto_p0_check)
        auto_row.addStretch()
        layout.addLayout(auto_row)

        # Parameter table
        self._table = QTableWidget()
        self._table.setColumnCount(4)
        self._table.setHorizontalHeaderLabels(
            ["Parameter", "Initial Value", "Lower Bound", "Upper Bound"],
        )

        # Configure header
        header = self._table.horizontalHeader()
        if header is not None:
            header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
            header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
            header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
            header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)

        layout.addWidget(self._table)

        # Info label
        self._info_label = QLabel("Set parameters to configure fit")
        self._info_label.setStyleSheet("color: gray;")
        layout.addWidget(self._info_label)

    def _connect_signals(self) -> None:
        """Connect internal signals."""
        self._auto_p0_check.toggled.connect(self._on_auto_toggled)

    def _on_auto_toggled(self, checked: bool) -> None:
        """Handle auto-estimate toggle.

        Parameters
        ----------
        checked : bool
            Whether auto-estimate is enabled
        """
        for row in range(self._table.rowCount()):
            initial_value = self._table.cellWidget(row, 1)
            if initial_value is not None:
                initial_value.setEnabled(not checked)
        self._emit_config()

    def _emit_config(self) -> None:
        """Emit the current configuration."""
        p0, bounds = self.get_values()
        self.config_changed.emit(p0, bounds)

    def set_param_names(self, names: list[str]) -> None:
        """Set the parameter names.

        Parameters
        ----------
        names : list[str]
            List of parameter names
        """
        self._param_names = names
        self._table.setRowCount(len(names))

        for row, name in enumerate(names):
            # Parameter name (read-only)
            name_item = QTableWidgetItem(name)
            name_item.setFlags(name_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self._table.setItem(row, 0, name_item)

            # Initial value spinbox
            p0_spin = _FloatEdit(
                1.0, minimum=-1e308, maximum=1e308
            )  # p0 must be finite
            p0_spin.valueChanged.connect(self._emit_config)
            self._table.setCellWidget(row, 1, p0_spin)

            # Lower bound spinbox
            lower_spin = _FloatEdit(-math.inf)
            lower_spin.valueChanged.connect(self._emit_config)
            self._table.setCellWidget(row, 2, lower_spin)

            # Upper bound spinbox
            upper_spin = _FloatEdit(math.inf)
            upper_spin.valueChanged.connect(self._emit_config)
            self._table.setCellWidget(row, 3, upper_spin)

        self._info_label.setText(f"{len(names)} parameters")
        self._on_auto_toggled(self.is_auto_p0())

    def set_values(
        self,
        p0: list[float],
        bounds: tuple[list[float], list[float]] | None,
    ) -> None:
        """Set the parameter values.

        Parameters
        ----------
        p0 : list[float]
            Initial parameter values
        bounds : tuple[list[float], list[float]] | None
            Parameter bounds as (lower, upper) or None
        """
        for row, val in enumerate(p0):
            if row >= self._table.rowCount():
                break

            p0_spin = self._table.cellWidget(row, 1)
            if isinstance(p0_spin, _FloatEdit):
                p0_spin.setValue(val)

        if bounds is not None:
            lower, upper = bounds
            n_params = self._table.rowCount()
            # list(): ``ndarray * n`` multiplies the value instead of repeating it
            lower = list(lower) * n_params if len(lower) == 1 else lower
            upper = list(upper) * n_params if len(upper) == 1 else upper
            for row in range(min(len(lower), len(upper), n_params)):
                lower_spin = self._table.cellWidget(row, 2)
                if isinstance(lower_spin, _FloatEdit):
                    lower_spin.setValue(-math.inf if lower[row] is None else lower[row])

                upper_spin = self._table.cellWidget(row, 3)
                if isinstance(upper_spin, _FloatEdit):
                    upper_spin.setValue(math.inf if upper[row] is None else upper[row])

    def get_values(
        self,
    ) -> tuple[list[float], tuple[list[float | None], list[float | None]] | None]:
        """Get the current parameter values.

        Returns
        -------
        tuple[list[float], tuple[list[float | None], list[float | None]] | None]
            Tuple of (p0, bounds) where bounds is (lower, upper) or None.
            Bound values are None when infinite (unbounded).
        """
        p0: list[float] = []
        lower: list[float | None] = []
        upper: list[float | None] = []

        for row in range(self._table.rowCount()):
            p0_spin = self._table.cellWidget(row, 1)
            lower_spin = self._table.cellWidget(row, 2)
            upper_spin = self._table.cellWidget(row, 3)

            if not self.is_auto_p0() and isinstance(p0_spin, _FloatEdit):
                p0.append(p0_spin.value())
            if isinstance(lower_spin, _FloatEdit):
                lv = lower_spin.value()
                lower.append(None if lv == -math.inf else lv)
            if isinstance(upper_spin, _FloatEdit):
                uv = upper_spin.value()
                upper.append(None if uv == math.inf else uv)

        bounds = (lower, upper) if lower and upper else None
        if self.is_auto_p0() and not any(v is not None for v in (*lower, *upper)):
            bounds = None
        return p0, bounds

    def reset(self) -> None:
        """Restore auto-estimated p0 and unbounded defaults on every row."""
        for row in range(self._table.rowCount()):
            for col, default in ((1, 1.0), (2, -math.inf), (3, math.inf)):
                cell = self._table.cellWidget(row, col)
                if isinstance(cell, _FloatEdit):
                    cell.setValue(default)
        self._auto_p0_check.setChecked(True)

    def is_auto_p0(self) -> bool:
        """Check if auto-estimate is enabled.

        Returns
        -------
        bool
            True if auto-estimate is checked
        """
        return self._auto_p0_check.isChecked()

    def set_theme(self, theme: ThemeConfig) -> None:
        """Apply theme to this widget.

        Parameters
        ----------
        theme : ThemeConfig
            Theme configuration
        """
        # Theme is applied globally by ThemeManager (color scheme and application palette)
