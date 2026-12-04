"""
NLSQ Qt GUI Fitting Options Page

This page allows users to configure fitting parameters and execute
the curve fitting operation with real-time progress feedback.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QObject, QSignalBlocker, QThread, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from nlsq.gui_qt.plots.live_cost_plot import LiveCostPlotWidget
from nlsq.gui_qt.presets import PRESETS
from nlsq.gui_qt.session_state import SessionState
from nlsq.gui_qt.theme import StatusPainter
from nlsq.gui_qt.widgets.advanced_options import AdvancedOptionsWidget
from nlsq.gui_qt.widgets.iteration_table import IterationTableWidget
from nlsq.gui_qt.widgets.param_config import ParamConfigWidget

if TYPE_CHECKING:
    from nlsq.gui_qt.app_state import AppState
    from nlsq.gui_qt.theme import ThemeConfig

__all__ = ["FittingOptionsPage"]

# SessionState fields the Advanced tabs do not show; a recovered session may set them
_SETTINGS_WITHOUT_CONTROL = (
    "chunk_size",
    "normalize",
    "warmup_iterations",
    "defense_preset",
    "layer1_enabled",
    "layer2_enabled",
    "layer3_enabled",
    "layer4_enabled",
)


class FitWorker(QObject):
    """Worker for running fit in background thread."""

    # Signals
    progress = Signal(int, float)  # iteration, cost
    finished = Signal(object)  # result
    error = Signal(str)  # error message
    aborted = Signal()  # user abort honoured (explicit flag, not message text)

    def __init__(self, state: Any) -> None:
        """Initialize the worker.

        Parameters
        ----------
        state : Any
            Session state with fit configuration
        """
        super().__init__()
        self._state = state
        self._abort_flag = False

    def run(self) -> None:
        """Execute the fitting operation."""
        from nlsq.gui_qt.adapters.fit_adapter import run_fit

        try:
            # Create callback for progress updates
            def progress_callback(iteration: int, cost: float) -> bool:
                self.progress.emit(iteration, cost)
                return not self._abort_flag

            # Run the fit
            result = run_fit(self._state, progress_callback=progress_callback)

            if self._abort_flag:
                self.aborted.emit()
            else:
                self.finished.emit(result)

        except Exception as e:
            if self._abort_flag:
                self.aborted.emit()
            else:
                self.error.emit(f"{type(e).__name__}: {e}")

    def abort(self) -> None:
        """Request abort of the fit."""
        self._abort_flag = True


class FittingOptionsPage(QWidget):
    """Page for configuring and running fits.

    Provides:
    - Guided/Advanced mode toggle
    - Preset selector (Fast/Robust/Quality) in Guided mode
    - Parameter configuration widget
    - Advanced options (tolerances, multi-start)
    - Run/Abort buttons
    - Live cost function plot
    - Iteration history table
    """

    # Signals
    fit_started = Signal()
    fit_progress = Signal(int, float)  # iteration, cost
    fit_completed = Signal(object)  # result
    fit_aborted = Signal()

    def __init__(self, app_state: AppState) -> None:
        """Initialize the fitting options page.

        Parameters
        ----------
        app_state : AppState
            Application state manager
        """
        super().__init__()
        self._app_state = app_state
        self._status = StatusPainter()
        self._fit_thread: QThread | None = None
        self._fit_worker: FitWorker | None = None
        # Keeps strong Python refs to threads in deferred cleanup so GC can't
        # destroy the QThread wrapper while the C++ thread is still running.
        self._pending_threads: set[QThread] = set()

        self._setup_ui()
        self._connect_signals()

    def _setup_ui(self) -> None:
        """Set up the page UI."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(16)

        # Title — 24px bold, consistent across all pages
        title = QLabel("Fitting Options")
        title.setStyleSheet("font-size: 24px; font-weight: bold;")
        layout.addWidget(title)

        # Mode selector
        mode_group = QGroupBox("Mode")
        mode_layout = QHBoxLayout(mode_group)

        self._mode_button_group = QButtonGroup()
        self._guided_radio = QRadioButton("Guided")
        self._advanced_radio = QRadioButton("Advanced")
        self._mode_button_group.addButton(self._guided_radio, 0)
        self._mode_button_group.addButton(self._advanced_radio, 1)
        self._guided_radio.setChecked(True)

        mode_layout.addWidget(self._guided_radio)
        mode_layout.addWidget(self._advanced_radio)
        mode_layout.addStretch()
        layout.addWidget(mode_group)

        # Main content with splitter
        splitter = QSplitter()

        # Left panel - Configuration
        left_panel = self._create_left_panel()
        splitter.addWidget(left_panel)

        # Right panel - Progress
        right_panel = self._create_right_panel()
        splitter.addWidget(right_panel)

        # Standard 40/60 split: config panel / live visualization
        splitter.setSizes([400, 600])
        layout.addWidget(splitter, 1)

        # Action buttons and progress
        self._create_action_section(layout)

    def _create_left_panel(self) -> QWidget:
        """Create the left panel with configuration options."""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 8, 0)
        layout.setSpacing(8)

        # Preset selector (Guided mode)
        self._preset_group = QGroupBox("Preset")
        preset_layout = QHBoxLayout(self._preset_group)

        self._preset_combo = QComboBox()
        self._preset_combo.addItems(list(PRESETS.keys()))
        self._preset_combo.setCurrentText("Robust")
        preset_layout.addWidget(self._preset_combo)
        preset_layout.addStretch()

        layout.addWidget(self._preset_group)

        # Parameter configuration
        param_group = QGroupBox("Parameter Configuration")
        param_layout = QVBoxLayout(param_group)
        self._param_config = ParamConfigWidget()
        param_layout.addWidget(self._param_config)
        layout.addWidget(param_group)

        # Advanced options (Advanced mode)
        self._advanced_group = QGroupBox("Advanced Options")
        advanced_layout = QVBoxLayout(self._advanced_group)
        self._advanced_options = AdvancedOptionsWidget()
        # Full default option set: Guided runs/Reset must not inherit hidden
        # Advanced-mode edits, nor recovered settings that have no control.
        defaults = SessionState()
        self._default_options = {
            **{name: getattr(defaults, name) for name in _SETTINGS_WITHOUT_CONTROL},
            **self._advanced_options.get_options(),
        }
        advanced_layout.addWidget(self._advanced_options)
        layout.addWidget(self._advanced_group)
        self._advanced_group.setVisible(False)

        layout.addStretch()
        return panel

    def _create_right_panel(self) -> QWidget:
        """Create the right panel with progress displays."""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 0, 0, 0)
        layout.setSpacing(8)

        # Live cost plot
        plot_group = QGroupBox("Cost Function")
        plot_layout = QVBoxLayout(plot_group)
        self._cost_plot = LiveCostPlotWidget()
        plot_layout.addWidget(self._cost_plot)
        layout.addWidget(plot_group, 1)

        # Iteration table
        table_group = QGroupBox("Iteration History")
        table_layout = QVBoxLayout(table_group)
        self._iteration_table = IterationTableWidget()
        table_layout.addWidget(self._iteration_table)
        layout.addWidget(table_group, 1)

        return panel

    def _create_action_section(self, parent_layout: QVBoxLayout) -> None:
        """Create the action buttons and progress section."""
        # Progress bar
        progress_row = QHBoxLayout()
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 0)  # Indeterminate
        self._progress_bar.setVisible(False)
        progress_row.addWidget(self._progress_bar)

        self._status_label = QLabel("Ready")
        self._status_label.setStyleSheet("color: gray;")
        progress_row.addWidget(self._status_label)
        parent_layout.addLayout(progress_row)

        # Buttons
        button_row = QHBoxLayout()
        button_row.setSpacing(8)
        button_row.addStretch()

        self._reset_btn = QPushButton("Reset")
        self._reset_btn.setToolTip("Reset all options to defaults")
        button_row.addWidget(self._reset_btn)

        self._abort_btn = QPushButton("Abort")
        self._abort_btn.setToolTip("Abort the running fit")
        self._abort_btn.setEnabled(False)
        self._abort_btn.setStyleSheet("background-color: #f44336; color: white;")
        button_row.addWidget(self._abort_btn)

        self._run_btn = QPushButton("Run Fit")
        self._run_btn.setToolTip("Start the curve fitting")
        self._run_btn.setStyleSheet("background-color: #4CAF50; color: white;")
        button_row.addWidget(self._run_btn)

        parent_layout.addLayout(button_row)

    def _connect_signals(self) -> None:
        """Connect internal signals."""
        self._mode_button_group.idClicked.connect(self._on_mode_changed)
        self._preset_combo.currentTextChanged.connect(self._on_preset_changed)
        self._reset_btn.clicked.connect(self.reset)
        self._run_btn.clicked.connect(self.run_fit)
        self._abort_btn.clicked.connect(self.abort_fit)

        # Connect to app state model changes
        self._app_state.model_changed.connect(self._on_model_changed)
        self._app_state.session_restored.connect(self._restore_session_controls)
        self._advanced_options.options_changed.connect(self._sync_options_to_state)
        self._param_config.config_changed.connect(self._sync_parameters_to_state)

    def _sync_parameters_to_state(self, p0: list, bounds: tuple) -> None:
        """Persist committed parameter edits before the next fit."""
        state = self._app_state.state
        state.auto_p0 = self._param_config.is_auto_p0()
        state.p0 = None if state.auto_p0 else p0
        state.bounds = bounds

    def _sync_options_to_state(self, options: dict[str, Any]) -> None:
        """Keep edits available to autosave before the first fit runs."""
        for name, value in options.items():
            if hasattr(self._app_state.state, name):
                setattr(self._app_state.state, name, value)

    def _restore_session_controls(self) -> None:
        """Show recovered settings before Run Fit reads the controls."""
        from dataclasses import fields

        state = self._app_state.state
        with QSignalBlocker(self._preset_combo):
            self._preset_combo.setCurrentText(state.preset)
        mode_id = 1 if state.mode == "advanced" else 0
        self._mode_button_group.button(mode_id).setChecked(True)
        self._on_mode_changed(mode_id)
        with QSignalBlocker(self._advanced_options):
            self._advanced_options.set_options(
                {field.name: getattr(state, field.name) for field in fields(state)}
            )
        with QSignalBlocker(self._param_config):
            self._param_config._auto_p0_check.setChecked(state.auto_p0)
            if state.p0 is not None or state.bounds is not None:
                self._param_config.set_values(
                    [] if state.p0 is None else state.p0, state.bounds
                )

    def _on_mode_changed(self, mode_id: int) -> None:
        """Handle mode change.

        Parameters
        ----------
        mode_id : int
            Mode button ID (0=Guided, 1=Advanced)
        """
        is_advanced = mode_id == 1
        self._app_state.state.mode = "advanced" if is_advanced else "guided"
        self._preset_group.setVisible(not is_advanced)
        self._advanced_group.setVisible(is_advanced)

    def _on_preset_changed(self, preset_name: str) -> None:
        """Handle preset change.

        Parameters
        ----------
        preset_name : str
            Selected preset name
        """
        if preset_name in PRESETS:
            self._app_state.state.preset = preset_name
            # Keys the preset lacks (e.g. n_starts for Fast) return to their
            # defaults instead of keeping the previous preset's value; the
            # statistical convention is not a preset property, so it stays.
            defaults = {
                k: v for k, v in self._default_options.items() if k != "absolute_sigma"
            }
            self._advanced_options.set_options({**defaults, **PRESETS[preset_name]})

    def _on_model_changed(self) -> None:
        """Handle model change to update parameter config."""
        from nlsq.gui_qt.adapters.model_adapter import get_model_info

        state = self._app_state.state
        if state.model_func is not None:
            info = get_model_info(state.model_func)
            param_names = info.get("param_names", [])
            with QSignalBlocker(self._param_config):
                self._param_config.set_param_names(param_names)
                if state.p0 is not None or state.bounds is not None:
                    self._param_config.set_values(
                        [] if state.p0 is None else state.p0, state.bounds
                    )

    def run_fit(self) -> None:
        """Execute the curve fitting operation."""
        # Guard against double invocation — check both tracked thread ref and
        # app-level running flag (thread ref is cleared in deferred cleanup)
        if self._fit_thread is not None:
            return
        if getattr(self._app_state.state, "fit_running", False):
            return

        # Check prerequisites
        state = self._app_state.state
        if state.xdata is None or state.ydata is None:
            QMessageBox.warning(
                self,
                "No Data",
                "Please load data before running fit.",
            )
            return

        if state.model_func is None:
            QMessageBox.warning(
                self,
                "No Model",
                "Please select a model before running fit.",
            )
            return

        # Update state with current options
        if self._guided_radio.isChecked():
            # absolute_sigma is not a preset property: keep the user's setting
            defaults = {
                k: v for k, v in self._default_options.items() if k != "absolute_sigma"
            }
            self._sync_options_to_state(
                {**defaults, **PRESETS.get(self._preset_combo.currentText(), {})}
            )
        else:
            self._sync_options_to_state(self._advanced_options.get_options())

        # Update p0 and bounds from param config
        self._sync_parameters_to_state(*self._param_config.get_values())
        state.p0 = state.p0 or None  # zero manual rows -> None, not []

        # Clear previous results
        self._cost_plot.reset()
        self._iteration_table.clear()

        # Update UI state
        self._set_running_state(True)

        # Create and start worker thread
        # snapshot_for_fit() deep-copies arrays so UI mutations can't race with
        # the worker reading the same ndarray objects.
        self._fit_thread = QThread()
        self._fit_epoch = self._app_state.input_epoch
        self._fit_settings = state.snapshot_for_fit()
        self._fit_worker = FitWorker(self._fit_settings)
        self._fit_worker.moveToThread(self._fit_thread)

        # Connect signals
        self._fit_thread.started.connect(self._fit_worker.run)
        self._fit_worker.progress.connect(self._on_fit_progress)
        self._fit_worker.finished.connect(self._on_fit_finished)
        self._fit_worker.error.connect(self._on_fit_error)
        self._fit_worker.aborted.connect(self._on_fit_aborted)
        self._fit_worker.finished.connect(self._cleanup_thread)
        self._fit_worker.error.connect(self._cleanup_thread)
        self._fit_worker.aborted.connect(self._cleanup_thread)

        # Start
        self._fit_thread.start()
        self.fit_started.emit()
        self._app_state.set_fit_running(True)

    def abort_fit(self) -> None:
        """Abort the running fit operation."""
        if self._fit_worker is not None:
            self._fit_worker.abort()
            self._status_label.setText("Aborting...")

    def _fit_is_stale(self) -> bool:
        """True when data or model changed after the running fit started."""
        return getattr(self, "_fit_epoch", self._app_state.input_epoch) != (
            self._app_state.input_epoch
        )

    def _discard_stale_fit(self) -> None:
        """Release the UI for a fit whose inputs are gone, without reporting it."""
        self._set_running_state(False)
        self._app_state.set_fit_running(False)
        self._status_label.setText("Fit discarded: data or model changed")
        self._status.paint(self._status_label, "warn")

    def _on_fit_progress(self, iteration: int, cost: float) -> None:
        """Handle fit progress update.

        Parameters
        ----------
        iteration : int
            Current iteration
        cost : float
            Current cost value
        """
        self._cost_plot.add_point(iteration, cost)
        self._iteration_table.add_iteration(iteration, cost)
        self._status_label.setText(f"Iteration {iteration}: cost = {cost:.6g}")
        self.fit_progress.emit(iteration, cost)
        self._app_state.emit_fit_progress(iteration, cost)

    def _on_fit_finished(self, result: object) -> None:
        """Handle fit completion.

        Parameters
        ----------
        result : object
            Fit result object
        """
        if self._fit_is_stale():
            # data/model changed mid-fit: the result belongs to the old inputs
            self._discard_stale_fit()
            return
        self._set_running_state(False)
        self._status_label.setText("Fit completed")
        self._status.paint(self._status_label, "ok")

        # Update app state — navigation to Results page happens via signal
        self._app_state.set_fit_result(result, getattr(self, "_fit_settings", None))
        self.fit_completed.emit(result)

    def _on_fit_error(self, message: str) -> None:
        """Handle fit error.

        Parameters
        ----------
        message : str
            Error message
        """
        if self._fit_is_stale():
            self._discard_stale_fit()
            return
        self._set_running_state(False)

        self._app_state.set_fit_running(False)

        self._status_label.setText("Fit failed")
        self._status.paint(self._status_label, "bad")
        QMessageBox.critical(
            self,
            "Fit Error",
            f"Curve fitting failed:\n\n{message}",
        )

    def _on_fit_aborted(self) -> None:
        """Handle a fit stopped by the user."""
        if self._fit_is_stale():
            self._discard_stale_fit()
            return
        self._set_running_state(False)
        self._app_state.set_fit_running(False)
        self._status_label.setText("Fit aborted")
        self._status.paint(self._status_label, "warn")
        self._app_state.set_fit_aborted()
        self.fit_aborted.emit()

    def _cleanup_thread(self) -> None:
        """Clean up the worker thread.

        Uses a short synchronous wait (100ms) to avoid blocking the main
        thread.  If the thread hasn't finished by then, cleanup is deferred
        to the thread's ``finished`` signal so the UI stays responsive.
        """
        if self._fit_thread is not None:
            self._fit_thread.quit()
            if self._fit_thread.wait(100):  # brief non-blocking check
                # Thread stopped cleanly — safe to delete immediately
                if self._fit_worker is not None:
                    self._fit_worker.deleteLater()
                    self._fit_worker = None
                self._fit_thread.deleteLater()
                self._fit_thread = None
            else:
                # Deferred cleanup via finished signal — keeps UI responsive
                # while JAX GPU operations complete in the background.
                import logging

                logging.getLogger(__name__).warning(
                    "Fit thread did not stop within timeout; "
                    "allowing it to finish in background",
                )
                thread = self._fit_thread
                worker = self._fit_worker
                # Hold strong Python refs in _pending_threads until the C++
                # thread actually finishes. Without this, GC may destroy the
                # Python wrapper before C++ is done → "QThread: Destroyed
                # while thread is still running" SIGABRT.
                self._pending_threads.add(thread)

                def _deferred_delete(
                    t: QThread = thread,
                    w: FitWorker | None = worker,
                ) -> None:
                    # Disconnect first to guard against double-firing if both
                    # worker.finished and worker.error somehow both led here
                    # before the C++ thread finished. deleteLater() is
                    # idempotent, but two calls would still fire two events.
                    # Disconnect to guard against double-firing — idempotent.
                    with contextlib.suppress(RuntimeError):
                        t.finished.disconnect(_deferred_delete)
                    self._pending_threads.discard(t)
                    if w is not None:
                        w.deleteLater()
                    t.deleteLater()

                thread.finished.connect(_deferred_delete)
                self._fit_thread = None
                self._fit_worker = None

    def _set_running_state(self, running: bool) -> None:
        """Update UI for running/stopped state.

        Parameters
        ----------
        running : bool
            Whether fit is running
        """
        self._run_btn.setEnabled(not running)
        self._abort_btn.setEnabled(running)
        self._reset_btn.setEnabled(not running)
        self._progress_bar.setVisible(running)
        self._preset_combo.setEnabled(not running)
        self._param_config.setEnabled(not running)
        self._advanced_options.setEnabled(not running)

        if running:
            self._status_label.setText("Running...")
            self._status.paint(self._status_label, "info")

    def set_app_state(self, state: AppState) -> None:
        """Set the application state.

        Parameters
        ----------
        state : AppState
            Application state manager.
        """
        self._app_state = state

    def set_theme(self, theme: ThemeConfig) -> None:
        """Apply theme to this page.

        Parameters
        ----------
        theme : ThemeConfig
            Theme configuration.
        """
        self._status.set_theme(theme)
        self._cost_plot.set_theme(theme)
        self._iteration_table.set_theme(theme)
        self._param_config.set_theme(theme)
        self._advanced_options.set_theme(theme)

    def reset(self) -> None:
        """Reset the page to initial state."""
        self._guided_radio.setChecked(True)
        self._on_mode_changed(0)
        self._preset_combo.setCurrentText("Robust")
        # setCurrentText is a no-op when already Robust: restore explicitly
        self._advanced_options.set_options(
            {**self._default_options, **PRESETS["Robust"]}
        )
        self._sync_options_to_state(
            {name: self._default_options[name] for name in _SETTINGS_WITHOUT_CONTROL}
        )
        self._app_state.state.preset = "Robust"
        # manual initial guesses / bounds are options too (Run Fit reads them)
        self._param_config.reset()
        self._sync_parameters_to_state(*self._param_config.get_values())
        self._cost_plot.reset()
        self._iteration_table.clear()
        self._status_label.setText("Ready")
        self._status.clear(self._status_label, "color: gray;")
