"""Round-4 GUI regressions: Advanced-mode clamping, ignored streaming/defense
controls, keyword-only custom model parameters."""

from __future__ import annotations

import os
import warnings

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")


# --- 1. Advanced mode must round-trip restored settings ---------------------


@pytest.mark.serial
def test_advanced_restore_roundtrips_exactly(app_state, qtbot):
    from nlsq.gui_qt.pages.fitting_options import FittingOptionsPage

    page = FittingOptionsPage(app_state)
    qtbot.addWidget(page)
    s = app_state.state
    s.mode = "advanced"
    s.workflow = "hpc"
    s.scale_factor = 0.125
    s.gtol = 1e-16
    s.n_starts = 1
    s.max_function_evals = 5_000_000

    page._restore_session_controls()
    page._sync_options_to_state(page._advanced_options.get_options())

    assert s.workflow == "hpc"
    assert s.scale_factor == 0.125
    assert s.gtol == 1e-16
    assert s.n_starts == 1
    assert s.max_function_evals == 5_000_000


@pytest.mark.serial
def test_workflow_checkbox_toggles_between_auto_and_global(qtbot):
    from nlsq.gui_qt.widgets.advanced_options import AdvancedOptionsWidget

    w = AdvancedOptionsWidget()
    qtbot.addWidget(w)
    w.set_options({"workflow": "hpc"})
    assert w.get_options()["workflow"] == "hpc"
    w._multistart_check.setChecked(True)
    assert w.get_options()["workflow"] == "auto_global"
    w._multistart_check.setChecked(False)
    assert w.get_options()["workflow"] == "auto"


# --- 2. Streaming / Defense settings: no controls, still noted if restored --

_NO_CONTROL = {
    "chunk_size": 5000,
    "normalize": False,
    "warmup_iterations": 50,
    "defense_preset": "relaxed",
    "layer1_enabled": False,
    "layer2_enabled": False,
    "layer3_enabled": False,
    "layer4_enabled": False,
}


@pytest.mark.serial
def test_advanced_options_show_only_tabs_a_fit_uses(qtbot):
    from nlsq.gui_qt.widgets.advanced_options import AdvancedOptionsWidget

    w = AdvancedOptionsWidget()
    qtbot.addWidget(w)
    tabs = [w._tabs.tabText(i) for i in range(w._tabs.count())]
    assert tabs == ["Termination", "Multi-Start"]
    assert not _NO_CONTROL.keys() & w.get_options().keys()


def _page_with_recovered_settings(app_state, qtbot):
    from nlsq.gui_qt.pages.fitting_options import FittingOptionsPage

    page = FittingOptionsPage(app_state)
    qtbot.addWidget(page)
    for name, value in _NO_CONTROL.items():
        setattr(app_state.state, name, value)
    app_state.session_restored.emit()
    # restoring the controls must not silently drop what was recovered
    assert {n: getattr(app_state.state, n) for n in _NO_CONTROL} == _NO_CONTROL
    return page


def _assert_defaults(state):
    from nlsq.gui_qt.session_state import SessionState

    default = SessionState()
    for name in _NO_CONTROL:
        assert getattr(state, name) == getattr(default, name), name


@pytest.mark.serial
def test_reset_clears_settings_without_a_control(app_state, qtbot):
    page = _page_with_recovered_settings(app_state, qtbot)
    page.reset()
    _assert_defaults(app_state.state)


@pytest.mark.serial
def test_guided_run_clears_settings_without_a_control(app_state, qtbot, monkeypatch):
    from nlsq.gui_qt.pages import fitting_options

    monkeypatch.setattr(fitting_options.QThread, "start", lambda self: None)
    page = _page_with_recovered_settings(app_state, qtbot)
    app_state.state.xdata = np.linspace(0.0, 1.0, 5)
    app_state.state.ydata = np.linspace(0.0, 1.0, 5)
    app_state.state.model_func = lambda x, a: a * x
    page._guided_radio.setChecked(True)
    page.run_fit()
    assert page._fit_thread is not None
    _assert_defaults(app_state.state)


@pytest.mark.serial
def test_advanced_run_keeps_settings_without_a_control(app_state, qtbot, monkeypatch):
    """The fit then reports them as unused; only Reset or Guided mode clears them."""
    from nlsq.gui_qt.pages import fitting_options

    monkeypatch.setattr(fitting_options.QThread, "start", lambda self: None)
    page = _page_with_recovered_settings(app_state, qtbot)
    app_state.state.xdata = np.linspace(0.0, 1.0, 5)
    app_state.state.ydata = np.linspace(0.0, 1.0, 5)
    app_state.state.model_func = lambda x, a: a * x
    page._advanced_radio.setChecked(True)
    page.run_fit()
    assert page._fit_thread is not None
    assert {n: getattr(app_state.state, n) for n in _NO_CONTROL} == _NO_CONTROL


def test_repeated_fit_reports_an_ignored_argument_again():
    """The warning is attributed outside nlsq, so a filter must keep it repeating."""
    from nlsq.core.minpack import CurveFit
    from nlsq.gui_qt.adapters.fit_adapter import capture_fit_diagnostics

    namespace = {"warn": CurveFit._warn_unsupported_args}
    exec(compile("def call(): warn('m', ftol=True)", "<not-nlsq>", "exec"), namespace)
    with warnings.catch_warnings():
        warnings.simplefilter("default")
        seen = []
        for _ in range(2):
            with capture_fit_diagnostics() as messages:
                namespace["call"]()
            seen.append(any("are ignored" in m for m in messages))
    assert seen == [True, True]


def _run(**overrides):
    import nlsq.gui_qt.adapters.fit_adapter as fa
    from tests.gui_qt.test_review_2026_11_04_gui import _exp_state

    s = _exp_state()
    for k, v in overrides.items():
        setattr(s, k, v)
    return fa.run_fit(s)


def test_layer_off_is_noted_on_result():
    r = _run(layer3_enabled=False)
    notes = " ".join(r["gui_notes"])
    assert "hybrid" in notes and "defense" in notes.lower()


def test_streaming_controls_are_noted_on_result():
    r = _run(normalize=False, warmup_iterations=50, defense_preset="relaxed")
    notes = " ".join(r["gui_notes"])
    for key in ("normalize", "warmup", "defense preset"):
        assert key in notes


def test_default_streaming_controls_add_no_note():
    r = _run()
    assert "gui_notes" not in r or not any("hybrid" in n for n in r["gui_notes"])


# --- 3. Keyword-only custom-model parameters are rejected -------------------


def test_keyword_only_model_is_rejected():
    from nlsq.gui_qt.adapters.model_adapter import parse_custom_model_string

    code = "def f(x, a, *, b=1.0):\n    return a * x + b\n"
    with pytest.raises(ValueError, match="keyword-only"):
        parse_custom_model_string(code, "f")


@pytest.mark.serial
def test_keyword_only_model_sets_no_model_on_page(qtbot, app_state, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from nlsq.gui_qt.pages.model_selection import ModelSelectionPage

    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: None))
    page = ModelSelectionPage(app_state)
    qtbot.addWidget(page)
    page._code_editor.set_code("def f(x, a, *, b=1.0):\n    return a * x + b\n")
    page._function_combo.clear()
    page._function_combo.addItem("f")
    page._on_function_selected(0)
    assert page._current_model is None
    assert "keyword-only" in (page._custom_error or "")
