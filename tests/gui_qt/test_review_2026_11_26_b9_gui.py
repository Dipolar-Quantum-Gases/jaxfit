"""Regression tests for the 2026-11-26 B9-gui_qt review findings (a01..a10)."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QMessageBox

pytestmark = pytest.mark.serial


def _linear(x, a, b):
    return a * x + b


@pytest.fixture(autouse=True)
def dialogs(monkeypatch):
    """Record modal dialogs instead of blocking on them."""
    shown: list[tuple[str, str]] = []
    for kind in ("critical", "warning", "information"):
        monkeypatch.setattr(
            QMessageBox,
            kind,
            lambda _parent, _title, text, *_a, _kind=kind, **_k: shown.append(
                (_kind, text)
            ),
        )
    return shown


@pytest.fixture
def data_page(app_state, qtbot):
    from nlsq.gui_qt.pages.data_loading import DataLoadingPage

    page = DataLoadingPage(app_state)
    qtbot.addWidget(page)
    return page


# --- a01: hpc without finite bounds must still run multi-start --------------


@pytest.mark.parametrize("workflow", ["hpc", "auto_global"])
def test_a01_degraded_global_workflow_runs_multistart(monkeypatch, workflow):
    from nlsq.gui_qt.adapters import fit_adapter

    seen: dict = {}

    def fake_fit(**kwargs):
        seen.update(kwargs)
        return {}

    monkeypatch.setattr(fit_adapter, "fit", fake_fit)
    x = np.linspace(0.0, 1.0, 10)
    config = fit_adapter.FitConfig(workflow=workflow, p0=[1.0, 0.0], n_starts=4)
    fit_adapter.execute_fit(x, 2 * x, None, _linear, config, None)

    assert seen["workflow"] == "auto"
    assert seen["multistart"] is True
    assert seen["n_starts"] == 4


@pytest.mark.parametrize("workflow", ["hpc", "auto_global"])
def test_a01_exported_script_runs_multistart(app_state, qtbot, workflow):
    from nlsq.gui_qt.pages.export import ExportPage

    x = np.linspace(0.0, 1.0, 10)
    app_state.set_data(x, 2 * x)
    app_state.set_model("builtin", {"name": "linear"}, _linear)
    app_state.state.p0 = [1.0, 0.0]
    app_state.state.workflow = workflow
    page = ExportPage(app_state)
    qtbot.addWidget(page)

    code = page.generate_python_code()

    assert "multistart=True" in code
    assert "workflow = 'auto'" in code


# --- a02: a new table must not inherit the previous file's 2-D mode ---------


def _load_surface(page, tmp_path):
    path = tmp_path / "surface.npz"
    t = np.linspace(0, 1, 10)
    np.savez(path, x=t, y=2 * t, z=np.ones(10))
    assert page._load_file(path, {"npz": {"z_key": "z"}})
    assert page._column_selector.get_selection()["z"] == 2


@pytest.mark.parametrize("source", ["file", "clipboard"])
@pytest.mark.parametrize("n_cols", [2, 3])
def test_a02_table_after_surface_returns_to_1d(data_page, tmp_path, source, n_cols):
    _load_surface(data_page, tmp_path)
    text = "".join(
        ",".join(str(v) for v in (i, 2 * i + 1, 0.5)[:n_cols]) + "\n"
        for i in range(1, 6)
    )

    if source == "file":
        path = tmp_path / "curve.csv"
        path.write_text(text, encoding="utf-8")
        assert data_page._load_file(path)
    else:
        data_page._clipboard_text.setPlainText(text)
        data_page._on_parse_clipboard()

    selector = data_page._column_selector
    assert selector.get_selection() == {
        "x": 0,
        "y": 1,
        "z": None,
        "sigma": 2 if n_cols == 3 else None,
    }
    assert selector._mode_1d.isChecked()
    assert data_page._xdata.ndim == 1
    assert data_page._apply_btn.isEnabled()


# --- a03: empty / null YAML subsections -------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "model:\n  type: custom\n  custom:\n",
        "model:\n  type: polynomial\n  polynomial:\n",
        "model:\n  type: polynomial\n  polynomial:\n    degree:\n",
        "model:\n  type: builtin\n  name: linear\n  parameters:\n",
        "fitting:\n  multistart:\n",
        "fitting:\n  multistart:\n    num_starts:\n    scale_factor:\n",
        "fitting:\n  global_optimization:\n",
        "fitting:\n  global_optimization:\n    n_starts:\n    sampler:\n",
        "fitting:\n  objective:\n    robust_loss:\n",
        "global_optimization:\n  n_starts: null\n  scale_factor:\n",
        "hybrid_streaming:\n  defense_layers:\n",
        "hybrid_streaming:\n  defense_layers:\n    layer1_warm_start:\n"
        "    layer2_adaptive_lr:\n    layer3_cost_guard:\n"
        "    layer4_step_clipping:\n",
        "hybrid_streaming:\n  defense_layers:\n    layer1_warm_start:\n"
        "      enabled:\n      threshold:\n",
    ],
)
def test_a03_null_subsections_keep_defaults(text):
    from nlsq.gui_qt.adapters.config_adapter import load_yaml_config
    from nlsq.gui_qt.session_state import SessionState

    state, default = load_yaml_config(text), SessionState()

    for name in (
        "polynomial_degree",
        "loss",
        "workflow",
        "n_starts",
        "sampler",
        "scale_factor",
        "layer1_enabled",
        "layer1_threshold",
        "p0",
    ):
        assert getattr(state, name) == getattr(default, name), name


def test_a03_empty_custom_section_keeps_flat_path():
    from nlsq.gui_qt.adapters.config_adapter import load_yaml_config

    state = load_yaml_config(
        "model:\n  type: custom\n  path: m.py\n  function: f\n  custom:\n"
    )

    assert (state.custom_file_path, state.custom_function_name) == ("m.py", "f")


def test_a03_non_mapping_subsection_is_a_clear_error():
    from nlsq.gui_qt.adapters.config_adapter import load_yaml_config

    with pytest.raises(ValueError, match=r"model\.custom must be a mapping"):
        load_yaml_config("model:\n  custom: 3\n")


@pytest.mark.parametrize(
    "text",
    [
        "",
        "data:\n  # commented out\n",
        "data:\n  input_file:\n",
        "data:\n  input_file: d.csv\n  npz:\n  hdf5:\n",
        "data:\n  input_file:\n  file: d.csv\n",
    ],
)
def test_a03_page_accepts_empty_data_sections(data_page, tmp_path, dialogs, text):
    (tmp_path / "d.csv").write_text("1,2\n3,4\n5,6\n", encoding="utf-8")
    config = tmp_path / "c.yaml"
    config.write_text(text, encoding="utf-8")

    data_page.load_yaml_config(config)

    assert dialogs == []
    assert (data_page._raw_data is not None) == ("d.csv" in text)


# --- a04: set_options must not lose the hpc workflow ------------------------


def test_a04_set_options_hpc_reaches_app_state(app_state, qtbot):
    from nlsq.gui_qt.pages.fitting_options import FittingOptionsPage

    page = FittingOptionsPage(app_state)
    qtbot.addWidget(page)
    widget = page._advanced_options
    emitted: list[str] = []
    widget.options_changed.connect(lambda o: emitted.append(o["workflow"]))

    # from checked (auto_global) and from unchecked (auto)
    for start in ("auto_global", "auto"):
        widget.set_options({"workflow": start})
        emitted.clear()
        widget.set_options({"workflow": "hpc"})

        assert emitted and set(emitted) == {"hpc"}
        assert app_state.state.workflow == "hpc"
        assert widget._multistart_group.isEnabled()
        assert not widget._multistart_check.isChecked()

    widget.set_options({"workflow": "auto"})
    assert app_state.state.workflow == "auto"
    assert not widget._multistart_group.isEnabled()


# --- a05: NumPy p0 / bounds -------------------------------------------------


@pytest.mark.parametrize(
    "bounds",
    [
        (np.array([0.0, 0.0]), np.array([10.0, 10.0])),
        ([np.float64(0.0)] * 2, [np.float64(10.0)] * 2),
        (np.array([0.0]), np.array([10.0])),
    ],
)
def test_a05_yaml_export_accepts_numpy_bounds(bounds):
    from nlsq.gui_qt.adapters.config_adapter import (
        export_yaml_config,
        load_yaml_config,
    )
    from nlsq.gui_qt.session_state import SessionState

    state = SessionState(p0=np.array([1.0, 2.0]), bounds=bounds)

    back = load_yaml_config(export_yaml_config(state))

    assert back.p0 == [1.0, 2.0]
    assert back.bounds == ([0.0, 0.0], [10.0, 10.0])


def test_a05_export_accepts_numpy_p0(app_state, qtbot):
    from nlsq.gui_qt.pages.export import ExportPage

    x = np.linspace(0.0, 1.0, 10)
    app_state.set_data(x, 2 * x)
    app_state.set_model("builtin", {"name": "linear"}, _linear)
    page = ExportPage(app_state)
    qtbot.addWidget(page)
    app_state.state.p0 = np.array([3.0, 4.0])

    assert "p0 = [3.0, 4.0]" in page.generate_python_code()


@pytest.mark.parametrize("refresh", ["_on_model_changed", "_restore_session_controls"])
def test_a05_fitting_options_accept_numpy_p0(app_state, qtbot, refresh):
    from nlsq.gui_qt.pages.fitting_options import FittingOptionsPage

    page = FittingOptionsPage(app_state)
    qtbot.addWidget(page)
    app_state.set_model("builtin", {"name": "linear"}, _linear)  # builds the rows
    app_state.state.auto_p0 = False
    page._param_config._auto_p0_check.setChecked(False)
    app_state.state.p0 = np.array([3.0, 4.0])

    # called directly: an exception inside a Qt slot would not fail here
    getattr(page, refresh)()

    assert page._param_config.get_values()[0] == [3.0, 4.0]


def test_a05_scalar_ndarray_bounds_are_repeated(qtbot):
    from nlsq.gui_qt.widgets.param_config import ParamConfigWidget

    widget = ParamConfigWidget()
    qtbot.addWidget(widget)
    widget.set_param_names(["a", "b", "c"])

    widget.set_values([1.0, 2.0, 3.0], (np.array([1.0]), np.array([10.0])))

    assert widget.get_values()[1] == ([1.0] * 3, [10.0] * 3)


# --- a06: explicitly named fields are copied --------------------------------


def test_a06_named_fields_copy_default_values():
    from nlsq.gui_qt.adapters.config_adapter import merge_configs
    from nlsq.gui_qt.session_state import SessionState

    base = SessionState(auto_p0=False, method="lm", gtol=1e-12)

    merged = merge_configs(base, SessionState(), fields=["auto_p0", "method", "gtol"])

    assert (merged.auto_p0, merged.method, merged.gtol) == (True, "trf", 1e-8)
    assert merge_configs(base, SessionState()).method == "lm"


# --- a07: varargs models still fill the results table -----------------------


def test_a07_results_table_names_varargs_parameters(app_state, qtbot):
    from nlsq.gui_qt.pages.results import ResultsPage
    from nlsq.result import OptimizeResult

    def varargs(x, *c):
        return c[0] * x + c[1]

    x = np.linspace(0.0, 4.0, 10)
    app_state.set_data(x, 2 * x + 1)
    app_state.set_model("custom", {"function": "varargs"}, varargs)
    page = ResultsPage(app_state)
    qtbot.addWidget(page)
    popt = np.array([2.0, 1.0])
    result = OptimizeResult(
        x=popt,
        popt=popt,
        pcov=np.diag([0.01, 0.01]),
        fun=np.zeros(10),
        success=True,
        nfev=5,
    )

    app_state.set_fit_result(result)
    page.update_results(result)

    assert page._get_param_names() == ["c0", "c1"]
    assert page._param_results._table.rowCount() == 2


# --- a08: residual spread --------------------------------------------------


@pytest.mark.parametrize(
    ("residuals", "expected"),
    [
        (1e16 + 2 * np.arange(4.0), np.sqrt(5.0)),
        (1e-170 * np.arange(1.0, 5.0), 1e-170 * np.sqrt(1.25)),
    ],
)
def test_a08_residual_std_is_accurate(qtbot, residuals, expected):
    from nlsq.gui_qt.plots.residuals_plot import ResidualsPlotWidget

    widget = ResidualsPlotWidget()
    qtbot.addWidget(widget)
    widget.set_residuals(np.arange(4.0), residuals)

    assert widget.get_statistics()["std"] == pytest.approx(expected, rel=1e-12, abs=0)


def test_a08_residual_colors_are_scale_invariant(qtbot):
    from nlsq.gui_qt.plots.residuals_plot import ResidualsPlotWidget

    widget = ResidualsPlotWidget()
    qtbot.addWidget(widget)
    r = np.array([-1.0, 0.2, 0.7, 3.0])

    def rgb(values):
        return np.array(
            [b.color().getRgb() for b in widget._get_residual_colors(values)]
        )

    np.testing.assert_allclose(rgb(1e-170 * r), rgb(r), atol=1)


# --- a09: file name and k-D data --------------------------------------------


def test_a09_apply_records_the_loaded_file(data_page, app_state, tmp_path):
    path = tmp_path / "sample.csv"
    path.write_text("x,y\n1,2\n3,4\n5,6\n", encoding="utf-8")
    assert data_page._load_file(path)
    # a failed load leaves the previous dataset and its name
    assert not data_page._load_file(tmp_path / "missing.csv")

    data_page._on_apply()
    assert app_state.state.data_file_name == str(path)

    data_page._clipboard_text.setPlainText("1,2\n3,4\n5,6\n")
    data_page._on_parse_clipboard()
    data_page._on_apply()
    assert app_state.state.data_file_name is None


def test_a09_reapply_keeps_restored_file_name(data_page, app_state):
    app_state.set_data(np.arange(5.0), np.arange(5.0), file_name="/data/a.csv")

    data_page._on_apply()

    assert app_state.state.data_file_name == "/data/a.csv"


@pytest.mark.parametrize("with_sigma", [False, True])
def test_a09_one_column_name_per_coordinate(data_page, app_state, with_sigma):
    xdata = np.arange(30.0).reshape(3, 10)
    sigma = np.ones(10) if with_sigma else None

    app_state.set_data(xdata, np.ones(10), sigma)

    extra = ["sigma"] if with_sigma else []
    assert data_page._column_names == ["x0", "x1", "x2", "y", *extra]
    assert data_page._raw_data.shape[1] == len(data_page._column_names)
    assert data_page._column_selector.get_selection() == {
        "x": 0,
        "y": 3,
        "z": None,
        "sigma": 4 if with_sigma else None,
    }
    assert data_page._xdata is app_state.state.xdata


# --- a10: autosave settings and empty arrays --------------------------------


def _manager(app_state, tmp_path, monkeypatch):
    from nlsq.gui_qt import autosave

    target = tmp_path / "session_autosave.json"
    monkeypatch.setattr(autosave, "AUTOSAVE_DIR", tmp_path)
    monkeypatch.setattr(autosave, "AUTOSAVE_FILE", target)
    return autosave.AutosaveManager(app_state), target


def test_a10_numeric_float_settings_are_saved_as_float(
    app_state, tmp_path, monkeypatch
):
    manager, _ = _manager(app_state, tmp_path, monkeypatch)
    app_state.state.scale_factor = 2
    app_state.state.gtol = 0
    app_state.state.ftol = np.float32(0.5)
    app_state.state.xtol = True  # not a number: dropped

    settings = manager._serialize_state()["settings"]

    for name, value in (("scale_factor", 2.0), ("gtol", 0.0), ("ftol", 0.5)):
        assert type(settings[name]) is float, name
        assert settings[name] == value
    assert "xtol" not in settings


def test_a10_unrepresentable_int_setting_is_ignored():
    from nlsq.gui_qt.autosave import _valid_settings

    assert _valid_settings({"gtol": 10**400, "ftol": 1}) == {"ftol": 1.0}


@pytest.mark.parametrize(
    "arrays",
    [
        {"xdata": [], "ydata": []},
        {"xdata": [[], []], "ydata": []},
        {"xdata": [1.0, 2.0], "ydata": [1.0, 2.0], "sigma": []},
    ],
)
def test_a10_empty_arrays_are_not_recovered(app_state, tmp_path, monkeypatch, arrays):
    manager, target = _manager(app_state, tmp_path, monkeypatch)
    target.write_text(json.dumps({"timestamp": "t", **arrays}), encoding="utf-8")

    manager.recover()

    state = app_state.state
    assert state.xdata is None
    assert state.ydata is None
    assert state.sigma is None


def test_a10_compute_statistics_names_the_empty_array():
    from nlsq.gui_qt.adapters.data_adapter import compute_statistics

    with pytest.raises(ValueError, match="xdata is empty"):
        compute_statistics(np.array([]), np.array([]))


@pytest.mark.parametrize(
    ("section", "key", "attr"),
    [
        ("model", "type", "model_type"),
        ("model", "name", "model_name"),
        ("fitting", "method", "method"),
        ("fitting", "workflow", "workflow"),
        ("fitting", "loss", "loss"),
    ],
)
def test_blank_top_level_yaml_key_keeps_the_default(section, key, attr):
    from nlsq.gui_qt.adapters.config_adapter import load_yaml_config
    from nlsq.gui_qt.session_state import SessionState

    state = load_yaml_config(f"{section}:\n  {key}:\n")
    assert getattr(state, attr) == getattr(SessionState(), attr)
