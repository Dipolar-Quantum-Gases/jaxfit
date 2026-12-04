"""Regression tests for the 2026-11-26 B9-gui_qt codex findings (C01..C04)."""

from __future__ import annotations

import json
import os
import runpy
import zipfile

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QMessageBox

pytestmark = pytest.mark.serial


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


def _fit_custom(app_state, code, x, y, sigma=None, function="model", p0=None):
    from nlsq.gui_qt.adapters.fit_adapter import run_fit
    from nlsq.gui_qt.adapters.model_adapter import get_model

    app_state.set_data(x, y, sigma)
    config = {"code": code, "function": function}
    app_state.set_model("custom", config, get_model("custom", config))
    if p0 is not None:  # after set_model, which resets it
        app_state.state.p0 = p0
        app_state.state.auto_p0 = False
    result = run_fit(app_state.state)
    app_state.set_fit_result(result)
    assert result.success
    return result


# --- C01: a constant model (scalar or length-1 output) plots and exports -----


@pytest.mark.parametrize(
    "body", ["return offset", "return jnp.atleast_1d(offset)"], ids=["0d", "len1"]
)
def test_c01_constant_model_results_and_exports(app_state, qtbot, tmp_path, body):
    from nlsq.gui_qt.pages.export import ExportPage
    from nlsq.gui_qt.pages.results import ResultsPage

    x = np.arange(1.0, 7.0)
    y = 3.0 + 0.2 * np.sin(x)
    code = f"import jax.numpy as jnp\ndef model(x, offset):\n    {body}\n"
    result = _fit_custom(app_state, code, x, y)
    offset = float(result.popt[0])

    results = ResultsPage(app_state)
    qtbot.addWidget(results)
    results.update_results(result)
    status = results._status_label.text()
    assert "Could not display" not in status
    assert "could not be evaluated" not in status
    plot = results._fit_plot
    assert plot._fit_y.shape == plot._fit_x.shape == (500,)
    np.testing.assert_allclose(plot._fit_y, offset)
    assert plot._conf_lower.shape == plot._conf_upper.shape == (500,)
    assert np.all(plot._conf_lower < offset)
    assert np.all(plot._conf_upper > offset)

    export = ExportPage(app_state)
    qtbot.addWidget(export)
    path = tmp_path / "data.csv"
    export.export_csv(str(path), include_data=True)
    table = np.loadtxt(path, delimiter=",", skiprows=1)
    assert table.shape == (6, 4)
    np.testing.assert_allclose(table[:, 2], offset)
    np.testing.assert_allclose(table[:, 3], y - offset)
    stats = json.loads(export._generate_json())["statistics"]
    assert stats["rmse"] == pytest.approx(np.sqrt(np.mean((y - offset) ** 2)))
    export.export_session_bundle(str(tmp_path / "session.zip"))
    with zipfile.ZipFile(tmp_path / "session.zip") as archive:
        assert len(archive.read("data.csv").decode().strip().splitlines()) == 7


# --- C02: editing a restored multi-predictor session keeps the predictors ----


@pytest.mark.parametrize("n_predictors", [1, 3])
def test_c02_sigma_edit_keeps_restored_predictors(app_state, data_page, n_predictors):
    x = np.vstack([np.arange(5.0) + 10 * i for i in range(n_predictors)])
    y = np.arange(5.0) + 100
    app_state.set_data(x, y, np.full(5, 0.5))

    selection = data_page._column_selector.get_selection()
    data_page._column_selector.set_selection({**selection, "sigma": None})
    assert data_page._apply_btn.isEnabled()
    data_page._on_apply()

    np.testing.assert_array_equal(app_state.state.xdata, x)
    np.testing.assert_array_equal(app_state.state.ydata, y)
    assert app_state.state.sigma is None

    # and back: re-adding sigma still keeps the matrix
    data_page._column_selector.set_selection(selection)
    data_page._on_apply()
    np.testing.assert_array_equal(app_state.state.xdata, x)
    np.testing.assert_array_equal(app_state.state.sigma, np.full(5, 0.5))


def test_c02_changing_x_is_an_announced_single_predictor_choice(app_state, data_page):
    x = np.vstack([np.arange(5.0) + 10 * i for i in range(3)])
    app_state.set_data(x, np.arange(5.0) + 100)
    selector = data_page._column_selector

    selector.set_selection({"x": 1, "y": 3, "sigma": None})
    np.testing.assert_array_equal(data_page._xdata, x[1])
    assert "drops 2" in data_page._validation_label.text()
    data_page._on_apply()
    np.testing.assert_array_equal(app_state.state.xdata, x[1])

    selector.set_selection({"x": 0, "y": 3, "sigma": None})
    np.testing.assert_array_equal(data_page._xdata, x)
    assert "drops" not in data_page._validation_label.text()

    # a predictor kept in X cannot also be the response or the uncertainty
    for bad in ({"x": 0, "y": 1, "sigma": None}, {"x": 0, "y": 3, "sigma": 2}):
        selector.set_selection(bad)
        assert not data_page._apply_btn.isEnabled()


def test_c02_new_table_forgets_restored_predictors(app_state, data_page):
    app_state.set_data(np.vstack([np.arange(5.0)] * 3), np.arange(5.0))
    data_page._clipboard_text.setPlainText("1,2\n3,4\n5,7\n")
    data_page._on_parse_clipboard()

    np.testing.assert_array_equal(data_page._xdata, [1, 3, 5])
    assert "predictor" not in data_page._validation_label.text()


# --- C03: the exported script and the custom model do not share a namespace --

_COLLIDING_MODELS = {
    # the model's NumPy alias must not replace the script's NumPy
    "np_alias": (
        "import jax.numpy as np\ndef model(x, slope):\n"
        "    return slope * np.asarray(x)\n",
        "model",
    ),
    # module constants the script's own variables would overwrite
    "constants": (
        "sigma = 2.0\np0 = 0.5\nbounds = 1.0\nxdata = 3.0\nresult = 4.0\n"
        "def model(x, slope):\n"
        "    return slope * x * sigma * p0 * bounds * xdata / result\n",
        "model",
    ),
    # a helper called `model` next to the selected function
    "helper_named_model": (
        "def model(x):\n    return 2.0 * x\n"
        "def peak(x, slope):\n    return slope * model(x)\n",
        "peak",
    ),
    # function named like a script variable
    "function_named_np": ("def np(x, slope):\n    return slope * x\n", "np"),
    "future_import": (
        "from __future__ import annotations\n"
        "DOC = \"\"\"triple\\n'''quotes'''\"\"\"\n"
        "def model(x, slope):\n    return slope * x\n",
        "model",
    ),
}


@pytest.mark.parametrize("case", _COLLIDING_MODELS)
def test_c03_bundle_script_reproduces_fit(app_state, qtbot, tmp_path, case):
    from nlsq.gui_qt.pages.export import ExportPage

    code, function = _COLLIDING_MODELS[case]
    x = np.linspace(1.0, 4.0, 24)
    y = x + 0.01 * np.sin(7 * x)
    result = _fit_custom(
        app_state, code, x, y, sigma=np.full(24, 0.1), function=function
    )

    page = ExportPage(app_state)
    qtbot.addWidget(page)
    page.export_session_bundle(str(tmp_path / "session.zip"))
    with zipfile.ZipFile(tmp_path / "session.zip") as archive:
        archive.extractall(tmp_path / "unpacked")
    ns = runpy.run_path(str(tmp_path / "unpacked" / "fit_script.py"))

    np.testing.assert_allclose(ns["popt"], np.asarray(result.popt), rtol=1e-6)


def test_c03_file_model_keeps_its_file_path(app_state, qtbot, tmp_path, monkeypatch):
    from nlsq.gui_qt.adapters.model_adapter import get_model
    from nlsq.gui_qt.pages.export import ExportPage

    monkeypatch.chdir(tmp_path)  # model files must sit under the working directory
    model_file = tmp_path / "line.py"
    model_file.write_text(
        'NAME = __file__.rsplit(".", 1)[1]\n'
        "def line(x, slope):\n    return slope * x * (NAME == 'py')\n"
    )
    x = np.linspace(1.0, 4.0, 8)
    app_state.set_data(x, 2 * x)
    config = {"path": str(model_file), "function": "line"}
    app_state.set_model("custom", config, get_model("custom", config))
    page = ExportPage(app_state)
    qtbot.addWidget(page)
    namespace: dict = {}

    exec(page.generate_python_code().split("# Fitting options")[0], namespace)

    np.testing.assert_array_equal(namespace["model"](x, 2.0), 2 * x)


# --- C04: YAML CSV / ASCII parsing options are honoured ----------------------


@pytest.mark.parametrize(
    ("name", "text", "options"),
    [
        (
            "run.csv",
            "Instrument report\nTime,Err,Response\n1,0.1,2\n2,0.2,4\n3,0.3,6\n",
            "csv: {skip_header: 1, header: true}\n"
            "  columns: {x: Time, y: Response, sigma: Err}",
        ),
        (
            "run.dat",
            "Instrument report\nRun 12\n% units\n1;0.1;2\n2;0.2;4\n3;0.3;6\n",
            "ascii: {skip_header: 2, delimiter: ';', comment_char: '%'}\n"
            "  columns: {x: 0, y: 2, sigma: 1}",
        ),
    ],
    ids=["csv", "ascii"],
)
def test_c04_yaml_parsing_options(
    app_state, data_page, dialogs, tmp_path, name, text, options
):
    (tmp_path / name).write_text(text, encoding="utf-8")
    workflow = tmp_path / "run.yaml"
    workflow.write_text(f"data:\n  input_file: {name}\n  {options}\n")

    data_page.load_yaml_config(workflow)

    assert not dialogs
    data_page._on_apply()
    np.testing.assert_array_equal(app_state.state.xdata, [1, 2, 3])
    np.testing.assert_array_equal(app_state.state.ydata, [2, 4, 6])
    np.testing.assert_array_equal(app_state.state.sigma, [0.1, 0.2, 0.3])


def test_c04_yaml_csv_surface(app_state, data_page, dialogs, tmp_path):
    (tmp_path / "s.csv").write_text("report\nz,x,y\n5,1,2\n8,2,3\n11,3,5\n")
    workflow = tmp_path / "s.yaml"
    workflow.write_text(
        "data:\n  input_file: s.csv\n  csv: {skip_header: 1}\n"
        "  columns: {x: x, y: y, z: z}\n"
    )

    data_page.load_yaml_config(workflow)

    assert not dialogs
    np.testing.assert_array_equal(data_page._xdata, [[1, 2, 3], [2, 3, 5]])
    np.testing.assert_array_equal(data_page._ydata, [5, 8, 11])
    assert data_page._sigma is None


# --- round 2 -----------------------------------------------------------------


def test_r2c01_bundle_keeps_one_row_predictor_matrix(app_state, qtbot, tmp_path):
    from nlsq.gui_qt.pages.export import ExportPage

    grid = np.arange(1.0, 25.0)
    _fit_custom(
        app_state,
        "def model(x, a):\n    return a * x[0]\n",
        grid[None, :],
        2 * grid,
    )
    page = ExportPage(app_state)
    qtbot.addWidget(page)
    page.export_session_bundle(str(tmp_path / "session.zip"))
    with zipfile.ZipFile(tmp_path / "session.zip") as archive:
        archive.extractall(tmp_path / "unpacked")

    ns = runpy.run_path(str(tmp_path / "unpacked" / "fit_script.py"))

    assert ns["xdata"].shape == (1, 24)
    np.testing.assert_allclose(ns["popt"], [2.0], rtol=1e-6)


def test_r2c02_unfitted_default_is_not_exported(app_state, qtbot, tmp_path):
    from nlsq.gui_qt.pages.export import ExportPage
    from nlsq.gui_qt.pages.results import ResultsPage

    x = np.arange(1.0, 7.0)
    result = _fit_custom(
        app_state,
        "def model(x, a, offset=5):\n    return a * x + offset\n",
        x,
        2 * x + 5,
        p0=[1.0],
    )
    assert len(result.popt) == 1
    page = ExportPage(app_state)
    qtbot.addWidget(page)
    results = ResultsPage(app_state)
    qtbot.addWidget(results)

    assert list(json.loads(page._generate_json())["parameters"]) == ["a"]
    page.export_csv(str(tmp_path / "p.csv"), include_data=False)
    rows = (tmp_path / "p.csv").read_text().splitlines()
    assert [row.split(",")[0] for row in rows] == ["parameter", "a"]
    assert "param_names = ['a']" in page.generate_python_code()
    results.update_results(result)
    assert results._get_param_names() == ["a"]


def test_r2c03_yaml_without_format_ignores_previous_import(
    data_page, dialogs, tmp_path
):
    (tmp_path / "run.csv").write_text("x,y\n0,1\n1,3\n2,5\n")
    np.savez(tmp_path / "run.npz", x=np.arange(3.0), y=np.arange(3.0) ** 2)
    first = tmp_path / "first.yaml"
    first.write_text("data: {input_file: run.csv, format: csv}\n")
    second = tmp_path / "second.yaml"
    second.write_text("data: {input_file: run.npz}\n")

    data_page.load_yaml_config(first)
    assert data_page._format_combo.currentData() == "csv"
    data_page.load_yaml_config(second)

    assert not dialogs
    np.testing.assert_array_equal(data_page._ydata, [0, 1, 4])
    assert data_page._format_combo.currentData() == "auto"

    # a failed import leaves the selector (and the staged data) alone
    (tmp_path / "bad.yaml").write_text("data: {input_file: gone.csv, format: csv}\n")
    data_page.load_yaml_config(tmp_path / "bad.yaml")
    assert data_page._format_combo.currentData() == "auto"
    np.testing.assert_array_equal(data_page._ydata, [0, 1, 4])


def test_r3c01_jax_only_model_is_evaluated_on_numpy_predictors(tmp_path):
    """``x.at`` fitted, then Results, exports and figures lost the curve."""
    from nlsq.cli.visualization import FitVisualizer
    from nlsq.gui_qt.adapters.fit_adapter import evaluate_model

    def model(x, a):
        return x.at[:].multiply(a)

    x = np.linspace(1.0, 3.0, 8)
    np.testing.assert_allclose(evaluate_model(model, x, [2.0], 8), 2 * x)
    paths = FitVisualizer().generate(
        result={"popt": [2.0], "pcov": [[1e-4]]},
        data={"xdata": x, "ydata": 2 * x},
        model=model,
        config={"visualization": {"enabled": True, "output_dir": str(tmp_path)}},
    )
    assert paths
