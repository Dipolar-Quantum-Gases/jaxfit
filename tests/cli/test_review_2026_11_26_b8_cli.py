"""Regression tests for the 2026-11-26 codebase review, batch B8 (``nlsq/cli``)."""

from __future__ import annotations

import json
import logging
import shlex
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress

import h5py
import matplotlib
import numpy as np
import pytest

from nlsq.cli.data_loaders import DataLoader
from nlsq.cli.errors import DataLoadError, JsonFormatter
from nlsq.cli.model_validation import AuditLogger, ModelValidationResult
from nlsq.cli.result_exporter import ResultExporter
from nlsq.cli.workflow_runner import WorkflowRunner

matplotlib.use("Agg")


@pytest.mark.parametrize("delimiter", [",", "::"])
@pytest.mark.parametrize("markers", [["-9999"], "-9999", ["", "NA", -9999]])
def test_csv_numeric_missing_marker_applies_to_every_column(
    tmp_path, delimiter, markers
):
    path = tmp_path / "d.csv"
    rows = [("x", "y"), ("0", "1"), ("1", "-9999"), ("2", "5")]
    path.write_text("".join(delimiter.join(r) + "\n" for r in rows))
    config = {
        "format": "csv",
        "columns": {"x": "x", "y": "y"},
        "csv": {"delimiter": delimiter, "missing_values": markers},
        "validation": {"require_finite": False},
    }
    x, y, _ = DataLoader().load(path, config)
    np.testing.assert_array_equal(x, [0.0, 1.0, 2.0])
    np.testing.assert_array_equal(y, [1.0, np.nan, 5.0])


def test_statistics_ignore_zero_weight_rows():
    sigma = np.array([1.0, 1.0, 1.0, np.inf])
    y = np.array([1.0, 3.0, 5.0, 100.0])
    raw = np.array([0.1, -0.2, 0.1, -90.0])  # model - y
    result = {"fun": np.append(raw[:3], -0.0), "sigma": sigma, "ydata": y}
    stats = ResultExporter()._calculate_statistics(result)
    ss_res = np.sum(raw[:3] ** 2)
    assert stats["rmse"] == pytest.approx(np.sqrt(ss_res / 3))
    assert stats["r_squared"] == pytest.approx(1 - ss_res / 8.0)


def _hdf5_config():
    return {"format": "hdf5", "hdf5": {"x_path": "x", "y_path": "y", "sigma_path": "s"}}


def test_small_hdf5_dataset_with_user_fill_value_loads(tmp_path):
    path = tmp_path / "d.h5"
    with h5py.File(path, "w") as f:
        f["x"] = np.arange(5.0)
        f["y"] = np.arange(5.0)
        f.create_dataset("s", shape=(5,), dtype="f8", fillvalue=0.5)
    _, _, sigma = DataLoader().load(path, _hdf5_config())
    np.testing.assert_array_equal(sigma, np.full(5, 0.5))


def test_unwritten_hdf5_dataset_without_fill_value_is_still_rejected(tmp_path):
    path = tmp_path / "d.h5"
    with h5py.File(path, "w") as f:
        f["x"] = np.arange(5.0)
        f["y"] = np.arange(5.0)
        f.create_dataset("s", shape=(5,), dtype="f8")
    with pytest.raises(Exception, match="no stored data"):
        DataLoader().load(path, _hdf5_config())


def test_long_result_file_name_is_written(tmp_path):
    path = tmp_path / ("r" * 240 + ".json")
    ResultExporter().export({"popt": [1.0]}, {"export": {"results_file": str(path)}})
    assert json.loads(path.read_text())["popt"] == [1.0]
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


@pytest.mark.parametrize(
    "section", [{"npz": {"z_key": "h"}}, {"hdf5": {"z_path": "h"}}]
)
def test_inactive_format_section_does_not_make_csv_2d(tmp_path, section):
    path = tmp_path / "d.csv"
    path.write_text("x,y\n0,1\n1,3\n")
    x, y, _ = DataLoader().load(
        path, {"format": "csv", "columns": {"x": "x", "y": "y"}, **section}
    )
    np.testing.assert_array_equal(x, [0.0, 1.0])
    np.testing.assert_array_equal(y, [1.0, 3.0])


def test_audit_loggers_write_to_their_own_files(tmp_path):
    ok = ModelValidationResult(tmp_path / "m.py", True, False, [])
    first = AuditLogger(tmp_path / "first.log")
    second = AuditLogger(tmp_path / "second.log")
    first.log_load_attempt(tmp_path / "m.py", ok, user="first")
    second.log_load_attempt(tmp_path / "m.py", ok, user="second")
    a = (tmp_path / "first.log").read_text()
    b = (tmp_path / "second.log").read_text()
    assert "User: first" in a and "User: second" not in a
    assert "User: second" in b and "User: first" not in b


def test_json_log_line_is_strict_json():
    record = logging.LogRecord("nlsq.cli", 30, __file__, 1, "m", None, None)
    record.context = {"uncertainty": float("nan"), "v": [np.float64("inf"), 1.0]}

    def reject(token):
        raise AssertionError(f"non-strict JSON token {token}")

    out = json.loads(JsonFormatter().format(record), parse_constant=reject)
    assert out["context"] == {"uncertainty": None, "v": [None, 1.0]}


def test_next_step_command_quotes_file_names(tmp_path, monkeypatch, capsys):
    from nlsq.cli.commands.config import run_config

    monkeypatch.chdir(tmp_path)
    run_config(workflow=True, output="two words.yaml")
    line = next(s for s in capsys.readouterr().out.splitlines() if "nlsq fit" in s)
    assert shlex.split(line.split("Run: ")[1]) == ["nlsq", "fit", "two words.yaml"]


@pytest.mark.parametrize(
    ("style", "main_plot", "visible"),
    [
        ("nature", {}, False),
        ("publication", {}, True),
        ("nature", {"show_grid": True}, True),
    ],
)
def test_grid_default_follows_style_preset(style, main_plot, visible):
    import matplotlib.pyplot as plt

    from nlsq.cli.visualization import FitVisualizer

    fig, ax = plt.subplots()
    x = np.arange(4.0)
    FitVisualizer()._plot_main(
        ax,
        x,
        x,
        None,
        np.array([1.0]),
        None,
        lambda x, a: a * x,
        {"style": style, "main_plot": main_plot},
        {},
        {},
    )
    lines = ax.xaxis.get_gridlines()
    assert any(line.get_visible() for line in lines) is visible
    if visible:
        assert next(line for line in lines if line.get_visible()).get_alpha() > 0
    plt.close(fig)


def test_audit_logger_holds_no_file_open_between_records(tmp_path):
    ok = ModelValidationResult(tmp_path / "m.py", True, False, [])
    runs = [AuditLogger(tmp_path / f"run-{i}.log") for i in range(24)]
    for i, audit in enumerate(runs):
        audit.log_load_attempt(tmp_path / "m.py", ok, user=f"u{i}")
    handlers = [h for audit in runs for h in audit._logger.handlers]
    assert len(handlers) == 24
    assert [h.stream for h in handlers] == [None] * 24
    assert all(
        f"User: u{i}" in (tmp_path / f"run-{i}.log").read_text() for i in range(24)
    )

    # two concurrent users of one path, across rotations: every record survives
    pair = [AuditLogger(tmp_path / "shared.log", max_size_bytes=1000) for _ in "ab"]
    with ThreadPoolExecutor(4) as pool:
        list(
            pool.map(
                lambda i: pair[i % 2].log_load_attempt(
                    tmp_path / "m.py", ok, user=f"s{i:02d}"
                ),
                range(40),
            )
        )
    files = list(tmp_path.glob("shared.log*"))
    text = "".join(f.read_text() for f in files)
    assert len(files) > 1
    assert len(text.splitlines()) == 40
    assert all(f"User: s{i:02d} " in text for i in range(40))
    assert pair[0]._logger.handlers[0].stream is None


def test_audit_record_is_reported_when_the_file_cannot_be_reopened(
    tmp_path, monkeypatch
):
    from nlsq.cli import model_validation

    reported = []
    monkeypatch.setattr(logging, "raiseExceptions", False)
    monkeypatch.setattr(
        model_validation.logger, "error", lambda msg, *a: reported.append(msg % a)
    )
    run = tmp_path / "run"
    audit = AuditLogger(run / "audit.log")
    shutil.rmtree(run)
    ok = ModelValidationResult(tmp_path / "m.py", True, False, [])
    audit.log_load_attempt(tmp_path / "m.py", ok, user="kept")
    assert len(reported) == 1
    assert "audit record not written" in reported[0] and "User: kept" in reported[0]


def test_json_log_line_accepts_nonfinite_tuples():
    record = logging.LogRecord("nlsq.cli", 30, __file__, 1, "m", None, None)
    record.context = {"parameter_bounds": (-np.inf, np.inf)}
    out = json.loads(JsonFormatter().format(record))
    assert out["context"] == {"parameter_bounds": [None, None]}


def test_min_points_ignores_zero_weight_rows(tmp_path):
    path = tmp_path / "d.csv"
    path.write_text("x,y,sigma\n0,1,1\n1,4,1\n2,5,1\n3,80,inf\n4,90,inf\n")
    config = {
        "format": "csv",
        "columns": {"x": "x", "y": "y", "sigma": "sigma"},
        "validation": {"min_points": 4, "require_finite": False},
    }
    with pytest.raises(DataLoadError, match=r"got 3, minimum required is 4.*sigma=inf"):
        DataLoader().load(path, config)
    config["validation"]["min_points"] = 3
    assert len(DataLoader().load(path, config)[1]) == 5
    # with the default finite check, the non-finite error is still the one reported
    config["validation"] = {"min_points": 4}
    with pytest.raises(DataLoadError, match="non-finite"):
        DataLoader().load(path, config)


def test_disabled_grid_overrides_surrounding_style():
    import matplotlib.pyplot as plt

    from nlsq.cli.visualization import FitVisualizer

    x = np.arange(4.0)
    with plt.style.context("ggplot"):
        fig, ax = plt.subplots()
        FitVisualizer()._plot_main(
            ax,
            x,
            x,
            None,
            np.array([1.0]),
            None,
            lambda x, a: a * x,
            {"style": "nature", "main_plot": {"show_grid": False}},
            {},
            {},
        )
        fig.canvas.draw()
        lines = [*ax.xaxis.get_gridlines(), *ax.yaxis.get_gridlines()]
        assert not any(line.get_visible() for line in lines)
        plt.close(fig)


def test_next_step_command_handles_leading_dash(tmp_path, monkeypatch, capsys):
    from nlsq.cli.commands.config import run_config
    from nlsq.cli.main import create_parser

    monkeypatch.chdir(tmp_path)
    run_config(workflow=True, output="-trial.yaml")
    line = next(s for s in capsys.readouterr().out.splitlines() if "nlsq fit" in s)
    argv = shlex.split(line.split("Run: ")[1])[1:]
    assert create_parser().parse_args(argv).workflow == "-trial.yaml"


def test_inactive_text_columns_do_not_block_npz(tmp_path):
    columns = {"columns": {"z": -1}}
    npz = tmp_path / "d.npz"
    np.savez(npz, x=np.arange(3.0), y=np.arange(3.0))
    np.testing.assert_array_equal(
        DataLoader().load(npz, dict(columns))[1], [0.0, 1.0, 2.0]
    )
    csv = tmp_path / "d.csv"
    csv.write_text("x,y\n0,1\n1,3\n")
    with pytest.raises(DataLoadError, match="non-negative column index"):
        DataLoader().load(csv, dict(columns))


@pytest.mark.parametrize("length_tied", [False, True])
def test_length_one_model_output_is_plotted_as_a_constant(length_tied):
    import jax.numpy as jnp
    import matplotlib.pyplot as plt

    from nlsq.cli.visualization import FitVisualizer

    def model(x, c):
        if length_tied and len(x) != 6:
            raise ValueError("fixed length")
        return jnp.atleast_1d(c)

    x = np.arange(6.0)
    fig, ax = plt.subplots()
    FitVisualizer()._plot_main(
        ax,
        x,
        np.ones(6),
        None,
        np.array([1.5]),
        np.array([[0.01]]),
        model,
        {"main_plot": {"confidence_band": {"enabled": True}}},
        {},
        {},
    )
    fit = next(line for line in ax.lines if line.get_label() == "Fit")
    assert len(fit.get_ydata()) == (6 if length_tied else 500)
    np.testing.assert_array_equal(fit.get_ydata(), 1.5)
    assert any("CI" in c.get_label() for c in ax.collections)
    plt.close(fig)


def test_wrong_length_model_output_is_still_rejected():
    import matplotlib.pyplot as plt

    from nlsq.cli.visualization import FitVisualizer

    x = np.arange(6.0)
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match=r"returned shape \(2,\)"):
        FitVisualizer()._plot_main(
            ax,
            x,
            x,
            None,
            np.array([1.0]),
            None,
            lambda x, a: np.full(2, a),
            {},
            {},
            {},
        )
    plt.close(fig)


def _zero_weight_workflow(path, columns, model):
    return {
        "data": {"input_file": str(path), "columns": columns},
        "model": model,
        "fitting": {"p0": "auto", "check_finite": False},
        "validation": {"require_finite": False},
    }


def test_auto_p0_ignores_zero_weight_rows(tmp_path):
    x = np.linspace(-4.0, 4.0, 61)
    y = 2.0 * np.exp(-0.5 * ((x - 0.3) / 0.6) ** 2)
    rows = np.vstack([np.column_stack([x, y, np.ones_like(x)]), [40.0, 1e6, np.inf]])
    path = tmp_path / "d.csv"
    np.savetxt(path, rows, delimiter=",", header="x,y,sigma", comments="")
    runner = WorkflowRunner()
    result = runner.run(
        _zero_weight_workflow(
            path, {"sigma": "sigma"}, {"type": "builtin", "name": "gaussian"}
        )
    )
    np.testing.assert_allclose(result["popt"], [2.0, 0.3, 0.6], rtol=1e-6)
    assert len(runner.last_data[0]) == 62  # the fit and export keep every row


def test_auto_p0_ignores_zero_weight_surface_rows(tmp_path, monkeypatch):
    path = tmp_path / "d.csv"
    path.write_text("x,y,z,sigma\n0,1,3,1\n1,0,2,1\n1,1,5,1\n2,1,7,1\n9,9,900,inf\n")
    seen = []

    def plane(xy, a, b):
        return a * xy[0] + b * xy[1]

    def estimate_p0(xy, z):
        seen.append((np.shape(xy), np.shape(z)))
        return [1.0, 1.0]

    plane.estimate_p0 = estimate_p0
    runner = WorkflowRunner()
    monkeypatch.setattr(runner, "_resolve_model", lambda config: plane)
    columns = {"x": "x", "y": "y", "z": "z", "sigma": "sigma"}
    result = runner.run(_zero_weight_workflow(path, columns, {}))
    assert seen == [((2, 4), (4,))]
    np.testing.assert_allclose(result["popt"], [2.0, 3.0])
    assert runner.last_data[0].shape == (2, 5)


def test_concurrent_audit_loggers_share_one_handler(tmp_path, monkeypatch):
    from nlsq.cli import model_validation

    original = model_validation._ReleasingFileHandler
    both_building = threading.Barrier(2, timeout=0.5)

    def slow_handler(*args, **kwargs):
        # both threads arrive only if nothing serialises the check-and-add
        with suppress(threading.BrokenBarrierError):
            both_building.wait()
        return original(*args, **kwargs)

    monkeypatch.setattr(model_validation, "_ReleasingFileHandler", slow_handler)
    path = tmp_path / "audit.log"
    with ThreadPoolExecutor(2) as pool:
        first, _second = pool.map(AuditLogger, [path, path])
    ok = ModelValidationResult(tmp_path / "m.py", True, False, [])
    first.log_load_attempt(tmp_path / "m.py", ok, user="once")
    assert len(first._logger.handlers) == 1
    assert len(path.read_text().splitlines()) == 1


def _line_workflow(tmp_path, extra):
    x = np.linspace(0.0, 5.0, 20)
    np.savetxt(tmp_path / "d.csv", np.c_[x, 2 * x + 3], delimiter=",")
    path = tmp_path / "w.yaml"
    path.write_text(
        f"data: {{input_file: '{tmp_path / 'd.csv'}', columns: {{x: 0, y: 1}}}}\n"
        "model: {type: builtin, name: linear}\n" + extra
    )
    return path


@pytest.mark.parametrize(
    "export",
    ["", "export: {stdout: true, skip_file_on_stdout: true}\n"],
    ids=["flag", "yaml"],
)
def test_explicit_output_is_written_together_with_stdout(tmp_path, capsys, export):
    from nlsq.cli.commands.fit import run_fit

    out = tmp_path / "out.json"
    run_fit(
        str(_line_workflow(tmp_path, export)),
        output_override=str(out),
        stdout=not export,
    )
    assert json.loads(out.read_text())["popt"] == pytest.approx([2.0, 3.0])
    assert '"popt"' in capsys.readouterr().out


@pytest.mark.parametrize("enabled", ["true", "false"])
def test_bare_visualization_keys_use_the_defaults(tmp_path, enabled):
    from nlsq.cli.commands.fit import run_fit

    run_fit(
        str(
            _line_workflow(
                tmp_path,
                f"export: {{results_file: '{tmp_path / 'r.json'}'}}\n"
                f"visualization:\n  enabled: {enabled}\n"
                f"  output_dir: '{tmp_path / 'fig'}'\n  formats:\n"
                "  font:\n    family:\n    size:\n    math_fontset:\n",
            )
        )
    )
    figures = {p.suffix for p in (tmp_path / "fig").glob("*")}
    assert figures == ({".pdf", ".png"} if enabled == "true" else set())


def test_verbosity_setter_updates_console_and_keeps_file_records(tmp_path):
    from nlsq.cli.errors import setup_logging

    log_file = tmp_path / "cli.log"
    cli_logger = setup_logging(log_file=str(log_file), console=True, verbosity=1)
    try:
        cli_logger.verbosity = 3
        assert cli_logger._console_handler.level == logging.DEBUG
        cli_logger.verbosity = 0
        cli_logger.warning("kept in the file")
        assert "kept in the file" in log_file.read_text()
    finally:
        for handler in list(cli_logger.logger.handlers):
            cli_logger.logger.removeHandler(handler)
            handler.close()
