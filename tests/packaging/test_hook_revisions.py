"""Hold the pre-commit hook revisions that mirror a locked tool to uv.lock."""

import tomllib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
MIRRORED = {
    "https://github.com/astral-sh/ruff-pre-commit": "ruff",
    "https://github.com/pre-commit/mirrors-mypy": "mypy",
    "https://github.com/PyCQA/bandit": "bandit",
    "https://github.com/asottile/pyupgrade": "pyupgrade",
}


@pytest.mark.parametrize(("repo", "package"), MIRRORED.items())
def test_hook_revision_matches_lock(repo: str, package: str) -> None:
    config = yaml.safe_load(
        (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    )
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    revs = [r["rev"].removeprefix("v") for r in config["repos"] if r["repo"] == repo]
    locked = [p["version"] for p in lock["package"] if p["name"] == package]
    assert revs == locked, f"{package}: hook rev {revs}, uv.lock {locked}"
