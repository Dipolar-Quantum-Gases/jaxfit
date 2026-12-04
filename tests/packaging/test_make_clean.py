"""`make clean` removes build output without touching git data or protected folders."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
# Branch names that match a pattern one of the clean targets deletes
BRANCHES = (
    "build/a",
    "_build/a",
    "dist/a",
    "figures/a",
    "checkpoints/a",
    "__pycache__/a",
    "x/build.log",
    "x.pyc",
)


@pytest.mark.skipif(
    sys.platform == "win32"
    or not all(shutil.which(tool) for tool in ("make", "bash", "git")),
    reason="the Makefile needs make, bash, git and a POSIX find",
)
def test_make_clean_keeps_branches_and_protected_files(tmp_path: Path) -> None:
    # GIT_* from a hook would point these commands at the real repository
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env |= {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}

    def run(*cmd: str) -> str:
        done = subprocess.run(
            cmd, cwd=tmp_path, env=env, capture_output=True, text=True, check=False
        )
        assert done.returncode == 0, f"{cmd}: {done.stderr}"
        return done.stdout

    run("git", "init", "-q")
    identity = ("-c", "user.name=test", "-c", "user.email=test@example.invalid")
    run("git", *identity, "commit", "-q", "--allow-empty", "-m", "base")
    for branch in BRANCHES:
        run("git", "branch", branch)
    refs_before = run("git", "for-each-ref")
    assert (tmp_path / ".git/refs/heads/build").is_dir()

    shutil.copy(ROOT / "Makefile", tmp_path)
    removed = [tmp_path / "build/junk", tmp_path / "build.log"]
    kept = [tmp_path / ".claude/build.log", tmp_path / "vendor/.git/build/junk"]
    for path in removed + kept:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")

    run("make", "clean")

    assert run("git", "for-each-ref") == refs_before
    assert [p for p in removed if p.exists()] == []
    assert [p for p in kept if not p.exists()] == []
