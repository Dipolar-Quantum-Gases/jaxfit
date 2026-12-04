"""Guard the issue-code list that docs/conf.py writes under RECOMMENDATIONS."""

import ast
from pathlib import Path

from nlsq.diagnostics import RECOMMENDATIONS

CONF = Path(__file__).resolve().parents[2] / "docs" / "conf.py"
NAME = "nlsq.diagnostics.RECOMMENDATIONS"


def _load_hook():
    """Pull the docstring hook out of conf.py without running Sphinx setup."""
    tree = ast.parse(CONF.read_text(encoding="utf-8"))
    hooks = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_list_recommendations"
    ]
    assert hooks, "_list_recommendations is missing from conf.py"
    namespace: dict = {}
    exec(compile(ast.Module(hooks, []), "conf.py", "exec"), namespace)
    return namespace["_list_recommendations"]


def test_every_code_and_its_advice_is_listed():
    lines = ["Mapping of issue codes to recommendation text."]
    _load_hook()(None, "data", NAME, RECOMMENDATIONS, None, lines)
    # One bullet per code, so a PDF page break cannot separate a code from its text.
    bullets = [f"* ``{code}``: {text}" for code, text in RECOMMENDATIONS.items()]
    assert lines[1:] == ["", *bullets, ""]


def test_other_objects_are_left_alone():
    lines = ["Summary."]
    _load_hook()(None, "data", "nlsq.other.TABLE", {"A": "b"}, None, lines)
    assert lines == ["Summary."]
