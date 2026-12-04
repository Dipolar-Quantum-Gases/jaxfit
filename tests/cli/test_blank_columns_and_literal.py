"""A blank ``data.columns`` and ``typing.Literal`` in custom model files are
rejected."""

import pytest

from nlsq.cli.data_loaders import DataLoader
from nlsq.cli.errors import DataLoadError, ModelError
from nlsq.cli.model_registry import ModelRegistry
from nlsq.cli.model_validation import AuditLogger, validate_model

_LITERAL = "typing.Literal is not allowed"


@pytest.mark.parametrize("file_format", ["csv", "ascii", "npz", "hdf5"])
@pytest.mark.parametrize("blank", [None, "", "   ", "\t"])
def test_blank_columns_is_rejected(tmp_path, blank, file_format):
    data = tmp_path / "d.csv"
    data.write_text("0,1\n1,3\n")
    with pytest.raises(DataLoadError, match=r"data\.columns is blank") as caught:
        DataLoader().load(data, {"format": file_format, "columns": blank})
    assert "delete the 'columns:' line" in str(caught.value.suggestion)


@pytest.mark.parametrize("config", [{}, {"columns": {"x": 0, "y": 1}}])
def test_absent_or_filled_columns_load(tmp_path, config):
    data = tmp_path / "d.csv"
    data.write_text("x,y\n0,1\n1,3\n")
    x, y, _ = DataLoader().load(data, {"format": "csv", **config})
    assert x.tolist() == [0.0, 1.0] and y.tolist() == [1.0, 3.0]


def _model(params: str, header: str = "") -> str:
    return f"{header}\ndef model(x, a, {params}):\n    return a * x\n"


@pytest.mark.parametrize(
    "source",
    [
        _model("k: Literal[1, 2] = 1", "from typing import Literal"),
        _model("k: Literal['a', 'b'] = 'a'", "from typing import Literal"),
        _model("k: Literal['two words'] = 'x'", "from typing import Literal"),
        _model("k: L[1] = 1", "from typing import Literal as L"),
        _model("k: typing.Literal[True] = True", "import typing"),
        _model("k: t.Literal[1] = 1", "import typing as t"),
        _model("k: Literal[1] = 1", "from typing_extensions import Literal"),
        _model("k: Literal[1] = 1", "from typing import *"),
        _model("k: 'Literal[1]' = 1"),
        _model("k: \"Literal['two words']\" = 'x'"),
        _model("k: 'typing.Literal[1]' = 1"),
        _model("b=1", "import typing\nMode = typing.Literal[1]"),
        _model("b=1", "from typing import Literal"),
        _model("b=1", "from some_module import Literal"),
        "from typing import Literal\ndef model(x, a) -> Literal[0]:\n    return a\n",
        "import typing\ntype Mode = typing.Literal[1]\ndef model(x, a):\n    return a\n",
        # the import sits below the function that uses it
        "def model(x, a):\n    k: t.Literal[1] = 1\n    return a\nimport typing as t\n",
        "def model(x, a):\n    k: Literal[1] = 1\n    return a\nfrom typing import *\n",
        # postponed annotations load although `Literal` is never imported
        "from __future__ import annotations\n" + _model("k: Literal['a', 'b'] = 'a'"),
        "from __future__ import annotations\n" + _model("k: Literal[1, 2] = 1"),
        # lazily evaluated types
        _model("b=1", "type Mode = 'Literal[1]'"),
        _model("b=1", "type Mode = Literal[1]"),
        _model("b=1", "from typing import TypeAlias\nMode: TypeAlias = 'Literal[1]'"),
        "import typing\ndef model[T: 'typing.Literal[1]'](x, a):\n    return a\n",
        # the module handed to another name
        _model("k: t.Literal[1] = 1", "import typing\nt = typing"),
        _model("k: u.Literal[1] = 1", "import typing\nt = typing\nu = t"),
        _model(
            "k: ext.Literal[1] = 1", "import typing_extensions\next = typing_extensions"
        ),
        # an alias imported below the function that uses it
        "def model(x, a, k: \"L['two words']\" = 'x'):\n    return a\n"
        "from typing import Literal as L\n",
        _model("k: L['two words'] = 'x'", "from some_module import Literal as L"),
        # call and renamed spellings of lazy types
        _model(
            "b=1", "import typing\nT = typing.TypeVar('T', bound='typing.Literal[1]')"
        ),
        _model(
            "b=1", "from typing import TypeVar\nT = TypeVar('T', 'int', 'Literal[1]')"
        ),
        _model(
            "b=1", "from typing import TypeVar as TV\nT = TV('T', bound='Literal[1]')"
        ),
        _model(
            "b=1", "import typing\nM = typing.TypeAliasType('M', 'typing.Literal[1]')"
        ),
        _model(
            "b=1",
            "from typing import TypeAlias as Alias\nM: Alias = 'typing.Literal[1]'",
        ),
        _model("b=1", "import typing\nM: 'typing.TypeAlias' = 'typing.Literal[1]'"),
        # the annotated type itself is still checked
        _model("k: Annotated[\"Literal[1]\", 'x'] = 1", "from typing import Annotated"),
    ],
)
@pytest.mark.parametrize("strict", [False, True])
def test_typing_literal_is_rejected(tmp_path, source, strict):
    path = tmp_path / "m.py"
    path.write_text(source)
    result = validate_model(path, strict=strict)
    assert not result.is_valid
    assert any(_LITERAL in v for v in result.violations), result.violations
    assert not any("string annotation" in v for v in result.violations)


@pytest.mark.parametrize(
    "source",
    [
        _model("b: Optional[int] = None", "from typing import Optional"),
        _model("b: LiteralString = 'a'", "from typing import LiteralString"),
        _model("b: Literal = None", "class Literal:\n    pass"),
        _model("b=1", "Literal = 3.0"),
        _model("b: 'Literal' = None", "class Literal:\n    pass"),
        _model("b: 'list[Literal]' = None", "class Literal:\n    pass"),
        _model("b=1", "type Mode = 'int | str'"),
        # `Annotated` metadata is a label, not a type
        _model("b: Annotated[float, 'Literal'] = 1.0", "from typing import Annotated"),
        _model("b: A[float, 'Literal'] = 1.0", "from typing import Annotated as A"),
        _model("b=1", "from typing import TypeVar\nT = TypeVar('T', bound='int')"),
        _model("b=1", "from typing import TypeVar\nT = TypeVar('Literal', int, str)"),
        'def model(x, a):\n    "Literal values"\n    return a * x\n',
    ],
)
@pytest.mark.parametrize("strict", [False, True])
def test_lookalikes_are_still_accepted(tmp_path, source, strict):
    path = tmp_path / "m.py"
    path.write_text(source)
    assert validate_model(path, strict=strict).violations == []


def test_dangerous_string_annotation_is_still_rejected(tmp_path):
    path = tmp_path / "m.py"
    path.write_text(_model("b: '__import__(1)' = 1"))
    violations = validate_model(path).violations
    assert any("string annotation" in v for v in violations)


@pytest.mark.parametrize(
    "setup",
    [
        "def get():\n    return typing\nMode = get().Literal[0]\n",
        "class C:\n    t = typing\nMode = C.t.Literal[0]\n",
        "for T in (typing,):\n    pass\nMode = T.Literal[0]\n",
        "(T,) = (typing,)\nMode = T.Literal[0]\n",
        "T = [typing]\nMode = T[0].Literal[0]\n",
        "D = {'t': typing}\nMode = D['t'].Literal[0]\n",
        "Mode = (lambda t=typing: t.Literal[0])()\n",
        "def get(t=typing):\n    return t.Literal[0]\nMode = get()\n",
        "import contextlib\nwith contextlib.nullcontext(typing) as T:\n    pass\n"
        "Mode = T.Literal[0]\n",
        # the module handed on is enough: what happens to it cannot be followed
        "T = typing\nMode = int\n",
        "import typing_extensions\nT = [typing_extensions]\nMode = int\n",
        # `Literal` borrowed from a module that imports it
        "import packaging.version\nMode = packaging.version.Literal[0]\n",
        "import packaging.version as pv\nMode = pv.Literal[0]\n",
        "from packaging import version\nMode = version.Literal[0]\n",
        # the typing module re-exported by another module
        "import typing_extensions as ext\nT = ext.typing\nMode = T.Literal[0]\n",
        "import typing_extensions as ext\nT = [ext.typing]\nMode = int\n",
        "from typing_extensions import typing as T\nU = T\nMode = int\n",
        "import packaging.version\ndef get():\n"
        "    import packaging.version as pv\n    return pv.Literal\nMode = int\n",
        "def get():\n    t = None\n    def inner():\n        nonlocal t\n"
        "        import typing as t\n    inner()\n    return t\nMode = int\n",
        # ... also through a function that does not bind the name itself
        "def get():\n    t = None\n    def mid():\n        def inner():\n"
        "            nonlocal t\n            import typing as t\n        inner()\n"
        "    mid()\n    return t\nMode = int\n",
        # a local import or a global declaration is still the module
        "def get():\n    import typing as t\n    return t\nMode = int\n",
        "def get(typing):\n    def inner():\n        global typing\n"
        "        return typing\n    return inner()\nMode = int\n",
    ],
)
@pytest.mark.parametrize("trusted", [False, True])
def test_indirect_literal_is_rejected_before_the_model_runs(tmp_path, setup, trusted):
    marker = tmp_path / "ran"
    path = tmp_path / "m.py"
    path.write_text(
        f"import typing\nopen({str(marker)!r}, 'w').close()\n{setup}"
        "def model(x, a, mode: Mode = 0):\n    return a * x\n"
    )
    result = validate_model(path, trusted=trusted)
    assert any(_LITERAL in v for v in result.violations), result.violations
    with pytest.raises(ModelError, match=_LITERAL) as caught:
        _load(tmp_path, path, trusted)
    assert "trusted" not in str(caught.value.suggestion)
    assert not marker.exists()


def _load(root, path, trusted):
    registry = ModelRegistry()
    registry.allowed_model_dirs.append(root)
    config = {
        "type": "custom",
        "path": str(path),
        "function": "model",
        "trusted": trusted,
    }
    return registry.get_model(str(path), config)


@pytest.mark.parametrize(
    ("source", "status"),
    [
        ("from typing import Literal\n", "BLOCKED (trusted)"),
        ("import os\n", "ALLOWED (trusted)"),
    ],
)
def test_audit_log_records_what_happened_to_a_trusted_file(tmp_path, source, status):
    path = tmp_path / "m.py"
    path.write_text(source)
    audit = AuditLogger(tmp_path / "audit.log")
    audit.log_load_attempt(path, validate_model(path, trusted=True), user="u")
    assert status in (tmp_path / "audit.log").read_text()


def test_trusted_files_keep_their_other_waivers(tmp_path):
    path = tmp_path / "m.py"
    path.write_text("import os\ndef model(x, a):\n    return a * x + 0 * len(os.sep)\n")
    assert not validate_model(path).is_valid
    assert _load(tmp_path, path, True)(2.0, 3.0) == 6.0


@pytest.mark.parametrize(
    "setup",
    [
        "import typing\nNames = typing.List[str]\n",
        "import typing as t\ndef _f(v: t.Optional[int] = None):\n    return v\n",
        "from typing import Optional\nMaybe = Optional[int]\n",
        "class Box:\n    Literal = 1\nvalue = Box.Literal\n",
        "import ast\nkind = ast.Constant\n",
        # a local variable that happens to share the import's name
        "import typing as t\nScalar = t.SupportsFloat\n"
        "def _f(x):\n    t = x - 1\n    return t * 2\n",
        "import typing as t\ndef _f(x):\n    for t in x:\n        yield t + 1\n",
        # another function importing the same name changes nothing here
        "import typing as t\ndef _pi():\n    import math as t\n    return t.pi\n"
        "def _f(x):\n    t = x - 1\n    return t * 2\n",
        "import typing as t\ndef _other():\n    import typing as t\n"
        "    return t.Any\ndef _f(x):\n    t = x - 1\n    return t * 2\n",
        "import typing as t\ndef _f():\n    import math as t\n    return t\n",
        # `nonlocal` binds the nearest enclosing function's name only
        "import typing as t\ndef _f(t):\n    def mid():\n        t = None\n"
        "        def init():\n            nonlocal t\n"
        "            import typing as t\n        init()\n"
        "        return t.SupportsFloat\n    return t * 2\n",
        # a nested function's own import does not bind the outer name
        "import typing as t\ndef _f(t):\n    def inner():\n"
        "        import typing as t\n        return t.SupportsFloat\n"
        "    return t * 2\n",
        "import numpy as np\nnpt = np.typing\n",
        "from numpy import typing as npt\nkinds = [npt]\n",
    ],
)
@pytest.mark.parametrize("trusted", [False, True])
def test_ordinary_typing_use_still_loads(tmp_path, setup, trusted):
    path = tmp_path / "m.py"
    path.write_text(setup + "def model(x, a):\n    return a * x\n")
    assert not any(_LITERAL in v for v in validate_model(path).violations)
    assert _load(tmp_path, path, trusted)(2.0, 3.0) == 6.0
