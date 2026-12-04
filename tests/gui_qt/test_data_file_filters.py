"""The data file dialog offers exactly the formats the loader can read."""

import re

import pytest

pytest.importorskip("PySide6")

from nlsq.cli.data_loaders import EXTENSION_FORMAT_MAP
from nlsq.gui_qt.pages.data_loading import FILE_FILTERS


def test_every_filter_extension_is_loadable():
    for group in FILE_FILTERS.split(";;"):
        offered = set(re.findall(r"\*(\.\w+)", group))
        assert offered <= set(EXTENSION_FORMAT_MAP), group


def test_all_supported_group_lists_every_loadable_extension():
    first = FILE_FILTERS.split(";;")[0]
    assert set(re.findall(r"\*(\.\w+)", first)) == set(EXTENSION_FORMAT_MAP)
