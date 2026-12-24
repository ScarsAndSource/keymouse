import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # tests never open a window

import pytest

from keymouse import config


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """Nothing in the tests may read or write the real ~/.keymouse."""
    monkeypatch.setattr(config, "HOME", tmp_path / "home")
    return tmp_path / "home"


@pytest.fixture
def cfg(tmp_path):
    return config.load(tmp_path / "no-user-file.toml")
