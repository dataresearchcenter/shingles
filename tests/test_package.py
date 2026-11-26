import tomllib
from pathlib import Path

from shingles import __version__

ROOT = Path(__file__).parent.parent


def test_version_in_sync():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert pyproject["project"]["version"] == __version__
    assert (ROOT / "VERSION").read_text().strip() == __version__
