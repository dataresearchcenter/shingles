import subprocess
import sys
import tomllib
from pathlib import Path

from shingles import __version__

ROOT = Path(__file__).parent.parent


def test_version_in_sync():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert pyproject["project"]["version"] == __version__


def test_import_loads_no_module():
    """Modules are imported as `shingles.<module>`, each with its own
    dependencies: the package itself must stay empty."""
    code = "import shingles, sys; print(*sorted(m for m in sys.modules if 'shingles' in m))"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.split() == ["shingles"]
