import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
SITE_PACKAGES = ROOT_DIR / ".venv" / "Lib" / "site-packages"

if SITE_PACKAGES.exists():
    sys.path.insert(0, str(SITE_PACKAGES))

try:
    import pytest
except ImportError as exc:
    raise ImportError(
        "pytest is not installed in the virtual environment. Install it with '.venv\\Scripts\\pip.exe install pytest'"
    ) from exc

if __name__ == "__main__":
    args = sys.argv[1:] or ["-q"]
    raise SystemExit(pytest.main(args))
