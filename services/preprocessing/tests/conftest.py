"""Make `import preprocessing.main` work both inside the container (package installed in /opt/venv)
and when running from a checkout (`uv run --with pytest pytest tests`)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
