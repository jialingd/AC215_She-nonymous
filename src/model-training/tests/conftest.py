"""Make `import topic_model.main` work from a checkout (`uv run --with pytest pytest tests`)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
