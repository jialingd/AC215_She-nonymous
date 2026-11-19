"""Write the tiny test snapshot to a folder, so a real api process can serve it to the frontend E2E tests.

It is the same snapshot the api's unit / system tests use (write_snapshot in tests/conftest.py): 3 topics, 4 days
of topic_daily, 5 posts and an empty knowledge base, so /explain returns the template answer and /search an empty
list without ChromaDB, the bucket or Gemini.

    cd src/api-service && uv run --locked --with pytest python tests/e2e_fixture.py /tmp/rp-e2e-data

Used by scripts/e2e.sh (`just e2e` and the e2e job in .github/workflows/ci.yml).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conftest import write_snapshot  # noqa: E402

if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/rp-e2e-data")
    root.mkdir(parents=True, exist_ok=True)
    print(f"test snapshot written to {write_snapshot(root)}")
