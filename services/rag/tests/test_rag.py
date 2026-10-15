"""Unit tests for the rag container (run inside it: `make test`)."""
from rag.main import chunk_text


def test_chunking_overlap():
    words = " ".join(f"w{i}" for i in range(250))
    chunks = chunk_text(words, 120, 30)
    assert len(chunks) == 3 and chunks[1].split()[0] == "w90"
    assert chunk_text("short post", 120, 30) == ["short post"]
