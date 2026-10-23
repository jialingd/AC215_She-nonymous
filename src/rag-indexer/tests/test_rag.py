# Tests rag.main.chunk_text (word-window chunking with overlap).
# Pure function on strings: no ChromaDB, no embedding model, no network.
# Run only this file: just test -k test_rag   (no Docker: just test-local -k test_rag)
"""Unit tests for the rag container (run inside it: `just test`)."""
from rag.main import chunk_text


# 250 words with window 120 / overlap 30 give 3 chunks, the second starting at word 90; short text stays one chunk.
def test_chunking_overlap():
    words = " ".join(f"w{i}" for i in range(250))
    chunks = chunk_text(words, 120, 30)
    assert len(chunks) == 3 and chunks[1].split()[0] == "w90"
    assert chunk_text("short post", 120, 30) == ["short post"]
