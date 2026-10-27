# Tests rag.main.chunk_text (word-window chunking with overlap).
# Pure function on strings: no ChromaDB, no embedding model, no network.
# Run only this file: just test -k test_rag   (no Docker: just test-local -k test_rag)
"""Unit tests for the rag container (run inside it: `just test`)."""
import pytest

from rag.main import chunk_text


def words(n):
    return " ".join(f"w{i}" for i in range(n))


# (number of words, window, overlap) -> number of chunks and the first word of each chunk.
# The pipeline setting is window 200 / overlap 40 (configs/pipeline.yaml -> rag), so the chunk start advances by 160.
@pytest.mark.parametrize("n_words, window, overlap, starts", [
    (250, 120, 30, ["w0", "w90", "w180"]),     # step 90
    (200, 200, 40, ["w0"]),                     # exactly one window -> one chunk, unchanged
    (201, 200, 40, ["w0", "w160"]),             # one word too many -> a second, overlapping chunk
    (500, 200, 40, ["w0", "w160", "w320"]),     # pipeline setting on a long text
    (10, 4, 0, ["w0", "w4", "w8"]),             # no overlap
], ids=["small_window", "exact_fit", "one_over", "pipeline_setting", "no_overlap"])
def test_chunk_starts(n_words, window, overlap, starts):
    chunks = chunk_text(words(n_words), window, overlap)
    assert [c.split()[0] for c in chunks] == starts


# Properties that hold for every setting: no chunk is longer than the window, consecutive chunks share exactly
# `overlap` words, and together the chunks cover every word (nothing is lost at the end).
@pytest.mark.parametrize("n_words, window, overlap", [(250, 120, 30), (500, 200, 40), (1000, 200, 40), (37, 10, 3)])
def test_chunk_invariants(n_words, window, overlap):
    chunks = [c.split() for c in chunk_text(words(n_words), window, overlap)]
    assert all(len(c) <= window for c in chunks)
    for prev, nxt in zip(chunks, chunks[1:]):
        assert prev[-overlap:] == nxt[:overlap]
    assert set().union(*chunks) == set(words(n_words).split())


# Short text (fewer words than the window) is returned as is, as one chunk.
@pytest.mark.parametrize("text", ["short post", "one", "  spaced   out  text "])
def test_short_text_is_one_chunk(text):
    assert chunk_text(text, 120, 30) == [text]
