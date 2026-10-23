# Tests ingestion.main: the source registry, write_jsonl and collect_real (how one snapshot is assembled).
# No network: the real collectors are swapped for small fake source classes (monkeypatch / direct
# assignment of ing.SOURCES), and output files go to pytest's tmp_path.
# Run only this file: just test -k test_ingestion   (no Docker: just test-local -k test_ingestion)
"""Unit tests for the ingestion container (run inside it: `just test`). No network needed."""
import json

import pytest

from ingestion import main as ing
from ingestion.sources import SOURCES


# All three sources (hackernews, arxiv, huggingface) are registered and expose collect().
def test_registry_has_all_sources():
    assert set(SOURCES) == {"hackernews", "arxiv", "huggingface"}
    assert all(callable(m.collect) for m in SOURCES.values())


# Duplicate ids within a snapshot are written once; a source with no rows leaves no empty file.
def test_write_jsonl_drops_duplicate_ids_and_empty_files(tmp_path):
    p = tmp_path / "x.jsonl"
    assert ing.write_jsonl([{"id": "1"}, {"id": "1"}, {"id": "2"}], p) == 2
    assert [json.loads(l)["id"] for l in p.read_text().splitlines()] == ["1", "2"]
    empty = tmp_path / "empty.jsonl"
    assert ing.write_jsonl([], empty) == 0 and not empty.exists()


# In auto mode one broken or unfinished source does not stop the run (disabled ones are skipped); in api mode it raises.
def test_unimplemented_and_failing_sources_are_skipped(tmp_path, monkeypatch):
    class Ok:
        @staticmethod
        def collect(cfg):
            yield {"id": "a"}

    class Todo:
        @staticmethod
        def collect(cfg):
            raise NotImplementedError("todo")

    class Broken:
        @staticmethod
        def collect(cfg):
            raise RuntimeError("API down")

    monkeypatch.setattr(ing, "SOURCES", {"ok": Ok, "todo": Todo, "broken": Broken, "off": Ok})
    cfg = {"ok": {"enabled": True}, "todo": {"enabled": True}, "broken": {"enabled": True}, "off": {"enabled": False}}
    m = ing.Manifest(snapshot_id="t", stage="raw")
    sources, total = ing.collect_real(cfg, "auto", tmp_path, m)
    assert total == 1 and sources == {"ok": "api", "todo": "not_implemented", "broken": "failed"}
    with pytest.raises(RuntimeError):
        ing.collect_real(cfg, "api", tmp_path, ing.Manifest(snapshot_id="t", stage="raw"))


# Rows yielded before a collector crashes stay in the snapshot and the source is reported as 'partial'.
def test_rows_written_before_a_failure_are_kept(tmp_path):
    class Flaky:
        @staticmethod
        def collect(cfg):
            yield {"id": "a"}
            yield {"id": "b"}
            raise RuntimeError("network died")

    ing_sources = {"hn": Flaky}
    m = ing.Manifest(snapshot_id="t", stage="raw")
    orig = ing.SOURCES
    ing.SOURCES = ing_sources
    try:
        sources, total = ing.collect_real({"hn": {"enabled": True}}, "auto", tmp_path, m)
    finally:
        ing.SOURCES = orig
    assert sources == {"hn": "partial"} and total == 2
