# Tests ingestion.main: the source registry, write_jsonl and collect_real (how one snapshot is assembled).
# No network: the real collectors are swapped for small fake source classes (monkeypatch / direct
# assignment of ing.SOURCES), and output files go to pytest's tmp_path.
# Run only this file: just test -k test_ingestion   (no Docker: just test-local -k test_ingestion)
"""Unit tests for the ingestion container (run inside it: `just test`). No network needed."""
import json

import pytest

from ingestion import main as ing
from ingestion.sources import SOURCES


# All four sources (hackernews, arxiv, huggingface, hf_articles) are registered and expose collect().
def test_registry_has_all_sources():
    assert set(SOURCES) == {"hackernews", "arxiv", "huggingface", "hf_articles"}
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


# A source with a second engagement pass (HN) writes <name>_engagement.jsonl next to <name>.jsonl; a failing
# refresh is skipped in auto mode (the posts are still written) and re-raised in api mode.
def test_engagement_refresh_is_written_to_its_own_file(tmp_path, monkeypatch):
    class WithRefresh:
        @staticmethod
        def collect(cfg):
            yield {"id": "new"}

        @staticmethod
        def refresh_engagement(cfg):
            yield {"id": "old", "points": 50, "num_comments": 4}

    class BrokenRefresh(WithRefresh):
        @staticmethod
        def refresh_engagement(cfg):
            raise RuntimeError("API down")

    monkeypatch.setattr(ing, "SOURCES", {"hn": WithRefresh})
    m = ing.Manifest(snapshot_id="t", stage="raw")
    sources, total = ing.collect_real({"hn": {"enabled": True}}, "auto", tmp_path, m)
    assert total == 1 and sources == {"hn_engagement": "api", "hn": "api"}
    assert json.loads((tmp_path / "hn_engagement.jsonl").read_text())["points"] == 50
    assert {f["name"] for f in m.files} == {"hn.jsonl", "hn_engagement.jsonl"}

    monkeypatch.setattr(ing, "SOURCES", {"hn": BrokenRefresh})
    out = tmp_path / "broken"
    out.mkdir()
    sources, total = ing.collect_real({"hn": {"enabled": True}}, "auto", out, ing.Manifest(snapshot_id="t", stage="raw"))
    assert total == 1 and sources == {"hn_engagement": "failed", "hn": "api"}
    with pytest.raises(RuntimeError):
        ing.collect_real({"hn": {"enabled": True}}, "api", out, ing.Manifest(snapshot_id="t", stage="raw"))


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


# state/ ("days done") reaches the bucket only after raw/<sid> and raw/LATEST, so a failed upload never marks
# days as collected whose rows are missing in the bucket.
def test_state_is_pushed_after_the_raw_snapshot(monkeypatch):
    calls = []
    monkeypatch.setattr(ing.remote, "push", lambda *rels, **kw: calls.append(rels))
    ing.push_snapshot_then_state("S1")
    assert calls == [("raw/S1", "raw/LATEST"), ("state",)]


# A run that fails (mode=api) pushes nothing at all: no snapshot, no LATEST and no state, so the days the
# collectors marked done locally are fetched again by the next run.
def test_failed_run_pushes_no_state(tmp_path, monkeypatch):
    pushed = []
    monkeypatch.setattr(ing.remote, "pull", lambda *a, **kw: 0)
    monkeypatch.setattr(ing.remote, "push", lambda *rels, **kw: pushed.append(rels))
    monkeypatch.setattr(ing, "load_config", lambda: {"ingestion": {"mode": "api"}})
    monkeypatch.setattr(ing, "stage_dir", lambda stage, sid: tmp_path)
    monkeypatch.delenv("INGESTION_MODE", raising=False)

    def boom(*a, **kw):
        raise RuntimeError("API down")

    monkeypatch.setattr(ing, "collect_real", boom)
    with pytest.raises(RuntimeError):
        ing.main()
    assert pushed == []
