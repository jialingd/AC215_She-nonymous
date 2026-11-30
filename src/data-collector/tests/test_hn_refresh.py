# Tests the two-pass Hacker News collection (MS5): counts at T-7 (`window_end_days_ago`), engagement fetched again
# at T-30 (`engagement_refresh_days_ago`). No network: the Algolia call (_fetch_range) and the MiniLM scorer are
# replaced by fakes, and the state files go to pytest's tmp_path.
# Run only this file: just test -k test_hn_refresh   (no Docker: just test-local -k test_hn_refresh)
"""Two-pass HN collection: pending days, refresh pass, engagement records, state file, failure reporting."""
import json
import logging
from datetime import date, datetime, timedelta, timezone

import pytest

from ingestion import main as ing
from ingestion.sources import hackernews as hn
from ingestion.sources.hackernews import engagement_rows, needs_refresh, overdue_days, refresh_due
from rp_common import remote

TODAY = date(2026, 12, 1)


# A day is refreshed later only if it was collected before its engagement was final.
@pytest.mark.parametrize("age, refresh_days, expected", [(7, 30, True), (29, 30, True), (30, 30, False),
                                                         (45, 30, False), (7, 0, False)])
def test_needs_refresh(age, refresh_days, expected):
    assert needs_refresh(TODAY - timedelta(days=age), TODAY, refresh_days) is expected


# Only pending days that are now >= 30 days old are due, oldest first.
def test_refresh_due_only_old_enough_days_oldest_first():
    pending = {(TODAY - timedelta(days=a)).isoformat() for a in (8, 30, 31, 45)}
    assert refresh_due(pending, TODAY, 30) == [TODAY - timedelta(days=a) for a in (45, 31, 30)]
    assert refresh_due(set(), TODAY, 30) == []


# A refresh record carries the id, the current engagement and the story's UTC day, nothing else.
def test_engagement_rows_schema():
    t = int(datetime(2026, 10, 1, 13, tzinfo=timezone.utc).timestamp())
    rows = engagement_rows([{"objectID": "42", "created_at_i": t, "points": 120, "num_comments": None}], TODAY)
    assert rows == [{"id": "42", "points": 120, "num_comments": 0, "collected_day": "2026-10-01",
                     "refreshed_on": "2026-12-01"}]


@pytest.fixture
def fake_hn(tmp_path, monkeypatch):
    """Algolia stand-in: one AI story per day whose points grow with the story's age (as if votes kept coming)."""
    monkeypatch.setattr(hn, "DATA_ROOT", tmp_path)

    class NoModel:
        def scores(self, titles):
            return [None] * len(titles)

    monkeypatch.setattr(hn, "SemanticScorer", lambda *a, **k: NoModel())
    calls = []

    def fetch(start, end, min_points):
        calls.append((start, end))
        hits, t = [], start
        while t < end:
            day = datetime.fromtimestamp(t, tz=timezone.utc).date()
            hits.append({"objectID": day.isoformat(), "created_at_i": t + 3600, "title": "A new LLM release",
                         "points": 10 + (fetch.today - day).days, "num_comments": 1, "_tags": ["story"]})
            t += 86400
        return hits

    fetch.today = TODAY
    monkeypatch.setattr(hn, "_fetch_range", fetch)
    return fetch, calls


CFG = {"window_end_days_ago": 7, "engagement_refresh_days_ago": 30, "chunk_days": 7,
       "tiers": {"low_sample_rate": 1.0}}  # keep every story (one story per day is always "low")


# Collect at T-7: days younger than 30 days are pending; days collected at >= 30 days are already final.
@pytest.mark.integration
def test_collect_marks_young_days_pending(fake_hn):
    cfg = {**CFG, "start_date": (TODAY - timedelta(days=32)).isoformat()}
    records = list(hn.collect(cfg, today=TODAY))
    assert len(records) == 32 - 7 + 1  # ages 32 .. 7
    assert hn.load_pending() == {(TODAY - timedelta(days=a)).isoformat() for a in range(7, 30)}
    assert list(hn.refresh_engagement(cfg, today=TODAY)) == []  # nothing is 30 days old yet


# 23 days later the days collected at age 7..29 are due: their current engagement is emitted and they leave the
# pending list; a second run the same day has nothing left to do.
@pytest.mark.integration
def test_refresh_pass_emits_current_engagement_and_clears_pending(fake_hn):
    fetch, calls = fake_hn
    cfg = {**CFG, "start_date": (TODAY - timedelta(days=9)).isoformat()}
    first = {r["id"]: r for r in hn.collect(cfg, today=TODAY)}  # ages 9, 8, 7
    assert {r["points"] for r in first.values()} == {17, 18, 19}
    later = TODAY + timedelta(days=23)
    fetch.today = later
    calls.clear()
    rows = list(hn.refresh_engagement(cfg, today=later))
    assert {r["id"] for r in rows} == set(first) and len(calls) == 1  # one block of 3 consecutive days
    assert {r["id"]: r["points"] for r in rows} == {d: p + 23 for d, p in
                                                   ((k, v["points"]) for k, v in first.items())}
    assert hn.load_pending() == set()
    assert list(hn.refresh_engagement(cfg, today=later)) == []


# A failed refresh request keeps the days pending, is reported (the generator raises at the end, so ingestion
# records "failed" instead of "empty") and is logged as overdue once it is past due + refresh_overdue_days.
@pytest.mark.integration
def test_failed_refresh_keeps_days_pending_and_raises(fake_hn, monkeypatch, caplog):
    cfg = {**CFG, "start_date": (TODAY - timedelta(days=8)).isoformat()}
    list(hn.collect(cfg, today=TODAY))
    pending = hn.load_pending()

    def down(*a, **k):
        raise RuntimeError("API down")

    monkeypatch.setattr(hn, "_fetch_range", down)
    with caplog.at_level(logging.WARNING, logger="ingestion"), pytest.raises(RuntimeError, match="stay pending"):
        list(hn.refresh_engagement(cfg, today=TODAY + timedelta(days=40)))
    assert hn.load_pending() == pending
    assert "refresh overdue" in caplog.text


# One block fails, the others are still written and marked; the source is reported, not silently "api".
@pytest.mark.integration
def test_collect_writes_good_blocks_then_raises(fake_hn, monkeypatch):
    fetch, _ = fake_hn
    bad_day = TODAY - timedelta(days=16)

    def flaky(start, end, min_points):
        if datetime.fromtimestamp(start, tz=timezone.utc).date() <= bad_day < \
                datetime.fromtimestamp(end, tz=timezone.utc).date():
            raise RuntimeError("timeout")
        return fetch(start, end, min_points)

    monkeypatch.setattr(hn, "_fetch_range", flaky)
    cfg = {**CFG, "start_date": (TODAY - timedelta(days=20)).isoformat()}  # 14 days -> 2 blocks of 7
    got = []
    with pytest.raises(RuntimeError, match="1 block"):
        for r in hn.collect(cfg, today=TODAY):
            got.append(r)
    assert len(got) == 7 and bad_day.isoformat() not in hn.load_done()
    assert hn.load_done() == hn.load_pending() == {r["id"] for r in got}


# Through ingestion.main with the real HN generator: a failing HN is "failed" in auto mode and stops the run in api mode.
@pytest.mark.integration
def test_real_hn_failure_is_reported_by_ingestion(fake_hn, monkeypatch, tmp_path):
    def down(*a, **k):
        raise RuntimeError("API down")

    monkeypatch.setattr(hn, "_fetch_range", down)
    monkeypatch.setattr(ing, "SOURCES", {"hackernews": hn})
    cfg = {"hackernews": {**CFG, "enabled": True, "start_date": (TODAY - timedelta(days=9)).isoformat()}}
    out = tmp_path / "raw"
    out.mkdir()
    sources, total = ing.collect_real(cfg, "auto", out, ing.Manifest(snapshot_id="t", stage="raw"))
    assert total == 0 and sources["hackernews"] == "failed"
    with pytest.raises(RuntimeError):
        ing.collect_real(cfg, "api", out, ing.Manifest(snapshot_id="t", stage="raw"))


# A response without "hits" is an error, never an empty day (it would otherwise clear pending days).
def test_response_without_hits_is_an_error(monkeypatch):
    monkeypatch.setattr(hn, "_get_json", lambda *a, **k: {"message": "rate limited"})
    monkeypatch.setattr(hn.time, "sleep", lambda s: None)
    with pytest.raises(ValueError, match="hits"):
        hn._fetch_range(0, 86400, 2)


def test_overdue_days():
    pending = {(TODAY - timedelta(days=a)).isoformat() for a in (20, 31, 33)}
    assert overdue_days(pending, TODAY, 30, 2) == [TODAY - timedelta(days=33)]
    assert overdue_days(pending, TODAY, 0, 2) == []


# ---------------------------------------------------------------- state file
# done and refresh_pending live in ONE file written atomically; the legacy done list is kept as a mirror.
def test_state_is_one_file_plus_legacy_mirror(tmp_path, monkeypatch):
    monkeypatch.setattr(hn, "DATA_ROOT", tmp_path)
    hn.update_state(done_add=["2026-11-01", "2026-11-20"], pending_add=["2026-11-20"])
    st = json.loads((tmp_path / "state" / "hackernews_state.json").read_text())
    assert st == {"version": 2, "done": ["2026-11-01", "2026-11-20"], "refresh_pending": ["2026-11-20"]}
    assert json.loads((tmp_path / "state" / "hackernews_days.json").read_text()) == ["2026-11-01", "2026-11-20"]
    hn.update_state(pending_remove=["2026-11-20"])
    assert hn.load_pending() == set() and hn.load_done() == {"2026-11-01", "2026-11-20"}
    assert not list((tmp_path / "state").glob("*.tmp"))


# First run of the new code on a bucket with only the pre-MS5 list: every legacy day is done, nothing pending.
def test_migration_from_legacy_done_list(tmp_path, monkeypatch):
    monkeypatch.setattr(hn, "DATA_ROOT", tmp_path)
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "hackernews_days.json").write_text(json.dumps(["2026-10-01", "2026-10-02"]))
    assert hn.load_state() == {"done": {"2026-10-01", "2026-10-02"}, "refresh_pending": set()}
    hn.update_state(done_add=["2026-11-23"], pending_add=["2026-11-23"])
    assert hn.load_done() == {"2026-10-01", "2026-10-02", "2026-11-23"} and hn.load_pending() == {"2026-11-23"}


# Switch from the 30-day to the 7-day lag on an old state: the 23 days in between are collected and pending, the
# day that just turned 30 is collected as final (not pending).
@pytest.mark.integration
def test_switch_from_30_day_state(fake_hn, tmp_path):
    old_done = [(TODAY - timedelta(days=a)).isoformat() for a in range(31, 40)]
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "hackernews_days.json").write_text(json.dumps(old_done))
    cfg = {**CFG, "start_date": (TODAY - timedelta(days=39)).isoformat()}
    ids = {r["id"] for r in hn.collect(cfg, today=TODAY)}
    assert ids == {(TODAY - timedelta(days=a)).isoformat() for a in range(7, 31)}  # 24 days: ages 7 .. 30
    assert hn.load_pending() == {(TODAY - timedelta(days=a)).isoformat() for a in range(7, 30)}  # 23 pending


# Regression for the split upload: the run dies after the legacy mirror is uploaded but before the authoritative
# state file. A fresh container (empty cache) must collect the day again and still refresh it later.
@pytest.mark.integration
def test_upload_failure_between_state_files_loses_no_refresh(fake_hn, tmp_path, monkeypatch):
    bucket, cache1, cache2 = tmp_path / "bucket", tmp_path / "c1", tmp_path / "c2"
    monkeypatch.setenv("DATA_BUCKET", f"file://{bucket}")
    monkeypatch.setattr(hn, "DATA_ROOT", cache1)
    cfg = {**CFG, "start_date": (TODAY - timedelta(days=8)).isoformat()}
    list(hn.collect(cfg, today=TODAY - timedelta(days=1)))  # night 1: day T-8 done + pending, fully uploaded
    remote.push("state", root=cache1)
    list(hn.collect(cfg, today=TODAY))  # night 2: day T-7 done + pending locally
    store, real_upload = remote._store(), remote._FolderStore.upload

    def upload(self, src, rel):
        if rel.endswith("hackernews_state.json"):
            raise OSError("connection reset")
        return real_upload(self, src, rel)

    monkeypatch.setattr(remote._FolderStore, "upload", upload)
    with pytest.raises(OSError):
        remote.push("state", root=cache1)
    assert store.list("state")  # legacy mirror reached the bucket, the authoritative file did not
    monkeypatch.setattr(remote._FolderStore, "upload", real_upload)

    monkeypatch.setattr(hn, "DATA_ROOT", cache2)  # night 3, new container: pull state into an empty cache
    remote.pull("state", root=cache2)
    day = (TODAY - timedelta(days=7)).isoformat()
    assert day not in hn.load_done()  # the older authoritative state wins
    assert day in {r["id"] for r in hn.collect(cfg, today=TODAY + timedelta(days=1))}
    assert day in hn.load_pending()
    rows = list(hn.refresh_engagement(cfg, today=TODAY + timedelta(days=23)))
    assert day in {r["id"] for r in rows}


# No refresh configured (the old single pass at the lag): nothing becomes pending, the refresh pass is a no-op.
@pytest.mark.integration
def test_without_refresh_config_nothing_is_pending(fake_hn):
    cfg = {k: v for k, v in CFG.items() if k != "engagement_refresh_days_ago"}
    cfg["start_date"] = (TODAY - timedelta(days=9)).isoformat()
    assert len(list(hn.collect(cfg, today=TODAY))) == 3
    assert hn.load_pending() == set()
    assert list(hn.refresh_engagement(cfg, today=TODAY + timedelta(days=60))) == []
