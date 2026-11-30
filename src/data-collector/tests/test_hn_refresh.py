# Tests the two-pass Hacker News collection (MS5): counts at T-7 (`window_end_days_ago`), engagement fetched again
# at T-30 (`engagement_refresh_days_ago`). No network: the Algolia call (_fetch_range) and the MiniLM scorer are
# replaced by fakes, and the state files go to pytest's tmp_path.
# Run only this file: just test -k test_hn_refresh   (no Docker: just test-local -k test_hn_refresh)
"""Two-pass HN collection: pending days, refresh pass, engagement records."""
from datetime import date, datetime, timedelta, timezone

import pytest

from ingestion.sources import hackernews as hn
from ingestion.sources.hackernews import engagement_rows, needs_refresh, refresh_due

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


# A failed refresh request keeps the days pending for the next run.
@pytest.mark.integration
def test_failed_refresh_keeps_days_pending(fake_hn, monkeypatch):
    cfg = {**CFG, "start_date": (TODAY - timedelta(days=8)).isoformat()}
    list(hn.collect(cfg, today=TODAY))
    pending = hn.load_pending()

    def down(*a, **k):
        raise RuntimeError("API down")

    monkeypatch.setattr(hn, "_fetch_range", down)
    assert list(hn.refresh_engagement(cfg, today=TODAY + timedelta(days=40))) == []
    assert hn.load_pending() == pending


# No refresh configured (the old single pass at the lag): nothing becomes pending, the refresh pass is a no-op.
@pytest.mark.integration
def test_without_refresh_config_nothing_is_pending(fake_hn):
    cfg = {k: v for k, v in CFG.items() if k != "engagement_refresh_days_ago"}
    cfg["start_date"] = (TODAY - timedelta(days=9)).isoformat()
    assert len(list(hn.collect(cfg, today=TODAY))) == 3
    assert hn.load_pending() == set()
    assert list(hn.refresh_engagement(cfg, today=TODAY + timedelta(days=60))) == []
