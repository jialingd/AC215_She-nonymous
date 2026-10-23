# Tests ingestion.sources.huggingface (Hugging Face Daily Papers collector).
# No network: monkeypatch replaces hf._get_json with a fake that returns canned pages (or raises HfApiError),
# and the day state is kept under pytest's tmp_path (root=tmp_path), never data/.
# Run only this file: just test -k test_huggingface   (no Docker: just test-local -k test_huggingface)
"""Hugging Face Daily Papers collector: incremental state-tracked catch-up (no network)."""
from datetime import date, timedelta

from ingestion.sources import huggingface as hf


def item(arxiv_id, submitted, upvotes=1, title="A paper"):
    return {"paper": {"id": arxiv_id, "title": title, "summary": "Abstract.",
                      "authors": [{"name": "Ada"}], "submittedOnDailyAt": submitted, "upvotes": upvotes}}


# Only days not yet done and at least 30 days old are fetched: one catch-up gap, then one new day per night.
def test_target_days_lagged_window_and_incremental():
    done = {d.isoformat() for d in hf.day_range(date(2023, 9, 1), date(2026, 9, 1))}
    # first night after the import: the gap since the end of the history, up to 30 days ago
    days = hf.target_days(date(2023, 9, 1), date(2026, 10, 18) - timedelta(days=30), done)
    assert days[0] == date(2026, 9, 2) and days[-1] == date(2026, 9, 18) and len(days) == 17
    done |= {d.isoformat() for d in days}
    assert hf.target_days(date(2023, 9, 1), date(2026, 9, 19), done) == [date(2026, 9, 19)]


# Empty state (backfill not imported) -> nothing collected and the API is never called.
def test_collect_needs_imported_history(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(hf, "_get_json", lambda path, params=None: (calls.append(params), {"papers": []})[1])
    cfg = {"kinds": ["paper"], "daily_papers": {"start_date": "2023-09-01", "window_end_days_ago": 30}}
    assert list(hf.collect(cfg, today=date(2026, 10, 18), root=tmp_path)) == []
    assert calls == []  # no accidental multi-year backfill


# A failed day is not marked done (an empty day is), so the next run fetches only that day.
def test_collect_incremental_and_stops_on_failure(tmp_path, monkeypatch):
    hf.mark_done([d.isoformat() for d in hf.day_range(date(2023, 9, 1), date(2026, 9, 1))], tmp_path)
    pages = {
        "2026-09-02": [item("2609.00002", "2026-09-02T00:00:00.000Z")],
        "2026-09-04": [item("2609.00004", "2026-09-04T00:00:00.000Z")],
    }

    fail = {"2026-09-04"}

    def fake_get_json(path, params=None):
        d = params["date"]
        if d in fail:
            raise hf.HfApiError("HF down")
        return {"papers": pages.get(d, [])}

    monkeypatch.setattr(hf, "_get_json", fake_get_json)
    cfg = {"kinds": ["paper"], "daily_papers": {"start_date": "2023-09-01", "window_end_days_ago": 30}}
    recs = list(hf.collect(cfg, today=date(2026, 10, 4), root=tmp_path))  # window ends 09-04
    assert [r["id"] for r in recs] == ["paper:2609.00002"]
    done = hf.load_done(tmp_path)
    assert "2026-09-02" in done and "2026-09-03" in done and "2026-09-04" not in done  # 09-03 had 0 papers
    # next run retries only the failed day
    fail.clear()
    recs = list(hf.collect(cfg, today=date(2026, 10, 4), root=tmp_path))
    assert [r["id"] for r in recs] == ["paper:2609.00004"] and "2026-09-04" in hf.load_done(tmp_path)


# A long gap is caught up at most max_days_per_run days per run.
def test_collect_caps_catch_up_with_max_days_per_run(tmp_path, monkeypatch):
    hf.mark_done([d.isoformat() for d in hf.day_range(date(2023, 9, 1), date(2023, 9, 1))], tmp_path)
    monkeypatch.setattr(hf, "_get_json", lambda path, params=None: {"papers": []})
    cfg = {"kinds": ["paper"],
          "daily_papers": {"start_date": "2023-09-01", "window_end_days_ago": 30, "max_days_per_run": 3}}
    list(hf.collect(cfg, today=date(2023, 9, 10), root=tmp_path))  # last = 2023-08-11, nothing new before start
    # widen the window so there is a real gap to cap
    cfg["daily_papers"]["start_date"] = "2023-09-02"
    list(hf.collect(cfg, today=date(2023, 10, 10), root=tmp_path))  # last = 2023-09-10 -> 9 missing days
    done = hf.load_done(tmp_path)
    assert sum(1 for d in ("2023-09-0%d" % i for i in range(2, 11)) if d in done) == 3  # cap honored


# Pins the record shape built by _paper_row (shared by the daily feed and the keyword-search path).
def test_paper_row_still_used_by_search_queries():
    row = hf._paper_row(item("2609.00009", "2026-09-09T00:00:00.000Z", upvotes=5, title="Searched paper"))
    assert row == {"id": "paper:2609.00009", "kind": "paper", "title": "Searched paper", "text": "Abstract.",
                  "author": "Ada", "created_at": "2026-09-09T00:00:00.000Z", "likes": 5, "downloads": 0,
                  "tags": [], "url": "https://huggingface.co/papers/2609.00009"}
