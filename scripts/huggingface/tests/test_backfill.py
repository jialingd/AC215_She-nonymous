"""Offline test for backfill.py: paging within a day, empty days, a failing day, and resume.

Run:  python3 tests/test_backfill.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HF_DIR = HERE.parent
sys.path.insert(0, str(HF_DIR))

TMP_DATA = HF_DIR / "_tmp_test_backfill"
shutil.rmtree(TMP_DATA, ignore_errors=True)
os.environ["DATA_ROOT"] = str(TMP_DATA)

import backfill  # noqa: E402
from client import HfApiError  # noqa: E402

CALLS: list[tuple[str, int]] = []
FAIL_ONCE = {"2026-10-12"}


def item(date: str, n: int) -> dict:
    return {"paper": {"id": f"{date}.{n:05d}", "title": f"paper {n}", "summary": "s", "authors": [],
                      "upvotes": n, "submittedOnDailyAt": f"{date}T00:00:00.000Z"}, "numComments": 0}


def fake_get_json(path, params=None, **kw):
    date, page, limit = params["date"], params["p"], params["limit"]
    CALLS.append((date, page))
    if date in FAIL_ONCE:
        FAIL_ONCE.discard(date)
        raise HfApiError("simulated 503 after retries")
    if date == "2026-10-14":  # 150 papers -> page 0 full, page 1 short
        total = 150
    elif date == "2026-10-13":  # a day with no papers
        total = 0
    else:
        total = 40
    start = page * limit
    return [item(date, n) for n in range(start, min(start + limit, total))]


def run(*argv: str) -> int:
    sys.argv = ["backfill.py", *argv]
    try:
        backfill.main()
    except SystemExit as e:
        return int(e.code or 0)
    return 0


def main() -> None:
    backfill.papers.get_json = fake_get_json
    out = TMP_DATA / "backfill" / "daily_papers"
    rng = ["--start", "2026-10-12", "--end", "2026-10-14", "--sleep", "0"]
    checks = 0

    # run 1: 10-12 fails, the other two days are written
    assert run(*rng) == 1; checks += 1
    assert not (out / "day=2026-10-12.jsonl").exists(); checks += 1
    d14 = [json.loads(l) for l in open(out / "day=2026-10-14.jsonl")]
    assert len(d14) == 150 and len({r["id"] for r in d14}) == 150; checks += 1   # paged, no dupes
    assert all("collected_at" in r for r in d14); checks += 1
    assert (out / "day=2026-10-13.jsonl").stat().st_size == 0; checks += 1      # empty day marked done
    assert json.loads((out / "_failures.json").read_text()).keys() == {"2026-10-12"}; checks += 1
    assert not list(out.glob("*.tmp")); checks += 1                               # no partial files

    # run 2: only the failed day is fetched again
    CALLS.clear()
    assert run(*rng) == 0; checks += 1
    assert {d for d, _ in CALLS} == {"2026-10-12"}; checks += 1
    assert json.loads((out / "_failures.json").read_text()) == {}; checks += 1

    cov = backfill.coverage(backfill.dt.date(2026, 10, 12), backfill.dt.date(2026, 10, 14))
    assert cov["days_done"] == 3 and cov["papers"] == 190 and cov["empty_weekdays"] == ["2026-10-13"]; checks += 1
    runs = sorted((out / "_runs").glob("*.json"))
    assert sorted(json.loads(r.read_text())["metrics"]["papers_fetched"] for r in runs) == [40, 150]; checks += 1

    # --overwrite re-fetches everything
    CALLS.clear()
    assert run(*rng, "--overwrite") == 0; checks += 1
    assert {d for d, _ in CALLS} == {"2026-10-12", "2026-10-13", "2026-10-14"}; checks += 1

    shutil.rmtree(TMP_DATA, ignore_errors=True)
    print(f"OK: backfill test passed ({checks} checks)")


if __name__ == "__main__":
    main()
