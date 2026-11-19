# Tests ingestion.sources.arxiv (nightly arXiv collector) and ingestion.import_arxiv_history (one-off CSV import).
# No network: FakeClient below serves hand-built Atom feeds instead of the arXiv API, and the day state,
# raw snapshots and LATEST pointer are written under pytest's tmp_path (root=tmp_path), never data/.
# Run only this file: just test -k test_arxiv   (no Docker: just test-local -k test_arxiv)
"""arXiv collector and history import (no network: the API client is faked)."""
import csv
import json
import re
from datetime import date, timedelta

import pytest

from ingestion import import_arxiv_history as imp
from ingestion.sources import arxiv

CATS = ("cs.AI", "cs.LG")


def entry(pid, published, cats=("cs.LG",), title="A paper"):
    c = "".join(f'<category term="{t}"/>' for t in cats)
    return (f"<entry><id>http://arxiv.org/abs/{pid}v2</id><published>{published}</published>"
            f"<updated>{published}</updated><title>{title}\n  with  spaces</title><summary>Abstract text.</summary>"
            f"<author><name>Ada</name></author><author><name>Bob</name></author>"
            f'<arxiv:primary_category term="{cats[0]}"/>{c}</entry>')


def feed(total, start, entries):
    return ('<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom" '
            'xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">'
            f"<opensearch:totalResults>{total}</opensearch:totalResults>"
            f"<opensearch:startIndex>{start}</opensearch:startIndex>{''.join(entries)}</feed>").encode()


class FakeClient:
    """Serves one fake day per date: {date: [entries]}; `fail` = dates that raise."""

    def __init__(self, days, fail=()):
        self.days, self.fail, self.calls = days, set(fail), []

    def fetch(self, query, offset, page_size):
        y, m, d = re.search(r"\[(\d{4})(\d{2})(\d{2})0000 TO", query).groups()
        day = date(int(y), int(m), int(d))
        self.calls.append((day, offset))
        if day in self.fail:
            raise TimeoutError("arXiv down")
        items = self.days.get(day, [])
        return feed(len(items), offset, items[offset:offset + page_size])


# Only days not yet done and at least 30 days old are fetched: one catch-up gap, then one new day per night.
def test_target_days_lagged_window():
    done = {d.isoformat() for d in arxiv.day_range(date(2023, 9, 1), date(2026, 9, 1))}
    # first night after the import: the gap since the end of the history, up to 30 days ago
    days = arxiv.target_days(date(2023, 9, 1), date(2026, 10, 18) - timedelta(days=30), done)
    assert days[0] == date(2026, 9, 2) and days[-1] == date(2026, 9, 18) and len(days) == 17
    done |= {d.isoformat() for d in days}
    assert arxiv.target_days(date(2023, 9, 1), date(2026, 9, 19), done) == [date(2026, 9, 19)]


# An Atom entry becomes our record: version suffix dropped from the id, title whitespace collapsed, abs/pdf URLs built.
def test_parse_feed_record_format():
    total, offset, recs = arxiv.parse_feed(feed(1, 0, [entry("2609.00001", "2026-09-19T10:00:00Z", ("cs.CL", "cs.AI"))]),
                                           date(2026, 9, 19), CATS)
    assert (total, offset) == (1, 0)
    r = recs[0]
    assert r["id"] == "2609.00001" and r["title"] == "A paper with spaces" and r["authors"] == ["Ada", "Bob"]
    assert r["categories"] == ["cs.CL", "cs.AI"] and r["primary_category"] == "cs.CL"
    assert r["url"] == "https://arxiv.org/abs/2609.00001" and r["pdf_url"] == "https://arxiv.org/pdf/2609.00001"


# A paper from another submission day or outside cs.AI/cs.LG raises instead of slipping into the snapshot.
def test_parse_feed_rejects_wrong_day_and_category():
    with pytest.raises(ValueError, match="first submitted"):
        arxiv.parse_feed(feed(1, 0, [entry("2609.00001", "2026-09-18T23:59:00Z")]), date(2026, 9, 19), CATS)
    with pytest.raises(ValueError, match="none of the categories"):
        arxiv.parse_feed(feed(1, 0, [entry("2609.00001", "2026-09-19T01:00:00Z", ("math.ST",))]),
                         date(2026, 9, 19), CATS)


# fetch_day keeps paging (offsets 0, 2, 4) until it has every result the API reported.
def test_fetch_day_pages_through_all_results():
    day = date(2026, 9, 19)
    items = [entry(f"2609.{i:05d}", f"2026-09-19T{i % 24:02d}:00:00Z") for i in range(5)]
    client = FakeClient({day: items})
    recs = arxiv.fetch_day(client, day, CATS, page_size=2)
    assert len(recs) == 5 and [c[1] for c in client.calls] == [0, 2, 4]


# Empty state (history not imported) -> the nightly run collects nothing and never calls the API.
def test_collect_needs_imported_history(tmp_path):
    client = FakeClient({})
    assert list(arxiv.collect({}, client=client, today=date(2026, 10, 18), root=tmp_path)) == []
    assert client.calls == []  # no accidental 3-year backfill


# A failed day is not marked done (an empty day is), so the next run fetches only that day.
def test_collect_incremental_and_stops_on_failure(tmp_path):
    arxiv.mark_done([d.isoformat() for d in arxiv.day_range(date(2023, 9, 1), date(2026, 9, 1))], tmp_path)
    d2, _d3, d4 = date(2026, 9, 2), date(2026, 9, 3), date(2026, 9, 4)
    client = FakeClient({d2: [entry("2609.00002", "2026-09-02T08:00:00Z")], d4: [entry("2609.00004", "2026-09-04T08:00:00Z")]},
                        fail={d4})
    cfg = {"start_date": "2023-09-01", "window_end_days_ago": 30}
    recs = list(arxiv.collect(cfg, client=client, today=date(2026, 10, 4), root=tmp_path))  # window ends 09-04
    assert [r["id"] for r in recs] == ["2609.00002"]
    done = arxiv.load_done(tmp_path)
    assert "2026-09-02" in done and "2026-09-03" in done and "2026-09-04" not in done  # 09-03 had 0 papers
    # next run retries only the failed day
    client.fail.clear()
    recs = list(arxiv.collect(cfg, client=client, today=date(2026, 10, 4), root=tmp_path))
    assert [r["id"] for r in recs] == ["2609.00004"] and "2026-09-04" in arxiv.load_done(tmp_path)


def write_history_csv(path, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=imp.FIELDS)
        w.writeheader()
        w.writerows(rows)


def hist_row(pid, published, cats=("cs.LG",)):
    return {"arxiv_id": pid, "title": "T", "abstract": "A", "authors_json": json.dumps(["Ada"]),
            "published": published, "updated": published, "primary_category": cats[0],
            "categories_json": json.dumps(list(cats)), "retrieved_at": "2026-10-17T00:00:00+00:00"}


# The CSV import writes raw/<sid>/arxiv.jsonl + manifest + raw/LATEST, marks every day done, and refuses a re-import.
def test_import_history_writes_snapshot_and_state(tmp_path):
    src = tmp_path / "hist.csv"
    write_history_csv(src, [hist_row("2309.00001", "2023-09-01T10:00:00Z"), hist_row("2312.00002", "2023-12-05T10:00:00Z")])
    sid = imp.import_history(src, date(2023, 9, 1), date(2023, 12, 31), CATS, root=tmp_path)
    lines = (tmp_path / "raw" / sid / "arxiv.jsonl").read_text().splitlines()
    assert [json.loads(x)["id"] for x in lines] == ["2309.00001", "2312.00002"]
    assert json.loads(lines[0])["authors"] == ["Ada"] and json.loads(lines[0])["url"].endswith("2309.00001")
    m = json.loads((tmp_path / "raw" / sid / "manifest.json").read_text())
    assert m["params"]["arxiv_history"]["rows"] == 2 and m["files"][0]["rows"] == 2
    assert (tmp_path / "raw" / "LATEST").read_text().strip() == sid
    done = arxiv.load_done(tmp_path)
    assert len(done) == 122 and "2023-12-31" in done  # every day of the range, also days without papers
    with pytest.raises(SystemExit):  # second import is refused
        imp.import_history(src, date(2023, 9, 1), date(2023, 12, 31), CATS, root=tmp_path)


# Citation columns in the history CSV (later information) must not leak into the pipeline; they are only listed in the manifest.
def test_import_ignores_citation_columns(tmp_path):
    src = tmp_path / "hist_with_citations.csv"
    cols = list(imp.FIELDS) + ["Citations", "S2_Paper_ID", "Citation_Status"]
    with open(src, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerow({**hist_row("2309.00001", "2023-09-01T10:00:00Z"), "Citations": "300", "S2_Paper_ID": "abc",
                    "Citation_Status": "matched"})
    sid = imp.import_history(src, date(2023, 9, 1), date(2023, 9, 30), CATS, root=tmp_path)
    rec = json.loads((tmp_path / "raw" / sid / "arxiv.jsonl").read_text())
    assert not any("itation" in k or k.startswith("S2") for k in rec)  # no future information in the pipeline
    m = json.loads((tmp_path / "raw" / sid / "manifest.json").read_text())
    assert m["params"]["arxiv_history"]["ignored_columns"] == ["Citations", "S2_Paper_ID", "Citation_Status"]


# A duplicate arxiv_id fails validation before anything is written (no snapshot, no state).
def test_import_history_validates_before_writing(tmp_path):
    src = tmp_path / "hist.csv"
    write_history_csv(src, [hist_row("2309.00001", "2023-09-01T10:00:00Z"), hist_row("2309.00001", "2023-09-02T10:00:00Z")])
    with pytest.raises(ValueError, match="duplicate"):
        imp.import_history(src, date(2023, 9, 1), date(2023, 12, 31), CATS, root=tmp_path)
    assert not (tmp_path / "raw").exists() and not arxiv.load_done(tmp_path)
