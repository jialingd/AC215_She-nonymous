"""Clean the merged conference-paper export into the RAG knowledge-base format.

Input : one CSV with columns conference, year, paper_id, title(_clean), abstract(_clean), authors_json,
        keywords_json, paper_url, Arxiv_ID, Citations, ... (raw copy: gs://unique-voice-511517-b8-researchpulse-data/data/kb/raw/
        conference_papers_2023_2026_cleaned_v2.csv)
Output: data/kb/raw/<venue>/<year>.parquet, one row per paper, schema expected by src/rag-indexer
        (paper_id, title, abstract, authors[list], venue, year, url) + extra metadata columns.

What it fixes: HTML tags in abstracts, Mac-Roman mojibake (e.g. "‚àí" -> "−"), authors/keywords stored as
JSON strings, arXiv ids that lost trailing zeros in Excel (2209.1243 -> 2209.12430), duplicates by
paper_id / normalized title (keeps the most cited row).

Run (pandas + pyarrow; e.g. inside the rag image):
  docker compose run --rm --no-deps -v $PWD:/repo -w /repo --entrypoint python rag \\
      scripts/clean_conference_papers.py path/to/conference_papers.csv
"""
import argparse
import html
import json
import re
from pathlib import Path
import pandas as pd

TAG = re.compile(r"<[a-zA-Z/][^>]*>")
MOJI = re.compile("[‚Äà√Ã]")


def fix_mojibake(s: str) -> str:
    if not MOJI.search(s):
        return s
    try:
        t = s.encode("mac_roman").decode("utf-8")
        # Accept the re-decoded text only if it has fewer mojibake markers, so correct text is never altered.
        return t if len(MOJI.findall(t)) < len(MOJI.findall(s)) else s
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s


def clean_text(s: str) -> str:
    s = html.unescape(TAG.sub("", s or ""))
    return re.sub(r"\s+", " ", fix_mojibake(s)).strip()


def as_list(s: str) -> list:
    try:
        v = json.loads(s) if s else []
        return [str(x).strip() for x in v if str(x).strip()] if isinstance(v, list) else []
    except json.JSONDecodeError:
        return [x.strip() for x in s.split(";") if x.strip()]


def fix_arxiv(a: str) -> str:
    a = (a or "").strip()
    # arXiv ids since 2015 have a 5-digit sequence number, so right-padding with zeros restores the zeros Excel
    # stripped when it read the id as a number; a version suffix is dropped.
    m = re.fullmatch(r"(\d{4})\.(\d{1,5})(v\d+)?", a)
    return f"{m.group(1)}.{m.group(2).ljust(5, '0')}" if m else a


def num(s):
    return pd.to_numeric(s, errors="coerce")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("csv")
    ap.add_argument("--out", default="data/kb/raw")
    args = ap.parse_args()
    # Read everything as text: no float conversion of ids, and "NA"-like strings are not turned into NaN.
    df = pd.read_csv(args.csv, dtype=str, keep_default_na=False)
    pick = lambda a, b: df[a].where(df[a].str.len() > 0, df[b])
    out = pd.DataFrame({
        "paper_id": df["paper_id"].str.strip(),
        "title": pick("title_clean", "title").map(clean_text),
        "abstract": pick("abstract_clean", "abstract").map(clean_text),
        "authors": df["authors_json"].map(as_list),
        "venue": df["conference"].str.strip(),
        "year": num(df["year"]).astype("Int64"),
        "url": df["paper_url"].str.strip(),
        "arxiv": df["Arxiv_ID"].map(fix_arxiv),
        "paper_type": df["paper_type"].str.strip(),
        "primary_area": df["primary_area"].str.strip(),
        "keywords": df["keywords_json"].map(as_list),
        "citations": num(df["Citations"]).astype("Int64"),
        "influential_citations": num(df["Influential_Citations"]).astype("Int64"),
        "citation_percentile_by_year": num(df["citation_percentile_by_year"]),
        "s2_paper_id": df["S2_Paper_ID"].str.strip(),
    })
    # 40 characters matches preprocessing.min_chars: a paper without a real abstract gives nothing to retrieve.
    out = out[(out["title"].str.len() > 0) & (out["abstract"].str.len() >= 40)]
    # Sorted by citations first, so both dedup steps (paper_id, then normalised title) keep the most cited row.
    out = out.sort_values("citations", ascending=False, na_position="last").drop_duplicates("paper_id")
    out = out[~out["title"].str.lower().str.replace(r"\W+", " ", regex=True).str.strip().duplicated()]
    out = out.sort_values(["venue", "year", "paper_id"])
    # One small parquet per venue/year: the knowledge base is committed to git, and zstd keeps files small.
    # Note: groupby skips rows whose year is missing, although they are counted in "kept" below.
    for (venue, year), g in out.groupby(["venue", "year"]):
        p = Path(args.out) / venue.lower() / f"{year}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        g.to_parquet(p, index=False, compression="zstd")
        print(f"{p}: {len(g)} papers")
    print(f"kept {len(out)} / {len(df)} rows")


if __name__ == "__main__":
    main()
