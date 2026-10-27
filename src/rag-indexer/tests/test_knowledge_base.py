# Tests the knowledge-base loading helpers of rag.main (paper files -> one row per paper -> chunks).
# KB files are written to pytest's tmp_path instead of data/kb/raw; no ChromaDB, no embedding model, no network.
# Run only this file: just test -k test_knowledge_base   (no Docker: just test-local -k test_knowledge_base)
"""Knowledge-base loading: any supported file layout -> one row per paper."""
import json

import pandas as pd

import pytest
from rag.main import dedup_papers, fingerprint, kb_files, keep_venues, load_kb_files, make_chunks

ABS = "We propose a new method for test-time compute scaling and evaluate it on reasoning benchmarks."


# JSONL and CSV files with different column names load into one schema; venue comes from a column or the file name.
def test_load_jsonl_and_csv_with_aliases(tmp_path):
    (tmp_path / "neurips_2024.jsonl").write_text(json.dumps(
        {"id": "n1", "title": "Paper A", "summary": ABS, "authors": ["X", "Y"], "year": 2024}) + "\n")
    pd.DataFrame([{"paper_id": "i1", "title": "Paper B", "abstract": ABS, "authors": "X; Y",
                   "conference": "iclr", "date": "2025-04-24", "link": "u"}]).to_csv(tmp_path / "more.csv", index=False)
    (tmp_path / "notes.txt").write_text("ignored")
    files = kb_files(tmp_path)
    assert [f.name for f in files] == ["more.csv", "neurips_2024.jsonl"]
    kb = load_kb_files(files).set_index("paper_id")
    assert kb.loc["n1", "venue"] == "NeurIPS" and kb.loc["n1", "year"] == 2024   # venue from file name
    assert kb.loc["i1", "venue"] == "ICLR" and kb.loc["i1", "year"] == 2025 and kb.loc["i1", "authors"] == ["X", "Y"]


# Papers whose abstract is missing or too short are dropped.
def test_rows_without_abstract_are_dropped(tmp_path):
    (tmp_path / "icml.jsonl").write_text(json.dumps({"paper_id": "a", "title": "T", "abstract": "short"}) + "\n")
    assert load_kb_files(kb_files(tmp_path)).empty


# The same title as an arXiv preprint and a conference paper is kept once, as the conference version.
def test_dedup_prefers_conference_version():
    df = pd.DataFrame([
        {"paper_id": "2501.1", "title": "Same Title!", "abstract": ABS, "authors": [], "venue": "arXiv",
         "year": 2025, "published": pd.NaT, "url": "", "source": "arxiv"},
        {"paper_id": "icml-7", "title": "same title", "abstract": ABS, "authors": [], "venue": "ICML",
         "year": 2025, "published": pd.NaT, "url": "", "source": "conference"},
    ])
    out = dedup_papers(df)
    assert list(out["paper_id"]) == ["icml-7"]


# Each chunk gets id <paper>#<n>, a 'VENUE YEAR' community, a day (Jan 1 if only the year is known) and title-first text.
def test_chunks_carry_paper_metadata():
    papers = pd.DataFrame([{"paper_id": "p1", "title": "T", "abstract": ABS, "authors": [], "venue": "ICLR",
                            "year": 2025, "published": pd.NaT, "url": "u", "source": "conference"}])
    papers["year"] = papers["year"].astype("Int64")
    c = make_chunks(papers, {"chunk_words": 200, "chunk_overlap": 40}).iloc[0]
    assert c.chunk_id == "p1#0" and c.community == "ICLR 2025" and c.day == "2025-01-01" and c.text.startswith("T. ")


# The fingerprint (used to reuse an unchanged collection) changes with file content and with settings.
def test_fingerprint_changes_with_content(tmp_path):
    f = tmp_path / "a.jsonl"
    f.write_text("1")
    cfg = {"chunk_words": 200, "chunk_overlap": 40, "collection": "c"}
    a = fingerprint([f], cfg, "m")
    assert a == fingerprint([f], cfg, "m")
    assert a != fingerprint([f], {**cfg, "venues": ["ICLR"]}, "m")
    # a code-version bump rebuilds the index even with identical files and settings
    import rag.main as rag_main
    monkeypatch_version = rag_main.RAG_CODE_VERSION
    rag_main.RAG_CODE_VERSION = monkeypatch_version + "-next"
    try:
        assert a != fingerprint([f], cfg, "m")
    finally:
        rag_main.RAG_CODE_VERSION = monkeypatch_version
    f.write_text("2")
    assert a != fingerprint([f], cfg, "m")


# Only papers from the configured venues are kept (case-insensitive).
def test_only_configured_venues_are_kept(tmp_path):
    rows = [{"paper_id": p, "title": f"Paper {p}", "abstract": ABS, "venue": v}
            for p, v in [("n1", "neurips"), ("i1", "ICLR"), ("a1", "arXiv"), ("c1", "CVPR")]]
    (tmp_path / "mixed.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    kb = keep_venues(load_kb_files(kb_files(tmp_path)), ["NeurIPS", "ICML", "ICLR"])
    assert sorted(kb["paper_id"]) == ["i1", "n1"]


# The Cloud Run api has no Chroma server: rag exports the collection to rag/<sid>/chroma/ and the api opens that
# with PersistentClient. Round trip through two embedded stores (tmp_path), no server, no embedding model.
@pytest.mark.integration
def test_export_embedded_round_trip(tmp_path):
    import chromadb
    import numpy as np

    from rag.main import export_embedded

    # "server" plays the role of the docker-compose Chroma server the rag stage writes to (also embedded here:
    # the export code only uses the collection API, which is the same for both client types)
    src = chromadb.PersistentClient(path=str(tmp_path / "server")).create_collection(
        "papers_test", embedding_function=None, metadata={"hnsw:space": "cosine"})
    ids = [f"c{i}" for i in range(7)]
    vecs = np.eye(7, dtype="float32") * 0.9 + 0.05  # 7 distinct vectors, each closest to itself in cosine space
    src.add(ids=ids, embeddings=vecs.tolist(), documents=[f"text {i}" for i in range(7)],
            metadatas=[{"venue": "ICML", "year": 2025 + (i % 2)} for i in range(7)])

    n = export_embedded(src, tmp_path / "chroma", "papers_test", batch=3)  # batch < count: paging is exercised
    assert n == 7  # nothing lost across the three pages (3 + 3 + 1)

    # open the copy the way the api does on Cloud Run (PersistentClient on the exported folder)
    dst = chromadb.PersistentClient(path=str(tmp_path / "chroma")).get_collection("papers_test")
    assert dst.count() == 7
    # documents, metadata and vectors survive the copy unchanged
    got = dst.get(ids=["c3"], include=["documents", "metadatas", "embeddings"])
    assert got["documents"] == ["text 3"] and got["metadatas"][0]["year"] == 2026
    assert np.allclose(got["embeddings"][0], vecs[3], atol=1e-6)
    # a query against the copy finds the same nearest chunk as the server would, in cosine space
    res = dst.query(query_embeddings=[vecs[5].tolist()], n_results=1, include=["distances"])
    assert res["ids"][0] == ["c5"] and res["distances"][0][0] < 1e-5

    # re-export into the same folder replaces the collection instead of adding duplicates (delete + create through
    # the client, see export_embedded: chromadb keeps one client per path in a process)
    assert export_embedded(src, tmp_path / "chroma", "papers_test") == 7

