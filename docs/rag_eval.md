# RAG evaluation and grounded explanations

Two additions to the LLM track. Both are tested without Gemini, ChromaDB or a model download.

| What | Where | Needs |
|---|---|---|
| Retrieval eval (known-item, offline) | `src/rag-indexer/rag/evaluate.py` | `rag/<sid>/papers.parquet` |
| Structured `/explain` + citation checks | `src/api-service/api/grounding.py`, `api/main.py` | nothing new |
| `/explain` eval (citations, faithfulness, relevance) | `src/api-service/api/eval_explain.py` | pipeline data + Gemini |

## 1. Retrieval eval: does the right paper come back?

Known-item test set built from the knowledge base. The script samples papers stratified by venue and turns each
one into queries. The paper a query came from is its relevant answer.

- `title` is the easy case, an upper bound.
- `keywords` are the top-5 TF-IDF terms of the abstract. They look like a topic's c-TF-IDF keywords.
- `explain_template` uses the same keywords in the exact `/explain` query format,
  `Why are researchers discussing ...?`.
- `custom` comes from `--questions file.csv` (`paper_id,question`). Use it for hand-written or LLM-written questions.

The script reports Recall@1/5/10, MRR@10 and nDCG@10 at paper level, with 95 % bootstrap intervals. It also
reports `dup@5`, the share of the 5 evidence slots taken by a second chunk of the same paper. Finally, it
profiles the top-1 similarity of hits vs. misses; that profile sets `EXPLAIN_SIM_MEDIUM` / `EXPLAIN_SIM_HIGH`.

```bash
# in the rag-indexer container (or: cd src/rag-indexer && uv run ...)
python -m rag.evaluate --n-papers 300 --variants baseline,small_chunks,no_title,bge_small,tfidf
```

Results are written to these places:

- `data/rag/<sid>/eval/retrieval_eval.json`
- `per_query.parquet`
- `data/experiments/rag_eval.jsonl`
- W&B (`job_type=rag_eval`), when `WANDB_API_KEY` is set

The keywords come from the indexed abstract, so the absolute scores are optimistic. Compare variants on the same
seed instead; when two confidence intervals overlap, don't call one variant the winner.

## 2. Structured `/explain`

Gemini is now called with `responseMimeType: application/json` and a `responseSchema`. It returns:

- `drivers[]`, where each driver is `{claim, evidence_ids}`
- `confidence`
- `insufficient_evidence`
- `summary`

The api then checks the answer. It doesn't need another LLM call for that:

- Citations to papers that were not retrieved are removed from the answer and listed in
  `citation_check.invalid_ids`.
- Drivers without a valid citation are flagged.
- `support` measures how many of a claim's content words occur in its cited papers; below 0.25 the claim
  counts as weak.
- **The model's confidence is capped by rules.** Weak retrieval (best similarity below 0.35 / 0.50),
  hallucinated citations, uncited drivers, weak claims or `insufficient_evidence` lower it. `confidence_reasons`
  says why.

The response keeps `explanation` (string), so the frontend works unchanged. It adds `structured`,
`citation_check` and `llm_latency_ms`. Every answer also logs one line, `explain_grounding {...}`, which can
become a Cloud Logging log-based metric. `EXPLAIN_STRUCTURED=0` switches back to the MS2 free-text prompt (the
A/B baseline).

## 3. `/explain` eval

```bash
# in the api container, with GOOGLE_CLOUD_PROJECT (Vertex) or GEMINI_API_KEY set
python -m api.eval_explain --topics 20 --judge --compare --export-annotations claims.csv
python -m api.eval_explain --agreement claims.csv     # after two people filled the `human` column
```

The output has three groups of metrics:

- **Format and citations.** `parse_rate`, `citation_valid_rate`, `claim_citation_rate`, `weak_claim_rate`,
  `fallback_rate`, the confidence mix and latency p50/p95.
- **Faithfulness, with `--judge`.** For each claim, the judge reads only the papers it cites and returns
  supported / partial / unsupported.
- **Production retrieval relevance, with `--judge`.** Each retrieved paper is graded 0-2 for the topic, giving
  precision@5 and nDCG@5.

`--compare` runs both the structured and the free-text prompt on the same topics.

The judge is itself an LLM, so check it against people before trusting it. Set `JUDGE_MODEL` to a different
model if you can. Then have two people label about 50 exported claims and report Cohen's kappa next to the
faithfulness numbers.

Output goes to `data/eval/explain/<sid>.json` and `data/experiments/explain_eval.jsonl`, and to W&B when it is
configured.

## justfile recipes (suggested)

```just
rag-eval *ARGS:
    docker compose run --rm --no-deps rag python -m rag.evaluate {{ARGS}}

explain-eval *ARGS:
    docker compose run --rm --no-deps api python -m api.eval_explain {{ARGS}}
```

`--no-deps`: the eval needs neither the Chroma server nor the pipeline stages (it reads snapshots from the bucket / `data/`). For the api eval set `GOOGLE_CLOUD_PROJECT` or `GEMINI_API_KEY` in `.env`.
