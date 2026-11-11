# embedding-tuner: fine-tuning the retrieval encoder (MS3)

Fine-tunes `sentence-transformers/all-MiniLM-L6-v2`, the encoder the rag stage and the api use for retrieval, on our
own NeurIPS / ICML / ICLR knowledge base, and measures the gain. Full reasoning in the module docstring of
[embtune/main.py](embtune/main.py).

| | |
|---|---|
| input | `rag/<snapshot_id>/papers.parquet` (the rag stage's normalized knowledge base), pulled from the bucket |
| pairs | (title **or** keyword list of the title, abstract): one per paper, no labels needed |
| loss | in-batch negatives (MultipleNegativesRankingLoss / InfoNCE), batch 32, AdamW 2e-5, 1 epoch |
| split | time-ordered: train on papers up to `train_until_year` (2024), evaluate on later papers |
| metrics | recall@1 / @5 / @10 and MRR of the base and the fine-tuned model, for title and for keyword queries |
| output | `models/embedding/<snapshot_id>/minilm-ft/` (the model), `metrics.json`, `manifest.json`, pushed to the bucket; W&B run `embedding_tune-<sid>` with the loss per step, the metrics table and the model as an artifact |

```bash
just tune-embedding <rag snapshot id>                       # locally (uv venv, CPU, ~20 min with the defaults)
just train-vertex --stage embedding --snapshot-id <sid> --wait   # as a Vertex AI custom job
EMBTUNE_MAX_TRAIN_PAIRS=2000 EMBTUNE_MAX_EVAL_PAPERS=500 just tune-embedding <sid>   # a 2-minute smoke run
```

Parameters live in `configs/pipeline.yaml` → `embedding_tune`; any of them can be overridden with
`EMBTUNE_<NAME>` (also through `just train-vertex --env EMBTUNE_EPOCHS=2`).

**Not yet wired into serving.** The rag and api stages still embed with the base model through fastembed (ONNX).
Using the fine-tuned weights there needs an ONNX export of `minilm-ft/` and a rebuild of the index with the new
collection name; that is the next step (see TODO.md), so that retrieval and the index never disagree on the model.

Tests: `cd src/embedding-tuner && uv run --with pytest pytest -q tests` (no model download, no bucket).
