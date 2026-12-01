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
| output | `models/embedding/<snapshot_id>/minilm-ft/` (the model), `onnx/` (the same model as ONNX for fastembed, served by rag + api since MS5), `metrics.json`, `manifest.json`, pushed to the bucket; W&B run `embedding_tune-<sid>` with the loss per step, the metrics table and the model as an artifact |

```bash
just tune-embedding <rag snapshot id>                       # locally (uv venv, CPU, ~20 min with the defaults)
just train-vertex --stage embedding --snapshot-id <sid> --wait   # as a Vertex AI custom job
EMBTUNE_MAX_TRAIN_PAIRS=2000 EMBTUNE_MAX_EVAL_PAPERS=500 just tune-embedding <sid>   # a 2-minute smoke run
just export-embedding-onnx <sid>                            # ONNX export of an existing run, no retraining (MS5)
```

Parameters live in `configs/pipeline.yaml` → `embedding_tune`; any of them can be overridden with
`EMBTUNE_<NAME>` (also through `just train-vertex --env EMBTUNE_EPOCHS=2`).

**Serving (MS5).** rag and api embed through fastembed (ONNX, no PyTorch in their images), so every run also writes
`onnx/`: `export_onnx()` exports the transformer (output = token embeddings, the layout of the base model's ONNX),
copies the tokenizer files unchanged (truncation = the trained `max_seq_length`, 128 tokens; `onnx_max_length` /
`EMBTUNE_ONNX_MAX_LENGTH` overrides it) and writes `onnx_export.json` (mean pooling + normalize, read from the
sentence-transformers modules). `check_onnx()` then embeds a few texts with PyTorch and with the serving code
(`rp_common.embeddings.Embedder`) and fails the run unless every cosine is >= 0.999 (the MS3 model: 1.000000, max abs
difference 1.7e-7). `--export-onnx` (`just export-embedding-onnx <sid>`) does the same for an existing run and adds
`onnx/` to its manifest (`files`, `metrics.onnx`) without moving `LATEST`. `configs/pipeline.yaml` →
`rag.embedding_model` = `models/embedding/<sid>/onnx` serves it; results in
[Experiment 4](../../docs/experiments.md#experiment-4-ms3-fine-tuning-the-retrieval-encoder).

Tests: `cd src/embedding-tuner && uv run --with pytest pytest -q tests` (no model download, no bucket; the ONNX
tests export a tiny BERT built in the test).
