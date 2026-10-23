#!/usr/bin/env bash
# Copy the logs + key outputs of the latest pipeline run into docs/evidence/ so they can be
# committed as MS2 "evidence it works end-to-end". Run after `just run`.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
D="$ROOT/data"
# Evidence is taken for the snapshot trends/LATEST points to (the last run that got through trends); with set -e the
# script stops here if there is none yet. It reads the local ./data copy only (the containers write there before
# pushing to DATA_BUCKET); for a run made on another machine, `just gcs-pull` first.
SNAP="$(cat "$D/trends/LATEST")"
OUT="$ROOT/docs/evidence/$SNAP"
mkdir -p "$OUT/manifests"
echo "collecting evidence for snapshot $SNAP -> $OUT"

# Only logs, manifests and small outputs are copied, never .env or secrets/. Check pipeline_run.log before committing.
# container logs (docker) or file logs (local run)
if command -v docker >/dev/null && docker compose ps -a >/dev/null 2>&1; then
  docker compose ps -a > "$OUT/docker_compose_ps.txt" || true
  docker compose logs --no-color --timestamps > "$OUT/pipeline_run.log" 2>&1 || true
fi
[ -d "$D/logs" ] && cp "$D"/logs/*.log "$OUT/" 2>/dev/null || true

for s in raw processed topics trends rag; do
  cp "$D/$s/$SNAP/manifest.json" "$OUT/manifests/$s.manifest.json" 2>/dev/null || true
done
cp "$D/topics/$SNAP/topics.json"               "$OUT/" 2>/dev/null || true
cp "$D/trends/$SNAP/trends.json"               "$OUT/" 2>/dev/null || true
cp "$D/trends/$SNAP/backtest.json"             "$OUT/" 2>/dev/null || true
cp "$D/rag/$SNAP/retrieval_examples.json"      "$OUT/" 2>/dev/null || true
cp "$D"/experiments/*.jsonl                    "$OUT/" 2>/dev/null || true

# small input -> output sample: 3 raw records and what they became
# Prefer the data-processor uv env (it has pandas / pyarrow); with plain python3 the processed sample is skipped.
PY_RUN="python3"
command -v uv >/dev/null && PY_RUN="uv run --project $ROOT/src/data-processor --locked python"
$PY_RUN - "$D" "$SNAP" "$OUT" <<'PY'
import json, sys
from pathlib import Path
d, snap, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
raw = []
for f in sorted((d / "raw" / snap).glob("*.jsonl")):
    with open(f) as fh:
        for i, line in enumerate(fh):
            if i >= 2: break
            raw.append({"source_file": f.name, **json.loads(line)})
(out / "sample_input_raw.json").write_text(json.dumps(raw, indent=2, ensure_ascii=False))
try:
    import pandas as pd
    p = pd.read_parquet(d / "processed" / snap / "posts.parquet").head(20)
    p.to_csv(out / "sample_output_processed_posts.csv", index=False)
except Exception as e:  # pandas/pyarrow not installed on host
    print("skip processed sample:", e)
PY
echo "done. commit docs/evidence/$SNAP"
