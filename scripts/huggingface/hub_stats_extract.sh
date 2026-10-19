#!/usr/bin/env bash
# Extract the research-relevant slice of the cfahlgren1/hub-stats dataset (no spaces).
#
#   bash huggingFace/hub_stats_extract.sh                 # rows created since 2023-09-01
#   SINCE=2026-10-16 bash huggingFace/hub_stats_extract.sh   # e.g. a small daily update
#
# DuckDB reads only the needed columns / matching rows from the remote Parquet files,
# pinned to the dataset's current commit (recorded in SOURCE_VERSION.txt).
# Output: huggingFace/data/hub_stats/<UTC date>/{models_research,datasets_research,posts_0}.parquet
# Needs: duckdb (brew install duckdb), curl, python3. Run with bash, not by pasting into zsh.
set -euo pipefail

command -v duckdb >/dev/null || { echo "duckdb not found: brew install duckdb"; exit 1; }

HERE="$(cd "$(dirname "$0")" && pwd)"
SNAP="${SNAP:-$(date -u +%Y-%m-%d)}"
SINCE="${SINCE:-2023-09-01}"
OUT="$HERE/data/hub_stats/$SNAP"
mkdir -p "$OUT"
cd "$OUT"

# pin the exact dataset version
SHA=$(curl -s --fail "https://huggingface.co/api/datasets/cfahlgren1/hub-stats" \
      | python3 -c "import json,sys; print(json.load(sys.stdin)['sha'])")
BASE="https://huggingface.co/datasets/cfahlgren1/hub-stats/resolve/$SHA"
echo "cfahlgren1/hub-stats sha=$SHA snapshot=$SNAP since=$SINCE" > SOURCE_VERSION.txt
cat SOURCE_VERSION.txt

# research task tags (models: pipeline_tag; datasets: task_categories:<tag>)
TAGS=(
  text-generation feature-extraction sentence-similarity text-classification token-classification
  question-answering translation summarization
  image-text-to-text video-text-to-text audio-text-to-text any-to-any visual-question-answering
  text-to-image image-to-image text-to-video image-to-video text-to-speech text-to-audio text-to-3d image-to-3d
  image-classification object-detection image-segmentation depth-estimation zero-shot-image-classification
  automatic-speech-recognition robotics reinforcement-learning
  time-series-forecasting graph-ml tabular-classification
)
PIPE_LIST=$(printf "'%s'," "${TAGS[@]}"); PIPE_LIST=${PIPE_LIST%,}
DS_LIST=$(printf "'task_categories:%s'," "${TAGS[@]}"); DS_LIST=${DS_LIST%,}

echo "extracting models and datasets created since $SINCE (a few minutes) ..."
duckdb <<SQL
COPY (
  SELECT id, author, createdAt, lastModified, pipeline_tag, library_name, tags, baseModels,
         likes, downloads, downloadsAllTime, trendingScore, DATE '$SNAP' AS snapshot_date
  FROM '$BASE/models.parquet'
  WHERE createdAt >= TIMESTAMP '$SINCE' AND pipeline_tag IN ($PIPE_LIST)
) TO 'models_research.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);

COPY (
  SELECT id, author, createdAt, lastModified, tags, description, citation, paperswithcode_id,
         likes, downloads, downloadsAllTime, trendingScore, DATE '$SNAP' AS snapshot_date
  FROM '$BASE/datasets.parquet'
  WHERE createdAt >= TIMESTAMP '$SINCE' AND list_has_any(tags, [$DS_LIST])
) TO 'datasets_research.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);
SQL

# posts: small, take the whole table
curl -s --fail "https://datasets-server.huggingface.co/parquet?dataset=cfahlgren1/hub-stats&config=posts" \
  | python3 -c "import json,sys; [print(f['url']) for f in json.load(sys.stdin)['parquet_files']]" \
  | nl -v0 | while read -r i url; do curl -sL --fail -o "posts_$i.parquet" "$url"; done

shasum -a 256 *.parquet > SHA256SUMS

duckdb <<SQL
SELECT 'models' AS t, count(*) AS rows, min(createdAt) AS first, max(createdAt) AS last FROM 'models_research.parquet'
UNION ALL SELECT 'datasets', count(*), min(createdAt), max(createdAt) FROM 'datasets_research.parquet';
SELECT 'posts' AS t, count(*) AS rows, min(publishedAt) AS first, max(publishedAt) AS last FROM 'posts_*.parquet';
SQL
ls -lh
