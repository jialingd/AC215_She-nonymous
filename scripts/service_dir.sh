#!/usr/bin/env bash
# Map a pipeline stage / compose service name to its folder under src/ (template layout).
case "$1" in
  ingestion) echo src/data-collector ;;
  preprocessing) echo src/data-processor ;;
  topic_model) echo src/model-training ;;
  trends) echo src/trend-scoring ;;
  rag) echo src/rag-indexer ;;
  api) echo src/api-service ;;
  embedding_tuner) echo src/embedding-tuner ;;
  frontend) echo src/frontend-app ;;
  *) echo "unknown service: $1" >&2; exit 1 ;;
esac
