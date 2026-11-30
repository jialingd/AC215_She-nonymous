# Staged models for the api image (MS5)

`scripts/stage_models.py` (run by `scripts/push_images.sh`, or `just stage-models`) copies the rag query encoder
named in `configs/pipeline.yaml` → `rag.embedding_model` (the fine-tuned MiniLM, ONNX export
`models/embedding/<sid>/onnx/` in the bucket) into this folder. The api Dockerfile copies the folder to
`/opt/models/models/`, where `rp_common.embeddings` finds it (`$FASTEMBED_CACHE_PATH/<model path>`), so a Cloud Run
cold start does not download the model. Everything here except this README is git-ignored.
