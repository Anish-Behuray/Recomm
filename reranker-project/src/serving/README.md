# Serving Layer — Two-Stage Re-Ranker

FastAPI service wrapping the trained bi-encoder, cross-encoder, and FAISS
index into a real ranking API.

## Prerequisites

Notebooks 04 and 05 must have run and produced:
- `models/biencoder_finetuned/`
- `models/crossencoder_finetuned/`
- `models/item_index.faiss`
- `models/item_ids.npy`
- `data/beauty_reviews_cleaned.parquet`
- `data/train_interactions.parquet`

## Run locally

```bash
source .venv/bin/activate
uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
```

Then open the interactive docs at http://localhost:8000/docs

## Endpoints

### `GET /health`
Liveness check. Returns device and number of indexed items.

### `POST /retrieve` — Stage 1 only
Bi-encoder + FAISS retrieval from the full catalog.

```bash
curl -X POST http://localhost:8000/retrieve \
  -H "Content-Type: application/json" \
  -d '{"user_id": "SOME_USER_ID", "top_k": 10}'
```

### `POST /rank` — Full two-stage ranking
Bi-encoder narrows a candidate set to top-N, cross-encoder re-ranks those.

```bash
curl -X POST http://localhost:8000/rank \
  -H "Content-Type: application/json" \
  -d '{
        "user_id": "SOME_USER_ID",
        "candidate_items": ["B001", "B002", "B003"],
        "rerank_n": 20
      }'
```

## Run with Docker

```bash
# Build from repo root (note the -f path and the trailing dot)
docker build -t reranker-service -f src/serving/Dockerfile .
docker run -p 8000:8000 reranker-service
```

## Notes on scaling (interview talking points)

- **10 users:** single process, in-memory FAISS index — exactly this service.
- **10K users:** add a Redis cache for user embeddings / profiles; run several
  uvicorn workers behind a load balancer.
- **1M users:** move FAISS to a dedicated retrieval service (or a managed
  vector DB), separate the cross-encoder onto GPU inference nodes with batched
  requests, and add a streaming feature pipeline so profiles stay fresh.
- **Baking vs mounting artifacts:** the Dockerfile copies model checkpoints in
  for a self-contained image. For large models, mount `models/` and `data/`
  as volumes instead so the image stays small and models can be swapped
  without a rebuild.
