# Fine-Tuned Search Re-Ranker

A two-stage product search re-ranking system built on the
[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) dataset
(Beauty & Personal Care, ~242K interactions, 48K users, 18K items).

## Architecture

**Stage 1 — Retrieval (bi-encoder):** a fine-tuned Sentence-Transformers
model embeds user profiles and items into the same vector space; FAISS
`IndexFlatIP` retrieves top-K candidates in sub-millisecond time.

**Stage 2 — Re-ranking (cross-encoder):** a fine-tuned cross-encoder scores
each (user, candidate item) pair with joint attention, producing the final
ranked list — run only on the small candidate set Stage 1 narrows down.

```
         full catalog (18K items)
                 |
      +----------v-----------+
      |  Stage 1: bi-encoder |   cheap, pre-indexed in FAISS
      |  + FAISS retrieval   |   -> top-N candidates
      +----------+-----------+
                 |  (e.g. top 20)
      +----------v-----------+
      | Stage 2: cross-encoder|  expensive, precise
      |   re-ranking          |  -> final ordering
      +----------+-----------+
                 |
            ranked results
```

## Why this project

Most student recommendation projects stop at a single accuracy number.
This one is built around the **actual two-stage pattern used by real
search/ranking teams** (Amazon, Netflix, Uber):

1. Cheap retrieval gets a candidate set fast (bi-encoder + FAISS)
2. Expensive re-ranking scores them precisely (cross-encoder)
3. Evaluation uses **ranking metrics** (NDCG@10, MRR, Recall@10), not accuracy
4. **Time-based split** (no leakage) with separate **warm-start** / **cold-start** reporting

## Key Engineering Decisions

| Decision | Why |
|---|---|
| Two-pass user-level sampling over 11GB JSONL | Row-level random sampling fragmented user histories -> 99.75% data loss after cold-start filtering |
| Time-based 60/20/20 split | Production predicts the future from the past; random split leaks future data into training |
| `MultipleNegativesRankingLoss` (bi-encoder) | Sample-efficient in-batch negatives for contrastive training |
| Cross-encoder for Stage 2 only | Joint attention is accurate but too expensive for the full catalog -- only on retrieved candidates |
| FAISS `IndexFlatIP` over L2-normalized embeddings | Cosine similarity via inner product; scales to millions of items |
| Warm/cold-start metric separation | ~45-59% of val/test users never seen in train; blending hides real limitations |
| `SAMPLE_FRACTION` toggle in eval cells | Validate full pipeline on a 2% sample first; flip to 1.0 for final numbers |

## Repo Structure

```
notebooks/
  01_data_acquisition_and_eda.ipynb        # Two-pass sampling, EDA, metadata merge
  02_build_interactions_and_splits.ipynb   # Labels, time split, neg sampling, candidate pools
  03_baseline_models.ipynb                 # Popularity + BM25, NDCG/MRR/Recall@10
  04_finetune_biencoder.ipynb              # Bi-encoder fine-tuning + FAISS index (Stage 1)
  05_train_cross_encoder_reranker.ipynb    # Cross-encoder re-ranker training (Stage 2)
  06_evaluation.ipynb                      # Full pipeline eval + latency benchmark
src/
  serving/       # FastAPI service (/rank, /retrieve) + Dockerfile
  eval/          # (reserved) shared metric functions for refactor
  data/ models/  # (reserved) pipeline + model wrappers
tests/           # Unit tests for ranking metrics
data/            # Parquet artifacts (git-ignored)
models/          # Model checkpoints (git-ignored)
```

## Setup

```bash
bash setup.sh
source .venv/bin/activate
jupyter notebook notebooks/
```

Select the **Python (reranker-project)** kernel. Run notebooks in order 01->06.

## Serving

After notebooks 04 and 05 have produced the models:

```bash
uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
# open http://localhost:8000/docs
```

See [`src/serving/README.md`](src/serving/README.md) for endpoints and Docker.

## Results

> Fill in with real numbers after full-scale evaluation (`SAMPLE_FRACTION=1.0`).
> Read them off notebook 06's headline table.

| Model | Split | Subset | NDCG@10 | MRR | Recall@10 |
|---|---|---|---|---|---|
| Popularity | test | warmstart | -- | -- | -- |
| BM25 | test | warmstart | -- | -- | -- |
| Bi-encoder | test | warmstart | -- | -- | -- |
| Cross-encoder | test | warmstart | -- | -- | -- |
| **Two-stage pipeline** | test | warmstart | -- | -- | -- |

## Status

- [x] 01 -- Data acquisition & EDA
- [x] 02 -- Interaction labeling + time-based split
- [x] 03 -- Baselines (popularity, BM25)
- [x] 04 -- Bi-encoder fine-tuning (Stage 1)
- [x] 05 -- Cross-encoder re-ranker (Stage 2)
- [x] 06 -- Full pipeline evaluation + latency benchmark
- [x] FastAPI serving + Docker

## Dataset

McAuley-Lab, *Amazon Reviews 2023*

```
@article{hou2024bridging,
  title={Bridging Language and Items for Retrieval and Recommendation},
  author={Hou, Yupeng and Li, Jiacheng and He, Zhankui and Yan, An and Chen, Xiusi and McAuley, Julian},
  journal={arXiv preprint arXiv:2403.03952},
  year={2024}
}
```
