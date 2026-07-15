"""
FastAPI serving layer for the two-stage re-ranker.

Exposes:
  GET  /health          - liveness check
  POST /rank            - full two-stage ranking for a user over a candidate set
  POST /retrieve        - Stage 1 only: bi-encoder + FAISS top-K retrieval

Run locally:
    cd src/serving
    uvicorn app:app --host 0.0.0.0 --port 8000

The service loads artifacts produced by the notebooks:
  models/biencoder_finetuned/      (SentenceTransformer)
  models/crossencoder_finetuned/   (CrossEncoder)
  models/item_index.faiss          (FAISS IndexFlatIP)
  models/item_ids.npy              (array aligning FAISS rows -> item IDs)
  data/beauty_reviews_cleaned.parquet   (item text)
  data/train_interactions.parquet       (user profiles)
"""
import os
import numpy as np
import pandas as pd
import faiss
import torch
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer, CrossEncoder

# ----------------------------------------------------------------------------
# Paths — resolve relative to repo root regardless of where uvicorn is launched
# ----------------------------------------------------------------------------
THIS_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
MODELS_DIR  = os.path.join(PROJECT_DIR, "models")
DATA_DIR    = os.path.join(PROJECT_DIR, "data")

MAX_PROFILE_CHARS = 400
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Holds everything loaded at startup.
STATE = {}


def _build_item_text(row):
    title = row["item_title"] if isinstance(row["item_title"], str) else ""
    desc = row["item_description"]
    if isinstance(desc, (list, np.ndarray)):
        desc = " ".join(str(d) for d in desc)
    elif not isinstance(desc, str):
        desc = ""
    return f"{title} {desc}".strip()


def load_artifacts():
    """Load models + data once at startup."""
    biencoder = SentenceTransformer(os.path.join(MODELS_DIR, "biencoder_finetuned"), device=DEVICE)
    crossencoder = CrossEncoder(os.path.join(MODELS_DIR, "crossencoder_finetuned"), device=DEVICE)

    index = faiss.read_index(os.path.join(MODELS_DIR, "item_index.faiss"))
    item_ids = np.load(os.path.join(MODELS_DIR, "item_ids.npy"), allow_pickle=True)

    full_df = pd.read_parquet(os.path.join(DATA_DIR, "beauty_reviews_cleaned.parquet"))
    item_text = {}
    for _, row in full_df[["parent_asin", "item_title", "item_description"]].drop_duplicates("parent_asin").iterrows():
        item_text[row["parent_asin"]] = _build_item_text(row)

    train_df = pd.read_parquet(os.path.join(DATA_DIR, "train_interactions.parquet"))
    train_pos_by_user = (
        train_df[train_df["label"] == 1]
        .groupby("user_id")["item_id"].apply(list).to_dict()
    )

    STATE.update({
        "biencoder": biencoder,
        "crossencoder": crossencoder,
        "index": index,
        "item_ids": item_ids,
        "item_text": item_text,
        "train_pos_by_user": train_pos_by_user,
        "profile_cache": {},
    })


def get_user_profile(user_id: str) -> str:
    cache = STATE["profile_cache"]
    if user_id not in cache:
        items = STATE["train_pos_by_user"].get(user_id, [])
        titles = [STATE["item_text"].get(it, "") for it in items]
        cache[user_id] = " | ".join(t for t in titles if t)
    return cache[user_id]


def user_embedding(user_id: str):
    profile = get_user_profile(user_id)
    if not profile:
        return None
    emb = STATE["biencoder"].encode([profile], convert_to_numpy=True)[0].astype("float32")
    faiss.normalize_L2(emb.reshape(1, -1))
    return emb / (np.linalg.norm(emb) + 1e-10)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts()
    yield
    STATE.clear()


app = FastAPI(
    title="Two-Stage Re-Ranker",
    description="Bi-encoder retrieval + cross-encoder re-ranking service",
    version="1.0.0",
    lifespan=lifespan,
)


# ----------------------------------------------------------------------------
# Request / response schemas
# ----------------------------------------------------------------------------
class RankRequest(BaseModel):
    user_id: str = Field(..., description="User ID to rank items for")
    candidate_items: list[str] = Field(..., description="Candidate item IDs to rank")
    rerank_n: int = Field(20, description="How many top bi-encoder candidates the cross-encoder re-ranks")


class RetrieveRequest(BaseModel):
    user_id: str
    top_k: int = Field(20, description="Number of items to retrieve from the full catalog")


class RankedItem(BaseModel):
    item_id: str
    score: float
    stage: str  # "reranked" or "retrieved"


@app.get("/health")
def health():
    return {"status": "ok", "device": DEVICE, "n_items": int(STATE["index"].ntotal) if "index" in STATE else 0}


@app.post("/retrieve", response_model=list[RankedItem])
def retrieve(req: RetrieveRequest):
    """Stage 1 only: bi-encoder + FAISS top-K retrieval from the full catalog."""
    u = user_embedding(req.user_id)
    if u is None:
        raise HTTPException(status_code=404, detail=f"No profile for user {req.user_id} (cold-start).")
    scores, idxs = STATE["index"].search(u.reshape(1, -1).astype("float32"), req.top_k)
    out = []
    for score, idx in zip(scores[0], idxs[0]):
        out.append(RankedItem(item_id=str(STATE["item_ids"][idx]), score=float(score), stage="retrieved"))
    return out


@app.post("/rank", response_model=list[RankedItem])
def rank(req: RankRequest):
    """
    Full two-stage ranking over a provided candidate set:
      Stage 1 (bi-encoder) narrows to top rerank_n,
      Stage 2 (cross-encoder) re-ranks those precisely.
    """
    if not req.candidate_items:
        raise HTTPException(status_code=400, detail="candidate_items must not be empty.")

    profile = get_user_profile(req.user_id)
    item_text = STATE["item_text"]

    # Cold-start: no profile -> return candidates in original order, score 0.
    if not profile:
        return [RankedItem(item_id=it, score=0.0, stage="retrieved") for it in req.candidate_items]

    # Stage 1: bi-encoder scores
    u = user_embedding(req.user_id)
    bi_scores = []
    for it in req.candidate_items:
        txt = item_text.get(it, "")
        emb = STATE["biencoder"].encode([txt], convert_to_numpy=True)[0].astype("float32")
        emb = emb / (np.linalg.norm(emb) + 1e-10)
        bi_scores.append(float(np.dot(u, emb)))

    order = sorted(range(len(req.candidate_items)), key=lambda i: -bi_scores[i])
    top_idx = order[: req.rerank_n]
    rest_idx = order[req.rerank_n:]

    # Stage 2: cross-encoder re-ranks the top set
    profile_trunc = profile[:MAX_PROFILE_CHARS]
    pairs = [[profile_trunc, item_text.get(req.candidate_items[i], "")] for i in top_idx]
    ce_scores = STATE["crossencoder"].predict(pairs, show_progress_bar=False) if pairs else []

    results = []
    for rank_pos, i in enumerate(top_idx):
        results.append(RankedItem(item_id=req.candidate_items[i],
                                  score=float(ce_scores[rank_pos]), stage="reranked"))
    for rank_pos, i in enumerate(rest_idx):
        results.append(RankedItem(item_id=req.candidate_items[i],
                                  score=float(bi_scores[i]), stage="retrieved"))

    # reranked block sorted by CE score, then the retrieved remainder
    reranked = sorted([r for r in results if r.stage == "reranked"], key=lambda r: -r.score)
    retrieved = sorted([r for r in results if r.stage == "retrieved"], key=lambda r: -r.score)
    return reranked + retrieved
