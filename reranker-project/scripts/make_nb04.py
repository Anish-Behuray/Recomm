import sys
sys.path.insert(0, ".")
from build_notebook import build_notebook

cells = [
("markdown", """\
# 04 — Bi-Encoder Fine-Tuning (Stage 1: Retrieval)
### Fine-Tuned Search Re-Ranker

**Goal:** fine-tune a Sentence-Transformers bi-encoder so user and item
embeddings land in the same vector space, where cosine similarity reflects
real preference. This is Stage 1 (retrieval) of the two-stage pipeline.

**User representation:** concatenated titles of train-period positive items —
a simple, explainable way to bootstrap a shared encoder without a dedicated
user tower.

**Training:** `MultipleNegativesRankingLoss` with in-batch negatives — more
sample-efficient than explicit 1:4 sampling (used in notebook 02 for eval
pools, not here).
"""),

("markdown", "## 1. Setup"),

("code", """\
import os
import copy
import time
import numpy as np
import pandas as pd
import torch

PROJECT_DIR = os.path.abspath('..')
DATA_DIR    = os.path.join(PROJECT_DIR, 'data')
MODELS_DIR  = os.path.join(PROJECT_DIR, 'models')
os.makedirs(MODELS_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE)
if DEVICE == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
"""),

("code", """\
train_df           = pd.read_parquet(os.path.join(DATA_DIR, 'train_interactions.parquet'))
val_candidates_df  = pd.read_parquet(os.path.join(DATA_DIR, 'val_candidates.parquet'))
test_candidates_df = pd.read_parquet(os.path.join(DATA_DIR, 'test_candidates.parquet'))
full_df            = pd.read_parquet(os.path.join(DATA_DIR, 'beauty_reviews_cleaned.parquet'))

print("Train:", train_df.shape, "| Val:", val_candidates_df.shape, "| Test:", test_candidates_df.shape)
"""),

("markdown", "## 2. Shared metric functions (identical to notebook 03)"),

("code", """\
def ndcg_at_k(ranked, true_item, k=10):
    if true_item not in ranked[:k]: return 0.0
    return 1.0 / np.log2(ranked.index(true_item) + 2)

def reciprocal_rank(ranked, true_item):
    if true_item not in ranked: return 0.0
    return 1.0 / (ranked.index(true_item) + 1)

def recall_at_k(ranked, true_item, k=10):
    return 1.0 if true_item in ranked[:k] else 0.0

def evaluate_ranking_fn(candidates_df, score_fn, k=10):
    ndcgs, rrs, recalls, warm_flags = [], [], [], []
    for _, row in candidates_df.iterrows():
        candidates = list(row['candidate_items'])
        scores     = score_fn(row['user_id'], candidates)
        ranked     = [item for item, _ in sorted(zip(candidates, scores), key=lambda x: -x[1])]
        ndcgs.append(ndcg_at_k(ranked, row['true_item_id'], k))
        rrs.append(reciprocal_rank(ranked, row['true_item_id']))
        recalls.append(recall_at_k(ranked, row['true_item_id'], k))
        warm_flags.append(bool(row['is_warmstart']))
    ndcgs, rrs, recalls, warm_flags = map(np.array, (ndcgs, rrs, recalls, warm_flags))

    def summarize(mask):
        n = int(mask.sum())
        if n == 0:
            return {'n': 0, 'ndcg@10': float('nan'), 'mrr': float('nan'), 'recall@10': float('nan')}
        return {'n': n, 'ndcg@10': float(ndcgs[mask].mean()),
                'mrr': float(rrs[mask].mean()), 'recall@10': float(recalls[mask].mean())}

    return {'warmstart': summarize(warm_flags),
            'full':      summarize(np.ones_like(warm_flags, dtype=bool))}

def print_results(name, results):
    print(f"--- {name} ---")
    for sname, m in results.items():
        print(f"  {sname:10s}  n={m['n']:>6,}  NDCG@10={m['ndcg@10']:.4f}  "
              f"MRR={m['mrr']:.4f}  Recall@10={m['recall@10']:.4f}")
"""),

("markdown", "## 3. Build item text & user profile text"),

("code", """\
def build_item_text(row):
    title = row['item_title'] if isinstance(row['item_title'], str) else ""
    desc  = row['item_description']
    if isinstance(desc, (list, np.ndarray)):
        desc = " ".join(str(d) for d in desc)
    elif not isinstance(desc, str):
        desc = ""
    return f"{title} {desc}".strip()

item_text = {}
for _, row in full_df[['parent_asin','item_title','item_description']].drop_duplicates('parent_asin').iterrows():
    item_text[row['parent_asin']] = build_item_text(row)
print(f"Item text: {len(item_text):,} items")
"""),

("code", """\
train_pos_by_user = (
    train_df[train_df['label']==1]
    .groupby('user_id')['item_id'].apply(list).to_dict()
)

_profile_cache = {}
def get_user_profile(user_id):
    if user_id not in _profile_cache:
        titles = [item_text.get(it,"") for it in train_pos_by_user.get(user_id, [])]
        _profile_cache[user_id] = " | ".join(t for t in titles if t)
    return _profile_cache[user_id]

# Sanity check
for u in list(train_pos_by_user.keys())[:2]:
    print(f"{u}: {get_user_profile(u)[:120]}...")
"""),

("markdown", "## 4. Build (user_profile, positive_item) training pairs"),

("code", """\
from sentence_transformers import InputExample

train_positives = train_df[train_df['label']==1]
training_pairs  = []
skipped         = 0

for _, row in train_positives.iterrows():
    u_text = get_user_profile(row['user_id'])
    i_text = item_text.get(row['item_id'], "")
    if not u_text or not i_text:
        skipped += 1
        continue
    training_pairs.append(InputExample(texts=[u_text, i_text]))

print(f"Training pairs: {len(training_pairs):,} (skipped {skipped:,} empty profiles/text)")
"""),

("markdown", """\
## 5. Fine-tune the bi-encoder

Starting from `all-MiniLM-L6-v2` (384-dim, fast, strong quality-speed ratio).
This is **genuine fine-tuning** — model weights update on our data — not
just calling `.encode()` off-the-shelf on a pretrained checkpoint.
"""),

("code", """\
from sentence_transformers import SentenceTransformer, losses
from torch.utils.data import DataLoader

BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 64
N_EPOCHS   = 3

model = SentenceTransformer(BASE_MODEL, device=DEVICE)
print(f"Base model: {BASE_MODEL}")
print(f"Embedding dim: {model.get_sentence_embedding_dimension()}")
"""),

("code", """\
train_dataloader   = DataLoader(training_pairs, shuffle=True, batch_size=BATCH_SIZE)
train_loss         = losses.MultipleNegativesRankingLoss(model)
n_steps_per_epoch  = len(train_dataloader)
total_steps        = n_steps_per_epoch * N_EPOCHS

print(f"Batches/epoch: {n_steps_per_epoch:,} | Total steps: {total_steps:,}")
"""),

("code", """\
# Time estimate: probe 5 batches before committing to the full run.
_probe = copy.deepcopy(model)
_ploss = losses.MultipleNegativesRankingLoss(_probe)
_pload = DataLoader(training_pairs[:BATCH_SIZE*5], shuffle=True, batch_size=BATCH_SIZE)

start = time.time()
_probe.fit(train_objectives=[(_pload, _ploss)], epochs=1, show_progress_bar=False)
elapsed    = time.time() - start
per_step   = elapsed / len(_pload)
est_mins   = per_step * total_steps / 60

print(f"{len(_pload)} probe steps: {elapsed:.1f}s ({per_step:.2f}s/step)")
print(f"Estimated full training time: {est_mins:.1f} minutes")
print("Adjust BATCH_SIZE or N_EPOCHS above if estimate is too long.")

del _probe, _ploss, _pload
"""),

("code", """\
print(f"Training: {N_EPOCHS} epochs, {n_steps_per_epoch:,} steps/epoch...")
start = time.time()

model.fit(
    train_objectives=[(train_dataloader, train_loss)],
    epochs=N_EPOCHS,
    warmup_steps=int(0.1 * total_steps),
    show_progress_bar=True,
)

print(f"Training complete in {(time.time()-start)/60:.1f} minutes")
"""),

("code", """\
save_path = os.path.join(MODELS_DIR, 'biencoder_finetuned')
model.save(save_path)
print(f"Saved fine-tuned model → {save_path}")
"""),

("markdown", """\
## 6. Build FAISS item index

Embed all ~18K items once, build a FAISS `IndexFlatIP` over L2-normalized
embeddings for cosine similarity via inner product.

**Why FAISS over brute-force cosine:** brute-force is fine at 100 candidates
(eval), but Stage 1 retrieval at scale needs to search the full 18K-item
catalog for each user query — FAISS makes that sub-millisecond even at
hundreds of thousands of items.
"""),

("code", """\
import faiss

all_item_ids   = list(item_text.keys())
all_item_texts = [item_text[i] for i in all_item_ids]

print(f"Embedding {len(all_item_ids):,} items...")
item_embeddings = model.encode(all_item_texts, batch_size=128,
                                show_progress_bar=True, convert_to_numpy=True).astype('float32')
faiss.normalize_L2(item_embeddings)

index          = faiss.IndexFlatIP(item_embeddings.shape[1])
index.add(item_embeddings)
item_id_to_idx = {iid: i for i, iid in enumerate(all_item_ids)}

print(f"FAISS index: {index.ntotal:,} items, dim={item_embeddings.shape[1]}")
"""),

("code", """\
# Save index and item-ID mapping for the FastAPI serving layer (notebook 06)
faiss.write_index(index, os.path.join(MODELS_DIR, 'item_index.faiss'))
np.save(os.path.join(MODELS_DIR, 'item_ids.npy'), np.array(all_item_ids))
print("Saved item_index.faiss and item_ids.npy")
"""),

("markdown", "## 7. Evaluate bi-encoder on candidate pools"),

("code", """\
_user_emb_cache = {}

def get_user_embedding(user_id):
    if user_id not in _user_emb_cache:
        text = get_user_profile(user_id)
        if not text:
            _user_emb_cache[user_id] = None
        else:
            emb = model.encode([text], convert_to_numpy=True)[0].astype('float32')
            emb = emb / (np.linalg.norm(emb) + 1e-10)
            _user_emb_cache[user_id] = emb
    return _user_emb_cache[user_id]

def biencoder_score_fn(user_id, candidate_items):
    user_emb = get_user_embedding(user_id)
    if user_emb is None:
        return [0.0] * len(candidate_items)
    return [
        float(np.dot(user_emb, item_embeddings[item_id_to_idx[it]]))
        if it in item_id_to_idx else 0.0
        for it in candidate_items
    ]
"""),

("code", """\
# --- SAMPLING TOGGLE ---
SAMPLE_FRACTION = 0.02   # set to 1.0 for the final reportable run
SAMPLE_SEED     = 42

if SAMPLE_FRACTION < 1.0:
    val_eval_df  = val_candidates_df.sample(frac=SAMPLE_FRACTION, random_state=SAMPLE_SEED)
    test_eval_df = test_candidates_df.sample(frac=SAMPLE_FRACTION, random_state=SAMPLE_SEED)
    print(f"PIPELINE VALIDATION: {SAMPLE_FRACTION*100:.0f}% sample.")
else:
    val_eval_df, test_eval_df = val_candidates_df, test_candidates_df
    print("FULL SCALE RUN.")

print(f"Val: {len(val_eval_df):,} | Test: {len(test_eval_df):,}")
"""),

("code", """\
print("Evaluating bi-encoder on VAL...")
val_bi_results  = evaluate_ranking_fn(val_eval_df,  biencoder_score_fn)
print("Evaluating bi-encoder on TEST...")
test_bi_results = evaluate_ranking_fn(test_eval_df, biencoder_score_fn)

print()
print_results(f"Bi-encoder - VAL  (frac={SAMPLE_FRACTION})", val_bi_results)
print_results(f"Bi-encoder - TEST (frac={SAMPLE_FRACTION})", test_bi_results)

if SAMPLE_FRACTION < 1.0:
    print("\\nNOTE: sampled run — re-run with SAMPLE_FRACTION=1.0 for final numbers.")

# ── FULL-SCALE VERSION (uncomment when ready) ──────────────────────────
# _user_emb_cache.clear()
# val_bi_results  = evaluate_ranking_fn(val_candidates_df,  biencoder_score_fn)
# test_bi_results = evaluate_ranking_fn(test_candidates_df, biencoder_score_fn)
# print_results("Bi-encoder - VAL  (FULL)", val_bi_results)
# print_results("Bi-encoder - TEST (FULL)", test_bi_results)
# ───────────────────────────────────────────────────────────────────────
"""),

("markdown", "## 8. Compare against baselines"),

("code", """\
baseline_df = pd.read_parquet(os.path.join(DATA_DIR, 'baseline_results.parquet'))

bi_rows = []
for split, r in [('val', val_bi_results), ('test', test_bi_results)]:
    for subset in ['warmstart', 'full']:
        m = r[subset]
        bi_rows.append({'split': split, 'model': 'biencoder',
                        'sample_fraction': SAMPLE_FRACTION, 'subset': subset,
                        'n': m['n'], 'ndcg@10': round(m['ndcg@10'],4),
                        'mrr': round(m['mrr'],4), 'recall@10': round(m['recall@10'],4)})

bi_df = pd.DataFrame(bi_rows)
bi_df.to_parquet(os.path.join(DATA_DIR, 'biencoder_results.parquet'), index=False)

pd.concat([baseline_df, bi_df], ignore_index=True).sort_values(['split','subset','model'])
"""),

("markdown", """\
## Summary
- Fine-tuned `all-MiniLM-L6-v2` with `MultipleNegativesRankingLoss` (in-batch negatives)
- FAISS `IndexFlatIP` index over L2-normalized embeddings for cosine-via-dot-product retrieval
- Bi-encoder should beat popularity and BM25 on **warm-start rows** (headline metric)
- Cold-start rows expected to stay hard — no profile text, no learned signal

**Next (notebook 05):** cross-encoder re-ranker — Stage 2 of the pipeline.
"""),
]

build_notebook(cells, "../notebooks/04_finetune_biencoder.ipynb")
