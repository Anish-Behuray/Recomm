import sys
sys.path.insert(0, ".")
from build_notebook import build_notebook

cells = [
("markdown", """\
# 05 — Cross-Encoder Re-Ranker (Stage 2)
### Fine-Tuned Search Re-Ranker

**Goal:** train a cross-encoder that takes a `(user_profile, item)` pair as a
**single joint input** and outputs a relevance score directly. This is
**Stage 2 (re-ranking)** — it re-scores the candidates that Stage 1 (the
bi-encoder + FAISS) retrieves.

**Bi-encoder vs cross-encoder — the core distinction (interview-critical):**
- The **bi-encoder** encodes user and item *separately* into fixed vectors,
  then compares with cosine similarity. Fast (embeddings can be pre-computed
  and indexed in FAISS), but the two sides never "see" each other during
  encoding.
- The **cross-encoder** feeds user text and item text *together* through the
  transformer, so every token of the user profile can attend to every token
  of the item. More accurate, but far more expensive — you can't pre-compute
  it, so it only runs on the small candidate set the bi-encoder already
  narrowed down.

This asymmetry is exactly *why* the two-stage architecture exists: cheap
bi-encoder for wide retrieval, expensive cross-encoder for precise re-ranking
of the top candidates only.

**Training data:** the labeled `train_interactions.parquet` from notebook 02
(positives + 1:4 sampled negatives) — the cross-encoder learns to score
positive pairs high and negative pairs low.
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

("markdown", "## 2. Shared metric functions (identical to notebooks 03 & 04)"),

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

("markdown", "## 3. Build item text & user profile text (same construction as nb04)"),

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

print(f"Item text: {len(item_text):,} items | User profiles: {len(train_pos_by_user):,} users")
"""),

("markdown", """\
## 4. Build training examples for the cross-encoder

The `CrossEncoder` API takes `InputExample(texts=[text_a, text_b], label=y)`
where `y` is the relevance label (1 = positive interaction, 0 = negative).
Here `text_a` = user profile, `text_b` = item text. We use the labeled rows
directly from notebook 02 (positives + 1:4 sampled negatives).

**Truncation note:** user profiles can get long (many concatenated item
titles). We cap profile length in characters to keep the joint input within
the model's token limit and training fast — a real, tunable preprocessing
decision worth being able to explain.
"""),

("code", """\
from sentence_transformers import InputExample

MAX_PROFILE_CHARS = 400   # cap long user profiles to control token length

train_examples = []
skipped = 0

for _, row in train_df.iterrows():
    u_text = get_user_profile(row['user_id'])[:MAX_PROFILE_CHARS]
    i_text = item_text.get(row['item_id'], "")
    if not u_text or not i_text:
        skipped += 1
        continue
    train_examples.append(InputExample(texts=[u_text, i_text], label=float(row['label'])))

print(f"Cross-encoder training examples: {len(train_examples):,} (skipped {skipped:,})")
pos = sum(1 for e in train_examples if e.label == 1.0)
print(f"  positives: {pos:,} | negatives: {len(train_examples)-pos:,}")
"""),

("markdown", """\
## 5. Train the cross-encoder

Starting from `cross-encoder/ms-marco-MiniLM-L-6-v2` — a cross-encoder
pretrained for passage ranking, a strong, standard starting point that we
fine-tune on our interaction data.

We use a small number of epochs and a probe-timing check first (same
defensive pattern as nb04) to avoid committing to a long run blind.
"""),

("code", """\
from sentence_transformers import CrossEncoder
from torch.utils.data import DataLoader

BASE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
BATCH_SIZE = 32
N_EPOCHS   = 2

model = CrossEncoder(BASE_MODEL, num_labels=1, device=DEVICE)
print(f"Base model: {BASE_MODEL}")
"""),

("code", """\
train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=BATCH_SIZE)
n_steps_per_epoch = len(train_dataloader)
total_steps = n_steps_per_epoch * N_EPOCHS
print(f"Batches/epoch: {n_steps_per_epoch:,} | Total steps: {total_steps:,}")
"""),

("code", """\
# Time estimate on a small probe subset before the real run.
_probe_examples  = train_examples[:BATCH_SIZE * 10]
_probe_model     = CrossEncoder(BASE_MODEL, num_labels=1, device=DEVICE)
_probe_loader    = DataLoader(_probe_examples, shuffle=True, batch_size=BATCH_SIZE)

start = time.time()
_probe_model.fit(train_dataloader=_probe_loader, epochs=1, show_progress_bar=False, warmup_steps=0)
elapsed  = time.time() - start
per_step = elapsed / len(_probe_loader)
print(f"{len(_probe_loader)} probe steps: {elapsed:.1f}s ({per_step:.2f}s/step)")
print(f"Estimated full training time: {per_step*total_steps/60:.1f} minutes")
print("Adjust BATCH_SIZE / N_EPOCHS above if too long.")

del _probe_model, _probe_loader
"""),

("code", """\
print(f"Training cross-encoder: {N_EPOCHS} epochs, {n_steps_per_epoch:,} steps/epoch...")
start = time.time()

model.fit(
    train_dataloader=train_dataloader,
    epochs=N_EPOCHS,
    warmup_steps=int(0.1 * total_steps),
    show_progress_bar=True,
)

print(f"Training complete in {(time.time()-start)/60:.1f} minutes")
"""),

("code", """\
save_path = os.path.join(MODELS_DIR, 'crossencoder_finetuned')
model.save(save_path)
print(f"Saved cross-encoder → {save_path}")
"""),

("markdown", """\
## 6. Evaluate the cross-encoder on candidate pools

The cross-encoder scores each `(user_profile, candidate_item)` pair. Because
it runs the full transformer per pair, we batch all 100 candidates of a query
into a single `model.predict()` call for efficiency.

Cold-start users (empty profile) get tied 0 scores — same honest treatment as
the baselines and bi-encoder.
"""),

("code", """\
def crossencoder_score_fn(user_id, candidate_items):
    profile = get_user_profile(user_id)[:MAX_PROFILE_CHARS]
    if not profile:
        return [0.0] * len(candidate_items)
    pairs = [[profile, item_text.get(it, "")] for it in candidate_items]
    scores = model.predict(pairs, show_progress_bar=False)
    return list(scores)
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
print("Evaluating cross-encoder on VAL...")
val_ce_results  = evaluate_ranking_fn(val_eval_df,  crossencoder_score_fn)
print("Evaluating cross-encoder on TEST...")
test_ce_results = evaluate_ranking_fn(test_eval_df, crossencoder_score_fn)

print()
print_results(f"Cross-encoder - VAL  (frac={SAMPLE_FRACTION})", val_ce_results)
print_results(f"Cross-encoder - TEST (frac={SAMPLE_FRACTION})", test_ce_results)

if SAMPLE_FRACTION < 1.0:
    print("\\nNOTE: sampled run — re-run with SAMPLE_FRACTION=1.0 for final numbers.")

# ── FULL-SCALE VERSION (uncomment when ready) ──────────────────────────
# val_ce_results  = evaluate_ranking_fn(val_candidates_df,  crossencoder_score_fn)
# test_ce_results = evaluate_ranking_fn(test_candidates_df, crossencoder_score_fn)
# print_results("Cross-encoder - VAL  (FULL)", val_ce_results)
# print_results("Cross-encoder - TEST (FULL)", test_ce_results)
# ───────────────────────────────────────────────────────────────────────
"""),

("markdown", "## 7. Save results"),

("code", """\
ce_rows = []
for split, r in [('val', val_ce_results), ('test', test_ce_results)]:
    for subset in ['warmstart', 'full']:
        m = r[subset]
        ce_rows.append({'split': split, 'model': 'crossencoder',
                        'sample_fraction': SAMPLE_FRACTION, 'subset': subset,
                        'n': m['n'], 'ndcg@10': round(m['ndcg@10'],4),
                        'mrr': round(m['mrr'],4), 'recall@10': round(m['recall@10'],4)})

ce_df = pd.DataFrame(ce_rows)
ce_df.to_parquet(os.path.join(DATA_DIR, 'crossencoder_results.parquet'), index=False)
print("Saved crossencoder_results.parquet")
ce_df
"""),

("markdown", """\
## Summary
- Fine-tuned `ms-marco-MiniLM-L-6-v2` cross-encoder on labeled (user, item) pairs
- Scores each candidate by joint attention over user + item text — more precise
  than the bi-encoder's separate-embedding cosine similarity
- Expected to beat the bi-encoder on warm-start rows (the whole point of Stage 2)
- Runs only on candidate pools, never the full catalog — that's why the
  expensive cross-encoder is affordable in production

**Next (notebook 06):** full two-stage pipeline evaluation — bi-encoder
retrieval feeding cross-encoder re-ranking — vs each baseline, all in one table.
"""),
]

build_notebook(cells, "../notebooks/05_train_cross_encoder_reranker.ipynb")
