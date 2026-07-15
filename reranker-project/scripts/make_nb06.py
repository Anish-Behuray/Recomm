import sys
sys.path.insert(0, ".")
from build_notebook import build_notebook

cells = [
("markdown", """\
# 06 — Full Pipeline Evaluation
### Fine-Tuned Search Re-Ranker

**Goal:** put everything together and compare, in one honest table:
1. **Popularity baseline** (notebook 03)
2. **BM25 baseline** (notebook 03)
3. **Bi-encoder only** — Stage 1 retrieval scores used directly (notebook 04)
4. **Cross-encoder only** — Stage 2 applied to all candidates (notebook 05)
5. **Full two-stage pipeline** — bi-encoder retrieves top-N, cross-encoder
   re-ranks only those N (the real production flow)

**Why the two-stage number is the one that matters:** in production you never
run the expensive cross-encoder on the full catalog. The bi-encoder narrows
thousands of items to a small candidate set; the cross-encoder re-ranks only
that set. This notebook measures that exact flow, so the headline number
reflects how the system would actually be deployed — not an idealized version
where the cross-encoder sees everything.
"""),

("markdown", "## 1. Setup — load models and data"),

("code", """\
import os
import time
import numpy as np
import pandas as pd
import torch
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder

PROJECT_DIR = os.path.abspath('..')
DATA_DIR    = os.path.join(PROJECT_DIR, 'data')
MODELS_DIR  = os.path.join(PROJECT_DIR, 'models')

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE)
"""),

("code", """\
val_candidates_df  = pd.read_parquet(os.path.join(DATA_DIR, 'val_candidates.parquet'))
test_candidates_df = pd.read_parquet(os.path.join(DATA_DIR, 'test_candidates.parquet'))
train_df           = pd.read_parquet(os.path.join(DATA_DIR, 'train_interactions.parquet'))
full_df            = pd.read_parquet(os.path.join(DATA_DIR, 'beauty_reviews_cleaned.parquet'))

biencoder  = SentenceTransformer(os.path.join(MODELS_DIR, 'biencoder_finetuned'), device=DEVICE)
crossencoder = CrossEncoder(os.path.join(MODELS_DIR, 'crossencoder_finetuned'), device=DEVICE)
print("Loaded bi-encoder and cross-encoder.")
"""),

("markdown", "## 2. Shared metric functions (identical across all notebooks)"),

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

("markdown", "## 3. Rebuild text + profiles + score functions"),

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

MAX_PROFILE_CHARS = 400
print(f"Item text: {len(item_text):,} | Profiles: {len(train_pos_by_user):,}")
"""),

("code", """\
# Precompute item embeddings for the bi-encoder score fn (candidate-pool eval).
_item_emb_cache = {}
def get_item_embedding(item_id):
    if item_id not in _item_emb_cache:
        txt = item_text.get(item_id, "")
        emb = biencoder.encode([txt], convert_to_numpy=True)[0].astype('float32')
        emb = emb / (np.linalg.norm(emb) + 1e-10)
        _item_emb_cache[item_id] = emb
    return _item_emb_cache[item_id]

_user_emb_cache = {}
def get_user_embedding(user_id):
    if user_id not in _user_emb_cache:
        txt = get_user_profile(user_id)
        if not txt:
            _user_emb_cache[user_id] = None
        else:
            emb = biencoder.encode([txt], convert_to_numpy=True)[0].astype('float32')
            _user_emb_cache[user_id] = emb / (np.linalg.norm(emb) + 1e-10)
    return _user_emb_cache[user_id]

def biencoder_score_fn(user_id, candidate_items):
    u = get_user_embedding(user_id)
    if u is None:
        return [0.0] * len(candidate_items)
    return [float(np.dot(u, get_item_embedding(it))) for it in candidate_items]

def crossencoder_score_fn(user_id, candidate_items):
    profile = get_user_profile(user_id)[:MAX_PROFILE_CHARS]
    if not profile:
        return [0.0] * len(candidate_items)
    pairs = [[profile, item_text.get(it, "")] for it in candidate_items]
    return list(crossencoder.predict(pairs, show_progress_bar=False))
"""),

("markdown", """\
## 4. The full two-stage pipeline score function

This is the real production flow:
1. **Bi-encoder** scores all candidates, keep the **top `RERANK_N`** (cheap).
2. **Cross-encoder** re-ranks only those `RERANK_N` (expensive but precise).
3. Candidates outside the top-`RERANK_N` keep their bi-encoder rank order,
   placed *below* the re-ranked ones — they were filtered out by Stage 1, so
   they can't jump ahead of Stage-2-scored items.

`RERANK_N` is the key tuning knob: larger = more accurate but slower (more
cross-encoder calls); smaller = faster but risks dropping the true item before
Stage 2 ever sees it. This is exactly the retrieval-depth tradeoff real
ranking teams tune.
"""),

("code", """\
RERANK_N = 20  # how many top bi-encoder candidates the cross-encoder re-ranks

def two_stage_score_fn(user_id, candidate_items):
    # Stage 1: bi-encoder scores
    bi_scores = biencoder_score_fn(user_id, candidate_items)

    # If cold-start (all tied), fall back to cross-encoder-only behavior,
    # which will also tie at 0 — honest, no fake signal.
    order = sorted(range(len(candidate_items)), key=lambda i: -bi_scores[i])
    top_idx    = order[:RERANK_N]
    rest_idx   = order[RERANK_N:]

    # Stage 2: cross-encoder re-ranks only the top RERANK_N
    top_items  = [candidate_items[i] for i in top_idx]
    ce_scores  = crossencoder_score_fn(user_id, top_items)

    # Assemble final scores: cross-encoder scores for the top set (shifted up
    # to guarantee they outrank the un-reranked remainder), bi-encoder order
    # preserved for the rest but pushed below.
    final = [0.0] * len(candidate_items)
    if ce_scores:
        base = max(ce_scores) - min(ce_scores) + 1.0
    else:
        base = 1.0
    for rank, i in enumerate(top_idx):
        final[i] = float(ce_scores[rank]) + base  # ensure above the rest
    for rank, i in enumerate(rest_idx):
        # decreasing, always below the re-ranked block
        final[i] = -(rank + 1)
    return final
"""),

("markdown", "## 5. Run all models on one sampling toggle"),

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
print("Evaluating bi-encoder only...")
val_bi = evaluate_ranking_fn(val_eval_df,  biencoder_score_fn)
test_bi = evaluate_ranking_fn(test_eval_df, biencoder_score_fn)

print("Evaluating cross-encoder only...")
val_ce = evaluate_ranking_fn(val_eval_df,  crossencoder_score_fn)
test_ce = evaluate_ranking_fn(test_eval_df, crossencoder_score_fn)

print("Evaluating full two-stage pipeline...")
val_2s = evaluate_ranking_fn(val_eval_df,  two_stage_score_fn)
test_2s = evaluate_ranking_fn(test_eval_df, two_stage_score_fn)

print()
print_results("Bi-encoder only  - TEST", test_bi)
print_results("Cross-encoder    - TEST", test_ce)
print_results("Two-stage pipeline - TEST", test_2s)
"""),

("markdown", "## 6. Assemble the full comparison table (all models, all notebooks)"),

("code", """\
# Load prior baseline + model result tables if present, so the final table
# has everything in one place. Missing files are skipped gracefully.
tables = []
for fname in ['baseline_results.parquet', 'biencoder_results.parquet', 'crossencoder_results.parquet']:
    p = os.path.join(DATA_DIR, fname)
    if os.path.exists(p):
        tables.append(pd.read_parquet(p))

def results_to_rows(model_name, val_r, test_r, frac):
    rows = []
    for split, r in [('val', val_r), ('test', test_r)]:
        for subset in ['warmstart', 'full']:
            m = r[subset]
            rows.append({'split': split, 'model': model_name,
                         'sample_fraction': frac, 'subset': subset, 'n': m['n'],
                         'ndcg@10': round(m['ndcg@10'],4), 'mrr': round(m['mrr'],4),
                         'recall@10': round(m['recall@10'],4)})
    return rows

pipeline_rows = (
    results_to_rows('biencoder_nb06',  val_bi, test_bi, SAMPLE_FRACTION) +
    results_to_rows('crossencoder_nb06', val_ce, test_ce, SAMPLE_FRACTION) +
    results_to_rows('two_stage',       val_2s, test_2s, SAMPLE_FRACTION)
)
tables.append(pd.DataFrame(pipeline_rows))

final_df = pd.concat(tables, ignore_index=True).drop_duplicates()
final_df.to_parquet(os.path.join(DATA_DIR, 'final_results.parquet'), index=False)
print("Saved final_results.parquet")
"""),

("code", """\
# Headline view: test set, warm-start rows, sorted by NDCG@10.
headline = final_df[(final_df['split']=='test') & (final_df['subset']=='warmstart')]
headline = headline.sort_values('ndcg@10', ascending=False)
headline[['model','sample_fraction','n','ndcg@10','mrr','recall@10']]
"""),

("markdown", """\
## 7. Latency benchmark (bi-encoder vs cross-encoder vs two-stage)

Ranking quality is only half the story — the two-stage architecture exists
because of the latency/accuracy tradeoff. We time each approach per query so
the tradeoff is visible in real numbers, not just asserted.
"""),

("code", """\
def benchmark(score_fn, df, n=200):
    rows = df.head(n)
    start = time.time()
    for _, row in rows.iterrows():
        score_fn(row['user_id'], list(row['candidate_items']))
    return (time.time() - start) / len(rows) * 1000  # ms/query

# Warm caches first so we measure steady-state, not first-call overhead.
_ = biencoder_score_fn(test_eval_df.iloc[0]['user_id'], list(test_eval_df.iloc[0]['candidate_items']))

bi_ms = benchmark(biencoder_score_fn, test_eval_df)
ce_ms = benchmark(crossencoder_score_fn, test_eval_df)
ts_ms = benchmark(two_stage_score_fn, test_eval_df)

print(f"Bi-encoder only:     {bi_ms:6.1f} ms/query")
print(f"Cross-encoder (100): {ce_ms:6.1f} ms/query")
print(f"Two-stage (top-{RERANK_N}):   {ts_ms:6.1f} ms/query")
print()
print("Interpretation: the two-stage pipeline should land between the two —")
print("more accurate than bi-encoder alone, cheaper than cross-encoding all 100.")
"""),

("markdown", """\
## Summary — the story this table tells

Read the headline table (section 6) top to bottom. The expected ordering on
**warm-start NDCG@10**:

`two_stage ≈ crossencoder > biencoder > bm25 > popularity`

- **Popularity → BM25:** adding any personalization signal helps.
- **BM25 → bi-encoder:** learned embeddings beat lexical matching.
- **bi-encoder → cross-encoder:** joint attention beats separate embeddings.
- **cross-encoder ≈ two-stage:** the two-stage pipeline recovers most of the
  cross-encoder's quality at a fraction of the latency (section 7) — which is
  the entire justification for the architecture.

If the ordering doesn't hold, that's a real finding to investigate and
report honestly, not something to hide — check training loss curves, profile
text quality, and `RERANK_N`.

**This is the resume-defining result:** a working two-stage retrieval +
re-ranking system, evaluated with proper ranking metrics, honest warm/cold
splits, and a latency/accuracy tradeoff measured in real numbers.
"""),
]

build_notebook(cells, "../notebooks/06_evaluation.ipynb")
