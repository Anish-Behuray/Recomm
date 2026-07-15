import sys
sys.path.insert(0, ".")
from build_notebook import build_notebook

cells = [
("markdown", """\
# 03 — Baselines: Popularity & BM25
### Fine-Tuned Search Re-Ranker

**Goal:** establish honest baseline numbers (popularity + BM25) to beat with
trained models. Reports warmstart-only (headline) and full-population
(secondary) metrics separately.

**Sampling toggle:** `SAMPLE_FRACTION = 0.02` for fast pipeline validation,
set to `1.0` for the final reportable run. Full-scale commented-out calls
are included below each sampled eval cell.
"""),

("markdown", "## 1. Setup"),

("code", """\
import os
import re
import time
import numpy as np
import pandas as pd

PROJECT_DIR = os.path.abspath('..')
DATA_DIR    = os.path.join(PROJECT_DIR, 'data')

train_df           = pd.read_parquet(os.path.join(DATA_DIR, 'train_interactions.parquet'))
val_candidates_df  = pd.read_parquet(os.path.join(DATA_DIR, 'val_candidates.parquet'))
test_candidates_df = pd.read_parquet(os.path.join(DATA_DIR, 'test_candidates.parquet'))
full_df            = pd.read_parquet(os.path.join(DATA_DIR, 'beauty_reviews_cleaned.parquet'))

print("Train:", train_df.shape)
print("Val:  ", val_candidates_df.shape)
print("Test: ", test_candidates_df.shape)
"""),

("markdown", "## 2. Shared ranking-metric functions (reused in notebooks 04 & 05)"),

("code", """\
def ndcg_at_k(ranked, true_item, k=10):
    if true_item not in ranked[:k]:
        return 0.0
    return 1.0 / np.log2(ranked.index(true_item) + 2)

def reciprocal_rank(ranked, true_item):
    if true_item not in ranked:
        return 0.0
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

("markdown", "## 3. Popularity baseline"),

("code", """\
item_popularity = train_df[train_df['label']==1]['item_id'].value_counts().to_dict()
print(f"Items with train interactions: {len(item_popularity):,}")

def popularity_score_fn(user_id, candidate_items):
    return [item_popularity.get(item, 0) for item in candidate_items]

val_pop_results  = evaluate_ranking_fn(val_candidates_df,  popularity_score_fn)
test_pop_results = evaluate_ranking_fn(test_candidates_df, popularity_score_fn)

print_results("Popularity - VAL",  val_pop_results)
print_results("Popularity - TEST", test_pop_results)
"""),

("markdown", """\
## 4. BM25 baseline

BM25 re-scoring the full 18K-item corpus per query is slow (~630ms/query →
8+ hours for 38K queries). Fixed with **per-user score caching**: same user
appears in multiple queries → call `bm25.get_scores()` once per user, reuse
for all their queries. Reduces calls from 38K → ~unique users (~5-10K).
"""),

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

print(f"Item text built for {len(item_text):,} items")
"""),

("code", """\
from rank_bm25 import BM25Okapi

def tokenize(text):
    if not isinstance(text, str): return []
    return re.findall(r"[a-z0-9]+", text.lower())

all_corpus_items  = list(item_text.keys())
tokenized_corpus  = [tokenize(item_text[it]) for it in all_corpus_items]

print("Building BM25 index...")
bm25 = BM25Okapi(tokenized_corpus)
item_to_corpus_idx = {item: i for i, item in enumerate(all_corpus_items)}
print(f"BM25 index: {len(all_corpus_items):,} items")
"""),

("code", """\
train_pos_by_user = (
    train_df[train_df['label']==1]
    .groupby('user_id')['item_id'].apply(list).to_dict()
)

_query_cache = {}
def get_query_tokens(user_id):
    if user_id not in _query_cache:
        items = train_pos_by_user.get(user_id, [])
        _query_cache[user_id] = tokenize(" ".join(item_text.get(it,"") for it in items))
    return _query_cache[user_id]

def bm25_score_fn(user_id, candidate_items):
    tokens = get_query_tokens(user_id)
    if not tokens:
        return [0.0] * len(candidate_items)
    if not hasattr(bm25_score_fn, '_cache'):
        bm25_score_fn._cache = {}
    if user_id not in bm25_score_fn._cache:
        bm25_score_fn._cache[user_id] = bm25.get_scores(tokens)
    full_scores = bm25_score_fn._cache[user_id]
    return [full_scores[item_to_corpus_idx[it]] if it in item_to_corpus_idx else 0.0
            for it in candidate_items]
"""),

("code", """\
# --- SAMPLING TOGGLE ---
# Set SAMPLE_FRACTION = 1.0 for the final reportable run.
SAMPLE_FRACTION = 0.02
SAMPLE_SEED     = 42

if SAMPLE_FRACTION < 1.0:
    val_eval_df  = val_candidates_df.sample(frac=SAMPLE_FRACTION, random_state=SAMPLE_SEED)
    test_eval_df = test_candidates_df.sample(frac=SAMPLE_FRACTION, random_state=SAMPLE_SEED)
    print(f"PIPELINE VALIDATION: {SAMPLE_FRACTION*100:.0f}% sample — NOT for final reporting.")
else:
    val_eval_df  = val_candidates_df
    test_eval_df = test_candidates_df
    print("FULL SCALE RUN — results are final and reportable.")

print(f"Val: {len(val_eval_df):,} queries | Test: {len(test_eval_df):,} queries")
"""),

("code", """\
print(f"Running BM25 on VAL ({len(val_eval_df):,} queries)...")
val_bm25_results  = evaluate_ranking_fn(val_eval_df,  bm25_score_fn)
print(f"Running BM25 on TEST ({len(test_eval_df):,} queries)...")
test_bm25_results = evaluate_ranking_fn(test_eval_df, bm25_score_fn)

print()
print_results(f"BM25 - VAL  (frac={SAMPLE_FRACTION})", val_bm25_results)
print_results(f"BM25 - TEST (frac={SAMPLE_FRACTION})", test_bm25_results)

if SAMPLE_FRACTION < 1.0:
    print("\\nNOTE: sampled run — re-run with SAMPLE_FRACTION=1.0 for final numbers.")

# ── FULL-SCALE VERSION (uncomment when ready) ──────────────────────────
# bm25_score_fn._cache = {}  # clear cache before full run
# val_bm25_results  = evaluate_ranking_fn(val_candidates_df,  bm25_score_fn)
# test_bm25_results = evaluate_ranking_fn(test_candidates_df, bm25_score_fn)
# print_results("BM25 - VAL  (FULL)", val_bm25_results)
# print_results("BM25 - TEST (FULL)", test_bm25_results)
# ───────────────────────────────────────────────────────────────────────
"""),

("markdown", "## 5. Save comparison table"),

("code", """\
rows = []
for split, pop_r, bm25_r in [('val', val_pop_results, val_bm25_results),
                               ('test', test_pop_results, test_bm25_results)]:
    for model, r, frac in [('popularity', pop_r, 1.0), ('bm25', bm25_r, SAMPLE_FRACTION)]:
        for subset in ['warmstart', 'full']:
            m = r[subset]
            rows.append({'split': split, 'model': model, 'sample_fraction': frac,
                         'subset': subset, 'n': m['n'],
                         'ndcg@10': round(m['ndcg@10'], 4),
                         'mrr': round(m['mrr'], 4),
                         'recall@10': round(m['recall@10'], 4)})

comparison_df = pd.DataFrame(rows)
comparison_df.to_parquet(os.path.join(DATA_DIR, 'baseline_results.parquet'), index=False)
print("Saved baseline_results.parquet")
comparison_df
"""),
]

build_notebook(cells, "../notebooks/03_baseline_models.ipynb")
