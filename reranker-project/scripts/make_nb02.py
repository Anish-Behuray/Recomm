import sys
sys.path.insert(0, ".")
from build_notebook import build_notebook

cells = [
("markdown", """\
# 02 — Interaction Labeling & Time-Based Split
### Fine-Tuned Search Re-Ranker

**Goal:** turn cleaned reviews into labeled (user, item, label, timestamp)
interactions, build negative samples, apply a time-based split, and create
100-item candidate pools for evaluation.

**Interview-ready design decisions documented inline throughout.**
"""),

("markdown", "## 1. Setup"),

("code", """\
import os
import numpy as np
import pandas as pd

PROJECT_DIR = os.path.abspath('..')
DATA_DIR    = os.path.join(PROJECT_DIR, 'data')

df = pd.read_parquet(os.path.join(DATA_DIR, 'beauty_reviews_cleaned.parquet'))
print("Loaded:", df.shape)
df.head(2)
"""),

("markdown", """\
## 2. Label positives & time-based split

**Positive label:** rating >= 4 (genuine preference signal).
Rating 3 is excluded — ambiguous signal, better to drop than mislabel.

**Time-based split (not random):** production systems predict the future from
the past. A random split leaks future interactions into training and inflates
eval metrics in a way that won't hold up in deployment.
- Train: earliest 60% of positive interactions by timestamp
- Val:   next 20%
- Test:  most recent 20%
"""),

("code", """\
df['date'] = pd.to_datetime(df['timestamp'], unit='ms')

positives = df[df['rating'] >= 4].sort_values('timestamp').reset_index(drop=True)
n = len(positives)
train_end = int(n * 0.60)
val_end   = int(n * 0.80)

train_positives = positives.iloc[:train_end].copy()
val_positives   = positives.iloc[train_end:val_end].copy()
test_positives  = positives.iloc[val_end:].copy()

print(f"Train: {len(train_positives):,} positives, {train_positives['date'].min().date()} to {train_positives['date'].max().date()}")
print(f"Val:   {len(val_positives):,} positives, {val_positives['date'].min().date()} to {val_positives['date'].max().date()}")
print(f"Test:  {len(test_positives):,} positives, {test_positives['date'].min().date()} to {test_positives['date'].max().date()}")
"""),

("markdown", "## 3. Cold-start tracking"),

("code", """\
train_users = set(train_positives['user_id'])
train_items = set(train_positives['parent_asin'])

for name, split in [('Val', val_positives), ('Test', test_positives)]:
    cs_users = (~split['user_id'].isin(train_users)).mean() * 100
    cs_items = (~split['parent_asin'].isin(train_items)).mean() * 100
    print(f"{name}: {cs_users:.1f}% cold-start users, {cs_items:.1f}% cold-start items")

val_positives  = val_positives.copy()
test_positives = test_positives.copy()
val_positives['is_warmstart']  = val_positives['user_id'].isin(train_users)  & val_positives['parent_asin'].isin(train_items)
test_positives['is_warmstart'] = test_positives['user_id'].isin(train_users) & test_positives['parent_asin'].isin(train_items)

print(f"Val warmstart rows:  {val_positives['is_warmstart'].sum():,} / {len(val_positives):,}")
print(f"Test warmstart rows: {test_positives['is_warmstart'].sum():,} / {len(test_positives):,}")
"""),

("markdown", """\
## 4. Negative sampling for training set

**Why 1:4 ratio:** balances learning signal without over-representing negatives.
**Why uniform random:** simpler, reproducible baseline; hard negatives require
an existing model/index to define and are better suited for a later iteration.
"""),

("code", """\
all_items = list(df['parent_asin'].unique())
all_items_array = np.array(all_items)

user_interacted_items = (
    df.groupby('user_id')['parent_asin'].apply(set).to_dict()
)
print(f"Total unique items in catalog: {len(all_items):,}")
print(f"Built interacted-items lookup for {len(user_interacted_items):,} users")
"""),

("code", """\
rng = np.random.default_rng(42)
NEG_RATIO = 4
_insuf_warnings = 0

def sample_negatives_for_user(user_id, n_needed, max_tries=50):
    global _insuf_warnings
    interacted = user_interacted_items.get(user_id, set())
    negatives  = []
    tries      = 0
    while len(negatives) < n_needed and tries < max_tries:
        candidates = rng.choice(all_items_array, size=n_needed * 2, replace=True)
        for c in candidates:
            if c not in interacted and c not in negatives:
                negatives.append(c)
            if len(negatives) >= n_needed:
                break
        tries += 1
    if len(negatives) < n_needed:
        _insuf_warnings += 1
    return negatives[:n_needed]
"""),

("code", """\
import time

train_rows  = []
n_total     = len(train_positives)
prog_every  = max(1, n_total // 20)
start       = time.time()

for i, (_, row) in enumerate(train_positives.iterrows()):
    train_rows.append({'user_id': row['user_id'], 'item_id': row['parent_asin'],
                       'label': 1, 'timestamp': row['timestamp']})
    for neg in sample_negatives_for_user(row['user_id'], NEG_RATIO):
        train_rows.append({'user_id': row['user_id'], 'item_id': neg,
                           'label': 0, 'timestamp': row['timestamp']})
    if (i+1) % prog_every == 0 or (i+1) == n_total:
        print(f"  {i+1:,}/{n_total:,} ({(i+1)/n_total*100:.0f}%) {time.time()-start:.0f}s", end="\\r")

print()
train_df = pd.DataFrame(train_rows)
pos_n = (train_df['label']==1).sum()
neg_n = (train_df['label']==0).sum()
print(f"Training set: {len(train_df):,} rows ({pos_n:,} positive, {neg_n:,} negative)")
print(f"Ratio 1:{neg_n/pos_n:.2f}")
if _insuf_warnings:
    print(f"Note: {_insuf_warnings} user(s) had insufficient negatives available.")
"""),

("markdown", """\
## 5. Candidate pools for evaluation

For each val/test positive: 1 true item + 99 random negatives = 100-item pool.
NDCG@10, MRR, Recall@10 computed by ranking these 100 items.
This reflects the real two-stage pipeline: retrieval returns ~100 candidates,
re-ranker scores them precisely.
"""),

("code", """\
N_CANDIDATES = 100

def build_candidate_pools(positives_df, label=""):
    pools   = []
    n_total = len(positives_df)
    prog    = max(1, n_total // 10)
    start   = time.time()
    for i, (_, row) in enumerate(positives_df.iterrows()):
        neg_items  = sample_negatives_for_user(row['user_id'], N_CANDIDATES - 1)
        candidates = [row['parent_asin']] + neg_items
        pools.append({'user_id': row['user_id'], 'true_item_id': row['parent_asin'],
                      'candidate_items': candidates, 'timestamp': row['timestamp'],
                      'is_warmstart': row.get('is_warmstart', None)})
        if (i+1) % prog == 0 or (i+1) == n_total:
            print(f"  [{label}] {i+1:,}/{n_total:,} ({time.time()-start:.0f}s)", end="\\r")
    print()
    return pd.DataFrame(pools)

val_candidates_df  = build_candidate_pools(val_positives,  label="val")
test_candidates_df = build_candidate_pools(test_positives, label="test")

print(f"Val pools:  {len(val_candidates_df):,} queries x {N_CANDIDATES} candidates")
print(f"Test pools: {len(test_candidates_df):,} queries x {N_CANDIDATES} candidates")
"""),

("markdown", "## 6. Save all three datasets"),

("code", """\
train_df.to_parquet(os.path.join(DATA_DIR, 'train_interactions.parquet'), index=False)
val_candidates_df.to_parquet(os.path.join(DATA_DIR, 'val_candidates.parquet'), index=False)
test_candidates_df.to_parquet(os.path.join(DATA_DIR, 'test_candidates.parquet'), index=False)

print(f"Saved train_interactions.parquet   ({len(train_df):,} rows)")
print(f"Saved val_candidates.parquet       ({len(val_candidates_df):,} queries)")
print(f"Saved test_candidates.parquet      ({len(test_candidates_df):,} queries)")
"""),

("markdown", """\
## Summary
- Positive label: rating >= 4 (rating 3 excluded — ambiguous)
- Time-based 60/20/20 split by timestamp — no data leakage
- Negative sampling: 1:4 ratio, uniform random from uninteracted items
- Cold-start rows tagged `is_warmstart=False` and kept in eval for honest reporting
- 100-item candidate pools for NDCG@10 / MRR / Recall@10 evaluation
"""),
]

build_notebook(cells, "../notebooks/02_interaction_labeling_and_split.ipynb")
