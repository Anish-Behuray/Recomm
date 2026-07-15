import sys
sys.path.insert(0, ".")
from build_notebook import build_notebook

cells = [
("markdown", """\
# 01 — Data Acquisition & EDA
### Fine-Tuned Search Re-Ranker — Amazon Reviews 2023 (Beauty & Personal Care)

**Goal:** download raw review + item metadata, understand the data shape, and
save a cleaned dataframe that notebook 02 turns into labeled interactions.

**Setup (run once from repo root):**
```bash
bash setup.sh
source .venv/bin/activate
jupyter notebook notebooks/
```
Select the **Python (reranker-project)** kernel.
"""),

("markdown", "## 1. Paths & GPU check"),

("code", """\
import os
PROJECT_DIR = os.path.abspath('..')
DATA_DIR    = os.path.join(PROJECT_DIR, 'data')
MODELS_DIR  = os.path.join(PROJECT_DIR, 'models')
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
print("Data dir:  ", DATA_DIR)
print("Models dir:", MODELS_DIR)
"""),

("code", """\
import torch
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB")
else:
    print("No GPU — EDA notebook does not need one; training notebooks 04-05 will be slow on CPU.")
"""),

("markdown", "## 2. Discover & download files from HuggingFace"),

("code", """\
from huggingface_hub import hf_hub_download, list_repo_files

REPO_ID  = "McAuley-Lab/Amazon-Reviews-2023"
CATEGORY = "Beauty_and_Personal_Care"

all_files         = list(list_repo_files(REPO_ID, repo_type="dataset"))
review_candidates = [f for f in all_files if CATEGORY in f and "review_categories" in f]
META_JSONL        = f"raw/meta_categories/meta_{CATEGORY}.jsonl"

print("Review file(s):", review_candidates)
print("Metadata file: ", META_JSONL, "| exists:", META_JSONL in all_files)

assert review_candidates, f"No review file found for {CATEGORY}"
assert META_JSONL in all_files, f"Metadata file not found: {META_JSONL}"
"""),

("code", """\
LOCAL_RAW_DIR = os.path.join(DATA_DIR, "raw")
os.makedirs(LOCAL_RAW_DIR, exist_ok=True)

review_paths = [
    hf_hub_download(repo_id=REPO_ID, repo_type="dataset", filename=f, local_dir=LOCAL_RAW_DIR)
    for f in review_candidates
]
meta_path = hf_hub_download(repo_id=REPO_ID, repo_type="dataset", filename=META_JSONL, local_dir=LOCAL_RAW_DIR)

print("Review file:", review_paths)
print("Meta file:  ", meta_path)
print(f"Review file size: {os.path.getsize(review_paths[0])/1024**3:.2f} GB")
"""),

("markdown", """\
## 3. Two-pass user-level sampling

**Why not row-level reservoir sampling:** naive random row sampling fragments
each user's history across 24M lines — after filtering to users with ≥5
interactions, 99.75% of sampled rows were dropped. User-level sampling
preserves every kept user's full interaction history intact.

**Pass 1** — count reviews per user (lightweight, no records stored).
**Pass 2** — keep every review belonging to randomly sampled qualifying users.
"""),

("code", """\
import json
from collections import Counter

PROGRESS_EVERY = 2_000_000
MIN_USER_REVIEWS = 5

print("Pass 1/2: counting reviews per user...")
user_review_counts = Counter()
n_seen = 0

with open(review_paths[0], "r", encoding="utf-8") as f:
    for line in f:
        n_seen += 1
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        uid = r.get("user_id")
        if isinstance(uid, str):
            user_review_counts[uid] += 1
        if n_seen % PROGRESS_EVERY == 0:
            print(f"  scanned {n_seen:,} lines...", end="\\r")

print()
print(f"Total lines scanned: {n_seen:,}")
print(f"Unique users:        {len(user_review_counts):,}")
"""),

("code", """\
import random
random.seed(42)

N_USERS_TO_KEEP = 50_000

qualifying = [u for u, c in user_review_counts.items() if c >= MIN_USER_REVIEWS]
print(f"Users with >= {MIN_USER_REVIEWS} reviews: {len(qualifying):,}")

sampled_users = set(random.sample(qualifying, min(N_USERS_TO_KEEP, len(qualifying))))
print(f"Sampled {len(sampled_users):,} users")
"""),

("code", """\
print("Pass 2/2: collecting full review history for sampled users...")
records = []
n_seen2 = 0

with open(review_paths[0], "r", encoding="utf-8") as f:
    for line in f:
        n_seen2 += 1
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("user_id") in sampled_users:
            records.append(r)
        if n_seen2 % PROGRESS_EVERY == 0:
            print(f"  scanned {n_seen2:,} lines, kept {len(records):,}...", end="\\r")

print()
print(f"Total reviews kept: {len(records):,} from {len(sampled_users):,} users")
"""),

("markdown", "## 4. Load into pandas + type cleaning"),

("code", """\
import pandas as pd

reviews_df = pd.DataFrame(records)
del records

print("Raw shape:", reviews_df.shape)

# Force clean types — mixed str/None in ID columns causes RecursionError in
# value_counts() on certain pandas/numpy version combinations.
before = len(reviews_df)
reviews_df = reviews_df[
    reviews_df['user_id'].apply(lambda x: isinstance(x, str)) &
    reviews_df['parent_asin'].apply(lambda x: isinstance(x, str))
].copy()
reviews_df['user_id']     = reviews_df['user_id'].astype(str)
reviews_df['parent_asin'] = reviews_df['parent_asin'].astype(str)
reviews_df['rating']      = pd.to_numeric(reviews_df['rating'], errors='coerce')
reviews_df = reviews_df[reviews_df['rating'].notna()].copy()
print(f"After type-cleaning: {len(reviews_df):,} rows (dropped {before-len(reviews_df):,})")
"""),

("code", """\
meta_df = pd.read_json(meta_path, lines=True)
print("Meta shape:", meta_df.shape)
meta_df.head(2)
"""),

("markdown", "## 5. EDA"),

("code", """\
n_users = reviews_df['user_id'].nunique()
n_items = reviews_df['parent_asin'].nunique()
n_inter = len(reviews_df)
density = n_inter / (n_users * n_items)

print(f"Unique users:        {n_users:,}")
print(f"Unique items:        {n_items:,}")
print(f"Total interactions:  {n_inter:,}")
print(f"Interaction density: {density:.6f}")
"""),

("code", """\
import matplotlib.pyplot as plt

# Use raw matplotlib (not pandas .plot() / .hist() wrappers) to avoid
# version-dependent RecursionError / np.matrix AttributeError bugs.
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

rc = reviews_df['rating'].value_counts().sort_index()
axes[0].bar(rc.index.astype(str), rc.values)
axes[0].set_title('Rating distribution')
axes[0].set_xlabel('Rating')
axes[0].set_ylabel('Count')

uic = reviews_df['user_id'].value_counts().clip(upper=50).values
axes[1].hist(uic, bins=50)
axes[1].set_title('Interactions per user (clipped at 50)')
axes[1].set_xlabel('# interactions')

plt.tight_layout()
plt.show()
"""),

("code", """\
reviews_df['date'] = pd.to_datetime(reviews_df['timestamp'], unit='ms')
print("Earliest review:", reviews_df['date'].min())
print("Latest review:  ", reviews_df['date'].max())

yc = reviews_df['date'].dt.year.value_counts().sort_index()
fig, ax = plt.subplots(figsize=(10, 3))
ax.bar(yc.index.astype(str), yc.values)
ax.set_title('Reviews per year')
ax.set_xlabel('Year')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
"""),

("markdown", "## 6. Cold-start filtering + metadata merge"),

("code", """\
MIN_USER_INTERACTIONS = 5
MIN_ITEM_INTERACTIONS = 5

user_counts = reviews_df['user_id'].value_counts()
item_counts = reviews_df['parent_asin'].value_counts()
valid_users = user_counts[user_counts >= MIN_USER_INTERACTIONS].index
valid_items = item_counts[item_counts >= MIN_ITEM_INTERACTIONS].index

filtered_df = reviews_df[
    reviews_df['user_id'].isin(valid_users) &
    reviews_df['parent_asin'].isin(valid_items)
].copy()

print(f"Before: {len(reviews_df):,} interactions")
print(f"After:  {len(filtered_df):,} interactions, "
      f"{filtered_df['user_id'].nunique():,} users, {filtered_df['parent_asin'].nunique():,} items")

MIN_VIABLE = 10_000
if len(filtered_df) < MIN_VIABLE:
    print(f"WARNING: only {len(filtered_df):,} interactions remain. "
          f"Increase N_USERS_TO_KEEP and re-run from Pass 1.")
"""),

("code", """\
meta_subset = meta_df[['parent_asin','title','description','price','average_rating','rating_number']].copy()
meta_subset = meta_subset.rename(columns={'title':'item_title','description':'item_description'})

merged_df = filtered_df.merge(meta_subset, on='parent_asin', how='left')
merged_df = merged_df[merged_df['item_title'].notna()].copy()
print("Final merged shape:", merged_df.shape)
"""),

("markdown", "## 7. Save"),

("code", """\
out_path = os.path.join(DATA_DIR, 'beauty_reviews_cleaned.parquet')
merged_df.to_parquet(out_path, index=False)
print(f"Saved {len(merged_df):,} rows → {out_path}")
print(f"File size: {os.path.getsize(out_path)/1024**2:.1f} MB")
"""),

("markdown", """\
## Summary
- Two-pass user-level sampling from 24M-row / 11GB JSONL → 50K users retained
- Filtered to users/items with ≥5 interactions → ~242K interactions, ~48K users, ~18K items
- Merged item metadata (title, description, price)
- Saved `beauty_reviews_cleaned.parquet` → input for notebook 02
"""),
]

build_notebook(cells, "../notebooks/01_data_acquisition_and_eda.ipynb")
