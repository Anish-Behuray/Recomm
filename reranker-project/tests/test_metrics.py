"""
Unit tests for the ranking metric functions used across notebooks 03-06.

These functions are duplicated inline in each notebook (so notebooks stay
standalone), but the reference implementation lives here and is tested. Run:

    pytest tests/

or without pytest:

    python tests/test_metrics.py
"""
import numpy as np


# Reference implementations (identical to the notebook versions) ---------------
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


# Tests ------------------------------------------------------------------------
def test_ndcg_true_item_first():
    # True item ranked #1 -> perfect NDCG of 1.0
    ranked = ["A", "B", "C"]
    assert abs(ndcg_at_k(ranked, "A", k=10) - 1.0) < 1e-9


def test_ndcg_true_item_second():
    # Rank 2 (index 1) -> 1/log2(3)
    ranked = ["B", "A", "C"]
    assert abs(ndcg_at_k(ranked, "A", k=10) - (1.0 / np.log2(3))) < 1e-9


def test_ndcg_true_item_outside_k():
    # True item at position 11 but k=10 -> 0.0
    ranked = [str(i) for i in range(11)] + ["A"]
    assert ndcg_at_k(ranked, "A", k=10) == 0.0


def test_ndcg_true_item_absent():
    assert ndcg_at_k(["A", "B"], "Z", k=10) == 0.0


def test_reciprocal_rank_first():
    assert reciprocal_rank(["A", "B", "C"], "A") == 1.0


def test_reciprocal_rank_third():
    assert abs(reciprocal_rank(["B", "C", "A"], "A") - (1.0 / 3)) < 1e-9


def test_reciprocal_rank_absent():
    assert reciprocal_rank(["A", "B"], "Z") == 0.0


def test_recall_hit_within_k():
    assert recall_at_k(["A", "B", "C"], "B", k=10) == 1.0


def test_recall_miss_outside_k():
    ranked = [str(i) for i in range(10)] + ["A"]
    assert recall_at_k(ranked, "A", k=10) == 0.0


def test_recall_absent():
    assert recall_at_k(["A", "B"], "Z", k=10) == 0.0


def test_ndcg_monotonic_in_rank():
    # NDCG should not increase as the true item moves further down.
    prev = ndcg_at_k(["A", "B", "C", "D"], "A", k=10)
    for pos in range(1, 4):
        ranked = ["X"] * pos + ["A"] + ["Y"] * (3 - pos)
        cur = ndcg_at_k(ranked, "A", k=10)
        assert cur <= prev + 1e-12
        prev = cur


if __name__ == "__main__":
    # Minimal runner so this works without pytest installed.
    import sys
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {fn.__name__}: {e}")
    print(f"\n{len(fns)-failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
