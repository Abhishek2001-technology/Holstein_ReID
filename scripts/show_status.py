"""
show_status.py

A LIVE status view of your system. Unlike show_splits.py (which shows the
FIXED, deterministic train/test plan and never changes), this reads your
ACTUAL enrolled_cows.json and reports what you've really enrolled so far.

Run it any time -- the numbers update as you enroll more cows.

It cross-references two independent things:
 1. The fixed test-cow list (from the deterministic split)
 2. Your real enrollment store (enrolled_cows.json)

...and tells you which test cows are enrolled, which aren't yet, and whether
you've enrolled any cows that aren't part of the test set.

Usage (run from repo root):
    python scripts/show_status.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sampler import split_cow_ids


# ---------------------------------------------------------------------------
# Config -- keep consistent with your other scripts
# ---------------------------------------------------------------------------
ZIP_PATH = "data/Preprocessed.zip"
STORE_PATH = "enrolled_cows.json"
THRESHOLD_PATH = "threshold.json"
TEST_FRACTION = 0.2
SEED = 42


def main():
    # 1. The FIXED split (same every run)
    train_ids, test_ids = split_cow_ids(ZIP_PATH, test_fraction=TEST_FRACTION, seed=SEED)
    test_set = set(test_ids)
    train_set = set(train_ids)

    # 2. The LIVE enrollment store (changes as you enroll)
    if os.path.exists(STORE_PATH):
        with open(STORE_PATH) as f:
            store = json.load(f)
        enrolled_ids = set(store.keys())
        embedding_counts = {cid: len(v) for cid, v in store.items()}
    else:
        store = {}
        enrolled_ids = set()
        embedding_counts = {}

    # 3. Cross-reference
    test_enrolled = sorted(test_set & enrolled_ids)              # test cows you've enrolled
    test_not_enrolled = sorted(test_set - enrolled_ids)          # test cows still unenrolled
    enrolled_from_train = sorted(enrolled_ids & train_set)       # enrolled cows that are train cows
    enrolled_unknown_origin = sorted(enrolled_ids - test_set - train_set)  # not in dataset split at all

    print("=" * 60)
    print("LIVE SYSTEM STATUS (updates as you enroll)")
    print("=" * 60)

    # threshold status
    if os.path.exists(THRESHOLD_PATH):
        with open(THRESHOLD_PATH) as f:
            thr = json.load(f).get("threshold")
        print(f"Threshold calibrated: yes ({thr:.4f})")
    else:
        print("Threshold calibrated: NO (run --calibrate first)")

    total_embeddings = sum(embedding_counts.values())
    print(f"Total cows enrolled: {len(enrolled_ids)}")
    print(f"Total embeddings stored: {total_embeddings}")
    print()

    print("-" * 60)
    print("TEST COWS (the 76 held-out, unseen-in-training cows)")
    print("-" * 60)
    print(f"Test cows total: {len(test_ids)}")
    print(f"  Actually enrolled: {len(test_enrolled)}")
    if test_enrolled:
        print("  ", test_enrolled)
    print(f"  Not yet enrolled: {len(test_not_enrolled)}")
    if test_not_enrolled:
        preview = test_not_enrolled[:15]
        suffix = " ..." if len(test_not_enrolled) > 15 else ""
        print("  ", preview, suffix)
    print()

    # Anything enrolled that isn't a test cow
    if enrolled_from_train:
        print(f"NOTE: {len(enrolled_from_train)} enrolled cow(s) are TRAIN cows "
              f"(the model saw these during training):")
        print("  ", enrolled_from_train)
        print()
    if enrolled_unknown_origin:
        print(f"NOTE: {len(enrolled_unknown_origin)} enrolled cow(s) are not in the "
              f"dataset split at all (custom IDs):")
        print("  ", enrolled_unknown_origin)
        print()

    # Per-cow embedding counts (robustness indicator)
    if embedding_counts:
        print("-" * 60)
        print("EMBEDDINGS PER ENROLLED COW (more = more robust matching)")
        print("-" * 60)
        for cid in sorted(embedding_counts):
            n = embedding_counts[cid]
            flag = "" if n >= 3 else " <- only {}, consider adding more".format(n)
            print(f"    {cid}: {n} embedding(s){flag}")
        print()

    print("Tip: show_splits.py shows the FIXED plan; this file shows what you've")
    print("ACTUALLY enrolled. They are independent -- enrolling never changes the split.")


if __name__ == "__main__":
    main()
