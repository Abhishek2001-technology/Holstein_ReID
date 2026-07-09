"""
show_splits.py

A read-only utility that prints how the cows are divided, WITHOUT loading
the model, creating embeddings, or running any test. Use it to see exactly
which cows are:
 - used for training (the model learned these)
 - held out for testing (never seen in training)
 - within the test set: which get enrolled (should identify correctly)
   vs. which are held back as "unknown" (should be flagged UNKNOWN)

This mirrors the exact same split logic used by train.py and
evaluate_enrollment.py (same seed -> identical split every run), so what it
prints is genuinely what those scripts use.

Usage (run from repo root):
    python scripts/show_splits.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sampler import split_cow_ids


# ---------------------------------------------------------------------------
# Config -- keep these identical to train.py / evaluate_enrollment.py
# ---------------------------------------------------------------------------
ZIP_PATH = "data/Preprocessed.zip"
TEST_FRACTION = 0.2
SEED = 42
FRACTION_COWS_ENROLLED = 0.66  # must match evaluate_enrollment.py


def main():
    train_ids, test_ids = split_cow_ids(ZIP_PATH, test_fraction=TEST_FRACTION, seed=SEED)

    print("=" * 60)
    print("COW SPLIT SUMMARY (deterministic -- same every run)")
    print("=" * 60)
    print(f"Total cows: {len(train_ids) + len(test_ids)}")
    print(f"Train cows (seen): {len(train_ids)}")
    print(f"Test cows (unseen): {len(test_ids)}")
    print()

    # Within the test set: enrolled (known) vs held-back (unknown)
    sorted_test = sorted(test_ids)
    n_enrolled = int(len(sorted_test) * FRACTION_COWS_ENROLLED)
    enrolled_cows = sorted_test[:n_enrolled]
    heldback_cows = sorted_test[n_enrolled:]

    print("-" * 60)
    print("HOW evaluate_enrollment.py WILL USE THE TEST COWS:")
    print("-" * 60)
    print(f"Enrolled (known) test cows [{len(enrolled_cows)}]:")
    print("  -> these get enrolled; their OTHER images should identify correctly")
    print("  ", enrolled_cows)
    print()
    print(f"Held-back (unknown) test cows [{len(heldback_cows)}]:")
    print("  -> these are NEVER enrolled; their images should return UNKNOWN")
    print("  ", heldback_cows)
    print()

    print("-" * 60)
    print("FULL TEST COW LIST (all 'unseen in training'):")
    print("-" * 60)
    print("  ", sorted_test)
    print()
    print("Tip: when you run evaluate_enrollment.py, the cows it flags as")
    print("UNKNOWN should match the held-back list above. That's your")
    print("sanity check that the system is behaving correctly.")


if __name__ == "__main__":
    main()
