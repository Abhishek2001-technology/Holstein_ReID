"""
bulk_enroll.py

Builds a REAL, persistent herd database. Enrolls the 50 "known herd" test
cows (the enrolled-role cows from the split) using MULTIPLE images each, and
writes them permanently to enrolled_cows.json.

The 26 held-back cows are deliberately NOT enrolled, so you can later
demonstrate the UNKNOWN-detection path on them.

After running this:
 - show_status.py will show ~50 cows enrolled with multiple embeddings each
 - you can run identify against a real, persistent store (survives sessions)

Usage (run from repo root):
    python scripts/bulk_enroll.py
    python scripts/bulk_enroll.py --reset   # wipe the store and start fresh
"""

import argparse
import io
import json
import os
import sys
import zipfile
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
from PIL import Image

from model import EmbeddingNet
from dataset import build_transforms
from sampler import split_cow_ids


# ---------------------------------------------------------------------------
# Config -- match your other scripts
# ---------------------------------------------------------------------------
CHECKPOINT_PATH = "checkpoints/best_model.pt"
ZIP_PATH = "data/Preprocessed.zip"
STORE_PATH = "enrolled_cows.json"
EMBEDDING_DIM = 128
FREEZE_UP_TO = "layer1"
IMAGE_SIZE = 224
SEED = 42
TEST_FRACTION = 0.2

# Which test cows to treat as the "known herd" (same split as evaluate_enrollment.py)
FRACTION_COWS_ENROLLED = 0.66  # first 66% of sorted test cows = the herd to enroll
IMAGES_PER_COW = 5             # enroll each cow with up to this many images

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_transform = build_transforms(train=False, image_size=IMAGE_SIZE)


def load_model():
    model = EmbeddingNet(embedding_dim=EMBEDDING_DIM, freeze_up_to=FREEZE_UP_TO, pretrained=False)
    ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE).eval()
    print(f"Loaded model (epoch {ckpt.get('epoch','?')}, rank-1 {ckpt.get('rank1_accuracy',0):.2%})")
    return model


@torch.no_grad()
def embed(model, z, rgb_name):
    thermal_name = rgb_name.replace("/RGB/", "/Thermal/")
    rgb = Image.open(io.BytesIO(z.read(rgb_name))).convert("RGB")
    thermal = Image.open(io.BytesIO(z.read(thermal_name))).convert("RGB")
    fused = torch.cat([_transform(rgb), _transform(thermal)], dim=0).unsqueeze(0)
    return model(fused.to(DEVICE)).cpu().squeeze(0).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Wipe enrolled_cows.json before enrolling.")
    args = parser.parse_args()

    if args.reset and os.path.exists(STORE_PATH):
        os.remove(STORE_PATH)
        print("Reset: existing enrolled_cows.json removed.\n")

    model = load_model()

    # Determine which cows are the "known herd" (same logic as evaluate_enrollment.py)
    _, test_ids = split_cow_ids(ZIP_PATH, test_fraction=TEST_FRACTION, seed=SEED)
    sorted_test = sorted(test_ids)
    n_enrolled = int(len(sorted_test) * FRACTION_COWS_ENROLLED)
    herd_cows = sorted_test[:n_enrolled]
    heldback_cows = sorted_test[n_enrolled:]

    print(f"\nEnrolling {len(herd_cows)} 'known herd' cows "
          f"(holding back {len(heldback_cows)} as future unknowns).")
    print(f"Up to {IMAGES_PER_COW} images per cow.\n")

    # Load existing store (so re-running appends rather than duplicating from scratch)
    store = {}
    if os.path.exists(STORE_PATH):
        with open(STORE_PATH) as f:
            store = json.load(f)

    # Group each herd cow's RGB images
    with zipfile.ZipFile(ZIP_PATH) as z:
        rgb_by_cow = defaultdict(list)
        for n in sorted(z.namelist()):
            if n.startswith("Preprocessed/RGB/") and n.endswith(".jpg"):
                cid = n.split("/")[2]
                if cid in set(herd_cows):
                    rgb_by_cow[cid].append(n)

        total_embeddings = 0
        for cid in herd_cows:
            imgs = rgb_by_cow[cid][:IMAGES_PER_COW]
            vecs = [embed(model, z, n) for n in imgs]
            store[cid] = vecs  # overwrite this cow's entry with fresh embeddings
            total_embeddings += len(vecs)
            print(f"  enrolled {cid}: {len(vecs)} images")

    with open(STORE_PATH, "w") as f:
        json.dump(store, f)

    print(f"\nDone. Enrolled {len(herd_cows)} cows, {total_embeddings} total embeddings.")
    print(f"Saved to {STORE_PATH}")
    print(f"\nHeld-back (never enrolled) cows for UNKNOWN testing:")
    print(" ", heldback_cows)
    print("\nRun python scripts/show_status.py to see the populated herd,")
    print("or python scripts/identify_live.py <cow_id> <image> to identify against it.")


if __name__ == "__main__":
    main()
