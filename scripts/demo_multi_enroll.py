"""
demo_multi_enroll.py

Demonstrates MULTI-IMAGE enrollment and why it's more robust.

 1. Enroll cow 0513 with SEVERAL photos (not just one).
 2. Identify it using a DIFFERENT, held-out photo.
 3. Match against the NEAREST of the enrolled photos (so the query only
    needs to be close to ANY ONE stored view, not a single reference).
 4. Compare single-image vs multi-image enrollment side by side, and show
    how the required threshold changes.

Run (from repo root): python scripts/demo_multi_enroll.py
"""

import io
import json
import os
import sys
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
from PIL import Image

from model import EmbeddingNet
from dataset import build_transforms


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
CHECKPOINT_PATH = "checkpoints/best_model.pt"
ZIP_PATH = "data/Preprocessed.zip"
THRESHOLD_PATH = "threshold.json"
EMBEDDING_DIM = 128
FREEZE_UP_TO = "layer1"
IMAGE_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEMO_COW = "0513"
# Enroll with these several photos:
ENROLL_IMAGES = ["0513_8_1.jpg", "0513_1_1.jpg", "0513_3_1.jpg", "0513_5_1.jpg", "0513_7_1.jpg"]
# Identify with this held-out photo (NOT in the enroll set above):
IDENTIFY_IMAGE = "0513_9_1.jpg"
# Control: a different cow that should NOT match
CONTROL_COW = "0341"
CONTROL_IMAGE = "0341_1_1.jpg"

_transform = build_transforms(train=False, image_size=IMAGE_SIZE)


def load_model():
    model = EmbeddingNet(embedding_dim=EMBEDDING_DIM, freeze_up_to=FREEZE_UP_TO, pretrained=False)
    ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE).eval()
    print(f"Loaded model (epoch {ckpt.get('epoch','?')}, rank-1 {ckpt.get('rank1_accuracy',0):.2%})\n")
    return model


@torch.no_grad()
def embed(model, z, cow_id, filename):
    rgb = Image.open(io.BytesIO(z.read(f"Preprocessed/RGB/{cow_id}/{filename}"))).convert("RGB")
    thermal = Image.open(io.BytesIO(z.read(f"Preprocessed/Thermal/{cow_id}/{filename}"))).convert("RGB")
    fused = torch.cat([_transform(rgb), _transform(thermal)], dim=0).unsqueeze(0)
    return model(fused.to(DEVICE)).cpu().squeeze(0)


def main():
    model = load_model()
    with open(THRESHOLD_PATH) as f:
        threshold = json.load(f)["threshold"]
    print(f"Calibrated threshold: {threshold:.4f}\n")
    print("=" * 64)

    with zipfile.ZipFile(ZIP_PATH) as z:
        # --- Enroll with MULTIPLE images ---
        enrolled = [embed(model, z, DEMO_COW, fn) for fn in ENROLL_IMAGES]
        print(f"ENROLLED cow '{DEMO_COW}' with {len(enrolled)} images:")
        for fn in ENROLL_IMAGES:
            print(f"  - {fn}")
        print()

        # --- Query with a held-out image of the same cow ---
        query = embed(model, z, DEMO_COW, IDENTIFY_IMAGE)
        print(f"QUERY: held-out image '{IDENTIFY_IMAGE}' of the SAME cow {DEMO_COW}\n")

        # distance to EACH enrolled image
        dists = [torch.norm(query - e).item() for e in enrolled]
        nearest = min(dists)
        average = sum(dists) / len(dists)

        print("Distance from query to each enrolled image:")
        for fn, d in zip(ENROLL_IMAGES, dists):
            print(f"  {fn}: {d:.4f}")
        print()
        print(f"  Nearest enrolled image: {nearest:.4f}  <- multi-image uses THIS")
        print(f"  Average distance:       {average:.4f}")
        print()

        # --- Compare: single-image (first only) vs multi-image (nearest) ---
        single_dist = dists[0]  # what a 1-image enrollment would have given
        print("-" * 64)
        print("SINGLE-IMAGE enrollment (only first photo):")
        single_ok = single_dist < threshold
        print(f"  distance {single_dist:.4f} vs threshold {threshold:.4f} -> "
              f"{'IDENTIFIED' if single_ok else 'UNKNOWN (missed!)'}")

        print("\nMULTI-IMAGE enrollment (nearest of all photos):")
        multi_ok = nearest < threshold
        print(f"  distance {nearest:.4f} vs threshold {threshold:.4f} -> "
              f"{'IDENTIFIED' if multi_ok else 'UNKNOWN (missed!)'}")
        print("-" * 64)
        print()

        # --- Control: different cow should NOT match ---
        control = embed(model, z, CONTROL_COW, CONTROL_IMAGE)
        control_nearest = min(torch.norm(control - e).item() for e in enrolled)
        print(f"CONTROL: different cow '{CONTROL_COW}' nearest distance to {DEMO_COW}'s "
              f"enrolled set: {control_nearest:.4f}")
        if control_nearest < threshold:
            print(f"  -> FALSE MATCH (bad): wrongly matched as {DEMO_COW}")
        else:
            print(f"  -> correctly rejected (above threshold) - would be flagged UNKNOWN")
        print()

        # --- Summary ---
        print("=" * 64)
        print("TAKEAWAY:")
        if multi_ok and not single_ok:
            print("  Multi-image enrollment RESCUED this identification -- the single")
            print("  reference photo was too far, but the query was close to another")
            print("  enrolled view. This is exactly why multi-image enrollment helps.")


if __name__ == "__main__":
    main()
