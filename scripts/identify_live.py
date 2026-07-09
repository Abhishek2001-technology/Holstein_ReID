"""
identify_live.py

Identifies a cow photo against the REAL, persistent herd database
(enrolled_cows.json, built by bulk_enroll.py). Uses multi-image matching:
the query is compared to every stored embedding of every enrolled cow, and
matched to the nearest -- so a cow only needs to be close to ANY one of its
enrolled views.

Applies the calibrated threshold: if the nearest match is close enough it's
identified; otherwise it's flagged UNKNOWN (a candidate for enrollment).

Usage (pull a test image from the zip and identify it, run from repo root):
    python scripts/identify_live.py 0089 0089_9_1.jpg  # a known herd cow -> should identify
    python scripts/identify_live.py 7704 7704_1_1.jpg  # a held-back cow -> should be UNKNOWN

The two args are (cow_folder, image_filename) used only to LOCATE the image
in the zip -- the system does NOT use the cow_folder as a hint for the answer.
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


CHECKPOINT_PATH = "checkpoints/best_model.pt"
ZIP_PATH = "data/Preprocessed.zip"
STORE_PATH = "enrolled_cows.json"
THRESHOLD_PATH = "threshold.json"
EMBEDDING_DIM = 128
FREEZE_UP_TO = "layer1"
IMAGE_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_transform = build_transforms(train=False, image_size=IMAGE_SIZE)


def load_model():
    model = EmbeddingNet(embedding_dim=EMBEDDING_DIM, freeze_up_to=FREEZE_UP_TO, pretrained=False)
    ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE).eval()
    return model


@torch.no_grad()
def embed(model, z, cow_folder, filename):
    rgb = Image.open(io.BytesIO(z.read(f"Preprocessed/RGB/{cow_folder}/{filename}"))).convert("RGB")
    thermal = Image.open(io.BytesIO(z.read(f"Preprocessed/Thermal/{cow_folder}/{filename}"))).convert("RGB")
    fused = torch.cat([_transform(rgb), _transform(thermal)], dim=0).unsqueeze(0)
    return model(fused.to(DEVICE)).cpu().squeeze(0)


def main():
    if len(sys.argv) != 3:
        print("Usage: python scripts/identify_live.py <cow_folder> <image_filename>")
        print("Example: python scripts/identify_live.py 0089 0089_9_1.jpg")
        sys.exit(1)
    cow_folder, filename = sys.argv[1], sys.argv[2]

    if not os.path.exists(STORE_PATH):
        print(f"No enrolled_cows.json found. Run bulk_enroll.py first.")
        sys.exit(1)
    with open(STORE_PATH) as f:
        store = json.load(f)
    with open(THRESHOLD_PATH) as f:
        threshold = json.load(f)["threshold"]

    model = load_model()

    with zipfile.ZipFile(ZIP_PATH) as z:
        query = embed(model, z, cow_folder, filename)

    # Compare query to EVERY stored embedding of EVERY enrolled cow
    best_id, best_dist = None, float("inf")
    per_cow_best = {}
    for cid, vecs in store.items():
        cow_min = min(torch.norm(query - torch.tensor(v)).item() for v in vecs)
        per_cow_best[cid] = cow_min
        if cow_min < best_dist:
            best_dist, best_id = cow_min, cid

    print(f"Query image: {filename} (located in folder {cow_folder})")
    print(f"Enrolled herd size: {len(store)} cows")
    print(f"Threshold: {threshold:.4f}\n")

    # show the top 3 closest cows for context
    top3 = sorted(per_cow_best.items(), key=lambda kv: kv[1])[:3]
    print("Closest enrolled cows:")
    for cid, d in top3:
        print(f"  {cid}: {d:.4f}")
    print()

    if best_dist < threshold:
        print(f"RESULT: IDENTIFIED as cow '{best_id}' (distance {best_dist:.4f} < {threshold:.4f})")
    else:
        print(f"RESULT: UNKNOWN (nearest was '{best_id}' at {best_dist:.4f}, "
              f"above threshold {threshold:.4f})")
        print("        -> This cow is not in the herd; it would be enrolled as new.")


if __name__ == "__main__":
    main()
