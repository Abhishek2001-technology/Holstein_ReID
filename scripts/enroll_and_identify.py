"""
enroll_and_identify.py

The actual identify-or-enroll application that sits on top of your trained
model. This is the open-set layer -- it can say "this is cow X" OR "this is
a new cow, enroll it", which closed-set rank-1 evaluation could not do.

Four pieces, none of which require retraining:
 1. EmbeddingStore -- persistent store of enrolled cows -> their embeddings
 2. calibrate_threshold() -- measures the known/unknown cutoff from a
    labelled set (e.g. your test split)
 3. enroll() -- embed a new cow's image(s), add to the store
 4. identify() -- embed a query, find nearest, apply the threshold

Typical usage (after training finishes, run from repo root):
    python scripts/enroll_and_identify.py --calibrate
    python scripts/enroll_and_identify.py --enroll 0513 path/to/rgb.jpg path/to/thermal.jpg
    python scripts/enroll_and_identify.py --identify path/to/rgb.jpg path/to/thermal.jpg
"""

import argparse
import io
import json
import os
import sys
import zipfile
from itertools import combinations

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
from PIL import Image

from model import EmbeddingNet
from dataset import build_transforms, HolsteinFusedDataset
from sampler import split_cow_ids
from losses import pairwise_euclidean_distance


# ---------------------------------------------------------------------------
# Config -- match these to your training run
# ---------------------------------------------------------------------------
CHECKPOINT_PATH = "checkpoints/best_model.pt"
EMBEDDING_DIM = 128
FREEZE_UP_TO = "layer1"  # must match what you trained with
IMAGE_SIZE = 224
STORE_PATH = "enrolled_cows.json"
THRESHOLD_PATH = "threshold.json"
ZIP_PATH = "data/Preprocessed.zip"  # only needed for --calibrate
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def load_model():
    # pretrained=False here: we're loading YOUR fine-tuned weights, not
    # ImageNet's -- the architecture is rebuilt then overwritten by the
    # checkpoint's state_dict.
    model = EmbeddingNet(embedding_dim=EMBEDDING_DIM, freeze_up_to=FREEZE_UP_TO, pretrained=False)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    print(f"Loaded model from {CHECKPOINT_PATH} "
          f"(epoch {checkpoint.get('epoch', '?')}, "
          f"rank-1 {checkpoint.get('rank1_accuracy', 0):.2%})")
    return model


# ---------------------------------------------------------------------------
# Image loading -- fuse an RGB + thermal pair into one 6-channel tensor
# (same preprocessing as evaluation: resize + normalize, NO augmentation)
# ---------------------------------------------------------------------------
_transform = build_transforms(train=False, image_size=IMAGE_SIZE)


def load_fused_from_paths(rgb_path: str, thermal_path: str) -> torch.Tensor:
    rgb = Image.open(rgb_path).convert("RGB")
    thermal = Image.open(thermal_path).convert("RGB")
    fused = torch.cat([_transform(rgb), _transform(thermal)], dim=0)  # (6, H, W)
    return fused.unsqueeze(0)  # add batch dim -> (1, 6, H, W)


@torch.no_grad()
def embed(model, fused_batch: torch.Tensor) -> torch.Tensor:
    return model(fused_batch.to(DEVICE)).cpu()


# ---------------------------------------------------------------------------
# 1. Embedding store -- persistent, JSON-backed
# ---------------------------------------------------------------------------
class EmbeddingStore:
    """
    Maps cow_id -> list of embeddings (a cow can have several enrolled
    photos; more photos = more robust matching). Persisted to JSON so it
    survives between runs.
    """

    def __init__(self, path: str = STORE_PATH):
        self.path = path
        self.store = {}  # cow_id -> list[list[float]]
        if os.path.exists(path):
            with open(path) as f:
                self.store = json.load(f)

    def add(self, cow_id: str, embedding: torch.Tensor):
        vec = embedding.squeeze(0).tolist()
        self.store.setdefault(cow_id, []).append(vec)
        self._save()

    def _save(self):
        with open(self.path, "w") as f:
            json.dump(self.store, f)

    def is_empty(self) -> bool:
        return len(self.store) == 0

    def all_embeddings(self):
        """Returns (tensor of shape (N, dim), list of N cow_ids)."""
        ids, vecs = [], []
        for cow_id, emb_list in self.store.items():
            for vec in emb_list:
                ids.append(cow_id)
                vecs.append(vec)
        if not vecs:
            return torch.empty(0), []
        return torch.tensor(vecs), ids

    def summary(self):
        return {cid: len(v) for cid, v in self.store.items()}


# ---------------------------------------------------------------------------
# 2. Threshold calibration -- measure the known/unknown cutoff
# ---------------------------------------------------------------------------
@torch.no_grad()
def calibrate_threshold(model, zip_path: str = ZIP_PATH):
    """
    Uses the held-out TEST cows (never seen in training) to find the
    distance threshold that best separates same-cow pairs from
    different-cow pairs. Saves it to THRESHOLD_PATH.
    """
    _, test_ids = split_cow_ids(zip_path, test_fraction=0.2, seed=42)
    test_ds = HolsteinFusedDataset(zip_path, cow_ids=test_ids, train=False, image_size=IMAGE_SIZE)

    from torch.utils.data import DataLoader
    loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    all_emb, all_labels = [], []
    for fused, labels, _ in loader:
        all_emb.append(model(fused.to(DEVICE)).cpu())
        all_labels.append(labels)
    emb = torch.cat(all_emb)
    labels = torch.cat(all_labels)

    dist = pairwise_euclidean_distance(emb)

    same, diff = [], []
    n = len(labels)
    for i, j in combinations(range(n), 2):
        d = dist[i, j].item()
        (same if labels[i] == labels[j] else diff).append(d)

    same_t = torch.tensor(same)
    diff_t = torch.tensor(diff)

    # sweep candidate thresholds, maximize correct same/diff decisions
    lo = min(same_t.min().item(), diff_t.min().item())
    hi = max(same_t.max().item(), diff_t.max().item())
    candidates = torch.linspace(lo, hi, 200)

    best_t, best_acc = lo, -1.0
    for t in candidates:
        correct = (same_t < t).sum().item() + (diff_t >= t).sum().item()
        acc = correct / (len(same) + len(diff))
        if acc > best_acc:
            best_acc, best_t = acc, t.item()

    with open(THRESHOLD_PATH, "w") as f:
        json.dump({"threshold": best_t, "separation_accuracy": best_acc}, f)

    print(f"Same-cow distance: mean {same_t.mean():.3f}, "
          f"Different-cow distance: mean {diff_t.mean():.3f}")
    print(f"Chosen threshold: {best_t:.4f} "
          f"(separates same/different pairs with {best_acc:.2%} accuracy)")
    print(f"Saved to {THRESHOLD_PATH}")
    return best_t


def load_threshold() -> float:
    if not os.path.exists(THRESHOLD_PATH):
        raise FileNotFoundError(
            f"No threshold found at {THRESHOLD_PATH}. Run with --calibrate first."
        )
    with open(THRESHOLD_PATH) as f:
        return json.load(f)["threshold"]


# ---------------------------------------------------------------------------
# 3. Enroll
# ---------------------------------------------------------------------------
def enroll(model, store: EmbeddingStore, cow_id: str, rgb_path: str, thermal_path: str):
    fused = load_fused_from_paths(rgb_path, thermal_path)
    emb = embed(model, fused)
    store.add(cow_id, emb)
    print(f"Enrolled cow '{cow_id}'. This cow now has "
          f"{len(store.store[cow_id])} stored embedding(s).")


# ---------------------------------------------------------------------------
# 4. Identify (with threshold -> can return UNKNOWN)
# ---------------------------------------------------------------------------
def identify(model, store: EmbeddingStore, threshold: float, rgb_path: str, thermal_path: str):
    if store.is_empty():
        print("Store is empty -- no cows enrolled yet. Enroll some cows first.")
        return None, None

    fused = load_fused_from_paths(rgb_path, thermal_path)
    query_emb = embed(model, fused)  # (1, dim)

    gallery_emb, gallery_ids = store.all_embeddings()
    dists = torch.cdist(query_emb, gallery_emb).squeeze(0)  # (N,)
    nearest_idx = int(dists.argmin().item())
    nearest_dist = float(dists[nearest_idx].item())
    nearest_id = gallery_ids[nearest_idx]

    if nearest_dist < threshold:
        print(f"IDENTIFIED as cow '{nearest_id}' "
              f"(distance {nearest_dist:.4f} < threshold {threshold:.4f})")
        return nearest_id, nearest_dist
    else:
        print(f"UNKNOWN cow (nearest was '{nearest_id}' at distance "
              f"{nearest_dist:.4f}, above threshold {threshold:.4f}). "
              f"-> Consider enrolling as a new individual.")
        return "UNKNOWN", nearest_dist


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Enroll or identify Holstein cattle.")
    parser.add_argument("--calibrate", action="store_true",
                         help="Measure the known/unknown threshold from the test set.")
    parser.add_argument("--enroll", nargs=3, metavar=("COW_ID", "RGB", "THERMAL"),
                         help="Enroll a cow: COW_ID rgb_path thermal_path")
    parser.add_argument("--identify", nargs=2, metavar=("RGB", "THERMAL"),
                         help="Identify a cow: rgb_path thermal_path")
    parser.add_argument("--list", action="store_true",
                         help="List all enrolled cows and their embedding counts.")
    args = parser.parse_args()

    model = load_model()
    store = EmbeddingStore()

    if args.calibrate:
        calibrate_threshold(model)

    if args.enroll:
        cow_id, rgb, thermal = args.enroll
        enroll(model, store, cow_id, rgb, thermal)

    if args.identify:
        rgb, thermal = args.identify
        threshold = load_threshold()
        identify(model, store, threshold, rgb, thermal)

    if args.list:
        print("Enrolled cows:", json.dumps(store.summary(), indent=2))


if __name__ == "__main__":
    main()
