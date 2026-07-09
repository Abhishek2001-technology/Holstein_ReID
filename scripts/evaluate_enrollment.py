"""
evaluate_enrollment.py

Rigorous open-set evaluation of the identify-or-enroll system, using the
held-out TEST cows (which the model never trained on).

It splits the 76 test cows into:
 - ENROLLED cows: gallery images go into the store; query images test the
   "known cow -> correct identification" path.
 - HELD-BACK cows: never enrolled; their query images test the
   "new cow -> correctly flagged UNKNOWN" path.

For each cow with multiple images, some images are used for enrollment
(gallery) and DIFFERENT images are used for querying -- so this is a fair
test of generalization, not memorization.

Reports:
 - Identification accuracy on enrolled cows' queries
 - Unknown-detection rate on held-back cows' queries
 - False-accept and false-reject rates
 - A sweep showing how these change with the threshold

Usage (run from repo root):
    python scripts/evaluate_enrollment.py
"""

import io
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
# Config -- match your training run
# ---------------------------------------------------------------------------
CHECKPOINT_PATH = "checkpoints/best_model.pt"
ZIP_PATH = "data/Preprocessed.zip"
EMBEDDING_DIM = 128
FREEZE_UP_TO = "layer1"
IMAGE_SIZE = 224
SEED = 42
TEST_FRACTION = 0.2

# how to split the test cows and their images
FRACTION_COWS_ENROLLED = 0.66  # ~2/3 of test cows get enrolled, ~1/3 held back as unknowns
GALLERY_IMAGES_PER_COW = 5     # images used to enroll each enrolled cow
                                # (remaining images of that cow become queries)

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
def embed_image(model, z, rgb_name):
    thermal_name = rgb_name.replace("/RGB/", "/Thermal/")
    rgb = Image.open(io.BytesIO(z.read(rgb_name))).convert("RGB")
    thermal = Image.open(io.BytesIO(z.read(thermal_name))).convert("RGB")
    fused = torch.cat([_transform(rgb), _transform(thermal)], dim=0).unsqueeze(0)
    return model(fused.to(DEVICE)).cpu().squeeze(0)


def main():
    model = load_model()

    # 1. Get the held-out test cows (never seen in training)
    _, test_ids = split_cow_ids(ZIP_PATH, test_fraction=TEST_FRACTION, seed=SEED)
    print(f"Test cows (unseen in training): {len(test_ids)}")

    # 2. Group each test cow's images
    with zipfile.ZipFile(ZIP_PATH) as z:
        rgb_by_cow = defaultdict(list)
        for n in sorted(z.namelist()):
            if n.startswith("Preprocessed/RGB/") and n.endswith(".jpg"):
                cid = n.split("/")[2]
                if cid in set(test_ids):
                    rgb_by_cow[cid].append(n)

        # 3. Split test cows into enrolled vs held-back (unknown)
        sorted_cows = sorted(rgb_by_cow.keys())
        n_enrolled = int(len(sorted_cows) * FRACTION_COWS_ENROLLED)
        enrolled_cows = sorted_cows[:n_enrolled]
        heldback_cows = sorted_cows[n_enrolled:]
        print(f"Enrolled cows: {len(enrolled_cows)}, Held-back (unknown) cows: {len(heldback_cows)}")

        # 4. Build the gallery (enrollment store) and the query set
        gallery_embeddings = []  # list of (cow_id, embedding)
        query_known = []         # (true_cow_id, embedding) -- from enrolled cows' OTHER images
        query_unknown = []       # (true_cow_id, embedding) -- from held-back cows

        for cid in enrolled_cows:
            imgs = rgb_by_cow[cid]
            gallery_imgs = imgs[:GALLERY_IMAGES_PER_COW]
            query_imgs = imgs[GALLERY_IMAGES_PER_COW:]  # DIFFERENT images -> fair test
            for n in gallery_imgs:
                gallery_embeddings.append((cid, embed_image(model, z, n)))
            for n in query_imgs:
                query_known.append((cid, embed_image(model, z, n)))

        for cid in heldback_cows:
            for n in rgb_by_cow[cid]:
                query_unknown.append((cid, embed_image(model, z, n)))

    print(f"Gallery embeddings: {len(gallery_embeddings)}")
    print(f"Known queries: {len(query_known)}, Unknown queries: {len(query_unknown)}")

    gallery_ids = [cid for cid, _ in gallery_embeddings]
    gallery_mat = torch.stack([emb for _, emb in gallery_embeddings])

    def nearest(query_emb):
        dists = torch.cdist(query_emb.unsqueeze(0), gallery_mat).squeeze(0)
        idx = int(dists.argmin())
        return gallery_ids[idx], float(dists[idx])

    # 5. Closed-set identification accuracy on known queries
    # (ignoring threshold -- pure "did nearest neighbor match the right cow")
    correct_id = 0
    known_results = []  # (true_id, pred_id, dist)
    for true_id, emb in query_known:
        pred_id, dist = nearest(emb)
        known_results.append((true_id, pred_id, dist))
        if pred_id == true_id:
            correct_id += 1
    id_accuracy = correct_id / len(query_known)
    print(f"\n=== Identification accuracy (enrolled cows, nearest-neighbor) ===")
    print(f"  {id_accuracy:.2%} ({correct_id}/{len(query_known)} query images matched the right cow)")

    # 6. Threshold sweep: how known/unknown decisions change with the cutoff
    unknown_results = [(true_id, *nearest(emb)) for true_id, emb in query_unknown]

    print(f"\n=== Threshold sweep (open-set behavior) ===")
    print(f"{'thresh':>8} | {'ID acc':>7} | {'unknown detected':>16} | {'false accept':>12} | {'false reject':>12}")
    known_dists = [d for _, _, d in known_results]
    unknown_dists = [d for _, _, d in unknown_results]
    lo = min(min(known_dists), min(unknown_dists))
    hi = max(max(known_dists), max(unknown_dists))

    for t in torch.linspace(lo, hi, 15):
        t = float(t)
        # known query: correct if within threshold AND matched right cow
        id_correct = sum(1 for tid, pid, d in known_results if d < t and pid == tid)
        # false reject: known cow's query wrongly called unknown (dist >= t)
        false_reject = sum(1 for _, _, d in known_results if d >= t)
        # unknown query: correctly detected if dist >= t (flagged unknown)
        unknown_detected = sum(1 for _, _, d in unknown_results if d >= t)
        # false accept: unknown cow wrongly identified as known (dist < t)
        false_accept = sum(1 for _, _, d in unknown_results if d < t)

        print(f"{t:8.3f} | {id_correct/len(known_results):7.1%} | "
              f"{unknown_detected/len(unknown_results):16.1%} | "
              f"{false_accept/len(unknown_results):12.1%} | "
              f"{false_reject/len(known_results):12.1%}")

    print("\nRead this table to pick a threshold: you want high ID accuracy AND high")
    print("unknown-detection, while keeping false-accept and false-reject low. The")
    print("best row balances these for your needs (a farm usually prefers fewer")
    print("false accepts -- i.e. avoid merging two different cows.)")


if __name__ == "__main__":
    main()
