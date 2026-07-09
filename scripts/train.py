"""
Training script for the early-fusion ResNet + triplet loss cattle
recognition model.

Run from the repo root: python scripts/train.py
"""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
from torch.utils.data import DataLoader

from dataset import HolsteinFusedDataset
from sampler import split_cow_ids, PKSampler
from model import EmbeddingNet
from losses import BatchHardTripletLoss, pairwise_euclidean_distance


# ---------------------------------------------------------------------------
# Config -- EDIT ZIP_PATH to match this machine
# ---------------------------------------------------------------------------
ZIP_PATH = r"data/Preprocessed.zip"
IMAGE_SIZE = 224
EMBEDDING_DIM = 128
FREEZE_UP_TO = "layer1"
PRETRAINED = True

P = 16
K = 4
ITERATIONS_PER_EPOCH = 150
NUM_EPOCHS = 150
HEAD_LR = 1e-3
BACKBONE_LR = 5e-5
MARGIN = 0.2
TEST_FRACTION = 0.2
SEED = 42

CHECKPOINT_DIR = "checkpoints"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_dataloader(zip_path, cow_ids, train: bool, p: int, k: int, iterations: int):
    dataset = HolsteinFusedDataset(zip_path, cow_ids=cow_ids, train=train, image_size=IMAGE_SIZE)
    labels = [dataset.cow_id_to_label[name.split("/")[2]] for name in dataset.rgb_names]
    sampler = PKSampler(labels, p=p, k=k, iterations=iterations)
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=4, pin_memory=(DEVICE.type == "cuda"))
    return dataset, loader


@torch.no_grad()
def evaluate_rank1_accuracy(model, test_dataset, device, max_gallery_size: int = 2000):
    model.eval()
    loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)

    all_embeddings = []
    all_labels = []
    for fused, labels, _ in loader:
        fused = fused.to(device)
        embeddings = model(fused)
        all_embeddings.append(embeddings.cpu())
        all_labels.append(labels)

    all_embeddings = torch.cat(all_embeddings, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    if all_embeddings.size(0) > max_gallery_size:
        idx = torch.randperm(all_embeddings.size(0))[:max_gallery_size]
        all_embeddings = all_embeddings[idx]
        all_labels = all_labels[idx]

    dist_matrix = pairwise_euclidean_distance(all_embeddings)
    dist_matrix.fill_diagonal_(float("inf"))

    nearest_idx = dist_matrix.argmin(dim=1)
    predicted_labels = all_labels[nearest_idx]
    correct = (predicted_labels == all_labels).float().mean().item()

    return correct


def main():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    print(f"Device: {DEVICE}")
    train_ids, test_ids = split_cow_ids(ZIP_PATH, test_fraction=TEST_FRACTION, seed=SEED)
    print(f"Train cows: {len(train_ids)}, Test cows: {len(test_ids)}")

    train_dataset, train_loader = build_dataloader(
        ZIP_PATH, train_ids, train=True, p=P, k=K, iterations=ITERATIONS_PER_EPOCH
    )
    test_dataset = HolsteinFusedDataset(ZIP_PATH, cow_ids=test_ids, train=False, image_size=IMAGE_SIZE)
    print(f"Train images: {len(train_dataset)}, Test images: {len(test_dataset)}")

    model = EmbeddingNet(
        embedding_dim=EMBEDDING_DIM, freeze_up_to=FREEZE_UP_TO, pretrained=PRETRAINED
    ).to(DEVICE)

    loss_fn = BatchHardTripletLoss(margin=MARGIN)
    optimizer = torch.optim.Adam(model.trainable_parameter_groups(HEAD_LR, BACKBONE_LR))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

    best_rank1 = 0.0

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        epoch_start = time.time()
        running_loss = 0.0
        running_active_fraction = 0.0

        for fused, labels, _ in train_loader:
            fused = fused.to(DEVICE)
            labels = labels.to(DEVICE)

            embeddings = model(fused)
            loss, diagnostics = loss_fn(embeddings, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            running_active_fraction += diagnostics["fraction_active_triplets"]

        scheduler.step()

        avg_loss = running_loss / ITERATIONS_PER_EPOCH
        avg_active = running_active_fraction / ITERATIONS_PER_EPOCH
        rank1 = evaluate_rank1_accuracy(model, test_dataset, DEVICE)
        elapsed = time.time() - epoch_start

        print(
            f"Epoch {epoch:3d}/{NUM_EPOCHS} | "
            f"loss {avg_loss:.4f} | "
            f"active triplets {avg_active:.2%} | "
            f"rank-1 acc {rank1:.2%} | "
            f"{elapsed:.1f}s"
        )

        if rank1 > best_rank1:
            best_rank1 = rank1
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "rank1_accuracy": rank1,
                    "cow_id_to_label": train_dataset.cow_id_to_label,
                },
                os.path.join(CHECKPOINT_DIR, "best_model.pt"),
            )
            print(f"  -> new best rank-1 accuracy ({rank1:.2%}), checkpoint saved")

    print(f"\nTraining complete. Best rank-1 accuracy: {best_rank1:.2%}")


if __name__ == "__main__":
    main()
