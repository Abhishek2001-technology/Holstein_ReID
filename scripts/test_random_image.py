"""
Loads the best trained checkpoint and re-identifies one random cow from the
held-out test split: embeds every test image, picks a random query, finds its
nearest neighbor among the rest of the test set, and shows the query image
next to the predicted match with the true vs predicted cow ID.

Run from repo root: python scripts/test_random_image.py
"""

import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import matplotlib.pyplot as plt
import torch
from torchvision.transforms.functional import to_pil_image

from dataset import HolsteinFusedDataset, IMAGENET_MEAN, IMAGENET_STD
from sampler import split_cow_ids
from model import EmbeddingNet
from losses import pairwise_euclidean_distance

ZIP_PATH = r"data/Preprocessed.zip"
CHECKPOINT_PATH = "checkpoints/best_model.pt"
IMAGE_SIZE = 224
EMBEDDING_DIM = 128
TEST_FRACTION = 0.2
SEED = 42  # must match the split used in train.py
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def unnormalize_rgb(fused_tensor: torch.Tensor):
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    rgb = fused_tensor[0:3] * std + mean
    return to_pil_image(rgb.clamp(0, 1))


@torch.no_grad()
def embed_test_set(model, dataset):
    images, embeddings, cow_ids = [], [], []
    for i in range(len(dataset)):
        fused, _, cow_id = dataset[i]
        images.append(fused)
        embedding = model(fused.unsqueeze(0).to(DEVICE)).cpu().squeeze(0)
        embeddings.append(embedding)
        cow_ids.append(cow_id)
    return torch.stack(images), torch.stack(embeddings), cow_ids


def main():
    _, test_ids = split_cow_ids(ZIP_PATH, test_fraction=TEST_FRACTION, seed=SEED)
    test_dataset = HolsteinFusedDataset(ZIP_PATH, cow_ids=test_ids, train=False, image_size=IMAGE_SIZE)
    print(f"Test set: {len(test_ids)} cows, {len(test_dataset)} images")

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model = EmbeddingNet(embedding_dim=EMBEDDING_DIM, pretrained=False).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(
        f"Loaded checkpoint from epoch {checkpoint['epoch']} "
        f"(rank-1 acc {checkpoint['rank1_accuracy']:.2%})"
    )

    images, embeddings, cow_ids = embed_test_set(model, test_dataset)

    query_idx = random.randrange(len(test_dataset))
    dist = pairwise_euclidean_distance(embeddings)[query_idx]
    dist[query_idx] = float("inf")
    match_idx = dist.argmin().item()

    true_id = cow_ids[query_idx]
    predicted_id = cow_ids[match_idx]
    correct = true_id == predicted_id

    print(f"True cow ID:      {true_id}")
    print(f"Predicted cow ID: {predicted_id}")
    print("Result: CORRECT" if correct else "Result: WRONG")

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(unnormalize_rgb(images[query_idx]))
    axes[0].set_title(f"Query\ntrue: {true_id}")
    axes[0].axis("off")
    axes[1].imshow(unnormalize_rgb(images[match_idx]))
    axes[1].set_title(f"Nearest match\npredicted: {predicted_id}")
    axes[1].axis("off")

    fig.suptitle("CORRECT" if correct else "WRONG", color="green" if correct else "red")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
