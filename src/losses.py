"""
Batch-hard triplet loss with online mining.
"""

import torch
import torch.nn as nn


def pairwise_euclidean_distance(embeddings: torch.Tensor) -> torch.Tensor:
    dot_product = torch.matmul(embeddings, embeddings.t())
    square_norm = torch.diagonal(dot_product)
    distances = square_norm.unsqueeze(0) - 2.0 * dot_product + square_norm.unsqueeze(1)
    distances = torch.clamp(distances, min=0.0)
    return torch.sqrt(distances + 1e-12)


class BatchHardTripletLoss(nn.Module):
    def __init__(self, margin: float = 0.3):
        super().__init__()
        self.margin = margin

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor):
        pairwise_dist = pairwise_euclidean_distance(embeddings)

        labels = labels.unsqueeze(1)
        same_identity_mask = (labels == labels.t())
        diff_identity_mask = ~same_identity_mask

        eye = torch.eye(labels.size(0), device=embeddings.device, dtype=torch.bool)
        same_identity_mask = same_identity_mask & ~eye

        masked_pos_dist = pairwise_dist.clone()
        masked_pos_dist[~same_identity_mask] = -1.0
        hardest_positive_dist, _ = masked_pos_dist.max(dim=1)

        masked_neg_dist = pairwise_dist.clone()
        masked_neg_dist[~diff_identity_mask] = float("inf")
        hardest_negative_dist, _ = masked_neg_dist.min(dim=1)

        triplet_loss = torch.clamp(
            hardest_positive_dist - hardest_negative_dist + self.margin, min=0.0
        )

        num_active = (triplet_loss > 1e-6).float().mean().item()

        diagnostics = {
            "mean_hardest_positive_dist": hardest_positive_dist.mean().item(),
            "mean_hardest_negative_dist": hardest_negative_dist.mean().item(),
            "fraction_active_triplets": num_active,
        }

        return triplet_loss.mean(), diagnostics
