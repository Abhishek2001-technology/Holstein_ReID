"""
Train/test split by cow ID, and a PK batch sampler for online triplet mining.
"""

import random
import zipfile
from collections import defaultdict
from typing import Dict, List, Tuple

from torch.utils.data import Sampler


def list_cow_ids(zip_path: str) -> List[str]:
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if n.startswith("Preprocessed/RGB/") and n.endswith(".jpg")]
    return sorted(set(n.split("/")[2] for n in names))


def split_cow_ids(zip_path: str, test_fraction: float = 0.2, seed: int = 42) -> Tuple[List[str], List[str]]:
    cow_ids = list_cow_ids(zip_path)
    rng = random.Random(seed)
    shuffled = cow_ids[:]
    rng.shuffle(shuffled)

    n_test = max(1, int(len(shuffled) * test_fraction))
    test_ids = sorted(shuffled[:n_test])
    train_ids = sorted(shuffled[n_test:])
    return train_ids, test_ids


class PKSampler(Sampler):
    def __init__(self, labels: List[int], p: int, k: int, iterations: int):
        self.labels = labels
        self.p = p
        self.k = k
        self.iterations = iterations

        self.label_to_indices: Dict[int, List[int]] = defaultdict(list)
        for idx, label in enumerate(labels):
            self.label_to_indices[label].append(idx)

        self.unique_labels = list(self.label_to_indices.keys())
        assert len(self.unique_labels) >= p, (
            f"Need at least {p} distinct cows in this split, found {len(self.unique_labels)}"
        )

    def __iter__(self):
        for _ in range(self.iterations):
            batch = []
            chosen_labels = random.sample(self.unique_labels, self.p)
            for label in chosen_labels:
                indices = self.label_to_indices[label]
                if len(indices) >= self.k:
                    batch.extend(random.sample(indices, self.k))
                else:
                    batch.extend(random.choices(indices, k=self.k))
            yield batch

    def __len__(self):
        return self.iterations
