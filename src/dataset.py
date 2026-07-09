"""
Dataset for the Holstein cattle RGB+thermal zip.

Reads directly from the zip archive (no extraction to disk needed), pairs
each RGB image with its matching thermal image by filename, and stacks them
into a single 6-channel tensor for the early-fusion model.
"""

import io
import zipfile
from typing import List, Tuple

from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms(train: bool, image_size: int = 224):
    if train:
        return T.Compose([
            T.Resize((image_size, image_size)),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(brightness=0.2, contrast=0.2),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    else:
        return T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])


class HolsteinFusedDataset(Dataset):
    def __init__(self, zip_path: str, cow_ids: List[str], train: bool, image_size: int = 224):
        self.zip_path = zip_path
        self.train = train
        self.transform = build_transforms(train, image_size)

        with zipfile.ZipFile(zip_path) as z:
            all_rgb_names = sorted([
                n for n in z.namelist()
                if n.startswith("Preprocessed/RGB/") and n.endswith(".jpg")
            ])

        cow_id_set = set(cow_ids)
        self.rgb_names = [n for n in all_rgb_names if n.split("/")[2] in cow_id_set]
        self.cow_id_to_label = {cid: i for i, cid in enumerate(sorted(cow_id_set))}

    def __len__(self) -> int:
        return len(self.rgb_names)

    def _load_image(self, z: zipfile.ZipFile, name: str) -> Image.Image:
        with z.open(name) as f:
            return Image.open(io.BytesIO(f.read())).convert("RGB")

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        rgb_name = self.rgb_names[idx]
        thermal_name = rgb_name.replace("/RGB/", "/Thermal/")
        cow_id = rgb_name.split("/")[2]
        label = self.cow_id_to_label[cow_id]

        with zipfile.ZipFile(self.zip_path) as z:
            rgb_img = self._load_image(z, rgb_name)
            thermal_img = self._load_image(z, thermal_name)

        rgb_tensor = self.transform(rgb_img)
        thermal_tensor = self.transform(thermal_img)
        fused = torch.cat([rgb_tensor, thermal_tensor], dim=0)

        return fused, label, cow_id

    @property
    def num_classes(self) -> int:
        return len(self.cow_id_to_label)
