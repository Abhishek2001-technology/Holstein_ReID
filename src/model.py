"""
Early-fusion embedding network for Holstein cattle recognition.

One shared ResNet-50 backbone modified to accept 6-channel input (RGB +
thermal), followed by an embedding head producing an L2-normalized vector.
Called multiple times per training step (anchor/positive/negative) with
shared weights -- that's the Siamese/triplet behavior. There is no separate
Siamese network class.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class EmbeddingNet(nn.Module):
    def __init__(self, embedding_dim: int = 128, freeze_up_to: str = "layer2",
                 pretrained: bool = True):
        super().__init__()

        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = models.resnet50(weights=weights)

        old_conv1 = backbone.conv1
        new_conv1 = nn.Conv2d(
            in_channels=6,
            out_channels=old_conv1.out_channels,
            kernel_size=old_conv1.kernel_size,
            stride=old_conv1.stride,
            padding=old_conv1.padding,
            bias=False,
        )
        if pretrained:
            with torch.no_grad():
                new_conv1.weight[:, 0:3, :, :] = old_conv1.weight.clone()
                new_conv1.weight[:, 3:6, :, :] = old_conv1.weight.clone() * 0.5
        backbone.conv1 = new_conv1

        backbone.fc = nn.Identity()
        self.backbone = backbone

        self.embedding_head = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(512, embedding_dim),
        )

        self._apply_freeze(freeze_up_to)

    def _apply_freeze(self, freeze_up_to: str):
        block_order = ["stem", "layer1", "layer2", "layer3", "layer4"]
        if freeze_up_to == "none":
            return
        assert freeze_up_to in block_order, f"freeze_up_to must be one of {block_order} or 'none'"

        freeze_index = block_order.index(freeze_up_to)

        stem_modules = [self.backbone.conv1, self.backbone.bn1]
        blocks = {
            "stem": stem_modules,
            "layer1": [self.backbone.layer1],
            "layer2": [self.backbone.layer2],
            "layer3": [self.backbone.layer3],
            "layer4": [self.backbone.layer4],
        }

        for i, name in enumerate(block_order):
            if i <= freeze_index:
                for module in blocks[name]:
                    for param in module.parameters():
                        param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        embedding = self.embedding_head(features)
        embedding = nn.functional.normalize(embedding, p=2, dim=1)
        return embedding

    def trainable_parameter_groups(self, head_lr: float, backbone_lr: float):
        backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
        head_params = list(self.embedding_head.parameters())
        return [
            {"params": backbone_params, "lr": backbone_lr},
            {"params": head_params, "lr": head_lr},
        ]
