from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class RawPixelsExtractor(nn.Module):
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs.flatten(start_dim=1)


class SequentialBackboneExtractor(nn.Module):
    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.backbone(inputs).flatten(start_dim=1)


def get_torch_device(feature_cfg: dict[str, Any]) -> torch.device:
    requested = str(feature_cfg.get("device", "auto")).lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def build_feature_extractor(feature_cfg: dict[str, Any]) -> tuple[nn.Module, int]:
    backbone_name = str(feature_cfg.get("backbone", "resnet18")).lower()
    if backbone_name == "raw_pixels":
        image_size = int(feature_cfg.get("image_size", 224))
        return RawPixelsExtractor(), 3 * image_size * image_size

    if backbone_name != "resnet18":
        raise ValueError(f"Unsupported backbone: {backbone_name}")

    pretrained = bool(feature_cfg.get("pretrained", True))
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)

    weights_path = feature_cfg.get("weights_path")
    if weights_path:
        state_dict = torch.load(Path(weights_path), map_location="cpu")
        model.load_state_dict(state_dict)

    model.fc = nn.Identity()
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False

    extractor = SequentialBackboneExtractor(model)
    return extractor, 512

