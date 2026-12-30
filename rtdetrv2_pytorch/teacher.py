"""Frozen DINOv3 teacher and training-only student projection."""

import importlib
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .src.zoo.rtdetr.rtdetr import RTDETR


def capture_aifi(module, inputs, output):
    module._aifi_feature = output if module.training else None


class DistillationStudent(RTDETR):
    def forward(self, x, targets=None):
        out = super().forward(x, targets)
        if self.training:
            aifi = self.encoder.encoder[0]
            feature = aifi._aifi_feature
            aifi._aifi_feature = None
            if feature is None:
                raise RuntimeError("No AIFI feature captured")
            out["dsi_student"] = self.distill_projector(feature)
            out["dsi_images"] = x
        return out


def install(model, seed=271128):
    model.__class__ = DistillationStudent
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model.distill_projector = nn.Linear(256, 768, bias=True)
    model.encoder.encoder[0].register_forward_hook(capture_aifi)
    model.encoder.encoder[0]._aifi_feature = None
    return model


class FrozenDINOv3(nn.Module):
    def __init__(self, repo, weights):
        super().__init__()
        repo, weights = Path(repo).resolve(), Path(weights).resolve()
        if not (repo / "hubconf.py").is_file() or not weights.is_file():
            raise FileNotFoundError(f"DINOv3 repo or weights not found: {repo}, {weights}")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(92)
            self.model = load_dinov3_vitb16(repo)(pretrained=False)
            self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.model.requires_grad_(False)
        self.model.eval()
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False
        )

    def train(self, mode=True):
        super().train(False)
        self.model.eval()
        return self

    @torch.no_grad()
    def forward(self, images):
        self.model.eval()
        x = F.avg_pool2d((images.float() - self.mean) / self.std, 2)
        result = self.model(x, is_training=True, masks=None)["x_norm_patchtokens"]
        expected = (images.shape[-2] // 32) * (images.shape[-1] // 32)
        if result.shape != (len(images), expected, 768):
            raise ValueError(f"Unexpected DINOv3 grid shape: {result.shape}")
        return result.detach()


def load_dinov3_vitb16(repo):
    repo = Path(repo).resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    module = importlib.import_module("dinov3.hub.backbones")
    return module.dinov3_vitb16
