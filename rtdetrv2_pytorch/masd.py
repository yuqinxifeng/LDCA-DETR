"""MixUp-aware semantic distillation (MASD)."""

import math
import torch
from torch import nn
from torch.nn import functional as F


def is_mixup_batch(targets) -> bool:
    flags = ["mixup" in target for target in targets]
    if any(flags) and not all(flags):
        raise ValueError("Inconsistent MixUp flags within batch")
    return all(flags)


class WeightController:
    """Update next-epoch distillation weight from accepted, unmixed updates."""

    def __init__(self, weight: float = 1.0, target_range=(0.10, 0.12)):
        self.weight = float(weight)
        self.lower, self.upper = float(target_range[0]), float(target_range[1])
        self._mixed = False
        self._measurement = None
        self._numerator = 0.0
        self._denominator = 0.0
        self.history = []

    def begin_batch(self, targets) -> bool:
        self._mixed = is_mixup_batch(targets)
        self._measurement = None
        return self._mixed

    @torch.no_grad()
    def measure_unscaled(self, model):
        if self._mixed:
            return None
        aifi_grads, all_grads = [], []
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                val = param.grad.detach().float().abs().sum()
                all_grads.append(val)
                if name.startswith("encoder.encoder."):
                    aifi_grads.append(val)
        if not aifi_grads or not all_grads:
            return None
        self._measurement = (
            float(torch.stack(aifi_grads).sum()),
            float(torch.stack(all_grads).sum()),
        )
        return self._measurement

    def commit(self, accepted: bool):
        if accepted and not self._mixed and self._measurement is not None:
            num, den = self._measurement
            if math.isfinite(num) and math.isfinite(den) and den > 0:
                self._numerator += num
                self._denominator += den
        self._measurement = None

    def finish_epoch(self, epoch: int):
        old_weight = self.weight
        ratio = self._numerator / self._denominator if self._denominator > 0 else None
        if ratio is not None and ratio > 0:
            if ratio < self.lower:
                self.weight *= self.lower / ratio
            elif ratio > self.upper:
                self.weight *= self.upper / ratio
        row = {
            "epoch": epoch,
            "ratio": ratio,
            "weight_before": old_weight,
            "weight_after": self.weight,
        }
        self.history.append(row)
        self._numerator = 0.0
        self._denominator = 0.0
        return row


class MASDLoss(nn.Module):
    def __init__(self, primary, teacher, controller: WeightController):
        super().__init__()
        self.primary = primary
        self.teacher = teacher.requires_grad_(False).eval()
        self.controller = controller

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    def prepare_batch(self, targets):
        return self.controller.begin_batch(targets)

    def forward(self, outputs, targets, **metas):
        clean = {k: v for k, v in outputs.items() if not k.startswith("dsi_")}
        if not self.training:
            return self.primary(clean, targets, **metas)

        losses = self.primary(clean, targets, **metas)
        images = outputs["dsi_images"]
        with torch.no_grad():
            self.teacher.eval()
            with torch.autocast(device_type=images.device.type, enabled=images.is_cuda):
                teacher = self.teacher(images)
        student = outputs["dsi_student"].float()
        if student.shape != teacher.shape:
            raise ValueError(f"Feature shape mismatch: {student.shape} vs {teacher.shape}")
        kd_loss = (1.0 - F.cosine_similarity(student, teacher.float(), dim=-1)).mean()
        losses["loss_dsi"] = self.controller.weight * kd_loss
        return losses
