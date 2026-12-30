"""Bidirectional cross-scale alignment and fusion (BCAF)."""

from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ...core import register


class _LocalEncoder(nn.Module):
    def __init__(self, channels: int, bottleneck: int, norm_groups: int) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            channels, channels, 3, padding=1, groups=channels, bias=False
        )
        self.norm1 = nn.GroupNorm(norm_groups, channels)
        self.pointwise = nn.Conv2d(channels, bottleneck, 1, bias=False)
        self.norm2 = nn.GroupNorm(norm_groups, bottleneck)
        self.activation = nn.SiLU()

    def forward(self, value: Tensor) -> Tensor:
        value = self.activation(self.norm1(self.depthwise(value)))
        return self.activation(self.norm2(self.pointwise(value)))


class _DirectionalMessage(nn.Module):
    def __init__(
        self,
        bottleneck: int,
        message_channels: int,
        message_norm_groups: int,
    ) -> None:
        super().__init__()
        self.project = nn.Conv2d(bottleneck * 3, message_channels, 1, bias=True)
        self.norm = nn.GroupNorm(message_norm_groups, message_channels)
        self.activation = nn.SiLU()
        nn.init.kaiming_normal_(self.project.weight, mode="fan_out", nonlinearity="relu")
        nn.init.zeros_(self.project.bias)
        nn.init.ones_(self.norm.weight)
        nn.init.zeros_(self.norm.bias)

    def forward(self, source: Tensor, target: Tensor) -> Tensor:
        value = torch.cat((source, target, source - target), dim=1)
        return self.activation(self.norm(self.project(value)))


@register()
class BCAF(nn.Module):
    """Aligns upsampled deep and shallow features, then updates both streams separately."""

    def __init__(
        self,
        channels: int = 256,
        bottleneck: int = 96,
        message_channels: int = 64,
        norm_groups: int = 32,
        message_norm_groups: int = 8,
        max_offset_cells: float = 0.25,
    ) -> None:
        super().__init__()
        if max_offset_cells <= 0.0:
            raise ValueError("max_offset_cells must be positive")
        self.channels = int(channels)
        self.max_offset_cells = float(max_offset_cells)

        self.offset_head = nn.Conv2d(channels * 2, 4, 1)
        self.upper_encoder = _LocalEncoder(channels, bottleneck, norm_groups)
        self.lower_encoder = _LocalEncoder(channels, bottleneck, norm_groups)

        self.lower_to_upper_message = _DirectionalMessage(
            bottleneck, message_channels, message_norm_groups
        )
        self.upper_to_lower_message = _DirectionalMessage(
            bottleneck, message_channels, message_norm_groups
        )
        self.lower_to_upper_projection = nn.Conv2d(
            message_channels, channels, 1, bias=True
        )
        self.upper_to_lower_projection = nn.Conv2d(
            message_channels, channels, 1, bias=True
        )
        self._reset_identity()

    def _reset_identity(self) -> None:
        nn.init.zeros_(self.offset_head.weight)
        nn.init.zeros_(self.offset_head.bias)
        nn.init.zeros_(self.lower_to_upper_projection.weight)
        nn.init.zeros_(self.lower_to_upper_projection.bias)
        nn.init.zeros_(self.upper_to_lower_projection.weight)
        nn.init.zeros_(self.upper_to_lower_projection.bias)

    @staticmethod
    def _base_grid(
        batch: int,
        height: int,
        width: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        y = (torch.arange(height, device=device, dtype=dtype) + 0.5) * (2.0 / height) - 1.0
        x = (torch.arange(width, device=device, dtype=dtype) + 0.5) * (2.0 / width) - 1.0
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        return torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0).expand(batch, -1, -1, -1)

    def _warp(self, value: Tensor, offsets_cells: Tensor) -> Tensor:
        batch, _, height, width = value.shape
        base = self._base_grid(batch, height, width, device=value.device, dtype=value.dtype)
        scale = value.new_tensor((2.0 / width, 2.0 / height))
        offsets = offsets_cells.permute(0, 2, 3, 1) * scale
        return F.grid_sample(
            value,
            base + offsets,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )

    def forward(self, upper: Tensor, lower: Tensor) -> tuple[Tensor, Tensor]:
        if upper.ndim != 4 or upper.shape != lower.shape or upper.shape[1] != self.channels:
            raise ValueError(f"BCAF expects matching [B, {self.channels}, H, W] tensors")

        raw_offsets = self.offset_head(torch.cat((upper, lower), dim=1))
        offsets = torch.tanh(raw_offsets) * self.max_offset_cells
        upper_aligned = self._warp(upper, offsets[:, 0:2])
        lower_aligned = self._warp(lower, offsets[:, 2:4])

        encoded_upper = self.upper_encoder(upper_aligned)
        encoded_lower = self.lower_encoder(lower_aligned)
        upper_delta = self.lower_to_upper_projection(
            self.lower_to_upper_message(encoded_lower, encoded_upper)
        )
        lower_delta = self.upper_to_lower_projection(
            self.upper_to_lower_message(encoded_upper, encoded_lower)
        )
        return upper + upper_delta, lower + lower_delta


__all__ = ["BCAF"]
