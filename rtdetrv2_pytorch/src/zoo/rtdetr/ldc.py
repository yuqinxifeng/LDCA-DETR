"""Local degradation correction (LDC) at the input resolution."""

from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ...core import register


class _DepthwisePointwise(nn.Module):
    def __init__(self, channels: int, dilation: int = 1) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
            groups=channels,
            bias=False,
        )
        self.norm1 = nn.GroupNorm(8, channels)
        self.pointwise = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.norm2 = nn.GroupNorm(8, channels)
        self.activation = nn.SiLU()

    def forward(self, value: Tensor) -> Tensor:
        value = self.activation(self.norm1(self.depthwise(value)))
        return self.activation(self.norm2(self.pointwise(value)))


class _ScalePath(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(7, 64, kernel_size=3, padding=1, bias=True)
        self.stem_norm = nn.GroupNorm(8, 64)
        self.local = _DepthwisePointwise(64, dilation=1)
        self.context = _DepthwisePointwise(64, dilation=2)
        self.project = nn.Conv2d(64, 64, kernel_size=1, bias=True)
        self.project_norm = nn.GroupNorm(8, 64)
        self.activation = nn.SiLU()

    def forward(self, value: Tensor, statistics: Tensor) -> Tensor:
        value = torch.cat((value, statistics), dim=1)
        value = self.activation(self.stem_norm(self.stem(value)))
        value = self.local(value)
        value = self.context(value)
        return self.activation(self.project_norm(self.project(value)))


@register()
class LDC(nn.Module):
    """Dual-scale bounded local brightness/contrast correction module."""

    def __init__(self, update_limit: float = 0.15) -> None:
        super().__init__()
        if update_limit <= 0:
            raise ValueError("update_limit must be positive")
        self.update_limit = float(update_limit)

        self.scale4 = _ScalePath()
        self.scale8 = _ScalePath()

        self.fusion = nn.Conv2d(128, 192, kernel_size=1, bias=True)
        self.fusion_norm = nn.GroupNorm(8, 192)
        self.local_context = _DepthwisePointwise(192, dilation=1)
        self.dilated_context = _DepthwisePointwise(192, dilation=2)
        self.mix = nn.Conv2d(192, 192, kernel_size=1, bias=True)
        self.mix_norm = nn.GroupNorm(8, 192)
        self.gate_head = nn.Conv2d(192, 3, kernel_size=1, bias=True)
        self.residual_head = nn.Conv2d(192, 3, kernel_size=1, bias=True)
        self.activation = nn.SiLU()

        laplacian = torch.tensor(
            [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
            dtype=torch.float32,
        ).reshape(1, 1, 3, 3)
        self.register_buffer("laplacian_kernel", laplacian, persistent=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if module is self or module is self.residual_head:
                continue
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        nn.init.normal_(self.residual_head.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.residual_head.bias)
        nn.init.zeros_(self.gate_head.bias)

    def _statistics(self, value: Tensor) -> Tensor:
        stats = value.float()
        luminance = (
            0.299 * stats[:, 0:1]
            + 0.587 * stats[:, 1:2]
            + 0.114 * stats[:, 2:3]
        )
        local_mean = F.avg_pool2d(luminance, 3, stride=1, padding=1)
        local_second = F.avg_pool2d(luminance.square(), 3, stride=1, padding=1)
        local_std = torch.sqrt(torch.relu(local_second - local_mean.square()) + 1e-6)
        padded = F.pad(luminance, (1, 1, 1, 1), mode="replicate")
        detail = F.conv2d(padded, self.laplacian_kernel.to(luminance))
        return torch.cat((luminance, local_mean, local_std, detail.abs()), dim=1)

    def forward(self, value: Tensor) -> Tensor:
        param = next(self.parameters())
        work_dtype, work_device = param.dtype, param.device
        work_value = value.to(device=work_device, dtype=work_dtype)

        with torch.autocast(device_type=work_device.type, enabled=False):
            scale4 = F.avg_pool2d(work_value, kernel_size=4, stride=4, ceil_mode=True)
            scale8 = F.avg_pool2d(work_value, kernel_size=8, stride=8, ceil_mode=True)
            stat4 = self._statistics(scale4).to(dtype=work_dtype)
            stat8 = self._statistics(scale8).to(dtype=work_dtype)
            path4 = self.scale4(scale4, stat4)
            path8 = self.scale8(scale8, stat8)
            path4 = F.adaptive_avg_pool2d(path4, path8.shape[-2:])
            fused = self.activation(self.fusion_norm(self.fusion(torch.cat((path4, path8), dim=1))))
            fused = self.local_context(fused)
            fused = self.dilated_context(fused)
            fused = self.activation(self.mix_norm(self.mix(fused)))
            gate = torch.sigmoid(self.gate_head(fused))
            bounded_update = self.update_limit * gate * torch.tanh(self.residual_head(fused))
            full_update = F.interpolate(
                bounded_update,
                size=work_value.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            adapted = torch.clamp(work_value + full_update, 0.0, 1.0)

        return adapted.to(device=value.device, dtype=value.dtype)


__all__ = ["LDC"]
