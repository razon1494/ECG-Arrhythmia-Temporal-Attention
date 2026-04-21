"""
Fundamental building blocks for CardioNet.

  SEBlock1d             – channel-wise Squeeze-and-Excitation attention
  DilatedResidualBlock  – causal dilated conv + residual + SE
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock1d(nn.Module):
    """Squeeze-and-Excitation channel attention for 1-D signals.

    Recalibrates channel responses by learning inter-channel dependencies.
    Paper: Hu et al., "Squeeze-and-Excitation Networks", CVPR 2018.
    """

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        mid = max(channels // reduction, 4)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _ = x.shape
        s = self.gap(x).view(b, c)
        s = self.fc(s).view(b, c, 1)
        return x * s


class DilatedResidualBlock(nn.Module):
    """Two-layer dilated conv residual block with SE attention.

    Uses same-padding so sequence length is preserved:
        padding = dilation * (kernel_size - 1) // 2

    Architecture:
        x → Conv1d(d) → BN → GELU → Dropout
          → Conv1d(d) → BN → SE
          → + residual (1×1 proj if channels differ) → GELU
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 7,
        dilation: int = 1,
        dropout: float = 0.1,
        se_reduction: int = 16,
    ) -> None:
        super().__init__()
        pad = dilation * (kernel_size - 1) // 2

        self.conv_block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=pad, dilation=dilation, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, kernel_size, padding=pad, dilation=dilation, bias=False),
            nn.BatchNorm1d(out_channels),
        )

        self.se = SEBlock1d(out_channels, se_reduction)

        self.downsample = (
            nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm1d(out_channels),
            )
            if in_channels != out_channels
            else nn.Identity()
        )
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.downsample(x)
        out = self.conv_block(x)
        out = self.se(out)
        return self.activation(out + residual)
