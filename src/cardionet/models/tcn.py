"""
Multi-Scale Temporal Convolutional Network (MS-TCN).

Four parallel dilated branches capture temporal patterns at multiple
receptive fields simultaneously, then fuse via channel concatenation
and a 1×1 projection to d_model dimensions.

Receptive field of one branch with dilation d:
    RF = (kernel_size - 1) * dilation + 1
    Example: k=7, d=8 → RF = 49 samples (≈136 ms at 360 Hz)
    Combined max RF ≈ 49 + 25 + 13 + 7 = 94 samples across branches.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .blocks import DilatedResidualBlock, SEBlock1d


class MultiScaleTCN(nn.Module):
    """Parallel dilated-conv branches at dilation rates [1, 2, 4, 8].

    Each branch processes the raw signal independently and learns
    features at a different temporal scale. Outputs are concatenated
    across the channel dimension and projected to d_model.

    Parameters
    ----------
    in_channels   : input channels (1 for single-lead ECG)
    out_channels  : channels per branch (total = out_channels * len(dilations))
    dilations     : list of dilation rates for each branch
    kernel_size   : conv kernel size (same across branches)
    dropout       : dropout rate
    se_reduction  : SE block reduction ratio
    d_model       : output projection dimension (= out_channels * len(dilations) by default)
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 128,
        dilations: list[int] = [1, 2, 4, 8],
        kernel_size: int = 7,
        dropout: float = 0.1,
        se_reduction: int = 16,
        d_model: int | None = None,
    ) -> None:
        super().__init__()
        self.branches = nn.ModuleList()
        for d in dilations:
            branch = nn.Sequential(
                DilatedResidualBlock(in_channels, out_channels // 2, kernel_size, dilation=1, dropout=dropout, se_reduction=se_reduction),
                DilatedResidualBlock(out_channels // 2, out_channels, kernel_size, dilation=d, dropout=dropout, se_reduction=se_reduction),
            )
            self.branches.append(branch)

        fused_channels = out_channels * len(dilations)
        target = d_model if d_model is not None else fused_channels

        # Channel-wise SE on fused representation, then project
        self.se_fuse = SEBlock1d(fused_channels, se_reduction)
        self.project = nn.Sequential(
            nn.Conv1d(fused_channels, target, 1, bias=False),
            nn.BatchNorm1d(target),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, C_in, L)

        Returns
        -------
        out : (B, d_model, L)
        """
        branch_outs = [branch(x) for branch in self.branches]
        fused = torch.cat(branch_outs, dim=1)   # (B, out_ch*4, L)
        fused = self.se_fuse(fused)
        return self.project(fused)               # (B, d_model, L)
