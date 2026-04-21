"""
CardioNet: Multi-Scale Temporal Convolutional Network + Transformer Encoder.

Architecture overview
─────────────────────
Input (B, 1, 360)
    │
    ▼
MultiScaleTCN  ──  4 parallel dilated-conv branches [d=1,2,4,8]
    │              each: DilatedResidualBlock × 2 + SE
    │              fused & projected → (B, d_model, 360)
    │
    ▼
TransformerEncoder  ──  Pre-LN, 2 layers, 8 heads, pos-encoding
    │                   global temporal context
    │                   output: (B, d_model, 360)
    │
    ▼
Aggregation  ──  Concat(AvgPool, MaxPool) → (B, 2*d_model)
    │
    ▼
Classifier  ──  Dropout → Linear → logits (B, num_classes)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .tcn import MultiScaleTCN
from .attention import TransformerEncoder


class CardioNet(nn.Module):
    """End-to-end arrhythmia classifier.

    Parameters
    ----------
    in_channels           : 1 for single-lead ECG
    num_classes           : 5 (AAMI superclasses)
    tcn_out_channels      : channels per TCN branch
    tcn_dilations         : dilation rates for the 4 TCN branches
    tcn_kernel_size       : convolutional kernel size
    tcn_dropout           : dropout inside TCN blocks
    se_reduction          : SE block reduction ratio
    d_model               : model dimension (= tcn_out_channels * len(dilations))
    nhead                 : transformer attention heads
    num_transformer_layers: transformer depth
    dim_feedforward       : transformer FFN inner dim
    transformer_dropout   : dropout inside transformer
    classifier_dropout    : dropout before final linear
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 5,
        tcn_out_channels: int = 128,
        tcn_dilations: list[int] = [1, 2, 4, 8],
        tcn_kernel_size: int = 7,
        tcn_dropout: float = 0.1,
        se_reduction: int = 16,
        d_model: int = 512,
        nhead: int = 8,
        num_transformer_layers: int = 2,
        dim_feedforward: int = 1024,
        transformer_dropout: float = 0.1,
        classifier_dropout: float = 0.3,
    ) -> None:
        super().__init__()

        self.tcn = MultiScaleTCN(
            in_channels=in_channels,
            out_channels=tcn_out_channels,
            dilations=tcn_dilations,
            kernel_size=tcn_kernel_size,
            dropout=tcn_dropout,
            se_reduction=se_reduction,
            d_model=d_model,
        )

        self.transformer = TransformerEncoder(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_transformer_layers,
            dim_feedforward=dim_feedforward,
            dropout=transformer_dropout,
        )

        # Dual pooling: avg + max → richer global representation
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

        self.classifier = nn.Sequential(
            nn.Dropout(classifier_dropout),
            nn.Linear(d_model * 2, d_model // 2),
            nn.GELU(),
            nn.Dropout(classifier_dropout / 2),
            nn.Linear(d_model // 2, num_classes),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, 1, L)   raw ECG beat

        Returns
        -------
        logits : (B, num_classes)
        """
        # Local temporal features at multiple scales
        tcn_out = self.tcn(x)                       # (B, d_model, L)

        # Global contextual features via self-attention
        enc_out = self.transformer(tcn_out)          # (B, d_model, L)

        # Aggregate over time
        avg = self.avg_pool(enc_out).squeeze(-1)     # (B, d_model)
        mx = self.max_pool(enc_out).squeeze(-1)      # (B, d_model)
        pooled = torch.cat([avg, mx], dim=1)         # (B, 2*d_model)

        return self.classifier(pooled)               # (B, num_classes)

    def get_tcn_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return TCN output for Grad-CAM computation."""
        return self.tcn(x)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model(cfg: dict, device: torch.device) -> CardioNet:
    """Construct CardioNet from a config dict and move to device."""
    m = cfg["model"]
    model = CardioNet(
        in_channels=m["in_channels"],
        num_classes=m["num_classes"],
        tcn_out_channels=m["tcn_out_channels"],
        tcn_dilations=m["tcn_dilations"],
        tcn_kernel_size=m["tcn_kernel_size"],
        tcn_dropout=m["tcn_dropout"],
        se_reduction=m["se_reduction"],
        d_model=m["d_model"],
        nhead=m["nhead"],
        num_transformer_layers=m["num_transformer_layers"],
        dim_feedforward=m["dim_feedforward"],
        transformer_dropout=m["transformer_dropout"],
        classifier_dropout=m["classifier_dropout"],
    ).to(device)
    print(f"CardioNet  |  parameters: {model.num_parameters:,}")
    return model
