"""
Transformer components for CardioNet.

  PositionalEncoding  – sinusoidal positional encoding (Vaswani et al., 2017)
  TransformerEncoder  – pre-LayerNorm transformer encoder stack
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding injected into the sequence dimension.

    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)    # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : (B, L, d_model)"""
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class _PreNormTransformerLayer(nn.Module):
    """Pre-LayerNorm transformer encoder layer (more stable than post-LN).

    Pre-LN: y = x + Attention(LN(x))
             z = y + FFN(LN(y))

    This variant consistently outperforms post-LN in shorter training runs.
    Reference: Xiong et al., "On Layer Normalization in the Transformer", ICML 2020.
    """

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, src_key_padding_mask=None) -> torch.Tensor:
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed, key_padding_mask=src_key_padding_mask)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class TransformerEncoder(nn.Module):
    """Stack of Pre-LN transformer encoder layers with sinusoidal PE.

    Parameters
    ----------
    d_model         : feature dimension (must match TCN output)
    nhead           : number of attention heads
    num_layers      : depth of the encoder stack
    dim_feedforward : inner FFN dimension
    dropout         : dropout applied inside attention and FFN
    max_len         : maximum sequence length (≥ segment_length)
    """

    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 2,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        max_len: int = 512,
    ) -> None:
        super().__init__()
        self.pos_enc = PositionalEncoding(d_model, max_len, dropout)
        self.layers = nn.ModuleList([
            _PreNormTransformerLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)   # final post-stack norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, d_model, L)   —   TCN output (channels-last required for PE)

        Returns
        -------
        out : (B, d_model, L)
        """
        x = x.permute(0, 2, 1)         # → (B, L, d_model)
        x = self.pos_enc(x)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        return x.permute(0, 2, 1)      # → (B, d_model, L)
