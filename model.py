"""Dual-head residual MLP for joint binary + 5-class network intrusion detection."""

from __future__ import annotations

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """Pre-norm style residual block for tabular flow features."""

    def __init__(self, dim: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.act(x + self.block(x)))


class DualHeadIDSModel(nn.Module):
    """Shared residual trunk with dedicated binary and 5-class heads.

    Separating the binary attack logit from the weighted multiclass head keeps
    rare-class weighting (r2l/u2r) from degrading binary calibration.
    """

    def __init__(
        self,
        input_dim: int,
        n_classes: int = 5,
        hidden_dim: int = 128,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.res1 = ResidualBlock(hidden_dim, dropout=dropout)
        self.res2 = ResidualBlock(hidden_dim, dropout=dropout)
        self.bottleneck = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout * 0.8),
        )
        self.binary_head = nn.Linear(hidden_dim // 2, 1)
        self.multiclass_head = nn.Linear(hidden_dim // 2, n_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.input_proj(x)
        h = self.res1(h)
        h = self.res2(h)
        h = self.bottleneck(h)
        return self.binary_head(h).squeeze(-1), self.multiclass_head(h)
