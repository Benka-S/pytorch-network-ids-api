"""Dual-head residual MLP for joint binary + 5-class network intrusion detection."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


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
    rare-class weighting (r2l/u2r) from degrading binary ROC-AUC and calibration.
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


class FocalLoss(nn.Module):
    """Multiclass focal loss with optional per-class alpha weights."""

    def __init__(
        self,
        weight: torch.Tensor | None = None,
        gamma: float = 1.5,
    ) -> None:
        super().__init__()
        self.register_buffer("weight", weight)
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=1)
        probs = log_probs.exp()
        ce_loss = F.nll_loss(log_probs, targets, weight=self.weight, reduction="none")
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(min=1e-6, max=1.0)
        return (((1.0 - pt) ** self.gamma) * ce_loss).mean()


# Backwards-compatible alias for imports
IDSModel = DualHeadIDSModel
