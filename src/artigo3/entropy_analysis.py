from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch


ENTROPY_MODES = ("minimize", "maximize")


def association_entropy(association: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Mean unnormalized entropy over bags, heads and queries."""
    if association.ndim != 4:
        raise ValueError(f"Expected [batch, heads, queries, instances], got {tuple(association.shape)}")
    weights = association.clamp_min(0.0)
    return -(weights * torch.log(weights.clamp_min(eps))).sum(dim=-1).mean()


def entropy_regularized_loss(
    bce_loss: torch.Tensor,
    entropy: torch.Tensor,
    lambda_entropy: float,
    entropy_mode: str,
) -> torch.Tensor:
    if entropy_mode not in ENTROPY_MODES:
        raise ValueError(f"entropy_mode must be one of {ENTROPY_MODES}")
    sign = 1.0 if entropy_mode == "minimize" else -1.0
    return bce_loss + sign * float(lambda_entropy) * entropy
