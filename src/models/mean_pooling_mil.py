from __future__ import annotations

import torch
from torch import nn


class MeanPoolingMIL(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        bags: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> dict[str, torch.Tensor]:
        h = self.encoder(bags)
        if mask is None:
            bag_repr = h.mean(dim=1)
        else:
            weights = mask.float()
            bag_repr = (h * weights.unsqueeze(-1)).sum(dim=1) / weights.sum(dim=1, keepdim=True).clamp_min(1.0)
        logits = self.classifier(bag_repr).squeeze(-1)
        output = {"logits": logits}
        if return_attention:
            output["attention"] = None
        return output
