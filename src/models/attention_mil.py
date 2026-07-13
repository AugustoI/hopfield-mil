from __future__ import annotations

import torch
from torch import nn


class AttentionMIL(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        attention_dim: int = 64,
        dropout: float = 0.0,
        gated_attention: bool = False,
    ) -> None:
        super().__init__()
        self.gated_attention = gated_attention
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.attention_v = nn.Linear(hidden_dim, attention_dim)
        self.attention_w = nn.Linear(attention_dim, 1)
        self.attention_u = nn.Linear(hidden_dim, attention_dim) if gated_attention else None
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        bags: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> dict[str, torch.Tensor]:
        h = self.encoder(bags)
        attn_features = torch.tanh(self.attention_v(h))
        if self.gated_attention:
            attn_features = attn_features * torch.sigmoid(self.attention_u(h))

        scores = self.attention_w(attn_features).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        attention = torch.softmax(scores, dim=1)
        if mask is not None:
            attention = attention * mask.float()
            attention = attention / attention.sum(dim=1, keepdim=True).clamp_min(1e-12)

        bag_repr = torch.sum(attention.unsqueeze(-1) * h, dim=1)
        logits = self.classifier(bag_repr).squeeze(-1)
        output = {"logits": logits}
        if return_attention:
            output["attention"] = attention
        return output
