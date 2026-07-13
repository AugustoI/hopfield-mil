from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from models.hopfield_pooling_mil import _load_hopfield_pooling


CLASSIFIER_MODES = ("evidence_difference", "concat")


class ClassAwareHopfieldPoolingMIL(nn.Module):
    """One-step Hopfield pooling with positive and negative learned queries."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        dropout: float = 0.0,
        num_heads: int = 1,
        num_class_queries: int = 1,
        beta: float = 1.0,
        classifier_mode: str = "evidence_difference",
        prototype_pooling: str = "mean",
        use_margin_loss: bool = False,
        use_diversity_loss: bool = False,
        margin_lambda: float = 0.0,
        diversity_lambda: float = 0.0,
        margin_value: float = 1.0,
        normalize_patterns: bool = True,
    ) -> None:
        super().__init__()
        if num_class_queries < 1:
            raise ValueError("num_class_queries must be positive")
        if beta <= 0:
            raise ValueError("beta must be positive")
        if classifier_mode not in CLASSIFIER_MODES:
            raise ValueError(f"classifier_mode must be one of {CLASSIFIER_MODES}")
        if prototype_pooling != "mean":
            raise ValueError("Only prototype_pooling='mean' is supported")
        if margin_lambda < 0 or diversity_lambda < 0 or margin_value < 0:
            raise ValueError("Loss coefficients and margin_value must be non-negative")

        HopfieldPooling = _load_hopfield_pooling()
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.num_class_queries = int(num_class_queries)
        self.beta = float(beta)
        self.classifier_mode = classifier_mode
        self.prototype_pooling = prototype_pooling
        self.use_margin_loss = bool(use_margin_loss)
        self.use_diversity_loss = bool(use_diversity_loss)
        self.margin_lambda = float(margin_lambda)
        self.diversity_lambda = float(diversity_lambda)
        self.margin_value = float(margin_value)

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.pooling = HopfieldPooling(
            input_size=hidden_dim,
            output_size=hidden_dim,
            num_heads=num_heads,
            scaling=float(beta),
            update_steps_max=1,
            normalize_stored_pattern=normalize_patterns,
            normalize_stored_pattern_affine=normalize_patterns,
            normalize_state_pattern=normalize_patterns,
            normalize_state_pattern_affine=normalize_patterns,
            normalize_pattern_projection=normalize_patterns,
            normalize_pattern_projection_affine=normalize_patterns,
            batch_first=True,
            dropout=dropout,
            quantity=2 * num_class_queries,
        )
        self.positive_scorer = nn.Linear(hidden_dim, 1)
        self.negative_scorer = nn.Linear(hidden_dim, 1)
        self.concat_classifier = nn.Linear(3 * hidden_dim, 1) if classifier_mode == "concat" else None

    def class_queries(self) -> tuple[torch.Tensor, torch.Tensor]:
        queries = self.pooling.pooling_weights.squeeze(0)
        k = self.num_class_queries
        return queries[:k], queries[k:]

    def margin_loss(
        self,
        positive_score: torch.Tensor,
        negative_score: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        labels = labels.float().reshape_as(positive_score)
        positive_violation = F.relu(self.margin_value - (positive_score - negative_score))
        negative_violation = F.relu(self.margin_value - (negative_score - positive_score))
        return (labels * positive_violation + (1.0 - labels) * negative_violation).mean()

    @staticmethod
    def _ordered_off_diagonal_squared_cosine(queries: torch.Tensor) -> torch.Tensor:
        if queries.shape[0] < 2:
            return queries.sum() * 0.0
        normalized = F.normalize(queries, dim=-1)
        similarity = normalized @ normalized.transpose(0, 1)
        off_diagonal = ~torch.eye(similarity.shape[0], dtype=torch.bool, device=similarity.device)
        return similarity[off_diagonal].square().sum()

    def diversity_loss(self) -> torch.Tensor:
        query_pos, query_neg = self.class_queries()
        return self._ordered_off_diagonal_squared_cosine(query_pos) + self._ordered_off_diagonal_squared_cosine(query_neg)

    @staticmethod
    def _intra_cosine_mean(queries: torch.Tensor) -> torch.Tensor | None:
        if queries.shape[0] < 2:
            return None
        normalized = F.normalize(queries, dim=-1)
        similarity = normalized @ normalized.transpose(0, 1)
        off_diagonal = ~torch.eye(similarity.shape[0], dtype=torch.bool, device=similarity.device)
        return similarity[off_diagonal].mean()

    def query_cosine_metrics(self) -> dict[str, torch.Tensor | None]:
        query_pos, query_neg = self.class_queries()
        pos_normalized = F.normalize(query_pos, dim=-1)
        neg_normalized = F.normalize(query_neg, dim=-1)
        return {
            "query_pos_intra_cosine": self._intra_cosine_mean(query_pos),
            "query_neg_intra_cosine": self._intra_cosine_mean(query_neg),
            "query_pos_neg_cosine": (pos_normalized @ neg_normalized.transpose(0, 1)).mean(),
        }

    def _class_attention(
        self,
        encoded_bags: torch.Tensor,
        mask: torch.Tensor | None,
        padding_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        association = self.pooling.get_association_matrix(
            encoded_bags,
            stored_pattern_padding_mask=padding_mask,
        )
        if association.ndim != 4 or association.shape[0] != encoded_bags.shape[0]:
            raise RuntimeError(f"Unexpected Hopfield association shape: {tuple(association.shape)}")
        attention = association.mean(dim=1)
        if mask is not None:
            attention = attention[..., : mask.shape[1]] * mask[:, None, :].float()
            attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        k = self.num_class_queries
        return attention[:, :k], attention[:, k:]

    def forward(
        self,
        bags: torch.Tensor,
        mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> dict[str, torch.Tensor | None]:
        encoded = self.encoder(bags)
        padding_mask = None if mask is None else ~mask
        pooled = self.pooling(encoded, stored_pattern_padding_mask=padding_mask)
        pooled = pooled.reshape(bags.shape[0], 2 * self.num_class_queries, self.hidden_dim)
        k = self.num_class_queries
        positive_repr = pooled[:, :k].mean(dim=1)
        negative_repr = pooled[:, k:].mean(dim=1)
        positive_score = self.positive_scorer(positive_repr).squeeze(-1)
        negative_score = self.negative_scorer(negative_repr).squeeze(-1)
        evidence_gap = positive_score - negative_score
        if self.classifier_mode == "evidence_difference":
            logits = evidence_gap
        else:
            concatenated = torch.cat([positive_repr, negative_repr, positive_repr - negative_repr], dim=-1)
            logits = self.concat_classifier(concatenated).squeeze(-1)

        query_pos, query_neg = self.class_queries()
        raw_margin = (
            self.margin_loss(positive_score, negative_score, labels)
            if labels is not None
            else logits.sum() * 0.0
        )
        raw_diversity = self.diversity_loss()
        output: dict[str, torch.Tensor | None] = {
            "logits": logits,
            "logit": logits,
            "positive_score": positive_score,
            "negative_score": negative_score,
            "evidence_gap": evidence_gap,
            "positive_repr": positive_repr,
            "negative_repr": negative_repr,
            "query_pos": query_pos,
            "query_neg": query_neg,
            "loss_margin": raw_margin,
            "loss_diversity": raw_diversity,
        }
        if return_attention:
            positive_attention, negative_attention = self._class_attention(encoded, mask, padding_mask)
            output["positive_attention"] = positive_attention
            output["negative_attention"] = negative_attention
        return output
