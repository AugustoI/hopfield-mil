from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


HOPFIELD_INSTALL_MESSAGE = (
    "The method 'hopfield_pooling' requires the official hopfield-layers package. "
    "Install it inside the project virtual environment with: "
    "pip install git+https://github.com/ml-jku/hopfield-layers"
)


def _load_hopfield_pooling():
    try:
        from hflayers import HopfieldPooling
    except Exception as exc:
        raise ImportError(HOPFIELD_INSTALL_MESSAGE) from exc
    return HopfieldPooling


class HopfieldPoolingMIL(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        dropout: float = 0.0,
        num_heads: int = 1,
        num_queries: int = 1,
        update_steps: int = 1,
        scaling: float | None = 1.0,
        normalize_patterns: bool = True,
        learnable_beta: bool = False,
        beta_initial: float = 1.0,
    ) -> None:
        super().__init__()
        if beta_initial <= 0:
            raise ValueError("beta_initial must be positive")
        HopfieldPooling = _load_hopfield_pooling()
        self.num_heads = int(num_heads)
        self.num_queries = int(num_queries)
        self.learnable_beta = bool(learnable_beta)
        self.beta_initial = float(beta_initial)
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
            scaling=scaling,
            update_steps_max=update_steps,
            normalize_stored_pattern=normalize_patterns,
            normalize_stored_pattern_affine=normalize_patterns,
            normalize_state_pattern=normalize_patterns,
            normalize_state_pattern_affine=normalize_patterns,
            normalize_pattern_projection=normalize_patterns,
            normalize_pattern_projection_affine=normalize_patterns,
            batch_first=True,
            dropout=dropout,
            quantity=num_queries,
        )
        self.classifier = nn.Linear(hidden_dim * num_queries, 1)
        if self.learnable_beta:
            raw_initial = torch.log(torch.expm1(torch.tensor(self.beta_initial, dtype=torch.float32)))
            self.raw_beta = nn.Parameter(raw_initial)
        else:
            self.register_parameter("raw_beta", None)

    def current_beta(self) -> torch.Tensor:
        if self.raw_beta is not None:
            return F.softplus(self.raw_beta)
        scaling = self.pooling.scaling
        if isinstance(scaling, torch.Tensor):
            return scaling.detach().float().mean()
        return torch.tensor(float(scaling), device=self.classifier.weight.device)

    def _apply_learnable_beta(self) -> None:
        if self.raw_beta is None:
            return
        hopfield = getattr(self.pooling, "hopfield", None)
        private_scaling = "_Hopfield__scaling"
        if hopfield is None or not hasattr(hopfield, private_scaling):
            raise RuntimeError(
                "The installed hopfield-layers API is incompatible with learnable beta. "
                "Use hopfield-layers 1.0.2 at commit f56f929c95b77a070ae675ea4f56b6d54d36e730."
            )
        setattr(hopfield, private_scaling, self.current_beta().expand(self.num_heads))

    def forward(
        self,
        bags: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_attention: bool = False,
        return_association: bool = False,
    ) -> dict[str, torch.Tensor]:
        h = self.encoder(bags)
        padding_mask = None if mask is None else ~mask
        self._apply_learnable_beta()
        association = None
        if return_association:
            pooled, association = self._pool_with_association(h, padding_mask)
        else:
            pooled = self.pooling(h, stored_pattern_padding_mask=padding_mask)
        logits = self.classifier(pooled).squeeze(-1)

        output = {"logits": logits}
        if association is not None:
            output["association"] = association
        if return_attention and association is not None:
            output["attention"] = self._attention_from_association(association, h.shape[0], mask)
        elif return_attention:
            output["attention"] = self._extract_attention(h, mask, padding_mask)
        return output

    def _pool_with_association(
        self,
        encoded_bags: torch.Tensor,
        padding_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hopfield = getattr(self.pooling, "hopfield", None)
        if (
            hopfield is None
            or not hasattr(self.pooling, "_prepare_input")
            or not hasattr(hopfield, "_associate")
            or not hasattr(hopfield, "_maybe_transpose")
        ):
            raise RuntimeError(
                "Differentiable associations require hopfield-layers 1.0.2 at commit "
                "f56f929c95b77a070ae675ea4f56b6d54d36e730."
            )
        prepared = self.pooling._prepare_input(encoded_bags)
        associated = hopfield._associate(
            data=prepared,
            return_raw_associations=True,
            stored_pattern_padding_mask=padding_mask,
        )
        pooled = hopfield._maybe_transpose(associated[0])
        if hopfield.association_activation is not None:
            pooled = hopfield.association_activation(pooled)
        return pooled.flatten(start_dim=1), associated[2]

    def _attention_from_association(
        self,
        association: torch.Tensor,
        batch_size: int,
        mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        attention = self._aggregate_association_matrix(association, batch_size=batch_size)
        if attention is None:
            return None
        if mask is not None:
            attention = attention[:, : mask.shape[1]] * mask.float()
            attention = attention / attention.sum(dim=1, keepdim=True).clamp_min(1e-12)
        return attention

    def _extract_attention(
        self,
        encoded_bags: torch.Tensor,
        mask: torch.Tensor | None,
        padding_mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if not hasattr(self.pooling, "get_association_matrix"):
            return None
        assoc = self.pooling.get_association_matrix(
            encoded_bags,
            stored_pattern_padding_mask=padding_mask,
        )
        if assoc is None:
            return None
        return self._attention_from_association(assoc, encoded_bags.shape[0], mask)

    def _aggregate_association_matrix(self, assoc: torch.Tensor, batch_size: int) -> torch.Tensor | None:
        # hflayers commonly returns [batch * heads, queries, instances].
        if assoc.dim() == 4:
            if assoc.shape[0] == batch_size:
                return assoc.mean(dim=(1, 2))
            return assoc.reshape(batch_size, -1, assoc.shape[-2], assoc.shape[-1]).mean(dim=(1, 2))
        if assoc.dim() == 3:
            if assoc.shape[0] == batch_size:
                return assoc.mean(dim=1)
            if assoc.shape[0] % batch_size == 0:
                return assoc.reshape(batch_size, -1, assoc.shape[-2], assoc.shape[-1]).mean(dim=(1, 2))
            if assoc.shape[1] == batch_size:
                return assoc.permute(1, 0, 2).mean(dim=1)
        if assoc.dim() == 2 and assoc.shape[0] == batch_size:
            return assoc
        return None
