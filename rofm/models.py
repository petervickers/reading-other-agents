"""
Shared Transformer Architecture

PassiveTransformer: observes entities only (no action).
  - input_proj: Linear(feat_dim, d_model)
  - self-attention over entity slots
  - context = mean pool of entity representations
  - per-entity output = sigmoid(linear(cat([x_i, ctx])))
  - also returns entity embeddings h_i = cat([x_i, ctx])

ActiveTransformer: observes entities + action vector.
  - same entity encoding as passive
  - act_q = linear(action_vec) → (1, d_model)
  - context = cross-attention(act_q, entities, entities)
  - per-entity output = sigmoid(linear(cat([x_i, ctx])))

Both return:
  logits: (B, N, 1)  — pre-sigmoid
  probs:  (B, N, 1)  — sigmoid(logits)
  h:      (B, N, 2*d_model)  — entity embeddings (used for probing)

Parameters:
  d_model=64, n_heads=4, n_layers=3, dim_feedforward=128, dropout=0.1
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

D_MODEL = 64
N_HEADS = 4
N_LAYERS = 3
DIM_FF = 128
DROPOUT = 0.1


def _make_head(d_model: int, mlp: bool) -> nn.Module:
    """Per-entity head on cat([x_i, ctx]).

    A linear head makes logit_i = f(x_i) + g(ctx): the (shared) action context
    shifts every entity equally, so entity x action interactions such as
    'entity i flips when the locus is near it' are unrepresentable. The MLP
    head (default) allows that interaction.
    """
    if not mlp:
        return nn.Linear(2 * d_model, 1)
    return nn.Sequential(nn.Linear(2 * d_model, 2 * d_model), nn.ReLU(), nn.Linear(2 * d_model, 1))


class PassiveTransformer(nn.Module):
    """
    Passive (action-free) entity-wise transition predictor.

    Args:
        feat_dim: dimensionality of each entity's observation vector.
        d_model:  transformer hidden size.
        n_heads:  number of attention heads.
        n_layers: number of transformer encoder layers.
        dim_feedforward: FFN hidden size.
        dropout:  dropout rate.
    """

    def __init__(
        self,
        feat_dim: int,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        n_layers: int = N_LAYERS,
        dim_feedforward: int = DIM_FF,
        dropout: float = DROPOUT,
        mlp_head: bool = True,
    ):
        super().__init__()
        self.d_model = d_model

        # Project variable feat_dim → d_model
        self.input_proj = nn.Linear(feat_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # Output head: cat([x_i, ctx]) → logit
        self.output_head = _make_head(d_model, mlp_head)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            obs: (B, N, feat_dim)

        Returns:
            logits: (B, N, 1)
            probs:  (B, N, 1)
            h:      (B, N, 2*d_model)  entity embeddings
        """
        B, N, _ = obs.shape

        # Entity representations via self-attention
        x = self.input_proj(obs)  # (B, N, d_model)
        x = self.encoder(x)  # (B, N, d_model)

        # Global context: mean pool
        ctx = x.mean(dim=1, keepdim=True).expand(B, N, self.d_model)  # (B, N, d_model)

        # Entity embeddings
        h = torch.cat([x, ctx], dim=-1)  # (B, N, 2*d_model)

        logits = self.output_head(h)  # (B, N, 1)
        probs = torch.sigmoid(logits)

        return logits, probs, h


class ActiveTransformer(nn.Module):
    """
    Action-conditioned entity-wise transition predictor.

    The action vector is projected into a query that attends over entity
    representations to form the context used for per-entity predictions.

    Args:
        feat_dim:   dimensionality of each entity's observation vector.
        action_dim: dimensionality of the action encoding vector.
        d_model:    transformer hidden size.
        n_heads:    number of attention heads.
        n_layers:   number of transformer encoder layers.
        dim_feedforward: FFN hidden size.
        dropout:    dropout rate.
    """

    def __init__(
        self,
        feat_dim: int,
        action_dim: int,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        n_layers: int = N_LAYERS,
        dim_feedforward: int = DIM_FF,
        dropout: float = DROPOUT,
        mlp_head: bool = True,
    ):
        super().__init__()
        self.d_model = d_model

        # Project variable feat_dim → d_model
        self.input_proj = nn.Linear(feat_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # Project action vector → query for cross-attention
        self.action_proj = nn.Linear(action_dim, d_model)

        # Cross-attention: action query attends to entity representations
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

        # Output head
        self.output_head = _make_head(d_model, mlp_head)

    def forward(self, obs: torch.Tensor, action_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            obs:        (B, N, feat_dim)
            action_vec: (B, action_dim)

        Returns:
            logits: (B, N, 1)
            probs:  (B, N, 1)
            h:      (B, N, 2*d_model)  entity embeddings
        """
        B, N, _ = obs.shape

        # Entity representations
        x = self.input_proj(obs)  # (B, N, d_model)
        x = self.encoder(x)  # (B, N, d_model)

        # Action query
        act_q = self.action_proj(action_vec).unsqueeze(1)  # (B, 1, d_model)

        # Cross-attention: action attends to entities
        ctx_single, _ = self.cross_attn(
            query=act_q,
            key=x,
            value=x,
        )  # (B, 1, d_model)

        # Broadcast context to all entities
        ctx = ctx_single.expand(B, N, self.d_model)  # (B, N, d_model)

        # Entity embeddings
        h = torch.cat([x, ctx], dim=-1)  # (B, N, 2*d_model)

        logits = self.output_head(h)  # (B, N, 1)
        probs = torch.sigmoid(logits)

        return logits, probs, h


class MixtureActiveTransformer(ActiveTransformer):
    """Active model with a joint (mixture-of-Bernoullis) head over entities.

    p(Δs | s, a) = Σ_k π_k(ctx) Π_i Bern(Δs_i; σ(l_ik)),
    where π = softmax(Linear(ctx)) depends on the action context and
    l_ik = MLP(cat([x_i, ctx]))_k is per entity and component. Flips are
    independent *given the component*, not given the action, so the model can
    represent "one target is struck at a time". Permutation-equivariant over
    entity slots like the factorised model.

    forward() returns the per-entity marginals Σ_k π_k σ(l_ik) so that map
    read-out and per-entity responsiveness use the same code as before;
    log_prob() gives the joint likelihood used for training and inference.
    """

    def __init__(self, feat_dim: int, action_dim: int, n_components: int = 8, u_only: bool = False, **kwargs):
        super().__init__(feat_dim, action_dim, **kwargs)
        # u_only: the model sees whether it acted (dim 0 of the action code) but not where.
        mask = torch.zeros(action_dim) if u_only else torch.ones(action_dim)
        mask[0] = 1.0
        self.register_buffer("action_mask", mask)
        d = self.d_model
        self.K = n_components
        self.output_head = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.ReLU(), nn.Linear(2 * d, self.K))
        self.mix_head = nn.Linear(d, self.K)

    def components(self, obs: torch.Tensor, action_vec: torch.Tensor):
        """Returns log_pi (B, K), component logits (B, N, K), h (B, N, 2d)."""
        B, N, _ = obs.shape
        x = self.encoder(self.input_proj(obs))
        act_q = self.action_proj(action_vec * self.action_mask).unsqueeze(1)
        ctx_single, _ = self.cross_attn(query=act_q, key=x, value=x)
        h = torch.cat([x, ctx_single.expand(B, N, self.d_model)], dim=-1)
        return self.mix_head(ctx_single[:, 0]).log_softmax(-1), self.output_head(h), h

    def forward(self, obs: torch.Tensor, action_vec: torch.Tensor):
        log_pi, lp, h = self.components(obs, action_vec)
        probs = (log_pi.exp()[:, None, :] * torch.sigmoid(lp)).sum(-1, keepdim=True)
        probs = probs.clamp(1e-6, 1 - 1e-6)
        return torch.logit(probs), probs, h

    def log_prob(self, obs: torch.Tensor, action_vec: torch.Tensor, delta_s: torch.Tensor) -> torch.Tensor:
        """Joint log p(Δs | s, a), (B,). delta_s: (B, N) in slot order."""
        log_pi, lp, _ = self.components(obs, action_vec)
        ll = -F.binary_cross_entropy_with_logits(lp, delta_s[:, :, None].expand_as(lp), reduction="none").sum(
            1
        )  # (B, K)
        return torch.logsumexp(log_pi + ll, -1)


def build_passive(feat_dim: int, **kwargs) -> PassiveTransformer:
    """Convenience constructor with default hyperparameters."""
    return PassiveTransformer(feat_dim=feat_dim, **kwargs)


def build_active(feat_dim: int, action_dim: int, **kwargs) -> ActiveTransformer:
    """Convenience constructor with default hyperparameters."""
    return ActiveTransformer(feat_dim=feat_dim, action_dim=action_dim, **kwargs)


def build_active_mixture(
    feat_dim: int, action_dim: int, n_components: int = 8, u_only: bool = False, **kwargs
) -> MixtureActiveTransformer:
    return MixtureActiveTransformer(
        feat_dim=feat_dim, action_dim=action_dim, n_components=n_components, u_only=u_only, **kwargs
    )
