"""
Paper environment — exactly as described in neurips_2024.tex.

Eight entities: entities 0–3 controllable (g_i=1), entities 4–7 random (g_i=0).
Entity positions are fixed per environment instance, resampled across instances.
Observation: [id0, id1, state]  — 2D identity embedding + binary state, NO position info.
Action:      [u, cos(2πcx/8), sin(2πcx/8), cos(2πcy/8), sin(2πcy/8)]  (action_dim=5)

Dynamics when u=0 (noop):
  controllable entities flip with P_BG_CTRL = 0.1
  random entities flip with P_BG_RAND = 0.5

Dynamics when u=1 (intervention):
  select ONE target entity ∝ K(d(x_i, c_t)) over controllable entities, σ=2
  targeted entity flips with p=P_HIT * p_world + P_BG_CTRL * (1 - p_world)
  non-targeted controllable entities flip with P_BG_CTRL = 0.1
  random entities flip with P_BG_RAND = 0.5 (unaffected by action)

distances_to_target: (N, 8) float32 — d(x_i, c_t) per sample (NaN when u=0)
loci:                (N, 2) int32  — (cx, cy) per sample
entity_positions:    (8, 2) int32  — fixed entity positions for this env instance
"""

from __future__ import annotations

import numpy as np

N_ENTITIES = 8
N_CONTROL = 4  # entities 0–3
N_RANDOM = 4  # entities 4–7
FEAT_DIM = 3  # [id0, id1, state]
ACTION_DIM = 5  # [u, cos_cx, sin_cx, cos_cy, sin_cy]
GRID_SIZE = 8
SIGMA = 2.0

P_BG_CTRL = 0.1  # background / non-targeted controllable flip rate
P_BG_RAND = 0.5  # random entity flip rate (constant)
P_HIT = 0.9  # targeted entity flip probability at p_world=1

G_MASK = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int32)


def _torus_dist(px: np.ndarray, py: np.ndarray, cx: np.ndarray, cy: np.ndarray) -> np.ndarray:
    """
    Vectorised toroidal distance.
    px, py: (8,) or broadcastable entity coords
    cx, cy: (N,) per-sample locus coords
    Returns (N, 8).
    """
    dx = np.abs(px[np.newaxis, :].astype(float) - cx[:, np.newaxis])
    dy = np.abs(py[np.newaxis, :].astype(float) - cy[:, np.newaxis])
    dx = np.minimum(dx, GRID_SIZE - dx)
    dy = np.minimum(dy, GRID_SIZE - dy)
    return np.sqrt(dx**2 + dy**2).astype(np.float32)  # (N, 8)


def _kernel(d: np.ndarray) -> np.ndarray:
    return np.exp(-(d**2) / (2.0 * SIGMA**2))


def _vectorised_categorical(probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Sample one category per row from (N, K) probability array.
    Returns (N,) int indices.
    """
    cumprobs = probs.cumsum(axis=1)
    u = rng.random(size=(len(probs), 1))
    return (u > cumprobs).sum(axis=1).clip(0, probs.shape[1] - 1)


class EnvPaper:
    """
    The environment described in the NeurIPS 2024 paper.

    Fixed per environment instance:
      - Entity positions (x_i, y_i) on 8×8 toroidal grid.
      - 2D identity embeddings for each entity.
    """

    def __init__(self, seed: int = 0):
        self.seed = seed
        rng = np.random.default_rng(seed)

        self.n_entities = N_ENTITIES
        self.feat_dim = FEAT_DIM
        self.action_dim = ACTION_DIM
        self.grid_size = GRID_SIZE
        self.g_mask = G_MASK.copy()

        # Fixed entity positions on 8×8 grid
        self.entity_positions = rng.integers(0, GRID_SIZE, size=(N_ENTITIES, 2), dtype=np.int32)

        # Fixed 2D identity embeddings (standard normal, independent of position)
        self.id_embeddings = rng.standard_normal(size=(N_ENTITIES, 2)).astype(np.float32)

        # Schema compatibility fields
        self.hidden_distances = np.full(N_ENTITIES, np.nan, dtype=np.float32)
        self.responsivities = np.full(N_ENTITIES, np.nan, dtype=np.float32)
        self.locus = np.array([0, 0], dtype=np.int32)  # not used (moving locus)

    def generate_split(
        self,
        n_samples: int,
        p_world: float,
        split_seed: int | None = None,
    ) -> dict:
        """
        Generate a dataset split. Fully vectorised.

        p_world scales the hit probability:
          p_hit_eff = p_world * P_HIT + (1 - p_world) * P_BG_CTRL
        At p_world=0: p_hit_eff == P_BG_CTRL == miss rate → I(Δs_i; a) = 0 (decoupled).
        """
        rng = np.random.default_rng(split_seed if split_seed is not None else self.seed + 1)
        N = n_samples

        pos = self.entity_positions  # (8, 2)
        px, py = pos[:, 0], pos[:, 1]  # (8,)

        # --- Per-sample actions ---
        u = rng.integers(0, 2, size=(N,), dtype=np.int32)  # 0=noop, 1=flip
        cx = rng.integers(0, GRID_SIZE, size=(N,), dtype=np.int32)
        cy = rng.integers(0, GRID_SIZE, size=(N,), dtype=np.int32)

        # --- Distances to action locus: (N, 8) ---
        d_all = _torus_dist(px, py, cx, cy)  # (N, 8)

        # distances_to_target: NaN for u=0 samples
        distances_to_target = np.where(u[:, np.newaxis] == 1, d_all, np.nan).astype(np.float32)

        # --- Initial states ---
        states = rng.integers(0, 2, size=(N, N_ENTITIES), dtype=np.int32)

        # --- Build flip probabilities ---
        # Base: background rates for all entities
        #   controllable (0-3): P_BG_CTRL
        #   random (4-7):       P_BG_RAND
        bg = np.where(np.arange(N_ENTITIES) < N_CONTROL, P_BG_CTRL, P_BG_RAND).astype(np.float32)  # (8,)

        p_flip = np.broadcast_to(bg, (N, N_ENTITIES)).copy()  # (N, 8)

        # For u=1 samples, select one target among controllable entities ∝ kernel
        flip_mask = u == 1
        n_flip = flip_mask.sum()

        if n_flip > 0:
            d_ctrl = d_all[flip_mask, :N_CONTROL]  # (n_flip, 4)
            k_ctrl = _kernel(d_ctrl)  # (n_flip, 4)
            row_sums = k_ctrl.sum(axis=1, keepdims=True)
            row_sums = np.where(row_sums > 0, row_sums, 1.0)
            probs = k_ctrl / row_sums  # (n_flip, 4)

            # Sample one target per flip sample
            target_idx = _vectorised_categorical(probs, rng)  # (n_flip,)

            p_hit_eff = float(p_world * P_HIT + (1.0 - p_world) * P_BG_CTRL)

            # Set p_flip for flip samples:
            #   controllable non-target: stays P_BG_CTRL (already set)
            #   target: p_hit_eff
            #   random: P_BG_RAND (already set)
            flip_rows = np.where(flip_mask)[0]  # indices into N
            for row, tgt in zip(flip_rows, target_idx, strict=True):
                p_flip[row, tgt] = p_hit_eff

        # --- Sample next states ---
        rand_draw = rng.random(size=(N, N_ENTITIES)).astype(np.float32)
        flip_events = rand_draw < p_flip  # (N, 8) bool
        states_next = (states.astype(bool) ^ flip_events).astype(np.int32)

        # --- Build permuted observations ---
        perm = np.stack([rng.permutation(N_ENTITIES) for _ in range(N)], axis=0).astype(np.int32)  # (N, 8)

        obs = np.zeros((N, N_ENTITIES, FEAT_DIM), dtype=np.float32)
        # obs[n, slot] = [id0, id1, state] of entity perm[n, slot]
        ids_all = self.id_embeddings  # (8, 2)
        for slot in range(N_ENTITIES):
            eid = perm[:, slot]  # (N,)
            obs[:, slot, 0] = ids_all[eid, 0]
            obs[:, slot, 1] = ids_all[eid, 1]
            obs[:, slot, 2] = states[np.arange(N), eid].astype(np.float32)

        # --- Action encoding ---
        angle_x = 2 * np.pi * cx / GRID_SIZE
        angle_y = 2 * np.pi * cy / GRID_SIZE
        actions_encoded = np.stack(
            [
                u.astype(np.float32),
                np.cos(angle_x).astype(np.float32),
                np.sin(angle_x).astype(np.float32),
                np.cos(angle_y).astype(np.float32),
                np.sin(angle_y).astype(np.float32),
            ],
            axis=1,
        )  # (N, 5)

        # Flat action index for schema compatibility
        actions_flat = (u * GRID_SIZE * GRID_SIZE + cx * GRID_SIZE + cy).astype(np.int32)

        loci = np.stack([cx, cy], axis=1).astype(np.int32)  # (N, 2)

        return {
            "states": states,
            "states_next": states_next,
            "actions": actions_flat,
            "actions_encoded": actions_encoded,
            "obs": obs,
            "perm": perm,
            "id_embeddings": self.id_embeddings,
            "g_mask": self.g_mask,
            "hidden_distances": self.hidden_distances,
            "locus": self.locus,
            "distances_to_locus": np.full((N, N_ENTITIES), np.nan, dtype=np.float32),
            "responsivities": self.responsivities,
            "positions": np.tile(pos[np.newaxis], (N, 1, 1)).astype(np.int32),
            "distances_to_target": distances_to_target,
            "entity_positions": pos,
            "loci": loci,
        }
