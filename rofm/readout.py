"""Reading the learned flip map off a forward model's predictions: triangulation, responsive set."""

from __future__ import annotations

import numpy as np
import torch

from rofm.env import GRID_SIZE, N_CONTROL, P_BG_CTRL, P_HIT, _kernel, _torus_dist

G = GRID_SIZE
CX, CY = (a.ravel() for a in np.meshgrid(np.arange(G), np.arange(G), indexing="ij"))


def torus(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    q = np.abs(a - b)
    q = np.minimum(q, G - q)
    return np.sqrt((q**2).sum(-1))


def encode_actions(cx: np.ndarray, cy: np.ndarray) -> torch.Tensor:
    ax, ay = 2 * np.pi * cx / G, 2 * np.pi * cy / G
    a = np.stack([np.ones_like(ax), np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay)], 1)
    return torch.tensor(a, dtype=torch.float32)


# Self/world split: entity i is "responsive to action" iff its per-entity NLL
# gain (passive - active) exceeds this fraction of the largest gain.
# FIXED on 2026-11-19 before the other-agent experiment was run; do not tune.
RESPONSIVE_REL_THRESHOLD = 0.10


def responsive_set(nll_gain: np.ndarray) -> np.ndarray:
    return np.flatnonzero(nll_gain > RESPONSIVE_REL_THRESHOLD * nll_gain.max())


def kernel_flip_map(positions: np.ndarray) -> np.ndarray:
    """(64, M) p(Δs_i=1 | u=1, c) for M responsive entities at `positions` (M, 2)."""
    d = _torus_dist(positions[:, 0], positions[:, 1], CX, CY)
    k = _kernel(d)
    q = k / k.sum(1, keepdims=True)
    return q * P_HIT + (1 - q) * P_BG_CTRL


def true_flip_map(entity_positions: np.ndarray) -> np.ndarray:
    """(64, N_CONTROL) true p(Δs_i=1 | u=1, c)."""
    return kernel_flip_map(entity_positions[:N_CONTROL])


def triangulate(P: np.ndarray, n_sweeps: int = 10) -> np.ndarray:
    """Fit positions (M, 2) whose kernel flip map best matches P (64, M), in least squares.

    Uses the known kernel form. Entities compete through the normalisation of q,
    so the fit is joint: coordinate descent over entities, each searching all
    64 cells with the others held fixed, initialised at the argmax of P.
    The true map is a fixed point, so the oracle error is 0.
    """
    grid = np.stack([CX, CY], 1)
    x = grid[P.argmax(0)].copy()
    for _ in range(n_sweeps):
        changed = False
        for i in range(P.shape[1]):
            cand = np.repeat(x[None], len(grid), 0)  # (64, M, 2)
            cand[:, i] = grid
            sse = np.array([((kernel_flip_map(c) - P) ** 2).sum() for c in cand])
            best = grid[sse.argmin()]
            if not np.array_equal(best, x[i]):
                x[i] = best
                changed = True
        if not changed:
            break
    return x


@torch.no_grad()
def predicted_flip_map(model, ids: np.ndarray, device, n_states: int = 32, seed: int = 0) -> np.ndarray:
    """(64, 8) model p(Δs_i=1 | u=1, c), averaged over random states."""
    rng = np.random.default_rng(seed)
    ids_t = torch.tensor(ids, dtype=torch.float32)
    act = encode_actions(CX, CY).to(device)
    P = np.zeros((G * G, len(ids)))
    for _ in range(n_states):
        s = torch.tensor(rng.integers(0, 2, len(ids)), dtype=torch.float32)
        obs = torch.cat([ids_t, s[:, None]], 1)[None].repeat(G * G, 1, 1).to(device)
        _, p, _ = model(obs, act)
        P += p[..., 0].cpu().numpy() / n_states
    return P


@torch.no_grad()
def per_entity_nll_gain(active, passive, d: dict, device) -> np.ndarray:
    obs = torch.tensor(d["obs"]).to(device)
    act = torch.tensor(d["actions_encoded"]).to(device)
    qa = active(obs, act)[1][..., 0].cpu().numpy()
    qp = passive(obs)[1][..., 0].cpu().numpy()
    perm = d["perm"]
    y = np.take_along_axis(d["states"] ^ d["states_next"], perm, 1)  # slot order

    def nll(p, t):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return -(t * np.log(p) + (1 - t) * np.log(1 - p))

    g = nll(qp, y) - nll(qa, y)  # (N, 8) slot order
    gain = np.zeros(perm.shape[1])
    np.add.at(gain, perm.ravel(), g.ravel())
    return gain / len(y)
