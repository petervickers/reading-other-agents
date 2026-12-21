"""Other-agent inference: clone episodes, likelihood tables and posteriors over the goal h."""

from __future__ import annotations

import numpy as np
import torch
from scipy.special import logsumexp

from rofm import readout as ro
from rofm.env import GRID_SIZE, N_CONTROL, N_ENTITIES, P_BG_CTRL, P_BG_RAND, P_HIT, _kernel, _torus_dist

G = GRID_SIZE
NC = G * G
GRID = np.stack([ro.CX, ro.CY], 1)  # (64, 2) cell index -> (x, y)
MS = [1, 2, 4, 8, 16, 32, 64, 128]
M_MAX = 128
CLONE_SPREAD = 1.0
WIND_SIGMA = 2.0
N_EPISODES = 1000
EXAMPLE_EPISODES = 4  # posteriors saved for belief-map figures

# All 256 flip patterns, bit i = entity i.
PATTERNS = ((np.arange(2**N_ENTITIES)[:, None] >> np.arange(N_ENTITIES)) & 1).astype(float)

# log p(c | h): rows h, cols c.
_D_CELLS = ro.torus(GRID[:, None], GRID[None])  # (64, 64)
_LOG_PCH = -(_D_CELLS**2) / (2 * CLONE_SPREAD**2)
_LOG_PCH -= logsumexp(_LOG_PCH, axis=1, keepdims=True)


# ─────────────────────────────── likelihood tables: (256 patterns, 64 loci) ──


def loglik_factorised(P: np.ndarray) -> np.ndarray:
    """P: (64, 8) per-entity flip probs given c.  Returns log p(pattern | c)."""
    P = np.clip(P, 1e-6, 1 - 1e-6)
    return PATTERNS @ np.log(P).T + (1 - PATTERNS) @ np.log(1 - P).T


def loglik_mixture(positions: np.ndarray, responsive: np.ndarray) -> np.ndarray:
    """True generative form over the responsive set; other entities ignored.

    positions: (M, 2) for the entities in `responsive` (M,).
    p(f | c) = Σ_j q_j(c) Π_{i∈R} Bern(f_i; 0.9 if i == j else 0.1)
    """
    d = _torus_dist(positions[:, 0], positions[:, 1], ro.CX, ro.CY)  # (64, M)
    k = _kernel(d)
    logq = np.log(k / k.sum(1, keepdims=True))  # (64, M)
    F = PATTERNS[:, responsive]  # (256, M)
    base = F @ np.full(len(responsive), np.log(P_BG_CTRL)) + (1 - F) @ np.full(len(responsive), np.log(1 - P_BG_CTRL))
    # swapping entity j from "background" to "target"
    swap = F * (np.log(P_HIT) - np.log(P_BG_CTRL)) + (1 - F) * (np.log(1 - P_HIT) - np.log(1 - P_BG_CTRL))
    return base[:, None] + logsumexp(logq[None, :, :] + swap[:, None, :], axis=2)  # (256, 64)


# ─────────────────────────────── episode generation (true physics) ──


def simulate_actions(c: np.ndarray, pos: np.ndarray, rng) -> np.ndarray:
    """c: (E, T) cell indices of clone actions. Returns flip patterns (E, T) as ints."""
    E, T = c.shape
    cx, cy = GRID[c.ravel(), 0], GRID[c.ravel(), 1]
    k = _kernel(_torus_dist(pos[:N_CONTROL, 0], pos[:N_CONTROL, 1], cx, cy))  # (E*T, 4)
    q = k / k.sum(1, keepdims=True)
    tgt = (rng.random((len(q), 1)) > q.cumsum(1)).sum(1).clip(0, N_CONTROL - 1)
    p = np.tile(np.r_[np.full(N_CONTROL, P_BG_CTRL), np.full(N_ENTITIES - N_CONTROL, P_BG_RAND)], (len(q), 1))
    p[np.arange(len(q)), tgt] = P_HIT
    f = (rng.random(p.shape) < p).astype(int)
    return (f << np.arange(N_ENTITIES)).sum(1).reshape(E, T)


def make_episodes(pos: np.ndarray, rng, P_true: np.ndarray | None = None) -> dict:
    E = N_EPISODES
    h = rng.integers(0, NC, E)
    # clone: c ~ p(c | h)
    pch = np.exp(_LOG_PCH[h])  # (E, 64)
    u = rng.random((E, M_MAX, 1))
    c_clone = (u > pch.cumsum(1)[:, None, :]).sum(2).clip(0, NC - 1)  # (E, T)
    # 3a: same physics, c uniform
    c_unif = rng.integers(0, NC, (E, M_MAX))
    # 3b: non-agent field around h_w
    h_w = rng.integers(0, NC, E)
    d = _torus_dist(pos[:, 0], pos[:, 1], GRID[h_w, 0], GRID[h_w, 1])  # (E, 8)
    p_field = 0.5 * np.exp(-(d**2) / (2 * WIND_SIGMA**2)) + 0.05
    f_field = (rng.random((E, M_MAX, N_ENTITIES)) < p_field[:, None, :]).astype(int)
    out_matched = {}
    if P_true is not None:
        # 3c: clone's per-entity marginal rates for home h_m, independent flips
        h_m = rng.integers(0, NC, E)
        p_marg = np.exp(_LOG_PCH[h_m]) @ P_true  # (E, 8)
        f_m = (rng.random((E, M_MAX, N_ENTITIES)) < p_marg[:, None, :]).astype(int)
        out_matched = {"h_matched": h_m, "wind_matched": (f_m << np.arange(N_ENTITIES)).sum(2)}
    return {
        **out_matched,
        "h": h,
        "clone": simulate_actions(c_clone, pos, rng),
        "wind_nogoal": simulate_actions(c_unif, pos, rng),
        "h_field": h_w,
        "wind_field": (f_field << np.arange(N_ENTITIES)).sum(2),
    }


# ─────────────────────────────── inference ──


def step_terms(LL: np.ndarray, pats: np.ndarray) -> np.ndarray:
    """log Σ_c p(c|h) p(f_t|c) for every episode, step, h.  Returns (E, T, 64)."""
    out = np.empty(pats.shape + (NC,))
    for t0 in range(0, pats.shape[1], 8):  # chunk: memory
        L = LL[pats[:, t0 : t0 + 8]]  # (E, t, 64c)
        out[:, t0 : t0 + 8] = logsumexp(_LOG_PCH[None, None] + L[:, :, None, :], axis=3)
    return out  # (E, T, 64h)


def posterior_metrics(
    LL: np.ndarray, pats: np.ndarray, h_true: np.ndarray | None, rng, keep_examples: bool = False
) -> dict:
    cum = np.cumsum(step_terms(LL, pats), axis=1)  # (E, T, 64)
    out = {}
    for m in MS:
        lp = cum[:, m - 1] - np.log(NC)
        log_marg = logsumexp(lp, axis=1)  # log p(f_{1:m})
        post = np.exp(lp - log_marg[:, None])
        # MAP with random tie-breaking (B's posterior is exactly flat)
        jitter = rng.random(post.shape) * 1e-12
        h_hat = (post + jitter).argmax(1)
        ent = -(post * np.log(np.clip(post, 1e-300, None))).sum(1)
        r = {
            "entropy": ent.tolist(),
            "max_p": post.max(1).tolist(),
            "loglik_per_step": (log_marg / m).tolist(),
        }
        if h_true is not None:
            r["err"] = ro.torus(GRID[h_hat], GRID[h_true]).tolist()
        if keep_examples:
            r["examples"] = post[:EXAMPLE_EPISODES].tolist()
        out[m] = r
    return out


def generic_baseline_loglik(pats: np.ndarray, entities=None) -> dict:
    """Per-episode independent Bernoulli rates (k+0.5)/(m+1); mean per-step log-lik.
    `entities`: subset to score (default all 8)."""
    F = ((pats[..., None] >> np.arange(N_ENTITIES)) & 1).astype(float)  # (E, T, 8)
    if entities is not None:
        F = F[..., np.asarray(entities)]
    out = {}
    for m in MS:
        f = F[:, :m]
        rate = (f.sum(1) + 0.5) / (m + 1)  # (E, 8)
        ll = (f * np.log(rate[:, None]) + (1 - f) * np.log(1 - rate[:, None])).sum((1, 2)) / m
        out[m] = ll
    return out


# ─────────────────────────────── model-derived quantities ──


@torch.no_grad()
def passive_flip_map(model, ids, device, n_states=32, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ids_t = torch.tensor(ids, dtype=torch.float32)
    p = np.zeros(len(ids))
    for _ in range(n_states):
        s = torch.tensor(rng.integers(0, 2, len(ids)), dtype=torch.float32)
        p += model(torch.cat([ids_t, s[:, None]], 1)[None].to(device))[1][0, :, 0].cpu().numpy() / n_states
    return np.tile(p, (NC, 1))


@torch.no_grad()
def loglik_joint_model(model, ids, device, n_states=32, seed=0) -> np.ndarray:
    """Joint log p(pattern | u=1, c) from a mixture-head model, (256, 64).
    Probabilities are averaged over random states (as for the per-entity maps)."""
    rng = np.random.default_rng(seed)
    ids_t = torch.tensor(ids, dtype=torch.float32)
    act = ro.encode_actions(ro.CX, ro.CY).to(device)
    F_ = torch.tensor(PATTERNS, dtype=torch.float32, device=device)  # (256, 8)
    acc = []
    for _ in range(n_states):
        s = torch.tensor(rng.integers(0, 2, len(ids)), dtype=torch.float32)
        obs = torch.cat([ids_t, s[:, None]], 1)[None].repeat(NC, 1, 1).to(device)
        log_pi, lp, _ = model.components(obs, act)  # (64,K), (64,8,K)
        ls1, ls0 = torch.nn.functional.logsigmoid(lp), torch.nn.functional.logsigmoid(-lp)
        ll = torch.einsum("fi,cik->cfk", F_, ls1) + torch.einsum("fi,cik->cfk", 1 - F_, ls0)
        acc.append(torch.logsumexp(log_pi[:, None, :] + ll, -1))  # (64, 256)
    L = torch.logsumexp(torch.stack(acc), 0) - np.log(n_states)
    return L.T.cpu().numpy().astype(np.float64)


def summarise(per_m: dict) -> dict:
    return {str(m): {k: float(np.mean(v)) for k, v in r.items() if k != "examples"} for m, r in per_m.items()}
