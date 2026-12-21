"""
Script 06 — Agent detection: ceilings, scaling with m, a fair null, and a joint self-model.

Detector score for an episode of m flip patterns:
    log p(f_{1:m}) under Eq. 3, marginalised over h (uniform)
  - log p(f_{1:m}) under independent per-entity rates with a Beta(1,1) prior
Both sides are marginal likelihoods, so neither is fitted to the scored episode.

Likelihoods p(f | c):
    A        learned self-active model, per entity (checkpoint seed = run seed)
    D_prime  true per-entity probabilities
    D        true joint model (one responsive entity struck per action; background 0.5)
    A_mix    learned joint self-model (8-component mixture head, same 2e4 own steps)
All four are scored on all 8 entities against the same null.  `*_resp` repeats the
per-entity and true-joint scores on the 4 responsive entities only (model and null).

Source pairs (positive vs negative, 1000 episodes each):
    matched  clone with goal h        vs independent flips at the clone's true
             per-entity rates for that same h (paired by h)
    field    clone                    vs the non-agent field of script 04 (other rates)
    random   clone acting uniformly   vs independent flips at that agent's rates
    random_uniform   as `random`, but the detector averages over c uniformly (no goal)

Also written: goal error on script 04's own clone episodes, and script 04's
plug-in-null AUC recomputed on those episodes as a regression check.

Usage:
    python scripts/06_detection.py --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
from scipy.special import gammaln, logsumexp
from sklearn.metrics import roc_auc_score

from rofm import other_agent as oa
from rofm.models import build_active, build_active_mixture
from rofm.trainer import ckpt_path, load_best_model

ROOT = Path(__file__).resolve().parent.parent

N, NC, NR = oa.N_ENTITIES, oa.NC, oa.N_CONTROL
MS = [8, 32, 128, 512]
ERR_MS = [8, 32, 128]
RESP = np.arange(NR)
PAIRS = {
    "matched": ("clone", "matched"),
    "field": ("clone", "field"),
    "random": ("random_agent", "random_matched"),
    "random_uniform": ("random_agent", "random_matched"),
}


def bits(pats: np.ndarray) -> np.ndarray:
    return ((pats[..., None] >> np.arange(N)) & 1).astype(float)


# ─────────────────────────────── likelihoods ──


def true_marginals(pos: np.ndarray) -> np.ndarray:
    """(64, 8) true p(flip_i | u=1, c)."""
    return np.c_[oa.ro.true_flip_map(pos), np.full((NC, N - NR), oa.P_BG_RAND)]


def true_joint_table(pos: np.ndarray) -> np.ndarray:
    """(256, 64) true log p(pattern | c) over all 8 entities."""
    bg = oa.PATTERNS[:, NR:]
    ll_bg = bg.sum(1) * np.log(oa.P_BG_RAND) + (1 - bg).sum(1) * np.log(1 - oa.P_BG_RAND)
    return oa.loglik_mixture(pos[:NR], RESP) + ll_bg[:, None]


def goal_table(LL: np.ndarray) -> np.ndarray:
    """(256, 64h) log Σ_c p(c|h) p(pattern|c): one step's evidence for each goal."""
    return logsumexp(oa._LOG_PCH[None, :, :] + LL[:, None, :], axis=2)


def goal_loglik(M: np.ndarray, pats: np.ndarray, m: int) -> np.ndarray:
    """(E, 64h) log p(f_{1:m} | h)."""
    return M[pats[:, :m]].sum(1)


def log_marginal(M: np.ndarray, pats: np.ndarray, m: int) -> np.ndarray:
    """(E,) log p(f_{1:m}) with a uniform prior over h."""
    return logsumexp(goal_loglik(M, pats, m), axis=1) - np.log(M.shape[1])


def null_beta(pats: np.ndarray, m: int, entities=None) -> np.ndarray:
    """(E,) log marginal likelihood of independent Bernoulli entities, Beta(1,1) rates."""
    k = bits(pats[:, :m]).sum(1)  # (E, 8)
    if entities is not None:
        k = k[:, list(entities)]
    return (gammaln(k + 1) + gammaln(m - k + 1) - gammaln(m + 2)).sum(1)


# ─────────────────────────────── sources ──


def make_sources(
    pos: np.ndarray, rng, P_true: np.ndarray, T: int, h: np.ndarray | None = None, E: int = oa.N_EPISODES
) -> dict:
    h = rng.integers(0, NC, E) if h is None else h
    E = len(h)
    pch = np.exp(oa._LOG_PCH[h])
    c = (rng.random((E, T, 1)) > pch.cumsum(1)[:, None, :]).sum(2).clip(0, NC - 1)

    def independent(rates):  # rates (E, 8)
        f = (rng.random((E, T, N)) < rates[:, None, :]).astype(int)
        return (f << np.arange(N)).sum(2)

    h_field = rng.integers(0, NC, E)
    d = oa._torus_dist(pos[:, 0], pos[:, 1], oa.GRID[h_field, 0], oa.GRID[h_field, 1])
    field = 0.5 * np.exp(-(d**2) / (2 * oa.WIND_SIGMA**2)) + 0.05
    return {
        "h": h,
        "clone": oa.simulate_actions(c, pos, rng),
        "matched": independent(pch @ P_true),  # same h as the clone
        "field": independent(field),
        "random_agent": oa.simulate_actions(rng.integers(0, NC, (E, T)), pos, rng),
        "random_matched": independent(np.tile(P_true.mean(0), (E, 1))),
    }


# ─────────────────────────────── evaluation ──


def auc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    y = np.r_[np.ones(len(pos_scores)), np.zeros(len(neg_scores))]
    return float(roc_auc_score(y, np.r_[pos_scores, neg_scores]))


def detection(tables: dict, src: dict) -> dict:
    """tables: name -> (LL (256, 64), entity subset or None)."""
    out = {}
    for name, (LL, sub) in tables.items():
        M = goal_table(LL)
        unif = logsumexp(LL, axis=1) - np.log(NC)  # (256,)
        out[name] = {}
        for pair, (a, b) in PAIRS.items():
            out[name][pair] = {}
            for m in MS:
                s = []
                for key in (a, b):
                    x = src[key]
                    lm = unif[x[:, :m]].sum(1) if pair == "random_uniform" else log_marginal(M, x, m)
                    s.append(lm - null_beta(x, m, sub))
                out[name][pair][str(m)] = auc(*s)
    return out


def goal_error(LL: np.ndarray, pats: np.ndarray, h: np.ndarray, rng) -> dict:
    M = goal_table(LL)
    out = {}
    for m in ERR_MS:
        lp = goal_loglik(M, pats, m)
        lp -= logsumexp(lp, axis=1, keepdims=True)
        h_hat = (np.exp(lp) + rng.random(lp.shape) * 1e-12).argmax(1)
        out[str(m)] = float(oa.ro.torus(oa.GRID[h_hat], oa.GRID[h]).mean())
    return out


def plugin_auc(LL: np.ndarray, ep: dict, sub) -> dict:
    """script 04's matched-rate score (rates fitted to the scored episode)."""
    M = goal_table(LL)
    b_c = oa.generic_baseline_loglik(ep["clone"], sub)
    b_w = oa.generic_baseline_loglik(ep["wind_matched"], sub)
    return {
        str(m): auc(log_marginal(M, ep["clone"], m) / m - b_c[m], log_marginal(M, ep["wind_matched"], m) / m - b_w[m])
        for m in ERR_MS
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = dict(np.load(ROOT / "outputs" / "datasets" / "env3_p1.0_test.npz"))
    ids, pos = d["id_embeddings"], d["entity_positions"]
    ckpt = ROOT / "outputs" / "checkpoints"
    out_dir = ROOT / "outputs" / "results" / "detection"
    out_dir.mkdir(parents=True, exist_ok=True)
    P_true = true_marginals(pos)
    resp_cols = oa.PATTERNS[:, :NR]

    def factorised_resp(P):
        """Per-entity log-lik over the responsive entities only, (256, 64)."""
        Q = np.clip(P[:, :NR], 1e-6, 1 - 1e-6)
        return resp_cols @ np.log(Q).T + (1 - resp_cols) @ np.log(1 - Q).T

    for seed in args.seeds:
        ck = partial(ckpt_path, ckpt, seed)
        active = load_best_model(build_active(3, 5), ck("active"), device)
        mixture = load_best_model(build_active_mixture(3, 5), ck("activemix"), device)
        P_A = oa.ro.predicted_flip_map(active, ids, device)
        full = {
            "A": oa.loglik_factorised(P_A),
            "D_prime": oa.loglik_factorised(P_true),
            "D": true_joint_table(pos),
            "A_mix": oa.loglik_joint_model(mixture, ids, device),
        }
        tables = {k: (v, None) for k, v in full.items()}
        tables["A_resp"] = (factorised_resp(P_A), RESP)
        tables["D_prime_resp"] = (factorised_resp(P_true), RESP)
        tables["D_resp"] = (oa.loglik_mixture(pos[:NR], RESP), RESP)

        src = make_sources(pos, np.random.default_rng(30_000 + seed), P_true, T=max(MS))
        ep = oa.make_episodes(pos, np.random.default_rng(10_000 + seed), P_true)  # script 04's
        mrng = np.random.default_rng(seed)
        res = {
            "seed": seed,
            "auc": detection(tables, src),
            "err": {k: goal_error(v, ep["clone"], ep["h"], mrng) for k, v in full.items()},
            "plugin_auc": {k: plugin_auc(full[k], ep, None) for k in ("A", "D_prime", "A_mix")},
        }
        res["plugin_auc"]["D_resp"] = plugin_auc(tables["D_resp"][0], ep, RESP)
        (out_dir / f"detection_seed{seed}.json").write_text(json.dumps(res))
        print(f"seed{seed} done", flush=True)

    runs = [json.loads((out_dir / f"detection_seed{s}.json").read_text()) for s in args.seeds]

    def cell(*keys):
        v = []
        for r in runs:
            x = r
            for k in keys:
                x = x[k]
            v.append(x)
        return f"{np.mean(v):.3f}±{np.std(v):.3f}"

    for pair in PAIRS:
        print(f"\nAUC, {pair} (Beta-Bernoulli null)   m = {MS}")
        for name in runs[0]["auc"]:
            print(f"  {name:13s}" + "  ".join(cell("auc", name, pair, str(m)) for m in MS))
    print(f"\nAUC, matched, plug-in null, script 04 episodes   m = {ERR_MS}")
    for name in runs[0]["plugin_auc"]:
        print(f"  {name:13s}" + "  ".join(cell("plugin_auc", name, str(m)) for m in ERR_MS))
    print(f"\ngoal error (cells), script 04 episodes   m = {ERR_MS}")
    for name in runs[0]["err"]:
        print(f"  {name:13s}" + "  ".join(cell("err", name, str(m)) for m in ERR_MS))


if __name__ == "__main__":
    main()
