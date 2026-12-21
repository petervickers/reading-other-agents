"""
Script 07 — Locating another agent's goal WITHOUT a given scatter p(c | h).

Same episodes, checkpoints and likelihood tables as script 04 (identical rng), but
instead of Eq. 3's supplied Gaussian scatter around h, fit a free per-episode
distribution q(c) over the 64 action loci by EM:

    max_q  Σ_t log Σ_c q(c) p(Δs_t | u=1, c)          (concave in q)

The goal estimate is where q concentrates (circular mean on the torus, and argmax).
Only assumption: within an episode the other agent's actions come from some fixed
distribution over the observer's own action space.

Detection: per-step maximised log-likelihood minus the per-episode independent-rate
baseline (as script 04). No phantom goal: entropy of q, self-active minus true probs.

Usage:  uv run python scripts/07_em_scatter.py --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from rofm import other_agent as oa
from rofm import readout as ro
from rofm.env import N_CONTROL, N_ENTITIES, P_BG_RAND
from rofm.models import build_active, build_passive
from rofm.trainer import load_best_model

ROOT = Path(__file__).resolve().parent.parent

G, NC, GRID = oa.G, oa.NC, oa.GRID
MS = [8, 16, 32, 128]
N_ITER = 300


def em(logL: np.ndarray, n_iter: int = N_ITER):
    """logL: (E, m, 64) log p(Δs_t | c). Returns q (E, 64), max log-lik per step (E,)."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    L = torch.as_tensor(logL, dtype=torch.float64, device=dev)
    logq = torch.full((L.shape[0], NC), -float(np.log(NC)), dtype=torch.float64, device=dev)
    for _ in range(n_iter):
        r = torch.softmax(logq[:, None, :] + L, dim=2)
        logq = torch.log(r.mean(1).clamp_min(1e-300))
    ll = torch.logsumexp(logq[:, None, :] + L, dim=2).sum(1) / L.shape[1]
    return logq.exp().cpu().numpy(), ll.cpu().numpy()


def torus_mean(q: np.ndarray) -> np.ndarray:
    """Circular mean per axis, rounded to the nearest cell. q: (E, 64) -> (E,) cell index."""
    out = []
    for ax in (0, 1):
        ang = 2 * np.pi * GRID[:, ax] / G
        z = q @ np.exp(1j * ang)
        out.append(np.round(np.angle(z) / (2 * np.pi) * G).astype(int) % G)
    return out[0] * G + out[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = dict(np.load(ROOT / "outputs" / "datasets" / "env3_p1.0_test.npz"))
    ids, pos = d["id_embeddings"], d["entity_positions"]
    P_true = np.c_[ro.true_flip_map(pos), np.full((NC, N_ENTITIES - N_CONTROL), P_BG_RAND)]
    LL_Dp = oa.loglik_factorised(P_true)
    out_dir = ROOT / "outputs" / "results" / "other_agent"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckd = ROOT / "outputs" / "checkpoints"

    for seed in args.seeds:
        active = load_best_model(build_active(3, 5), ckd / f"env3_p1.0_active_seed{seed}.pt", device)
        passive = load_best_model(build_passive(3), ckd / f"env3_p1.0_passive_seed{seed}.pt", device)
        tables = {
            "A": oa.loglik_factorised(ro.predicted_flip_map(active, ids, device)),
            "B": oa.loglik_factorised(oa.passive_flip_map(passive, ids, device)),
            "D_prime": LL_Dp,
        }
        ep = oa.make_episodes(pos, np.random.default_rng(10_000 + seed), P_true)  # same episodes as script 04
        res = {"seed": seed, "clone": {}, "wind_nogoal": {}, "wind_field": {}, "wind_matched": {}}
        cache = {}
        for src in ("clone", "wind_nogoal", "wind_field", "wind_matched"):
            for k, LL in tables.items():
                for m in MS:
                    q, ll = em(LL[ep[src][:, :m]])
                    ent = -(q * np.log(np.clip(q, 1e-300, None))).sum(1)
                    cache[(src, k, m)] = (ll, ent)
                    r = {"entropy": float(ent.mean())}
                    if src == "clone":
                        h = ep["h"]
                        r["err_mean"] = float(ro.torus(GRID[torus_mean(q)], GRID[h]).mean())
                        r["err_argmax"] = float(ro.torus(GRID[q.argmax(1)], GRID[h]).mean())
                    res[src].setdefault(k, {})[str(m)] = r
        # detection: EM log-lik minus generic per-episode independent-rate baseline
        for wind in ("wind_field", "wind_matched"):
            res[wind + "_auc"] = {}
            b_c, b_w = oa.generic_baseline_loglik(ep["clone"]), oa.generic_baseline_loglik(ep[wind])
            for k in tables:
                res[wind + "_auc"][k] = {}
                for m in MS:
                    s_c = cache[("clone", k, m)][0] - b_c[m]
                    s_w = cache[(wind, k, m)][0] - b_w[m]
                    y = np.r_[np.ones(len(s_c)), np.zeros(len(s_w))]
                    res[wind + "_auc"][k][str(m)] = float(roc_auc_score(y, np.r_[s_c, s_w]))
        # no phantom goal: entropy of q, A minus D' (paired), no-goal vs goal
        res["entropy_A_minus_Dprime"] = {
            src: {str(m): float(np.mean(cache[(src, "A", m)][1] - cache[(src, "D_prime", m)][1])) for m in MS}
            for src in ("clone", "wind_nogoal")
        }
        with open(out_dir / f"em_scatter_seed{seed}.json", "w") as f:
            json.dump(res, f)
        c = res["clone"]
        print(
            f"seed{seed} err@32 mean/argmax: A {c['A']['32']['err_mean']:.2f}/{c['A']['32']['err_argmax']:.2f}  "
            f"D' {c['D_prime']['32']['err_mean']:.2f}/{c['D_prime']['32']['err_argmax']:.2f}  "
            f"B {c['B']['32']['err_mean']:.2f}  | AUC@32 field {res['wind_field_auc']['A']['32']:.3f} "
            f"matched {res['wind_matched_auc']['A']['32']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
