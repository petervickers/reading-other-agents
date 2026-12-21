"""
Script 04 — Locating another agent's goal by inverting one's own forward model.

One fixed world (EnvPaper seed 0). A clone with hidden home h (uniform over the
64 cells) acts at c_t ~ p(c | h) ∝ exp(-d(c, h)^2 / 2), a discrete Gaussian on
the torus with spread 1. The env's physics produce the flips; the observer
sees only the flip vectors Δs_t ∈ {0,1}^8.

Posterior over h (uniform prior):
    log p(h | Δs_{1:m}) = Σ_t log Σ_c p(c | h) p(Δs_t | c) + const
Conditions differ only in the likelihood p(Δs | c):
    A   learned active model, factorised: Π_i p_model(Δs_i | u=1, c), all 8 entities
    A'  triangulated x̂ + true generative form (mixture over target, σ=2, 0.9/0.1),
        over the learned responsive set (threshold from script 03); others ignored
    C   A' with all 8 entities treated as responsive (x̂ triangulated for all 8)
    B   passive model, factorised (constant in c, so the posterior is flat: the floor)
    D   true positions + true generative model
    D'  true per-entity marginals, factorised like A
        (A vs D' = learning error; D' vs D = cost of factorising)

Controls (specified 2026-11-19; 3a criterion revised and 3c added after seeing the
seed-0 test run — the revision was to the comparison, not to a threshold):
    3a "wind, no goal": same physics, c_t uniform each step. Pass: A no more confident
       than D' (the factorised oracle) on the same episodes, within the seed spread.
       D' - D is reported separately as the overconfidence due to factorisation, and
       A - D' is also reported on clone episodes: similar values on wind and clone
       mean general miscalibration, not an invented goal.
    3b "wind, non-agent field": each entity flips independently with
       p = 0.5 exp(-d(x_i, h)^2 / (2·2^2)) + 0.05. Score = mean per-step log
       marginal likelihood under A minus under a per-episode independent-Bernoulli
       baseline (rates (k+0.5)/(m+1)). Pass: clone vs wind AUC >= 0.9 at m=16.
    3c "wind, matched marginals": independent flips with each entity's rate equal to
       the clone's marginal rate for a hidden home h (p_i(h) = Σ_c p(c|h) p_i(c)), but
       no single-target structure. Expected: A ≈ 0.5 (factorised, so it sees only
       rates); A', D (mixture over targets) should separate.
    For A' and D, which ignore non-responsive entities, the generic baseline is fitted
    on the same entity subset so that the score compares like with like.

The other agent acts (u = 1) on every step.

Episodes have length 32; smaller m uses the first m steps (paired across m and
across conditions).

Usage:
    uv run python scripts/04_other_agent.py --seeds 0 1 2 3 4
    uv run python scripts/04_other_agent.py --ckpt_dir outputs/checkpoints/nsweep/N1000 --tag _nsweep_N1000
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from rofm import readout as ro
from rofm.env import N_CONTROL, N_ENTITIES, P_BG_RAND
from rofm.models import build_active, build_active_mixture, build_passive
from rofm.other_agent import (
    EXAMPLE_EPISODES,
    GRID,
    MS,
    NC,
    generic_baseline_loglik,
    loglik_factorised,
    loglik_joint_model,
    loglik_mixture,
    make_episodes,
    passive_flip_map,
    posterior_metrics,
    summarise,
)
from rofm.trainer import ckpt_path, load_best_model

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--ckpt_dir", type=Path, default=ROOT / "outputs" / "checkpoints")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = dict(np.load(ROOT / "outputs" / "datasets" / "env3_p1.0_test.npz"))
    ids, pos = d["id_embeddings"], d["entity_positions"]
    out_dir = ROOT / "outputs" / "results" / "other_agent"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Oracle tables (model-independent)
    LL_D = loglik_mixture(pos[:N_CONTROL], np.arange(N_CONTROL))
    P_true = np.c_[ro.true_flip_map(pos), np.full((NC, N_ENTITIES - N_CONTROL), P_BG_RAND)]
    LL_Dp = loglik_factorised(P_true)

    for seed in args.seeds:
        ck = partial(ckpt_path, args.ckpt_dir, seed)
        active = load_best_model(build_active(3, 5), ck("active"), device)
        passive = load_best_model(build_passive(3), ck("passive"), device)

        # Self phase: learned map + learned self/world split
        P_A = ro.predicted_flip_map(active, ids, device)  # (64, 8)
        gain = ro.per_entity_nll_gain(active, passive, d, device)
        R = ro.responsive_set(gain)
        x_hat_R = ro.triangulate(P_A[:, R]) if len(R) else np.zeros((0, 2), int)
        x_hat_all = ro.triangulate(P_A)

        mix = {}
        for role, key in (("activemix", "A_mix"), ("activemixu", "A_mixu")):
            if ck(role).exists():
                mm = load_best_model(build_active_mixture(3, 5, u_only=role == "activemixu"), ck(role), device)
                mix[key] = (mm, loglik_joint_model(mm, ids, device))
        tables = {
            "A": loglik_factorised(P_A),
            "A_prime": loglik_mixture(x_hat_R, R) if len(R) else np.zeros((256, NC)),
            "C": loglik_mixture(x_hat_all, np.arange(N_ENTITIES)),
            "B": loglik_factorised(passive_flip_map(passive, ids, device)),
            "D": LL_D,
            "D_prime": LL_Dp,
            **{k: v[1] for k, v in mix.items()},  # last: keeps earlier conditions' rng draws unchanged
        }

        rng = np.random.default_rng(10_000 + seed)
        ep = make_episodes(pos, rng, P_true)
        res = {
            "seed": seed,
            "ckpt_dir": str(args.ckpt_dir),
            "responsive_set": R.tolist(),
            "nll_gain": gain.tolist(),
            "x_hat_responsive": x_hat_R.tolist(),
            "x_hat_all": x_hat_all.tolist(),
            "map_err_responsive": float(ro.torus(x_hat_R[np.isin(R, range(N_CONTROL))], pos[R[R < N_CONTROL]]).mean())
            if (R < N_CONTROL).any()
            else None,
            "chance_err": float(ro.torus(GRID[:, None], GRID[None]).mean()),
            "h_examples": ep["h"][:EXAMPLE_EPISODES].tolist(),
            **{f"nll_gain_{k}": ro.per_entity_nll_gain(v[0], passive, d, device).tolist() for k, v in mix.items()},
            **{
                f"corr_map_{k}": [
                    float(np.corrcoef(ro.predicted_flip_map(v[0], ids, device)[:, i], P_true[:, i])[0, 1])
                    if k == "A_mix"
                    else float("nan")
                    for i in range(N_CONTROL)
                ]
                for k, v in mix.items()
            },
        }

        mrng = np.random.default_rng(seed)
        full = {}
        for name, LL in tables.items():
            full[name] = posterior_metrics(LL, ep["clone"], ep["h"], mrng, keep_examples=name in ("A", "B", "D"))
        res["clone"] = {k: summarise(v) for k, v in full.items()}
        res["clone_examples"] = {k: {str(m): full[k][m]["examples"] for m in (1, 4, 16)} for k in ("A", "B", "D")}

        # 3a: no goal — A vs D' (both factorised); D' - D = factorisation overconfidence
        w3a = {k: posterior_metrics(tables[k], ep["wind_nogoal"], None, mrng) for k in ("A", "D", "D_prime", *mix)}
        res["wind_nogoal"] = {k: summarise(v) for k, v in w3a.items()}

        def paired(x, y, m):
            return {
                "entropy": float(np.mean(np.array(x[m]["entropy"]) - y[m]["entropy"])),
                "max_p": float(np.mean(np.array(x[m]["max_p"]) - y[m]["max_p"])),
                "frac_more_confident": float(np.mean(np.array(x[m]["entropy"]) < np.array(y[m]["entropy"]))),
            }

        res["wind_nogoal_paired"] = {
            str(m): {
                "A_minus_Dprime": paired(w3a["A"], w3a["D_prime"], m),
                "Dprime_minus_D": paired(w3a["D_prime"], w3a["D"], m),
                "A_minus_D": paired(w3a["A"], w3a["D"], m),
                **{f"{k}_minus_D": paired(w3a[k], w3a["D"], m) for k in mix},
            }
            for m in MS
        }
        res["clone_paired"] = {
            str(m): {
                "A_minus_Dprime": paired(full["A"], full["D_prime"], m),
                "Dprime_minus_D": paired(full["D_prime"], full["D"], m),
            }
            for m in MS
        }

        # 3b / 3c: agent vs non-agent sources. Score = loglik_cond - generic baseline
        # on the same entity subset the condition models.
        subsets = {
            "A": None,
            "D_prime": None,
            "A_prime": R,
            "D": np.arange(N_CONTROL),
            "B": None,
            **{k: None for k in mix},
        }
        for wind in ("wind_field", "wind_matched"):
            res[wind] = {}
            for cond, sub in subsets.items():
                if cond == "A_prime" and not len(R):
                    continue
                w = posterior_metrics(tables[cond], ep[wind], None, mrng)
                b_c, b_w = generic_baseline_loglik(ep["clone"], sub), generic_baseline_loglik(ep[wind], sub)
                res[wind][cond] = {}
                for m in MS:
                    s_c = np.array(full[cond][m]["loglik_per_step"]) - b_c[m]
                    s_w = np.array(w[m]["loglik_per_step"]) - b_w[m]
                    y = np.r_[np.ones(len(s_c)), np.zeros(len(s_w))]
                    res[wind][cond][str(m)] = {
                        "auc": float(roc_auc_score(y, np.r_[s_c, s_w])),
                        "score_clone_mean": float(s_c.mean()),
                        "score_wind_mean": float(s_w.mean()),
                    }

        with open(out_dir / f"other_agent{args.tag}_seed{seed}.json", "w") as f:
            json.dump(res, f)

        line = "  ".join(f"{k}={res['clone'][k]['8']['err']:.2f}" for k in tables)
        print(
            f"seed{seed}  R={R.tolist()}  err@m=8: {line}  |  m=128 A={res['clone']['A']['128']['err']:.2f} "
            f"D={res['clone']['D']['128']['err']:.2f}",
            flush=True,
        )
        print(
            "   3a dH@16  "
            f"wind: A-D'={res['wind_nogoal_paired']['16']['A_minus_Dprime']['entropy']:+.3f} "
            f"D'-D={res['wind_nogoal_paired']['16']['Dprime_minus_D']['entropy']:+.3f} | "
            f"clone: A-D'={res['clone_paired']['16']['A_minus_Dprime']['entropy']:+.3f} "
            f"D'-D={res['clone_paired']['16']['Dprime_minus_D']['entropy']:+.3f}"
        )
        for wind in ("wind_field", "wind_matched"):
            print(f"   {wind} AUC@16: " + "  ".join(f"{c}={v['16']['auc']:.3f}" for c, v in res[wind].items()))


if __name__ == "__main__":
    main()
