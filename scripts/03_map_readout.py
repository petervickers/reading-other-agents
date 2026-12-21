"""
Script 03 — Read the world map from the active model's *predictions* (no probe).

For each controllable entity i and each of the 64 loci c, query
    p_hat_i(c) = p_model(Δs_i = 1 | u = 1, c)
averaged over random state configurations, and compare with the true
    p_i(c) = 0.9 q_i(c) + 0.1 (1 - q_i(c)),   q_i ∝ K(d(x_i, c)) over controllables.

Go/no-go criteria (ToM4AI plan, decided 2026-11-19):
  * corr(p_hat_i, p_i) across loci > ~0.9 for each controllable entity
  * map error of x_hat (kernel triangulation of the predicted flip profile over
    all 64 loci, see triangulate()) approaches the oracle (0) vs chance (~3.1)

Also reports per-entity NLL gain (active vs passive) on the test set, which is
the learned self/world split used later.

Usage:
    uv run python scripts/03_map_readout.py --seeds 0 1 2 3 4
    uv run python scripts/03_map_readout.py --seeds 0 --ckpt_dir outputs/checkpoints/v1_linear_head --linear_head
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch

from rofm.env import N_CONTROL
from rofm.models import build_active, build_passive
from rofm.readout import (
    CX,
    CY,
    RESPONSIVE_REL_THRESHOLD,
    per_entity_nll_gain,
    predicted_flip_map,
    responsive_set,
    torus,
    triangulate,
    true_flip_map,
)
from rofm.trainer import ckpt_path, load_best_model

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--ckpt_dir", type=Path, default=ROOT / "outputs" / "checkpoints")
    ap.add_argument("--linear_head", action="store_true", help="load v1 linear-head checkpoints")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = dict(np.load(ROOT / "outputs" / "datasets" / "env3_p1.0_test.npz"))
    ids, pos = d["id_embeddings"], d["entity_positions"]
    p_true = true_flip_map(pos)
    grid = np.stack([CX, CY], 1)
    chance = float(torus(grid[:, None], pos[None, :N_CONTROL]).mean())
    kw = {"mlp_head": not args.linear_head}

    out_dir = ROOT / "outputs" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        ck = partial(ckpt_path, args.ckpt_dir, seed)
        active = load_best_model(build_active(3, 5, **kw), ck("active"), device)
        full_map = predicted_flip_map(active, ids, device)
        # Figure 1 indexes all entities. Keep the main run separate from ablations and sweeps.
        if not args.tag and not args.linear_head:
            np.save(out_dir / f"flip_map_A_seed{seed}.npy", full_map)
        P = full_map[:, :N_CONTROL]
        corr = [float(np.corrcoef(P[:, i], p_true[:, i])[0, 1]) for i in range(N_CONTROL)]
        x_hat = triangulate(P)
        map_err = float(torus(x_hat, pos[:N_CONTROL]).mean())
        res = {
            "seed": seed,
            "corr_per_entity": corr,
            "x_hat": x_hat.tolist(),
            "map_err": map_err,
            "map_err_argmax": float(torus(grid[P.argmax(0)], pos[:N_CONTROL]).mean()),
            "map_err_chance": chance,
            "map_err_oracle": float(torus(triangulate(p_true), pos[:N_CONTROL]).mean()),
            "p_hat_range": [float(P.min()), float(P.max())],
            "p_true_range": [float(p_true.min()), float(p_true.max())],
        }
        if ck("passive").exists():
            passive = load_best_model(build_passive(3, **kw), ck("passive"), device)
            gain = per_entity_nll_gain(active, passive, d, device)
            res["nll_gain_per_entity"] = gain.tolist()
            res["responsive_threshold_rel"] = RESPONSIVE_REL_THRESHOLD
            res["responsive_set"] = responsive_set(gain).tolist()
        print(
            f"seed{seed}: corr={np.round(corr, 3)}  map_err={map_err:.2f} (argmax {res['map_err_argmax']:.2f}) "
            f"(oracle {res['map_err_oracle']:.2f}, chance {chance:.2f})  "
            f"p_hat in [{P.min():.2f},{P.max():.2f}]"
        )
        if "nll_gain_per_entity" in res:
            print(
                "        NLL gain x1e3:",
                np.round(np.array(res["nll_gain_per_entity"]) * 1e3, 2),
                " responsive:",
                res["responsive_set"],
            )
        with open(out_dir / f"map_readout{args.tag}_seed{seed}.json", "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
