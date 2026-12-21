"""
Script 05 — Task-trained (amortised) baseline: predict the clone's home h from flips.

No self phase; never sees actions or loci. Trained end to end with cross-entropy on h.

Architecture (same backbone as the world models): per-entity tokens
[id0, id1, s_t, Δs_t] -> Linear -> 3-layer / 4-head / d=64 Transformer over the
8 entities -> mean-pool over entities (transition embedding) -> masked mean-pool
over the m transitions -> MLP -> 64 logits. Trained on m <= 32; m = 64, 128 are
extrapolation in episode length (mean pooling makes that well defined).

Data: episodes from the same other-agent process as script 04 (same world, h
uniform, c_t around h with spread 1), m ~ U{1..32} per episode so one model covers
every m. L ∈ {100, 1k, 3k, 5k, 10k, 100k} labelled episodes, 5 seeds, early stopping on a
fixed validation set (2,000 episodes). Test: the identical 1,000 clone episodes
Script 04 uses for each seed, evaluated at m ∈ {1, 2, 4, 8, 16, 32, 64, 128}.

Metric: localisation error of h only (no forward model, so no predictive log-lik).

Usage:
    uv run python scripts/05_amortised_baseline.py --L 100 1000 3000 5000 10000 100000 --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from rofm import other_agent as oa
from rofm.results import LABEL_COUNTS

ROOT = Path(__file__).resolve().parent.parent

N_ENT = oa.N_ENTITIES
M_TRAIN = 32  # training episodes have m ~ U{1..32}; tested up to oa.M_MAX (128)
NC = oa.NC
MAX_STEPS = 30_000
BATCH = 512  # 128 stalled at ln 64 in 9/20 runs (2026-11-19 diagnosis); 512 escapes
EVAL_EVERY = 250
PATIENCE = 40  # evals without improvement (10k steps)
N_VAL = 2_000


def clone_episodes(n: int, pos: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """Returns h (n,), flip patterns (n, M_TRAIN) — same process as script 04."""
    h = rng.integers(0, NC, n)
    pch = np.exp(oa._LOG_PCH[h])
    u = rng.random((n, M_TRAIN, 1))
    c = (u > pch.cumsum(1)[:, None, :]).sum(2).clip(0, NC - 1)
    return h, oa.simulate_actions(c, pos, rng)


class Amortised(nn.Module):
    def __init__(self, ids: np.ndarray, d: int = 64):
        super().__init__()
        self.register_buffer("ids", torch.tensor(ids, dtype=torch.float32))  # (8, 2)
        self.register_buffer("bits", 2 ** torch.arange(N_ENT))
        self.inp = nn.Linear(4, d)
        layer = nn.TransformerEncoderLayer(d, 4, 128, 0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 3)
        self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, NC))

    def forward(self, flips: torch.Tensor, states: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        """flips, states: (B, T) int patterns; m: (B,) number of valid steps."""
        B, T = flips.shape
        ds = ((flips[..., None] & self.bits) > 0).float()  # (B, T, 8)
        s = ((states[..., None] & self.bits) > 0).float()
        tok = torch.cat([self.ids.expand(B, T, N_ENT, 2), s[..., None], ds[..., None]], -1)
        x = self.enc(self.inp(tok.reshape(B * T, N_ENT, 4)))  # (B*T, 8, d)
        e = x.mean(1).reshape(B, T, -1)  # transition embeddings
        mask = (torch.arange(T, device=flips.device)[None] < m[:, None]).float()
        z = (e * mask[..., None]).sum(1) / m[:, None].float()
        return self.head(z)


def run(
    L: int,
    seed: int,
    pos,
    ids,
    device,
    lr: float = 1e-3,
    patience: int = PATIENCE,
    max_steps: int = MAX_STEPS,
    eval_every: int = EVAL_EVERY,
) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(50_000 + 97 * seed + L)
    h_tr, f_tr = clone_episodes(L, pos, rng)
    s_tr = rng.integers(0, 2**N_ENT, (L, M_TRAIN))
    m_tr = rng.integers(1, M_TRAIN + 1, L)
    vrng = np.random.default_rng(777)  # fixed val set
    h_va, f_va = clone_episodes(N_VAL, pos, vrng)
    s_va = vrng.integers(0, 2**N_ENT, (N_VAL, M_TRAIN))
    m_va = vrng.integers(1, M_TRAIN + 1, N_VAL)

    T = lambda a: torch.tensor(a, dtype=torch.long, device=device)
    tr = [T(a) for a in (h_tr, f_tr, s_tr, m_tr)]
    va = [T(a) for a in (h_va, f_va, s_va, m_va)]

    model = Amortised(ids).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ce = nn.CrossEntropyLoss()
    best, best_state, bad, step_best = 1e9, None, 0, 0
    for step in range(1, max_steps + 1):
        i = torch.randint(0, L, (min(BATCH, L),), device=device)
        loss = ce(model(tr[1][i], tr[2][i], tr[3][i]), tr[0][i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % eval_every == 0:
            model.eval()
            with torch.no_grad():
                vl = (
                    sum(
                        ce(
                            model(va[1][j : j + 500], va[2][j : j + 500], va[3][j : j + 500]),
                            va[0][j : j + 500],
                        ).item()
                        * len(va[0][j : j + 500])
                        for j in range(0, N_VAL, 500)
                    )
                    / N_VAL
                )
            model.train()
            if vl < best:
                best, bad, step_best = vl, 0, step
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
    model.load_state_dict(best_state)
    model.eval()

    # Test on script 04's clone episodes for this seed (same rng stream).
    P_true = np.c_[oa.ro.true_flip_map(pos), np.full((NC, N_ENT - oa.N_CONTROL), oa.P_BG_RAND)]
    ep = oa.make_episodes(pos, np.random.default_rng(10_000 + seed), P_true)
    s_te = np.random.default_rng(20_000 + seed).integers(0, 2**N_ENT, ep["clone"].shape)
    res = {"L": L, "seed": seed, "best_val_ce": best, "best_step": step_best, "err": {}}
    with torch.no_grad():
        for m in oa.MS:
            h_hat = np.concatenate(
                [
                    model(
                        T(ep["clone"][j : j + 100, :m]),
                        T(s_te[j : j + 100, :m]),
                        T(np.full(len(ep["h"][j : j + 100]), m)),
                    )
                    .argmax(1)
                    .cpu()
                    .numpy()
                    for j in range(0, len(ep["h"]), 100)
                ]
            )
            res["err"][str(m)] = float(oa.ro.torus(oa.GRID[h_hat], oa.GRID[ep["h"]]).mean())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, nargs="+", default=LABEL_COUNTS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--max_steps", type=int, default=MAX_STEPS)
    ap.add_argument("--eval_every", type=int, default=EVAL_EVERY)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = np.load(ROOT / "outputs" / "datasets" / "env3_p1.0_test.npz")
    pos, ids = d["entity_positions"], d["id_embeddings"]
    out_dir = ROOT / "outputs" / "results" / "amortised"
    out_dir.mkdir(parents=True, exist_ok=True)
    for L in args.L:
        for seed in args.seeds:
            r = run(L, seed, pos, ids, device, args.lr, args.patience, args.max_steps, args.eval_every)
            with open(out_dir / f"amortised{args.tag}_L{L}_seed{seed}.json", "w") as f:
                json.dump(r, f, indent=2)
            print(
                f"L={L:>6} seed{seed}: best val CE {r['best_val_ce']:.3f} @ {r['best_step']}  "
                f"err m=8 {r['err']['8']:.2f}  m=32 {r['err']['32']:.2f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
