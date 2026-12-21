"""
Script 02 — Train passive and/or active transformer models.

Usage:
    uv run python scripts/02_train.py
    uv run python scripts/02_train.py --role passive
    uv run python scripts/02_train.py --seed 0 --role both

Reads datasets from: outputs/datasets/env3_p{p:.1f}_{split}.npz
Saves checkpoints to: outputs/checkpoints/env3_p{p:.1f}_{role}_seed{seed}.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from rofm.dataset import EnvDataset
from rofm.generate import stem
from rofm.models import build_active, build_active_mixture, build_passive
from rofm.trainer import Trainer, ckpt_path, get_device

DATASETS_DIR = Path(__file__).resolve().parent.parent / "outputs" / "datasets"
CKPT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "checkpoints"


def train_role(
    p_world: float,
    role: str,
    seed: int,
    device: torch.device,
    linear_head: bool = False,
    ckpt_dir: Path = CKPT_DIR,
    n_train: int | None = None,
    val_every: int | None = None,
) -> None:
    """Train a single model (passive or active) for one (env, p_world, seed)."""
    base = DATASETS_DIR / stem(p_world)
    train_ds = EnvDataset(f"{base}_train.npz")
    val_ds = EnvDataset(f"{base}_val.npz")

    if n_train is not None:
        # Observer's own experience N: first n_train training transitions.
        # The validation set is fixed (10k) across N and used only for model selection.
        for k in ("obs", "actions_encoded", "delta_s", "perm"):
            setattr(train_ds, k, getattr(train_ds, k)[:n_train])

    feat_dim = train_ds.feat_dim
    action_dim = train_ds.action_dim

    torch.manual_seed(seed)
    if role == "passive":
        model = build_passive(feat_dim=feat_dim, mlp_head=not linear_head)
    elif role in ("activemix", "activemixu"):
        model = build_active_mixture(feat_dim=feat_dim, action_dim=action_dim, u_only=role == "activemixu")
    else:
        model = build_active(feat_dim=feat_dim, action_dim=action_dim, mlp_head=not linear_head)

    path = ckpt_path(ckpt_dir, seed, role, p_world)

    print(f"  Training {role} model  |  device={device}  |  feat_dim={feat_dim}  |  action_dim={action_dim}")
    print(f"  Checkpoint: {path.name}")

    if n_train == 0:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state": model.state_dict(), "step": 0, "val_loss": float("nan")}, path)
        print("  N=0: saved random initialisation")
        return

    trainer = Trainer(
        model=model,
        train_ds=train_ds,
        val_ds=val_ds,
        role=role,
        ckpt_path=path,
        device=device,
    )
    result = trainer.train(**({"val_every": val_every} if val_every else {}))
    print(f"  Best val loss: {result['best_val_loss']:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Train transformer models")
    parser.add_argument("--p_world", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--role",
        type=str,
        choices=["passive", "active", "both", "activemix", "activemixu"],
        default="both",
        help="Which model role to train.",
    )
    parser.add_argument("--linear_head", action="store_true", help="ablation: linear output head (v1 architecture)")
    parser.add_argument("--ckpt_dir", type=Path, default=CKPT_DIR)
    parser.add_argument(
        "--n_train",
        type=int,
        default=None,
        help="use only the first N training transitions (0 = random init)",
    )
    parser.add_argument(
        "--val_every", type=int, default=None, help="validation interval in steps (default: trainer's 500)"
    )
    args = parser.parse_args()

    device = get_device()
    print(f"p_world={args.p_world:.1f}  seed={args.seed}  device={device}")

    roles = ["passive", "active"] if args.role == "both" else [args.role]
    for role in roles:
        print(f"\n--- {role.upper()} ---")
        train_role(
            p_world=args.p_world,
            role=role,
            seed=args.seed,
            device=device,
            linear_head=args.linear_head,
            ckpt_dir=args.ckpt_dir,
            n_train=args.n_train,
            val_every=args.val_every,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
