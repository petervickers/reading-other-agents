"""
Training loop for passive and active transformers.

Loss:    BCE on Δs_i per entity
Optimiser: Adam, lr=1e-3
Batch size: 256
Steps:   30,000 with val every 500 steps
Saves best checkpoint by val loss.

Checkpoint format:
  {"model_state": ..., "step": ..., "val_loss": ...}

Checkpoint path:
  outputs/checkpoints/env{N}_p{p:.1f}_{role}_seed{seed}.pt
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from rofm.dataset import EnvDataset
from rofm.generate import stem
from rofm.models import ActiveTransformer, PassiveTransformer

BATCH_SIZE = 2048
LR = 3e-3  # scaled with batch size (linear scaling rule)
N_STEPS = 5_000
VAL_EVERY = 500


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _bce_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    For joint (mixture) models _forward returns per-sample NLL/N, shape (B,), as `logits`.
    logits:  (B, N, 1)
    targets: (B, N)   float32 in {0,1}
    Returns scalar mean BCE.
    """
    if logits.dim() == 1:
        return logits.mean()
    return nn.functional.binary_cross_entropy_with_logits(logits.squeeze(-1), targets)


def _infinite_loader(loader: DataLoader):
    """Yield batches from a DataLoader indefinitely."""
    while True:
        yield from loader


class Trainer:
    """
    Manages training of a PassiveTransformer or ActiveTransformer.

    Args:
        model:       the transformer model to train.
        train_ds:    EnvDataset for training.
        val_ds:      EnvDataset for validation.
        role:        'passive' or 'active'.
        ckpt_path:   where to save the best checkpoint.
        device:      torch device (auto-detected if None).
    """

    def __init__(
        self,
        model: PassiveTransformer | ActiveTransformer,
        train_ds: EnvDataset,
        val_ds: EnvDataset,
        role: Literal["passive", "active"],
        ckpt_path: str | Path,
        device: torch.device | None = None,
    ):
        self.model = model
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.role = role
        self.ckpt_path = Path(ckpt_path)
        self.device = device or get_device()

        self.model.to(self.device)
        self.optimiser = torch.optim.Adam(self.model.parameters(), lr=LR)

    def _to_device(self, ds: EnvDataset) -> dict:
        return {
            "obs": torch.from_numpy(ds.obs).to(self.device),
            "actions_encoded": torch.from_numpy(ds.actions_encoded).to(self.device),
            "delta_s": torch.from_numpy(ds.delta_s).to(self.device),
            "perm": torch.from_numpy(ds.perm.astype("int64")).to(self.device),
        }

    def _forward(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Run forward pass, return (logits (B,N,1), delta_s (B,N)).
        """
        obs = batch["obs"].to(self.device)  # (B, 6, feat_dim)
        # delta_s is stored in canonical entity order; obs (and logits) are in
        # permuted slot order, slot j <-> entity perm[:, j]. Align the targets.
        perm = batch["perm"].to(self.device)
        delta_s = batch["delta_s"].to(self.device).gather(1, perm)  # (B, N) slot order

        if hasattr(self.model, "log_prob"):
            # joint model: return per-sample joint NLL / N so the loss is on the BCE-mean scale
            action_vec = batch["actions_encoded"].to(self.device)
            return -self.model.log_prob(obs, action_vec, delta_s) / delta_s.shape[1], delta_s
        if self.role == "passive":
            logits, _, _ = self.model(obs)
        else:
            action_vec = batch["actions_encoded"].to(self.device)  # (B, action_dim)
            logits, _, _ = self.model(obs, action_vec)

        return logits, delta_s

    def _eval_loss(self) -> float:
        """Compute mean val BCE loss."""
        self.model.eval()
        if not hasattr(self, "_val"):
            self._val = self._to_device(self.val_ds)
        n = self._val["obs"].shape[0]
        total_loss = 0.0
        n_batches = 0
        with torch.no_grad():
            for start in range(0, n, 4096):
                batch = {k: v[start : start + 4096] for k, v in self._val.items()}
                logits, delta_s = self._forward(batch)
                total_loss += _bce_loss(logits, delta_s).item() * len(delta_s)
                n_batches += len(delta_s)
        self.model.train()
        return total_loss / max(n_batches, 1)

    def train(self, n_steps: int = N_STEPS, val_every: int = VAL_EVERY) -> dict:
        """
        Run training loop.

        Returns:
          dict with keys: best_val_loss, history (list of (step, val_loss))
        """
        self.ckpt_path.parent.mkdir(parents=True, exist_ok=True)

        # Keep the whole (small) dataset on the device and index random batches;
        # a per-sample DataLoader was CPU-bound (~33 it/s on a 4080).
        tr = self._to_device(self.train_ds)
        n_train = tr["obs"].shape[0]
        gen = torch.Generator(device=self.device).manual_seed(0)

        self.model.train()
        best_val_loss = float("inf")
        history = []

        pbar = tqdm(range(1, n_steps + 1), desc=f"{self.role}", leave=False)
        for step in pbar:
            idx = torch.randint(0, n_train, (BATCH_SIZE,), device=self.device, generator=gen)
            batch = {k: v[idx] for k, v in tr.items()}
            self.optimiser.zero_grad()
            logits, delta_s = self._forward(batch)
            loss = _bce_loss(logits, delta_s)
            loss.backward()
            self.optimiser.step()

            if step % val_every == 0:
                val_loss = self._eval_loss()
                history.append((step, val_loss))
                pbar.set_postfix({"val_loss": f"{val_loss:.4f}", "best": f"{best_val_loss:.4f}"})

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    torch.save(
                        {
                            "model_state": self.model.state_dict(),
                            "step": step,
                            "val_loss": val_loss,
                        },
                        self.ckpt_path,
                    )

        return {"best_val_loss": best_val_loss, "history": history}


def load_best_model(
    model: PassiveTransformer | ActiveTransformer,
    ckpt_path: str | Path,
    device: torch.device | None = None,
) -> PassiveTransformer | ActiveTransformer:
    """Load the best checkpoint into a model and return it."""
    device = device or get_device()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model


def ckpt_path(ckpt_dir: Path, seed: int, role: str, p_world: float = 1.0) -> Path:
    """Checkpoint of the paper's world for one role and seed."""
    return ckpt_dir / f"{stem(p_world)}_{role}_seed{seed}.pt"
