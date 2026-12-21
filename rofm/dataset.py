"""
Shared EnvDataset

Loads a .npz dataset file produced by the environment generators and
provides a clean interface for training and evaluation.

Each .npz file contains:
  states:              (N, 6) int32
  states_next:         (N, 6) int32
  actions:             (N,) int32           — flat action index
  actions_encoded:     (N, action_dim) float32
  obs:                 (N, 6, feat_dim) float32  — permuted
  perm:                (N, 6) int32             — slot → canonical entity id
  id_embeddings:       (6, 2) float32 or zeros
  g_mask:              (6,) int32
  hidden_distances:    (6,) float32 (NaN if not applicable)
  locus:               (2,) int32
  distances_to_locus:  (N, 6) float32 (NaN if not applicable)
  responsivities:      (6,) float32 (NaN if not applicable)
  positions:           (N, 6, 2) int32 (-1 if not applicable)
  distances_to_target: (N, 6) float32 (NaN if not applicable)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class EnvDataset(Dataset):
    """
    PyTorch Dataset wrapping a .npz environment data file.

    Item format (all torch tensors, batch of 1 sample):
      obs:             (6, feat_dim) float32
      actions_encoded: (action_dim,) float32
      delta_s:         (6,) float32  — Δs_i = XOR(states_next, states)
      perm:            (6,) int64    — slot → canonical entity id
      states:          (6,) int64
      states_next:     (6,) int64
      actions:         () int64      — flat action index
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        data = np.load(self.path, allow_pickle=False)
        self._data = {k: data[k] for k in data.files}

        self.states = self._data["states"]  # (N, 6)
        self.states_next = self._data["states_next"]  # (N, 6)
        self.actions = self._data["actions"]  # (N,)
        self.actions_encoded = self._data["actions_encoded"]  # (N, action_dim)
        self.obs = self._data["obs"]  # (N, 6, feat_dim)
        self.perm = self._data["perm"]  # (N, 6)

        # Compute Δs
        self.delta_s = np.bitwise_xor(self.states_next, self.states).astype(np.float32)  # (N, 6)

        self.n_samples = len(self.states)
        self.feat_dim = self.obs.shape[-1]
        self.action_dim = self.actions_encoded.shape[-1]

    # ---- Metadata accessors -----------------------------------------------

    @property
    def id_embeddings(self) -> np.ndarray:
        return self._data["id_embeddings"]

    @property
    def g_mask(self) -> np.ndarray:
        return self._data["g_mask"]

    @property
    def hidden_distances(self) -> np.ndarray:
        return self._data["hidden_distances"]

    @property
    def locus(self) -> np.ndarray:
        return self._data["locus"]

    @property
    def distances_to_locus(self) -> np.ndarray:
        return self._data["distances_to_locus"]

    @property
    def responsivities(self) -> np.ndarray:
        return self._data["responsivities"]

    @property
    def positions(self) -> np.ndarray:
        return self._data["positions"]

    @property
    def distances_to_target(self) -> np.ndarray:
        return self._data["distances_to_target"]

    @property
    def loci(self) -> np.ndarray:
        """Per-sample action loci (N, 2). Only populated for moving-locus environments."""
        return self._data["loci"]

    def get_all_arrays(self) -> dict:
        """Return the raw npz dict."""
        return dict(self._data)

    # ---- Dataset interface ------------------------------------------------

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> dict:
        return {
            "obs": torch.from_numpy(self.obs[idx]),  # (6, feat_dim)
            "actions_encoded": torch.from_numpy(self.actions_encoded[idx]),  # (action_dim,)
            "delta_s": torch.from_numpy(self.delta_s[idx]),  # (6,)
            "perm": torch.from_numpy(self.perm[idx].astype(np.int64)),  # (6,)
            "states": torch.from_numpy(self.states[idx].astype(np.int64)),  # (6,)
            "states_next": torch.from_numpy(self.states_next[idx].astype(np.int64)),  # (6,)
            "actions": torch.tensor(int(self.actions[idx]), dtype=torch.int64),
        }

    # ---- Convenience -------------------------------------------------------

    def get_dataloader(
        self,
        batch_size: int = 256,
        shuffle: bool = True,
        num_workers: int = 0,
    ) -> DataLoader:
        return DataLoader(
            self,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            drop_last=False,
        )
