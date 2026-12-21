"""Dataset generation: the observer's own experience in the paper's world."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rofm.env import EnvPaper

SPLIT_SIZES = {"train": 20_000, "val": 10_000, "test": 10_000}
ENV_ID = 3  # the paper's world; kept in file names so existing artefacts stay valid


def stem(p_world: float = 1.0) -> str:
    """File-name stem shared by datasets and checkpoints, e.g. ``env3_p1.0``."""
    return f"env{ENV_ID}_p{p_world:.1f}"


def generate_datasets(p_world: float, output_dir: Path, env_seed: int = 0, split_seed_offset: int = 100) -> None:
    """Write ``{stem}_{train,val,test}.npz`` for one controllability level."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    env = EnvPaper(seed=env_seed)

    for split_idx, (split_name, n_samples) in enumerate(SPLIT_SIZES.items()):
        split_seed = split_seed_offset + env_seed * 1000 + split_idx
        data = env.generate_split(n_samples, p_world, split_seed=split_seed)
        filename = output_dir / f"{stem(p_world)}_{split_name}.npz"
        np.savez_compressed(filename, **data)
        print(f"  Saved {filename.name}  ({n_samples} samples)")
