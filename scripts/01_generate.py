"""
Script 01 — Generate the training, validation and test datasets (the observer's own experience).

Usage:
    uv run python scripts/01_generate.py                 # p_world = 1.0, the paper's setting
    uv run python scripts/01_generate.py --p_world 0.5

Saves to: outputs/datasets/env3_p{p:.1f}_{train,val,test}.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rofm.generate import generate_datasets

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "datasets"


def main():
    parser = argparse.ArgumentParser(description="Generate environment datasets")
    parser.add_argument("--p_world", type=float, default=1.0, help="controllability level")
    parser.add_argument("--seed", type=int, default=0, help="seed for creating the environment")
    args = parser.parse_args()

    generate_datasets(args.p_world, OUTPUT_DIR, env_seed=args.seed)
    print(f"\nDone. Saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
