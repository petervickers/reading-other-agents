"""Selection and interpolation shared by the tables and figures."""

import json
from itertools import pairwise
from math import log10
from pathlib import Path

LABEL_COUNTS = (100, 1000, 3000, 5000, 10000, 100000)
PAPER_SEEDS = (0, 1, 2, 3, 4)


def records(root: Path, pattern: str, seeds, *, optional=False):
    """Require a complete selected cohort, even when unrelated outputs exist."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Specify one or more distinct seeds")
    paths = [root / pattern.format(s=s) for s in seeds]
    if optional and not any(p.exists() for p in paths):
        return []
    rows = []
    for seed, path in zip(seeds, paths, strict=True):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row["seed"] != seed:
            raise ValueError(f"Expected seed {seed} in {path}")
        rows.append(row)
    return rows


def crossing(errors: dict[int, float], target: float) -> float | None:
    """First observed match or log-linear crossing. Never extrapolate."""
    points = sorted(errors.items())
    if not points:
        return None
    if points[0][1] <= target:
        return float(points[0][0])
    for (lo, a), (hi, b) in pairwise(points):
        if a > target >= b:
            return 10 ** (log10(lo) + (a - target) / (a - b) * log10(hi / lo))
    return None
