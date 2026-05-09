from __future__ import annotations

from typing import Any

import numpy as np


def generate_weight_candidates(
    n_kernels: int,
    search_cfg: dict[str, Any],
    seed: int,
) -> np.ndarray:
    strategy = str(search_cfg.get("strategy", "hybrid")).lower()
    candidates: list[np.ndarray] = []

    if search_cfg.get("include_uniform", True):
        candidates.append(np.full(n_kernels, 1.0 / n_kernels, dtype=np.float64))

    if search_cfg.get("include_one_hot", True):
        candidates.extend(np.eye(n_kernels, dtype=np.float64))

    if strategy in {"grid", "hybrid"}:
        step = float(search_cfg.get("grid_step", 0.5))
        candidates.extend(_simplex_grid(n_kernels, step))

    if strategy in {"random", "hybrid"}:
        random_samples = int(search_cfg.get("random_samples", 64))
        rng = np.random.default_rng(seed)
        candidates.extend(rng.dirichlet(np.ones(n_kernels), size=random_samples))

    if not candidates:
        raise ValueError("No kernel weight candidates were generated.")

    rounded = np.unique(np.round(np.vstack(candidates), decimals=6), axis=0)
    normalized = rounded / rounded.sum(axis=1, keepdims=True)
    return normalized.astype(np.float64)


def _simplex_grid(n_kernels: int, step: float) -> list[np.ndarray]:
    if step <= 0 or step > 1:
        return []
    units = round(1.0 / step)
    if not np.isclose(units * step, 1.0):
        return []

    partitions: list[np.ndarray] = []

    def recurse(remaining_units: int, remaining_dims: int, prefix: list[int]) -> None:
        if remaining_dims == 1:
            partitions.append(np.array(prefix + [remaining_units], dtype=np.float64) / units)
            return
        for count in range(remaining_units + 1):
            recurse(remaining_units - count, remaining_dims - 1, prefix + [count])

    recurse(units, n_kernels, [])
    return partitions

