"""Statistical utilities: bootstrap CIs, paired bootstrap, helpers."""

from __future__ import annotations

import numpy as np
from typing import Callable, Sequence


def bootstrap_ci(
    data: Sequence[float],
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (point_estimate, ci_lower, ci_upper) via percentile bootstrap."""
    rng = np.random.RandomState(seed)
    arr = np.asarray(data, dtype=float)
    point = float(stat_fn(arr))
    boot_stats = []
    for _ in range(n_bootstrap):
        sample = rng.choice(arr, size=len(arr), replace=True)
        boot_stats.append(stat_fn(sample))
    boot_stats = np.array(boot_stats)
    alpha = 1.0 - confidence
    ci_lower = float(np.percentile(boot_stats, 100 * alpha / 2))
    ci_upper = float(np.percentile(boot_stats, 100 * (1 - alpha / 2)))
    return point, ci_lower, ci_upper


def paired_bootstrap_diff(
    data_a: Sequence[float],
    data_b: Sequence[float],
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap CI for stat_fn(data_a) - stat_fn(data_b), paired."""
    rng = np.random.RandomState(seed)
    a = np.asarray(data_a, dtype=float)
    b = np.asarray(data_b, dtype=float)
    assert len(a) == len(b), "Paired bootstrap requires equal-length sequences"
    point = float(stat_fn(a) - stat_fn(b))
    diffs = []
    n = len(a)
    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        diffs.append(stat_fn(a[idx]) - stat_fn(b[idx]))
    diffs = np.array(diffs)
    alpha = 1.0 - confidence
    ci_lower = float(np.percentile(diffs, 100 * alpha / 2))
    ci_upper = float(np.percentile(diffs, 100 * (1 - alpha / 2)))
    return point, ci_lower, ci_upper
