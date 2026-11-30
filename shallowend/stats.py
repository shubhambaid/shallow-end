"""Paired bootstrap over items (same items for every variant), 95% intervals."""

from __future__ import annotations

import numpy as np

N_BOOT = 10_000
SEED = 20261130


def bootstrap_mean(x: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return {"mean": float(x.mean()), "lo": float(np.percentile(means, 2.5)), "hi": float(np.percentile(means, 97.5)),
            "n": int(len(x))}


def paired_diff(a: np.ndarray, b: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, float]:
    """Mean of a - b over the same items with a 95% paired-bootstrap interval. ``excludes_zero`` is the
    resampling-noise test; the device/run noise floor is a separate, additional bar."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape:
        raise ValueError("paired_diff needs the same items for both variants")
    out = bootstrap_mean(a - b, n_boot, seed)
    out["excludes_zero"] = bool(out["lo"] > 0 or out["hi"] < 0)
    return out


def verdict(diff: dict[str, float], floor: float, higher_is_better: bool) -> str:
    """Floor-aware comparison: a difference counts only if its whole interval lies outside +-floor."""
    lo, hi = diff["lo"], diff["hi"]
    if -floor <= lo and hi <= floor:
        return "not distinguishable (inside floor)"
    if lo > floor:
        return "better" if higher_is_better else "worse"
    if hi < -floor:
        return "worse" if higher_is_better else "better"
    return "not distinguishable (interval crosses floor)"
