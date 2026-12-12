"""Frame sampling (thesis Eq. 3.2) and the minority-boost sampler weights (¶338)."""

from __future__ import annotations

import numpy as np

from ..engine.losses import ImbalancePlan


def uniform_indices(num_src: int, num_frames: int) -> np.ndarray:
    """i_k = round(k (N-1)/(T-1)), k = 0..T-1 (Eq. 3.2); a clip shorter than T repeats its last
    frame (¶206)."""
    if num_src < 1:
        raise ValueError("clip has no frames")
    if num_src < num_frames:
        return np.concatenate([np.arange(num_src), np.full(num_frames - num_src, num_src - 1)])
    return np.round(np.linspace(0, num_src - 1, num_frames)).astype(int)


def sample_weights(labels: np.ndarray, plan: ImbalancePlan) -> np.ndarray | None:
    """w_i = M_{y_i} / n_{y_i} (¶338) when the plan boosts a minority; None = plain shuffling."""
    if not plan.minority:
        return None
    counts = np.bincount(labels, minlength=len(plan.sampler_boost))
    return plan.sampler_boost.numpy()[labels] / counts[labels]
