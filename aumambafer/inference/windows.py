"""Sliding-window predictions over long videos (expression timeline)."""

from __future__ import annotations

import numpy as np
import torch

from .pipeline import Predictor


def sliding_windows(num_frames: int, window: int, stride: int) -> list[tuple[int, int]]:
    """[start, end) windows of `window` frames every `stride` frames; the last one ends at the
    final frame. A video shorter than one window is a single window."""
    if num_frames <= window:
        return [(0, num_frames)]
    starts = list(range(0, num_frames - window + 1, stride))
    if starts[-1] + window < num_frames:
        starts.append(num_frames - window)
    return [(s, s + window) for s in starts]


def predict_timeline(
    predictor: Predictor, frames: np.ndarray, window: int, stride: int
) -> torch.Tensor:
    """Probabilities [num_windows, C], one row per window of `frames` [N, H, W, 3]."""
    windows = sliding_windows(len(frames), window, stride)
    return torch.stack([predictor.predict_frames(frames[s:e]) for s, e in windows])
