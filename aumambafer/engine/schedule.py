"""Learning-rate schedule: linear warm-up, then cosine to min_lr (thesis Eqs. 3.53-3.54).

warmup_unit "epoch" follows Eq. 3.53 (the rate changes once per epoch); "step" is decision D7
(per-step warm-up over the same 3 epochs). The scheduler is stepped after every optimizer step.
With two parameter groups (D7b) every group gets the same factor, so min_lr is the floor of the
first (LoRA) group and the other group keeps the same ratio to its own peak.
"""

from __future__ import annotations

import math
from typing import Any

import torch


def lr_multiplier(
    step: int, steps_per_epoch: int, epochs: int, base_lr: float, cfg: dict[str, Any]
) -> float:
    """Factor on base_lr at optimizer step `step` (0-based)."""
    if cfg["warmup_unit"] == "epoch":
        t, warm, total = step // steps_per_epoch, cfg["warmup_epochs"], epochs
    elif cfg["warmup_unit"] == "step":
        t, warm, total = step, cfg["warmup_epochs"] * steps_per_epoch, epochs * steps_per_epoch
    else:
        raise ValueError(
            f"schedule.warmup_unit must be 'epoch' or 'step', got {cfg['warmup_unit']!r}"
        )
    if t < warm:
        return (t + 1) / warm
    floor = cfg["min_lr"] / base_lr
    progress = min((t - warm) / max(1, total - warm), 1.0)
    return floor + 0.5 * (1 + math.cos(math.pi * progress)) * (1 - floor)


def build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: dict[str, Any], steps_per_epoch: int, epochs: int
) -> torch.optim.lr_scheduler.LambdaLR:
    base_lr = optimizer.defaults["lr"]
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_multiplier(s, steps_per_epoch, epochs, base_lr, cfg)
    )
