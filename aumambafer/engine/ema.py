"""Model EMA (thesis §3.13, Eq. 3.52) with the C10 fixes.

thesis-v1 used a fixed decay of 0.9995 (a memory of ~2,000 steps, about 18 epochs on the small
datasets) and copied BatchNorm running statistics raw while averaging the weights. Here the decay
warms up as min(d, (1+t)/(10+t)) and float buffers are averaged like the weights (integer buffers
are copied). Frozen parameters never change, so they are not shadowed.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.9995, warmup: bool = True):
        self.decay, self.warmup, self.num_updates = decay, warmup, 0
        frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
        self.shadow = {
            k: v.detach().clone() for k, v in model.state_dict().items() if k not in frozen
        }

    def decay_at(self, t: int) -> float:
        return min(self.decay, (1 + t) / (10 + t)) if self.warmup else self.decay

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay_at(self.num_updates)
        self.num_updates += 1
        live = model.state_dict()
        for k, s in self.shadow.items():
            if s.is_floating_point():
                s.lerp_(live[k].to(s.dtype), 1 - d)  # d·s + (1-d)·live
            else:
                s.copy_(live[k])

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        model.load_state_dict(self.shadow, strict=False)

    @contextmanager
    def swap_into(self, model: nn.Module) -> Iterator[nn.Module]:
        """Use the EMA weights inside the block; the live weights are restored afterwards."""
        live = {k: v.detach().clone() for k, v in model.state_dict().items() if k in self.shadow}
        self.copy_to(model)
        try:
            yield model
        finally:
            model.load_state_dict(live, strict=False)

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "warmup": self.warmup,
            "num_updates": self.num_updates,
            "shadow": self.shadow,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.decay, self.warmup = state["decay"], state["warmup"]
        self.num_updates = state["num_updates"]
        for k, v in state["shadow"].items():
            self.shadow[k].copy_(v)
