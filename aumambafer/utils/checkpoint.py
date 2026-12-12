"""Checkpoints with the trainable weights and the persistent buffers only (fixes C18: thesis-v1
saved the full model and optimizer, 1.3-2.7 GB each). The frozen backbone comes from timm."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn


def trainable_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Parameters that require grad plus every persistent buffer, detached on CPU."""
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    params = {n for n, _ in model.named_parameters()}
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if k in trainable or k not in params
    }


def save_checkpoint(
    path: str | Path, model: nn.Module, extra: dict[str, Any] | None = None
) -> None:
    torch.save({"model": trainable_state(model), **(extra or {})}, path)


def load_checkpoint(path: str | Path, model: nn.Module) -> dict[str, Any]:
    """Load into `model` (strict about foreign keys); returns the checkpoint's other entries."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.pop("model")
    unexpected = model.load_state_dict(state, strict=False).unexpected_keys
    if unexpected:
        raise KeyError(f"checkpoint keys not in the model: {unexpected}")
    missing = set(trainable_state(model)) - set(state)
    if missing:
        raise KeyError(f"checkpoint lacks trainable weights or buffers: {sorted(missing)}")
    return ckpt
