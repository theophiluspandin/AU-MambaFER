"""Frozen timm ViT with LoRA adapters, returning the per-frame [CLS] feature (thesis §3.3,
Eqs. 3.3-3.10)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import timm
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

# Input normalisation (decision D3: CLIP statistics for the OpenAI CLIP backbone; fixes C15).
NORM_STATS = {
    "clip": ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}


class LoRALinear(nn.Module):
    """y = W0 x + (α/r) B A x with W0 frozen, A Kaiming-uniform and B = 0 at init (Eqs. 3.4-3.9)."""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        kw = {"device": base.weight.device, "dtype": base.weight.dtype}
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, **kw))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, **kw))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scaling = alpha / r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_A.T @ self.lora_B.T) * self.scaling


def apply_lora(module: nn.Module, targets: Sequence[str], r: int, alpha: float) -> int:
    """Wrap every nn.Linear whose qualified name ends with one of `targets`; returns the count."""
    names = [
        name
        for name, child in module.named_modules()
        if isinstance(child, nn.Linear) and any(f".{name}".endswith(f".{t}") for t in targets)
    ]
    for name in names:
        parent, _, attr = name.rpartition(".")
        owner = module.get_submodule(parent)
        setattr(owner, attr, LoRALinear(getattr(owner, attr), r, alpha))
    return len(names)


class _CheckpointedBlocks(nn.Sequential):
    """Non-reentrant activation checkpointing of the first `num_checkpointed` blocks. timm's
    `set_grad_checkpointing` uses the reentrant variant, which returns no gradient for the LoRA
    weights when the (frozen) block input does not require grad. Fewer checkpointed blocks = less
    recomputation but more activation memory; tuned per GPU budget (DECISIONS D10)."""

    def __init__(self, *blocks: nn.Module, num_checkpointed: int):
        super().__init__(*blocks)
        self.num_checkpointed = num_checkpointed

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, block in enumerate(self):
            if i < self.num_checkpointed and torch.is_grad_enabled():
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return x


def num_checkpointed(setting: bool | int, num_blocks: int) -> int:
    """`grad_checkpointing`: true = all blocks, false = none, an int n = the first n blocks."""
    if isinstance(setting, bool):
        return num_blocks if setting else 0
    if not 0 <= setting <= num_blocks:
        raise ValueError(f"grad_checkpointing={setting}: the backbone has {num_blocks} blocks")
    return int(setting)


class Backbone(nn.Module):
    def __init__(
        self,
        name: str,
        pretrained: bool,
        lora_r: int,
        lora_alpha: float,
        lora_targets: Sequence[str],
        grad_checkpointing: bool | int = False,
        **timm_kwargs,
    ):
        super().__init__()
        self.net = timm.create_model(name, pretrained=pretrained, num_classes=0, **timm_kwargs)
        self.net.requires_grad_(False)
        self.num_lora = apply_lora(self.net, lora_targets, lora_r, lora_alpha) if lora_r else 0
        n = num_checkpointed(grad_checkpointing, len(self.net.blocks))
        if n:
            self.net.blocks = _CheckpointedBlocks(*self.net.blocks, num_checkpointed=n)
        self.feat_dim = self.net.num_features

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """frames [N, 3, H, W] -> [N, feat_dim] final-layer [CLS] token."""
        return self.net(frames)
