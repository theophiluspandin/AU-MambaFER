"""Inference-only copy of the thesis-v1 networks, for the demo's "thesis v1" model options.

Two layouts exist, both with a CLIP ViT-L/14 backbone (LoRA r=16 on qkv, proj, fc1, fc2), a
512-d projection, three fallback selective-SSM blocks (input-independent A, B, C, D; the v1 runs
did not use mamba_ssm), and a linear head whose logits are summed with an anchor head:
  - "au": the AU-prototype anchor head (K prototypes per class, dual mean/apex pooling,
    LogSumExp over prototypes). DFEW, MAFW, CREMA-D, RAVDESS, eNTERFACE'05.
  - "learnable": one learnable anchor per class (the March 2026 FERV39K run).
Parameter names match the training scripts, so the EMA weights of a v1 checkpoint load with
strict=True. Training-only parts (losses, EMA prototype updates) are left out; the forward pass
equals the scripts' eval-mode forward (tests/test_v1_models.py, and an equivalence check against
the original scripts reported in serving/v1_models.json).
"""

from __future__ import annotations

import math

import numpy as np
import timm
import torch
import torch.nn.functional as F
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)  # v1 input normalization
IMAGENET_STD = (0.229, 0.224, 0.225)
NUM_AUS = 17
LORA_TARGETS = ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")
_NUMPY_SAFE = [np.core.multiarray.scalar, np.dtype, *{type(np.dtype(t)) for t in "fdil?"}]


class LoRALinear(nn.Module):
    def __init__(self, linear: nn.Linear, r: int, alpha: int):
        super().__init__()
        self.linear = linear
        self.lora_A = nn.Parameter(torch.zeros(r, linear.in_features))
        self.lora_B = nn.Parameter(torch.zeros(linear.out_features, r))
        self.scaling = alpha / r

    def forward(self, x):
        return self.linear(x) + (x @ self.lora_A.T) @ self.lora_B.T * self.scaling


def _apply_lora(module: nn.Module, prefix: str, r: int, alpha: int) -> None:
    for name, child in module.named_children():
        full = f"{prefix}.{name}"
        if isinstance(child, nn.Linear):
            if any(t in full for t in LORA_TARGETS):
                setattr(module, name, LoRALinear(child, r, alpha))
        else:
            _apply_lora(child, full, r, alpha)


class SelectiveSSM(nn.Module):
    """The v1 fallback SSM (A, B, C, D do not depend on the input)."""

    def __init__(self, d_model: int, d_state: int = 16, expand: int = 2):
        super().__init__()
        self.d_inner, self.d_state = expand * d_model, d_state
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner)
        self.A = nn.Parameter(torch.zeros(self.d_inner, d_state))
        self.B = nn.Parameter(torch.zeros(self.d_inner, d_state))
        self.C = nn.Parameter(torch.zeros(self.d_inner, d_state))
        self.D = nn.Parameter(torch.zeros(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x):
        b, t, _ = x.shape
        x_gate, z = self.in_proj(x).chunk(2, dim=-1)
        x_gate = torch.tanh(x_gate)
        dt = torch.sigmoid(self.dt_proj(x_gate)) * 0.1
        h = torch.zeros(b, self.d_inner, self.d_state, device=x.device, dtype=x.dtype)
        outs = []
        for i in range(t):
            h = h * torch.exp(-dt[:, i].unsqueeze(-1) * torch.abs(self.A)) + self.B.unsqueeze(
                0
            ) * x_gate[:, i].unsqueeze(-1)
            outs.append(torch.sum(h * self.C.unsqueeze(0), dim=-1) + self.D * x_gate[:, i])
        return self.out_proj(torch.stack(outs, dim=1) * torch.tanh(z))


class MambaBlock(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.block = SelectiveSSM(d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        return x + self.block(self.norm(x))


class AUAnchorHead(nn.Module):
    """TemporalActionUnitAnchorEvolution at eval time."""

    def __init__(self, num_classes: int, d_model: int, k: int):
        super().__init__()
        self.k = k
        self.register_buffer("au_knowledge", torch.zeros(num_classes, NUM_AUS))
        self.au_basis = nn.Parameter(torch.zeros(NUM_AUS, d_model))
        self.au_composition = nn.Parameter(torch.zeros(num_classes, NUM_AUS))
        self.anchor_residual = nn.Parameter(torch.zeros(num_classes, k, d_model))
        self.register_buffer("ema_anchors", torch.zeros(num_classes, k, d_model))
        self.log_temp = nn.Parameter(torch.full((num_classes,), math.log(0.07)))
        self.apex_attention = nn.Sequential(
            nn.Linear(d_model, d_model // 4), nn.Tanh(), nn.Linear(d_model // 4, 1)
        )
        self.dual_pool_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model), nn.GELU()
        )
        self.register_buffer("target_geometry", torch.zeros(num_classes, num_classes))

    def forward(self, feats):
        b, _, d = feats.shape
        composed = F.softmax(self.au_composition, dim=-1) @ self.au_basis
        protos = F.normalize(composed.unsqueeze(1) + self.anchor_residual, dim=-1)
        apex = F.softmax(self.apex_attention(feats).squeeze(-1), dim=-1).unsqueeze(-1)
        pooled = self.dual_pool_proj(torch.cat([feats.mean(1), (feats * apex).sum(1)], dim=-1))
        sims = F.normalize(pooled, dim=-1) @ protos.reshape(-1, d).t()
        temp = torch.exp(self.log_temp).clamp(0.03, 0.30)
        sims = sims.view(b, -1, self.k) / temp.view(1, -1, 1)
        return torch.logsumexp(sims, dim=-1)


class LearnableAnchorHead(nn.Module):
    """TemporalAnchorEvolution (March 2026 FERV39K run) at eval time."""

    def __init__(self, num_classes: int, d_model: int, temp: float = 0.07):
        super().__init__()
        self.anchors = nn.Parameter(torch.zeros(num_classes, d_model))
        self.register_buffer("ema_anchors", torch.zeros(num_classes, d_model))
        self.temp = temp

    def forward(self, feats):
        g = F.normalize(feats.mean(dim=1), dim=-1)
        return g @ F.normalize(self.anchors, dim=-1).t() / self.temp


class V1Model(nn.Module):
    """proj_gelu: the October 2026 lab-dataset runs have a GELU after the projection LayerNorm;
    the March 2026 DFEW, MAFW, and FERV39K runs do not."""

    def __init__(
        self,
        num_classes: int,
        head: str = "au",
        k: int = 3,
        proj_gelu: bool = False,
        d_model: int = 512,
    ):
        super().__init__()
        self.backbone = timm.create_model(
            "vit_large_patch14_clip_224.openai", pretrained=False, num_classes=0
        )
        _apply_lora(self.backbone, "backbone", r=16, alpha=32)
        self.feat_proj = nn.Sequential(
            nn.Linear(1024, d_model),
            nn.LayerNorm(d_model),
            nn.GELU() if proj_gelu else nn.Identity(),
        )
        self.temporal_blocks = nn.ModuleList([MambaBlock(d_model) for _ in range(3)])
        self.temporal_norm = nn.LayerNorm(d_model)
        if head == "au":
            self.anchor_head = AUAnchorHead(num_classes, d_model, k)
        elif head == "learnable":
            self.anchor_head = LearnableAnchorHead(num_classes, d_model)
        else:
            raise ValueError(f"unknown v1 head {head!r}")
        self.cls_head = nn.Sequential(
            nn.Identity(),  # dropout in training
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Identity(),
            nn.Linear(d_model // 2, num_classes),
        )

    def forward(self, video):
        """video [B, T, 3, 224, 224], ImageNet-normalized; returns logits [B, C]."""
        b, t = video.shape[:2]
        feats = self.feat_proj(self.backbone(video.flatten(0, 1))).view(b, t, -1)
        for blk in self.temporal_blocks:
            feats = blk(feats)
        feats = self.temporal_norm(feats)
        return self.cls_head(feats.mean(dim=1)) + self.anchor_head(feats)


def load_v1(path: str, num_classes: int, head: str, k: int, proj_gelu: bool = False) -> V1Model:
    """Builds the network and loads the checkpoint's EMA weights (the weights v1 evaluated)."""
    # weights_only, with the numpy scalar types the v1 scripts stored their metrics as
    with torch.serialization.safe_globals(_NUMPY_SAFE):
        ckpt = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    model = V1Model(num_classes, head=head, k=k, proj_gelu=proj_gelu)
    model.load_state_dict(ckpt["ema"], strict=True)
    return model.eval()
