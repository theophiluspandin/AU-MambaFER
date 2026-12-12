"""AU-MambaFER (thesis Chapter 3): backbone + LoRA -> projection -> temporal module -> linear head
and AU anchor head; the final logits are the sum of both heads (Eq. 3.1)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from .anchor_head import AnchorHead
from .au_prior import au_matrix
from .au_stream import AUStream
from .backbone_lora import Backbone
from .temporal import TemporalModule

_HEAD_SWITCHES = ("enabled", "au_prior", "num_prototypes", "au_names", "au_table")


@dataclass
class ModelOutput:
    logits: torch.Tensor  # [B, C] fp32, linear + anchor
    logits_linear: torch.Tensor  # [B, C]
    anchor_seq: torch.Tensor  # [B, T, d] input of the anchor head (temporal smoothness term)
    gate: torch.Tensor | None = None  # [B, T, d] asymmetric fusion gate
    # Anchor head (all None in the "no anchor head" ablation, D6b)
    logits_anchor: torch.Tensor | None = None
    z: torch.Tensor | None = None
    prototypes: torch.Tensor | None = None
    apex_weights: torch.Tensor | None = None
    # AU prior (None in the "no AU prior" ablation, D6a)
    au_weights: torch.Tensor | None = None
    au_matrix: torch.Tensor | None = None
    jaccard: torch.Tensor | None = None


class AUMambaFER(nn.Module):
    def __init__(self, model_cfg: dict[str, Any], classes: Sequence[str]):
        super().__init__()
        d, p = model_cfg["d_model"], model_cfg["dropout"]
        bb, lora = model_cfg["backbone"], model_cfg["lora"]
        self.backbone = Backbone(
            bb["name"],
            bb["pretrained"],
            lora["r"],
            lora["alpha"],
            lora["targets"],
            bb["grad_checkpointing"],
            **bb.get("timm_kwargs", {}),
        )
        self.proj = nn.Sequential(  # Eq. 3.11
            nn.Linear(self.backbone.feat_dim, d),
            nn.BatchNorm1d(d),
            nn.GELU(),
            nn.Dropout(p["proj"]),
        )
        self.temporal = TemporalModule(d, dropout=p["temporal"], **model_cfg["temporal"])
        self.linear_head = nn.Sequential(  # Eq. 3.48
            nn.Dropout(p["head_in"]),
            nn.Linear(d, d // 2),
            nn.BatchNorm1d(d // 2),
            nn.GELU(),
            nn.Dropout(p["head_hidden"]),
            nn.Linear(d // 2, len(classes)),
        )
        au_cfg = model_cfg.get("au_stream") or {}  # doc 14 P2-A; absent = off
        self.au_stream = None
        if au_cfg.get("enabled", False):
            kw = {k: v for k, v in au_cfg.items() if k not in ("enabled", "seq_len")}
            self.au_stream = AUStream(d, **kw)
        head = model_cfg["anchor_head"]
        self.anchor_head = None
        if head["enabled"]:
            au = (
                au_matrix(classes, head["au_names"], head.get("au_table"))
                if head["au_prior"]
                else None
            )
            self.anchor_head = AnchorHead(
                d,
                len(classes),
                head["num_prototypes"],
                au,
                **{k: v for k, v in head.items() if k not in _HEAD_SWITCHES},
            )

    def forward(self, video, labels: torch.Tensor | None = None) -> ModelOutput:
        """video [B, T, 3, H, W], or (video, au [B, T_au, 53]) when the AU stream is on; `labels`
        only drive the anchor head's EMA nudge in training."""
        au = None
        if isinstance(video, tuple | list):
            video, au = video
        if (au is None) != (self.au_stream is None):
            raise ValueError("AU sequence given iff model.au_stream.enabled")
        B, T = video.shape[:2]
        x = self.proj(self.backbone(video.flatten(0, 1))).view(B, T, -1)
        temporal = self.temporal(x)
        if self.au_stream is not None:
            linear_seq, anchor_seq = self.au_stream([temporal.linear_seq, temporal.anchor_seq], au)
            temporal = temporal._replace(linear_seq=linear_seq, anchor_seq=anchor_seq)
        logits_linear = self.linear_head(temporal.linear_seq.mean(dim=1))  # Eq. 3.47
        if self.anchor_head is None:
            return ModelOutput(
                logits_linear.float(), logits_linear, temporal.anchor_seq, temporal.gate
            )
        a = self.anchor_head(temporal.anchor_seq, labels)
        return ModelOutput(
            logits=logits_linear.float() + a.logits,
            logits_linear=logits_linear,
            anchor_seq=temporal.anchor_seq,
            gate=temporal.gate,
            logits_anchor=a.logits,
            z=a.z,
            prototypes=a.prototypes,
            apex_weights=a.apex_weights,
            au_weights=a.au_weights,
            au_matrix=self.anchor_head.au_matrix,
            jaccard=self.anchor_head.jaccard,
        )


def build_model(cfg: dict[str, Any]) -> AUMambaFER:
    return AUMambaFER(cfg["model"], cfg["data"]["classes"])
