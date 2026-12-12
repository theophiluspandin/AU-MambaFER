"""Temporal modelling (thesis §3.4-3.5): stacked pre-LN Mamba blocks, optionally fused with a
Transformer anchor stream through a LayerNorm-ed sigmoid gate (asymmetric mode)."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn

from .s6_mamba import S6
from .simple_ssm import SimpleV1SSM

SCANS = ("torch", "cuda", "simple_v1", "none")  # none = no SSM (Phase 1 T2 control)


class MambaBlock(nn.Module):
    """F_l = F_{l-1} + Dropout(S6(LN(F_{l-1})))  (Eq. 3.12)."""

    def __init__(
        self, d_model: int, dropout: float, scan: str = "torch", res_gain: float = 1.0, **kwargs
    ):
        super().__init__()
        self.res_gain = float(res_gain)  # fixed constant on the mixer branch (Phase 0.5 amendment)
        self.norm = nn.LayerNorm(d_model)
        if scan == "none":
            self.mixer = nn.Identity()
        elif scan == "simple_v1":
            self.mixer = SimpleV1SSM(d_model, **kwargs)
        else:
            self.mixer = S6(d_model, scan=scan, **kwargs)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.res_gain * self.dropout(self.mixer(self.norm(x)))


class TemporalOutput(NamedTuple):
    linear_seq: torch.Tensor  # [B, T, d] -> mean pool -> linear head
    anchor_seq: torch.Tensor  # [B, T, d] -> anchor head
    gate: torch.Tensor | None  # [B, T, d] fusion gate G (asymmetric mode only)


class TemporalModule(nn.Module):
    """symmetric: F_temp = LN(Mamba x L) feeds both heads (Eq. 3.17).
    asymmetric: F_visual = LN(Mamba x L), F_anchor = TransformerEncoder(LN(F)),
    G = σ(LN(W[F_visual ‖ F_anchor] + b)), F_out = LN(G ⊙ F_visual + (1 - G) ⊙ F_anchor);
    F_out feeds the linear head and F_anchor the anchor head (Eqs. 3.18-3.22)."""

    def __init__(
        self,
        d_model: int,
        mode: str,
        dropout: float,
        mamba_layers: int = 3,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        transformer_layers: int = 2,
        heads: int = 8,
        ffn_mult: int = 4,
        scan: str = "torch",
        init: str = "default",
        dt_scale: float | None = None,
        res_gain: float = 1.0,
    ):
        super().__init__()
        if dt_scale is not None and scan != "simple_v1":
            raise ValueError("model.temporal.dt_scale applies to scan=simple_v1 only")
        if scan not in SCANS:
            raise ValueError(f"scan must be one of {SCANS}, got {scan!r}")
        if mode not in ("symmetric", "asymmetric"):
            raise ValueError(f"temporal mode must be symmetric or asymmetric, got {mode!r}")
        self.mode = mode
        self.blocks = nn.Sequential(
            *(
                MambaBlock(
                    d_model,
                    dropout,
                    scan=scan,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    init=init,
                    res_gain=res_gain,
                    **({} if dt_scale is None else {"dt_scale": dt_scale}),
                )
                for _ in range(mamba_layers)
            )
        )
        self.visual_norm = nn.LayerNorm(d_model)
        if mode == "asymmetric":
            self.anchor_in_norm = nn.LayerNorm(d_model)
            layer = nn.TransformerEncoderLayer(
                d_model,
                heads,
                dim_feedforward=ffn_mult * d_model,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.anchor_encoder = nn.TransformerEncoder(
                layer, transformer_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False
            )
            self.gate = nn.Sequential(
                nn.Linear(2 * d_model, d_model), nn.LayerNorm(d_model), nn.Sigmoid()
            )
            self.out_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> TemporalOutput:
        visual = self.visual_norm(self.blocks(x))
        if self.mode == "symmetric":
            return TemporalOutput(visual, visual, None)
        anchor = self.anchor_encoder(self.anchor_in_norm(x))
        gate = self.gate(torch.cat([visual, anchor], dim=-1))
        fused = self.out_norm(gate * visual + (1 - gate) * anchor)
        return TemporalOutput(fused, anchor, gate)
