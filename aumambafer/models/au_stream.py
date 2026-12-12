"""AU sequence stream (doc 14, P2-A): per-frame facial blendshapes -> sequence model -> clip vector,
fused into the temporal output before both heads.

Input `au` [B, T_au, 53]: 52 blendshape coefficients plus a last channel `valid` (1 = a face was
found in that frame). Frames without a face are zero and excluded from the pooling.

kind (rows 2-4 of doc 14 §3, same width for every kind):
  mamba        stacked pre-LN Mamba blocks (the S6 of the visual path)
  transformer  Transformer encoder with a learned position embedding (order-aware, like Mamba)
  mean         no sequence model: masked mean of the embedded frames (AU content without dynamics)

Fusion: h'_t = h_t + g ⊙ P(a), g = σ(G[mean_t h ‖ a]) per channel, shared over t. P starts at zero,
so a freshly enabled stream leaves the model output unchanged at initialisation.
"""

from __future__ import annotations

import torch
from torch import nn

from .temporal import MambaBlock

KINDS = ("mamba", "transformer", "mean")
AU_CHANNELS = 52


class AUStream(nn.Module):
    def __init__(
        self,
        d_model: int,
        kind: str = "mamba",
        d_au: int = 128,
        layers: int = 2,
        dropout: float = 0.1,
        heads: int = 4,
        ffn_mult: int = 4,
        max_len: int = 256,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        scan: str = "torch",
    ):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"model.au_stream.kind must be one of {KINDS}, got {kind!r}")
        self.kind, self.max_len = kind, max_len
        self.embed = nn.Sequential(nn.Linear(AU_CHANNELS, d_au), nn.GELU(), nn.Dropout(dropout))
        if kind == "mamba":
            self.seq = nn.Sequential(
                *(
                    MambaBlock(
                        d_au, dropout, scan=scan, d_state=d_state, d_conv=d_conv, expand=expand
                    )
                    for _ in range(layers)
                )
            )
        elif kind == "transformer":
            self.pos = nn.Parameter(torch.zeros(1, max_len, d_au))
            nn.init.trunc_normal_(self.pos, std=0.02)
            layer = nn.TransformerEncoderLayer(
                d_au,
                heads,
                ffn_mult * d_au,
                dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.seq = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_au)
        self.gate = nn.Linear(d_model + d_au, d_model)
        self.proj = nn.Linear(d_au, d_model)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def encode(self, au: torch.Tensor) -> torch.Tensor:
        """au [B, T_au, 53] -> clip vector [B, d_au] (masked mean over frames with a face)."""
        x, valid = au[..., :AU_CHANNELS], au[..., AU_CHANNELS:].clamp(0, 1)
        h = self.embed(x) * valid
        if self.kind == "mamba":
            h = self.seq(h)
        elif self.kind == "transformer":
            if h.shape[1] > self.max_len:
                raise ValueError(f"AU sequence length {h.shape[1]} > max_len {self.max_len}")
            pad = valid[..., 0] < 0.5
            pad = pad & ~pad.all(1, keepdim=True)  # no face anywhere: attend over the zero rows
            h = self.seq(h + self.pos[:, : h.shape[1]], src_key_padding_mask=pad)
        h = self.norm(h) * valid
        return h.sum(1) / valid.sum(1).clamp_min(1.0)

    def forward(self, seqs: list[torch.Tensor], au: torch.Tensor) -> list[torch.Tensor]:
        """Fuse the clip AU vector into each [B, T, d] sequence of `seqs` (same gate for all)."""
        a = self.encode(au)
        g = torch.sigmoid(self.gate(torch.cat([seqs[0].mean(1), a], dim=-1)))
        add = (g * self.proj(a)).unsqueeze(1)
        return [s + add for s in seqs]
