"""Port of the thesis-v1 `SelectiveSSM` (train_AUmobilemamba_DFEW.py:244-277) as an explicit
choice, `scan="simple_v1"`. It is not Mamba: B and C are static parameters, the step size is
0.1 * sigmoid(dt_proj(tanh x)), there is no convolution and no ZOH. v1 used it silently whenever
`mamba_ssm` failed to import; here it runs only when the config asks for it."""

from __future__ import annotations

import math

import torch
from torch import nn


class SimpleV1SSM(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        expand: int = 2,
        init: str = "default",
        dt_scale: float | None = None,
        **_unused,
    ):
        super().__init__()
        self.dt_scale = 0.1 if dt_scale is None else float(dt_scale)  # v1 constant: 0.1
        if init not in ("default", "alt"):
            raise ValueError(f"init must be 'default' or 'alt', got {init!r}")
        self.d_state, self.d_inner = d_state, expand * d_model
        self.scan_path = "simple_v1"
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner)
        self.A = nn.Parameter(torch.full((self.d_inner, d_state), -1.0))
        self.B = nn.Parameter(torch.randn(self.d_inner, d_state) * 0.05)
        self.C = nn.Parameter(torch.randn(self.d_inner, d_state) * 0.05)
        self.D = nn.Parameter(torch.ones(self.d_inner) * 0.1)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        gain = 0.1 if init == "default" else 1.0  # v1 used 0.1 on all three projections
        for lin in (self.in_proj, self.dt_proj, self.out_proj):
            nn.init.xavier_uniform_(lin.weight, gain=gain)
        if init == "alt":  # Mamba-style: step size log-uniform in [1e-3, 1e-1] at initialisation
            dt = torch.exp(torch.rand(self.d_inner) * math.log(100.0) + math.log(1e-3))
            with torch.no_grad():
                self.dt_proj.bias.copy_(torch.logit((dt / self.dt_scale).clamp(1e-4, 1 - 1e-4)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, length, _ = x.shape
        x_gate, z = self.in_proj(x).chunk(2, dim=-1)
        x_gate = torch.tanh(x_gate)
        dt = torch.sigmoid(self.dt_proj(x_gate)) * self.dt_scale
        h = torch.zeros(b, self.d_inner, self.d_state, device=x.device, dtype=x.dtype)
        outs = []
        for t in range(length):
            h = h * torch.exp(-dt[:, t].unsqueeze(-1) * torch.abs(self.A)) + (
                self.B.unsqueeze(0) * x_gate[:, t].unsqueeze(-1)
            )
            outs.append(
                torch.sum(h * self.C.unsqueeze(0), dim=-1) + self.D.unsqueeze(0) * x_gate[:, t]
            )
        return self.out_proj(torch.stack(outs, dim=1) * torch.tanh(z))
