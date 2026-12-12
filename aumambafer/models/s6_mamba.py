"""Selective state-space operator S6 (Mamba, Gu & Dao 2023; thesis §3.4, Eqs. 3.13-3.16).

Fixes C3: thesis-v1 fell back to an SSM with fixed B, C, a sigmoid step size and no convolution
whenever `mamba_ssm` failed to import. Here B_t, C_t and Δ_t are input-dependent, Δ_t goes through
softplus, the input passes a depthwise causal convolution, A is discretised by zero-order hold and
the output y_t = C_t h_t (Eq. 3.16; no D skip term, decision D15) is gated by SiLU. The scan is
pure PyTorch in fp32 by default (PLANS/00 §7); scan="cuda"
uses the `mamba_ssm` kernel (numerical reference, ablation A8) and fails loudly if it is missing.
"""

from __future__ import annotations

import functools
import math

import torch
import torch.nn.functional as F
from torch import nn


def selective_scan(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
    delta_bias: torch.Tensor | None = None,
    delta_softplus: bool = False,
) -> torch.Tensor:
    """h_t = exp(Δ_t A) h_{t-1} + Δ_t B_t u_t,  y_t = C_t h_t (+ D u_t if D is given), in fp32.

    Shapes as in `mamba_ssm.selective_scan_fn`: u, delta [b, d, L]; A [d, n]; B, C [b, n, L]; D [d].
    """
    u, delta, A, B, C = (t.float() for t in (u, delta, A, B, C))
    if delta_bias is not None:
        delta = delta + delta_bias.float()[:, None]
    if delta_softplus:
        delta = F.softplus(delta)
    dA = torch.exp(torch.einsum("bdl,dn->bdln", delta, A))
    dBu = torch.einsum("bdl,bnl,bdl->bdln", delta, B, u)
    h = u.new_zeros(u.shape[0], u.shape[1], A.shape[1])
    ys = []
    for t in range(u.shape[2]):
        h = dA[:, :, t] * h + dBu[:, :, t]
        ys.append(torch.einsum("bdn,bn->bd", h, C[:, :, t]))
    y = torch.stack(ys, dim=2)
    return y if D is None else y + u * D.float()[:, None]


@functools.cache
def _cuda_scan():
    try:
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    except (ImportError, OSError):  # missing, or built against another torch (C3)
        return None
    return selective_scan_fn


class S6(nn.Module):
    """Mamba mixer: in-projection, causal depthwise conv, selective scan, SiLU gate, out-proj."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        scan: str = "torch",
        dt_min: float = 1e-3,
        dt_max: float = 0.1,
        init: str = "default",
    ):
        super().__init__()
        if init not in ("default", "alt"):
            raise ValueError(f"init must be 'default' or 'alt', got {init!r}")
        if scan not in ("torch", "cuda"):
            raise ValueError(f"scan must be 'torch' or 'cuda', got {scan!r}")
        if scan == "cuda" and _cuda_scan() is None:
            raise RuntimeError(
                "scan='cuda' needs mamba_ssm's selective_scan_fn, which did not import"
            )
        d_inner = expand * d_model
        self.d_state = d_state
        self.dt_rank = math.ceil(d_model / 16)
        self.scan = scan
        self.scan_path = "torch"

        self.in_proj = nn.Linear(d_model, 2 * d_inner, bias=False)
        self.conv1d = nn.Conv1d(d_inner, d_inner, d_conv, groups=d_inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, d_inner)
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)
        # Thesis ¶238: A is learnable and starts at -1 everywhere (A = -exp(A_log) keeps it < 0).
        self.A_log = nn.Parameter(torch.zeros(d_inner, d_state))

        # Mamba initialisation of the step size: softplus(bias) ~ LogUniform[dt_min, dt_max].
        nn.init.uniform_(self.dt_proj.weight, -(self.dt_rank**-0.5), self.dt_rank**-0.5)
        dt = torch.exp(torch.rand(d_inner) * math.log(dt_max / dt_min) + math.log(dt_min))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        if init == "alt":  # Mamba-style: S4D-real A = -(1..n), out_proj with unit Xavier gain
            with torch.no_grad():
                n = torch.arange(1, d_state + 1, dtype=torch.float32)
                self.A_log.copy_(n.log().expand(d_inner, d_state))
            nn.init.xavier_uniform_(self.out_proj.weight, gain=1.0)

    def selection(self, x: torch.Tensor):
        """Scan inputs for x [b, L, d_model]: u, gate z, Δ (before bias and softplus), B_t, C_t."""
        length = x.shape[1]
        u, z = self.in_proj(x).chunk(2, dim=-1)
        u = F.silu(self.conv1d(u.transpose(1, 2))[..., :length])  # causal: drop the right pad
        dt, B, C = self.x_proj(u.transpose(1, 2)).split(
            [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        delta = F.linear(dt, self.dt_proj.weight).transpose(1, 2)
        return u, z, delta, B.transpose(1, 2), C.transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, z, delta, B, C = self.selection(x)
        kernel = _cuda_scan() if self.scan == "cuda" else None
        self.scan_path = "cuda" if kernel else "torch"
        with torch.autocast(x.device.type, enabled=False):
            u, delta, B, C = (t.float().contiguous() for t in (u, delta, B, C))
            y = (kernel or selective_scan)(
                u,
                delta,
                -torch.exp(self.A_log.float()),
                B,
                C,
                None,  # no D skip: y_t = C_t h_t (Eq. 3.16)
                delta_bias=self.dt_proj.bias.float(),
                delta_softplus=True,
            )
        return self.out_proj(y.transpose(1, 2).to(z.dtype) * F.silu(z))
