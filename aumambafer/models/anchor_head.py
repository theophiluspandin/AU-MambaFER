"""Temporal Action-Unit anchor head (thesis §3.6-3.9 and §3.11.1).

Prototypes P[c, k] = normalize(w_c · E_AU + R[c, k]) with w_c = softmax(W_comp[c]); a sample's
dual-pooled, L2-normalised feature z is scored against them with per-class temperatures and
LogSumExp over the K phase prototypes. During training the residual R is also nudged toward a
phase-wise EMA of the class features (fixes C1; R stays trainable, fixes C2).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from .au_prior import jaccard


def phase_bounds(num_frames: int, num_phases: int) -> list[int]:
    """Frame boundaries of the K equal-length phases (Eq. 3.28): T=16, K=3 -> [0, 5, 11, 16]."""
    if num_frames < num_phases:
        raise ValueError(f"need at least one frame per phase: T={num_frames} < K={num_phases}")
    return [math.floor(k * num_frames / num_phases + 0.5) for k in range(num_phases + 1)]


class AnchorOutput(NamedTuple):
    logits: torch.Tensor  # [B, C], fp32
    z: torch.Tensor  # [B, d] unit-norm global feature
    prototypes: torch.Tensor  # [C, K, d] unit-norm
    apex_weights: torch.Tensor  # [B, T]
    au_weights: torch.Tensor | None  # [C, A] softmax composition; None without AU prior


NUDGE_TARGETS = ("printed", "normalized", "norm_preserving")  # Eq. 3.31 variants (D12)


class AnchorHead(nn.Module):
    """`au_matrix=None` gives the "no AU prior" ablation (D6a): free learnable base anchors."""

    def __init__(
        self,
        d_model: int,
        num_classes: int,
        num_prototypes: int,
        au_matrix: torch.Tensor | None = None,
        comp_offset: float = 0.1,
        residual_std: float = 0.01,
        ema_momentum: float = 0.05,
        nudge: float = 0.10,
        nudge_target: str = "printed",
        tau_init: float = 0.07,
        tau_min: float = 0.03,
        tau_max: float = 0.30,
        au_init: str = "au",
    ):
        super().__init__()
        if au_init not in ("au", "random"):
            raise ValueError(f"au_init must be 'au' or 'random', got {au_init!r}")
        C, K = num_classes, num_prototypes
        if au_matrix is None:
            self.register_buffer("au_matrix", None)
            self.register_buffer("jaccard", None)
            self.free_anchors = nn.Parameter(nn.init.xavier_uniform_(torch.empty(C, d_model)))
        else:
            if au_matrix.shape[0] != C:
                raise ValueError(f"AU matrix has {au_matrix.shape[0]} rows for {C} classes")
            au_matrix = au_matrix.float()
            self.register_buffer("au_matrix", au_matrix)
            self.register_buffer("jaccard", jaccard(au_matrix))  # Eq. 3.27
            # "random" (Phase 1 A4): U[0, 1) + offset instead of the AU table; the loss targets stay
            comp = au_matrix if au_init == "au" else torch.rand_like(au_matrix)
            self.au_composition = nn.Parameter(comp + comp_offset)  # Eq. 3.23
            self.au_basis = nn.Parameter(
                nn.init.xavier_uniform_(torch.empty(au_matrix.shape[1], d_model))
            )
        self.residual = nn.Parameter(residual_std * torch.randn(C, K, d_model))
        self.register_buffer("ema_anchors", torch.zeros(C, K, d_model))
        self.register_buffer("last_nudge_norm", torch.zeros(()), persistent=False)
        self.apex_attn = nn.Sequential(  # Eq. 3.33
            nn.Linear(d_model, d_model // 4), nn.Tanh(), nn.Linear(d_model // 4, 1)
        )
        self.pool_proj = nn.Sequential(  # Eq. 3.36: Linear -> GELU -> LN
            nn.Linear(2 * d_model, d_model), nn.GELU(), nn.LayerNorm(d_model)
        )
        self.log_tau = nn.Parameter(torch.full((C,), math.log(tau_init)))
        self.tau_min, self.tau_max = tau_min, tau_max
        if nudge_target not in NUDGE_TARGETS:
            raise ValueError(f"nudge_target must be one of {NUDGE_TARGETS}, got {nudge_target!r}")
        self.ema_momentum, self.nudge, self.nudge_target = ema_momentum, nudge, nudge_target

    def prototypes(self):
        """(P [C, K, d] unit-norm, P before normalisation, AU composition weights or None)."""
        if self.au_matrix is None:
            base, w = self.free_anchors, None
        else:
            w = torch.softmax(self.au_composition, dim=-1)  # Eq. 3.24
            base = w @ self.au_basis  # Eq. 3.25
        unnorm = base.unsqueeze(1) + self.residual
        return F.normalize(unnorm, dim=-1), unnorm, w  # Eq. 3.26

    def forward(self, seq: torch.Tensor, labels: torch.Tensor | None = None) -> AnchorOutput:
        """seq [B, T, d]; `labels` drive the EMA nudge in training mode only."""
        with torch.autocast(seq.device.type, enabled=False):
            seq = seq.float()
            alpha = torch.softmax(self.apex_attn(seq).squeeze(-1), dim=1)  # Eq. 3.34
            z_apex = torch.einsum("bt,btd->bd", alpha, seq)  # Eq. 3.35
            pooled = self.pool_proj(torch.cat([seq.mean(dim=1), z_apex], dim=-1))
            z = F.normalize(pooled, dim=-1)
            P, unnorm, w = self.prototypes()
            tau = self.log_tau.exp().clamp(self.tau_min, self.tau_max)
            sim = torch.einsum("bd,ckd->bck", z, P) / tau[:, None]  # Eq. 3.45
            logits = sim.logsumexp(dim=-1)  # Eq. 3.46
            if self.training and labels is not None:
                present = self._update_ema(seq.detach(), labels)
                self._nudge(present, unnorm.detach())
        return AnchorOutput(logits, z, P, alpha, w)

    @torch.no_grad()
    def _update_ema(self, seq: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Ê[c,k] <- (1-m) Ê[c,k] + m normalize(μ_{c,k}) for the classes in the batch, μ_{c,k} the
        mean of the class-c frames in phase k (Eqs. 3.29-3.30). Returns the present classes."""
        C, K = self.residual.shape[:2]
        b = phase_bounds(seq.shape[1], K)
        phase = torch.stack([seq[:, b[k] : b[k + 1]].mean(dim=1) for k in range(K)], dim=1)
        onehot = F.one_hot(labels, C).to(seq.dtype)
        counts = onehot.sum(dim=0)
        present = counts.nonzero().squeeze(1)
        mu = torch.einsum("bc,bkd->ckd", onehot, phase)[present] / counts[present, None, None]
        m = self.ema_momentum
        self.ema_anchors[present] = (1 - m) * self.ema_anchors[present] + m * F.normalize(
            mu, dim=-1, eps=1e-8
        )
        return present

    @torch.no_grad()
    def _nudge(self, present: torch.Tensor, unnorm: torch.Tensor) -> None:
        """R[c] += δ (Ê[c,k] |P_unnorm[c,k]| - P_unnorm[c,k]). nudge_target "printed" = Eq. 3.31 as
        printed (D12): Ê is used as stored. Ê is an EMA of unit vectors, so |Ê| < 1 and the update
        shrinks |P_unnorm| by about δ(1 - |Ê|) per batch with no fixed point above 0 (S3b smoke:
        0.44 -> 5e-4 in 2 epochs). "normalized" = ¶286 prose: target normalize(Ê) |P_unnorm|; it
        still shrinks |P_unnorm| unless P is aligned with Ê (0.44 -> 0.07 in 2 epochs).
        "norm_preserving" (not in the thesis) applies the "normalized" step and rescales P_unnorm
        back to its old norm, so only the direction moves. In-place on the parameter storage: the
        thesis-v1
        `R.data[mask].add_()` wrote into a copy and never moved R (C1)."""
        p, e = unnorm[present], self.ema_anchors[present]
        if self.nudge_target != "printed":
            e = F.normalize(e, dim=-1, eps=1e-8)
        norm = p.norm(dim=-1, keepdim=True)
        delta = self.nudge * (e * norm - p)
        if self.nudge_target == "norm_preserving":
            moved = p + delta
            delta = moved * (norm / moved.norm(dim=-1, keepdim=True).clamp_min(1e-12)) - p
        self.residual.data.index_add_(0, present, delta)
        self.last_nudge_norm.copy_(delta.norm())
