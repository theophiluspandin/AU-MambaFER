"""Training objective (thesis §3.10, Eq. 3.37) and the class-imbalance plan (§3.12, decision D8)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch
import torch.nn.functional as F

from ..models.aumambafer import ModelOutput


def focal_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    alpha: torch.Tensor | None = None,
    gamma: float = 0.0,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """-α_y (1 - p_y)^γ [(1 - ε) log p_y + ε mean_c log p_c] averaged over the batch.

    ε = 0 is Eq. 3.38; α=None, γ=0 is cross-entropy with label smoothing ε (decision D17).
    """
    logp_all = F.log_softmax(logits.float(), dim=-1)
    logp = logp_all.gather(1, target[:, None]).squeeze(1)
    loss = -logp
    if label_smoothing:
        loss = (1 - label_smoothing) * loss - label_smoothing * logp_all.mean(dim=-1)
    if gamma:
        loss = loss * (1 - logp.exp()) ** gamma
    if alpha is not None:
        loss = loss * alpha.to(loss)[target]
    return loss.mean()


def align_loss(z: torch.Tensor, prototypes: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """mean_b 1 - max_k cos(z_b, P[y_b, k]) for unit-norm z, P (Eq. 3.39)."""
    sim = torch.einsum("bd,bkd->bk", z, prototypes[labels])
    return (1 - sim.amax(dim=1)).mean()


def smoothness_loss(seq: torch.Tensor) -> torch.Tensor:
    """1 - cos(F_t, F_{t+1}) averaged over the batch and the T-1 adjacent pairs (Eq. 3.40)."""
    seq = seq.float()
    return (1 - F.cosine_similarity(seq[:, 1:], seq[:, :-1], dim=-1)).mean()


def geometry_loss(prototypes: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """(1/K) Σ_k ||(P_k P_k^T - J) ⊙ (1 - I)||_F^2, the Frobenius sum of Eq. 3.41 (decision D5)."""
    gram = torch.einsum("ckd,ekd->kce", prototypes, prototypes)
    off_diag = 1 - torch.eye(prototypes.shape[0], device=prototypes.device)
    return (((gram - target) * off_diag) ** 2).sum(dim=(1, 2)).mean()


def geo_weight(base: float, num_classes: int, scale: str) -> float:
    """λ_geo. "inv_num_classes_sq" (D5b) gives base / C^2: with the Frobenius sum this reproduces
    the thesis-v1 masked mean-squared loss weighted by `base`, for every class count."""
    if scale == "none":
        return base
    if scale == "inv_num_classes_sq":
        return base / num_classes**2
    raise ValueError(f"loss.geo_scale must be 'none' or 'inv_num_classes_sq', got {scale!r}")


def au_prior_kl(au_weights: torch.Tensor, au_matrix: torch.Tensor) -> torch.Tensor:
    """KL(π_c || w_c) with π_c = K_AU[c] / |K_AU[c]|_1, averaged over classes with an AU (Eq. 3.42).

    Eq. 3.42 is printed as KL(w_c || π_c), which is +inf: π_c has zeros and w_c is a softmax (> 0).
    The finite direction is used, as in the thesis-v1 code."""
    rows = au_matrix.sum(dim=1) > 0
    pi = au_matrix[rows] / au_matrix[rows].sum(dim=1, keepdim=True)
    return (torch.xlogy(pi, pi) - pi * au_weights[rows].float().log()).sum(dim=1).mean()


def apex_entropy(alpha: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Entropy of the apex attention, -Σ_t α_t log(α_t + ε), averaged over the batch (Eq. 3.43)."""
    return -(alpha * (alpha + eps).log()).sum(dim=1).mean()


def diversity_loss(prototypes: torch.Tensor) -> torch.Tensor:
    """(1/C) Σ_c mean_{k≠k'} ReLU(cos(P_ck, P_ck')) (Eq. 3.44); 0 when K = 1."""
    K = prototypes.shape[1]
    if K == 1:
        return prototypes.new_zeros(())
    gram = prototypes @ prototypes.transpose(1, 2)
    off_diag = 1 - torch.eye(K, device=prototypes.device)
    return (F.relu(gram) * off_diag).sum(dim=(1, 2)).mean() / (K * (K - 1))


# ---------------------------------------------------------------- class imbalance


def class_balanced_weights(counts: Sequence[int] | torch.Tensor, beta: float) -> torch.Tensor:
    """α_c ∝ (1 - β) / (1 - β^{n_c}) (¶299), normalised to mean 1 over the classes present in the
    training split. Absent classes get 0 instead of inf (R1)."""
    counts = torch.as_tensor(counts, dtype=torch.float64)
    present = counts > 0
    w = torch.where(present, (1 - beta) / (1 - beta ** counts.clamp(min=1)), 0.0)
    return (w / w[present].mean()).float()


@dataclass(frozen=True)
class ImbalancePlan:
    """Compound imbalance strategy (§3.12) for one training split."""

    minority: tuple[int, ...]  # boosted class indices
    alpha: torch.Tensor | None  # focal class weights; None = unweighted
    gamma: float  # focal γ; 0 = cross-entropy
    sampler_boost: torch.Tensor  # per-class factor M of the weighted sampler (¶338); 1 = none


def plan_imbalance(
    counts: Sequence[int] | torch.Tensor, classes: Sequence[str], cfg: Mapping[str, Any]
) -> ImbalancePlan:
    """policy "data_driven" (D8): minority = classes with 0 < n_c < minority_ratio x median n_c over
    present classes; without a minority the loss is plain cross-entropy and nothing is boosted
    (fixes C11, which boosted indices [5, 6] on balanced CREMA-D).
    policy "named" (thesis ¶338-339): always boost the classes listed in `minority`, by name."""
    counts = torch.as_tensor(counts)
    if len(counts) != len(classes):
        raise ValueError(f"{len(counts)} class counts for {len(classes)} classes")
    if not (counts > 0).any():
        raise ValueError("empty training split: every class count is 0")
    policy, names = cfg["policy"], list(cfg["minority"])
    if policy == "data_driven":
        if names:
            raise ValueError("imbalance.minority must be empty with policy data_driven")
        median = counts[counts > 0].double().quantile(0.5)
        minority = tuple(
            i for i, n in enumerate(counts.tolist()) if 0 < n < cfg["minority_ratio"] * median
        )
    elif policy == "named":
        unknown = [n for n in names if n not in classes]
        if unknown:
            raise ValueError(f"imbalance.minority names {unknown} are not in {list(classes)}")
        minority = tuple(sorted(classes.index(n) for n in names))
    else:
        raise ValueError(f"imbalance.policy must be 'data_driven' or 'named', got {policy!r}")

    boost = torch.ones(len(counts))
    if not minority:
        return ImbalancePlan((), None, 0.0, boost)
    idx = list(minority)
    boost[idx] = cfg["sampler_boost"]
    alpha = class_balanced_weights(counts, cfg["cb_beta"])
    alpha[idx] *= cfg["alpha_boost"]
    return ImbalancePlan(minority, alpha, float(cfg["focal_gamma"]), boost)


# ---------------------------------------------------------------- total


@dataclass
class LossOutput:
    total: torch.Tensor
    terms: dict[str, torch.Tensor]  # unweighted; logged per term


class CompositeLoss:
    """L = L_cls + Σ_i λ_i L_i (Eq. 3.37), in fp32. Terms whose inputs an ablation removes (D6) are
    skipped: no anchor head drops align/apex/div/geo/au, no AU prior drops geo/au."""

    def __init__(
        self,
        lambdas: Mapping[str, float],
        plan: ImbalancePlan,
        geo_scale: str,
        num_classes: int,
        label_smoothing: float = 0.0,
        scale: Mapping[str, float] | None = None,
    ):
        self.weights = {**lambdas, "geo": geo_weight(lambdas["geo"], num_classes, geo_scale)}
        unknown = sorted(set(scale or {}) - set(self.weights))
        if unknown:  # exploratory per-term multipliers (A5/A6); logged terms stay unscaled
            raise ValueError(
                f"loss.scale names unknown terms {unknown}; known: {sorted(self.weights)}"
            )
        self.weights = {k: v * (scale or {}).get(k, 1.0) for k, v in self.weights.items()}
        self.plan = plan
        self.label_smoothing = label_smoothing

    def to(self, device: torch.device | str) -> CompositeLoss:
        """Move the class weights once, instead of a host-to-device copy every step."""
        if self.plan.alpha is not None:
            self.plan = replace(self.plan, alpha=self.plan.alpha.to(device))
        return self

    def __call__(self, out: ModelOutput, labels: torch.Tensor) -> LossOutput:
        with torch.autocast(out.logits.device.type, enabled=False):
            terms = {
                "cls": focal_loss(
                    out.logits, labels, self.plan.alpha, self.plan.gamma, self.label_smoothing
                ),
                "temp": smoothness_loss(out.anchor_seq),
            }
            if out.prototypes is not None:
                terms["align"] = align_loss(out.z, out.prototypes, labels)
                terms["apex"] = apex_entropy(out.apex_weights)
                terms["div"] = diversity_loss(out.prototypes)
            if out.au_weights is not None:
                terms["geo"] = geometry_loss(out.prototypes, out.jaccard)
                terms["au"] = au_prior_kl(out.au_weights, out.au_matrix)
            total = terms["cls"] + sum(self.weights[k] * v for k, v in terms.items() if k != "cls")
        return LossOutput(total, terms)


def build_loss(cfg: Mapping[str, Any], class_counts: Sequence[int] | torch.Tensor) -> CompositeLoss:
    classes = cfg["data"]["classes"]
    plan = plan_imbalance(class_counts, classes, cfg["imbalance"])
    loss = cfg["loss"]
    return CompositeLoss(
        loss["lambda"],
        plan,
        loss["geo_scale"],
        len(classes),
        loss.get("label_smoothing", 0.0),
        loss.get("scale"),
    )
