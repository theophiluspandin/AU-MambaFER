"""Phase 0.5 gradient-reach measurement and pass criteria (C2 plan section 4).

Criteria are constants fixed before any result exists (owner decision, 2026-11-03): in the same
run every temporal tensor group needs an RMS gradient per parameter >= GRAD_RATIO_MIN x LoRA's and
a path efficiency >= EFFICIENCY_RATIO_MIN x LoRA's, and the model must not collapse. The variant is
chosen by these criteria only; accuracy is reported but never selects.
"""

from __future__ import annotations

from itertools import islice

import torch

from ..data.base import to_device
from .telemetry import EFFICIENCY_RATIO_MIN, GRAD_RATIO_MIN, REFERENCE_GROUP, _named, group_of

COLLAPSE_SHARE = 0.9
TEMPORAL_GROUPS = ("ssm.A", "ssm.BC_dt", "ssm.dt", "ssm.D", "ssm.in", "ssm.out", "ssm.conv")


class PhaseStop(RuntimeError):
    """No Phase 0.5 variant passed the gradient criteria: stop and report (owner decision)."""


def gradient_reach(model, loss_fn, loader, n_batches: int = 40, device: str = "cuda") -> dict:
    """Mean over `n_batches` of the per-group gradient RMS of the total loss, in eval mode (no
    dropout, BatchNorm statistics and the anchor nudge untouched, nothing written to .grad)."""
    was_training = model.training
    model.eval()
    named = _named(model)
    sums: dict[str, float] = {}
    n = 0
    try:
        for video, labels in islice(loader, n_batches):
            video, labels = to_device(video, device), labels.to(device)
            total = loss_fn(model(video, labels), labels).total
            grads = torch.autograd.grad(total, [p for _, p in named], allow_unused=True)
            acc: dict[str, list[float]] = {}
            for (name, p), g in zip(named, grads, strict=True):
                a = acc.setdefault(group_of(name), [0.0, 0])
                a[0] += 0.0 if g is None else float(g.detach().float().pow(2).sum())
                a[1] += p.numel()
            for k, (g2, cnt) in acc.items():
                sums[k] = sums.get(k, 0.0) + (g2 / cnt) ** 0.5
            n += 1
    finally:
        model.train(was_training)
    rms = {k: v / n for k, v in sums.items()}
    ref = rms["feat_proj"]
    return {
        "n_batches": n,
        "grad_rms": rms,
        "share_vs_feat_proj": {k: v / ref for k, v in rms.items()},
    }


def evaluate_criteria(
    grad_rms: dict[str, float],
    path_efficiency: dict[str, float | None],
    max_pred_share: float,
) -> dict:
    """Pass/fail with reasons, every temporal group present measured against the LoRA group."""
    reasons = []
    ref_g, ref_e = grad_rms[REFERENCE_GROUP], path_efficiency[REFERENCE_GROUP]
    for g in TEMPORAL_GROUPS:
        if g in grad_rms and grad_rms[g] < GRAD_RATIO_MIN * ref_g:
            reasons.append(f"{g}: gradient {grad_rms[g] / ref_g:.4f} x LoRA < {GRAD_RATIO_MIN}")
        e = path_efficiency.get(g)
        if g in grad_rms and (e is None or e < EFFICIENCY_RATIO_MIN * ref_e):
            shown = "no movement" if e is None else f"{e / ref_e:.3f} x LoRA"
            reasons.append(f"{g}: path efficiency {shown} < {EFFICIENCY_RATIO_MIN}")
    if max_pred_share >= COLLAPSE_SHARE:
        reasons.append(f"collapse: one class takes {max_pred_share:.2f} of predictions")
    return {"passed": not reasons, "reasons": reasons}


def select_variant(results: list[dict]) -> dict:
    """Among the passing runs take the variant closest to the original model (lowest `pref`),
    then the smallest temporal-lr multiplier; accuracy is ignored. Raises PhaseStop if none
    passed."""
    passing = [r for r in results if r["passed"]]
    if not passing:
        raise PhaseStop("no variant passed the gradient criteria: stop and report")
    return min(passing, key=lambda r: (r["pref"], r["mult"]))
