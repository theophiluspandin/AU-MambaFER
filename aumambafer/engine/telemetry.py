"""Gradient and movement telemetry (C2 plan section 3).

Every `every` optimizer steps: per module group the RMS gradient per parameter (so groups of
different size compare), the update/weight norm ratio, and the counters for skipped steps and EMA
updates. Per epoch: displacement from the initial weights per group, and NOT_TRAINING flags.
Thresholds are constants here, fixed before any result exists (owner decision, 2026-11-03).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from ..data.base import to_device

# Locked 2026-11-03 before any Phase 0.5 result (owner decision). A group counts as trained when,
# in the same run, its RMS gradient per parameter is >= GRAD_RATIO_MIN x the LoRA group's and its
# path efficiency is >= EFFICIENCY_RATIO_MIN x the LoRA group's. Under AdamW displacement alone
# says little (a random walk also moves), so displacement is logged but does not decide.
GRAD_RATIO_MIN = 0.1
EFFICIENCY_RATIO_MIN = 0.5
FLAG_AFTER_EPOCH = 3
REFERENCE_GROUP = "lora"

_SSM_RULES = (
    ("A_log", "ssm.A"),
    ("mixer.A", "ssm.A"),  # simple_v1 tensors (A, B, C, D are direct parameters)
    ("mixer.B", "ssm.BC_dt"),
    ("mixer.C", "ssm.BC_dt"),
    ("mixer.D", "ssm.D"),
    ("x_proj", "ssm.BC_dt"),
    ("dt_proj", "ssm.dt"),
    ("in_proj", "ssm.in"),
    ("out_proj", "ssm.out"),
    ("conv1d", "ssm.conv"),
)


def group_of(name: str) -> str:
    """Telemetry group of a parameter name of `AUMambaFER` (top-level modules backbone, proj,
    temporal, linear_head, anchor_head, au_stream)."""
    if ".lora_" in f".{name}":
        return "lora"
    top = name.split(".", 1)[0]
    if top == "proj":
        return "feat_proj"
    if top == "linear_head":
        return "classifier"
    if top == "au_stream":
        return "au_stream"
    if top == "anchor_head":
        if "residual" in name:
            return "anchor.residual"
        if "log_tau" in name:
            return "anchor.tau"
        if "apex" in name:
            return "anchor.apex"
        return "anchor.au" if "au" in name else "anchor.other"
    if top == "temporal":
        if ".mixer." in name:
            tail = name.split(".mixer.", 1)[1]
            for key, group in _SSM_RULES:
                if key in name and (not key.startswith("mixer.") or tail == key[6:]):
                    return group
        if "norm" in name.split(".")[-2] or "norm" in name.split(".")[1]:
            return "temporal.norm"
        return "temporal.fusion"
    return "unassigned"


def _named(model: nn.Module):
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def group_stats(model: nn.Module, before: dict[str, torch.Tensor] | None = None) -> dict:
    """Per group: n_params, grad_rms (sqrt of mean g^2 over all elements, missing grad = 0),
    n_without_grad, and update_ratio = ||theta - before|| / ||before|| when `before` is given."""
    acc: dict[str, dict] = {}
    for name, p in _named(model):
        a = acc.setdefault(
            group_of(name),
            {"n": 0, "g2": 0.0, "nog": 0, "d2": 0.0, "w2": 0.0},
        )
        a["n"] += p.numel()
        if p.grad is None:
            a["nog"] += 1
        else:
            a["g2"] += float(p.grad.detach().float().pow(2).sum())
        if before is not None:
            w0 = before[name].float()
            a["d2"] += float((p.detach().float() - w0).pow(2).sum())
            a["w2"] += float(w0.pow(2).sum())
    out = {}
    for g, a in acc.items():
        out[g] = {
            "n_params": a["n"],
            "grad_rms": (a["g2"] / a["n"]) ** 0.5,
            "n_without_grad": a["nog"],
        }
        if before is not None:
            out[g]["update_ratio"] = (a["d2"] ** 0.5) / max(a["w2"] ** 0.5, 1e-12)
    return out


def not_training_flags(
    grad_rms: dict[str, float], path_eff: dict[str, float | None], epoch: int
) -> dict[str, str]:
    """NOT_TRAINING for a group below the locked ratios to the LoRA group (gradient RMS or path
    efficiency; undefined efficiency = no movement counts as below). Judged only after
    FLAG_AFTER_EPOCH epochs; the reference group itself is never flagged."""
    if epoch <= FLAG_AFTER_EPOCH:
        return {}
    ref_g, ref_e = grad_rms.get(REFERENCE_GROUP), path_eff.get(REFERENCE_GROUP)
    flags = {}
    for g in grad_rms:
        if g == REFERENCE_GROUP:
            continue
        low_g = bool(ref_g) and grad_rms[g] < GRAD_RATIO_MIN * ref_g
        e = path_eff.get(g)
        low_e = bool(ref_e) and (e is None or e < EFFICIENCY_RATIO_MIN * ref_e)
        if low_g or low_e:
            flags[g] = "NOT_TRAINING"
    return flags


class Telemetry:
    def __init__(self, model: nn.Module, every: int = 50, path: str | Path | None = None):
        self.model, self.every = model, every
        self.path = Path(path) if path else None
        self.init = {n: p.detach().clone() for n, p in _named(model)}
        self.skipped_steps = 0
        self.ema_updates = 0
        self.prev: dict[str, torch.Tensor] | None = None
        self.pre: dict | None = None
        self.last = {n: w.clone() for n, w in self.init.items()}  # weights at the last sample
        self._path: dict[str, float] = {}
        self._rms_sum: dict[str, float] = {}
        self._rms_n = 0

    def state_dict(self) -> dict:
        """Baseline, last-sample weights and path lengths, tensors on CPU (device-free)."""
        return {
            "init": {n: v.detach().cpu() for n, v in self.init.items()},
            "last": {n: v.detach().cpu() for n, v in self.last.items()},
            "path": dict(self._path),
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore onto the device of each parameter (torch.load gives CPU tensors)."""
        dev = {n: p.device for n, p in _named(self.model)}
        self.init = {n: v.to(dev[n]) for n, v in state["init"].items()}
        if "last" in state:
            self.last = {n: v.to(dev[n]) for n, v in state["last"].items()}
        self._path = dict(state.get("path", {}))

    def due(self, step: int) -> bool:
        return step % self.every == 0

    def snapshot(self) -> None:
        """Call on a due step after backward and before clipping and optimizer.step(): keeps the
        pre-clip gradient statistics and the weights, so `record` can add the update ratio."""
        self.pre = group_stats(self.model)
        self.prev = {n: p.detach().clone() for n, p in _named(self.model)}

    def count_skip(self) -> None:
        self.skipped_steps += 1

    def count_ema_update(self) -> None:
        self.ema_updates += 1

    def displacement(self) -> dict[str, float]:
        acc: dict[str, list[float]] = {}
        for n, p in _named(self.model):
            w0 = self.init[n].float()
            a = acc.setdefault(group_of(n), [0.0, 0.0])
            a[0] += float((p.detach().float() - w0).pow(2).sum())
            a[1] += float(w0.pow(2).sum())
        return {g: (d2**0.5) / max(w2**0.5, 1e-12) for g, (d2, w2) in acc.items()}

    def record(self, step: int, epoch: int, scale: float | None) -> dict:
        groups = self.pre if self.pre is not None else group_stats(self.model)
        if self.prev is not None:
            for g, st in group_stats(self.model, self.prev).items():
                groups[g]["update_ratio"] = st["update_ratio"]
        rec = {
            "step": step,
            "epoch": epoch,
            "scale": scale,
            "skipped_steps": self.skipped_steps,
            "ema_updates": self.ema_updates,
            "groups": groups,
        }
        for g, st in groups.items():
            self._rms_sum[g] = self._rms_sum.get(g, 0.0) + st["grad_rms"]
        self._rms_n += 1
        self._advance_path()
        self.prev = self.pre = None
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        return rec

    def _advance_path(self) -> None:
        """Add the distance from the previous sample to the current weights, per group."""
        acc: dict[str, float] = {}
        for n, p in _named(self.model):
            g = group_of(n)
            acc[g] = acc.get(g, 0.0) + float(
                (p.detach().float() - self.last[n].float()).pow(2).sum()
            )
            self.last[n] = p.detach().clone()
        for g, d2 in acc.items():
            self._path[g] = self._path.get(g, 0.0) + d2**0.5

    def path_efficiency(self) -> dict[str, float | None]:
        """Net displacement from init / total path length of the sampled weights, per group
        (1 = straight line, near 0 = random walk). None where the weights never moved."""
        disp_abs: dict[str, float] = {}
        for n, p in _named(self.model):
            g = group_of(n)
            disp_abs[g] = disp_abs.get(g, 0.0) + float(
                (p.detach().float() - self.init[n].float()).pow(2).sum()
            )
        return {
            g: (d2**0.5 / self._path[g] if self._path.get(g, 0.0) > 0 else None)
            for g, d2 in disp_abs.items()
        }

    def write(self, record: dict) -> None:
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

    def epoch_summary(self, epoch: int) -> dict:
        """Displacement per group, mean gradient RMS per group over the epoch's records and the
        NOT_TRAINING flags; resets the epoch accumulators."""
        disp = self.displacement()
        rms = {g: v / max(self._rms_n, 1) for g, v in self._rms_sum.items()}
        self._rms_sum, self._rms_n = {}, 0
        eff = self.path_efficiency()
        return {
            "displacement": disp,
            "grad_rms": rms,
            "path_efficiency": eff,
            "flags": not_training_flags(rms, eff, epoch),
        }


def probe_term_gradients(
    model, loss_fn, video, labels, device="cuda"
) -> dict[str, dict[str, float]]:
    """Gradient RMS per group of each weighted loss term on one fixed batch (eval mode, so
    dropout, BatchNorm statistics and the anchor head's nudge are untouched; gradients are taken
    with autograd.grad and never stored in .grad)."""
    was_training = model.training
    model.eval()
    try:
        video, labels = to_device(video, device), labels.to(device)
        out = model(video, labels)
        res = loss_fn(out, labels)
        named = _named(model)
        weights = getattr(loss_fn, "weights", {})
        share: dict[str, dict[str, float]] = {}
        for term, value in res.terms.items():
            weighted = value * weights.get(term, 1.0)
            if not weighted.requires_grad:
                grads = [None] * len(named)
            else:
                grads = torch.autograd.grad(
                    weighted, [p for _, p in named], retain_graph=True, allow_unused=True
                )
            acc: dict[str, list[float]] = {}
            for (n, p), g in zip(named, grads, strict=True):
                a = acc.setdefault(group_of(n), [0.0, 0])
                a[0] += 0.0 if g is None else float(g.detach().float().pow(2).sum())
                a[1] += p.numel()
            share[term] = {k: (v[0] / v[1]) ** 0.5 for k, v in acc.items()}
        return share
    finally:
        model.train(was_training)
