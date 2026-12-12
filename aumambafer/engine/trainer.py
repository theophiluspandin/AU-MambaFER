"""Training loop (PLANS/00 §3.2-3.3).

AdamW, warm-up + cosine schedule stepped per optimizer step, gradient clipping at 1.0 (bf16
autocast needs no loss scaling), model EMA, one forward with labels per optimizer step (the
anchor head's EMA nudge runs in that forward), NaN-step skipping, per-epoch instrumentation in
history.csv, selection and early stopping on validation data only, and trainable-only
checkpoints (C18).

Each epoch also writes resume.pt (decision D33): model, EMA, optimizer, scheduler, early-stopping
state, best records, history and RNG states, so `fit(resume=True)` continues a run cut off by a
crash from its last finished epoch. resume.pt is removed when fit() finishes.

The trainer never holds test data. `final_test` evaluates the selected checkpoint once, after
`fit`, and `fit` refuses to run again afterwards (C4).
"""

from __future__ import annotations

import json
import os
import random
import time
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from ..data.base import to_device
from ..utils.checkpoint import load_checkpoint, save_checkpoint, trainable_state
from .early_stop import Decision, EarlyStopping
from .ema import ModelEMA
from .evaluator import AMP, FINAL_TEST_FILE, evaluate, run_final_test, write_lock
from .losses import CompositeLoss, diversity_loss
from .schedule import build_scheduler
from .select import WindowSelector
from .telemetry import Telemetry, probe_term_gradients

COLLAPSE_SHARE = 0.9  # one class taking > 90 % of validation predictions raises the alarm
RESUME_FILE = "resume.pt"


@dataclass
class FitResult:
    epochs_run: int
    stop_reason: str
    select_on: str
    best: dict[str, dict[str, Any]]  # per target metric: epoch, value, val_metrics (¶354)


def param_groups(
    model: nn.Module, lr: float, other_lr: float | None, temporal_lr: float | None = None
) -> list[dict[str, Any]]:
    """AdamW groups (decision D7b): the backbone's LoRA factors at `lr`, every other trainable
    parameter (Mamba, anchor head, projections) at `other_lr`; None puts all at `lr`. The LoRA
    group comes first, so param_groups[0] is the backbone rate. `temporal_lr` (Phase 0.5) moves
    the temporal block into its own group at that rate; None keeps it in "other". Empty groups
    are dropped."""
    lora, other, temporal = [], [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            if ".lora_" in f".{name}":
                lora.append(p)
            elif temporal_lr is not None and name.startswith("temporal."):
                temporal.append(p)
            else:
                other.append(p)
    groups = [
        {"params": lora, "lr": lr, "name": "lora"},
        {"params": other, "lr": lr if other_lr is None else other_lr, "name": "other"},
        {"params": temporal, "lr": temporal_lr, "name": "temporal"},
    ]
    return [g for g in groups if g["params"]]


def scan_paths(model: nn.Module) -> list[str]:
    """Which S6 scan the Mamba blocks used in their last forward: "torch" or "cuda" (mamba_ssm)."""
    return sorted({m.scan_path for m in model.modules() if hasattr(m, "scan_path")})


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        loss_fn: CompositeLoss,
        cfg: dict[str, Any],
        run_dir: str | Path,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: str = "cuda",
    ):
        t = cfg["train"]
        if t["precision"] not in AMP:
            raise ValueError(f"train.precision must be one of {list(AMP)}, got {t['precision']!r}")
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.loss_fn = loss_fn.to(self.device)
        self.cfg, self.run_dir = cfg, Path(run_dir)
        self.train_loader, self.val_loader = train_loader, val_loader
        self.num_classes = len(cfg["data"]["classes"])
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        o = cfg["optim"]
        self.optimizer = torch.optim.AdamW(
            param_groups(self.model, o["lr"], o.get("other_lr"), o.get("temporal_lr")),
            lr=o["lr"],
            betas=tuple(o["betas"]),
            weight_decay=o["weight_decay"],
        )
        self.scheduler = build_scheduler(
            self.optimizer, cfg["schedule"], len(train_loader), t["epochs"]
        )
        self.ema = ModelEMA(self.model, t["model_ema"]["decay"], t["model_ema"]["warmup"])
        self.window = t.get("select_window", 1)
        if self.window > 1 and list(t["checkpoints"]) != ["uar"]:
            raise ValueError(
                "train.select_window > 1 selects on UAR only: train.checkpoints must be ['uar']"
            )
        if t["epochs"] < self.window:
            raise ValueError(f"train.epochs {t['epochs']} is below select_window {self.window}")
        es_criteria = list(t["early_stop"]["criteria"])
        if self.window > 1 and es_criteria != ["uar"]:
            raise ValueError(
                "train.select_window > 1 needs train.early_stop.criteria == ['uar'] "
                f"(patience and checkpoint use the same metric), got {es_criteria}"
            )
        self.selectors = {m: WindowSelector(self.window) for m in t["checkpoints"]}
        es = t["early_stop"]
        self.stopper = EarlyStopping(
            es["patience"],
            es["min_delta"],
            tuple(es["criteria"]),
            "uar",  # the guards watch UAR (¶352-353)
            es.get("plateau"),
            es.get("jump"),
        )
        self.result: FitResult | None = None
        tc = cfg.get("telemetry")  # absent = no telemetry
        self.tele = (
            Telemetry(self.model, tc["every"], self.run_dir / "telemetry.jsonl") if tc else None
        )
        self.probe_every = tc.get("probe_every", 0) if tc else 0
        self._probe_batch = None
        self.global_step = 0
        self.epoch_now = 0

    # ------------------------------------------------------------------ logging

    def log(self, msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(self.run_dir / "log.txt", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    # ------------------------------------------------------------------ training

    def _train_epoch(self) -> dict[str, float]:
        model, amp = self.model.train(), AMP[self.cfg["train"]["precision"]]
        clip = self.cfg["optim"]["grad_clip"]
        head = getattr(model, "anchor_head", None)
        sums: dict[str, torch.Tensor | float] = defaultdict(float)
        grad_norms, steps, skipped, correct, seen = [], 0, 0, 0, 0
        for video, labels in self.train_loader:
            video = to_device(video, self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            with torch.autocast(self.device.type, dtype=amp, enabled=amp is not None):
                out = model(video, labels)
            res = self.loss_fn(out, labels)
            self.optimizer.zero_grad(set_to_none=True)
            if not torch.isfinite(res.total):
                skipped += 1
                if self.tele:
                    self.tele.count_skip()
                continue
            res.total.backward()
            due = self.tele is not None and self.tele.due(self.global_step + 1)
            if due:
                self.tele.snapshot()  # pre-clip gradient statistics and the weights
            grad_norms.append(torch.nn.utils.clip_grad_norm_(self.params, clip))
            self.optimizer.step()
            self.scheduler.step()
            self.ema.update(model)
            self.global_step += 1
            steps += 1
            if self.tele:
                self.tele.count_ema_update()
                if due:
                    self.tele.record(self.global_step, self.epoch_now, None)
                if self.probe_every and self.global_step % self.probe_every == 0:
                    self._probe()
            correct += (out.logits.detach().argmax(-1) == labels).sum()  # live model, augmented
            seen += len(labels)
            sums["loss"] += res.total.detach()
            for k, v in res.terms.items():
                sums[k] += v.detach()
            sums["logit_abs_linear"] += out.logits_linear.detach().float().abs().mean()
            if out.logits_anchor is not None:
                sums["logit_abs_anchor"] += out.logits_anchor.detach().abs().mean()
                sums["nudge_norm"] += head.last_nudge_norm
            if out.gate is not None:
                sums["gate_mean"] += out.gate.detach().float().mean()
                sums["gate_std"] += out.gate.detach().float().std()
        if not steps:
            raise RuntimeError(f"no finite training step this epoch ({skipped} NaN skips)")
        terms = {"loss", *res.terms}
        stats = {f"train_{k}" if k in terms else k: float(v) / steps for k, v in sums.items()}
        norms = torch.stack(grad_norms).float()
        stats.update(
            grad_norm_mean=norms.mean().item(),
            grad_norm_max=norms.max().item(),
            clipped_pct=100 * (norms > clip).float().mean().item(),
            train_acc=float(correct) / seen,
            nan_skips=skipped,
            lr=self.optimizer.param_groups[0]["lr"],
            lr_other=self.optimizer.param_groups[-1]["lr"],
        )
        return stats

    def _probe(self) -> None:
        if self._probe_batch is None:  # fixed: the first validation batch (no augmentation)
            self._probe_batch = next(iter(self.val_loader))
        share = probe_term_gradients(self.model, self.loss_fn, *self._probe_batch, self.device)
        self.tele.write(
            {"kind": "probe", "step": self.global_step, "epoch": self.epoch_now, "terms": share}
        )

    @torch.no_grad()
    def _head_stats(self, residual_start: torch.Tensor | None) -> dict[str, float]:
        """Prototype-level instrumentation of the live model (PLANS/00 §3.3)."""
        head = getattr(self.model, "anchor_head", None)
        if head is None:
            return {}
        P, _, _ = head.prototypes()
        tau = head.log_tau.exp().clamp(head.tau_min, head.tau_max)
        stats = {
            "tau_mean": tau.mean().item(),
            "tau_min": tau.min().item(),
            "tau_max": tau.max().item(),
            "prototype_diversity": diversity_loss(P).item(),
            "residual_change": (head.residual - residual_start).norm().item(),
        }
        if head.jaccard is not None:
            gram = torch.einsum("ckd,ekd->kce", P, P)
            off = 1 - torch.eye(P.shape[0], device=P.device)
            err = ((gram - head.jaccard).abs() * off).sum() / (off.sum() * P.shape[1])
            stats["geometry_error"] = err.item()
        return stats

    def _stop_decision(self, epoch: int, selected: dict, smoothed: dict) -> Decision:
        """Early stopping sees the metric the checkpoint is chosen on: the window mean of UAR when
        select_window > 1 (no decision before the first full window), else the epoch value."""
        metrics = dict(selected)
        if self.window > 1:
            if smoothed["uar"] is None:
                return Decision(False, False)
            metrics["uar"] = smoothed["uar"]
        return self.stopper.step(epoch, metrics, selected["nll"])

    # ------------------------------------------------------------------ resume (D33)

    def _loader_generator(self) -> torch.Generator | None:
        sampler = getattr(self.train_loader, "sampler", None)
        return getattr(sampler, "generator", None) or getattr(self.train_loader, "generator", None)

    def _save_resume(self, epoch: int, history: list, best: dict, stopped: str | None) -> None:
        gen = self._loader_generator()
        state = {
            "model": trainable_state(self.model),
            "epoch": epoch,
            "ema": self.ema.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "stopper": dict(vars(self.stopper)),
            "best": best,
            "history": history,
            "stopped": stopped,
            "selectors": {m: sel.state() for m, sel in self.selectors.items()},
            "telemetry": self._telemetry_state(),
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "loader": gen.get_state() if gen is not None else None,
            },
        }
        tmp = self.run_dir / f"{RESUME_FILE}.tmp"
        torch.save(state, tmp)
        os.replace(tmp, self.run_dir / RESUME_FILE)  # a crash mid-write keeps the previous file

    def _telemetry_state(self) -> dict[str, Any] | None:
        if self.tele is None:
            return None
        return {
            "global_step": self.global_step,
            **self.tele.state_dict(),
            "skipped_steps": self.tele.skipped_steps,
            "ema_updates": self.tele.ema_updates,
        }

    def _load_resume(self) -> dict[str, Any]:
        state = load_checkpoint(self.run_dir / RESUME_FILE, self.model)
        self.ema.load_state_dict(state["ema"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        vars(self.stopper).update(state["stopper"])
        for m, values in state.get("selectors", {}).items():
            self.selectors[m].load_state(values)
        tele = state.get("telemetry")
        if tele and self.tele:
            self.global_step = tele["global_step"]
            self.tele.load_state_dict(tele)
            self.tele.skipped_steps = tele["skipped_steps"]
            self.tele.ema_updates = tele["ema_updates"]
        rng = state["rng"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        if rng["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda"])
        gen = self._loader_generator()
        if gen is not None and rng["loader"] is not None:
            gen.set_state(rng["loader"])
        return state

    # ------------------------------------------------------------------ fit / test

    def fit(self, resume: bool = False) -> FitResult:
        """Train with selection and early stopping on validation. resume=True continues from
        resume.pt after the last finished epoch (decision D33)."""
        if (self.run_dir / FINAL_TEST_FILE).exists():
            raise RuntimeError("the final test of this run already ran; fit is closed")
        t = self.cfg["train"]
        select_on, stop_reason, history = t["select_on"], "max epochs", []
        best = {
            m: {"epoch": None, "value": -float("inf"), "val_metrics": {}} for m in t["checkpoints"]
        }
        start, stopped = 1, None
        if resume:
            state = self._load_resume()
            start, history, best, stopped = (
                state["epoch"] + 1,
                state["history"],
                state["best"],
                state["stopped"],
            )
            self.log(f"resumed from {RESUME_FILE} after epoch {state['epoch']}")
        head = getattr(self.model, "anchor_head", None)
        epoch = start - 1
        for epoch in range(start, t["epochs"] + 1 if stopped is None else start):
            start = time.time()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            r0 = head.residual.detach().clone() if head is not None else None
            self.epoch_now = epoch
            row: dict[str, Any] = {"epoch": epoch, **self._train_epoch(), **self._head_stats(r0)}
            if self.tele:
                summ = self.tele.epoch_summary(epoch)
                row.update({f"disp_{g}": v for g, v in summ["displacement"].items()})
                row.update({f"pe_{g}": v for g, v in summ["path_efficiency"].items()})
                row.update({f"gradrms_{g}": v for g, v in summ["grad_rms"].items()})
                row["not_training"] = ",".join(sorted(summ["flags"]))
            row["temporal_scan"] = ",".join(scan_paths(self.model))
            if epoch == 1:
                self.log(f"temporal scan ran on: {row['temporal_scan'] or 'none (no S6 block)'}")
            live = evaluate(
                self.model, self.val_loader, self.device, self.num_classes, t["precision"]
            )
            with self.ema.swap_into(self.model):
                ema = evaluate(
                    self.model, self.val_loader, self.device, self.num_classes, t["precision"]
                )
            selected = ema if select_on == "ema" else live
            smoothed = {m: self.selectors[m].update(selected[m]) for m in best}
            decision = self._stop_decision(epoch, selected, smoothed)
            improved = [  # strictly larger: a tie keeps the earlier epoch
                m for m in best if smoothed[m] is not None and smoothed[m] > best[m]["value"]
            ]
            if improved:  # ¶354: a best checkpoint per target metric, chosen on validation only
                scalars = {k: v for k, v in selected.items() if not isinstance(v, list)}
                info = {"epoch": epoch, "select_on": select_on, "val_metrics": selected}
                swap = self.ema.swap_into(self.model) if select_on == "ema" else nullcontext()
                with swap:
                    for m in improved:
                        best[m] = {
                            "epoch": epoch,
                            "value": smoothed[m],
                            "raw_value": selected[m],
                            "val_metrics": scalars,
                        }
                        path = self.run_dir / f"best_{m}.pt"
                        save_checkpoint(path, self.model, {**info, "selected_on": m})
            for prefix, metrics in (("val", live), ("ema_val", ema)):
                for k, v in metrics.items():
                    row[f"{prefix}_{k}"] = json.dumps(v) if isinstance(v, list) else v
            row.update({f"select_{m}": smoothed[m] for m in best})
            row.update(
                collapse_alarm=ema["max_pred_share"] > COLLAPSE_SHARE,
                new_best=",".join(improved),
                epoch_time_s=time.time() - start,
                gpu_mem_gb=(
                    torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
                ),
            )
            history.append(row)
            pd.DataFrame(history).to_csv(self.run_dir / "history.csv", index=False)
            self.log(
                f"epoch {epoch}: train loss {row['train_loss']:.4f} | val {select_on} "
                f"uar {selected['uar']:.4f} war {selected['war']:.4f} nll {selected['nll']:.4f}"
                f"{' | new best ' + ', '.join(improved) if improved else ''}"
                f"{' | COLLAPSE ALARM' if row['collapse_alarm'] else ''}"
            )
            self._save_resume(epoch, history, best, decision.reason if decision.stop else None)
            if decision.stop:
                stop_reason = decision.reason
                break
        if stopped is not None:  # the run had already stopped before the interruption
            stop_reason = stopped
        last = {"model": trainable_state(self.model), "ema": self.ema.state_dict(), "epoch": epoch}
        torch.save(last, self.run_dir / "last.pt")
        (self.run_dir / RESUME_FILE).unlink(missing_ok=True)
        write_lock(self.run_dir, best, self.cfg)  # checkpoint hashes, before any test
        self.result = FitResult(epoch, stop_reason, select_on, best)
        chosen = ", ".join(f"{m} epoch {b['epoch']} ({b['value']:.4f})" for m, b in best.items())
        self.log(f"selected on {select_on} validation: {chosen}; stopped: {stop_reason}")
        return self.result

    def final_test(self, test_loader: DataLoader) -> dict[str, dict[str, Any]]:
        """Evaluate each best checkpoint on the test split, once, after `fit` has selected them."""
        if self.result is None:
            raise RuntimeError("final_test needs a finished fit(): selection comes first")
        t = self.cfg["train"]
        return run_final_test(
            self.model,
            self.run_dir,
            test_loader,
            self.device,
            self.num_classes,
            t["precision"],
            t["checkpoints"],
        )
