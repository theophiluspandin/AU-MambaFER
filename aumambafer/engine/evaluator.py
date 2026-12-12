"""Evaluation on a loader: metrics (plain NLL as the loss, C9) and the once-only final test."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from ..data.base import to_device
from ..utils.checkpoint import load_checkpoint
from ..utils.run import sha256_file, sha256_json
from .metrics import classification_metrics

FINAL_TEST_FILE = "final_test.json"
LOCK_FILE = "LOCK.json"
AMP = {"bf16": torch.bfloat16, "fp32": None}


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device | str,
    num_classes: int,
    precision: str = "fp32",
) -> dict[str, Any]:
    model.eval()
    device = torch.device(device)
    amp = AMP[precision]
    logits, labels = [], []
    for video, y in loader:
        with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
            out = model(to_device(video, device, non_blocking=True))
        logits.append(out.logits.float().cpu())
        labels.append(y)
    return classification_metrics(torch.cat(logits), torch.cat(labels), num_classes)


def write_lock(run_dir: str | Path, best: dict[str, Any], cfg: dict[str, Any]) -> Path:
    """LOCK.json at the end of fit, before any test: per selected checkpoint its epoch, value and
    sha256, plus the config hash. `run_final_test` refuses a checkpoint that differs from it."""
    run_dir = Path(run_dir)
    record = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "config_sha256": sha256_json(cfg),
        "checkpoints": {
            m: {
                "file": f"best_{m}.pt",
                "epoch": b["epoch"],
                "value": b["value"],
                "sha256": sha256_file(run_dir / f"best_{m}.pt"),
            }
            for m, b in best.items()
        },
    }
    path = run_dir / LOCK_FILE
    path.write_text(json.dumps(record, indent=1))
    return path


def _check_lock(run_dir: Path, checkpoints: Sequence[str]) -> None:
    lock_path = run_dir / LOCK_FILE
    if not lock_path.exists():
        raise RuntimeError(f"no {LOCK_FILE} in {run_dir.name}: fit writes it before any test")
    lock = json.loads(lock_path.read_text())["checkpoints"]
    for m in checkpoints:
        if m not in lock or sha256_file(run_dir / f"best_{m}.pt") != lock[m]["sha256"]:
            raise RuntimeError(f"best_{m}.pt differs from {LOCK_FILE}: refusing to test")


def run_final_test(
    model: nn.Module,
    run_dir: str | Path,
    loader: DataLoader,
    device: torch.device | str,
    num_classes: int,
    precision: str = "fp32",
    checkpoints: Sequence[str] = ("uar", "war"),
) -> dict[str, dict[str, Any]]:
    """Evaluate each selected checkpoint (best_<metric>.pt) on the test split, once per run
    directory. Returns {metric: test metrics of the checkpoint chosen on that validation metric}.

    The result goes to final_test.json, which nothing in training or selection reads (C4)."""
    run_dir = Path(run_dir)
    marker = run_dir / FINAL_TEST_FILE
    if marker.exists():
        raise RuntimeError(f"the final test of {run_dir.name} already ran once: {marker}")
    _check_lock(run_dir, checkpoints)
    results, record = {}, {}
    for m in checkpoints:
        path = run_dir / f"best_{m}.pt"
        info = load_checkpoint(path, model)
        results[m] = evaluate(model.to(device), loader, device, num_classes, precision)
        record[m] = {
            "file": path.name,
            "sha256": sha256_file(path),
            "epoch": info.get("epoch"),
            "metrics": results[m],
        }
    summary = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "num_clips": len(loader.dataset),
        "checkpoints": record,
    }
    with open(marker, "x") as f:  # "x": refuse to overwrite a result written meanwhile
        json.dump(summary, f, indent=1)
    return results
