"""Run bookkeeping: run directories, runs/registry.csv (one row per run) and the run README.

Layout (PLANS/13 §3): runs/<dataset>/<YYYYMMDD-HHMM>_<stage>_<config>_<fold|seed>/."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import timm
import torch

REGISTRY_COLUMNS = (
    "run_id",
    "created",
    "dataset",
    "stage",
    "config",
    "fold",
    "seed",
    "ablation",
    "status",
    "git_commit",
    "git_dirty",
    "config_sha256",
    "split_sha256",
    "cache_sha256",
    "epochs_run",
    # ¶354 (D14): best_uar.pt and best_war.pt are both chosen on validation; test UAR is from
    # best_uar.pt, test WAR from best_war.pt, the *_at_best_* columns keep the single-model view.
    "best_epoch_uar",
    "val_uar",
    "best_epoch_war",
    "val_war",
    "test_uar",
    "test_war",
    "test_war_at_best_uar",
    "test_uar_at_best_war",
    "test_macro_f1",  # best_uar.pt
    "test_weighted_f1",  # best_uar.pt
    "run_dir",
)


def make_run_dir(runs_root: str | Path, dataset: str, stage: str, config: str, tag: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    base = Path(runs_root) / dataset / f"{stamp}_{stage}_{config}_{tag}"
    path, n = base, 1
    while path.exists():
        n += 1
        path = base.with_name(f"{base.name}-{n}")
    path.mkdir(parents=True)
    return path


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def git_state(repo: str | Path) -> dict[str, Any]:
    def git(*args):
        out = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)
        return out.stdout.strip() if out.returncode == 0 else ""

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def environment() -> dict[str, str]:
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "timm": timm.__version__,
        "cuda": str(torch.version.cuda),
        "gpu": gpu,
        "host": platform.node(),
    }


def append_registry(runs_root: str | Path, row: dict[str, Any]) -> None:
    unknown = set(row) - set(REGISTRY_COLUMNS)
    if unknown:
        raise KeyError(f"not registry columns: {sorted(unknown)}")
    path = Path(runs_root) / "registry.csv"
    new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, REGISTRY_COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def update_registry(runs_root: str | Path, row: dict[str, Any]) -> None:
    """Replace the one row with this run_id (atomic file replace); other rows are kept as is."""
    path = Path(runs_root) / "registry.csv"
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    hits = [i for i, r in enumerate(rows) if r["run_id"] == row["run_id"]]
    if len(hits) != 1:
        raise KeyError(f"{len(hits)} registry rows for run {row['run_id']!r}")
    rows[hits[0]] = row
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, REGISTRY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def _test_metrics(meta: dict[str, Any]) -> dict[str, dict[str, Any]]:
    checkpoints = (meta.get("final_test") or {}).get("checkpoints", {})
    return {m: c["metrics"] for m, c in checkpoints.items()}


def registry_row(meta: dict[str, Any]) -> dict[str, Any]:
    best = (meta.get("fit") or {}).get("best", {})
    b_uar, b_war = best.get("uar", {}), best.get("war", {})
    test = _test_metrics(meta)
    t_uar, t_war = test.get("uar", {}), test.get("war", {})
    return {
        "run_id": meta["run_id"],
        "created": meta["created"],
        "dataset": meta["dataset"],
        "stage": meta["stage"],
        "config": meta["config_name"],
        "fold": meta["fold"],
        "seed": meta["seed"],
        "ablation": meta["ablation"],
        "status": meta["status"],
        "git_commit": meta["git"]["commit"],
        "git_dirty": meta["git"]["dirty"],
        "config_sha256": meta["config_sha256"],
        "split_sha256": meta["split_sha256"],
        "cache_sha256": meta["cache_sha256"],
        "epochs_run": (meta.get("fit") or {}).get("epochs_run", ""),
        "best_epoch_uar": b_uar.get("epoch", ""),
        "val_uar": b_uar.get("value", ""),
        "best_epoch_war": b_war.get("epoch", ""),
        "val_war": b_war.get("value", ""),
        "test_uar": t_uar.get("uar", ""),
        "test_war": t_war.get("war", ""),
        "test_war_at_best_uar": t_uar.get("war", ""),
        "test_uar_at_best_war": t_war.get("uar", ""),
        "test_macro_f1": t_uar.get("macro_f1", ""),
        "test_weighted_f1": t_uar.get("weighted_f1", ""),
        "run_dir": meta["run_dir"],
    }


def _fmt(x: Any) -> str:
    return f"{x:.4f}" if isinstance(x, float) else str(x)


def _table(columns: dict[str, dict[str, Any]]) -> list[str]:
    """Markdown table: one row per scalar metric, one column per checkpoint."""
    names = [k for k, v in next(iter(columns.values())).items() if not isinstance(v, list)]
    return [
        "| metric | " + " | ".join(columns) + " |",
        "|---|" + "---|" * len(columns),
        *[f"| {k} | " + " | ".join(_fmt(c[k]) for c in columns.values()) + " |" for k in names],
    ]


def write_run_readme(run_dir: str | Path, meta: dict[str, Any]) -> None:
    fit, test = meta.get("fit") or {}, meta.get("final_test")
    lines = [
        f"# {meta['run_id']}",
        "",
        "| | |",
        "|---|---|",
        f"| Dataset / fold / seed | {meta['dataset']} / {meta['fold']} / {meta['seed']} |",
        f"| Stage / config / ablation | {meta['stage']} / {meta['config_name']} / "
        f"{meta['ablation']} |",
        f"| Status | {meta['status']} |",
        f"| Created | {meta['created']} |",
        "",
        "## Reproduce",
        "```bash",
        meta["command"],
        "```",
        f"Overrides: `{json.dumps(meta['overrides'], sort_keys=True)}`",
        "",
        "## Provenance",
        f"- git commit `{meta['git']['commit']}` (uncommitted changes: {meta['git']['dirty']})",
        f"- config `{meta['config_path']}`, resolved sha256 `{meta['config_sha256']}` "
        "(resolved copy: config.yaml)",
        f"- split file `{meta['split_file']}`, sha256 `{meta['split_sha256']}`",
        f"- cache `{meta['cache_dir']}`, MANIFEST sha256 `{meta['cache_sha256']}`",
        "- " + ", ".join(f"{k} {v}" for k, v in meta["env"].items()),
        "",
        "## Validation (model selection)",
    ]
    if fit:
        best = fit["best"]
        lines += [
            f"{fit['epochs_run']} epochs ({fit['select_on']} weights); "
            f"stopped: {fit['stop_reason']}. One checkpoint per target metric (thesis ¶354), "
            "each chosen on validation.",
            "",
            *_table(
                {f"best_{m}.pt (epoch {b['epoch']})": b["val_metrics"] for m, b in best.items()}
            ),
        ]
    else:
        lines.append("Not finished.")
    lines += ["", "## Final test"]
    if test:
        cks = test["checkpoints"]
        lines += [
            f"Final test: done {test['time']}, {test['num_clips']} clips. Each checkpoint "
            "evaluated once; never used for selection. Reported per ¶354: test UAR from "
            "best_uar.pt, test WAR from best_war.pt (two models); each column is one model.",
            "",
            *_table({f"{c['file']} (epoch {c['epoch']})": c["metrics"] for c in cks.values()}),
        ]
    else:
        lines.append("Final test: not run (tools/test.py, once per run).")
    if meta.get("error"):
        lines += ["", "## Error", "```", meta["error"], "```"]
    lines += [
        "",
        "## Files",
        "config.yaml (resolved config), run.json (this metadata), history.csv (one row per epoch), "
        "log.txt, best_uar.pt / best_war.pt (selected checkpoints: trainable weights + buffers), "
        "last.pt, "
        "final_test.json (after the final test).",
        "",
    ]
    Path(run_dir, "README.md").write_text("\n".join(lines), encoding="utf-8")
