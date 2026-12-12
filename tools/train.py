"""Train one AU-MambaFER run: one dataset, fold and seed.

Writes runs/<dataset>/<YYYYMMDD-HHMM>_<stage>_<config>_fold<k>-seed<s>/ (resolved config.yaml,
run.json, README.md, history.csv, log.txt, best_uar.pt, best_war.pt, last.pt) and appends one row to
runs/registry.csv for every run, including failed ones. Model selection and early stopping use
validation data only; the test split is touched only with --final-test (or tools/test.py), once.

run.json is written at the start (status "running") and again at the end. A run cut off by a
crash keeps resume.pt from its last finished epoch; `--resume <run dir>` continues it with the
run's own config.yaml, split and cache (decision D33).

Example (from the FER folder):
    python github/tools/train.py --config github/configs/pilot.yaml --dataset dfew --fold 1 \\
        --splits github/splits/dfew.json --stage pilot
    python github/tools/train.py --resume runs/dfew/20261027-1300_pilot_pilot_fold1-seed42
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import traceback
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402
import yaml  # noqa: E402

from aumambafer.data.base import make_loaders, make_test_loader, train_class_counts  # noqa: E402
from aumambafer.data.cache import ClipCache  # noqa: E402
from aumambafer.data.cache import cache_dir as cache_path  # noqa: E402
from aumambafer.data.splits import get_fold, load_splits  # noqa: E402
from aumambafer.engine.losses import build_loss  # noqa: E402
from aumambafer.engine.trainer import RESUME_FILE, Trainer, scan_paths  # noqa: E402
from aumambafer.models import build_model  # noqa: E402
from aumambafer.utils.config import DATASETS, deep_merge  # noqa: E402
from aumambafer.utils.effective_config import (  # noqa: E402
    require_explicit,
    require_phase1,
    resolve_with_sources,
    temporal_mode_banner,
    write_effective,
)
from aumambafer.utils.run import (  # noqa: E402
    append_registry,
    environment,
    git_state,
    make_run_dir,
    registry_row,
    sha256_file,
    sha256_json,
    write_run_readme,
)
from aumambafer.utils.seed import seed_everything  # noqa: E402

# One enum replaces the thesis-v1 --mamba/--AU/--LoRA flags, which disabled their component (C12).
ABLATIONS = {
    "none": {},
    "no_au_prior": {"model": {"anchor_head": {"au_prior": False}}},  # D6a
    "no_anchor_head": {"model": {"anchor_head": {"enabled": False}}},  # D6b
    "no_mamba": {"model": {"temporal": {"mamba_layers": 0}}},  # A1: identity, heads + losses kept
}


def parse_overrides(items: list[str]) -> dict:
    """["a.b=1", "c=x"] -> {"a": {"b": 1}, "c": "x"}; values are parsed as YAML."""
    out: dict = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ValueError(f"override {item!r} is not key=value")
        node = out
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", help="experiment config, e.g. configs/pilot.yaml")
    p.add_argument("--dataset", choices=DATASETS)
    p.add_argument("--splits", help="split file from tools/make_splits.py")
    p.add_argument("--fold", default="1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stage", default="dev", help="run-name stage, e.g. smoke, pilot, final")
    p.add_argument("--ablation", default="none", choices=list(ABLATIONS))
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    p.add_argument("--cache-root", default="cache")
    p.add_argument("--runs-root", default="runs")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--final-test", action="store_true", help="evaluate the best checkpoints on test, once"
    )
    p.add_argument(
        "--expect-mode", choices=("symmetric", "asymmetric"), default="asymmetric",
        help="temporal mode the run must have (checked on the config and on the built model)",
    )  # fmt: skip
    p.add_argument("--resume", metavar="RUN_DIR", help="continue an interrupted run (D33)")
    args = p.parse_args(argv)
    if not args.resume and not (args.config and args.dataset):
        p.error("--config and --dataset are required unless --resume is given")
    return args


def new_run(args: argparse.Namespace, argv: list[str]) -> tuple[Path, dict, dict]:
    if not args.splits:
        raise SystemExit("--splits is required (tools/make_splits.py writes it)")
    overrides = deep_merge(parse_overrides(args.set), ABLATIONS[args.ablation])
    cfg, sources = resolve_with_sources(args.config, args.dataset, overrides)
    require_explicit(cfg)  # refuse before a run directory exists
    d = cfg["data"]
    if (d.get("limit_train") or d.get("limit_val")) and not args.stage.endswith("-smoke"):
        raise ValueError("data.limit_train / limit_val are for stages ending in -smoke only")
    if args.stage.startswith("phase1"):
        require_phase1(cfg, args.splits, args.expect_mode)
    config_name = Path(args.config).stem + ("" if args.ablation == "none" else f"-{args.ablation}")
    tag = f"fold{args.fold}-seed{args.seed}"
    run_dir = make_run_dir(args.runs_root, args.dataset, args.stage, config_name, tag)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    write_effective(run_dir, cfg, sources, [Path(__file__), Path(args.config)])
    cache_dir = cache_path(args.cache_root, args.dataset, cfg["data"])
    meta = {
        "run_id": run_dir.name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "command": "python tools/train.py " + shlex.join(argv),
        "dataset": args.dataset,
        "fold": args.fold,
        "seed": args.seed,
        "stage": args.stage,
        "config_path": str(Path(args.config).resolve()),
        "config_name": config_name,
        "ablation": args.ablation,
        "overrides": overrides,
        "config_sha256": sha256_json(cfg),
        "split_file": str(Path(args.splits).resolve()),
        "split_sha256": sha256_file(args.splits),
        "cache_dir": str(cache_dir.resolve()),
        "cache_sha256": sha256_file(cache_dir / "MANIFEST.json"),
        "git": git_state(REPO),
        "env": environment(),
        "status": "running",
        "run_dir": str(run_dir.resolve()),
    }
    return run_dir, cfg, meta


def resumed_run(args: argparse.Namespace) -> tuple[Path, dict, dict]:
    run_dir = Path(args.resume)
    meta = json.loads((run_dir / "run.json").read_text())
    if meta["status"] != "running" or not (run_dir / RESUME_FILE).exists():
        raise SystemExit(f"{run_dir.name}: nothing to resume (status {meta['status']!r})")
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    if sha256_json(cfg) != meta["config_sha256"]:
        raise ValueError(f"{run_dir.name}: config.yaml changed since the run started")
    if sha256_file(meta["split_file"]) != meta["split_sha256"]:
        raise ValueError(f"{meta['split_file']} changed since the run started")
    if sha256_file(Path(meta["cache_dir"]) / "MANIFEST.json") != meta["cache_sha256"]:
        raise ValueError(f"cache {meta['cache_dir']} changed since the run started")
    meta.setdefault("resumed", []).append(
        {"at": datetime.now().isoformat(timespec="seconds"), "git": git_state(REPO)}
    )
    return run_dir, cfg, meta


def main(argv: list[str] | None = None) -> Path:
    argv = sys.argv[1:] if argv is None else argv
    args = parse_args(argv)
    run_dir, cfg, meta = resumed_run(args) if args.resume else new_run(args, argv)
    (run_dir / "run.json").write_text(json.dumps(meta, indent=1, default=str))  # survives a crash
    if "HF_HOME" not in os.environ:
        print("warning: HF_HOME is not set; pretrained weights load from ~/.cache/huggingface")
    try:
        seed_everything(meta["seed"])
        model = build_model(cfg)  # first draw after seeding: tools/test.py rebuilds it the same way
        if args.stage.startswith("phase1"):
            print(temporal_mode_banner(model.temporal.mode, args.expect_mode), flush=True)
        cache, splits = ClipCache(meta["cache_dir"]), load_splits(meta["split_file"])
        if splits["index_sha256"] != cache.manifest["index_sha256"]:
            raise ValueError(f"{meta['split_file']} was made for another index than the cache")
        fold = get_fold(splits, meta["fold"])
        counts = train_class_counts(cache, fold, len(cfg["data"]["classes"]))
        loss = build_loss(cfg, counts)
        alpha = loss.plan.alpha
        meta["imbalance"] = {
            "train_class_counts": counts.tolist(),
            "minority": [cfg["data"]["classes"][i] for i in loss.plan.minority],
            "class_weights": alpha.tolist() if alpha is not None else [1.0] * len(counts),
        }
        pin = args.device.startswith("cuda")
        train_loader, val_loader = make_loaders(cfg, cache, fold, loss.plan, meta["seed"], pin)
        trainer = Trainer(model, loss, cfg, run_dir, train_loader, val_loader, args.device)
        meta["fit"] = asdict(trainer.fit(resume=bool(args.resume)))
        meta["temporal_scan"] = scan_paths(model)
        meta["status"] = "trained"
        if args.final_test:
            trainer.final_test(make_test_loader(cfg, cache, fold.test, pin))
            meta["final_test"] = json.loads((run_dir / "final_test.json").read_text())
            meta["status"] = "tested"
    except BaseException:
        meta["status"] = "failed"
        meta["error"] = traceback.format_exc(limit=5)
        raise
    finally:
        (run_dir / "run.json").write_text(json.dumps(meta, indent=1, default=str))
        write_run_readme(run_dir, meta)
        append_registry(run_dir.parent.parent, registry_row(meta))  # runs/<dataset>/<run>
    return run_dir


if __name__ == "__main__":
    main()
