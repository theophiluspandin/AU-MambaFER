"""Effective run configuration with a source label for every key (C2 plan section 2).

thesis-v1 runs were defined by the command line plus argparse defaults, and the defaults drifted
(dropout 0.5 vs 0.35, warm-up 3 vs 5). Here the resolved config is stored with the layer that
supplied each value, the keys that must never be implicit are checked before a run starts, and a
fingerprint of the code-level defaults lets two commits be diffed.
"""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any

import yaml

from .config import deep_merge, load_config
from .run import sha256_file, sha256_json

REQUIRED_KEYS = (
    "data.name",
    "data.num_frames",
    "data.image_size",
    "model.dropout.proj",
    "model.dropout.temporal",
    "model.dropout.head_in",
    "model.dropout.head_hidden",
    "model.temporal.mode",
    "model.temporal.scan",
    "model.temporal.init",
    "model.anchor_head.num_prototypes",
    "loss.lambda",
    "imbalance.focal_gamma",
    "optim.lr",
    "optim.other_lr",
    "optim.weight_decay",
    "optim.grad_clip",
    "schedule.warmup_epochs",
    "train.epochs",
    "train.batch_size",
    "train.precision",
    "train.select_window",
    "train.early_stop.patience",
)
NULLABLE = frozenset({"optim.other_lr"})


def _leaves(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and v:
            out.update(_leaves(v, key + "."))
        else:
            out[key] = v
    return out


def _file_chain(path: Path) -> list[tuple[str, dict[str, Any]]]:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = cfg.pop("_base_", None)
    chain = _file_chain(path.parent / base) if base else []
    return [*chain, (path.name, cfg)]


def resolve_with_sources(
    path: str | Path, dataset: str | None = None, overrides: dict[str, Any] | None = None
) -> tuple[dict[str, Any], dict[str, str]]:
    """Resolved config (as `load_config`) and {dotted key: layer name}. Layers, later wins:
    each file of the `_base_` chain, `cli` (overrides), then `dataset_overrides.<dataset>`."""
    cfg = load_config(path, dataset, overrides)
    layers = _file_chain(Path(path))
    layers.append(("cli", overrides or {}))
    merged = {}
    for _, layer in layers:
        merged = deep_merge(merged, layer)
    layers.append(
        (
            f"dataset_overrides.{cfg['data']['name']}",
            merged.get("dataset_overrides", {}).get(cfg["data"]["name"], {}),
        )
    )
    sources: dict[str, str] = {}
    for name, layer in layers:
        layer = {k: v for k, v in layer.items() if k != "dataset_overrides"}
        for key in _leaves(layer):
            sources[key] = name
    resolved = _leaves({k: v for k, v in cfg.items() if k != "dataset_overrides"})
    missing = sorted(set(resolved) - set(sources))
    if missing:  # a leaf with no supplying layer would be an implicit default
        raise ValueError(f"keys with no source layer: {missing}")
    return cfg, {k: sources[k] for k in resolved}


def require_explicit(
    cfg: dict[str, Any], keys=REQUIRED_KEYS, nullable: frozenset[str] | set[str] = NULLABLE
) -> None:
    """Refuse a config with a required key absent, or None where None is not declared allowed."""
    bad = []
    for key in keys:
        node: Any = cfg
        for part in key.split("."):
            if not isinstance(node, dict) or part not in node:
                bad.append(key)
                break
            node = node[part]
        else:
            if node is None and key not in nullable:
                bad.append(key)
    if bad:
        raise ValueError(f"required config keys missing or None: {bad}")


PHASE1_SPLIT_NAME = "dfew_official_folds_val22_seed42.json"
PHASE1_SPLIT_SHA256 = "6b107448efbf94114adc5ae2e344148c176f3d651fa8ad5dd5cd1bc9c590e353"


def temporal_mode_banner(actual: str, expected: str) -> str:
    """The line train.py prints from the BUILT model; refuses when it is not the expected mode."""
    if actual != expected:
        raise ValueError(f"temporal mode is {actual!r} but {expected!r} was expected")
    if actual == "asymmetric":
        return "[ASYMM] Asymmetric Temporal ENABLED (Mamba stream + Transformer anchor stream)"
    return "[ASYMM] disabled (symmetric temporal fusion)"


def require_phase1(
    cfg: dict[str, Any], splits_path: str | Path, expect_mode: str = "asymmetric"
) -> None:
    """Phase 1 and later runs must use the locked selection rule (c2_plan section 7, rule 7.1:
    UAR window mean over 3 epochs picks the checkpoint and drives patience) and the locked split
    (rule 7.2: 22 percent stratified validation), identified by file name and sha256."""
    mode = cfg.get("model", {}).get("temporal", {}).get("mode")
    if mode != expect_mode:
        raise ValueError(f"phase1 needs model.temporal.mode == {expect_mode!r}, got {mode!r}")
    t = cfg["train"]
    if t.get("select_window") != 3:
        raise ValueError(f"phase1 needs train.select_window == 3, got {t.get('select_window')!r}")
    if list(t.get("checkpoints", [])) != ["uar"]:
        raise ValueError(f"phase1 needs train.checkpoints == ['uar'], got {t.get('checkpoints')!r}")
    if list(t.get("early_stop", {}).get("criteria", [])) != ["uar"]:
        raise ValueError("phase1 needs train.early_stop.criteria == ['uar'] (same as selection)")
    path = Path(splits_path)
    if path.name != PHASE1_SPLIT_NAME:
        raise ValueError(f"phase1 split name must be {PHASE1_SPLIT_NAME}, got {path.name!r}")
    if not path.is_file():
        raise ValueError(f"phase1 split file not found: {path}")
    if (digest := sha256_file(path)) != PHASE1_SPLIT_SHA256:
        raise ValueError(f"phase1 split sha256 {digest} != locked {PHASE1_SPLIT_SHA256}")


def defaults_fingerprint(defaults: dict[str, Any]) -> str:
    return sha256_json(defaults)


def diff_fingerprints(old: dict[str, Any], new: dict[str, Any]) -> dict[str, tuple]:
    a, b = _leaves(old), _leaves(new)
    return {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}


def versions() -> dict[str, str]:
    import cv2
    import numpy
    import PIL
    import torch

    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "opencv": cv2.__version__,
        "pillow": PIL.__version__,
        "torch": torch.__version__,
    }


def write_effective(
    run_dir: str | Path, cfg: dict[str, Any], sources: dict[str, str], script_paths=()
) -> Path:
    """config_effective.json: values, per-key sources, config sha256, sha256 of the given files
    and library versions. The registry row is built from this file, not from a command line."""
    out = Path(run_dir)
    out.mkdir(parents=True, exist_ok=True)
    record = {
        "values": cfg,
        "sources": sources,
        "config_sha256": sha256_json(cfg),
        "file_sha256": {Path(p).name: sha256_file(p) for p in script_paths},
        "environment": versions(),
    }
    path = out / "config_effective.json"
    path.write_text(json.dumps(record, indent=1, sort_keys=True, default=str))
    return path


__all__ = [
    "REQUIRED_KEYS",
    "defaults_fingerprint",
    "diff_fingerprints",
    "require_explicit",
    "PHASE1_SPLIT_NAME",
    "PHASE1_SPLIT_SHA256",
    "require_phase1",
    "temporal_mode_banner",
    "resolve_with_sources",
    "versions",
    "write_effective",
]
