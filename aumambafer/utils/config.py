"""YAML configs with `_base_` inheritance and per-dataset overrides."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DATASETS = ("dfew", "ferv39k", "mafw", "ravdess", "cremad", "enterface05", "meld")


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Copy of `base` with `override` merged in: nested dicts merge, anything else replaces."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _load(path: Path) -> dict[str, Any]:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = cfg.pop("_base_", None)
    return deep_merge(_load(path.parent / base), cfg) if base else cfg


def load_config(
    path: str | Path, dataset: str | None = None, overrides: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Load `path` (following `_base_`), merge `overrides`, then resolve the dataset (`dataset`, or
    `data.name` when None) through `dataset_overrides`.

    Dataset facts (class list and order) live only under `dataset_overrides.<dataset>`, so a run
    can never inherit another dataset's labels."""
    cfg = deep_merge(_load(Path(path)), overrides or {})
    unknown = sorted(set(cfg.get("dataset_overrides") or {}) - set(DATASETS))
    if unknown:
        raise ValueError(f"dataset_overrides has unknown datasets {unknown}; known: {DATASETS}")
    if "classes" in cfg["data"]:
        raise ValueError("data.classes is dataset-specific: set dataset_overrides.<dataset>.data")
    dataset = dataset or cfg["data"]["name"]
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; known: {DATASETS}")
    cfg = deep_merge(cfg, cfg.get("dataset_overrides", {}).get(dataset, {}))
    cfg["data"]["name"] = dataset
    if not cfg["data"].get("classes"):
        raise ValueError(
            f"no class list for {dataset!r}: set dataset_overrides.{dataset}.data.classes"
        )
    return cfg
