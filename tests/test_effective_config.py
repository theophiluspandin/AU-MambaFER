"""Effective configuration with per-key source labels, defaults fingerprint and the refusal of
implicit keys (C2 plan section 2)."""

import json

import pytest

from aumambafer.utils.effective_config import (
    REQUIRED_KEYS,
    defaults_fingerprint,
    diff_fingerprints,
    require_explicit,
    resolve_with_sources,
    write_effective,
)


def _write(tmp_path):
    (tmp_path / "base.yaml").write_text(
        "data: {name: dfew}\n"
        "optim: {lr: 1.0e-5, other_lr: null}\n"
        "train: {epochs: 60}\n"
        "dataset_overrides:\n  dfew: {data: {classes: [a, b, c]}}\n"
    )
    (tmp_path / "child.yaml").write_text("_base_: base.yaml\ntrain: {epochs: 30}\n")
    return tmp_path / "child.yaml"


def test_every_leaf_has_a_source(tmp_path):
    cfg, src = resolve_with_sources(_write(tmp_path), overrides={"optim": {"lr": 2e-5}})
    assert cfg["train"]["epochs"] == 30 and src["train.epochs"] == "child.yaml"
    assert src["optim.lr"] == "cli" and cfg["optim"]["lr"] == 2e-5
    assert src["optim.other_lr"] == "base.yaml"
    assert src["data.classes"] == "dataset_overrides.dfew"
    assert set(src) == {k for k in src if src[k]}  # no empty labels
    assert all(
        v in {"cli", "base.yaml", "child.yaml", "dataset_overrides.dfew"} for v in src.values()
    )


def test_require_explicit_refuses_missing_or_none_required_key():
    cfg = {"optim": {"lr": 1e-5}}
    with pytest.raises(ValueError, match="optim.other_lr"):
        require_explicit(cfg, ["optim.lr", "optim.other_lr"])
    cfg["optim"]["other_lr"] = None  # None is a value only for keys declared nullable
    with pytest.raises(ValueError, match="optim.other_lr"):
        require_explicit(cfg, ["optim.lr", "optim.other_lr"], nullable=set())
    require_explicit(cfg, ["optim.lr", "optim.other_lr"], nullable={"optim.other_lr"})


def test_required_keys_cover_the_drift_prone_settings():
    for k in (
        "model.dropout.temporal",
        "schedule.warmup_epochs",
        "optim.other_lr",
        "model.temporal.scan",
        "train.epochs",
        "train.batch_size",
        "loss.lambda",
        "imbalance.focal_gamma",
        "train.early_stop.patience",
    ):
        assert k in REQUIRED_KEYS


def test_fingerprint_is_stable_and_detects_change():
    d = {"a": 1, "b": {"c": 2}}
    assert defaults_fingerprint(d) == defaults_fingerprint({"b": {"c": 2}, "a": 1})
    assert defaults_fingerprint(d) != defaults_fingerprint({"a": 1, "b": {"c": 3}})
    diff = diff_fingerprints(d, {"a": 1, "b": {"c": 3}, "e": 5})
    assert diff == {"b.c": (2, 3), "e": (None, 5)}


def test_write_effective_has_sources_and_environment(tmp_path):
    cfg, src = resolve_with_sources(_write(tmp_path))
    out = write_effective(tmp_path / "run", cfg, src, script_paths=[tmp_path / "base.yaml"])
    j = json.loads(out.read_text())
    assert j["values"]["train"]["epochs"] == 30
    assert j["sources"]["train.epochs"] == "child.yaml"
    env = j["environment"]
    for k in ("numpy", "opencv", "pillow", "torch", "python"):
        assert env[k]
    assert len(j["file_sha256"]["base.yaml"]) == 64
    assert len(j["config_sha256"]) == 64
