"""End-to-end on CPU (doc 12 §7): synthetic clips -> cache -> subject-independent splits ->
tools/train.py (2 epochs, tiny ViT, T=4) -> registry row + run README -> tools/test.py once ->
inference from the run directory."""

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from safetensors.torch import load_file

from aumambafer.inference.export import export_release
from aumambafer.inference.pipeline import Predictor
from aumambafer.inference.windows import predict_timeline, sliding_windows

REPO_CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _make_clips(root, n=24):
    """Class 0 = dark noise, class 1 = bright noise: separable in a couple of epochs."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        label = i % 2
        d = root / f"clip{i:02d}"
        d.mkdir(parents=True)
        for t in range(6):
            img = np.clip((40, 200)[label] + rng.normal(0, 20, (32, 32, 3)), 0, 255)
            cv2.imwrite(str(d / f"{t:03d}.png"), img.astype(np.uint8))
        rows.append({"clip_id": d.name, "path": d.name, "label": label, "group": f"s{i // 4}"})
    return pd.DataFrame(rows)


def _registry(tmp):
    with open(tmp / "runs" / "registry.csv", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def run(tmp_path_factory, tool):
    tmp = tmp_path_factory.mktemp("e2e")
    _make_clips(tmp / "raw").to_csv(tmp / "index.csv", index=False)
    cfg = {
        "_base_": str(REPO_CONFIGS / "pilot.yaml"),
        "data": {"num_frames": 4, "image_size": 32, "face_crop": False},
        "dataset_overrides": {"ravdess": {"data": {"classes": ["happy", "sad"]}}},
        "model": {
            "backbone": {
                "name": "vit_tiny_patch16_224",
                "pretrained": False,
                "grad_checkpointing": False,
                "timm_kwargs": {"img_size": 32},
            },
            "d_model": 32,
            "temporal": {"heads": 4},
        },
        "optim": {"lr": 1.0e-3},
        "schedule": {"warmup_epochs": 1},
        "train": {"epochs": 2, "batch_size": 4, "precision": "fp32", "num_workers": 0},
    }
    (tmp / "tiny.yaml").write_text(yaml.safe_dump(cfg))
    tool("prepare_dataset").main(
        [
            "--config", str(tmp / "tiny.yaml"),
            "--dataset", "ravdess",
            "--index", str(tmp / "index.csv"),
            "--source-root", str(tmp / "raw"),
            "--cache-root", str(tmp / "cache"),
            "--workers", "1",
        ]
    )  # fmt: skip
    tool("make_splits").main(
        [
            "--dataset", "ravdess",
            "--cache", str(tmp / "cache" / "ravdess" / "T4_32"),
            "--protocol", "group_kfold",
            "--k", "3",
            "--val-frac", "0.25",
            "--out", str(tmp / "splits.json"),
        ]
    )  # fmt: skip
    run_dir = tool("train").main(
        [
            "--config", str(tmp / "tiny.yaml"),
            "--dataset", "ravdess",
            "--fold", "1",
            "--seed", "0",
            "--stage", "e2e",
            "--cache-root", str(tmp / "cache"),
            "--splits", str(tmp / "splits.json"),
            "--runs-root", str(tmp / "runs"),
            "--device", "cpu",
        ]
    )  # fmt: skip
    return tmp, run_dir


def test_run_directory_layout(run):
    tmp, run_dir = run
    assert run_dir.parent == tmp / "runs" / "ravdess"
    assert run_dir.name.endswith("_e2e_tiny_fold1-seed0")
    files = ["config.yaml", "run.json", "README.md", "history.csv", "log.txt"]
    for f in [*files, "best_uar.pt", "best_war.pt"]:
        assert (run_dir / f).exists(), f
    assert (run_dir / "best_uar.pt").stat().st_size < 5e6  # C18: trainable weights only


def test_training_learns(run):
    _, run_dir = run
    h = pd.read_csv(run_dir / "history.csv")
    assert h.train_loss.iloc[1] < h.train_loss.iloc[0]
    meta = json.loads((run_dir / "run.json").read_text())
    assert meta["temporal_scan"] == ["torch"] and meta["imbalance"]["class_weights"] == [1.0, 1.0]


def test_label_shuffle_control_permutes_train_labels_only(run, make_cfg):
    from aumambafer.data.base import make_loaders
    from aumambafer.data.cache import ClipCache
    from aumambafer.data.splits import get_fold, load_splits
    from aumambafer.engine.losses import plan_imbalance

    tmp, _ = run
    cache = ClipCache(tmp / "cache" / "ravdess" / "T4_32")
    fold = get_fold(load_splits(tmp / "splits.json"), "1")
    cfg = make_cfg(dataset="dfew")
    cfg["data"].update(num_frames=4, image_size=32, face_crop=False, classes=["happy", "sad"])
    cfg["train"].update(num_workers=0, batch_size=4)
    plan = plan_imbalance([1, 1], ["happy", "sad"], cfg["imbalance"])
    true_tr, true_va = (loader.dataset.labels for loader in make_loaders(cfg, cache, fold, plan, 0))
    cfg["data"]["shuffle_train_labels"] = 0
    tr, va = (loader.dataset.labels for loader in make_loaders(cfg, cache, fold, plan, 0))
    assert sorted(tr) == sorted(true_tr) and (tr != true_tr).any()
    assert (va == true_va).all()


def test_registry_row_and_readme(run):
    tmp, run_dir = run
    rows = _registry(tmp)
    assert len(rows) == 1
    row = rows[0]
    assert row["run_id"] == run_dir.name and row["status"] == "trained"
    assert row["dataset"] == "ravdess" and row["fold"] == "1" and row["test_uar"] == ""
    assert len(row["config_sha256"]) == 64 and len(row["split_sha256"]) == 64
    readme = (run_dir / "README.md").read_text()
    assert "Final test: not run" in readme and run_dir.name in readme


def test_final_test_once_then_registry_updated(run, tool):
    tmp, run_dir = run
    test = tool("test")
    args = ["--run-dir", str(run_dir), "--cache-root", str(tmp / "cache"), "--device", "cpu"]
    metrics = test.main(args)
    assert 0 <= metrics["uar"]["uar"] <= 1
    with pytest.raises(RuntimeError, match="once"):
        test.main(args)
    rows = _registry(tmp)
    assert len(rows) == 1 and rows[0]["status"] == "tested"
    row = rows[0]
    assert float(row["test_uar"]) == pytest.approx(metrics["uar"]["uar"])  # best-UAR checkpoint
    assert float(row["test_war"]) == pytest.approx(metrics["war"]["war"])  # best-WAR checkpoint
    assert float(row["test_war_at_best_uar"]) == pytest.approx(metrics["uar"]["war"])
    assert "Final test: done" in (run_dir / "README.md").read_text()
    record = json.loads((run_dir / "final_test.json").read_text())
    assert record["checkpoints"]["war"]["metrics"] == metrics["war"]


def test_inference_from_the_run_directory(run):
    _, run_dir = run
    predictor = Predictor(run_dir, device="cpu", face_crop=False)
    frames = np.full((10, 48, 48, 3), 200, np.uint8)
    probs = predictor.predict_frames(frames)
    assert probs.shape == (2,) and probs.sum().item() == pytest.approx(1, abs=1e-5)
    assert torch.equal(probs, predictor.predict_frames(frames))  # deterministic reload
    assert sliding_windows(10, window=4, stride=3) == [(0, 4), (3, 7), (6, 10)]
    timeline = predict_timeline(predictor, frames, window=4, stride=3)
    assert timeline.shape == (3, 2)


def test_release_export(run, tmp_path):
    _, run_dir = run
    out = export_release(run_dir, tmp_path / "release")
    state = load_file(out / "model.safetensors")
    assert "anchor_head.residual" in state
    assert json.loads((out / "classes.json").read_text())["classes"] == ["happy", "sad"]


def test_run_stores_effective_config_with_sources(run):
    _, run_dir = run
    eff = json.loads((run_dir / "config_effective.json").read_text())
    assert eff["values"]["train"]["epochs"] == 2
    assert eff["sources"]["train.epochs"] == "tiny.yaml"
    assert eff["sources"]["schedule.warmup_epochs"] == "tiny.yaml"
    assert eff["sources"]["model.dropout.temporal"] == "pilot.yaml"
    assert eff["config_sha256"] == json.loads((run_dir / "run.json").read_text())["config_sha256"]
    assert set(eff["file_sha256"]) >= {"train.py"}


def test_train_refuses_a_config_with_a_required_key_set_to_none(run, tool):
    tmp, _ = run
    cfg = yaml.safe_load((tmp / "tiny.yaml").read_text())
    cfg["schedule"]["warmup_epochs"] = None
    (tmp / "bad.yaml").write_text(yaml.safe_dump(cfg))
    before = {p.name for p in (tmp / "runs" / "ravdess").iterdir()}
    with pytest.raises(ValueError, match="schedule.warmup_epochs"):
        tool("train").main(
            [
                "--config", str(tmp / "bad.yaml"),
                "--dataset", "ravdess",
                "--fold", "1",
                "--seed", "0",
                "--stage", "e2e",
                "--cache-root", str(tmp / "cache"),
                "--splits", str(tmp / "splits.json"),
                "--runs-root", str(tmp / "runs"),
                "--device", "cpu",
            ]
        )  # fmt: skip
    assert {p.name for p in (tmp / "runs" / "ravdess").iterdir()} == before  # no run dir created


def test_train_refuses_phase1_stage_without_the_locked_selection(run, tool):
    tmp, _ = run
    before = {p.name for p in (tmp / "runs" / "ravdess").iterdir()}
    with pytest.raises(ValueError, match="select_window"):
        tool("train").main(
            [
                "--config", str(tmp / "tiny.yaml"),
                "--dataset", "ravdess",
                "--fold", "1",
                "--seed", "0",
                "--stage", "phase1",
                "--cache-root", str(tmp / "cache"),
                "--splits", str(tmp / "splits.json"),
                "--runs-root", str(tmp / "runs"),
                "--device", "cpu",
            ]
        )  # fmt: skip
    assert {p.name for p in (tmp / "runs" / "ravdess").iterdir()} == before


def test_run_json_and_registry_record_the_split_hash(run):
    import hashlib

    tmp, run_dir = run
    meta = json.loads((run_dir / "run.json").read_text())
    want = hashlib.sha256((tmp / "splits.json").read_bytes()).hexdigest()
    assert meta["split_sha256"] == want
    assert _registry(tmp)[0]["split_sha256"] == want


# ---- smoke-only limits ---------------------------------------------------------------------------


def test_limits_cap_the_loaders_deterministically(run, make_cfg):
    from aumambafer.data.base import make_loaders
    from aumambafer.data.cache import ClipCache
    from aumambafer.data.splits import get_fold, load_splits
    from aumambafer.engine.losses import plan_imbalance

    tmp, _ = run
    cache = ClipCache(tmp / "cache" / "ravdess" / "T4_32")
    fold = get_fold(load_splits(tmp / "splits.json"), "1")
    cfg = make_cfg(dataset="dfew")
    cfg["data"].update(num_frames=4, image_size=32, face_crop=False, classes=["happy", "sad"])
    cfg["train"].update(num_workers=0, batch_size=4)
    plan = plan_imbalance([1, 1], ["happy", "sad"], cfg["imbalance"])
    full_tr, full_va = (loader.dataset for loader in make_loaders(cfg, cache, fold, plan, 0))
    cfg["data"].update(limit_train=8, limit_val=4)
    a_tr, a_va = (loader.dataset for loader in make_loaders(cfg, cache, fold, plan, 0))
    b_tr, b_va = (loader.dataset for loader in make_loaders(cfg, cache, fold, plan, 0))
    assert (len(a_tr), len(a_va)) == (8, 4) and len(full_tr) > 8
    assert (a_tr.rows == b_tr.rows).all() and (a_va.rows == b_va.rows).all()
    assert set(a_tr.rows) <= set(full_tr.rows) and set(a_va.rows) <= set(full_va.rows)


def test_train_refuses_limits_outside_a_smoke_stage(run, tool):
    tmp, _ = run
    before = {p.name for p in (tmp / "runs" / "ravdess").iterdir()}
    with pytest.raises(ValueError, match="limit"):
        tool("train").main(
            [
                "--config", str(tmp / "tiny.yaml"),
                "--dataset", "ravdess",
                "--fold", "1",
                "--seed", "0",
                "--stage", "dev",
                "--cache-root", str(tmp / "cache"),
                "--splits", str(tmp / "splits.json"),
                "--runs-root", str(tmp / "runs"),
                "--device", "cpu",
                "--set", "data.limit_train=8",
            ]
        )  # fmt: skip
    assert {p.name for p in (tmp / "runs" / "ravdess").iterdir()} == before
