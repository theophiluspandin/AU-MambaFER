"""Telemetry wired into the trainer, and the per-term gradient probe (C2 plan section 3)."""

import json

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from aumambafer.engine.losses import build_loss
from aumambafer.engine.telemetry import probe_term_gradients
from aumambafer.engine.trainer import Trainer
from aumambafer.models import build_model


def _loader(n=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    video = torch.randn(n, 4, 3, 32, 32, generator=g)
    return DataLoader(TensorDataset(video, torch.arange(n) % 7), batch_size=4, drop_last=True)


def _cfg(make_cfg, telemetry):
    cfg = make_cfg(model={"backbone": {"grad_checkpointing": False}})
    cfg["train"].update(epochs=4, precision="fp32")
    if telemetry is not None:
        cfg["telemetry"] = telemetry
    return cfg


def _trainer(make_cfg, tmp_path, telemetry):
    cfg = _cfg(make_cfg, telemetry)
    model = build_model(cfg)
    loss = build_loss(cfg, class_counts=torch.full((7,), 10))
    return Trainer(model, loss, cfg, tmp_path, _loader(), _loader(seed=1), device="cpu")


def test_no_telemetry_key_changes_nothing(make_cfg, tmp_path):
    t = _trainer(make_cfg, tmp_path, None)
    t.fit()
    assert not (tmp_path / "telemetry.jsonl").exists()


def test_telemetry_rows_and_epoch_columns(make_cfg, tmp_path):
    t = _trainer(make_cfg, tmp_path, {"every": 1, "probe_every": 0})
    t.fit()
    rows = [json.loads(x) for x in (tmp_path / "telemetry.jsonl").read_text().splitlines()]
    assert len(rows) == 4 * 2  # 4 epochs x 2 steps, every step
    assert rows[0]["step"] == 1 and rows[-1]["step"] == 8
    assert rows[-1]["ema_updates"] == 8 and rows[-1]["skipped_steps"] == 0
    g = rows[-1]["groups"]
    for name in ("lora", "feat_proj", "ssm.A", "classifier", "anchor.residual"):
        assert name in g and g[name]["grad_rms"] >= 0 and "update_ratio" in g[name]
    hist = pd.read_csv(tmp_path / "history.csv")
    assert {"disp_lora", "disp_ssm.A", "not_training", "pe_lora", "pe_ssm.A"} <= set(hist.columns)
    assert {"gradrms_lora", "gradrms_ssm.A"} <= set(hist.columns)
    assert (hist["disp_lora"] > 0).all()


def test_probe_gives_per_term_group_rms_and_k1_diversity_is_zero(make_cfg):
    cfg = _cfg(make_cfg, None)
    cfg["model"]["anchor_head"]["num_prototypes"] = 1
    model = build_model(cfg)
    loss = build_loss(cfg, class_counts=torch.full((7,), 10))
    video, labels = next(iter(_loader()))
    share = probe_term_gradients(model, loss, video, labels, device="cpu")
    assert {"cls", "align", "geo", "au", "div"} <= set(share)
    assert share["div"]["anchor.residual"] == 0.0
    assert share["cls"]["feat_proj"] > 0
    # the probe leaves the model's gradients untouched
    assert all(p.grad is None for p in model.parameters())


def test_resume_restores_step_counters_and_displacement_baseline(make_cfg, tmp_path):
    a = _trainer(make_cfg, tmp_path, {"every": 1, "probe_every": 0})
    a._train_epoch()
    a.global_step, a.tele.skipped_steps, a.tele.ema_updates = 7, 2, 5
    a._save_resume(1, [], {}, None)
    b = _trainer(make_cfg, tmp_path, {"every": 1, "probe_every": 0})
    b._load_resume()
    assert (b.global_step, b.tele.skipped_steps, b.tele.ema_updates) == (7, 2, 5)
    for k, v in a.tele.init.items():
        torch.testing.assert_close(b.tele.init[k], v)
    assert b.tele.displacement()["lora"] > 0  # measured against the original init, not the resume
