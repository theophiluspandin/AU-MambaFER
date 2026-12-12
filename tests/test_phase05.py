"""Phase 0.5 gradient-reach tests: gradient share at init (40-batch average), pass criteria locked
before results, the multiplier selection rule and the G1-G8 configs (C2 plan section 4)."""

from pathlib import Path

import pytest
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

from aumambafer.engine.losses import build_loss
from aumambafer.engine.reach import (
    EFFICIENCY_RATIO_MIN,
    GRAD_RATIO_MIN,
    PhaseStop,
    evaluate_criteria,
    gradient_reach,
    select_variant,
)
from aumambafer.engine.telemetry import group_of
from aumambafer.models import build_model


def test_group_of_knows_the_simple_v1_tensors():
    assert group_of("temporal.blocks.0.mixer.A") == "ssm.A"
    assert group_of("temporal.blocks.0.mixer.B") == "ssm.BC_dt"
    assert group_of("temporal.blocks.0.mixer.C") == "ssm.BC_dt"
    assert group_of("temporal.blocks.0.mixer.D") == "ssm.D"
    assert group_of("temporal.blocks.0.mixer.in_proj.weight") == "ssm.in"


def _batches(n=4):
    g = torch.Generator().manual_seed(0)
    video = torch.randn(n * 2, 4, 3, 32, 32, generator=g)
    return DataLoader(TensorDataset(video, torch.arange(n * 2) % 7), batch_size=2)


@pytest.mark.parametrize("scan", ["torch", "simple_v1"])
def test_gradient_reach_averages_batches_and_reports_shares(make_cfg, scan):
    cfg = make_cfg(model={"temporal": {"scan": scan}, "backbone": {"grad_checkpointing": False}})
    model = build_model(cfg)
    loss = build_loss(cfg, class_counts=torch.full((7,), 10))
    r = gradient_reach(model, loss, _batches(), n_batches=3, device="cpu")
    assert r["n_batches"] == 3
    assert r["grad_rms"]["feat_proj"] > 0
    assert r["share_vs_feat_proj"]["feat_proj"] == pytest.approx(1.0)
    assert r["share_vs_feat_proj"]["lora"] > 0
    assert "ssm.A" in r["grad_rms"]
    assert all(p.grad is None for p in model.parameters())  # nothing accumulated in .grad


def test_criteria_are_the_locked_values():
    assert GRAD_RATIO_MIN == 0.1 and EFFICIENCY_RATIO_MIN == 0.5


def test_evaluate_criteria_pass_and_each_failure():
    ok = dict(
        grad_rms={"lora": 1.0, "ssm.A": 0.2, "ssm.in": 0.5},
        path_efficiency={"lora": 0.8, "ssm.A": 0.5, "ssm.in": 0.6},
        max_pred_share=0.4,
    )
    assert evaluate_criteria(**ok)["passed"] is True
    low_grad = {**ok, "grad_rms": {**ok["grad_rms"], "ssm.A": 0.05}}
    res = evaluate_criteria(**low_grad)
    assert res["passed"] is False and "gradient" in res["reasons"][0]
    walk = {**ok, "path_efficiency": {**ok["path_efficiency"], "ssm.A": 0.1}}
    assert evaluate_criteria(**walk)["passed"] is False
    assert evaluate_criteria(**{**ok, "max_pred_share": 0.95})["passed"] is False
    undefined = {**ok, "path_efficiency": {**ok["path_efficiency"], "ssm.A": None}}
    assert evaluate_criteria(**undefined)["passed"] is False  # no movement counts as not trained


def _res(i, pref, mult, passed, acc=0.0):
    return {"id": i, "pref": pref, "mult": mult, "passed": passed, "val_uar": acc}


def test_selection_prefers_the_variant_closest_to_the_original_then_smallest_multiplier():
    rs = [
        _res("P1", 0, 1.0, False, 0.9),
        _res("P2", 1, 1.0, True, 0.1),
        _res("P2m10", 1, 10.0, True, 0.9),
        _res("P4", 3, 1.0, True, 0.9),
    ]
    assert select_variant(rs)["id"] == "P2"
    rs2 = [_res("P2", 1, 1.0, False), _res("P2m05", 1, 0.5, True), _res("P2m10", 1, 10.0, True)]
    assert select_variant(rs2)["id"] == "P2m05"


def test_selection_stops_when_nothing_passes():
    with pytest.raises(PhaseStop, match="no variant"):
        select_variant([_res("P1", 0, 1.0, False), _res("P2", 1, 1.0, False)])


def test_make_phase05_writes_six_variants_at_the_lora_lr(tool, tmp_path):
    mod = tool("make_phase05")
    paths = mod.write_configs(tmp_path)
    assert [p.stem for p in paths] == [f"P{i}" for i in range(1, 7)]
    t = {p.stem: yaml.safe_load(p.read_text()) for p in paths}
    tm = {k: v["model"]["temporal"] for k, v in t.items()}
    assert tm["P1"] == {"scan": "torch", "init": "default"}  # the original S6, nothing else changed
    assert tm["P2"] == {"scan": "torch", "init": "alt"}
    assert tm["P3"] == {"scan": "torch", "init": "default", "res_gain": 10.0}
    assert tm["P4"] == {"scan": "simple_v1", "init": "default"}  # v1 as it was (dt factor 0.1)
    assert tm["P5"] == {"scan": "simple_v1", "init": "default", "dt_scale": 1.0}
    assert tm["P6"] == {"scan": "simple_v1", "init": "alt"}
    assert all(v["optim"]["temporal_lr"] == pytest.approx(1e-4) for v in t.values())
    assert all(v["dataset_overrides"]["dfew"]["train"]["epochs"] == 3 for v in t.values())
    assert all(v["telemetry"]["every"] == 50 for v in t.values())
    assert all(v["_base_"] == "../phase1/phase1_base.yaml" for v in t.values())


def test_multiplier_config_changes_only_the_temporal_lr(tool, tmp_path):
    mod = tool("make_phase05")
    base = yaml.safe_load(mod.write_configs(tmp_path)[2].read_text())  # P3
    path = mod.write_multiplier_config("P3", 0.5, tmp_path)
    c = yaml.safe_load(path.read_text())
    assert path.stem == "P3_m0.5"
    assert c["optim"]["temporal_lr"] == pytest.approx(0.5e-4)
    assert {k: v for k, v in c.items() if k != "optim"} == {
        k: v for k, v in base.items() if k != "optim"
    }
    with pytest.raises(ValueError, match="multiplier"):
        mod.write_multiplier_config("P3", 3.0, tmp_path)


def test_resolved_p_configs_have_three_epochs_and_the_phase1_selection(tool, tmp_path):
    """dataset_overrides of final.yaml (30 epochs) win over a plain train.epochs, so the G
    configs must resolve to 3 epochs for dfew and keep the locked selection settings."""
    from aumambafer.utils.config import load_config
    from aumambafer.utils.effective_config import require_explicit

    mod = tool("make_phase05")
    root = Path(__file__).resolve().parents[1] / "configs" / "phase1"
    for p in mod.write_configs(root.parent / "phase05"):
        cfg = load_config(p, "dfew")
        require_explicit(cfg)
        assert cfg["train"]["epochs"] == 3 and cfg["train"]["select_window"] == 3
        assert cfg["train"]["checkpoints"] == ["uar"]
        assert cfg["train"]["early_stop"]["criteria"] == ["uar"]
        assert cfg["optim"]["temporal_lr"] > 0
