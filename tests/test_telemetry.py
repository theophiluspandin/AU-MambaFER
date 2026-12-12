"""Gradient and movement telemetry (C2 plan section 3): per-group RMS gradient, update/weight
ratio, displacement from initialisation, NOT_TRAINING flags."""

import pytest
import torch
from torch import nn

from aumambafer.engine.telemetry import (
    EFFICIENCY_RATIO_MIN,
    GRAD_RATIO_MIN,
    Telemetry,
    group_of,
    group_stats,
    not_training_flags,
)
from aumambafer.models import build_model


@pytest.mark.parametrize(
    ("name", "group"),
    [
        ("backbone.blocks.0.attn.qkv.lora_A", "lora"),
        ("proj.0.weight", "feat_proj"),
        ("temporal.blocks.1.mixer.A_log", "ssm.A"),
        ("temporal.blocks.1.mixer.x_proj.weight", "ssm.BC_dt"),
        ("temporal.blocks.1.mixer.dt_proj.bias", "ssm.dt"),
        ("temporal.blocks.0.mixer.in_proj.weight", "ssm.in"),
        ("temporal.blocks.0.mixer.out_proj.weight", "ssm.out"),
        ("temporal.blocks.0.mixer.conv1d.weight", "ssm.conv"),
        ("temporal.blocks.0.norm.weight", "temporal.norm"),
        ("temporal.visual_norm.bias", "temporal.norm"),
        ("temporal.anchor_encoder.layers.0.linear1.weight", "temporal.fusion"),
        ("anchor_head.residual", "anchor.residual"),
        ("anchor_head.log_tau", "anchor.tau"),
        ("linear_head.1.weight", "classifier"),
    ],
)
def test_group_of(name, group):
    assert group_of(name) == group


def test_every_trainable_param_of_the_model_has_a_known_group(make_cfg):
    model = build_model(make_cfg())
    for n, p in model.named_parameters():
        if p.requires_grad:
            assert group_of(n) != "unassigned", n


def _toy():
    m = nn.ModuleDict({"proj": nn.Linear(4, 4), "linear_head": nn.Linear(4, 2)})
    return m


def test_group_stats_rms_and_update_ratio():
    m = _toy()
    for p in m.parameters():
        p.grad = torch.full_like(p, 2.0)
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.1)
    s = group_stats(m, before)
    n_proj = 4 * 4 + 4
    assert s["feat_proj"]["grad_rms"] == pytest.approx(2.0)
    assert s["feat_proj"]["n_params"] == n_proj
    expected = (0.1 * n_proj**0.5) / torch.cat(
        [before["proj.weight"].flatten(), before["proj.bias"].flatten()]
    ).norm()
    assert s["feat_proj"]["update_ratio"] == pytest.approx(float(expected), rel=1e-5)


def test_rms_is_per_parameter_so_group_size_does_not_change_it():
    a, b = nn.Linear(4, 4), nn.Linear(40, 40)
    for lin in (a, b):
        lin.weight.grad = torch.full_like(lin.weight, 3.0)
        lin.bias.grad = torch.full_like(lin.bias, 3.0)
    ma, mb = nn.ModuleDict({"proj": a}), nn.ModuleDict({"proj": b})
    assert group_stats(ma)["feat_proj"]["grad_rms"] == pytest.approx(3.0)
    assert group_stats(mb)["feat_proj"]["grad_rms"] == pytest.approx(3.0)


def test_missing_grad_counts_as_zero_and_is_reported():
    m = _toy()
    s = group_stats(m)
    assert s["classifier"]["grad_rms"] == 0.0
    assert s["classifier"]["n_without_grad"] == 2


def test_displacement_is_relative_to_init_per_group():
    m = _toy()
    t = Telemetry(m, every=50)
    with torch.no_grad():
        m["proj"].weight.mul_(1.5)
    d = t.displacement()
    assert d["feat_proj"] > 0.1
    assert d["classifier"] == 0.0


def test_every_n_steps_only():
    m = _toy()
    t = Telemetry(m, every=3)
    due = [t.due(s) for s in range(1, 8)]
    assert due == [False, False, True, False, False, True, False]


def test_path_efficiency_straight_vs_random_walk():
    m = nn.ModuleDict({"proj": nn.Linear(4, 4), "linear_head": nn.Linear(4, 2)})
    t = Telemetry(m, every=1)
    torch.manual_seed(0)
    for step in range(1, 41):
        with torch.no_grad():
            m["proj"].weight.add_(0.05)  # straight line
            m["linear_head"].weight.add_(0.05 * torch.randn_like(m["linear_head"].weight))
        t.record(step=step, epoch=1, scale=None)
    pe = t.path_efficiency()
    assert pe["feat_proj"] > 0.95
    assert pe["classifier"] < 0.4
    assert pe["feat_proj"] > 2.5 * pe["classifier"]


def test_path_efficiency_is_none_without_movement():
    m = _toy()
    t = Telemetry(m, every=1)
    t.record(step=1, epoch=1, scale=None)
    assert t.path_efficiency()["feat_proj"] is None


def test_not_training_flags_use_the_locked_ratios_to_lora():
    assert (GRAD_RATIO_MIN, EFFICIENCY_RATIO_MIN) == (0.1, 0.5)
    rms = {"lora": 1.0, "ssm.A": 0.05, "ssm.in": 0.5}
    eff = {"lora": 0.8, "ssm.A": 0.9, "ssm.in": 0.3}
    flags = not_training_flags(rms, eff, epoch=4)
    assert flags == {
        "ssm.A": "NOT_TRAINING",
        "ssm.in": "NOT_TRAINING",
    }  # grad 0.05<0.1; eff 0.3<0.4
    assert not_training_flags(rms, eff, epoch=3) == {}  # judged after epoch 3 only
    ok = not_training_flags({"lora": 1.0, "ssm.A": 0.2}, {"lora": 0.8, "ssm.A": 0.5}, epoch=4)
    assert ok == {}
    assert "lora" not in not_training_flags({"lora": 1.0}, {"lora": None}, epoch=4)


def test_event_counters_and_jsonl(tmp_path):
    m = _toy()
    t = Telemetry(m, every=1, path=tmp_path / "telemetry.jsonl")
    t.count_skip()
    t.count_ema_update()
    t.count_ema_update()
    t.record(step=1, epoch=1, scale=None)
    rec = [
        __import__("json").loads(x)
        for x in (tmp_path / "telemetry.jsonl").read_text().split("\n")
        if x
    ]
    assert rec[0]["skipped_steps"] == 1 and rec[0]["ema_updates"] == 2
    assert "groups" in rec[0] and rec[0]["step"] == 1


def test_state_roundtrip_moves_tensors_to_the_parameter_device():
    """resume.pt is read on CPU; the restored baseline must live where the parameters live
    (a CUDA run crashed with cuda:0 vs cpu in displacement)."""
    cpu_model = nn.Linear(3, 2)
    t = Telemetry(cpu_model, every=1)
    state = t.state_dict()
    assert all(v.device.type == "cpu" for v in state["init"].values())
    meta_model = nn.Linear(3, 2, device="meta")  # stands in for a CUDA model on a CPU-only box
    t2 = Telemetry(meta_model, every=1)
    t2.load_state_dict(state)
    assert all(v.device.type == "meta" for v in t2.init.values())
    assert all(v.device.type == "meta" for v in t2.last.values())


def test_state_roundtrip_restores_path_and_last():
    m = nn.Linear(3, 2)
    t = Telemetry(m, every=1)
    with torch.no_grad():
        m.weight.add_(1.0)
    t.snapshot()
    t.record(1, 1, None)
    state = t.state_dict()
    t2 = Telemetry(nn.Linear(3, 2), every=1)
    t2.load_state_dict(state)
    assert t2._path == pytest.approx(t._path)
    for k, v in t.last.items():
        torch.testing.assert_close(t2.last[k], v)
