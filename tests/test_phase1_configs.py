"""Phase 1 matrix (c2_plan section 6, Phase 0.5 verdict 2026-11-04): 12 configurations on fold 1
seed 42 plus the four key contrasts at seeds 43 and 44, each differing from C0 by one toggle."""

import pytest
import torch

from aumambafer.engine.losses import build_loss
from aumambafer.models import build_model
from aumambafer.utils.config import load_config
from aumambafer.utils.effective_config import require_explicit

NAMES = [
    "C0",
    "T1",
    "T2",
    "T3",
    "A1",
    "A2",
    "A3",
    "A4",
    "C0_m1",
    "C0_m10",
    "T1_m1",
    "T1_m10",
    "C0_sym",
]


def _written(tool, tmp_path):
    mod = tool("make_phase1")
    return mod, mod.write_configs(tmp_path)


def test_twelve_configs_and_key_contrasts(tool, tmp_path):
    mod, paths = _written(tool, tmp_path)
    assert [p.stem for p in paths] == NAMES
    assert mod.KEY_CONTRASTS == ("C0", "T1", "T2", "A2")
    assert mod.SEEDS_KEY == (43, 44) and mod.SEED_MAIN == 42
    assert len(mod.queue()) == 12 + 4 * 2 + 3
    assert "C0_sym" not in mod.KEY_CONTRASTS


def test_queue_order_gate_first_and_symmetric_comparators_last(tool):
    q = tool("make_phase1").queue()
    assert q[0] == ("C0", 42)  # the gate run
    assert q[-3:] == [("C0_sym", 42), ("C0_sym", 43), ("C0_sym", 44)]
    assert len(set(q)) == len(q) and sum(1 for n, _ in q if n == "C0_sym") == 3


def test_c0_is_asymmetric_and_differs_from_the_symmetric_comparator_by_one_value():
    from pathlib import Path

    from aumambafer.utils.effective_config import diff_fingerprints, resolve_with_sources

    root = Path(__file__).resolve().parents[1] / "configs" / "phase1"
    c0, src = resolve_with_sources(root / "C0.yaml", "dfew", {})
    sym, _ = resolve_with_sources(root / "C0_sym.yaml", "dfew", {})
    assert c0["model"]["temporal"]["mode"] == "asymmetric"
    assert src["model.temporal.mode"] == "phase1_base.yaml"  # explicit, not inherited by accident
    assert diff_fingerprints(c0, sym) == {"model.temporal.mode": ("asymmetric", "symmetric")}
    for p in root.glob("*.yaml"):
        cfg, _ = resolve_with_sources(p, "dfew", {})
        want = "symmetric" if p.stem == "C0_sym" else "asymmetric"
        assert cfg["model"]["temporal"]["mode"] == want, p.stem


def test_each_config_differs_from_c0_in_its_toggle_only(tool, tmp_path):
    import yaml

    mod, paths = _written(tool, tmp_path)
    cfgs = {p.stem: yaml.safe_load(p.read_text()) for p in paths}
    assert cfgs["C0"]["optim"]["temporal_lr"] == pytest.approx(5e-5)  # 0.5x LoRA, the v2 recipe
    assert cfgs["T1"]["model"]["temporal"] == {"mamba_layers": 0}
    assert cfgs["T2"]["model"]["temporal"] == {"scan": "none"}
    assert cfgs["T3"]["model"]["temporal"] == {"scan": "simple_v1"}
    assert cfgs["A1"]["model"]["anchor_head"] == {"enabled": False}
    assert cfgs["A2"]["model"]["anchor_head"] == {"au_prior": False}
    assert cfgs["A3"]["loss"]["lambda"] == {"geo": 0.0, "au": 0.0}
    assert cfgs["A4"]["model"]["anchor_head"] == {"au_init": "random"}
    assert cfgs["C0_sym"]["model"]["temporal"] == {"mode": "symmetric"}
    assert cfgs["C0_sym"]["optim"] == cfgs["C0"]["optim"]
    assert [cfgs[f"{b}_m{m}"]["optim"]["temporal_lr"] for b in ("C0", "T1") for m in (1, 10)] == [
        pytest.approx(x) for x in (1e-4, 1e-3, 1e-4, 1e-3)
    ]
    assert all(c["_base_"] == "phase1_base.yaml" for c in cfgs.values())
    assert all(c["telemetry"] == {"every": 50, "probe_every": 500} for c in cfgs.values())


def test_every_config_resolves_under_the_phase1_rules(tool):
    from pathlib import Path

    mod = tool("make_phase1")
    paths = mod.write_configs(Path(__file__).resolve().parents[1] / "configs" / "phase1")
    for p in paths:
        cfg = load_config(p, "dfew")
        require_explicit(cfg)
        assert cfg["train"]["select_window"] == 3 and cfg["train"]["checkpoints"] == ["uar"]
        assert cfg["train"]["epochs"] == 30  # final.yaml dfew override; early stopping ends runs


def test_a3_zero_weights_and_a4_random_init_build_and_run(make_cfg):
    cfg = make_cfg(
        model={"anchor_head": {"au_init": "random"}, "backbone": {"grad_checkpointing": False}},
    )
    cfg["loss"]["lambda"].update({"geo": 0.0, "au": 0.0})
    model = build_model(cfg)
    loss = build_loss(cfg, class_counts=torch.full((7,), 10))
    out = model(torch.randn(2, 4, 3, 32, 32), torch.tensor([0, 3]))
    res = loss(out, torch.tensor([0, 3]))
    assert loss.weights["geo"] == 0.0 and loss.weights["au"] == 0.0
    assert torch.isfinite(res.total)
