"""AU-term scale variants (A5/A6, exploratory; C2 plan section 5), per-term weights in the log,
and a separate learning rate for the temporal block (Phase 0.5)."""

import pytest
import torch

from aumambafer.engine.losses import build_loss
from aumambafer.engine.trainer import param_groups
from aumambafer.models import build_model


def _out(make_cfg, **loss):
    cfg = make_cfg()
    cfg["loss"] = {**cfg["loss"], **loss}
    model = build_model(cfg).eval()
    labels = torch.tensor([0, 3])
    return cfg, model(torch.randn(2, 4, 3, 32, 32), labels), labels


def test_scale_multiplies_only_the_named_terms(make_cfg):
    cfg, out, y = _out(make_cfg)
    counts = [10] * len(cfg["data"]["classes"])
    base = build_loss(cfg, counts)(out, y)
    cfg2, _, _ = _out(make_cfg, scale={"geo": 4.0, "au": 2.0})
    scaled_loss = build_loss(cfg2, counts)
    assert scaled_loss.weights["geo"] == pytest.approx(4.0 * build_loss(cfg, counts).weights["geo"])
    assert scaled_loss.weights["au"] == pytest.approx(2.0 * build_loss(cfg, counts).weights["au"])
    assert scaled_loss.weights["align"] == build_loss(cfg, counts).weights["align"]
    res = scaled_loss(out, y)
    expected = base.total + 3.0 * build_loss(cfg, counts).weights["geo"] * base.terms["geo"]
    expected = expected + 1.0 * build_loss(cfg, counts).weights["au"] * base.terms["au"]
    torch.testing.assert_close(res.total, expected)
    assert set(res.terms) == set(base.terms)  # logged terms stay unscaled


def test_scale_unknown_term_raises(make_cfg):
    cfg, _, _ = _out(make_cfg, scale={"nope": 2.0})
    with pytest.raises(ValueError, match="nope"):
        build_loss(cfg, [10] * len(cfg["data"]["classes"]))


def test_loss_exposes_weights_for_the_log(make_cfg):
    cfg, _, _ = _out(make_cfg)
    w = build_loss(cfg, [10] * len(cfg["data"]["classes"])).weights
    assert {"align", "temp", "geo", "au", "apex", "div"} <= set(w)


def test_param_groups_default_unchanged_and_temporal_split(make_cfg):
    model = build_model(make_cfg())
    base = param_groups(model, 1e-4, 5e-5)
    assert [g["name"] for g in base] == ["lora", "other"]
    split = param_groups(model, 1e-4, 5e-5, temporal_lr=5e-4)
    names = [g["name"] for g in split]
    assert names == ["lora", "other", "temporal"]
    tmp = next(g for g in split if g["name"] == "temporal")
    assert tmp["lr"] == 5e-4
    ids = {id(p) for g in split for p in g["params"]}
    assert ids == {id(p) for g in base for p in g["params"]}  # same parameters, nothing lost
    temporal_params = {id(p) for n, p in model.named_parameters() if n.startswith("temporal.")}
    assert {id(p) for p in tmp["params"]} == {i for i in temporal_params if i in ids}
