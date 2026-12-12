"""Full model (thesis §3.1-3.11). C6 golden state_dict, D2 layer order, D6 ablation switches."""

import json
import os
from pathlib import Path

import pytest
import torch
from torch import nn

from aumambafer.models import build_model
from aumambafer.models.backbone_lora import LoRALinear, apply_lora

GOLDEN = Path(__file__).parent / "golden"


def _video(B=2, T=4, size=32):
    return torch.randn(B, T, 3, size, size)


@pytest.mark.parametrize("mode", ["symmetric", "asymmetric"])
def test_forward_sums_both_heads_eq_3_1(make_cfg, mode):
    model = build_model(make_cfg(model={"temporal": {"mode": mode}})).eval()
    out = model(_video())
    assert out.logits.shape == (2, 7)
    torch.testing.assert_close(out.logits, out.logits_linear.float() + out.logits_anchor)
    assert out.anchor_seq.shape == (2, 4, 32)
    assert (out.gate is None) == (mode == "symmetric")


def test_layer_order_matches_thesis_d2(make_cfg):
    cfg = make_cfg()
    model = build_model(cfg)
    p = cfg["model"]["dropout"]
    assert [type(m) for m in model.proj] == [nn.Linear, nn.BatchNorm1d, nn.GELU, nn.Dropout]
    assert model.proj[-1].p == p["proj"]  # Eq. 3.11
    head = model.linear_head  # Eq. 3.48
    assert [type(m) for m in head] == [
        nn.Dropout,
        nn.Linear,
        nn.BatchNorm1d,
        nn.GELU,
        nn.Dropout,
        nn.Linear,
    ]
    assert (head[0].p, head[4].p) == (p["head_in"], p["head_hidden"])
    assert (head[1].out_features, head[5].out_features) == (16, 7)
    temporal = model.temporal  # Eqs. 3.12, 3.19-3.22
    assert len(temporal.blocks) == 3
    assert all(b.dropout.p == p["temporal"] for b in temporal.blocks)
    assert [type(m) for m in temporal.gate] == [nn.Linear, nn.LayerNorm, nn.Sigmoid]
    assert len(temporal.anchor_encoder.layers) == 2
    assert temporal.anchor_encoder.layers[0].norm_first


def test_backbone_frozen_with_lora_on_all_targets(make_cfg):
    model = build_model(make_cfg())
    lora = [m for m in model.backbone.modules() if isinstance(m, LoRALinear)]
    assert len(lora) == 12 * 4  # ViT-Tiny: 12 blocks x {qkv, proj, fc1, fc2}
    for name, prm in model.backbone.named_parameters():
        assert prm.requires_grad == ("lora_" in name), name


def test_lora_targets_match_whole_module_names():
    net = nn.ModuleDict(
        {"attn": nn.ModuleDict({"proj": nn.Linear(2, 2)}), "xproj": nn.Linear(2, 2)}
    )
    assert apply_lora(net, ["proj"], r=1, alpha=1) == 1
    assert isinstance(net["attn"]["proj"], LoRALinear) and isinstance(net["xproj"], nn.Linear)


def test_grad_checkpointing_keeps_lora_gradients(make_cfg):
    """timm's own checkpointing is re-entrant: with a frozen patch embedding no input needs a
    gradient and the LoRA weights inside the blocks would silently get none."""
    grads = []
    for ckpt in (False, True):
        torch.manual_seed(0)
        model = build_model(make_cfg(model={"backbone": {"grad_checkpointing": ckpt}})).train()
        torch.manual_seed(1)
        model(_video()).logits.sum().backward()
        grads.append(model.backbone.net.blocks[0].attn.qkv.lora_B.grad)
    assert grads[1] is not None and grads[1].abs().sum() > 0
    torch.testing.assert_close(grads[0], grads[1])


def test_partial_grad_checkpointing_gives_the_same_gradients(make_cfg):
    from aumambafer.models.backbone_lora import num_checkpointed

    grads = []
    for ckpt in (False, 1):
        torch.manual_seed(0)
        model = build_model(make_cfg(model={"backbone": {"grad_checkpointing": ckpt}})).train()
        torch.manual_seed(1)
        model(_video()).logits.sum().backward()
        grads.append([model.backbone.net.blocks[i].attn.qkv.lora_B.grad for i in (0, -1)])
    assert model.backbone.net.blocks.num_checkpointed == 1
    for a, b in zip(*grads, strict=True):
        torch.testing.assert_close(a, b)
    assert (num_checkpointed(True, 24), num_checkpointed(False, 24), num_checkpointed(8, 24)) == (
        24,
        0,
        8,
    )
    with pytest.raises(ValueError, match="24 blocks"):
        num_checkpointed(25, 24)


def test_d6b_no_anchor_head_switch(make_cfg):
    model = build_model(make_cfg(model={"anchor_head": {"enabled": False}})).eval()
    assert model.anchor_head is None
    out = model(_video())
    assert out.logits_anchor is None and out.prototypes is None
    torch.testing.assert_close(out.logits, out.logits_linear.float())


def test_d6a_no_au_prior_switch(make_cfg):
    model = build_model(make_cfg(model={"anchor_head": {"au_prior": False}})).train()
    out = model(_video(), labels=torch.tensor([1, 4]))
    assert out.au_weights is None and out.jaccard is None and out.au_matrix is None
    assert not hasattr(model.anchor_head, "au_basis")


def test_a1_no_mamba_switch(make_cfg):
    """A1 (PLANS/05 §4): no Mamba block; the anchor stream, both heads and all losses stay."""
    model = build_model(make_cfg(model={"temporal": {"mamba_layers": 0}})).train()
    assert len(model.temporal.blocks) == 0
    assert not any(hasattr(m, "scan_path") for m in model.modules())
    out = model(_video(), labels=torch.tensor([1, 4]))
    assert out.logits_anchor is not None and out.au_weights is not None


def test_k_follows_dataset_override(make_cfg):
    assert build_model(make_cfg(dataset="meld")).anchor_head.residual.shape[1] == 1
    assert build_model(make_cfg(dataset="cremad")).anchor_head.residual.shape[1] == 3


def _signature(model):
    return {
        "state_dict": {k: list(v.shape) for k, v in model.state_dict().items()},
        "trainable": sorted(n for n, p in model.named_parameters() if p.requires_grad),
    }


@pytest.mark.parametrize("config", ["base", "pilot"])
def test_c6_golden_state_dict(make_cfg, config):
    """C6: one model definition. Any change to layers, names or shapes of the paper model
    (ViT-L/14, DFEW, 7 classes) must be deliberate: regenerate with UPDATE_GOLDEN=1."""
    cfg = make_cfg(f"{config}.yaml", tiny=False, model={"backbone": {"pretrained": False}})
    sig = _signature(build_model(cfg))
    path = GOLDEN / f"{config}_dfew.json"
    if os.environ.get("UPDATE_GOLDEN"):
        path.write_text(json.dumps(sig, indent=1, sort_keys=True) + "\n")
    golden = json.loads(path.read_text())
    assert sig["trainable"] == golden["trainable"]
    assert sig["state_dict"] == golden["state_dict"]
    assert "anchor_head.residual" in sig["trainable"]  # C2
