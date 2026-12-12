"""configs/base.yaml (thesis Table 3-4, C13), configs/pilot.yaml (DECISIONS D3-D9, "Consequences"),
C12 (no inverted flags) and C15 (CLIP normalisation)."""

from pathlib import Path

import pytest
import timm

from aumambafer.models.backbone_lora import NORM_STATS
from aumambafer.utils.config import DATASETS, deep_merge, load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(scope="module")
def base():
    return load_config(CONFIGS / "base.yaml")


@pytest.fixture(scope="module")
def pilot():
    return load_config(CONFIGS / "pilot.yaml")


def _leaves(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from _leaves(v, f"{prefix}{k}.")
        else:
            yield f"{prefix}{k}", v


def test_c13_base_holds_the_paper_recipe(base):
    m = base["model"]
    assert m["backbone"]["name"] == "vit_large_patch14_clip_224.openai"
    assert (m["lora"]["r"], m["lora"]["alpha"]) == (16, 32)
    assert m["lora"]["targets"] == ["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"]
    assert (m["d_model"], base["data"]["num_frames"], base["data"]["image_size"]) == (512, 16, 224)
    assert (m["temporal"]["mamba_layers"], m["temporal"]["transformer_layers"]) == (3, 2)
    assert m["anchor_head"]["num_prototypes"] == 3
    assert base["loss"]["lambda"] == {
        "align": 1.5,
        "temp": 0.5,
        "geo": 0.5,
        "au": 0.3,
        "apex": 0.2,
        "div": 0.1,
    }
    assert base["optim"] == {
        "lr": 1.2e-5,
        "other_lr": None,  # D7b: one rate for all trainable parameters unless a config sets it
        "betas": [0.9, 0.999],
        "weight_decay": 0.05,
        "grad_clip": 1.0,
    }


@pytest.mark.parametrize("name", ["base.yaml", "pilot.yaml"])
def test_numbers_parse_as_numbers(name):
    """PyYAML reads `1e-6` (no dot) as a string; every numeric-looking leaf must be a number."""
    for key, value in _leaves(load_config(CONFIGS / name)):
        if isinstance(value, str):
            try:
                float(value)
            except ValueError:
                continue
            pytest.fail(f"{key} = {value!r} was parsed as a string")


def test_pilot_follows_decisions(pilot):
    d, m = pilot["data"], pilot["model"]
    assert m["temporal"]["mode"] == "asymmetric"  # D4
    assert d["normalization"] == "clip"  # D3
    # D3 face crop on; D28: DFEW keeps its provided 224x224 face clips (no re-crop)
    assert load_config(CONFIGS / "pilot.yaml", "enterface05")["data"]["face_crop"] is True
    assert load_config(CONFIGS / "pilot.yaml", "dfew")["data"]["face_crop"] is False
    assert d["augment"] == {
        "geometric": "clip",
        "photometric": "per_frame",
        "occlusion": "per_frame",
    }
    assert pilot["loss"]["lambda"]["geo"] == 0.5  # D5b base value
    assert pilot["loss"]["geo_scale"] == "inv_num_classes_sq"  # D5b: / C^2 in code
    sched = pilot["schedule"]  # D7 schedule, D7b/D20 rates (sweep round 1 winner P2)
    assert (pilot["optim"]["lr"], pilot["optim"]["other_lr"]) == (1.0e-4, 5.0e-5)
    assert (sched["warmup_epochs"], sched["min_lr"]) == (3, 1.0e-6)
    assert sched["warmup_unit"] == "step"
    assert m["dropout"] == {"proj": 0.2, "temporal": 0.4, "head_in": 0.4, "head_hidden": 0.2}  # D22
    assert pilot["imbalance"]["policy"] == "data_driven"  # D8
    assert pilot["imbalance"]["minority_ratio"] == 0.6
    assert m["anchor_head"]["enabled"] is True and m["anchor_head"]["au_prior"] is True  # D6


@pytest.mark.parametrize(
    ("dataset", "k"),
    [("enterface05", 3), ("cremad", 3), ("meld", 1), ("dfew", 3), ("mafw", 3)],
)
def test_pilot_prototypes_per_dataset(make_cfg, dataset, k):
    cfg = make_cfg(dataset=dataset, tiny=False)
    assert cfg["model"]["anchor_head"]["num_prototypes"] == k
    assert cfg["data"]["name"] == dataset


def test_class_lists_live_only_under_dataset_overrides(tmp_path):
    bad = tmp_path / "b.yaml"
    bad.write_text(f"_base_: {CONFIGS / 'pilot.yaml'}\ndata:\n  classes: [happy, sad]\n")
    with pytest.raises(ValueError, match="dataset_overrides"):
        load_config(bad)
    renamed = tmp_path / "r.yaml"
    renamed.write_text(f"_base_: {CONFIGS / 'pilot.yaml'}\ndata:\n  name: mafw\n")
    with pytest.raises(ValueError, match="no class list for 'mafw'"):
        load_config(renamed)


def test_other_dataset_never_inherits_dfew_classes():
    with pytest.raises(ValueError, match="no class list for 'mafw'"):
        load_config(CONFIGS / "pilot.yaml", dataset="mafw")
    assert load_config(CONFIGS / "pilot.yaml", dataset="dfew")["data"]["classes"][0] == "happy"


def test_unknown_dataset_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="affectnet"):
        load_config(CONFIGS / "pilot.yaml", dataset="affectnet")
    bad = tmp_path / "bad.yaml"
    bad.write_text(f"_base_: {CONFIGS / 'pilot.yaml'}\ndataset_overrides:\n  dfew2: {{}}\n")
    with pytest.raises(ValueError, match="dfew2"):
        load_config(bad)
    assert len(DATASETS) == 7


@pytest.mark.parametrize("name", ["base.yaml", "pilot.yaml"])
def test_c12_no_inverted_flags(name):
    """thesis-v1 `--mamba/--AU/--LoRA` disabled their component. Switches are positive here."""
    keys = [k.rsplit(".", 1)[-1] for k, _ in _leaves(load_config(CONFIGS / name))]
    assert not [k for k in keys if k.startswith(("no_", "disable", "without"))]


def test_c15_clip_statistics_match_the_backbone(pilot):
    pretrained = timm.models.get_pretrained_cfg(pilot["model"]["backbone"]["name"]).to_dict()
    assert NORM_STATS["clip"] == (tuple(pretrained["mean"]), tuple(pretrained["std"]))


def test_deep_merge_does_not_mutate():
    a = {"x": {"y": 1, "z": 2}}
    merged = deep_merge(a, {"x": {"y": 3}})
    assert merged == {"x": {"y": 3, "z": 2}} and a == {"x": {"y": 1, "z": 2}}
