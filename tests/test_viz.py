import json

import numpy as np
import pytest
import torch

from aumambafer.models import build_model
from aumambafer.models.au_prior import AU_NAMES
from aumambafer.viz import figures, metrics
from aumambafer.viz.gradcam import attribute, upsample
from aumambafer.viz.regions import (
    AU_REGIONS,
    REGION_LANDMARKS,
    au_masks,
    face_hull,
    prototype_mask,
    region_masks,
)

S = 64


def _landmarks(seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(8, S - 8, size=(478, 2)).astype(np.float32)


def test_regions_cover_every_au_and_region():
    regions = region_masks(_landmarks(), S)
    assert set(regions) == set(REGION_LANDMARKS)
    assert all(m.shape == (S, S) and m.dtype == bool and m.any() for m in regions.values())
    masks = au_masks(regions)
    assert set(masks) == set(AU_NAMES) == set(AU_REGIONS)
    assert prototype_mask("neutral", regions) is None
    assert prototype_mask("happy", regions).any()


def test_facs_alignment_and_off_face():
    lm = _landmarks()
    regions, face = region_masks(lm, S), face_hull(lm, S)
    proto = prototype_mask("happy", regions) & face
    focused = np.where(proto, 1.0, 0.0)
    uniform = np.where(face, 1.0, 0.0)
    assert metrics.facs_alignment(focused, regions, face, "happy") > 1.0
    assert metrics.facs_alignment(uniform, regions, face, "happy") == pytest.approx(1.0)
    assert metrics.facs_alignment(uniform, regions, face, "neutral") is None
    assert metrics.off_face_share(uniform, face) == pytest.approx(0.0)
    imp = metrics.au_importance(focused, regions, face)
    assert imp["AU12"] > imp["AU1"]


def test_attribute_tiny_model(make_cfg):
    cfg = make_cfg(dataset="dfew")
    model = build_model(cfg).eval()
    t, s = 4, cfg["model"]["backbone"]["timm_kwargs"]["img_size"]  # tiny backbone input
    video = torch.randn(1, t, 3, s, s)
    flags = [b.attn.fused_attn for b in model.backbone.net.blocks]
    att = attribute(model, video)
    assert [b.attn.fused_attn for b in model.backbone.net.blocks] == flags  # restored
    assert att.gradcam.shape[0] == t and att.gradcam.shape[1] == att.gradcam.shape[2]
    assert np.isfinite(att.gradcam).all() and att.gradcam.max() > 0  # non-trivial map
    assert att.rollout is not None and att.rollout.shape == att.gradcam.shape
    assert att.frame_mass.sum() == pytest.approx(1.0, abs=1e-5)
    assert att.probs.shape == (len(cfg["data"]["classes"]),)
    assert upsample(att.gradcam, s).shape == (t, s, s)
    di = metrics.deletion_insertion(model, video, att.gradcam, att.target, steps=2)
    assert {"deletion_gap", "insertion_gap"} <= set(di)


def test_figures_write_files(tmp_path):
    lm = _landmarks()
    regions = region_masks(lm, S)
    frame = np.zeros((S, S, 3), np.uint8)
    heat = np.random.default_rng(0).random((S, S))
    imp = {a: 1.0 for a in AU_NAMES}
    figures.apex_panel(frame, lm, regions, heat, imp, "happy", "sad", 0.6, 1.3, tmp_path / "a.png")
    figures.clip_strip(
        np.stack([frame] * 3),
        np.stack([heat] * 3),
        np.ones(3) / 3,
        np.ones(3) / 3,
        tmp_path / "s.png",
    )
    figures.class_matrix(["happy", "sad"], np.ones((2, len(AU_NAMES))), tmp_path / "m.png")
    assert all((tmp_path / n).stat().st_size > 1000 for n in ("a.png", "s.png", "m.png"))


def test_explain_run_refuses_test_before_final_test(tool, tmp_path, monkeypatch):
    explain = tool("explain_run")
    (tmp_path / "run.json").write_text(json.dumps({}))
    monkeypatch.setattr("sys.argv", ["explain_run.py", str(tmp_path), "--split", "test"])
    with pytest.raises(SystemExit, match="refused"):
        explain.main()


def test_face_only_display_keeps_scale_and_hides_outside():
    heat = np.full((S, S), 0.4)
    face = np.zeros((S, S), bool)
    face[10:30, 10:30] = True
    shown = figures.face_only(heat, face)
    assert shown[~face].max() == 0.0
    assert np.all(shown[face] == 0.4)  # not renormalised to 1.0
    assert figures.face_only(heat, None) is heat


def test_apex_panel_face_only(tmp_path):
    lm = _landmarks()
    regions, face = region_masks(lm, S), face_hull(lm, S)
    heat = np.random.default_rng(1).random((S, S))
    imp = {a: 1.0 for a in AU_NAMES}
    figures.apex_panel(
        np.zeros((S, S, 3), np.uint8),
        lm,
        regions,
        heat,
        imp,
        "happy",
        "happy",
        0.9,
        1.0,
        tmp_path / "f.png",
        face=face,
        off_face=0.37,
    )
    assert (tmp_path / "f.png").stat().st_size > 1000


def test_explain_run_main_does_not_shadow_module_functions():
    """Regression: a local `panel = (...)` in main() shadowed the module function panel(), so
    main() raised UnboundLocalError on every run (hook visualisations failed silently)."""
    import symtable
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "tools" / "explain_run.py"
    top = symtable.symtable(src.read_text(), str(src), "exec")
    module_funcs = {c.get_name() for c in top.get_children() if c.get_type() == "function"}
    main = next(c for c in top.get_children() if c.get_name() == "main")
    shadowed = {s.get_name() for s in main.get_symbols() if s.is_assigned()} & module_funcs
    assert not shadowed, f"main() assigns names of module functions: {shadowed}"
