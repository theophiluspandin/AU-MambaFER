"""AU sequence stream (doc 14 P2-A): off = unchanged model; on = zero-init fusion, masking,
the three kinds, and the dataset / device plumbing."""

import numpy as np
import pytest
import torch

from aumambafer.data.au_sequence import NUM_BLENDSHAPES, save_clip
from aumambafer.data.base import ClipDataset, au_kwargs, to_device
from aumambafer.models import build_model
from aumambafer.models.au_stream import AUStream

KINDS = ("mamba", "transformer", "mean")


def _video(cfg, b=2, t=4):
    s = cfg["model"]["backbone"]["timm_kwargs"]["img_size"]
    return torch.randn(b, t, 3, s, s, generator=torch.Generator().manual_seed(1))


def _au(b=2, n=8, valid_frames=None):
    g = torch.Generator().manual_seed(2)
    x = torch.rand(b, n, NUM_BLENDSHAPES, generator=g)
    v = torch.ones(b, n, 1)
    if valid_frames is not None:
        v[:, valid_frames:] = 0
        x[:, valid_frames:] = 0
    return torch.cat([x, v], dim=-1)


def test_absent_or_disabled_stream_builds_the_same_model(make_cfg):
    cfg = make_cfg()
    assert "au_stream" not in cfg["model"]  # configs unchanged: Phase 1 runs are unaffected
    torch.manual_seed(0)
    a = build_model(cfg).eval()
    torch.manual_seed(0)
    b = build_model(make_cfg(model={"au_stream": {"enabled": False}})).eval()
    assert a.au_stream is None and b.au_stream is None
    assert a.state_dict().keys() == b.state_dict().keys()
    x = _video(cfg)
    with torch.no_grad():
        assert torch.equal(a(x).logits, b(x).logits)


@pytest.mark.parametrize("kind", KINDS)
def test_enabled_stream_starts_as_identity(make_cfg, kind):
    """P is zero-initialised: switching the stream on leaves the logits of the same weights
    unchanged until it learns something."""
    cfg = make_cfg()
    torch.manual_seed(0)
    base = build_model(cfg).eval()
    on = build_model(make_cfg(model={"au_stream": {"enabled": True, "kind": kind, "d_au": 16}}))
    on.load_state_dict(base.state_dict(), strict=False)
    on.eval()
    x = _video(cfg)
    with torch.no_grad():
        torch.testing.assert_close(on((x, _au())).logits, base(x).logits)


def test_input_must_match_the_switch(make_cfg):
    cfg = make_cfg()
    off = build_model(cfg).eval()
    on = build_model(make_cfg(model={"au_stream": {"enabled": True, "d_au": 16}})).eval()
    with pytest.raises(ValueError):
        off((_video(cfg), _au()))
    with pytest.raises(ValueError):
        on(_video(cfg))


@pytest.mark.parametrize("kind", KINDS)
def test_frames_without_face_are_ignored(kind):
    torch.manual_seed(0)
    s = AUStream(8, kind=kind, d_au=16, layers=1, dropout=0.0).eval()
    au = _au(valid_frames=5)
    noisy = au.clone()
    noisy[:, 5:, :NUM_BLENDSHAPES] = 9.0  # garbage in masked frames
    # masked frames sit at the end: Mamba is causal, the Transformer masks them as keys
    with torch.no_grad():
        torch.testing.assert_close(s.encode(noisy), s.encode(au))
    none = au.clone()
    none[..., NUM_BLENDSHAPES] = 0  # no face in any frame: finite output
    with torch.no_grad():
        assert torch.isfinite(s.encode(none)).all()


@pytest.mark.parametrize("kind", ("mamba", "transformer"))
def test_order_matters_for_sequence_kinds_only(kind):
    torch.manual_seed(0)
    au = _au()
    with torch.no_grad():
        m = AUStream(8, kind="mean", d_au=16, layers=1, dropout=0.0).eval()
        torch.testing.assert_close(m.encode(au.flip(1)), m.encode(au))
        s = AUStream(8, kind=kind, d_au=16, layers=1, dropout=0.0).eval()
        assert not torch.allclose(s.encode(au.flip(1)), s.encode(au))


def test_gradient_reaches_the_stream(make_cfg):
    cfg = make_cfg(model={"au_stream": {"enabled": True, "d_au": 16}})
    model = build_model(cfg).train()
    model((_video(cfg, b=3), _au(b=3))).logits.sum().backward()
    assert model.au_stream.proj.weight.grad.abs().sum() > 0


def test_dataset_and_device_plumbing(tmp_path, make_cfg):
    class _Cache:  # the two attributes ClipDataset reads, plus frames
        def __init__(self):
            import pandas as pd

            self.index = pd.DataFrame({"clip_id": ["a", "b"], "label": [0, 1]})
            self.frames = np.zeros((2, 4, 8, 8, 3), np.uint8)
            self.dir = tmp_path / "T4_8"

        def rows(self, ids):
            return [["a", "b"].index(i) for i in ids]

    cache = _Cache()
    au_dir = tmp_path / "au_blendshapes"
    n = 10
    shapes = np.tile(np.arange(n, dtype=np.float16)[:, None], (1, NUM_BLENDSHAPES))
    save_clip(
        au_dir, "a", {"blendshapes": shapes, "valid": np.ones(n, bool), "fps": 25.0, "n_frames": n}
    )
    with pytest.raises(FileNotFoundError):  # clip "b" has no AU file: hard fail
        ClipDataset(cache, ["a", "b"], 2, "clip", au_dir=au_dir, au_len=5)
    ds = ClipDataset(cache, ["a"], 2, "clip", au_dir=au_dir, au_len=5)
    (video, au), y = ds[0]
    assert video.shape == (4, 3, 8, 8) and au.shape == (5, NUM_BLENDSHAPES + 1) and y == 0
    assert au[:, 0].tolist() == [0, 2, 4, 7, 9] and au[:, -1].tolist() == [1] * 5
    assert ClipDataset(cache, ["a"], 2, "clip")[0][0].shape == (4, 3, 8, 8)  # off: plain tensor
    on = make_cfg(model={"au_stream": {"enabled": True, "seq_len": 32}})
    assert au_kwargs(make_cfg(), cache) == {}
    assert au_kwargs(on, cache) == {"au_dir": au_dir, "au_len": 32}
    pair = to_device((video, au), "cpu")
    assert isinstance(pair, tuple) and torch.equal(pair[1], au)


@pytest.mark.parametrize("kind", KINDS)
def test_phase2_configs_build(kind):
    from conftest import CONFIGS, TINY_MODEL

    from aumambafer.utils.config import deep_merge, load_config

    cfg = load_config(CONFIGS / "phase2" / f"P2A_{kind}.yaml", dataset="dfew")
    au = cfg["model"]["au_stream"]
    assert au["enabled"] and au["kind"] == kind and au["seq_len"] == 64
    assert cfg["model"]["temporal"]["mode"] == "asymmetric"  # inherits the Phase 1 C0 model
    cfg["model"] = deep_merge(cfg["model"], TINY_MODEL)
    assert build_model(cfg).au_stream.kind == kind
