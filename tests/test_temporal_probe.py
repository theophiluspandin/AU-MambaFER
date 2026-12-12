"""tools/temporal_probe.py: interventions and the probe loop on a tiny CPU model."""

import torch

from aumambafer.models import build_model


def test_interventions(tool):
    tp = tool("temporal_probe")
    v = torch.arange(5.0).view(5, 1, 1, 1).expand(5, 3, 2, 2).clone()
    assert torch.equal(tp.intervene(v, "identity", 0), v)
    assert tp.intervene(v, "reverse", 0)[:, 0, 0, 0].tolist() == [4, 3, 2, 1, 0]
    s = tp.intervene(v, "shuffle", 7)[:, 0, 0, 0]
    assert sorted(s.tolist()) == [0, 1, 2, 3, 4]
    assert torch.equal(s, tp.intervene(v, "shuffle", 7)[:, 0, 0, 0])  # seeded
    assert tp.intervene(v, "static", 0)[:, 0, 0, 0].tolist() == [2] * 5


class _DS:
    def __init__(self, n, t, s, k):
        g = torch.Generator().manual_seed(0)
        self.x = torch.randn(n, t, 3, s, s, generator=g)
        self.labels = [i % k for i in range(n)]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.x[i], self.labels[i]


def _run(tool, make_cfg, model_over=None):
    tp = tool("temporal_probe")
    cfg = make_cfg(model=model_over)
    k = len(cfg["data"]["classes"])
    torch.manual_seed(0)
    model = build_model(cfg)
    s = cfg["model"]["backbone"]["timm_kwargs"]["img_size"]
    return tp.probe(model, _DS(2 * k, 4, s, k), "cpu", k, batch_size=4)


def test_probe_reports_every_condition(tool, make_cfg):
    res = _run(tool, make_cfg)
    assert set(res) == {"identity", "reverse", "shuffle", "static"}
    assert res["identity"]["uar_drop_pp"] == 0 and res["identity"]["pred_change_rate"] == 0
    for r in res.values():
        assert 0 <= r["pred_change_rate"] <= 1 and len(r["per_class_drop_pp"]) == len(
            r["per_class_recall"]
        )


def test_no_temporal_block_is_order_invariant(tool, make_cfg):
    """T1 pools frames without a temporal block: reverse and shuffle must not change anything.
    This is the probe's own control (a non-zero drop here would mean the probe is broken)."""
    res = _run(tool, make_cfg, {"temporal": {"mamba_layers": 0}})
    for c in ("reverse", "shuffle"):
        assert res[c]["pred_change_rate"] == 0 and abs(res[c]["uar_drop_pp"]) < 1e-9
