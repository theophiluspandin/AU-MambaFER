"""LOCK.json (checkpoint hash lock written at the end of fit, checked before the final test) and
the smoke-only data limits (c2_plan section 7 / Phase 0.5 smoke test)."""

import json

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from aumambafer.engine.evaluator import LOCK_FILE
from aumambafer.engine.losses import build_loss
from aumambafer.engine.trainer import Trainer
from aumambafer.models import build_model
from aumambafer.utils.run import sha256_file


def _loader(n=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    video = torch.randn(n, 4, 3, 32, 32, generator=g)
    return DataLoader(TensorDataset(video, torch.arange(n) % 7), batch_size=4, drop_last=True)


def _fitted(make_cfg, tmp_path):
    cfg = make_cfg(model={"backbone": {"grad_checkpointing": False}})
    cfg["train"].update(epochs=3, precision="fp32")
    model = build_model(cfg)
    loss = build_loss(cfg, class_counts=torch.full((7,), 10))
    t = Trainer(model, loss, cfg, tmp_path, _loader(), _loader(seed=1), device="cpu")
    t.fit()
    return t


def test_fit_writes_lock_with_checkpoint_hashes_before_any_test(make_cfg, tmp_path):
    t = _fitted(make_cfg, tmp_path)
    lock = json.loads((tmp_path / LOCK_FILE).read_text())
    assert not (tmp_path / "final_test.json").exists()
    for m, rec in lock["checkpoints"].items():
        assert rec["sha256"] == sha256_file(tmp_path / f"best_{m}.pt")
        assert rec["epoch"] == t.result.best[m]["epoch"]
    assert len(lock["config_sha256"]) == 64 and "time" in lock
    t.final_test(_loader(seed=2))
    test = json.loads((tmp_path / "final_test.json").read_text())
    for m, rec in test["checkpoints"].items():
        assert rec["sha256"] == lock["checkpoints"][m]["sha256"]


def test_final_test_refuses_a_changed_checkpoint(make_cfg, tmp_path):
    t = _fitted(make_cfg, tmp_path)
    ck = tmp_path / "best_uar.pt"
    ck.write_bytes(ck.read_bytes() + b"\0")
    with pytest.raises(RuntimeError, match="differs from LOCK"):
        t.final_test(_loader(seed=2))
    assert not (tmp_path / "final_test.json").exists()


def test_final_test_refuses_without_lock(make_cfg, tmp_path):
    t = _fitted(make_cfg, tmp_path)
    (tmp_path / LOCK_FILE).unlink()
    with pytest.raises(RuntimeError, match="LOCK.json"):
        t.final_test(_loader(seed=2))
