"""train.select_window: the epoch is chosen on the trailing mean of the EMA validation UAR over
`window` epochs (window starts at epoch `window`, ties go to the earlier epoch). Locked 2026-11-03
(c2_plan section 7, rule 7.1)."""

from pathlib import Path

import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from aumambafer.engine.losses import build_loss
from aumambafer.engine.select import WindowSelector
from aumambafer.engine.trainer import Trainer
from aumambafer.models import build_model


def test_window_one_is_the_plain_per_epoch_value():
    s = WindowSelector(1)
    assert [s.update(v) for v in (0.5, 0.4, 0.6)] == [0.5, 0.4, 0.6]


def test_window_three_starts_at_epoch_three_and_is_a_trailing_mean():
    s = WindowSelector(3)
    out = [s.update(v) for v in (0.5, 0.6, 0.7, 0.9, 0.1)]
    assert out[:2] == [None, None]
    assert out[2] == pytest.approx(0.6)
    assert out[3] == pytest.approx((0.6 + 0.7 + 0.9) / 3)
    assert out[4] == pytest.approx((0.7 + 0.9 + 0.1) / 3)


def test_tie_goes_to_the_earlier_epoch():
    s, best, best_epoch = WindowSelector(3), -1.0, None
    for epoch, v in enumerate((0.5, 0.5, 0.5, 0.5, 0.5, 0.4), start=1):
        m = s.update(v)
        if m is not None and m > best:  # strict: a tie never replaces the earlier epoch
            best, best_epoch = m, epoch
    assert best_epoch == 3


def test_state_roundtrip_gives_the_same_continuation():
    a, b = WindowSelector(3), WindowSelector(3)
    for v in (0.1, 0.2, 0.3, 0.4):
        a.update(v)
    b.load_state(a.state())
    assert a.update(0.9) == b.update(0.9)


def test_invalid_window_raises():
    with pytest.raises(ValueError, match="window"):
        WindowSelector(0)


def _loader(n=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    video = torch.randn(n, 4, 3, 32, 32, generator=g)
    return DataLoader(TensorDataset(video, torch.arange(n) % 7), batch_size=4, drop_last=True)


def _trainer(make_cfg, tmp_path, window, epochs=5, checkpoints=("uar",)):
    cfg = make_cfg(model={"backbone": {"grad_checkpointing": False}})
    cfg["train"].update(
        epochs=epochs,
        precision="fp32",
        select_window=window,
        checkpoints=list(checkpoints),
        select_on="ema",
    )
    cfg["train"]["early_stop"]["patience"] = 99
    if window > 1:  # rule 7.1: patience watches the same metric as the checkpoint choice
        cfg["train"]["early_stop"]["criteria"] = ["uar"]
    torch.manual_seed(0)
    model = build_model(cfg)
    loss = build_loss(cfg, class_counts=torch.full((7,), 10))
    return Trainer(model, loss, cfg, tmp_path, _loader(), _loader(seed=1), device="cpu")


def test_trainer_selects_on_the_window_mean_and_logs_other_metrics(make_cfg, tmp_path):
    t = _trainer(make_cfg, tmp_path, window=3)
    res = t.fit()
    h = pd.read_csv(tmp_path / "history.csv")
    uar = h["ema_val_uar"].tolist()
    means = {e: sum(uar[e - 3 : e]) / 3 for e in range(3, 6)}
    expected = max(means, key=lambda e: (means[e], -e))  # highest mean, earlier epoch on a tie
    assert res.best["uar"]["epoch"] == expected
    assert res.best["uar"]["value"] == pytest.approx(means[expected])
    assert res.best["uar"]["raw_value"] == pytest.approx(uar[expected - 1])
    assert {"ema_val_war", "ema_val_macro_f1", "ema_val_per_class_recall"} <= set(h.columns)
    assert (tmp_path / "best_uar.pt").exists()
    assert "select_uar" in h.columns and h["select_uar"].isna().tolist()[:2] == [True, True]


def test_two_identical_runs_select_the_same_epoch_and_values(make_cfg, tmp_path):
    runs = []
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        t = _trainer(make_cfg, tmp_path / name, window=3)
        torch.manual_seed(1)
        res = t.fit()
        runs.append(
            (
                res.best["uar"]["epoch"],
                res.best["uar"]["value"],
                pd.read_csv(tmp_path / name / "history.csv")["ema_val_uar"].tolist(),
            )
        )
    assert runs[0] == runs[1]


def test_window_above_one_needs_uar_only_and_enough_epochs(make_cfg, tmp_path):
    with pytest.raises(ValueError, match="uar"):
        _trainer(make_cfg, tmp_path, window=3, checkpoints=("uar", "war"))
    with pytest.raises(ValueError, match="epochs"):
        _trainer(make_cfg, tmp_path, window=3, epochs=2)


def test_window_one_keeps_the_old_behaviour(make_cfg, tmp_path):
    t = _trainer(make_cfg, tmp_path, window=1, checkpoints=("uar", "war"))
    res = t.fit()
    h = pd.read_csv(tmp_path / "history.csv")
    assert res.best["uar"]["epoch"] == int(h["ema_val_uar"].idxmax()) + 1


# ---- patience and checkpoint selection must use the same metric (window mean) -------------------


def _scripted(monkeypatch, raw):
    """Replace the trainer's evaluate() by scripted validation metrics (live and EMA alike)."""
    import aumambafer.engine.trainer as tr

    calls = {"n": 0}

    def fake(model, loader, device, num_classes, precision="fp32"):
        u = raw[min(calls["n"] // 2, len(raw) - 1)]
        calls["n"] += 1
        return {"uar": u, "war": u, "macro_f1": u, "nll": 1.0, "max_pred_share": 0.3}

    monkeypatch.setattr(tr, "evaluate", fake)


def _stop_trainer(make_cfg, tmp_path, window, criteria=("uar",)):
    t = _trainer(make_cfg, tmp_path, window=window, epochs=12)
    cfg = t.cfg
    cfg["train"]["early_stop"] = {
        "criteria": list(criteria),
        "patience": 2,
        "min_delta": 0.0,
        "plateau": None,
        "jump": None,
    }
    return Trainer(t.model, t.loss_fn, cfg, tmp_path, _loader(), _loader(seed=1), device="cpu")


RAW = [0.3, 0.9, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3]


def test_patience_counts_window_mean_not_the_single_epoch(make_cfg, tmp_path, monkeypatch):
    # window means: epoch 3 = 0.5 (first, counts as the best), epoch 4 = 0.5 (tie), epoch 5 = 0.3.
    # Raw UAR peaks at epoch 2 (0.9) and would stop at epoch 4 with patience 2.
    _scripted(monkeypatch, RAW)
    res = _stop_trainer(make_cfg, tmp_path, window=3).fit()
    assert res.best["uar"]["epoch"] == 3
    assert res.epochs_run == 5 and "patience" in res.stop_reason


def test_window_one_patience_is_unchanged(make_cfg, tmp_path, monkeypatch):
    _scripted(monkeypatch, RAW)
    res = _stop_trainer(make_cfg, tmp_path, window=1).fit()
    assert res.best["uar"]["epoch"] == 2 and res.epochs_run == 4


def test_window_above_one_needs_uar_only_patience(make_cfg, tmp_path):
    t = _trainer(make_cfg, tmp_path, window=3)
    cfg = t.cfg
    cfg["train"]["early_stop"] = {**cfg["train"]["early_stop"], "criteria": ["uar", "war"]}
    with pytest.raises(ValueError, match="criteria"):
        Trainer(t.model, t.loss_fn, cfg, tmp_path, _loader(), _loader(seed=1), device="cpu")


LOCKED = Path(__file__).resolve().parents[1] / "splits" / "dfew_official_folds_val22_seed42.json"
LOCKED_SHA = "6b107448efbf94114adc5ae2e344148c176f3d651fa8ad5dd5cd1bc9c590e353"


# ---- Phase 1 configurations carry the locked selection settings -------------------------------


def test_phase1_configs_lock_window_uar_checkpoint_and_patience():
    from aumambafer.utils.config import load_config
    from aumambafer.utils.effective_config import require_phase1

    root = Path(__file__).resolve().parents[1] / "configs" / "phase1"
    files = sorted(root.glob("*.yaml"))
    assert files, "configs/phase1 must exist"
    for f in files:
        cfg = load_config(f, "dfew")
        require_phase1(cfg, LOCKED, expect_mode="symmetric" if f.stem == "C0_sym" else "asymmetric")
        t = cfg["train"]
        assert t["select_window"] == 3 and t["checkpoints"] == ["uar"]
        assert t["early_stop"]["criteria"] == ["uar"]


def test_require_phase1_rejects_each_missing_setting():
    from aumambafer.utils.effective_config import require_phase1

    ok = {
        "model": {"temporal": {"mode": "asymmetric"}},
        "train": {"select_window": 3, "checkpoints": ["uar"], "early_stop": {"criteria": ["uar"]}},
    }
    require_phase1(ok, LOCKED)
    for path, bad in (("select_window", 1), ("checkpoints", ["uar", "war"])):
        cfg = {**ok, "train": {**ok["train"], path: bad}}
        with pytest.raises(ValueError, match=path):
            require_phase1(cfg, LOCKED)
    cfg = {**ok, "train": {**ok["train"], "early_stop": {"criteria": ["uar", "war"]}}}
    with pytest.raises(ValueError, match="criteria"):
        require_phase1(cfg, LOCKED)


def test_require_phase1_demands_the_expected_temporal_mode():
    from aumambafer.utils.effective_config import require_phase1

    train = {"select_window": 3, "checkpoints": ["uar"], "early_stop": {"criteria": ["uar"]}}
    asym = {"model": {"temporal": {"mode": "asymmetric"}}, "train": train}
    sym = {"model": {"temporal": {"mode": "symmetric"}}, "train": train}
    require_phase1(asym, LOCKED)  # asymmetric is the default expectation
    require_phase1(sym, LOCKED, expect_mode="symmetric")
    with pytest.raises(ValueError, match="temporal.mode"):
        require_phase1(sym, LOCKED)
    with pytest.raises(ValueError, match="temporal.mode"):
        require_phase1(asym, LOCKED, expect_mode="symmetric")
    with pytest.raises(ValueError, match="temporal.mode"):
        require_phase1({"train": train}, LOCKED)


def test_temporal_mode_banner_and_refusal():
    from aumambafer.utils.effective_config import temporal_mode_banner

    on = temporal_mode_banner("asymmetric", "asymmetric")
    assert on.startswith("[ASYMM]") and "ENABLED" in on
    off = temporal_mode_banner("symmetric", "symmetric")
    assert off.startswith("[ASYMM]") and "ENABLED" not in off
    with pytest.raises(ValueError, match="temporal mode"):
        temporal_mode_banner("symmetric", "asymmetric")


# ---- Phase 1 split lock: file name AND sha256 --------------------------------------------------

_OK = {
    "model": {"temporal": {"mode": "asymmetric"}},
    "train": {"select_window": 3, "checkpoints": ["uar"], "early_stop": {"criteria": ["uar"]}},
}


def test_locked_split_file_is_the_one_in_the_repo():
    import hashlib

    from aumambafer.utils.effective_config import PHASE1_SPLIT_NAME, PHASE1_SPLIT_SHA256

    assert (LOCKED.name, LOCKED_SHA) == (PHASE1_SPLIT_NAME, PHASE1_SPLIT_SHA256)
    assert hashlib.sha256(LOCKED.read_bytes()).hexdigest() == LOCKED_SHA


def test_require_phase1_accepts_only_the_locked_split(tmp_path):
    from aumambafer.utils.effective_config import require_phase1

    require_phase1(_OK, LOCKED)
    same_bytes_other_name = tmp_path / "copy.json"
    same_bytes_other_name.write_bytes(LOCKED.read_bytes())
    with pytest.raises(ValueError, match="split name"):
        require_phase1(_OK, same_bytes_other_name)
    (tmp_path / "sub").mkdir()
    other_bytes = tmp_path / "sub" / LOCKED.name
    other_bytes.write_bytes(LOCKED.read_bytes() + b" ")
    with pytest.raises(ValueError, match="sha256"):
        require_phase1(_OK, other_bytes)
    val10 = LOCKED.with_name("dfew_official_folds_val10_seed42.json")
    with pytest.raises(ValueError, match="split name"):
        require_phase1(_OK, val10)
    with pytest.raises(ValueError, match="split"):
        require_phase1(_OK, tmp_path / "missing.json")
