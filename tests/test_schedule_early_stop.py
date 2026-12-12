"""D7 learning-rate schedule and the validation-only early stopping (thesis §3.14-3.15)."""

import math

import pytest
import torch

from aumambafer.engine.early_stop import EarlyStopping
from aumambafer.engine.schedule import build_scheduler, lr_multiplier

SCHED = {"warmup_epochs": 3, "warmup_unit": "step", "min_lr": 1.0e-6}


def test_d7_per_step_warmup_then_cosine_to_min_lr():
    spe, epochs, base = 10, 20, 1.2e-5
    lrs = [base * lr_multiplier(s, spe, epochs, base, SCHED) for s in range(spe * epochs)]
    assert lrs[0] == pytest.approx(base / 30)  # linear from the first step
    assert lrs[29] == pytest.approx(base)  # peak at the end of epoch 3
    assert all(a < b for a, b in zip(lrs[:29], lrs[1:30], strict=True))  # rises every step
    assert all(a >= b for a, b in zip(lrs[30:], lrs[31:], strict=False))  # then never rises
    assert lrs[-1] == pytest.approx(1.0e-6, rel=1e-2)


def test_thesis_per_epoch_warmup_eq_3_53_3_54():
    spe, epochs, base = 10, 20, 1.2e-5
    cfg = dict(SCHED, warmup_unit="epoch")
    lr = [base * lr_multiplier(s, spe, epochs, base, cfg) for s in range(spe * epochs)]
    assert len(set(lr[:10])) == 1 and lr[0] == pytest.approx(base / 3)  # (e+1)/E_w, e = 0
    assert lr[20] == pytest.approx(base)
    mid = 3 + (20 - 3) / 2  # cosine half-way: midpoint of [min_lr, base]
    e = int(mid)
    expected = 1e-6 + 0.5 * (1 + math.cos(math.pi * (e - 3) / 17)) * (base - 1e-6)
    assert lr[e * spe] == pytest.approx(expected)


def test_scheduler_steps_the_optimizer():
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=1.2e-5)
    sched = build_scheduler(opt, SCHED, steps_per_epoch=10, epochs=20)
    assert opt.param_groups[0]["lr"] == pytest.approx(1.2e-5 / 30)
    for _ in range(29):
        opt.step()
        sched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(1.2e-5)


def _m(uar, war=0.0):
    return {"uar": uar, "war": war}


def test_early_stop_patience_and_min_delta():
    es = EarlyStopping(patience=3, min_delta=0.01)
    assert es.step(0, _m(0.50), 1.0).improved
    assert not es.step(1, _m(0.505), 1.0).improved  # below min_delta
    assert not es.step(2, _m(0.50), 1.0).stop
    d = es.step(3, _m(0.50), 1.0)
    assert d.stop and "patience" in d.reason and es.best_epoch == 0


def test_multi_criterion_patience_para_351():
    """Patience restarts when UAR or WAR improves (thesis ¶351, as in thesis-v1); the checkpoint
    is still selected on UAR alone."""
    es = EarlyStopping(patience=2, min_delta=0.0, criteria=("uar", "war"), select="uar")
    es.step(0, _m(0.5, 0.5), 1.0)
    assert not es.step(1, _m(0.5, 0.6), 1.0).stop  # WAR improved
    assert not es.step(2, _m(0.5, 0.7), 1.0).stop
    assert not es.step(3, _m(0.5, 0.7), 1.0).stop
    assert es.step(4, _m(0.5, 0.7), 1.0).stop
    assert es.best_epoch == 0 and es.best == 0.5


def test_plateau_guard_only_after_min_epoch():
    es = EarlyStopping(patience=100, plateau={"after": 10, "epochs": 8, "loss_delta": 0.001})
    stops = [es.step(e, _m(0.5), 1.0).stop for e in range(20)]
    assert not any(stops[:11])
    assert stops.index(True) == 11  # no loss or UAR progress for 8 epochs; active after epoch 10


def test_jump_guard():
    es = EarlyStopping(patience=100, jump={"after": 2, "epochs": 3, "rise": 0.2, "drop": 0.02})
    es.step(0, _m(0.60), 1.0)
    es.step(1, _m(0.60), 1.0)
    assert not es.step(2, _m(0.55), 1.3).stop
    assert not es.step(3, _m(0.55), 1.6).stop
    d = es.step(4, _m(0.55), 2.0)
    assert d.stop and "jump" in d.reason
