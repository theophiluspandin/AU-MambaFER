"""C18 (trainable-only checkpoints), C4 (trainer API: no test data until final_test, test once,
never used for selection) and C12 (one --ablation enum)."""

import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from aumambafer.engine.losses import build_loss
from aumambafer.engine.schedule import build_scheduler
from aumambafer.engine.trainer import Trainer, param_groups
from aumambafer.models import build_model
from aumambafer.utils.checkpoint import load_checkpoint, save_checkpoint, trainable_state


def _loader(n=8, T=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    labels = torch.arange(n) % 7
    video = torch.randn(n, T, 3, 32, 32, generator=g)
    return DataLoader(TensorDataset(video, labels), batch_size=4, drop_last=True)


def _tiny(make_cfg):
    cfg = make_cfg(model={"backbone": {"grad_checkpointing": False}})
    cfg["train"].update(epochs=2, precision="fp32")
    return cfg


# ---------------------------------------------------------------- C18


def test_c18_checkpoint_holds_trainable_weights_and_buffers_only(make_cfg, tmp_path):
    model = build_model(make_cfg())
    state = trainable_state(model)
    assert "anchor_head.residual" in state and "proj.1.running_mean" in state
    assert not [k for k in state if k.startswith("backbone.") and "lora_" not in k]
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    assert sum(v.numel() for v in state.values()) < frozen

    path = tmp_path / "best.pt"
    save_checkpoint(path, model, extra={"epoch": 3})
    torch.manual_seed(1)
    other = build_model(make_cfg())
    with torch.no_grad():  # same frozen weights, different trainable init
        for (_, p), (_, q) in zip(model.named_parameters(), other.named_parameters(), strict=True):
            if not p.requires_grad:
                q.copy_(p)
    assert load_checkpoint(path, other)["epoch"] == 3
    x = torch.randn(2, 4, 3, 32, 32)
    torch.testing.assert_close(model.eval()(x).logits, other.eval()(x).logits)


def test_c18_load_rejects_foreign_keys(make_cfg, tmp_path):
    model = build_model(make_cfg())
    path = tmp_path / "x.pt"
    torch.save({"model": {"not.a.key": torch.zeros(1)}}, path)
    with pytest.raises(KeyError, match="not.a.key"):
        load_checkpoint(path, model)


# ---------------------------------------------------------------- C4 trainer API


def _trainer(make_cfg, tmp_path):
    cfg = _tiny(make_cfg)
    model = build_model(cfg)
    loss = build_loss(cfg, class_counts=torch.full((7,), 10))
    return Trainer(model, loss, cfg, tmp_path, _loader(), _loader(seed=1), device="cpu")


def test_c4_trainer_selects_on_validation_and_tests_once(make_cfg, tmp_path):
    trainer = _trainer(make_cfg, tmp_path)
    assert not [a for a in vars(trainer) if "test" in a]  # no test data before final_test
    with pytest.raises(RuntimeError, match="fit"):
        trainer.final_test(_loader(seed=2))
    result = trainer.fit()
    assert (tmp_path / "history.csv").exists() and result.epochs_run == 2
    # ¶354: one checkpoint per target metric, each chosen on validation (D14)
    assert set(result.best) == {"uar", "war"}
    for m, best in result.best.items():
        assert (tmp_path / f"best_{m}.pt").exists() and best["epoch"] in (1, 2)
        assert best["value"] == best["val_metrics"][m]
    saved = {m: (tmp_path / f"best_{m}.pt").read_bytes() for m in ("uar", "war")}
    metrics = trainer.final_test(_loader(seed=2))
    assert set(metrics) == {"uar", "war"} and {"uar", "war", "nll"} <= set(metrics["uar"])
    for m in ("uar", "war"):  # the test cannot change the selection
        assert (tmp_path / f"best_{m}.pt").read_bytes() == saved[m]
    with pytest.raises(RuntimeError, match="once"):
        trainer.final_test(_loader(seed=2))
    with pytest.raises(RuntimeError, match="final test"):
        trainer.fit()


def test_history_logs_the_instrumentation(make_cfg, tmp_path):
    import pandas as pd

    _trainer(make_cfg, tmp_path).fit()
    h = pd.read_csv(tmp_path / "history.csv")
    for col in [
        "train_loss",
        "train_cls",
        "train_geo",
        "val_nll",
        "val_uar",
        "ema_val_uar",
        "grad_norm_mean",
        "clipped_pct",
        "nan_skips",
        "logit_abs_linear",
        "logit_abs_anchor",
        "tau_mean",
        "gate_mean",
        "nudge_norm",
        "geometry_error",
        "ema_val_max_pred_share",
        "collapse_alarm",
        "lr",
        "lr_other",
        "epoch_time_s",
        "train_acc",
        "residual_change",
        "temporal_scan",
    ]:
        assert col in h.columns, col
    assert len(h) == 2
    assert h.train_acc.between(0, 1).all() and set(h.temporal_scan) == {"torch"}
    assert "temporal scan ran on: torch" in (tmp_path / "log.txt").read_text()


# ---------------------------------------------------------------- C12


def test_c12_one_ablation_enum(tool):
    train = tool("train")
    assert train.parse_args(["--config", "c.yaml", "--dataset", "dfew"]).ablation == "none"
    with pytest.raises(SystemExit):
        train.parse_args(["--config", "c.yaml", "--dataset", "dfew", "--ablation", "no_mamba_x"])
    assert train.ABLATIONS["no_au_prior"] == {"model": {"anchor_head": {"au_prior": False}}}
    assert train.ABLATIONS["no_anchor_head"] == {"model": {"anchor_head": {"enabled": False}}}
    assert train.ABLATIONS["no_mamba"] == {"model": {"temporal": {"mamba_layers": 0}}}


def test_set_overrides_parse_yaml_values(tool):
    train = tool("train")
    assert train.parse_overrides(["train.epochs=3", "model.temporal.mode=symmetric"]) == {
        "train": {"epochs": 3},
        "model": {"temporal": {"mode": "symmetric"}},
    }
    with pytest.raises(ValueError):
        train.parse_overrides(["train.epochs"])


# ---------------------------------------------------------------- D7b


def test_d7b_param_groups_split_lora_from_new_modules(make_cfg):
    model = build_model(_tiny(make_cfg))
    groups = param_groups(model, 1.2e-5, 3e-4)
    assert [(g["name"], g["lr"]) for g in groups] == [("lora", 1.2e-5), ("other", 3e-4)]
    names = {id(p): n for n, p in model.named_parameters()}
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids))  # every trainable parameter in exactly one group
    assert set(ids) == {id(p) for p in model.parameters() if p.requires_grad}
    assert groups[0]["params"] and all("lora_" in names[id(p)] for p in groups[0]["params"])
    assert not any("lora_" in names[id(p)] for p in groups[1]["params"])
    assert {g["lr"] for g in param_groups(model, 1.2e-5, None)} == {1.2e-5}


def test_d7b_schedule_scales_each_group_by_the_same_factor():
    a, b = torch.nn.Parameter(torch.zeros(1)), torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([{"params": [a], "lr": 1.2e-5}, {"params": [b], "lr": 3e-4}], lr=1.2e-5)
    cfg = {"warmup_epochs": 3, "warmup_unit": "step", "min_lr": 1.0e-6}
    sched = build_scheduler(opt, cfg, steps_per_epoch=10, epochs=20)
    for step in range(200):
        if step == 29:
            assert [g["lr"] for g in opt.param_groups] == pytest.approx([1.2e-5, 3e-4])
        opt.step()
        sched.step()
    assert [g["lr"] for g in opt.param_groups] == pytest.approx([1.0e-6, 3e-4 / 12])


# ---------------------------------------------------------------- overfit gate split


def test_overfit_subset_is_balanced_and_reproducible(tool):
    mk = tool("make_overfit_split")
    labels = {f"{i:05d}": i % 7 for i in range(700)}
    clips = list(labels)
    a = mk.stratified_subset(clips, labels, 32, seed=42)
    assert a == mk.stratified_subset(clips, labels, 32, seed=42) and len(set(a)) == 32
    counts = sorted(torch.bincount(torch.tensor([labels[c] for c in a])).tolist())
    assert counts == [4, 4, 4, 5, 5, 5, 5]
    rare = {**labels, **{c: 0 for c in clips[:3]}}  # a label with fewer clips than its turns
    assert len(mk.stratified_subset(clips[:10], rare, 32, seed=0)) == 10


# ---------------------------------------------------------------- D33 resume


def test_d33_resume_after_a_crash_matches_an_uninterrupted_run(make_cfg, tmp_path, monkeypatch):
    def trainer(path):
        torch.manual_seed(0)
        cfg = _tiny(make_cfg)
        cfg["train"]["epochs"] = 3
        cfg["train"]["early_stop"]["patience"] = 100
        model = build_model(cfg)
        loss = build_loss(cfg, class_counts=torch.full((7,), 10))
        return Trainer(model, loss, cfg, path, _loader(), _loader(seed=1), device="cpu")

    ref_dir, cut_dir = tmp_path / "ref", tmp_path / "cut"
    ref_dir.mkdir()
    cut_dir.mkdir()
    ref = trainer(ref_dir)
    ref.fit()
    assert not (ref_dir / "resume.pt").exists()  # removed when fit() finishes

    save = Trainer._save_resume

    def crash_after_epoch_1(self, epoch, *a):
        save(self, epoch, *a)
        if epoch == 1:
            raise KeyboardInterrupt("simulated power loss after epoch 1")

    monkeypatch.setattr(Trainer, "_save_resume", crash_after_epoch_1)
    with pytest.raises(KeyboardInterrupt):
        trainer(cut_dir).fit()
    assert (cut_dir / "resume.pt").exists()
    monkeypatch.setattr(Trainer, "_save_resume", save)

    resumed = trainer(cut_dir)  # fresh model and optimizer, as after a reboot
    result = resumed.fit(resume=True)
    assert result.epochs_run == 3 and not (cut_dir / "resume.pt").exists()
    assert "resumed from resume.pt after epoch 1" in (cut_dir / "log.txt").read_text()
    h_ref, h_cut = pd.read_csv(ref_dir / "history.csv"), pd.read_csv(cut_dir / "history.csv")
    assert list(h_cut.epoch) == [1, 2, 3]
    torch.testing.assert_close(
        torch.tensor(h_cut.train_loss.values), torch.tensor(h_ref.train_loss.values)
    )
    ref_state, cut_state = ref.model.state_dict(), resumed.model.state_dict()
    assert ref_state.keys() == cut_state.keys()
    for k in ref_state:
        torch.testing.assert_close(cut_state[k], ref_state[k], msg=k)


def test_d33_resume_flag_needs_no_config(tool):
    train = tool("train")
    assert train.parse_args(["--resume", "runs/dfew/x"]).resume == "runs/dfew/x"
    with pytest.raises(SystemExit):
        train.parse_args(["--fold", "1"])  # neither --resume nor --config/--dataset
