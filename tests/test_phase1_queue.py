"""Phase 1 queue runner: decisions are pure functions so they can be tested without a GPU."""

import json

import pytest


def _run(tmp_path, name, seed, status, resume=False, rows=3):
    d = tmp_path / "dfew" / f"20261105-0900_phase1_{name}_fold1-seed{seed}"
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"status": status}))
    if resume:
        (d / "resume.pt").write_text("x")
    return d


def test_find_runs_matches_config_and_seed_exactly(tool, tmp_path):
    q = tool("run_phase1_queue")
    a = _run(tmp_path, "C0", 42, "trained")
    _run(tmp_path, "C0_m1", 42, "trained")
    _run(tmp_path, "C0", 43, "trained")
    assert q.find_runs(tmp_path, "C0", 42) == [a]


@pytest.mark.parametrize(
    ("status", "resume", "action"),
    [
        ("trained", False, "skip"),
        ("running", True, "resume"),
        ("running", False, "halt"),
        ("failed", True, "halt"),
    ],
)
def test_plan_action(tool, tmp_path, status, resume, action):
    q = tool("run_phase1_queue")
    d = _run(tmp_path, "T1", 42, status, resume)
    assert q.plan_action([d]) == (action, d if action != "run" else None)
    assert q.plan_action([]) == ("run", None)


def test_preflight_reports_each_shortage(tool):
    q = tool("run_phase1_queue")
    assert q.preflight(free_root=25, free_data=113, vram_free=30) == []
    bad = q.preflight(free_root=18, free_data=50, vram_free=20)
    assert len(bad) == 3 and any("root" in b for b in bad)


def test_check_run_flags_anomalies(tool):
    q = tool("run_phase1_queue")
    good = [{"epoch": "1", "train_loss": "1.0", "nan_skips": "0", "collapse_alarm": ""}]
    assert q.check_run({"status": "trained"}, good) == []
    assert q.check_run({"status": "failed"}, good)
    assert q.check_run({"status": "trained"}, [{**good[0], "train_loss": "nan"}])
    assert q.check_run({"status": "trained"}, [{**good[0], "nan_skips": "3"}])
    assert q.check_run({"status": "trained"}, [{**good[0], "collapse_alarm": "True"}])
    assert q.check_run({"status": "trained"}, [])


def test_command_has_locked_split_nice_stage_and_no_test(tool, tmp_path):
    q = tool("run_phase1_queue")
    cmd = q.command("A2", 43, tmp_path, ckpt=10)
    assert cmd[:3] == ["nice", "-n", "19"]
    s = " ".join(cmd)
    assert "--stage phase1" in s and "dfew_official_folds_val22_seed42.json" in s
    assert "--seed 43" in s and "configs/phase1/A2.yaml" in s
    assert "model.backbone.grad_checkpointing=10" in s and "--final-test" not in s
    assert "grad_checkpointing" not in " ".join(q.command("A2", 43, tmp_path, ckpt=None))


def test_progress_markdown_lists_done_and_remaining(tool):
    q = tool("run_phase1_queue")
    done = [
        {
            "name": "C0",
            "seed": 42,
            "status": "trained",
            "epochs": 14,
            "best_epoch": 11,
            "select_uar": 0.671,
            "val_uar": 0.69,
            "val_war": 0.74,
            "hours": 3.5,
        }
    ]
    md = q.progress_markdown(done, remaining=[("T1", 42), ("T2", 42)], state="running T1 seed 42")
    assert "C0" in md and "0.671" in md and "T1" in md and "running T1 seed 42" in md
    assert "3.5" in md and "ETA" in md


# ---- asymmetric guard, gate and run order (2026-11-05 rebuild) ---------------------------------

ASYMM_LINE = "[ASYMM] Asymmetric Temporal ENABLED (Mamba stream + Transformer anchor stream)"


def _eff(mode):
    return {"model": {"temporal": {"mode": mode}}}


def test_command_passes_the_expected_temporal_mode(tool, tmp_path):
    q = tool("run_phase1_queue")
    a = " ".join(q.command("C0", 42, tmp_path, ckpt=None))
    assert "--expect-mode asymmetric" in a
    s = " ".join(q.command("C0_sym", 42, tmp_path, ckpt=None))
    assert "--expect-mode symmetric" in s


def test_check_temporal_log_requires_banner_and_effective_mode(tool):
    q = tool("run_phase1_queue")
    assert q.check_temporal_log(ASYMM_LINE + "\nepoch 1", _eff("asymmetric"), "asymmetric") == []
    assert q.check_temporal_log("epoch 1 only", _eff("asymmetric"), "asymmetric")  # no banner
    assert q.check_temporal_log(ASYMM_LINE, _eff("symmetric"), "asymmetric")  # wrong config
    assert q.check_temporal_log("[ASYMM] disabled", _eff("symmetric"), "symmetric") == []
    assert q.check_temporal_log(ASYMM_LINE, _eff("symmetric"), "symmetric")  # banner on, sym wanted


def test_expected_mode_by_config(tool):
    q = tool("run_phase1_queue")
    assert q.expected_mode("C0_sym") == "symmetric"
    assert all(q.expected_mode(n) == "asymmetric" for n in ("C0", "T1", "T2", "C0_m10"))


def test_gate_file_is_locked_and_arithmetic_is_consistent(tool):
    q = tool("run_phase1_queue")
    g = q.load_gate()  # raises if the file no longer matches the sha256 written in the code
    assert (g["run"]["config"], g["run"]["seed"]) == ("C0", 42)
    assert g["threshold_pct"] == pytest.approx(g["reference"]["value_pct"] - g["tolerance_pp"])
    assert g["split"] == "dfew_official_folds_val22_seed42.json"
    assert "test" in g["scope"].lower()


def test_load_gate_refuses_an_edited_file(tool, tmp_path):
    q = tool("run_phase1_queue")
    p = tmp_path / "GATE.json"
    p.write_text(q.GATE_FILE.read_text().replace("61.5", "50.0"))
    with pytest.raises(ValueError, match="sha256"):
        q.load_gate(p)


def test_gate_verdict_pass_and_fail_at_the_threshold(tool):
    q = tool("run_phase1_queue")
    g = {"threshold_pct": 61.52}
    assert q.gate_verdict(0.6152, g)["verdict"] == "PASS"
    assert q.gate_verdict(0.7, g)["verdict"] == "PASS"
    low = q.gate_verdict(0.6151, g)
    assert low["verdict"] == "FAIL" and low["value_pct"] == pytest.approx(61.51)


def test_gate_blocks_until_the_owner_releases_it(tool, tmp_path):
    q = tool("run_phase1_queue")
    ok = tmp_path / "GATE_OK"
    assert q.gate_blocks("C0__20261105-1200", ok) is True  # nothing released yet
    ok.write_text("some other run")
    assert q.gate_blocks("C0__20261105-1200", ok) is True  # stale release
    ok.write_text("C0__20261105-1200\n")
    assert q.gate_blocks("C0__20261105-1200", ok) is False


def test_failed_gate_result_is_written_and_kept(tool, tmp_path):
    q = tool("run_phase1_queue")
    path = tmp_path / "res.json"
    q.write_gate_result(path, "run1", {"verdict": "FAIL", "value_pct": 55.0, "threshold_pct": 61.5})
    assert json.loads(path.read_text())["verdict"] == "FAIL"
    q.write_gate_result(path, "run1", {"verdict": "FAIL", "value_pct": 55.0, "threshold_pct": 61.5})
    assert len(list(tmp_path.glob("res*.json"))) == 1  # same content, nothing deleted
