"""Phase 1 run queue (one run at a time, nice 19, validation only, never --final-test).

Order from tools/make_phase1.py: the 12 configurations at seed 42 (C0 first), the key contrasts
at 43 and 44, then the symmetric comparator C0_sym at 42, 43, 44 (E6). The first run, C0 seed 42,
is a gate (configs/phase1/GATE.json, locked by sha256): the queue stops after it, always, and
continues only when the owner writes the run id into GATE_OK_FILE. Every run must show the
"[ASYMM] ... ENABLED" line (symmetric comparator: the disabled line) and the matching mode in
config_effective.json, else the queue halts.
Before each run: disk (/ >= 20 GB, data drive >= 60 GB) and free VRAM. A finished run is
skipped, an interrupted one with resume.pt is resumed, anything else halts the queue, as does any
anomaly (failed status, NaN loss or skipped steps, collapse alarm, no epochs). After every run a
summary goes to the progress file. It does nothing without --go.
  python tools/run_phase1_queue.py --dry-run
  python tools/run_phase1_queue.py --go [--ckpt 10]
Create the STOP file (see STOP_FILE) to end the queue cleanly after the current run."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FER = REPO.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_phase1  # noqa: E402

sys.path.insert(0, str(REPO))
from aumambafer.utils import paths  # noqa: E402

PY = paths.get("FER_PYTHON")
SPLITS = REPO / "splits" / "dfew_official_folds_val22_seed42.json"
VALIDATE = Path(paths.get("FER_STATE_DIR"))
PROGRESS = VALIDATE / "phase1v2_progress.md"
STOP_FILE = VALIDATE / "phase1v2_STOP"
GATE_OK_FILE = VALIDATE / "phase1v2_GATE_OK"  # owner writes the gated run id here to release
GATE_RESULT_FILE = VALIDATE / "phase1v2_GATE_RESULT.json"
GATE_FILE = REPO / "configs" / "phase1" / "GATE.json"
GATE_SHA256 = "d49cfa974168f01601503a941b79ea69f4db8d3a513167d44ac3aea5a7a09a74"
MIN_ROOT_GB, MIN_DATA_GB, MIN_VRAM_GB = 20, 60, 26
DEFAULT_HOURS = 3.4  # planning value for the ETA until real runs exist


def _rows(run: Path) -> list[dict]:
    with open(run / "history.csv", newline="") as f:
        return list(csv.DictReader(f))


def find_runs(runs_dir: Path, name: str, seed: int) -> list[Path]:
    return sorted(runs_dir.glob(f"dfew/*_phase1_{name}_fold1-seed{seed}"))


def plan_action(runs: list[Path]) -> tuple[str, Path | None]:
    if not runs:
        return "run", None
    last = runs[-1]
    status = json.loads((last / "run.json").read_text()).get("status")
    if status in ("trained", "tested"):
        return "skip", last
    if status == "running" and (last / "resume.pt").exists():
        return "resume", last
    return "halt", last  # failed, or running without resume.pt: the owner decides


def preflight(free_root: float, free_data: float, vram_free: float) -> list[str]:
    bad = []
    if free_root < MIN_ROOT_GB:
        bad.append(f"root disk {free_root:.0f} GB < {MIN_ROOT_GB}")
    if free_data < MIN_DATA_GB:
        bad.append(f"data disk {free_data:.0f} GB < {MIN_DATA_GB}")
    if vram_free < MIN_VRAM_GB:
        bad.append(f"free VRAM {vram_free:.1f} GB < {MIN_VRAM_GB}")
    return bad


def check_run(meta: dict, rows: list[dict]) -> list[str]:
    bad = []
    if meta.get("status") != "trained":
        bad.append(f"status {meta.get('status')!r}")
    if not rows:
        return bad + ["no epochs in history.csv"]
    if any(not math.isfinite(float(r["train_loss"])) for r in rows):
        bad.append("non-finite train loss")
    if any(float(r.get("nan_skips") or 0) > 0 for r in rows):
        bad.append("skipped steps (NaN gradients)")
    if any(r.get("collapse_alarm") not in ("", "False", None) for r in rows):
        bad.append("collapse alarm")
    return bad


def expected_mode(name: str) -> str:
    return "symmetric" if name == make_phase1.COMPARATOR else "asymmetric"


def check_temporal_log(log_text: str, effective: dict, expected: str) -> list[str]:
    """Abort conditions of the asymmetric guard: banner line and effective config both agree."""
    bad = []
    mode = effective.get("model", {}).get("temporal", {}).get("mode")
    if mode != expected:
        bad.append(f"effective temporal.mode {mode!r} != {expected!r}")
    enabled = any("[ASYMM]" in x and "ENABLED" in x for x in log_text.splitlines())
    if expected == "asymmetric" and not enabled:
        bad.append("log has no '[ASYMM] ... ENABLED' line")
    if expected == "symmetric" and enabled:
        bad.append("symmetric comparator printed '[ASYMM] ... ENABLED'")
    return bad


def load_gate(path: Path = GATE_FILE) -> dict:
    if (digest := hashlib.sha256(path.read_bytes()).hexdigest()) != GATE_SHA256:
        raise ValueError(f"{path.name} sha256 {digest} != locked {GATE_SHA256}")
    return json.loads(path.read_text())


def gate_verdict(select_uar: float, gate: dict) -> dict:
    value = round(100 * select_uar, 6)  # a threshold hit exactly must not lose to float noise
    ok = value >= gate["threshold_pct"]
    return {"verdict": "PASS" if ok else "FAIL", "value_pct": value,
            "threshold_pct": gate["threshold_pct"]}  # fmt: skip


def gate_blocks(run_id: str, ok_file: Path = GATE_OK_FILE) -> bool:
    return not (ok_file.is_file() and ok_file.read_text().strip() == run_id)


def write_gate_result(path: Path, run_id: str, verdict: dict) -> None:
    path.write_text(json.dumps({"run": run_id, **verdict}, indent=1) + "\n")


def command(name: str, seed: int, runs_root: Path, ckpt: int | None) -> list[str]:
    cmd = [
        "nice", "-n", "19", PY, str(REPO / "tools/train.py"),
        "--config", str(REPO / f"configs/phase1/{name}.yaml"), "--dataset", "dfew",
        "--fold", "1", "--seed", str(seed), "--stage", "phase1", "--splits", str(SPLITS),
        "--cache-root", str(FER / "cache"), "--runs-root", str(runs_root), "--device", "cuda",
        "--expect-mode", expected_mode(name),
    ]  # fmt: skip
    if ckpt is not None:
        cmd += ["--set", f"model.backbone.grad_checkpointing={ckpt}"]
    return cmd


def summarize(name: str, seed: int, run: Path) -> dict:
    meta = json.loads((run / "run.json").read_text())
    rows = _rows(run)
    best = [r for r in rows if r.get("new_best") not in ("", "False", None)]
    b = best[-1] if best else rows[-1]
    hours = sum(float(r["epoch_time_s"]) for r in rows) / 3600
    return {
        "name": name, "seed": seed, "status": meta.get("status"), "epochs": len(rows),
        "best_epoch": int(b["epoch"]), "select_uar": float(b["select_uar"] or "nan"),
        "val_uar": float(b["ema_val_uar"]), "val_war": float(b["ema_val_war"]), "hours": hours,
    }  # fmt: skip


def progress_markdown(done: list[dict], remaining: list[tuple[str, int]], state: str) -> str:
    mean_h = sum(d["hours"] for d in done) / len(done) if done else DEFAULT_HOURS
    lines = [
        "# Phase 1 progress (validation only, test untouched)",
        f"Updated {time.strftime('%F %T')}. State: **{state}**.",
        "",
        "| config | seed | status | epochs | best epoch | window UAR (select) "
        "| EMA val UAR | EMA val WAR | GPU h |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for d in done:
        lines.append(
            f"| {d['name']} | {d['seed']} | {d['status']} | {d['epochs']} | {d['best_epoch']} "
            f"| {d['select_uar']:.4f} | {d['val_uar']:.4f} | {d['val_war']:.4f} "
            f"| {d['hours']:.1f} |"
        )
    lines += [
        "",
        f"Remaining {len(remaining)} runs: " + ", ".join(f"{n}/s{s}" for n, s in remaining),
    ]
    lines.append(f"ETA about {len(remaining) * mean_h:.0f} h at {mean_h:.1f} h per run.")
    return "\n".join(lines) + "\n"


def _vram_free_gb() -> float:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout.split(",")  # fmt: skip
    return (float(out[1]) - float(out[0])) / 1024


def _halt(msg: str, done: list[dict], remaining: list, code: int) -> None:
    PROGRESS.write_text(progress_markdown(done, remaining, f"HALTED: {msg}"))
    print("HALT:", msg, flush=True)
    sys.exit(code)


def _gate_stop(name, seed, gate, gate_run, run, done, remaining) -> None:
    """After the gated run (finished now or earlier) report PASS/FAIL and stop for the owner."""
    if (name, seed) != gate_run:
        return
    verdict = gate_verdict(done[-1]["select_uar"], gate)
    write_gate_result(GATE_RESULT_FILE, run.name, verdict)
    if gate_blocks(run.name):
        _halt(
            f"GATE {verdict['verdict']}: {name} seed {seed} UAR {verdict['value_pct']:.2f} vs "
            f"threshold {verdict['threshold_pct']:.2f} (run {run.name}); waiting for the owner",
            done, remaining, 7,
        )  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--go", action="store_true", help="start the queue (nothing runs without it)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--ckpt", type=int, default=None, help="backbone grad_checkpointing (speed only)"
    )
    p.add_argument("--runs-root", default=str(FER / "runs"))
    args = p.parse_args(argv)
    runs_root = Path(args.runs_root)
    queue = make_phase1.queue()
    gate = load_gate()
    gate_run = (gate["run"]["config"], gate["run"]["seed"])
    if args.dry_run or not args.go:
        for name, seed in queue:
            print(" ".join(command(name, seed, runs_root, args.ckpt)))
        print(f"{len(queue)} runs; nothing started" + ("" if args.dry_run else " (no --go)"))
        return
    env = dict(os.environ, HF_HOME=paths.get("HF_HOME"), HF_HUB_OFFLINE="1")
    env["PYTHONUNBUFFERED"] = "1"
    done: list[dict] = []
    for i, (name, seed) in enumerate(queue):
        remaining = queue[i:]
        action, run = plan_action(find_runs(runs_root, name, seed))
        if action == "halt":
            _halt(f"{run.name} needs the owner's decision", done, remaining, 2)
        if action == "skip":
            done.append(summarize(name, seed, run))
            _gate_stop(name, seed, gate, gate_run, run, done, queue[i + 1 :])
            continue
        if STOP_FILE.exists():
            _halt("STOP file present", done, remaining, 0)
        bad = preflight(
            shutil.disk_usage("/").free / 2**30,
            shutil.disk_usage(FER).free / 2**30,
            _vram_free_gb(),
        )
        if bad:
            _halt("; ".join(bad), done, remaining, 3)
        PROGRESS.write_text(progress_markdown(done, remaining, f"running {name} seed {seed}"))
        before = set((runs_root / "dfew").glob("*"))
        cmd = (
            [
                "nice",
                "-n",
                "19",
                PY,
                str(REPO / "tools/train.py"),
                "--resume",
                str(run),
                "--device",
                "cuda",
            ]
            if action == "resume"
            else command(name, seed, runs_root, args.ckpt)
        )
        log = runs_root / f"phase1_{name}_s{seed}.log"
        with open(log, "a") as lf:
            rc = subprocess.run(
                cmd, cwd=REPO, env=env, stdout=lf, stderr=subprocess.STDOUT
            ).returncode
        runs = [run] if action == "resume" else sorted(set((runs_root / "dfew").glob("*")) - before)
        if rc != 0 or not runs:
            _halt(f"{name} seed {seed}: exit {rc}", done, remaining, 4)
        meta = json.loads((runs[-1] / "run.json").read_text())
        rows = _rows(runs[-1])
        problems = check_run(meta, rows)
        eff = json.loads((runs[-1] / "config_effective.json").read_text())["values"]
        problems += check_temporal_log(log.read_text(), eff, expected_mode(name))
        if problems:
            _halt(f"{name} seed {seed}: " + "; ".join(problems), done, remaining, 5)
        done.append(summarize(name, seed, runs[-1]))
        PROGRESS.write_text(progress_markdown(done, queue[i + 1 :], "between runs"))
        _gate_stop(name, seed, gate, gate_run, runs[-1], done, queue[i + 1 :])
    PROGRESS.write_text(progress_markdown(done, [], "ALL DONE"))


if __name__ == "__main__":
    main()
