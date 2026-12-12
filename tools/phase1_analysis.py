"""Phase 1 analysis, fixed on 2026-11-05 before any Phase 1 result (c2_plan section 15).

Descriptive and paired by seed. Phase 1 screens (rule 7.3): no p-values, no declared winners; an
effect smaller than the bootstrap half-width of 2.8 pp is labelled within noise. The gate run, the
12-configuration table and the E6 symmetric comparison are separate sections. Validation only.
  python tools/phase1_analysis.py [runs_root]"""

from __future__ import annotations

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_phase1  # noqa: E402
import run_phase1_queue as q  # noqa: E402

HALF_WIDTH_PP = 2.8
LABEL = "Temporal block P1 (original S6); SSM gradient reach below the locked criterion"
WITHIN = f"within noise (|mean| < {HALF_WIDTH_PP} pp)"
CANDIDATE = "candidate effect (screening only)"


def collect(runs_root: Path) -> list[dict]:
    rows = []
    for name, seed in make_phase1.queue():
        action, run = q.plan_action(q.find_runs(runs_root, name, seed))
        if action == "skip":
            rows.append(q.summarize(name, seed, run))
    return rows


def _by(rows: list[dict], name: str) -> dict[int, float]:
    return {r["seed"]: 100 * r["select_uar"] for r in rows if r["name"] == name}


def paired(rows: list[dict], a: str, b: str) -> dict:
    """a minus b in percentage points on the seeds both have."""
    ua, ub = _by(rows, a), _by(rows, b)
    seeds = sorted(set(ua) & set(ub))
    diffs = [ua[s] - ub[s] for s in seeds]
    mean = statistics.fmean(diffs) if diffs else float("nan")
    label = "no shared seed" if not diffs else (WITHIN if abs(mean) < HALF_WIDTH_PP else CANDIDATE)
    return {"seeds": seeds, "diffs_pp": diffs, "mean_pp": mean, "label": label,
            "n_negative": sum(d < 0 for d in diffs)}  # fmt: skip


def _fmt(d: dict) -> str:
    if not d["seeds"]:
        return "no shared seed"
    each = ", ".join(f"s{s}: {x:+.2f}" for s, x in zip(d["seeds"], d["diffs_pp"], strict=True))
    return f"{d['mean_pp']:+.2f} pp (n={len(d['seeds'])}; {each}); {d['label']}"


def report(rows: list[dict]) -> str:
    c0 = _by(rows, "C0")
    out = [
        "# Phase 1 analysis (validation only, test set not used)", LABEL, "",
        "## Gate run (C0 asymmetric, seed 42)",
        f"select UAR {c0[42]:.2f}" if 42 in c0 else "not finished", "",
        "## 12 configurations (seed 42, select UAR in %, difference to C0 at the same seed)",
        "| config | select UAR | diff to C0 |", "|---|---|---|",
    ]  # fmt: skip
    for name in (n for n in make_phase1._configs() if n != make_phase1.COMPARATOR):
        v = _by(rows, name).get(42)
        d = paired([r for r in rows if r["seed"] == 42], name, "C0")
        out.append(
            f"| {name} | {v:.2f} | {_fmt(d)} |" if v is not None else f"| {name} | not run | |"
        )
    out += ["", "## Key contrasts over seeds 42, 43, 44 (paired by seed, descriptive)"]
    for name in make_phase1.KEY_CONTRASTS[1:]:
        out.append(f"- {name} minus C0: {_fmt(paired(rows, name, 'C0'))}")
    out += [
        "", "## E6 symmetric vs asymmetric (C0_sym minus C0, paired by seed, descriptive)",
        f"- {_fmt(paired(rows, make_phase1.COMPARATOR, 'C0'))}",
        "- Phase 1 only screens; the conclusion on the fusion mode is taken in Phase 2.",
    ]  # fmt: skip
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else q.FER / "runs"
    print(report(collect(root)))
