"""Recompute the paper tables from the run logs and compare them with the published numbers.

usage: python scripts/reproduce.py [--spec results/paper_tables.yaml] [--out results/reproduce]
Paths in the spec are relative to FER_ROOT (aumambafer.utils.paths). Exit code 1 if a row fails.
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import platform
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aumambafer.utils import paths  # noqa: E402


def per_fold(values: list[float], reduce: str) -> float:
    """One fold's value from its per-epoch curve, selected on the UAR curve for `best`."""
    if reduce == "last":
        return values[-1]
    if reduce == "last5":
        return statistics.mean(values[-5:])
    raise ValueError(reduce)


def v1_history(files: list[Path], metric: str, reduce: str) -> list[float]:
    out = []
    for f in files:
        h = json.loads(f.read_text())
        curve = [100 * v if max(h[metric]) <= 1 else v for v in h[metric]]
        if reduce == "best":
            uar = h["val_uar"]
            out.append(curve[max(range(len(uar)), key=uar.__getitem__)])
        else:
            out.append(per_fold(curve, reduce))
    return out


def v1_final_test(files: list[Path], checkpoint: str, metric: str) -> list[float]:
    return [100 * json.loads(f.read_text())["checkpoints"][checkpoint][metric] for f in files]


def registry(root: Path, where: dict, metric: str) -> tuple[list[float], list[str]]:
    with open(root / "runs" / "registry.csv", newline="") as f:
        rows = [
            r for r in csv.DictReader(f) if all(r[k] == v for k, v in where.items()) and r[metric]
        ]
    return [100 * float(r[metric]) for r in rows], sorted({r["split_sha256"][:12] for r in rows})


def sha(files: list[Path]) -> str:
    h = hashlib.sha256()
    for f in files:
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def last_digit_tolerance(published: float) -> float:
    """One unit of the last printed digit (YAML keeps the literal, e.g. 57.9 -> 0.1)."""
    text = repr(float(published))
    decimals = len(text.split(".")[1].rstrip("0")) if "." in text else 0
    return 10.0**-decimals + 1e-9


def evaluate(row: dict, root: Path, tol: float | None = None) -> dict:
    """tol None = last-digit rule for the published value."""
    files = sorted(Path(p) for p in glob.glob(str(root / row.get("glob", "-"))))
    splits: list[str] = []
    if row["kind"] == "v1_history":
        vals = v1_history(files, row["metric"], row["reduce"])
    elif row["kind"] == "v1_final_test":
        vals = v1_final_test(files, row["checkpoint"], row["metric"])
    elif row["kind"] == "registry":
        vals, splits = registry(root, row["where"], row["metric"])
        files = [root / "runs" / "registry.csv"]
    else:
        raise ValueError(row["kind"])
    if not vals:
        return {**row, "n": 0, "value": None, "status": "MISSING"}
    value = statistics.mean(vals)
    pub = row.get("published")
    if pub is not None and tol is None:
        tol = last_digit_tolerance(pub)
    status = "INFO" if pub is None else ("PASS" if abs(value - pub) <= tol else "FAIL")
    return {
        **row,
        "n": len(vals),
        "value": round(value, 2),
        "sd": round(statistics.stdev(vals), 2) if len(vals) > 1 else 0.0,
        "delta": None if pub is None else round(value - pub, 2),
        "status": status,
        "source_sha16": sha(files),
        "split_sha12": ",".join(splits),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spec", default=str(paths.REPO / "results" / "paper_tables.yaml"))
    ap.add_argument("--out", default=str(paths.REPO / "results" / "reproduce"))
    args = ap.parse_args()
    spec = yaml.safe_load(Path(args.spec).read_text())
    root = Path(paths.get("FER_ROOT"))
    results = []
    for table in spec["tables"]:
        print(f"\n== {table['table']}")
        for row in table["rows"]:
            r = evaluate(row, root)
            r["table"] = table["table"]
            results.append(r)
            pub = "-" if r.get("published") is None else f"{r['published']:.2f}"
            val = "-" if r["value"] is None else f"{r['value']:.2f}"
            print(
                f"  [{r['protocol']}] {r['name']:42s} n={r['n']:<2} got {val:>6} pub {pub:>6}  {r['status']}"
            )
    meta = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fer_root": str(root),
        "python": platform.python_version(),
        "tolerance": "one unit of the last printed digit",
        "seed": "42 for every run listed (v1 and v2)",
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "reproduce.json").write_text(json.dumps({"meta": meta, "rows": results}, indent=1))
    fails = [r for r in results if r["status"] in ("FAIL", "MISSING")]
    n_pass = sum(r["status"] == "PASS" for r in results)
    print(
        f"\n{n_pass} PASS, {len(fails)} FAIL/MISSING, {sum(r['status'] == 'INFO' for r in results)} INFO -> {out / 'reproduce.json'}"
    )
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
