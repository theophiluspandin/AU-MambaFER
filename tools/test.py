"""Final test of a trained run: evaluate its selected checkpoints (best_uar.pt, best_war.pt) on
the fold's test split, once. Updates run.json, the run README and the run's registry row.

The test result never feeds back into training or selection; a second call refuses to run.

Example:
    python github/tools/test.py --run-dir runs/dfew/20261024-0930_pilot_pilot_fold1-seed0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402
import yaml  # noqa: E402

from aumambafer.data.base import make_test_loader  # noqa: E402
from aumambafer.data.cache import ClipCache  # noqa: E402
from aumambafer.data.cache import cache_dir as cache_path  # noqa: E402
from aumambafer.data.splits import get_fold, load_splits  # noqa: E402
from aumambafer.engine.evaluator import FINAL_TEST_FILE, run_final_test  # noqa: E402
from aumambafer.models import build_model  # noqa: E402
from aumambafer.utils.run import (  # noqa: E402
    registry_row,
    sha256_file,
    update_registry,
    write_run_readme,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--cache-root", default="cache")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    run_dir = Path(args.run_dir)
    meta = json.loads((run_dir / "run.json").read_text())
    if meta["status"] == "failed":
        raise RuntimeError(f"{run_dir.name} failed during training; nothing to test")
    if (run_dir / FINAL_TEST_FILE).exists():
        raise RuntimeError(f"the final test of {run_dir.name} already ran once")
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    cache_dir = cache_path(args.cache_root, meta["dataset"], cfg["data"])
    if sha256_file(cache_dir / "MANIFEST.json") != meta["cache_sha256"]:
        raise ValueError(f"cache {cache_dir} differs from the one this run trained on")
    if sha256_file(meta["split_file"]) != meta["split_sha256"]:
        raise ValueError(f"split file {meta['split_file']} changed since training")
    fold = get_fold(load_splits(meta["split_file"]), meta["fold"])
    torch.manual_seed(meta["seed"])
    model = build_model(cfg)
    loader = make_test_loader(cfg, ClipCache(cache_dir), fold.test, args.device.startswith("cuda"))
    t = cfg["train"]
    num_classes = len(cfg["data"]["classes"])
    metrics = run_final_test(
        model, run_dir, loader, args.device, num_classes, t["precision"], t["checkpoints"]
    )
    meta["final_test"] = json.loads((run_dir / FINAL_TEST_FILE).read_text())
    meta["status"] = "tested"
    (run_dir / "run.json").write_text(json.dumps(meta, indent=1, default=str))
    write_run_readme(run_dir, meta)
    update_registry(run_dir.parent.parent, registry_row(meta))
    return metrics


if __name__ == "__main__":
    main()
