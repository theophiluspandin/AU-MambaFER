"""Write the clip index and the audit of one dataset (dfer-experiment step 1).

Outputs, in --out: dataset_index.csv (clip_id, path, label, group [, fold, split]) for
tools/prepare_dataset.py and tools/make_splits.py, and dataset_audit.json (excluded and ignored
files with reasons, naming quirks, per-class and per-subject counts). The builder's class order
must equal `dataset_overrides.<dataset>.data.classes` of --config, so labels mean the same in the
index and in every run.

Example (from the FER folder):
    python github/tools/build_index.py --config github/configs/pilot.yaml --dataset enterface05 \\
        --root dataset/eNTERFACE05/repo/datasets/enterface_db --out cache/enterface05
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from aumambafer.data.cache import index_sha256, read_index  # noqa: E402
from aumambafer.data.indexers import BUILDERS  # noqa: E402
from aumambafer.utils.config import load_config  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--dataset", required=True, choices=sorted(BUILDERS))
    p.add_argument("--root", required=True, help="raw dataset folder (read only)")
    p.add_argument("--out", required=True, help="folder for dataset_index.csv / dataset_audit.json")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    build, classes = BUILDERS[args.dataset]
    config_classes = load_config(args.config, args.dataset)["data"]["classes"]
    if list(classes) != list(config_classes):
        raise ValueError(f"{args.dataset}: builder classes {classes} != config {config_classes}")
    index, audit = build(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index.to_csv(out / "dataset_index.csv", index=False)
    audit["created"] = datetime.now().isoformat(timespec="seconds")
    audit["index_sha256"] = index_sha256(read_index(out / "dataset_index.csv"))
    (out / "dataset_audit.json").write_text(json.dumps(audit, indent=1))
    print(
        f"{args.dataset}: {len(index)} clips, {index.group.nunique()} groups, "
        f"{len(audit.get('excluded', []))} excluded -> {out}"
    )
    return out / "dataset_index.csv"


if __name__ == "__main__":
    main()
