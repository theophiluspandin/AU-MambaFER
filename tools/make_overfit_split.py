"""Split file for the 32-clip overfit gate (dfer-experiment §1.4).

Takes `--n` training clips and `--n-val` validation clips of one fold, spread over the classes
(round robin over labels, random within a label, fixed seed). The fold's test list is copied so
the file passes the split checks, but the overfit gate never evaluates it.

Example:
    python github/tools/make_overfit_split.py --index cache/dfew/dataset_index.csv \\
        --splits github/splits/dfew_official_folds_val10_seed42.json --fold 1 \\
        --out github/splits/dfew_overfit32_fold1_seed42.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from aumambafer.data.cache import read_index  # noqa: E402
from aumambafer.data.splits import (  # noqa: E402
    Fold,
    check_fold,
    get_fold,
    load_splits,
    save_splits,
)


def stratified_subset(clips: list[str], labels: dict[str, int], n: int, seed: int) -> list[str]:
    """n clips, one label after another in turn, a random clip of that label each time."""
    rng = np.random.default_rng(seed)
    by_label: dict[int, list[str]] = {}
    for c in sorted(clips):
        by_label.setdefault(labels[c], []).append(c)
    pools = {k: list(rng.permutation(v)) for k, v in sorted(by_label.items())}
    out: list[str] = []
    while len(out) < n and any(pools.values()):
        for pool in pools.values():
            if pool and len(out) < n:
                out.append(str(pool.pop()))
    return out


def main(argv: list[str] | None = None) -> Path:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--splits", required=True, help="source split file (tools/make_splits.py)")
    p.add_argument("--index", required=True, help="dataset index CSV the split file was built on")
    p.add_argument("--fold", default="1")
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--n-val", type=int, default=35)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    src = load_splits(args.splits)
    fold = get_fold(src, args.fold)
    labels = dict(zip(*read_index(args.index)[["clip_id", "label"]].T.values, strict=True))
    sub = Fold(
        fold.name,
        stratified_subset(fold.train, labels, args.n, args.seed),
        stratified_subset(fold.val, labels, args.n_val, args.seed),
        fold.test,
        fold.val_group_disjoint,
    )
    check_fold(sub)
    counts = {
        s: np.bincount([labels[c] for c in getattr(sub, s)]).tolist() for s in ("train", "val")
    }
    note = (
        f"overfit gate only: {args.n} fold-{fold.name} training clips {counts['train']} and "
        f"{args.n_val} validation clips {counts['val']} per class; test is never used"
    )
    extra = {"source": args.splits, "note": note}
    save_splits(
        args.out, src["dataset"], "overfit_subset", [sub], src["index_sha256"], args.seed, extra
    )
    print(json.dumps({"out": args.out, **counts}))
    return Path(args.out)


if __name__ == "__main__":
    main()
