"""Write the train / validation / test split file of one dataset from its cache index.

Protocols:
  official_folds  dataset CV folds in column `fold` (DFEW, MAFW)
  official_split  column `split` = train / dev / test (FERV39K: train/test; MELD: dev = val)
  group_kfold     subject-independent stratified k-fold on column `group` (RAVDESS, CREMA-D,
                  eNTERFACE05)
Validation always comes from the training data (C4), group-disjoint when groups are known.
--dedup-keys drops repeated takes before splitting (C5, e.g. RAVDESS AV + video-only copies).
Input is a built cache (--cache) or the dataset index before the cache exists (--index); both
record the same index_sha256, which tools/train.py checks against the cache. The script asserts
that no clip or group is in two of train / val / test and that k-fold CV tests every clip once.

Example (from the FER folder):
    python github/tools/make_splits.py --dataset enterface05 \\
        --index cache/enterface05/dataset_index.csv --protocol group_kfold --k 5 --val-frac 0.15 \\
        --seed 42 --out github/splits/enterface05_5fold_subject_independent_seed42.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from aumambafer.data.cache import ClipCache, index_sha256, read_index  # noqa: E402
from aumambafer.data.splits import (  # noqa: E402
    check_coverage,
    check_fold,
    dedup,
    fold_groups,
    group_kfold,
    official_folds,
    official_split,
    save_splits,
)
from aumambafer.utils.config import DATASETS  # noqa: E402

PROTOCOLS = ("official_folds", "official_split", "group_kfold")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--dataset", required=True, choices=DATASETS)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--cache", help="cache folder (reads index.csv, MANIFEST.json)")
    src.add_argument("--index", help="dataset index CSV (tools/build_index.py)")
    p.add_argument("--protocol", required=True, choices=PROTOCOLS)
    p.add_argument("--k", type=int, default=5, help="folds for group_kfold")
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dedup-keys", default="", help="comma-separated index columns")
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    if args.cache:
        cache = ClipCache(args.cache)
        if cache.manifest.get("dataset") not in (None, args.dataset):
            raise ValueError(f"{args.cache} is a {cache.manifest['dataset']} cache")
        index, sha = cache.index, cache.manifest["index_sha256"]
    else:
        index = read_index(args.index)
        sha = index_sha256(index)
    dropped = []
    keys = [k for k in args.dedup_keys.split(",") if k]
    if keys:
        index, dropped = dedup(index, keys)
    if args.protocol == "official_folds":
        folds = official_folds(index, args.val_frac, args.seed)
    elif args.protocol == "official_split":
        folds = official_split(index, args.val_frac, args.seed)
    else:
        folds = group_kfold(index, args.k, args.val_frac, args.seed)
    has_groups = "group" in index and index.group.notna().all()
    groups = dict(zip(index.clip_id, index.group, strict=True)) if has_groups else None
    for f in folds:  # re-check every fold, with groups when the index has them
        check_fold(f, groups)
    if args.protocol != "official_split":
        check_coverage(folds, index.clip_id)
    extra = {"val_frac": args.val_frac, "dedup_keys": keys, "dropped_duplicates": dropped}
    if groups:
        extra["fold_groups"] = fold_groups(folds, groups)
    save_splits(args.out, args.dataset, args.protocol, folds, sha, args.seed, extra)
    for f in folds:
        n = {s: len(v) for s, v in extra.get("fold_groups", {}).get(f.name, {}).items()}
        print(
            f"fold {f.name}: train {len(f.train)} clips / {n.get('train', '?')} groups, "
            f"val {len(f.val)} / {n.get('val', '?')} (group-disjoint: {f.val_group_disjoint}), "
            f"test {len(f.test)} / {n.get('test', '?')}"
        )
    if args.protocol != "official_split":
        print(f"coverage: each of {len(index)} clips tested exactly once")
    return Path(args.out)


if __name__ == "__main__":
    main()
