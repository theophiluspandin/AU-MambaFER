"""DFEW index (PLANS/05 §3.1): the official single-labeled 5-fold protocol.

Each clip's test fold comes from `EmoLabel_DataSplit/test(single-labeled)/set_k.csv` (column
`fold`); the official training list of fold k is every other single-labeled clip, which the
audit checks against `train(single-labeled)/set_k.csv`. Labels 1-7 map to the DFEW order of
`dataset_overrides.dfew.data.classes`. Clips are the 224×224 face clips without time interpolation
(`clip/clip_224x224_avi/<id:05d>.avi`), the files thesis-v1 read. DFEW has no subject ids, so
`group` is empty and validation is carved per clip, stratified by label.

Unlike thesis-v1, which fed black frames for a missing file, a missing or unreadable clip is
reported in the audit and left out of the index.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .enterface05 import probe

CLASSES = ("happy", "sad", "neutral", "angry", "surprise", "disgust", "fear")
CLIP_DIR = "clip/clip_224x224_avi"
FOLDS = (1, 2, 3, 4, 5)
_LIST = "EmoLabel_DataSplit/{part}(single-labeled)/set_{k}.csv"


def _read_list(root: Path, part: str, k: int) -> pd.DataFrame:
    df = pd.read_csv(root / _LIST.format(part=part, k=k), dtype={"video_name": str})
    df = df.dropna(subset=["video_name", "label"])
    return pd.DataFrame(
        {
            "clip_id": df.video_name.str.split(".").str[0].str.zfill(5),
            "label": df.label.astype(int) - 1,
        }
    )


def build_index(root: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read the official lists under `root` (the DFEW folder). Returns the index (clip_id, path,
    label, group, fold) and the audit (list consistency, missing or unreadable clips, header frame
    statistics, per-class and per-fold counts)."""
    root = Path(root)
    tests = [_read_list(root, "test", k).assign(fold=k) for k in FOLDS]
    full = pd.concat(tests, ignore_index=True)
    bad_label = full[~full.label.between(0, len(CLASSES) - 1)]
    duplicated = sorted(full.clip_id[full.clip_id.duplicated(keep=False)].unique())
    if len(bad_label) or duplicated:
        raise ValueError(
            f"DFEW lists: {len(bad_label)} labels outside 1-{len(CLASSES)}, "
            f"clips in two test folds: {duplicated[:10]}"
        )
    train_mismatch = {}
    for k in FOLDS:
        official = _read_list(root, "train", k).set_index("clip_id").label
        derived = full[full.fold != k].set_index("clip_id").label
        diff = set(official.index) ^ set(derived.index)
        relabel = [
            c for c in official.index.intersection(derived.index) if official[c] != derived[c]
        ]
        if diff or relabel:
            train_mismatch[k] = {"not_in_both": sorted(diff)[:20], "label_differs": relabel[:20]}

    full["path"] = CLIP_DIR + "/" + full.clip_id + ".avi"
    info = pd.DataFrame(
        [probe(root / p) if (root / p).exists() else {"frames": -1} for p in full.path]
    )
    full = pd.concat([full, info], axis=1)
    missing = full[full.frames < 0]
    unreadable = full[full.frames == 0]
    ok = full[full.frames > 0].reset_index(drop=True)
    ok["group"] = np.nan
    audit = {
        "dataset": "dfew",
        "root": str(root),
        "clip_dir": CLIP_DIR,
        "num_listed": len(full),
        "num_clips": len(ok),
        "missing": missing.clip_id.tolist(),
        "unreadable": unreadable.clip_id.tolist(),
        "train_list_mismatch": train_mismatch,
        "per_class": {CLASSES[c]: int(n) for c, n in ok.label.value_counts().sort_index().items()},
        "per_fold_test": {int(k): int(n) for k, n in ok.fold.value_counts().sort_index().items()},
        "header_frames": {
            "min": int(ok.frames.min()),
            "median": float(ok.frames.median()),
            "max": int(ok.frames.max()),
        },
        "frame_sizes": sorted({f"{w}x{h}" for w, h in zip(ok.width, ok.height, strict=True)}),
    }
    return ok[["clip_id", "path", "label", "group", "fold"]], audit
