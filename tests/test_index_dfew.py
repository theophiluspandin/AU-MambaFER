"""DFEW index builder (PLANS/05 §3.1) on a synthetic tree: official test lists give the fold,
labels 1-7 map to the DFEW class order, train lists are checked against the derived ones, a
missing clip is reported and left out (thesis-v1 fed black frames), and the official_folds
protocol rebuilds the official train / test lists."""

import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from aumambafer.data.indexers import BUILDERS
from aumambafer.data.indexers.dfew import CLASSES, CLIP_DIR, build_index
from aumambafer.data.splits import official_folds
from aumambafer.utils.config import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"

# clip id -> (test fold, DFEW label 1-7); 2 clips per fold, every class present
CLIPS = {1: (1, 1), 2: (1, 2), 3: (2, 3), 4: (2, 4), 5: (3, 5), 6: (3, 6), 7: (4, 7), 8: (4, 1),
         9: (5, 2), 10: (5, 3)}  # fmt: skip


def _tree(root, missing=(), train_extra=None):
    for cid in CLIPS:
        if cid in missing:
            continue
        path = root / CLIP_DIR / f"{cid:05d}.avi"
        path.parent.mkdir(parents=True, exist_ok=True)
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (32, 32))
        for i in range(6):
            w.write(np.full((32, 32, 3), 10 * i, np.uint8))
        w.release()
    for part in ("train", "test"):
        (root / f"EmoLabel_DataSplit/{part}(single-labeled)").mkdir(parents=True, exist_ok=True)
    for k in range(1, 6):
        test = [(c, lab) for c, (f, lab) in CLIPS.items() if f == k]
        train = [(c, lab) for c, (f, lab) in CLIPS.items() if f != k] + (train_extra or [])
        for part, rows in (("test", test), ("train", train)):
            pd.DataFrame(rows, columns=["video_name", "label"]).to_csv(
                root / f"EmoLabel_DataSplit/{part}(single-labeled)/set_{k}.csv", index=False
            )


def test_dfew_index_folds_labels_and_paths(tmp_path):
    _tree(tmp_path)
    index, audit = build_index(tmp_path)
    assert list(index.columns) == ["clip_id", "path", "label", "group", "fold"]
    row = index.set_index("clip_id").loc["00007"]
    assert (row.fold, CLASSES[row.label], row.path) == (4, "fear", f"{CLIP_DIR}/00007.avi")
    assert index.group.isna().all() and audit["num_clips"] == 10
    assert audit["train_list_mismatch"] == {} and audit["missing"] == []


def test_dfew_missing_clip_is_reported_not_blank(tmp_path):
    _tree(tmp_path, missing=(3,))
    index, audit = build_index(tmp_path)
    assert audit["missing"] == ["00003"] and "00003" not in set(index.clip_id)


def test_dfew_train_list_mismatch_is_logged(tmp_path):
    _tree(tmp_path, train_extra=[(99, 1)])
    _, audit = build_index(tmp_path)
    assert set(audit["train_list_mismatch"]) == {1, 2, 3, 4, 5}


def test_dfew_official_folds_rebuild_the_official_lists():
    n = 140  # 20 clips per class, folds round-robin: big enough for a stratified validation
    index = pd.DataFrame(
        {"clip_id": [f"{i:05d}" for i in range(n)], "label": [i % 7 for i in range(n)],
         "group": np.nan, "fold": [1 + (i // 7) % 5 for i in range(n)]}
    )  # fmt: skip
    folds = {f.name: f for f in official_folds(index, val_frac=0.1, seed=42)}
    f1 = folds["1"]
    assert sorted(f1.test) == sorted(index.clip_id[index.fold == 1])
    assert sorted(f1.train + f1.val) == sorted(index.clip_id[index.fold != 1])
    assert not set(f1.train) & set(f1.val) and len(f1.val) == math.ceil(0.1 * (n - len(f1.test)))


def test_dfew_builder_matches_config():
    assert (
        list(BUILDERS["dfew"][1]) == load_config(CONFIGS / "pilot.yaml", "dfew")["data"]["classes"]
    )


def test_dfew_label_out_of_range_raises(tmp_path):
    _tree(tmp_path)
    bad = tmp_path / "EmoLabel_DataSplit/test(single-labeled)/set_1.csv"
    pd.DataFrame([(1, 8)], columns=["video_name", "label"]).to_csv(bad, index=False)
    with pytest.raises(ValueError):
        build_index(tmp_path)
