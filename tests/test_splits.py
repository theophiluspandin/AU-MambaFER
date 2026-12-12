"""C4 (official test split used as validation) and C5 (duplicates, identity overlap)."""

import json

import cv2
import numpy as np
import pandas as pd
import pytest

from aumambafer.data.cache import build_cache, read_index
from aumambafer.data.splits import (
    Fold,
    carve_val,
    check_coverage,
    check_fold,
    dedup,
    fold_groups,
    group_kfold,
    load_splits,
    official_folds,
    official_split,
    save_splits,
)


def _index(n_groups=10, per_group=6, classes=3):
    rows = []
    for g in range(n_groups):
        for j in range(per_group):
            rows.append({"clip_id": f"g{g}_c{j}", "label": (g + j) % classes, "group": f"actor{g}"})
    return pd.DataFrame(rows)


def test_c4_check_fold_rejects_test_ids_in_train_or_val():
    with pytest.raises(ValueError, match="test"):
        check_fold(Fold("1", train=["a", "b"], val=["c"], test=["b", "d"]))
    with pytest.raises(ValueError, match="val"):
        check_fold(Fold("1", train=["a", "c"], val=["c"], test=["d"]))
    check_fold(Fold("1", train=["a"], val=["c"], test=["d"]))


def test_c5_group_kfold_is_subject_independent():
    idx = _index()
    folds = group_kfold(idx, k=5, val_frac=0.2, seed=0)
    groups = dict(zip(idx.clip_id, idx.group, strict=True))
    tested = []
    for f in folds:
        check_fold(f, groups=groups)
        g = {s: {groups[c] for c in getattr(f, s)} for s in ("train", "val", "test")}
        assert (
            not (g["train"] & g["test"])
            and not (g["train"] & g["val"])
            and not (g["val"] & g["test"])
        )
        assert f.val_group_disjoint
        tested += f.test
    assert sorted(tested) == sorted(idx.clip_id)  # every clip is tested exactly once


def test_c5_check_fold_rejects_group_overlap():
    groups = {"a": "s1", "b": "s1", "c": "s2"}
    with pytest.raises(ValueError, match="s1"):
        check_fold(Fold("1", train=["a"], val=["c"], test=["b"]), groups=groups)


def test_c5_dedup_keeps_one_row_per_key():
    """RAVDESS ships the same take as audio-video and video-only files (PLANS/00 C5)."""
    df = pd.DataFrame(
        {
            "clip_id": ["01-01", "02-01", "01-02", "02-02"],
            "actor": [1, 1, 1, 1],
            "take": ["x", "x", "y", "y"],
        }
    )
    kept, dropped = dedup(df, ["actor", "take"])
    assert kept.clip_id.tolist() == ["01-01", "01-02"] and dropped == ["02-01", "02-02"]
    assert not kept.duplicated(["actor", "take"]).any()


def test_carve_val_without_groups_is_stratified_and_flagged():
    ids = [f"c{i}" for i in range(100)]
    labels = [i % 4 for i in range(100)]
    train, val, disjoint = carve_val(ids, labels, None, frac=0.2, seed=0)
    assert len(val) == 20 and not set(train) & set(val) and not disjoint
    assert sorted(int(v[1:]) % 4 for v in val) == sorted([0, 1, 2, 3] * 5)


def test_official_folds_take_test_from_the_dataset_and_val_from_train():
    idx = _index()
    idx["fold"] = [i % 5 + 1 for i in range(len(idx))]
    folds = official_folds(idx, val_frac=0.1, seed=0)
    assert [f.name for f in folds] == ["1", "2", "3", "4", "5"]
    for f in folds:
        assert sorted(f.test) == sorted(idx.clip_id[idx.fold == int(f.name)])
        check_fold(f)


def test_official_split_uses_dev_as_validation():
    idx = _index()
    idx["split"] = ["train", "train", "dev", "test", "train", "train"] * 10
    (f,) = official_split(idx, val_frac=0.1, seed=0)
    assert set(f.val) == set(idx.clip_id[idx.split == "dev"])
    assert set(f.test) == set(idx.clip_id[idx.split == "test"])


def test_save_and_load_splits(tmp_path):
    folds = group_kfold(_index(), k=5, val_frac=0.2, seed=0)
    path = tmp_path / "s.json"
    save_splits(path, "ravdess", "group_kfold", folds, index_sha256="abc", seed=0)
    data = load_splits(path)
    assert data["folds"][0]["test"] == folds[0].test and data["index_sha256"] == "abc"
    bad = json.loads(path.read_text())
    bad["folds"][0]["val"].append(bad["folds"][0]["test"][0])
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        load_splits(path)


def test_k_fold_tests_every_clip_exactly_once():
    index = _index()
    folds = group_kfold(index, k=5, val_frac=0.15, seed=42)
    check_coverage(folds, index.clip_id)
    twice = [Fold(f.name, f.train, f.val, f.test + folds[0].test[:1]) for f in folds[1:2]]
    with pytest.raises(ValueError, match="more than once"):
        check_coverage([folds[0], *twice], index.clip_id)
    with pytest.raises(ValueError, match="never tested"):
        check_coverage(folds[1:], index.clip_id)


def test_fold_groups_lists_disjoint_subjects_in_numeric_order():
    index = _index(n_groups=12).assign(group=lambda d: d.group.str.removeprefix("actor"))
    folds = group_kfold(index, k=3, val_frac=0.15, seed=42)
    groups = fold_groups(folds, dict(zip(index.clip_id, index.group, strict=True)))
    for g in groups.values():
        assert not set(g["train"]) & set(g["val"]) and not set(g["test"]) & set(
            g["train"] + g["val"]
        )
        assert len(g["train"]) + len(g["val"]) + len(g["test"]) == 12
        assert g["test"] == sorted(g["test"], key=int)


def test_make_splits_from_the_index_matches_the_cache_built_from_it(tmp_path, tool):
    rows = []
    for i in range(24):
        d = tmp_path / "raw" / f"c{i:02d}"
        d.mkdir(parents=True)
        for t in range(3):
            cv2.imwrite(str(d / f"{t}.png"), np.zeros((8, 8, 3), np.uint8))
        rows.append({"clip_id": d.name, "path": d.name, "label": i % 2, "group": str(i // 3 + 1)})
    pd.DataFrame(rows).to_csv(tmp_path / "index.csv", index=False)
    build_cache(
        read_index(tmp_path / "index.csv"), tmp_path / "cache", 2, 8, False, tmp_path / "raw"
    )
    common = ["--dataset", "ravdess", "--protocol", "group_kfold", "--k", "4", "--seed", "42"]
    make = tool("make_splits").main
    make([*common, "--index", str(tmp_path / "index.csv"), "--out", str(tmp_path / "a.json")])
    make([*common, "--cache", str(tmp_path / "cache"), "--out", str(tmp_path / "b.json")])
    a, b = (json.loads((tmp_path / n).read_text()) for n in ("a.json", "b.json"))
    assert a == b and a["dataset"] == "ravdess" and len(a["fold_groups"]) == 4
