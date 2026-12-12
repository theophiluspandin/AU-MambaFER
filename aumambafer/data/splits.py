"""Train / validation / test splits.

Fixes C4: thesis-v1 used the official test split as validation (early stopping and best-epoch
selection). Validation is always carved from the training data, group-disjoint when the index has
a subject/actor/movie `group`, and `check_fold` rejects any overlap.
Fixes C5: clip-level random splits with identity overlap and duplicates. `group_kfold` gives
subject-independent folds and `dedup` removes copies of the same take. `check_coverage` asserts
that k-fold CV tests every clip exactly once.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split


@dataclass
class Fold:
    name: str
    train: list[str]
    val: list[str]
    test: list[str]
    val_group_disjoint: bool = field(default=False)


def check_fold(fold: Fold, groups: dict[str, str] | None = None) -> None:
    """Raise if a clip is in two subsets (C4) or, with `groups`, a group is in two subsets (C5)."""
    sets = {s: set(getattr(fold, s)) for s in ("train", "val", "test")}
    for a, b in (("train", "test"), ("val", "test"), ("train", "val")):
        both = sets[a] & sets[b]
        if both:
            raise ValueError(
                f"fold {fold.name}: {len(both)} {b} clips also in {a}, e.g. {min(both)}"
            )
    if groups is not None:
        g = {s: {groups[c] for c in ids} for s, ids in sets.items()}
        for a, b in (("train", "test"), ("val", "test"), ("train", "val")):
            both = g[a] & g[b]
            if both:
                raise ValueError(f"fold {fold.name}: groups {sorted(both)} in both {a} and {b}")


def check_coverage(folds: list[Fold], clip_ids) -> None:
    """Raise unless every clip in `clip_ids` is in exactly one test fold (and no other clip is)."""
    tested = [c for f in folds for c in f.test]
    seen = set(tested)
    if len(tested) != len(seen):
        raise ValueError(f"{len(tested) - len(seen)} clips are tested more than once")
    ids = set(clip_ids)
    if seen != ids:
        raise ValueError(f"{len(ids - seen)} clips never tested, {len(seen - ids)} unknown clips")


def fold_groups(folds: list[Fold], groups: dict[str, str]) -> dict[str, dict[str, list[str]]]:
    """Sorted group ids of train / val / test per fold (for the split file and the thesis)."""

    def key(g: str):
        return (0, int(g), g) if g.isdigit() else (1, 0, g)

    return {
        f.name: {
            s: sorted({groups[c] for c in getattr(f, s)}, key=key) for s in ("train", "val", "test")
        }
        for f in folds
    }


def dedup(index: pd.DataFrame, keys: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Keep the first clip per `keys` (e.g. one RAVDESS file per actor/emotion/intensity/
    statement/repetition); returns the kept index and the dropped clip ids."""
    dup = index.duplicated(keys, keep="first")
    return index[~dup].reset_index(drop=True), index.clip_id[dup].tolist()


def carve_val(
    ids: list[str], labels: list[int], groups: list[str] | None, frac: float, seed: int
) -> tuple[list[str], list[str], bool]:
    """Split `frac` of the training clips off as validation: whole groups (stratified by label)
    when groups are known, else a stratified random split. Returns (train, val, group_disjoint)."""
    if groups is not None and len(set(groups)) >= 2:
        n_splits = max(2, min(round(1 / frac), len(set(groups))))
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        tr, va = next(sgkf.split(ids, labels, groups))
        return [ids[i] for i in tr], [ids[i] for i in va], True
    tr, va = train_test_split(ids, test_size=frac, stratify=labels, random_state=seed)
    return list(tr), list(va), False


def _groups(index: pd.DataFrame) -> list[str] | None:
    g = index.get("group")
    return None if g is None or g.isna().any() else g.astype(str).tolist()


def _fold(name: str, train: pd.DataFrame, test: pd.DataFrame, val_frac: float, seed: int) -> Fold:
    tr, va, disjoint = carve_val(
        train.clip_id.tolist(), train.label.tolist(), _groups(train), val_frac, seed
    )
    fold = Fold(name, tr, va, test.clip_id.tolist(), disjoint)
    check_fold(fold)
    return fold


def official_folds(
    index: pd.DataFrame, val_frac: float, seed: int, col: str = "fold"
) -> list[Fold]:
    """Dataset-defined CV folds (DFEW, MAFW): column `col` gives each clip's test fold."""
    return [
        _fold(str(k), index[index[col] != k], index[index[col] == k], val_frac, seed)
        for k in sorted(index[col].unique())
    ]


def official_split(
    index: pd.DataFrame, val_frac: float, seed: int, col: str = "split"
) -> list[Fold]:
    """Dataset-defined train/test (FERV39K) or train/dev/test (MELD): dev is the validation set,
    otherwise validation is carved from train."""
    train, test = index[index[col] == "train"], index[index[col] == "test"]
    dev = index[index[col] == "dev"]
    if dev.empty:
        return [_fold("1", train, test, val_frac, seed)]
    fold = Fold("1", train.clip_id.tolist(), dev.clip_id.tolist(), test.clip_id.tolist(), False)
    check_fold(fold)
    return [fold]


def group_kfold(index: pd.DataFrame, k: int, val_frac: float, seed: int) -> list[Fold]:
    """Subject-independent stratified k-fold (RAVDESS, CREMA-D, eNTERFACE05)."""
    groups = _groups(index)
    if groups is None:
        raise ValueError("group_kfold needs a complete `group` column")
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    by_id = dict(zip(index.clip_id, groups, strict=True))
    folds = []
    for i, (tr, te) in enumerate(sgkf.split(index.clip_id, index.label, groups), start=1):
        fold = _fold(str(i), index.iloc[tr], index.iloc[te], val_frac, seed)
        check_fold(fold, groups=by_id)
        folds.append(fold)
    check_coverage(folds, index.clip_id)
    return folds


def save_splits(
    path: str | Path,
    dataset: str,
    protocol: str,
    folds: list[Fold],
    index_sha256: str,
    seed: int,
    extra: dict[str, Any] | None = None,
) -> None:
    data = {
        "dataset": dataset,
        "protocol": protocol,
        "seed": seed,
        "index_sha256": index_sha256,
        **(extra or {}),
        "folds": [asdict(f) for f in folds],
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=1))


def load_splits(path: str | Path) -> dict[str, Any]:
    """Read a split file and re-check every fold (C4)."""
    data = json.loads(Path(path).read_text())
    for f in data["folds"]:
        check_fold(Fold(**f))
    return data


def get_fold(splits: dict[str, Any], name: str) -> Fold:
    hits = [f for f in splits["folds"] if f["name"] == str(name)]
    if len(hits) != 1:
        raise KeyError(f"fold {name!r} not in {[f['name'] for f in splits['folds']]}")
    return Fold(**hits[0])
