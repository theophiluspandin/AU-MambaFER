"""CREMA-D index (PLANS/03 §2-§5).

File names are `<actor>_<sentence>_<emotion>_<level>.flv`; labels are the intended emotion of the
file name, 6 classes (no Surprise). 1076_MTI_NEU_XX is excluded (R11: unreadable / empty in the
audit); every other unreadable file is reported and left out. The 5 actor-independent folds are
balanced by sex from VideoDemographics.csv (seed 42) in column `fold`.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from .actor_folds import sex_balanced_folds
from .enterface05 import probe

CLASSES = ("happy", "sad", "neutral", "angry", "disgust", "fear")
CODES = {"HAP": 0, "SAD": 1, "NEU": 2, "ANG": 3, "DIS": 4, "FEA": 5}
EXCLUDED = {"1076_MTI_NEU_XX": "R11 (PLANS/03 §3)"}
NUM_FOLDS = 5


def build_index(root: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    root = Path(root)
    rows, skipped = [], Counter()
    for path in sorted((root / "VideoFlash").glob("*.flv")):
        if path.stem in EXCLUDED:
            skipped[EXCLUDED[path.stem]] += 1
            continue
        actor, sentence, emo, level = path.stem.split("_")
        if emo not in CODES:
            skipped[f"emotion {emo}"] += 1
            continue
        rows.append(
            {
                "clip_id": path.stem,
                "path": path.relative_to(root).as_posix(),
                "label": CODES[emo],
                "group": actor,
                "level": level,
                **probe(path),
            }
        )
    df = pd.DataFrame(rows)
    demo = pd.read_csv(root / "VideoDemographics.csv", dtype={"ActorID": str})
    sex = dict(zip(demo.ActorID, demo.Sex.str[0].str.lower(), strict=True))
    df["fold"] = df.group.map(sex_balanced_folds({a: sex[a] for a in df.group.unique()}, NUM_FOLDS))
    ok = df[df.frames > 0].reset_index(drop=True)
    audit = {
        "dataset": "cremad",
        "num_clips": len(ok),
        "unreadable": df.clip_id[df.frames <= 0].tolist(),
        "skipped": dict(skipped),
        "checked_1064_IEO_DIS_MD": df[df.clip_id == "1064_IEO_DIS_MD"][
            ["frames", "width", "height"]
        ].to_dict("records"),
        "per_class": {CLASSES[c]: int(n) for c, n in ok.label.value_counts().sort_index().items()},
        "actors_per_fold": {int(k): int(g.group.nunique()) for k, g in ok.groupby("fold")},
        "per_level": ok.level.value_counts().to_dict(),
    }
    return ok[["clip_id", "path", "label", "group", "fold"]], audit
