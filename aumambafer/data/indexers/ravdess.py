"""RAVDESS index (PLANS/04 §3, decision V-D1).

File names are `MM-VV-EE-II-SS-RR-AA.mp4` (modality, vocal channel, emotion, intensity, statement,
repetition, actor). Every take exists twice, as audio-video (01) and video-only (02) with identical
frames; thesis-v1 kept both, which leaked test takes into training (91 %, void). Here one copy per
take is kept (video-only, 02) and only speech (vocal channel 01): 24 actors x 60 = 1,440 clips,
8 classes with Calm. Actors 1, 3, ... are male, 2, 4, ... female; the 6 folds hold 4 actors each
(2 male + 2 female, seed 42) in column `fold` for the official_folds protocol.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from .actor_folds import sex_balanced_folds
from .enterface05 import probe

CLASSES = ("neutral", "calm", "happy", "sad", "angry", "fear", "disgust", "surprise")
NUM_FOLDS = 6


def build_index(root: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    root = Path(root)
    rows, skipped = [], Counter()
    for path in sorted(root.rglob("*.mp4")):
        parts = path.stem.split("-")
        if len(parts) != 7:
            skipped["bad name"] += 1
            continue
        modality, vocal, emotion, intensity, statement, rep, actor = parts
        if modality != "02":
            skipped["modality 01 duplicate (audio-video copy of a video-only take)"] += 1
            continue
        if vocal != "01":
            skipped["song (vocal channel 02)"] += 1
            continue
        rows.append(
            {
                "clip_id": path.stem,
                "path": path.relative_to(root).as_posix(),
                "label": int(emotion) - 1,
                "group": f"actor{actor}",
                "intensity": int(intensity),
                "take": f"{emotion}-{intensity}-{statement}-{rep}-{actor}",
                **probe(path),
            }
        )
    df = pd.DataFrame(rows)
    dup = df["take"][df["take"].duplicated(keep=False)].unique().tolist()
    if dup:
        raise ValueError(f"RAVDESS: {len(dup)} takes still appear twice, e.g. {dup[:3]}")
    sex = {g: ("m" if int(g[5:]) % 2 else "f") for g in df.group.unique()}
    df["fold"] = df.group.map(sex_balanced_folds(sex, NUM_FOLDS))
    ok = df[df.frames > 0].reset_index(drop=True)
    audit = {
        "dataset": "ravdess",
        "num_clips": len(ok),
        "unreadable": df.clip_id[df.frames <= 0].tolist(),
        "skipped": dict(skipped),
        "per_class": {CLASSES[c]: int(n) for c, n in ok.label.value_counts().sort_index().items()},
        "per_fold_actors": {
            int(k): sorted(g.group.unique().tolist()) for k, g in ok.groupby("fold")
        },
        "header_frames": {"min": int(ok.frames.min()), "max": int(ok.frames.max())},
    }
    return ok[["clip_id", "path", "label", "group", "fold"]], audit
