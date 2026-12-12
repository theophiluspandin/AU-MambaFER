"""MELD index (PLANS/02 §0-§1): official train / dev / test, visual-only, utterance level.

Clips are matched by the exact name `dia{D}_utt{U}.mp4` in train_splits/, dev_splits_complete/ and
output_repeated_splits_test/ (the `final_videos_test*` copies are ignored). Labels follow the DFEW
order so v1's 7-row AU matrix is unchanged; `group` is the speaker name (the main characters appear
in every split, an identity overlap of the official protocol that the paper states).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

CLASSES = ("happy", "sad", "neutral", "angry", "surprise", "disgust", "fear")
EMOTION = {"joy": 0, "sadness": 1, "neutral": 2, "anger": 3, "surprise": 4, "disgust": 5, "fear": 6}
SPLITS = {
    "train": ("train_sent_emo.csv", "MELD.Raw/train_splits"),
    "dev": ("dev_sent_emo.csv", "MELD.Raw/dev_splits_complete"),
    "test": ("test_sent_emo.csv", "MELD.Raw/output_repeated_splits_test"),
}


def build_index(root: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    root = Path(root)
    rows, missing = [], []
    for split, (csv, folder) in SPLITS.items():
        meta = pd.read_csv(root / csv)
        for r in meta.itertuples():
            name = f"dia{r.Dialogue_ID}_utt{r.Utterance_ID}"
            path = f"{folder}/{name}.mp4"
            if not (root / path).exists():
                missing.append(f"{split}/{name}")
                continue
            rows.append(
                {
                    "clip_id": f"{split}_{name}",
                    "path": path,
                    "label": EMOTION[r.Emotion],
                    "group": str(r.Speaker),
                    "split": split,
                }
            )
    df = pd.DataFrame(rows)
    audit = {
        "dataset": "meld",
        "num_clips": len(df),
        "missing_files": missing,
        "per_split": df.split.value_counts().to_dict(),
        "per_class_train": {
            CLASSES[c]: int(n)
            for c, n in df[df.split == "train"].label.value_counts().sort_index().items()
        },
    }
    return df[["clip_id", "path", "label", "group", "split"]], audit
