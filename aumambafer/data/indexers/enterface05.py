"""eNTERFACE'05 index (PLANS/01 §0.1, §2.1).

Layout: `subject N/<emotion>/sentence M/<file>.avi`, one clip per sentence folder. The label comes
from the emotion folder and the subject (`group`) from the `subject N` folder number, never from
the file name: subject 11's files are all named `s12_*` but show a different person, so the
repository's file-name based TSV would merge subjects 11 and 12. File names are parsed only to
log quirks. Subject 6 is excluded (decision D3): one concatenated file per emotion instead of one
clip per sentence.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

# Label order: DFEW order without Neutral (PLANS/01 §2.2); matches dataset_overrides.enterface05.
CLASSES = ("happy", "sad", "angry", "surprise", "disgust", "fear")
FOLDER_CLASS = {
    "happiness": "happy",
    "sadness": "sad",
    "anger": "angry",
    "surprise": "surprise",
    "disgust": "disgust",
    "fear": "fear",
}
FILE_CODE = {code[:2]: code for code in FOLDER_CLASS}  # s01_an_1.avi -> anger
SENTENCES = (1, 2, 3, 4, 5)
EXCLUDED_SUBJECTS = {
    6: "subject 6: one concatenated file per emotion (all sentences) instead of one clip per "
    "sentence (decision D3)"
}
VIDEO_EXTS = {".avi"}
_SUBJECT = re.compile(r"^subject (\d+)$")
_SENTENCE = re.compile(r"^sentence (\d+)$")
_NAME = re.compile(
    r"^s(?P<sep>_?)(?P<subject>\d+)_(?P<code>[a-z]{2})(?:_(?P<sentence>\d+))?(?P<tail>.*)\.avi$"
)


def probe(path: Path) -> dict[str, Any]:
    """Header facts (no decoding): frames, fps, width, height; frames = 0 if unreadable."""
    cap = cv2.VideoCapture(str(path))
    info = {
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0,
        "fps": round(cap.get(cv2.CAP_PROP_FPS), 3) if cap.isOpened() else 0.0,
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if cap.isOpened() else 0,
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if cap.isOpened() else 0,
    }
    cap.release()
    return info


def name_quirks(name: str, subject: int, folder: str, sentence: int | None) -> list[str]:
    """Differences between a file name and the folders it sits in (logged, never used)."""
    m = _NAME.match(name)
    if m is None:
        return ["file name does not match s<subject>_<emotion code>_<sentence>.avi"]
    quirks = []
    if m["sep"]:
        quirks.append("underscore after 's' (s_<subject>)")
    if int(m["subject"]) != subject:
        quirks.append(f"file name says subject {int(m['subject'])}, folder says subject {subject}")
    if FILE_CODE.get(m["code"]) != folder:
        quirks.append(f"file name code '{m['code']}' does not match folder '{folder}'")
    if m["sentence"] is None:
        quirks.append("no sentence number in file name")
    elif sentence is not None and int(m["sentence"]) != sentence:
        quirks.append(f"file name says sentence {m['sentence']}, folder says sentence {sentence}")
    if m["tail"]:
        quirks.append(f"extra characters '{m['tail']}' before .avi")
    return quirks


def _duplicates(root: Path, paths: list[str]) -> list[list[str]]:
    """Byte-identical files: hash only files that share a size."""
    by_size: dict[int, list[str]] = defaultdict(list)
    for p in paths:
        by_size[(root / p).stat().st_size].append(p)
    groups: dict[str, list[str]] = defaultdict(list)
    for same in by_size.values():
        if len(same) > 1:
            for p in same:
                groups[hashlib.sha256((root / p).read_bytes()).hexdigest()].append(p)
    return [sorted(g) for g in groups.values() if len(g) > 1]


def _stats(values) -> dict[str, float]:
    v = np.asarray(values, dtype=float)
    return {"min": float(v.min()), "median": float(np.median(v)), "max": float(v.max())}


def build_index(root: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Walk `root` (the `enterface_db` folder). Returns the index (clip_id, path relative to root,
    label, group) and the audit (excluded and ignored files with reasons, naming quirks, missing
    sentences, duplicates, per-class / per-subject counts, header frame statistics)."""
    root = Path(root)
    rows, excluded, ignored, quirks, unreadable = [], [], [], [], []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root)
        parts = rel.parts
        subj = _SUBJECT.match(parts[0]) if len(parts) > 1 else None
        if path.suffix.lower() not in VIDEO_EXTS or subj is None:
            ignored.append({"path": rel.as_posix(), "reason": "not a video in a subject folder"})
            continue
        subject, folder = int(subj[1]), parts[1]
        sent = _SENTENCE.match(parts[2]) if len(parts) == 4 else None
        sentence = int(sent[1]) if sent else None
        info = probe(path)
        if subject in EXCLUDED_SUBJECTS:
            excluded.append({"path": rel.as_posix(), "reason": EXCLUDED_SUBJECTS[subject], **info})
            continue
        reason = None
        if folder not in FOLDER_CLASS:
            reason = f"unknown emotion folder '{folder}'"
        elif sentence is None:
            reason = "not inside a 'sentence N' folder"
        elif info["frames"] < 1:
            reason = "unreadable video (no frames in the header)"
        if reason:
            (unreadable if info["frames"] < 1 else excluded).append(
                {"path": rel.as_posix(), "reason": reason, **info}
            )
            continue
        q = name_quirks(path.name, subject, folder, sentence)
        if q:
            quirks.append({"path": rel.as_posix(), "quirks": q})
        rows.append(
            {
                "clip_id": f"s{subject:02d}_{FOLDER_CLASS[folder]}_{sentence}",
                "path": rel.as_posix(),
                "label": CLASSES.index(FOLDER_CLASS[folder]),
                "group": str(subject),
                "subject": subject,
                "sentence": sentence,
                **info,
            }
        )
    full = pd.DataFrame(rows)
    if full.clip_id.duplicated().any():
        raise ValueError(
            f"two clips in one sentence folder: {full.clip_id[full.clip_id.duplicated()]}"
        )

    missing = []
    for subject, sub in full.groupby("subject"):
        for c, name in enumerate(CLASSES):
            have = set(sub.sentence[sub.label == c])
            if have != set(SENTENCES):
                gone = sorted(set(SENTENCES) - have)
                missing.append({"subject": int(subject), "class": name, "missing_sentences": gone})
    per_subject = {
        str(s): {CLASSES[c]: int(n) for c, n in sub.label.value_counts().sort_index().items()}
        for s, sub in full.groupby("subject")
    }
    secs = full.frames / full.fps
    audit = {
        "dataset": "enterface05",
        "root": root.as_posix(),
        "label_source": "emotion folder",
        "group_source": "'subject N' folder number (file names ignored, see naming_quirks)",
        "classes": list(CLASSES),
        "folder_to_class": FOLDER_CLASS,
        "num_videos_found": len(rows) + len(excluded) + len(unreadable),
        "num_clips": len(full),
        "num_subjects": int(full.subject.nunique()),
        "excluded": excluded,
        "unreadable": unreadable,
        "ignored_files": ignored,
        "naming_quirks": quirks,
        "missing_sentences": missing,
        "byte_identical_duplicates": _duplicates(root, list(full.path)),
        "per_class": {
            CLASSES[c]: int(n) for c, n in full.label.value_counts().sort_index().items()
        },
        "per_subject": per_subject,
        "header_frames": _stats(full.frames),
        "header_fps": sorted({float(f) for f in full.fps}),
        "frame_sizes": sorted({f"{w}x{h}" for w, h in zip(full.width, full.height, strict=True)}),
        "mean_seconds_per_class": {
            CLASSES[c]: round(float(s), 3) for c, s in secs.groupby(full.label).mean().items()
        },
    }
    return full[["clip_id", "path", "label", "group"]], audit
