"""Cache quality control (dfer-experiment step 3): a contact sheet of random face crops, the
table of clips whose face detection or decoding was incomplete, and a second detection pass on the
cached crops of those clips (is the face inside the crop in the frames the full-frame pass missed?).
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
import pandas as pd

from .cache import ClipCache

FAILURE_COLUMNS = ("clip_id", "path", "label", "group", "n_src_frames", "n_missing", "n_trimmed")
FAILURE_COLUMNS += ("n_blank", "face_found", "face_frames", "issue")


def detection_failures(index: pd.DataFrame, num_frames: int) -> pd.DataFrame:
    """Clips with no face in any sampled frame (centre-square fallback), a face in fewer than
    `num_frames` frames (box from the rest), frames lost at a short decode, blank lead-in /
    lead-out frames trimmed, or blank frames left inside the T sampled frames."""
    issues = []
    for r in index.itertuples():
        found = []
        if r.face_found == 0:
            found.append("no face in any frame: centre-square crop")
        elif r.face_found == 1 and r.face_frames < num_frames:
            found.append(f"face in {r.face_frames}/{num_frames} frames")
        if r.n_missing > 0:
            found.append(f"{r.n_missing} frames past the decodable end (last frame repeated)")
        if r.n_trimmed > 0:
            found.append(f"{r.n_trimmed} blank lead-in/lead-out frames trimmed before sampling")
        if r.n_blank > 0:
            found.append(f"{r.n_blank}/{num_frames} sampled frames blank")
        issues.append("; ".join(found))
    out = index.assign(issue=issues)
    return out.loc[out.issue != "", list(FAILURE_COLUMNS)].reset_index(drop=True)


def contact_sheet(
    cache: ClipCache, classes: Sequence[str], n: int = 60, cols: int = 10, seed: int = 0
) -> np.ndarray:
    """BGR mosaic of the middle frame of `n` random clips, captioned with clip id and class;
    a red frame marks a clip without a detected face."""
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(len(cache.index), size=min(n, len(cache.index)), replace=False))
    t, size = cache.frames.shape[1] // 2, cache.frames.shape[2]
    tiles = []
    for r in rows:
        img = cv2.cvtColor(np.array(cache.frames[r, t]), cv2.COLOR_RGB2BGR)
        meta = cache.index.iloc[r]
        bar = np.full((22, size, 3), 255, np.uint8)
        text = f"{meta.clip_id} {classes[int(meta.label)]}"
        cv2.putText(bar, text, (3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        tile = np.vstack([img, bar])
        if meta.get("face_found", 1) == 0:
            cv2.rectangle(tile, (0, 0), (size - 1, tile.shape[0] - 1), (0, 0, 255), 4)
        tiles.append(tile)
    tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % cols)
    return np.vstack([np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)])


def faces_in_crops(cache: ClipCache, clip_ids: Sequence[str], detector) -> pd.Series:
    """Frames per clip in which `detector` finds a face inside the cached crop."""
    return pd.Series(
        {c: sum(bool(detector(f)) for f in np.array(cache.frames[cache.row(c)])) for c in clip_ids},
        dtype=int,
    )
