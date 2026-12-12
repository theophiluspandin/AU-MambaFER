"""MELD face tracks and speaker selection (stage S4a, PLANS/02 §2, decision M1).

For every utterance of the index: sequential decode (no seeks) at a 640 px short side, MediaPipe
face detection on every frame, greedy IoU linking into tracks (tracks shorter than 3 frames are
dropped), FaceMesh lip aperture on every second frame of each track, and the M1-a / M1-c picks.
One JSON line per utterance in <out>/<split>.jsonl; finished utterances are skipped on a rerun.

Example (from the FER folder):
    python github/tools/meld_face_tracks.py --index cache/meld/dataset_index.csv \\
        --root dataset/MELD --out cache/meld/face_tracks --workers 10
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from aumambafer.data.face_crop import MediaPipeDetector  # noqa: E402
from aumambafer.data.tracks import link, select_m1a, select_m1c, track_stats  # noqa: E402

SHORT_SIDE = 640
_det = _mesh = None


def _init() -> None:
    global _det, _mesh
    import mediapipe as mp

    cv2.setNumThreads(1)
    _det = MediaPipeDetector(min_confidence=0.5, model_selection=1)
    _mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1)


def _aperture(frame: np.ndarray, box) -> float:
    """Inner-lip gap (landmarks 13/14) over face height (10/152), NaN without a mesh."""
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = box
    m = 0.2 * max(x1 - x0, y1 - y0)
    xa, ya, xb, yb = (
        int(max(x0 - m, 0)),
        int(max(y0 - m, 0)),
        int(min(x1 + m, w)),
        int(min(y1 + m, h)),
    )
    if xb - xa < 16 or yb - ya < 16:
        return float("nan")
    res = _mesh.process(frame[ya:yb, xa:xb])
    if not res.multi_face_landmarks:
        return float("nan")
    lm = res.multi_face_landmarks[0].landmark
    face_h = abs(lm[152].y - lm[10].y)
    return abs(lm[14].y - lm[13].y) / face_h if face_h > 0 else float("nan")


def process(job: tuple[str, str, str]) -> dict:
    clip_id, split, path = job
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        s = SHORT_SIDE / min(h, w)
        frames.append(cv2.cvtColor(cv2.resize(f, (round(w * s), round(h * s))), cv2.COLOR_BGR2RGB))
    cap.release()
    out = {"clip_id": clip_id, "split": split, "n_frames": len(frames), "tracks": []}
    if not frames:
        out.update(m1a=None, m1c=None, width=0, height=0)
        return out
    h, w = frames[0].shape[:2]
    dets = [[box for _, box in _det(f)] for f in frames]
    tracks = [t for t in link(dets) if len(t.frames) >= 3]
    for tr in tracks:
        tr.aperture = [
            _aperture(frames[t], b) if i % 2 == 0 else float("nan")
            for i, (t, b) in enumerate(zip(tr.frames, tr.boxes, strict=True))
        ]
    stats = [track_stats(tr, len(frames), w, h) for tr in tracks]
    out.update(
        width=w,
        height=h,
        m1a=select_m1a(stats),
        m1c=select_m1c(stats),
        tracks=[
            {"frames": tr.frames, "boxes": [[round(v) for v in b] for b in tr.boxes], **st}
            for tr, st in zip(tracks, stats, strict=True)
        ],
    )
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--index", required=True)
    p.add_argument("--root", required=True, help="raw MELD folder (paths in the index)")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--splits", default="dev,test,train")
    a = p.parse_args(argv)
    index = pd.read_csv(a.index, dtype={"clip_id": str})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for split in a.splits.split(","):
        path = out / f"{split}.jsonl"
        done = set()
        if path.exists():
            done = {json.loads(line)["clip_id"] for line in path.read_text().splitlines() if line}
        rows = index[(index.split == split) & ~index.clip_id.isin(done)]
        jobs = [(r.clip_id, split, str(Path(a.root) / r.path)) for r in rows.itertuples()]
        print(f"{split}: {len(jobs)} to do, {len(done)} done", flush=True)
        with Pool(a.workers, initializer=_init) as pool, open(path, "a") as f:
            for i, res in enumerate(pool.imap_unordered(process, jobs, chunksize=4), 1):
                f.write(json.dumps(res) + "\n")
                if i % 500 == 0:
                    f.flush()
                    print(f"{split}: {i}/{len(jobs)}", flush=True)
        print(f"{split}: done", flush=True)


if __name__ == "__main__":
    main()
