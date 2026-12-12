"""Extract MediaPipe blendshape sequences for every clip of a dataset (doc 14, P2-A). CPU only.

usage: python tools/extract_au_blendshapes.py --videos <dir of .avi> --out <cache dir> \
           --model <face_landmarker.task> [--workers 4] [--limit N]
Resumable: clips with an existing .npz are skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aumambafer.data.au_sequence import (  # noqa: E402
    extract_clip,
    make_landmarker,
    save_clip,
    write_manifest,
)

_ARGS: dict = {}


def _init(model: str, out: str) -> None:
    os.environ.setdefault("GLOG_minloglevel", "2")
    _ARGS.update(model=model, out=Path(out))


def _one(video: str) -> tuple[str, int, float, str]:
    clip_id = Path(video).stem
    try:
        data = extract_clip(video, lambda: make_landmarker(_ARGS["model"]))
        save_clip(_ARGS["out"], clip_id, data)
        return (
            clip_id,
            data["n_frames"],
            float(data["valid"].mean()) if data["n_frames"] else 0.0,
            "",
        )
    except Exception as e:  # noqa: BLE001 - one broken video must not stop the dataset
        return clip_id, 0, 0.0, f"{type(e).__name__}: {e}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    videos = sorted(str(p) for p in Path(args.videos).glob("*.avi"))[: args.limit]
    todo = [v for v in videos if not (out / f"{Path(v).stem}.npz").exists()]
    import mediapipe

    write_manifest(
        out,
        {
            "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "videos": str(args.videos),
            "n_videos": len(videos),
            "model": str(args.model),
            "model_sha256": hashlib.sha256(Path(args.model).read_bytes()).hexdigest(),
            "mediapipe": mediapipe.__version__,
            "format": "blendshapes [N,52] float16, valid [N] bool, fps, n_frames"
            " (see au_sequence.py)",
        },
    )
    print(f"{len(videos)} videos, {len(todo)} to do, {args.workers} workers", flush=True)
    t0, done, errors, low_face = time.time(), 0, [], 0
    with (
        open(out / "extract_log.tsv", "a") as log,
        Pool(args.workers, _init, (args.model, str(out))) as pool,
    ):
        for clip_id, n, face, err in pool.imap_unordered(_one, todo, chunksize=8):
            done += 1
            log.write(f"{clip_id}\t{n}\t{face:.3f}\t{err}\n")
            errors += [clip_id] if err else []
            low_face += face < 0.5
            if done % 500 == 0 or done == len(todo):
                rate = done / (time.time() - t0)
                print(
                    f"{done}/{len(todo)}  {rate:.1f} clips/s"
                    f"  eta {(len(todo) - done) / rate / 60:.0f} min  "
                    f"errors {len(errors)}  face<50% {low_face}",
                    flush=True,
                )
    print(
        f"DONE {done} clips in {(time.time() - t0) / 60:.1f} min;"
        f" errors {len(errors)}: {errors[:10]}"
    )


if __name__ == "__main__":
    main()
