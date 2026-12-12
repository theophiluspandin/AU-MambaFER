"""Build the decoded, face-cropped frame cache of one dataset (C14).

Input is the dataset's index CSV (tools/build_index.py), one row per clip: clip_id, path
(relative to --source-root), label (position in the config's class list), group (subject / actor /
movie id, empty if unknown) and the protocol columns that tools/make_splits.py uses (fold, split).
Frames, size and face crop come from the config so the cache always matches the runs that read
it; the cache folder is <cache-root>/<dataset>/T<frames>_<size>[_face] (e.g. T16_224_face).
Building resumes after an interruption. With a face crop it also writes qc_face_crops.png
(60 random crops) and qc_detection_failures.csv into the cache folder; for clips with a face in
fewer than T frames, `crop_face_frames` counts the frames in which a second detector pass
(short-range model) finds the face inside the cached crop.

Example (from the FER folder; keep TMPDIR off the root disk):
    TMPDIR=cache/tmp python github/tools/prepare_dataset.py --config github/configs/pilot.yaml \\
        --dataset enterface05 --index cache/enterface05/dataset_index.csv \\
        --source-root dataset/eNTERFACE05/repo/datasets/enterface_db --workers 8
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import cv2  # noqa: E402

from aumambafer.data.cache import ClipCache, build_cache, cache_dir, read_index  # noqa: E402
from aumambafer.data.face_crop import MediaPipeDetector  # noqa: E402
from aumambafer.data.qc import contact_sheet, detection_failures, faces_in_crops  # noqa: E402
from aumambafer.utils.config import DATASETS, load_config  # noqa: E402

FREE_MARGIN = 10e9  # keep 10 GB free on the cache drive


def enough_space(need: float, free: float) -> bool:
    """True if writing `need` bytes leaves 10 GB free, or 10% of `free` on small disks."""
    return need <= free - min(FREE_MARGIN, 0.1 * free)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--index", required=True, help="index CSV of the dataset")
    p.add_argument("--source-root", required=True, help="folder the index paths are relative to")
    p.add_argument("--cache-root", default="cache")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--qc-seed", type=int, default=0, help="which clips the contact sheet shows")
    return p.parse_args(argv)


def write_qc(out: Path, classes: list[str], num_frames: int, seed: int) -> int:
    """Contact sheet + failure table; returns the number of clips in the table."""
    cache = ClipCache(out)
    cv2.imwrite(str(out / "qc_face_crops.png"), contact_sheet(cache, classes, n=60, seed=seed))
    failures = detection_failures(cache.index, num_frames)
    partial = failures.clip_id[failures.face_found >= 0]  # face-crop clips only
    crop = faces_in_crops(cache, partial, MediaPipeDetector(model_selection=0))
    failures["crop_face_frames"] = failures.clip_id.map(crop).fillna(-1).astype(int)
    failures.to_csv(out / "qc_detection_failures.csv", index=False)
    return len(failures)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    d = load_config(args.config, args.dataset)["data"]
    index = read_index(args.index)
    out = cache_dir(args.cache_root, args.dataset, d)
    out.mkdir(parents=True, exist_ok=True)
    need = len(index) * d["num_frames"] * d["image_size"] ** 2 * 3
    have = 0 if (out / "frames.u8").exists() else need
    free = shutil.disk_usage(out).free
    if not enough_space(have, free):
        raise SystemExit(f"cache needs {need / 1e9:.1f} GB; {free / 1e9:.1f} GB free on {out}")
    print(f"{args.dataset}: {len(index)} clips -> {out} ({need / 1e9:.1f} GB)", flush=True)
    manifest = build_cache(
        index,
        out,
        d["num_frames"],
        d["image_size"],
        d["face_crop"],
        source_root=args.source_root,
        workers=args.workers,
        dataset=args.dataset,
    )
    print(f"done: {manifest['num_clips']} clips, faces found in {manifest['faces_found']}")
    if d["face_crop"]:
        n = write_qc(out, d["classes"], d["num_frames"], args.qc_seed)
        print(f"qc: qc_face_crops.png, qc_detection_failures.csv ({n} clips) in {out}")
    return manifest


if __name__ == "__main__":
    main()
