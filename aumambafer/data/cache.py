"""Decoded, face-cropped frame cache (fixes C14).

thesis-v1 seeked frame by frame with `cv2 cap.set` on the NTFS data drive (330-1,868 s per
RAVDESS epoch). Here every clip is decoded once, sequentially, and its T uniformly sampled frames
(Eq. 3.2) are stored as RGB uint8 in one memmap `frames.u8` [N, T, S, S, 3], with `index.csv`
(clip order, labels, groups, source frame count, frames lost at a short decode, blank frames
trimmed, face box and the number of frames with a face) and `MANIFEST.json` beside it. Blank
frames (recorder lead-in / lead-out, mean intensity < BLANK_MEAN) at the start or end of a clip are
trimmed before sampling, so they never enter the T frames (e.g. eNTERFACE05 s02_happy_5 starts with
22 all-zero frames). A cache lives in
`<cache root>/<dataset>/T<frames>_<size>[_face]` (`cache_dir`). Building is resumable and refuses
to mix parameters or index files.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from .face_crop import MediaPipeDetector, clip_box, crop_clip
from .sampling import uniform_indices

FORMAT_VERSION = 3  # 2: n_missing, face_frames, box_*, MANIFEST dataset; 3: blank-frame trim
INDEX_COLUMNS = ("clip_id", "path", "label", "group")
BOX_COLUMNS = ("box_x0", "box_y0", "box_x1", "box_y1")
STAT_COLUMNS = ("n_src_frames", "n_missing", "n_trimmed", "n_blank", "face_found", "face_frames")
STAT_COLUMNS += BOX_COLUMNS
BLANK_MEAN = 10.0  # 0-255 scale; real eNTERFACE05 frames have a mean >= 44
IMAGE_EXTS = {".bmp", ".jpeg", ".jpg", ".png"}


def cache_dir(cache_root: str | Path, dataset: str, data: dict[str, Any]) -> Path:
    """Cache folder of `dataset` for a config `data` section (cache/enterface05/T16_224_face)."""
    face = "_face" if data["face_crop"] else ""
    return Path(cache_root) / dataset / f"T{data['num_frames']}_{data['image_size']}{face}"


def read_index(path: str | Path) -> pd.DataFrame:
    """Read an index CSV the way every tool does, so `index_sha256` agrees between them."""
    return pd.read_csv(path, dtype={"clip_id": str, "group": str})


def index_sha256(index: pd.DataFrame) -> str:
    """Identity of an index: split files and caches built from the same index share it."""
    return hashlib.sha256(index.to_csv(index=False).encode()).hexdigest()


def _image_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def count_frames(path: str | Path) -> int:
    path = Path(path)
    if path.is_dir():
        return len(_image_files(path))
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def read_frames(path: str | Path, indices) -> np.ndarray:
    """RGB frames at `indices` (any order, repeats allowed). Videos are read sequentially with
    grab/retrieve, never seeked; frames past the decodable end repeat the last decoded frame."""
    return decode_frames(path, indices)[0]


def decode_frames(path: str | Path, indices) -> tuple[np.ndarray, int]:
    """`read_frames` plus the number of `indices` past the decodable end (header frame count
    larger than the decodable stream), which were filled with the last decoded frame."""
    path, wanted = Path(path), set(int(i) for i in indices)
    got: dict[int, np.ndarray] = {}
    if path.is_dir():
        files = _image_files(path)
        for i in wanted:
            got[i] = cv2.imread(str(files[i]), cv2.IMREAD_COLOR)
    else:
        cap = cv2.VideoCapture(str(path))
        for i in range(max(wanted) + 1):
            if not cap.grab():
                break
            if i in wanted:
                got[i] = cap.retrieve()[1]
        cap.release()
    if not got:
        raise OSError(f"cannot decode any frame of {path}")
    last = got[max(got)]
    frames = [cv2.cvtColor(got.get(int(i), last), cv2.COLOR_BGR2RGB) for i in indices]
    return np.stack(frames), sum(int(i) not in got for i in indices)


_DETECTOR: MediaPipeDetector | None = None


def frame_means(path: str | Path) -> np.ndarray:
    """Mean intensity of every frame, read sequentially (used only for clips with blank frames)."""
    path = Path(path)
    if path.is_dir():
        return np.array([cv2.imread(str(f), cv2.IMREAD_COLOR).mean() for f in _image_files(path)])
    cap, means = cv2.VideoCapture(str(path)), []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        means.append(frame.mean())
    cap.release()
    return np.array(means)


def _blank(frames: np.ndarray) -> np.ndarray:
    return frames.reshape(len(frames), -1).mean(1) < BLANK_MEAN


def _sample(path: str, num_frames: int) -> tuple[np.ndarray, int, int, int]:
    """Eq. 3.2 sampling over the clip without its leading / trailing blank frames.
    Returns (frames, n_src, n_missing, n_trimmed). Sampled indices always include the first and
    last frame, so a blank lead-in or lead-out is always seen in the first pass."""
    n_src = count_frames(path)
    frames, n_missing = decode_frames(path, uniform_indices(max(n_src, 1), num_frames))
    blank = _blank(frames)
    if not (blank[0] or blank[-1]) or blank.all():
        return frames, n_src, n_missing, 0
    content = np.flatnonzero(frame_means(path) >= BLANK_MEAN)
    first, last = int(content[0]), int(content[-1])
    idx = first + uniform_indices(last - first + 1, num_frames)
    frames, n_missing = decode_frames(path, idx)
    return frames, n_src, n_missing, n_src - (last - first + 1)


def _process_clip(path: str, num_frames: int, image_size: int, face_crop: bool):
    """Decode, sample, crop and resize one clip -> (frames [T, S, S, 3], stats), stats in the
    order of STAT_COLUMNS; -1 where not applicable."""
    global _DETECTOR
    frames, n_src, n_missing, n_trimmed = _sample(path, num_frames)
    box, found, with_face = None, -1, -1  # -1: face crop not requested
    if face_crop:
        if _DETECTOR is None:
            _DETECTOR = MediaPipeDetector()
        detections = [_DETECTOR(f) for f in frames]
        box = clip_box(detections, *frames.shape[1:3])
        found, with_face = int(box is not None), sum(bool(d) for d in detections)
    n_blank = int(_blank(frames).sum())
    stats = [n_src, n_missing, n_trimmed, n_blank, found, with_face, *(box or (-1, -1, -1, -1))]
    return crop_clip(frames, box, image_size), stats


def build_cache(
    index: pd.DataFrame,
    out_dir: str | Path,
    num_frames: int,
    image_size: int,
    face_crop: bool,
    source_root: str | Path | None = None,
    workers: int = 1,
    dataset: str | None = None,
    allow_missing: set[str] | None = None,
) -> dict[str, Any]:
    """Build (or resume) the cache for `index` (columns clip_id, path, label, group; paths relative
    to `source_root`). Returns the manifest. A clip that is missing or unreadable, or whose
    decodable stream is shorter than its header (n_missing > 0), aborts the build with
    `MissingClipError` unless its id is in `allow_missing`; allowed ids go in the manifest."""
    from .validate import MissingClipError, check_sources

    missing = [c for c in INDEX_COLUMNS if c not in index.columns]
    if missing or index.clip_id.duplicated().any():
        raise ValueError(
            f"index needs unique clip_id and columns {INDEX_COLUMNS}; missing {missing}"
        )
    allow = set(allow_missing or ())
    check_sources(index, source_root or Path(), num_frames, allow)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    params = {
        "format_version": FORMAT_VERSION,
        "num_frames": num_frames,
        "image_size": image_size,
        "face_crop": face_crop,
        "sampling": "uniform, Eq. 3.2",
        "trim_blank_below": BLANK_MEAN,
    }
    shape = [len(index), num_frames, image_size, image_size, 3]
    manifest_path, state_path = out / "MANIFEST.json", out / "state.npz"
    manifest = {
        "dataset": dataset,
        "params": params,
        "index_sha256": index_sha256(index),
        "num_clips": len(index),
        "shape": shape,
        "dtype": "uint8",
        "layout": "N, T, H, W, RGB",
    }
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        for key, value in params.items():
            if old["params"].get(key) != value:
                raise ValueError(
                    f"{out} was built with {key}={old['params'].get(key)!r}, not {value!r}"
                )
        if old["index_sha256"] != manifest["index_sha256"]:
            raise ValueError(f"{out} was built from a different index")
        manifest = old
    else:
        manifest.update(status="building", created=datetime.now().isoformat(timespec="seconds"))
        manifest_path.write_text(json.dumps(manifest, indent=1))

    mode = "r+" if (out / "frames.u8").exists() else "w+"
    frames = np.memmap(out / "frames.u8", dtype=np.uint8, mode=mode, shape=tuple(shape))
    if state_path.exists():
        state = dict(np.load(state_path))
    else:
        stats = np.full((len(index), len(STAT_COLUMNS)), -1)
        state = {"done": np.zeros(len(index), bool), "stats": stats}
    root = Path(source_root) if source_root else Path()
    todo = np.flatnonzero(~state["done"])
    paths = [str(root / p) for p in index.path.iloc[todo]]
    work = partial(_process_clip, num_frames=num_frames, image_size=image_size, face_crop=face_crop)
    pool = ProcessPoolExecutor(workers) if workers > 1 else None
    try:
        results = pool.map(work, paths, chunksize=4) if pool else map(work, paths)
        for n, (row, (clip, stats)) in enumerate(zip(todo, results, strict=True)):
            frames[row] = clip
            state["stats"][row] = stats
            state["done"][row] = True
            if n % 256 == 255:  # checkpoint progress for resuming
                frames.flush()
                np.savez(state_path, **state)
    finally:
        if pool:
            pool.shutdown()
    frames.flush()
    np.savez(state_path, **state)

    out_index = index.assign(**dict(zip(STAT_COLUMNS, state["stats"].T, strict=True)))
    lost = sorted(set(out_index.clip_id[out_index.n_missing > 0]) - allow)
    if lost:
        shown = ", ".join(lost[:10]) + (" ..." if len(lost) > 10 else "")
        raise MissingClipError(f"{len(lost)} clips with undecodable frames: {shown}")
    out_index.to_csv(out / "index.csv", index=False)
    manifest.update(
        status="complete",
        completed=datetime.now().isoformat(timespec="seconds"),
        faces_found=int((out_index.face_found == 1).sum()),
        clips_with_missing_frames=int((out_index.n_missing > 0).sum()),
        allow_missing=sorted(allow),
        clips_shorter_than_T=int((out_index.n_src_frames < num_frames).sum()),
        clips_trimmed=int((out_index.n_trimmed > 0).sum()),
        clips_with_blank_frames=int((out_index.n_blank > 0).sum()),
    )
    manifest_path.write_text(json.dumps(manifest, indent=1))
    return manifest


class ClipCache:
    """Read-only view of a built cache. The memmap opens lazily, so the object pickles cheaply
    into DataLoader workers."""

    def __init__(self, cache_dir: str | Path):
        self.dir = Path(cache_dir)
        self.manifest = json.loads((self.dir / "MANIFEST.json").read_text())
        if self.manifest.get("status") != "complete":
            raise ValueError(f"cache {self.dir} is not complete")
        self.index = read_index(self.dir / "index.csv")
        self._row = {cid: i for i, cid in enumerate(self.index.clip_id)}
        self._frames = None

    @property
    def frames(self) -> np.memmap:
        if self._frames is None:
            self._frames = np.memmap(
                self.dir / "frames.u8",
                dtype=np.uint8,
                mode="r",
                shape=tuple(self.manifest["shape"]),
            )
        return self._frames

    def __getstate__(self):
        return {**self.__dict__, "_frames": None}

    def row(self, clip_id: str) -> int:
        return self._row[clip_id]

    def rows(self, clip_ids) -> np.ndarray:
        return np.array([self._row[c] for c in clip_ids], dtype=np.int64)
