"""Per-frame facial blendshapes (AU-like coefficients) from MediaPipe Face Landmarker.

Doc 14, P2-A.

One `.npz` per clip in `<cache_root>/<dataset>/au_blendshapes/`:
  blendshapes [N, 52] float16 (MediaPipe order, see BLENDSHAPE_NAMES), valid [N] bool (a face was
  found), fps float, n_frames int. Frames without a face keep zeros and valid=False.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

NUM_BLENDSHAPES = 52

# MediaPipe Face Landmarker blendshape order (index -> name), fixed by the model.
BLENDSHAPE_NAMES = [
    "_neutral",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
]
assert len(BLENDSHAPE_NAMES) == NUM_BLENDSHAPES


def make_landmarker(model_path: str | Path):
    """A MediaPipe Face Landmarker in VIDEO mode (tracking across frames, one face)."""
    from mediapipe.tasks.python import BaseOptions, vision

    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
    )
    return vision.FaceLandmarker.create_from_options(options)


def _scores(result) -> np.ndarray | None:
    if not result.face_blendshapes:
        return None
    cats = result.face_blendshapes[0]
    out = np.zeros(NUM_BLENDSHAPES, np.float32)
    for c in cats:
        out[c.index] = c.score
    return out


def extract_clip(path: str | Path, landmarker_factory: Callable[[], object]) -> dict:
    """Read every frame of a video and return the blendshape sequence (see module docstring)."""
    import mediapipe as mp

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    shapes, valid = [], []
    landmarker = landmarker_factory()  # fresh tracker per clip: VIDEO timestamps restart at 0
    try:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            image = mp.Image(
                image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            )
            s = _scores(landmarker.detect_for_video(image, int(round(1000 * i / fps))))
            shapes.append(np.zeros(NUM_BLENDSHAPES, np.float32) if s is None else s)
            valid.append(s is not None)
            i += 1
    finally:
        cap.release()
        landmarker.close()
    arr = np.stack(shapes) if shapes else np.zeros((0, NUM_BLENDSHAPES), np.float32)
    return {
        "blendshapes": arr.astype(np.float16),
        "valid": np.asarray(valid, bool),
        "fps": float(fps),
        "n_frames": len(shapes),
    }


def save_clip(out_dir: Path, clip_id: str, data: dict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{clip_id}.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(path)  # atomic: an interrupted extraction never leaves a half-written file
    return path


def load_clip(path: str | Path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def sample_sequence(data: dict, length: int) -> tuple[np.ndarray, np.ndarray]:
    """`length` uniformly spaced frames -> (blendshapes [length, 52] float32, valid [length])."""
    n = int(data["n_frames"])
    if n == 0:
        return np.zeros((length, NUM_BLENDSHAPES), np.float32), np.zeros(length, bool)
    idx = np.round(np.linspace(0, n - 1, length)).astype(int)
    return data["blendshapes"][idx].astype(np.float32), data["valid"][idx]


def write_manifest(out_dir: Path, info: dict) -> None:
    (out_dir / "MANIFEST.json").write_text(json.dumps(info, indent=1) + "\n")
