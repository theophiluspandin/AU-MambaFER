"""Face Mesh landmarks for one RGB frame (MediaPipe Face Landmarker, IMAGE mode)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..utils import paths

DEFAULT_MODEL = Path(paths.get("FER_ROOT")) / "pretrained" / "mediapipe" / "face_landmarker.task"


class LandmarkDetector:
    def __init__(self, model_path: str | Path = DEFAULT_MODEL):
        from mediapipe.tasks.python import BaseOptions, vision

        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
        )
        self._lm = vision.FaceLandmarker.create_from_options(opts)

    def __call__(self, frame_rgb: np.ndarray) -> np.ndarray | None:
        """Pixel coordinates [478, 2] of the first face, or None."""
        import mediapipe as mp

        h, w = frame_rgb.shape[:2]
        res = self._lm.detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_rgb))
        )
        if not res.face_landmarks:
            return None
        return np.array([(p.x * w, p.y * h) for p in res.face_landmarks[0]], np.float32)

    def close(self) -> None:
        self._lm.close()
