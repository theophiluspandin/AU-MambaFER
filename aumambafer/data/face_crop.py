"""Clip-level face crop (decision D3: face crop on).

One square box per clip, the median of the per-frame largest-face boxes, so the crop does not
jitter between frames (jitter would be motion that is not in the face, the concern behind C16).
The largest face is the generic multi-face rule; MELD's speaker selector (decision M1) replaces
it in the MELD stage.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

Box = tuple[float, float, float, float]  # x0, y0, x1, y1 in pixels
Detection = tuple[float, Box]  # (score, box)


class MediaPipeDetector:
    """MediaPipe face detection (full-range model) returning pixel boxes for an RGB frame."""

    def __init__(self, min_confidence: float = 0.5, model_selection: int = 1):
        import mediapipe as mp

        self._detector = mp.solutions.face_detection.FaceDetection(
            model_selection=model_selection, min_detection_confidence=min_confidence
        )

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        h, w = frame.shape[:2]
        found = self._detector.process(frame).detections or []
        out = []
        for d in found:
            b = d.location_data.relative_bounding_box
            box = (b.xmin * w, b.ymin * h, (b.xmin + b.width) * w, (b.ymin + b.height) * h)
            out.append((float(d.score[0]), box))
        return out


def _area(det: Detection) -> float:
    x0, y0, x1, y1 = det[1]
    return (x1 - x0) * (y1 - y0)


def clip_box(
    detections: Sequence[Sequence[Detection]], height: int, width: int, margin: float = 1.25
) -> tuple[int, int, int, int] | None:
    """Square box around the median of the per-frame largest faces, enlarged by `margin` and
    shifted inside the frame; None when no frame has a face."""
    largest = [max(dets, key=_area)[1] for dets in detections if dets]
    if not largest:
        return None
    x0, y0, x1, y1 = np.median(np.asarray(largest, dtype=float), axis=0)
    side = min(margin * max(x1 - x0, y1 - y0), height, width)
    left = min(max((x0 + x1 - side) / 2, 0.0), width - side)
    top = min(max((y0 + y1 - side) / 2, 0.0), height - side)
    return round(left), round(top), round(left + side), round(top + side)


def crop_clip(frames: np.ndarray, box: tuple[int, int, int, int] | None, size: int) -> np.ndarray:
    """Crop every frame [T, H, W, 3] to `box` (None: centre square) and resize to size x size."""
    _, h, w = frames.shape[:3]
    if box is None:
        side = min(h, w)
        x0, y0 = (w - side) // 2, (h - side) // 2
        box = (x0, y0, x0 + side, y0 + side)
    x0, y0, x1, y1 = box
    interp = cv2.INTER_AREA if x1 - x0 > size else cv2.INTER_LINEAR
    return np.stack(
        [cv2.resize(f[y0:y1, x0:x1], (size, size), interpolation=interp) for f in frames]
    )
