"""Face tracks and the MELD speaker selectors (PLANS/02 §2, decision M1).

Per-frame detections are linked greedily by IoU into tracks. A track is scored for
M1-a (visual speaker heuristic): mouth-motion energy (standard deviation of the lip aperture over
the track) x coverage (fraction of frames with the face) x relative face size, ties broken by
closeness to the frame centre; M1-c is the track with the largest mean face area.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

Box = tuple[float, float, float, float]


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    frames: list[int] = field(default_factory=list)
    boxes: list[Box] = field(default_factory=list)
    aperture: list[float] = field(default_factory=list)  # lip aperture / face height per frame


def link(detections: list[list[Box]], min_iou: float = 0.3, max_gap: int = 5) -> list[Track]:
    """Greedy IoU linking over frames; a track may skip up to `max_gap` frames."""
    tracks: list[Track] = []
    for t, boxes in enumerate(detections):
        free = list(range(len(boxes)))
        alive = [k for k, tr in enumerate(tracks) if t - tr.frames[-1] <= max_gap]
        pairs = sorted(
            ((iou(tracks[k].boxes[-1], boxes[j]), k, j) for k in alive for j in free),
            reverse=True,
        )
        used_t, used_b = set(), set()
        for score, k, j in pairs:
            if score < min_iou or k in used_t or j in used_b:
                continue
            tracks[k].frames.append(t)
            tracks[k].boxes.append(boxes[j])
            used_t.add(k)
            used_b.add(j)
        for j in free:
            if j not in used_b:
                tracks.append(Track([t], [boxes[j]]))
    return tracks


def track_stats(tr: Track, n_frames: int, width: int, height: int) -> dict[str, float]:
    b = np.asarray(tr.boxes, dtype=float)
    area = ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).mean() / (width * height)
    cx, cy = ((b[:, 0] + b[:, 2]) / 2).mean() / width, ((b[:, 1] + b[:, 3]) / 2).mean() / height
    ap = np.asarray([a for a in tr.aperture if np.isfinite(a)], dtype=float)
    return {
        "coverage": len(tr.frames) / max(n_frames, 1),
        "size": float(area),
        "centrality": float(1 - np.hypot(cx - 0.5, cy - 0.5) / np.hypot(0.5, 0.5)),
        "mouth_motion": float(ap.std()) if len(ap) > 1 else 0.0,
    }


def select_m1a(stats: list[dict[str, float]]) -> int | None:
    """Index of the M1-a speaker track (None without tracks)."""
    if not stats:
        return None
    score = [s["mouth_motion"] * s["coverage"] * s["size"] for s in stats]
    return max(range(len(stats)), key=lambda i: (round(score[i], 12), stats[i]["centrality"]))


def select_m1c(stats: list[dict[str, float]]) -> int | None:
    return max(range(len(stats)), key=lambda i: stats[i]["size"]) if stats else None
