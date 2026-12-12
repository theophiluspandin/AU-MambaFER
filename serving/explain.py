"""On-demand explanation for the demo (doc 15, §7): Grad-CAM at the apex frame, MediaPipe face
regions, the three most attended regions with the Action Units that act there, and their match
with the FACS prototype of the predicted emotion. Built in memory; nothing is stored.

Regions, not single AUs, are ranked: several AUs move the same region (lip corners: AU12, AU15,
AU20), so a heatmap cannot tell them apart."""

from __future__ import annotations

import base64
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from aumambafer.models.au_prior import FACS_TABLE
from aumambafer.viz import metrics
from aumambafer.viz.gradcam import attribute, upsample
from aumambafer.viz.regions import AU_LABELS, AU_REGIONS, face_hull, region_masks

_DETECTOR = None
LANDMARKER = os.environ.get("DEMO_LANDMARKER", "/fer/pretrained/mediapipe/face_landmarker.task")
NOTE = (
    "The heatmap shows which parts of the image the model's score reacts to. It is not proof of "
    "what a person feels."
)
REGION_LABELS = {
    "inner_brows": "inner brows",
    "outer_brows": "outer brows",
    "glabella": "between the brows",
    "upper_lids": "upper eyelids",
    "lower_lids": "lower eyelids",
    "cheeks": "cheeks",
    "nose": "nose",
    "upper_lip": "upper lip",
    "lip_corners": "lip corners",
    "lower_lip": "lower lip",
    "chin": "chin",
    "jaw": "jaw",
}


def _detector():
    global _DETECTOR
    if _DETECTOR is None:
        if not Path(LANDMARKER).exists():
            _DETECTOR = False
        else:
            from aumambafer.viz.landmarks import LandmarkDetector

            _DETECTOR = LandmarkDetector(LANDMARKER)
    return _DETECTOR or None


def _png(img_rgb: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


def _overlay(frame: np.ndarray, heat: np.ndarray, regions: dict | None, top: list[str]):
    """heat may already be face-only (display); the colour scale is never renormalised."""
    color = cv2.applyColorMap((255 * np.clip(heat, 0, 1)).astype(np.uint8), cv2.COLORMAP_INFERNO)
    out = cv2.addWeighted(frame, 0.55, cv2.cvtColor(color, cv2.COLOR_BGR2RGB), 0.45, 0)
    if regions:
        for name in top:
            m = regions[name].astype(np.uint8)
            contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, (80, 255, 120), 1)
    return cv2.resize(out, (336, 336), interpolation=cv2.INTER_LINEAR)


def _top_regions(heat: np.ndarray, regions: dict, face: np.ndarray, pred: str) -> list[dict]:
    base = max(float(heat[face].mean()), 1e-12)
    imp = {r: float(heat[m & face].mean() / base) for r, m in regions.items() if (m & face).any()}
    proto = set(FACS_TABLE.get(pred, ()))
    return [
        {
            "region": r,
            "name": REGION_LABELS[r],
            "attention": round(imp[r], 2),
            "aus": [
                {"au": a, "name": AU_LABELS[a], "in_prototype": a in proto}
                for a, rs in AU_REGIONS.items()
                if r in rs
            ],
        }
        for r in sorted(imp, key=lambda r: -imp[r])[:3]
    ]


def explain_clip(model, video: torch.Tensor, clip: np.ndarray, classes: list[str], device: str):
    """video [1, T, 3, S, S] normalised; clip [T, S, S, 3] uint8 (same frames, unnormalised)."""
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        att = attribute(model, video, rollout=False)
    size = clip.shape[1]
    heat = upsample(att.gradcam, size)
    apex = int(np.argmax(att.apex if att.apex is not None else att.frame_mass))
    pred = classes[att.target]
    det = _detector()
    lm = det(clip[apex]) if det else None
    regions = face = alignment = on_face = None
    top: list[dict] = []
    if lm is not None:
        h = heat[apex]
        regions, face = region_masks(lm, size), face_hull(lm, size)
        top = _top_regions(h, regions, face, pred)
        alignment = metrics.facs_alignment(h, regions, face, pred)
        on_face = 1.0 - metrics.off_face_share(h, face)
    timeline = att.apex if att.apex is not None else att.frame_mass
    return {
        "label": pred,
        "probability": round(float(att.probs[att.target]), 3),
        # face-only display by default (owner request); the full map is sent too
        "image": _png(
            _overlay(
                clip[apex],
                heat[apex] if face is None else np.where(face, heat[apex], 0.0),
                regions,
                [t["region"] for t in top],
            )
        ),
        "image_full": _png(_overlay(clip[apex], heat[apex], regions, [t["region"] for t in top])),
        "apex_frame": apex + 1,
        "timeline": [round(float(x), 3) for x in timeline],
        "top_regions": top,
        "on_face_share": None if on_face is None else round(on_face, 2),
        "prototype_aus": [{"au": a, "name": AU_LABELS[a]} for a in FACS_TABLE.get(pred, ())],
        "facs_alignment": None if alignment is None else round(alignment, 2),
        "face_found": lm is not None,
        "note": NOTE,
    }
