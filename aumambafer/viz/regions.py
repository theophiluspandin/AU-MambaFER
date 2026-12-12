"""Facial regions for each Action Unit, built from MediaPipe Face Mesh landmarks (doc 15, §2).

A region is the convex hull of a fixed set of landmark indices (canonical 468-point mesh),
slightly dilated. Each AU maps to one or more regions where FACS locates its visible movement.
The tables are fixed so that every model is measured against the same anatomy.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..models.au_prior import AU_NAMES, FACS_TABLE

# Landmark index groups of the MediaPipe canonical face mesh (subject's left = image right).
REGION_LANDMARKS: dict[str, tuple[int, ...]] = {
    "inner_brows": (107, 66, 105, 55, 65, 336, 296, 334, 285, 295),
    "outer_brows": (70, 63, 46, 53, 52, 300, 293, 276, 283, 282),
    "glabella": (9, 8, 168, 107, 336, 55, 285, 193, 417),
    "upper_lids": (159, 158, 157, 160, 161, 386, 385, 384, 387, 388, 27, 28, 29, 257, 258, 259),
    "lower_lids": (145, 153, 154, 144, 163, 374, 380, 381, 373, 390, 23, 22, 24, 253, 252, 254),
    "cheeks": (50, 101, 118, 117, 123, 147, 187, 205, 280, 330, 347, 346, 352, 376, 411, 425),
    "nose": (6, 197, 195, 5, 4, 48, 278, 49, 279, 129, 358, 98, 327),
    "upper_lip": (0, 37, 39, 40, 185, 267, 269, 270, 409, 13, 82, 81, 312, 311),
    "lip_corners": (61, 146, 91, 185, 40, 291, 375, 321, 409, 270),
    "lower_lip": (17, 84, 181, 314, 405, 14, 87, 178, 317, 402),
    "chin": (152, 148, 176, 149, 377, 400, 378, 175, 199, 200, 18, 83, 313),
    "jaw": (172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 58, 132, 361),
}

# Where each AU's movement is visible (FACS manual descriptions).
AU_REGIONS: dict[str, tuple[str, ...]] = {
    "AU1": ("inner_brows",),
    "AU2": ("outer_brows",),
    "AU4": ("glabella", "inner_brows"),
    "AU5": ("upper_lids",),
    "AU6": ("cheeks", "lower_lids"),
    "AU7": ("lower_lids",),
    "AU9": ("nose", "glabella"),
    "AU10": ("upper_lip",),
    "AU12": ("lip_corners", "cheeks"),
    "AU15": ("lip_corners",),
    "AU17": ("chin",),
    "AU20": ("lip_corners",),
    "AU23": ("upper_lip", "lower_lip"),
    "AU24": ("upper_lip", "lower_lip"),
    "AU25": ("upper_lip", "lower_lip"),
    "AU26": ("jaw", "lower_lip"),
    "AU27": ("jaw", "lower_lip"),
}
assert set(AU_REGIONS) == set(AU_NAMES), "every model AU needs a region"

# Plain-language names for figures and the website.
AU_LABELS: dict[str, str] = {
    "AU1": "inner brow raiser",
    "AU2": "outer brow raiser",
    "AU4": "brow lowerer",
    "AU5": "upper lid raiser",
    "AU6": "cheek raiser",
    "AU7": "lid tightener",
    "AU9": "nose wrinkler",
    "AU10": "upper lip raiser",
    "AU12": "lip corner puller",
    "AU15": "lip corner depressor",
    "AU17": "chin raiser",
    "AU20": "lip stretcher",
    "AU23": "lip tightener",
    "AU24": "lip pressor",
    "AU25": "lips part",
    "AU26": "jaw drop",
    "AU27": "mouth stretch",
}


def region_masks(landmarks_xy: np.ndarray, size: int, dilate_px: int = 3) -> dict[str, np.ndarray]:
    """Boolean masks [size, size] per region from landmarks in pixel coordinates [N, 2]."""
    kernel = np.ones((2 * dilate_px + 1, 2 * dilate_px + 1), np.uint8) if dilate_px else None
    out = {}
    for name, idx in REGION_LANDMARKS.items():
        pts = np.round(landmarks_xy[list(idx)]).astype(np.int32)
        m = np.zeros((size, size), np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull(pts), 1)
        if kernel is not None:
            m = cv2.dilate(m, kernel)
        out[name] = m.astype(bool)
    return out


def face_hull(landmarks_xy: np.ndarray, size: int) -> np.ndarray:
    m = np.zeros((size, size), np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(np.round(landmarks_xy).astype(np.int32)), 1)
    return m.astype(bool)


def au_masks(regions: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Mask per AU = union of its regions."""
    return {au: np.logical_or.reduce([regions[r] for r in rs]) for au, rs in AU_REGIONS.items()}


def prototype_mask(emotion: str, regions: dict[str, np.ndarray]) -> np.ndarray | None:
    """Union of the regions of the emotion's FACS prototype AUs; None for classes with no AU."""
    aus = FACS_TABLE.get(emotion, ())
    if not aus:
        return None
    return np.logical_or.reduce([regions[r] for au in aus for r in AU_REGIONS[au]])
