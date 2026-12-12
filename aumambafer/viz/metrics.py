"""Quantitative checks of an attribution map (doc 15, §4). Heat maps are [S, S], non-negative."""

from __future__ import annotations

import numpy as np
import torch

from ..models.au_prior import FACS_TABLE
from .regions import au_masks, prototype_mask


def facs_alignment(heat: np.ndarray, regions: dict, face: np.ndarray, emotion: str) -> float | None:
    """Share of in-face heat inside the emotion's prototype regions divided by those regions'
    share of the face area. 1.0 = chance, >1 = concentrated on the prototype AUs. None for a
    class without AUs (neutral)."""
    proto = prototype_mask(emotion, regions)
    if proto is None:
        return None
    proto = proto & face
    total = heat[face].sum()
    area = proto.sum() / max(face.sum(), 1)
    if total <= 0 or area <= 0:
        return None
    return float((heat[proto].sum() / total) / area)


def au_importance(heat: np.ndarray, regions: dict, face: np.ndarray) -> dict[str, float]:
    """Mean heat inside each AU's regions relative to the mean in-face heat (1.0 = average)."""
    base = heat[face].mean() if face.any() else heat.mean()
    out = {}
    for au, m in au_masks(regions).items():
        m = m & face
        out[au] = float(heat[m].mean() / max(base, 1e-12)) if m.any() else float("nan")
    return out


def off_face_share(heat: np.ndarray, face: np.ndarray) -> float:
    total = heat.sum()
    return float(heat[~face].sum() / total) if total > 0 else float("nan")


def temporal_stability(maps: np.ndarray) -> float:
    """Mean Pearson correlation between maps of consecutive frames [T, S, S]."""
    flat = maps.reshape(len(maps), -1)
    cs = [np.corrcoef(flat[i], flat[i + 1])[0, 1] for i in range(len(flat) - 1)]
    cs = [c for c in cs if np.isfinite(c)]
    return float(np.mean(cs)) if cs else float("nan")


@torch.no_grad()
def deletion_insertion(
    model, video: torch.Tensor, cam: np.ndarray, target: int, steps: int = 8, seed: int = 0
) -> dict[str, float]:
    """Faithfulness (Petsiuk et al., 2018). Patches are removed (deletion) or revealed (insertion)
    in order of saliency, and in a random order as control; the class probability is recorded.
    Removed patches are set to 0 in normalised space (the dataset mean colour).
    Returns AUCs and the gaps saliency-vs-random (deletion: random - saliency, larger is better;
    insertion: saliency - random, larger is better)."""
    t, g, _ = cam.shape
    s = video.shape[-1]
    p = s // g
    order_sal = np.argsort(-cam.reshape(t, -1), axis=1)
    rng = np.random.default_rng(seed)
    order_rnd = np.stack([rng.permutation(g * g) for _ in range(t)])

    def curve(order: np.ndarray, insertion: bool) -> float:
        probs = []
        for k in np.linspace(0, g * g, steps + 1).astype(int):
            keep = (
                torch.zeros(t, g * g, dtype=torch.bool)
                if insertion
                else torch.ones(t, g * g, dtype=torch.bool)
            )
            idx = torch.from_numpy(order[:, :k])
            keep.scatter_(1, idx, insertion)
            m = keep.reshape(t, 1, g, g).float()
            m = torch.nn.functional.interpolate(m, scale_factor=p, mode="nearest").to(video.device)
            probs.append(float(torch.softmax(model(video * m[None]).logits.float(), -1)[0, target]))
        return float(np.trapz(probs, dx=1.0 / steps))

    d_sal, d_rnd = curve(order_sal, False), curve(order_rnd, False)
    i_sal, i_rnd = curve(order_sal, True), curve(order_rnd, True)
    return {
        "deletion_auc": d_sal,
        "deletion_random_auc": d_rnd,
        "deletion_gap": d_rnd - d_sal,
        "insertion_auc": i_sal,
        "insertion_random_auc": i_rnd,
        "insertion_gap": i_sal - i_rnd,
    }


def prototype_aus(emotion: str) -> tuple[str, ...]:
    return FACS_TABLE.get(emotion, ())
