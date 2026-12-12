"""FACS Action-Unit prior (thesis §3.6, Table 3-3, Eqs. 3.23-3.27)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

AU_NAMES = (
    "AU1",
    "AU2",
    "AU4",
    "AU5",
    "AU6",
    "AU7",
    "AU9",
    "AU10",
    "AU12",
    "AU15",
    "AU17",
    "AU20",
    "AU23",
    "AU24",
    "AU25",
    "AU26",
    "AU27",
)

# Thesis Table 3-3: Ekman & Friesen (1978) with AU4 for Disgust and AU25/AU26 for Fear (¶259).
# Calm has no AU (decision V-D1: zero row, excluded from the AU-KL term).
FACS_TABLE: dict[str, tuple[str, ...]] = {
    "happy": ("AU6", "AU12"),
    "sad": ("AU1", "AU4", "AU15", "AU17"),
    "neutral": (),
    "angry": ("AU4", "AU7", "AU17", "AU23", "AU24"),
    "surprise": ("AU1", "AU2", "AU5", "AU26", "AU27"),
    "disgust": ("AU4", "AU9", "AU10", "AU17"),
    "fear": ("AU1", "AU2", "AU4", "AU5", "AU20", "AU25", "AU26"),
    "calm": (),
}


def au_matrix(
    classes: Sequence[str],
    au_names: Sequence[str] = AU_NAMES,
    table: Mapping[str, Sequence[str]] | None = None,
) -> torch.Tensor:
    """Binary K_AU [C, A]: row c marks the AUs active for class `classes[c]`."""
    table = {**FACS_TABLE, **(table or {})}
    col = {name: i for i, name in enumerate(au_names)}
    out = torch.zeros(len(classes), len(au_names))
    for row, cls in enumerate(classes):
        if cls not in table:
            raise KeyError(
                f"no FACS AU set for class {cls!r}; add it to model.anchor_head.au_table"
            )
        for au in table[cls]:
            out[row, col[au]] = 1.0
    return out


def jaccard(au: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Pairwise Jaccard similarity of the AU sets (Eq. 3.27), the geometry target J [C, C]."""
    inter = au @ au.T
    size = au.sum(dim=1, keepdim=True)
    return inter / (size + size.T - inter + eps)
