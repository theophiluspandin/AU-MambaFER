"""Figures for visual validation (doc 15, §6). Matplotlib, Agg backend, PNG output."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..models.au_prior import AU_NAMES, FACS_TABLE  # noqa: E402
from .regions import AU_LABELS, REGION_LANDMARKS  # noqa: E402

REGION_COLORS = dict(zip(REGION_LANDMARKS, plt.get_cmap("tab20").colors, strict=False))
PROTO_COLOR, OTHER_COLOR = "#c0392b", "#9aa5b1"


def face_only(heat: np.ndarray, face: np.ndarray | None) -> np.ndarray:
    """Display only: heat outside the face hull set to 0, same colour scale (no renormalisation,
    which would make the face look hotter than it is). Metrics always use the full map."""
    return heat if face is None else np.where(face, heat, 0.0)


def _overlay(ax, frame, heat, title):
    ax.imshow(frame)
    ax.imshow(heat, cmap="inferno", alpha=0.45, vmin=0, vmax=1)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def apex_panel(
    frame,
    landmarks,
    regions,
    heat,
    au_imp,
    true_cls,
    pred_cls,
    prob,
    alignment,
    save: Path,
    face: np.ndarray | None = None,
    off_face: float | None = None,
):
    """face given: heat shown on the face only, with the hidden share stated in the title."""
    """frame | landmarks + AU regions | heat overlay | AU importance bars (prototype AUs in red)."""
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9), gridspec_kw={"width_ratios": [1, 1, 1, 1.6]})
    axes[0].imshow(frame)
    axes[0].set_title(f"apex frame · true: {true_cls}", fontsize=9)
    axes[0].axis("off")
    axes[1].imshow(frame)
    for name, m in regions.items():
        axes[1].contour(m, levels=[0.5], colors=[REGION_COLORS[name]], linewidths=1.2)
    if landmarks is not None:
        axes[1].scatter(landmarks[:, 0], landmarks[:, 1], s=0.6, c="#ffffff", alpha=0.6)
    axes[1].set_title("landmarks and AU regions", fontsize=9)
    axes[1].axis("off")
    al = "n/a" if alignment is None else f"{alignment:.2f}× chance"
    if face is not None and off_face is not None:
        shown = f"face only; {100 * off_face:.0f}% of attention outside (hidden)"
    else:
        shown = "full map"
    _overlay(
        axes[2],
        frame,
        face_only(heat, face),
        f"Grad-CAM · pred: {pred_cls} ({100 * prob:.0f}%)\n{shown} · FACS {al}",
    )
    proto = set(FACS_TABLE.get(true_cls, ()))
    vals = [au_imp.get(a, np.nan) for a in AU_NAMES]
    colors = [PROTO_COLOR if a in proto else OTHER_COLOR for a in AU_NAMES]
    ax = axes[3]
    ax.barh(range(len(AU_NAMES)), vals, color=colors)
    ax.axvline(1.0, color="#333", lw=0.8, ls="--")
    ax.set_yticks(range(len(AU_NAMES)))
    ax.set_yticklabels([f"{a} {AU_LABELS[a]}" for a in AU_NAMES], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("relative attention (1 = face average)", fontsize=8)
    ax.set_title(f"AU regions · red = FACS prototype of '{true_cls}'", fontsize=9)
    fig.tight_layout()
    fig.savefig(save, dpi=130)
    plt.close(fig)


def clip_strip(frames, heats, apex, frame_mass, save: Path, title: str = "", faces=None):
    """All frames with heat overlays and the temporal weights underneath. faces: per-frame face
    masks (or None entries) for the face-only display."""
    t = len(frames)
    fig = plt.figure(figsize=(1.25 * t, 3.2))
    gs = fig.add_gridspec(2, t, height_ratios=[1.3, 1])
    for i in range(t):
        ax = fig.add_subplot(gs[0, i])
        face = None if faces is None else faces[i]
        _overlay(ax, frames[i], face_only(heats[i], face), str(i + 1))
    ax = fig.add_subplot(gs[1, :])
    x = np.arange(1, t + 1)
    ax.plot(x, frame_mass, marker="o", ms=3, label="Grad-CAM mass per frame")
    if apex is not None:
        ax.plot(x, apex, marker="s", ms=3, label="model apex weight α_t")
    ax.set_xlim(0.5, t + 0.5)
    ax.set_xticks(x)
    ax.set_xlabel("frame")
    ax.legend(fontsize=8, loc="upper left")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(save, dpi=110)
    plt.close(fig)


def class_matrix(classes, mean_importance: np.ndarray, save: Path):
    """Left: FACS prototype matrix (theory).

    Right: mean AU-region importance per true class (model)."""
    facs = np.array(
        [[1.0 if a in FACS_TABLE.get(c, ()) else 0.0 for a in AU_NAMES] for c in classes]
    )
    fig, axes = plt.subplots(1, 2, figsize=(14, 0.55 * len(classes) + 2.2))
    for ax, mat, title, cmap in (
        (axes[0], facs, "FACS prototype AUs (theory, model prior)", "Greys"),
        (axes[1], mean_importance, "mean relative attention per AU region (model)", "inferno"),
    ):
        im = ax.imshow(mat, cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(AU_NAMES)))
        ax.set_xticklabels(AU_NAMES, rotation=60, fontsize=8)
        ax.set_yticks(range(len(classes)))
        ax.set_yticklabels(classes, fontsize=9)
        ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(save, dpi=130)
    plt.close(fig)
