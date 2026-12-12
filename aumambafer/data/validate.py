"""Source-video checks (C2 plan section 7). A listed clip that is missing, empty or unreadable
raises `MissingClipError`; only ids on an explicit allow-list pass, and they are reported."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .cache import count_frames


class MissingClipError(RuntimeError):
    pass


def check_sources(
    index: pd.DataFrame,
    root: str | Path,
    num_frames: int,
    allow: set[str] | frozenset[str] | None = None,
) -> dict[str, Any]:
    """Existence, non-zero size and a container header with at least one frame, per clip.
    Clips with fewer than `num_frames` frames are counted (they repeat the last frame)."""
    root, allow = Path(root), set(allow or ())
    bad, short = [], []
    for cid, rel in zip(index.clip_id, index.path, strict=True):
        p = root / rel
        ok = p.exists() and (p.is_dir() or p.stat().st_size > 0)
        n = count_frames(p) if ok else 0
        if n < 1:
            bad.append(cid)
        elif n < num_frames:
            short.append(cid)
    blocking = sorted(set(bad) - allow)
    if blocking:
        shown = ", ".join(blocking[:10]) + (" ..." if len(blocking) > 10 else "")
        raise MissingClipError(f"{len(blocking)} missing or unreadable clips: {shown}")
    return {
        "n_clips": len(index),
        "n_missing": len(bad),
        "allowed": sorted(set(bad) & allow),
        "n_short": len(short),
        "short_ids": short,
    }
