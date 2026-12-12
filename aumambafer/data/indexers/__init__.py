"""Per-dataset index builders: walk the raw dataset folder and return (index, audit).

The index has one row per clip (clip_id, path relative to the dataset root, label = position in
`dataset_overrides.<dataset>.data.classes`, group = subject / actor / movie id) plus any protocol
columns (fold, split) that tools/make_splits.py uses; the audit is the dataset_audit.json content.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd

from . import cremad, dfew, enterface05, meld, ravdess

Builder = Callable[..., tuple[pd.DataFrame, dict[str, Any]]]
BUILDERS: dict[str, tuple[Builder, tuple[str, ...]]] = {
    "dfew": (dfew.build_index, dfew.CLASSES),
    "enterface05": (enterface05.build_index, enterface05.CLASSES),
    "ravdess": (ravdess.build_index, ravdess.CLASSES),
    "cremad": (cremad.build_index, cremad.CLASSES),
    "meld": (meld.build_index, meld.CLASSES),
}
