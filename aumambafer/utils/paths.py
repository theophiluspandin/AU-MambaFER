"""Machine-specific locations. Resolution order: environment variable, then `configs/paths.env`
(KEY=VALUE lines, git-ignored, also sourced by the shell scripts through `scripts/env.sh`), then a
default relative to the repository."""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PATHS_FILE = REPO / "configs" / "paths.env"


def _file_values() -> dict[str, str]:
    if not PATHS_FILE.exists():
        return {}
    values = {}
    for line in PATHS_FILE.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = os.path.expandvars(os.path.expanduser(value.strip().strip("\"'")))
    return values


def get(name: str) -> str:
    """Value of one path variable (see `configs/paths.env.example` for the list)."""
    if os.environ.get(name):
        return os.environ[name]
    file_value = _file_values().get(name)
    if file_value:
        return file_value
    root = Path(get("FER_ROOT")) if name != "FER_ROOT" else REPO.parent
    defaults = {
        "FER_ROOT": REPO.parent,
        "FER_DATA_ROOT": root / "dataset" / "Dynamic",
        "FER_RUNS_ROOT": root / "runs",
        "FER_CACHE_ROOT": root / "cache",
        "FER_STATE_DIR": "/tmp/fer-audit/validate",
        "FER_PYTHON": sys.executable,
        "HF_HOME": Path.home() / ".cache" / "huggingface",
        "TMPDIR": "/tmp",
    }
    if name not in defaults:
        raise KeyError(f"unknown path variable {name!r}")
    return str(defaults[name])
