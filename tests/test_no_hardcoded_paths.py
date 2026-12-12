"""Code outside archive/ must not contain machine-specific absolute paths.

Use aumambafer.utils.paths instead."""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_USER = "cihci"  # split so this file does not match its own search
PATTERN = re.compile(rf"/media/{_USER}|/home/{_USER}|/mnt/theo|[A-Z]:\\\\")
SUFFIXES = {".py", ".sh", ".yaml", ".yml"}
SKIP_DIRS = {"archive", ".git", "results", "notebooks", "ops"}  # ops/ = this server's runbook


def test_no_machine_specific_paths():
    hits = []
    for path in REPO.rglob("*"):
        if path.suffix not in SUFFIXES or SKIP_DIRS & set(path.relative_to(REPO).parts):
            continue
        if path.name == Path(__file__).name:
            continue
        for n, line in enumerate(path.read_text(errors="ignore").splitlines(), 1):
            if PATTERN.search(line):
                hits.append(f"{path.relative_to(REPO)}:{n}: {line.strip()[:120]}")
    assert not hits, "machine-specific paths found:\n" + "\n".join(hits)


def test_paths_resolution_order(tmp_path, monkeypatch):
    from aumambafer.utils import paths

    monkeypatch.setattr(paths, "PATHS_FILE", tmp_path / "paths.env")
    monkeypatch.delenv("FER_ROOT", raising=False)
    monkeypatch.delenv("FER_RUNS_ROOT", raising=False)
    assert paths.get("FER_ROOT") == str(paths.REPO.parent)
    (tmp_path / "paths.env").write_text("# comment\nFER_ROOT=/data/fer\n")
    assert paths.get("FER_ROOT") == "/data/fer"
    assert paths.get("FER_RUNS_ROOT") == "/data/fer/runs"
    monkeypatch.setenv("FER_ROOT", "/env/fer")
    assert paths.get("FER_ROOT") == "/env/fer"
