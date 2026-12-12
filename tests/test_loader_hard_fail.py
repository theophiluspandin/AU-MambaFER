"""A missing, empty, unreadable or truncated clip is an error, never a silent black clip
(C2 plan section 7)."""

import cv2
import numpy as np
import pandas as pd
import pytest

from aumambafer.data.cache import build_cache
from aumambafer.data.validate import MissingClipError, check_sources


def _video(path, n=20, size=32):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (size, size))
    rng = np.random.default_rng(0)
    for _ in range(n):
        w.write(rng.integers(30, 255, (size, size, 3), dtype=np.uint8))
    w.release()


def _index(names):
    return pd.DataFrame(
        {"clip_id": names, "path": [f"{n}.avi" for n in names], "label": 0, "group": "g"}
    )


def test_all_present_passes_and_reports_short_clips(tmp_path):
    _video(tmp_path / "a.avi", 20)
    _video(tmp_path / "b.avi", 5)
    rep = check_sources(_index(["a", "b"]), tmp_path, num_frames=16)
    assert rep["n_clips"] == 2 and rep["n_missing"] == 0
    assert rep["n_short"] == 1 and rep["short_ids"] == ["b"]


def test_missing_file_raises(tmp_path):
    _video(tmp_path / "a.avi")
    with pytest.raises(MissingClipError, match="b"):
        check_sources(_index(["a", "b"]), tmp_path, num_frames=16)


def test_empty_and_garbage_files_raise(tmp_path):
    (tmp_path / "e.avi").write_bytes(b"")
    (tmp_path / "g.avi").write_bytes(b"not a video" * 50)
    with pytest.raises(MissingClipError) as exc:
        check_sources(_index(["e", "g"]), tmp_path, num_frames=16)
    assert "e" in str(exc.value) and "g" in str(exc.value)


def test_allow_list_is_logged_not_silent(tmp_path):
    _video(tmp_path / "a.avi")
    rep = check_sources(_index(["a", "b"]), tmp_path, num_frames=16, allow={"b"})
    assert rep["n_missing"] == 1 and rep["allowed"] == ["b"]
    with pytest.raises(MissingClipError):  # allow-listing something else does not help
        check_sources(_index(["a", "b"]), tmp_path, num_frames=16, allow={"zzz"})


def test_cache_build_aborts_on_truncated_clip(tmp_path):
    _video(tmp_path / "ok.avi", 20)
    _video(tmp_path / "cut.avi", 20)
    data = (tmp_path / "cut.avi").read_bytes()
    (tmp_path / "cut.avi").write_bytes(data[: len(data) // 3])
    idx = _index(["ok", "cut"])
    with pytest.raises(MissingClipError, match="cut"):
        build_cache(idx, tmp_path / "cache", 8, 16, False, source_root=tmp_path)
    assert not (tmp_path / "cache" / "index.csv").exists()


def test_cache_build_with_allow_list_records_it(tmp_path):
    _video(tmp_path / "ok.avi", 20)
    _video(tmp_path / "cut.avi", 20)
    data = (tmp_path / "cut.avi").read_bytes()
    (tmp_path / "cut.avi").write_bytes(data[: len(data) // 3])
    m = build_cache(
        _index(["ok", "cut"]),
        tmp_path / "cache",
        8,
        16,
        False,
        source_root=tmp_path,
        allow_missing={"cut"},
    )
    assert m["status"] == "complete" and m["allow_missing"] == ["cut"]
    assert m["clips_with_missing_frames"] == 1


def test_cache_build_counts_short_clips(tmp_path):
    _video(tmp_path / "s.avi", 5)
    m = build_cache(_index(["s"]), tmp_path / "c", 8, 16, False, source_root=tmp_path)
    assert m["clips_shorter_than_T"] == 1
