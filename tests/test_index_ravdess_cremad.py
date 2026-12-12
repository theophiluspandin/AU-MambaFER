"""RAVDESS (PLANS/04 §3) and CREMA-D (PLANS/03 §5) indexers: one copy per RAVDESS take (the
audio-video duplicate that leaked thesis-v1 is dropped), speech only, sex-balanced
actor-independent folds, CREMA-D exclusion R11."""

from collections import Counter

import cv2
import numpy as np
import pandas as pd

from aumambafer.data.indexers.actor_folds import sex_balanced_folds
from aumambafer.data.indexers.cremad import build_index as cremad_index
from aumambafer.data.indexers.ravdess import build_index as ravdess_index


def _video(path, ext_fourcc="mp4v"):
    path.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*ext_fourcc), 25, (32, 32))
    for i in range(4):
        w.write(np.full((32, 32, 3), 40 * i, np.uint8))
    w.release()


def test_sex_balanced_folds_are_actor_disjoint_and_balanced():
    sex = {f"a{i}": "m" if i % 2 else "f" for i in range(1, 25)}
    folds = sex_balanced_folds(sex, 6)
    assert sorted(folds) == sorted(sex)
    for k in range(1, 7):
        members = [a for a, f in folds.items() if f == k]
        assert Counter(sex[a] for a in members) == {"m": 2, "f": 2}
    assert folds == sex_balanced_folds(sex, 6)  # fixed seed


def test_ravdess_keeps_one_speech_copy_per_take(tmp_path):
    for actor in range(1, 13):
        for modality in ("01", "02"):
            for vocal in ("01", "02"):
                _video(tmp_path / f"A{actor}" / f"{modality}-{vocal}-03-01-01-01-{actor:02d}.mp4")
    index, audit = ravdess_index(tmp_path)
    assert len(index) == 12 and index.clip_id.str.startswith("02-01-").all()
    assert index.label.eq(2).all()  # code 03 = happy
    assert sum(audit["skipped"].values()) == 36
    assert index.groupby("fold").group.nunique().eq(2).all()  # 12 actors over 6 folds


def test_cremad_excludes_r11_and_reads_sex(tmp_path):
    rows = []
    for i, actor in enumerate(range(1001, 1011)):
        rows.append((str(actor), 30, "Male" if i % 2 else "Female", "x", "y"))
        for emo in ("HAP", "DIS", "NEU"):
            _video(tmp_path / "VideoFlash" / f"{actor}_IEO_{emo}_XX.flv", "FLV1")
    _video(tmp_path / "VideoFlash" / "1076_MTI_NEU_XX.flv", "FLV1")
    pd.DataFrame(rows, columns=["ActorID", "Age", "Sex", "Race", "Ethnicity"]).to_csv(
        tmp_path / "VideoDemographics.csv", index=False
    )
    index, audit = cremad_index(tmp_path)
    assert "1076_MTI_NEU_XX" not in set(index.clip_id) and len(index) == 30
    assert sorted(index.label.unique()) == [0, 2, 4]
    assert index.groupby("fold").group.nunique().eq(2).all()
