"""eNTERFACE'05 index builder (PLANS/01 §0.1, §2.1) on a synthetic folder tree with the real
naming quirks: label from the emotion folder, subject from the `subject N` folder (subject 11's
files are named s12_*), subject 6 excluded, Thumbs.db ignored, quirks and gaps logged."""

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from aumambafer.data.cache import build_cache, index_sha256, read_index
from aumambafer.data.indexers import BUILDERS
from aumambafer.data.indexers.enterface05 import CLASSES, build_index, name_quirks
from aumambafer.utils.config import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"

FILES = [
    "subject 1/happiness/sentence 1/s1_ha_1.avi",
    "subject 1/happiness/sentence 2/s1_ha_2.avi",
    "subject 1/anger/sentence 1/s1_an_1.avi",
    "subject 3/fear/sentence 4/s_3_fe_4.avi",
    "subject 6/fear/s6_fe.avi",
    "subject 11/sadness/sentence 2/s12_sa_2.avi",
    "subject 12/sadness/sentence 2/s12_sa_2.avi",
    "subject 16/surprise/sentence 3/s16_su_3avi.avi",
    "subject 20/disgust/sentence 5/s20_di_5.avi",
]


def _video(path, n=12, shade=0, size=(48, 40)):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, size)
    for i in range(n):
        writer.write(np.full((size[1], size[0], 3), (shade + i * 8) % 256, np.uint8))
    writer.release()


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "enterface_db"
    for k, f in enumerate(FILES):  # distinct content per file: no byte-identical duplicates
        _video(root / f, n=60 if f.startswith("subject 6/") else 12, shade=k * 3)
    (root / "subject 3/fear/Thumbs.db").write_bytes(b"x")
    (root / "enterface_db_data_files.tsv").write_text("file name based, do not use\n")
    return root


def test_label_from_folder_and_subject_from_folder_not_file_name(tree):
    index, _ = build_index(tree)
    assert list(index.columns) == ["clip_id", "path", "label", "group"]
    row = index.set_index("path").loc["subject 11/sadness/sentence 2/s12_sa_2.avi"]
    assert row.group == "11" and row.label == CLASSES.index("sad")
    assert row.name != "subject 12/sadness/sentence 2/s12_sa_2.avi"
    assert set(index.clip_id) >= {"s11_sad_2", "s12_sad_2"}  # not merged into one subject
    assert index.set_index("clip_id").loc["s01_angry_1", "label"] == CLASSES.index("angry")
    assert index.clip_id.is_unique


def test_subject6_excluded_with_reason_and_non_clips_ignored(tree):
    index, audit = build_index(tree)
    assert "6" not in set(index.group)
    assert [e["path"] for e in audit["excluded"]] == ["subject 6/fear/s6_fe.avi"]
    assert "subject 6" in audit["excluded"][0]["reason"] and audit["excluded"][0]["frames"] == 60
    ignored = {e["path"] for e in audit["ignored_files"]}
    assert ignored == {"subject 3/fear/Thumbs.db", "enterface_db_data_files.tsv"}
    assert audit["num_videos_found"] == len(FILES) and audit["num_clips"] == len(FILES) - 1


def test_audit_counts_quirks_and_missing_sentences(tree):
    index, audit = build_index(tree)
    assert audit["per_class"] == {"happy": 2, "sad": 2, "angry": 1, "surprise": 1, "disgust": 1,
                                  "fear": 1}  # fmt: skip
    assert audit["per_subject"]["1"] == {"happy": 2, "angry": 1}
    quirks = {q["path"]: q["quirks"] for q in audit["naming_quirks"]}
    assert set(quirks) == {
        "subject 3/fear/sentence 4/s_3_fe_4.avi",
        "subject 11/sadness/sentence 2/s12_sa_2.avi",
        "subject 16/surprise/sentence 3/s16_su_3avi.avi",
    }
    gaps = {(m["subject"], m["class"]): m["missing_sentences"] for m in audit["missing_sentences"]}
    assert gaps[(1, "happy")] == [3, 4, 5]
    assert audit["header_frames"]["max"] == 12 and audit["byte_identical_duplicates"] == []


def test_byte_identical_copies_are_reported(tree):
    src = tree / "subject 20/disgust/sentence 5/s20_di_5.avi"
    copy = tree / "subject 20/disgust/sentence 4/s20_di_4.avi"
    copy.parent.mkdir()
    shutil.copy(src, copy)
    _, audit = build_index(tree)
    pair = [p.relative_to(tree).as_posix() for p in (copy, src)]
    assert audit["byte_identical_duplicates"] == [pair]


def test_name_quirks_of_the_real_file_names():
    assert name_quirks("s1_an_1.avi", 1, "anger", 1) == []
    assert name_quirks("s12_sa_2.avi", 11, "sadness", 2) == [
        "file name says subject 12, folder says subject 11"
    ]
    assert name_quirks("s_3_ha_1.avi", 3, "happiness", 1) == ["underscore after 's' (s_<subject>)"]
    assert name_quirks("s16_su_3avi.avi", 16, "surprise", 3) == [
        "extra characters 'avi' before .avi"
    ]
    assert "does not match folder" in name_quirks("s2_ha_1.avi", 2, "sadness", 1)[0]


def test_builder_classes_equal_the_config_class_list():
    cfg = load_config(CONFIGS / "pilot.yaml", "enterface05")
    assert cfg["data"]["classes"] == list(BUILDERS["enterface05"][1]) == list(CLASSES)
    assert CLASSES == ("happy", "sad", "angry", "surprise", "disgust", "fear")


def test_build_index_tool_writes_index_and_audit(tree, tmp_path, tool):
    out = tmp_path / "cache" / "enterface05"
    tool("build_index").main(
        ["--config", str(CONFIGS / "pilot.yaml"), "--dataset", "enterface05", "--root", str(tree),
         "--out", str(out)]
    )  # fmt: skip
    index = read_index(out / "dataset_index.csv")
    audit = json.loads((out / "dataset_audit.json").read_text())
    assert audit["index_sha256"] == index_sha256(index) and len(index) == len(FILES) - 1
    # the cache built from this index records the same sha256, so split files made from the
    # index (before the cache exists) are accepted by tools/train.py
    manifest = build_cache(index, tmp_path / "c", 4, 16, False, source_root=tree)
    assert manifest["index_sha256"] == audit["index_sha256"]


def test_build_index_tool_rejects_a_class_order_that_differs_from_the_config(tree, tmp_path, tool):
    cfg = tmp_path / "cfg.yaml"
    alphabetical = ["angry", "disgust", "fear", "happy", "sad", "surprise"]
    cfg.write_text(
        f"_base_: {CONFIGS / 'pilot.yaml'}\n"
        f"dataset_overrides: {{enterface05: {{data: {{classes: {alphabetical}}}}}}}\n"
    )
    with pytest.raises(ValueError, match="builder classes"):
        tool("build_index").main(
            ["--config", str(cfg), "--dataset", "enterface05", "--root", str(tree),
             "--out", str(tmp_path / "o")]
        )  # fmt: skip
