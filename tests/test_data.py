"""Frame sampling (Eq. 3.2), the minority sampler (¶338), face crop, augmentation (C16) and the
decoded-frame cache (C14)."""

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from aumambafer.data.augment import ClipAugment
from aumambafer.data.base import ClipDataset
from aumambafer.data.cache import ClipCache, build_cache, cache_dir, decode_frames, read_frames
from aumambafer.data.face_crop import clip_box, crop_clip
from aumambafer.data.qc import contact_sheet, detection_failures, faces_in_crops
from aumambafer.data.sampling import sample_weights, uniform_indices
from aumambafer.engine.losses import plan_imbalance

# ---------------------------------------------------------------- sampling


def test_uniform_indices_eq_3_2():
    idx = uniform_indices(100, 16)
    assert idx[0] == 0 and idx[-1] == 99 and len(idx) == 16
    assert idx.tolist() == np.round(np.arange(16) * 99 / 15).astype(int).tolist()


def test_short_clip_repeats_the_last_frame():
    assert uniform_indices(5, 8).tolist() == [0, 1, 2, 3, 4, 4, 4, 4]  # ¶206


def test_minority_sampler_weights_para_338():
    labels = np.array([0] * 90 + [1] * 1000 + [2] * 10)
    cfg = {
        "policy": "data_driven",
        "minority": [],
        "minority_ratio": 0.6,
        "sampler_boost": 5.0,
        "alpha_boost": 1.5,
        "focal_gamma": 1.5,
        "cb_beta": 0.9999,
    }
    plan = plan_imbalance(np.bincount(labels), ["happy", "sad", "fear"], cfg)
    w = sample_weights(labels, plan)
    assert plan.minority == (2,)  # 10 < 0.6 x median 90; 90 is not
    assert w[0] == pytest.approx(1 / 90) and w[100] == pytest.approx(1 / 1000)
    assert w[-1] == pytest.approx(5 / 10)
    balanced = plan_imbalance([100, 100, 100], ["happy", "sad", "fear"], cfg)
    assert sample_weights(np.array([0, 1, 2]), balanced) is None  # plain shuffling


# ---------------------------------------------------------------- face crop


def test_clip_box_uses_the_largest_face_and_the_median_over_frames():
    small, big = (0.9, (10, 10, 20, 20)), (0.8, (40, 40, 80, 80))
    frames = [[small, big], [(0.9, (44, 40, 84, 80))], [], [big]]
    x0, y0, x1, y1 = clip_box(frames, height=200, width=200, margin=1.0)
    assert (x0, y0, x1, y1) == (40, 40, 80, 80)  # median of the largest boxes, square
    assert clip_box([[], []], 100, 100) is None


def test_clip_box_margin_square_and_clamp():
    box = clip_box([[(1.0, (0, 10, 40, 30))]], height=100, width=100, margin=1.5)
    x0, y0, x1, y1 = box
    assert x1 - x0 == y1 - y0 == 60 and x0 == 0 and y0 >= 0 and y1 <= 100


def test_crop_clip_falls_back_to_a_centre_square():
    frames = np.zeros((2, 60, 100, 3), np.uint8)
    frames[:, :, 20:80] = 255
    out = crop_clip(frames, None, size=32)
    assert out.shape == (2, 32, 32, 3) and out.min() == 255


# ---------------------------------------------------------------- augmentation (C16)


def _still_clip(t=8, size=48):
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
    return np.repeat(frame[None], t, axis=0)


def test_c16_clip_consistent_geometry_keeps_a_still_clip_still():
    aug = ClipAugment(geometric="clip", photometric="none", occlusion="none", image_size=48, seed=0)
    for _ in range(10):
        out = aug(_still_clip())
        assert all(np.array_equal(out[0], f) for f in out)


def test_c16_per_frame_geometry_creates_fake_motion():
    aug = ClipAugment(
        geometric="per_frame", photometric="none", occlusion="none", image_size=48, seed=0
    )
    out = aug(_still_clip(t=16))
    assert not all(np.array_equal(out[0], f) for f in out)


def test_occlusion_is_drawn_per_frame_para_210():
    """CoarseDropout stays per frame as ¶210 says; D3 makes only flip and shift-scale-rotate
    per clip (D16)."""
    aug = ClipAugment(
        geometric="none", photometric="none", occlusion="per_frame", image_size=48, seed=0
    )
    out = aug(_still_clip(t=16))
    assert not all(np.array_equal(out[0], f) for f in out)


def test_augment_strengths_match_thesis_v1():
    """¶210 names the operations; the strengths it does not print are those of thesis-v1
    get_train_transform (strong_aug), the pipeline behind the thesis numbers."""
    aug = ClipAugment(image_size=224)
    _, affine = aug.geometric.transforms
    (holes,) = aug.occlusion.transforms
    assert affine.border_mode == cv2.BORDER_CONSTANT
    assert holes.num_holes_range == (1, 6) and holes.hole_height_range == (40, 40)  # "up to 6"
    color, noise = aug.photometric.transforms
    rbc, hsv = color.transforms
    assert rbc.brightness_limit == (-0.3, 0.3) and rbc.contrast_limit == (-0.3, 0.3)
    assert hsv.hue_shift_limit == (-15, 15) and hsv.sat_shift_limit == (-30, 30)
    assert hsv.val_shift_limit == (-15, 15)
    gauss, blur, motion = noise.transforms
    assert gauss.std_range == pytest.approx((10**0.5 / 255, 50**0.5 / 255))  # var 10-50
    assert blur.blur_limit == (3, 7) and motion.blur_limit == (3, 5)


def test_augment_is_reproducible_after_reseed():
    aug = ClipAugment(geometric="clip", photometric="per_frame", image_size=48, seed=3)
    clip = _still_clip()
    a = aug(clip)
    aug.reseed(3)
    assert np.array_equal(a, aug(clip))
    assert a.dtype == np.uint8 and a.shape == clip.shape


# ---------------------------------------------------------------- cache (C14)


def _frame_index(frame):
    """Inverse of the synthetic clips' pixel value 16 + 8 i (above the blank threshold)."""
    return round(frame.mean() / 8) - 2


def _write_video(path, n, size=(40, 32), blank_head=0, blank_tail=0):
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (w, h))
    for _ in range(blank_head):
        writer.write(np.zeros((h, w, 3), np.uint8))
    for i in range(n):
        writer.write(np.full((h, w, 3), 16 + i * 8, np.uint8))  # frame index in the pixel value
    for _ in range(blank_tail):
        writer.write(np.zeros((h, w, 3), np.uint8))
    writer.release()


def _write_frame_dir(path, n, size=(40, 32)):
    path.mkdir()
    for i in range(n):
        cv2.imwrite(
            str(path / f"{i:05d}.png"), np.full((size[1], size[0], 3), 16 + i * 8, np.uint8)
        )


def test_c14_read_frames_never_seeks(tmp_path, monkeypatch):
    video = tmp_path / "v.avi"
    _write_video(video, 30)
    real = cv2.VideoCapture

    class NoSeek:
        def __init__(self, *a):
            self.cap = real(*a)

        def set(self, prop, value):
            if prop == cv2.CAP_PROP_POS_FRAMES:
                raise AssertionError("per-frame seek (C14)")
            return self.cap.set(prop, value)

        def __getattr__(self, name):
            return getattr(self.cap, name)

    monkeypatch.setattr("aumambafer.data.cache.cv2.VideoCapture", NoSeek)
    frames = read_frames(video, [0, 7, 29])
    assert [_frame_index(f) for f in frames] == [0, 7, 29]


def test_c14_cache_round_trip(tmp_path):
    _write_video(tmp_path / "a.avi", 30)
    _write_frame_dir(tmp_path / "b", 5)
    index = pd.DataFrame(
        {"clip_id": ["a", "b"], "path": ["a.avi", "b"], "label": [1, 0], "group": ["s1", "s2"]}
    )
    out = tmp_path / "cache"
    manifest = build_cache(
        index, out, num_frames=8, image_size=16, face_crop=False, source_root=tmp_path
    )
    assert manifest["shape"] == [2, 8, 16, 16, 3] and manifest["num_clips"] == 2
    cache = ClipCache(out)
    a = cache.frames[cache.row("a")]
    expected = uniform_indices(30, 8)
    assert [_frame_index(f) for f in a] == expected.tolist()
    b = cache.frames[cache.row("b")]
    assert [_frame_index(f) for f in b] == [0, 1, 2, 3, 4, 4, 4, 4]
    assert cache.index.loc[cache.row("b"), "n_src_frames"] == 5
    assert not cache.frames.flags.writeable
    # a second build resumes and changes nothing
    assert (
        build_cache(index, out, num_frames=8, image_size=16, face_crop=False, source_root=tmp_path)[
            "num_clips"
        ]
        == 2
    )


def test_cache_folder_name_follows_the_config():
    data = {"num_frames": 16, "image_size": 224, "face_crop": True}
    assert cache_dir("cache", "enterface05", data).as_posix() == "cache/enterface05/T16_224_face"
    assert cache_dir("c", "dfew", {**data, "face_crop": False}).as_posix() == "c/dfew/T16_224"


def test_decode_frames_counts_frames_past_the_decodable_end(tmp_path):
    _write_video(tmp_path / "v.avi", 30)
    frames, n_missing = decode_frames(tmp_path / "v.avi", [0, 29, 40, 50])
    assert n_missing == 2 and _frame_index(frames[3]) == 29  # last decoded frame repeated


def test_cache_index_records_qc_columns_and_manifest_dataset(tmp_path):
    _write_video(tmp_path / "a.avi", 30)
    index = pd.DataFrame({"clip_id": ["a"], "path": ["a.avi"], "label": [0], "group": ["1"]})
    m = build_cache(index, tmp_path / "c", 4, 16, False, source_root=tmp_path, dataset="ravdess")
    row = ClipCache(tmp_path / "c").index.iloc[0]
    assert m["dataset"] == "ravdess" and m["clips_with_missing_frames"] == 0
    assert (row.n_src_frames, row.n_missing, row.face_found, row.face_frames) == (30, 0, -1, -1)
    assert row.box_x0 == -1  # no face crop requested


def test_blank_lead_in_and_lead_out_are_trimmed_before_sampling(tmp_path):
    _write_video(tmp_path / "a.avi", 30, blank_head=22, blank_tail=3)  # like s02_happy_5
    index = pd.DataFrame({"clip_id": ["a"], "path": ["a.avi"], "label": [0], "group": ["1"]})
    m = build_cache(index, tmp_path / "c", 8, 16, False, source_root=tmp_path)
    cache = ClipCache(tmp_path / "c")
    row = cache.index.iloc[0]
    assert (row.n_src_frames, row.n_trimmed, row.n_blank) == (55, 25, 0)
    assert [_frame_index(f) for f in cache.frames[0]] == uniform_indices(30, 8).tolist()
    assert m["clips_trimmed"] == 1 and m["params"]["trim_blank_below"] == 10.0


def test_clip_without_blank_ends_is_sampled_over_all_frames(tmp_path):
    _write_video(tmp_path / "a.avi", 30)
    _write_video(tmp_path / "z.avi", 6, blank_head=4, blank_tail=4)
    index = pd.DataFrame(
        {"clip_id": ["a", "z"], "path": ["a.avi", "z.avi"], "label": [0, 0], "group": ["1", "2"]}
    )
    build_cache(index, tmp_path / "c", 8, 16, False, source_root=tmp_path)
    cache = ClipCache(tmp_path / "c")
    assert cache.index.n_trimmed.tolist() == [0, 8]
    assert [_frame_index(f) for f in cache.frames[1]] == uniform_indices(6, 8).tolist()


def test_detection_failures_lists_missing_and_partial_faces():
    index = pd.DataFrame(
        {
            "clip_id": ["ok", "none", "part", "short", "trim", "blank"],
            "path": ["p"] * 6,
            "label": [0] * 6,
            "group": ["1"] * 6,
            "n_src_frames": [60] * 6,
            "n_missing": [0, 0, 0, 3, 0, 0],
            "n_trimmed": [0, 0, 0, 0, 22, 0],
            "n_blank": [0, 0, 0, 0, 0, 2],
            "face_found": [1, 0, 1, 1, 1, 1],
            "face_frames": [16, 0, 9, 16, 16, 16],
        }
    )
    out = detection_failures(index, num_frames=16)
    assert out.clip_id.tolist() == ["none", "part", "short", "trim", "blank"]
    assert "centre-square" in out.issue[0] and out.issue[1] == "face in 9/16 frames"
    assert "3 frames past the decodable end" in out.issue[2]
    assert out.issue[3] == "22 blank lead-in/lead-out frames trimmed before sampling"
    assert out.issue[4] == "2/16 sampled frames blank"


def test_faces_in_crops_counts_frames_with_a_face(tmp_path):
    _write_video(tmp_path / "a.avi", 10)
    index = pd.DataFrame({"clip_id": ["a"], "path": ["a.avi"], "label": [0], "group": ["1"]})
    build_cache(index, tmp_path / "c", 4, 16, False, source_root=tmp_path)
    bright = faces_in_crops(
        ClipCache(tmp_path / "c"), ["a"], lambda f: [1] if f.mean() > 60 else []
    )
    assert bright.to_dict() == {"a": 2}  # frames 5 and 9 of 16 + 8 i are brighter than 60


def test_contact_sheet_tiles_random_clips(tmp_path):
    for name in "abc":
        _write_video(tmp_path / f"{name}.avi", 10)
    index = pd.DataFrame(
        {"clip_id": list("abc"), "path": [f"{n}.avi" for n in "abc"], "label": [0, 1, 0],
         "group": ["1", "2", "3"]}
    )  # fmt: skip
    build_cache(index, tmp_path / "c", 4, 32, False, source_root=tmp_path)
    sheet = contact_sheet(ClipCache(tmp_path / "c"), ["happy", "sad"], n=60, cols=2)
    assert sheet.shape == (2 * (32 + 22), 2 * 32, 3)  # 3 clips -> 2 rows of 2, one blank tile


def test_cache_refuses_changed_parameters(tmp_path):
    _write_frame_dir(tmp_path / "b", 5)
    index = pd.DataFrame({"clip_id": ["b"], "path": ["b"], "label": [0], "group": ["s"]})
    build_cache(
        index, tmp_path / "c", num_frames=4, image_size=16, face_crop=False, source_root=tmp_path
    )
    with pytest.raises(ValueError, match="image_size"):
        build_cache(
            index,
            tmp_path / "c",
            num_frames=4,
            image_size=32,
            face_crop=False,
            source_root=tmp_path,
        )


def test_clip_dataset_normalises_with_clip_statistics(tmp_path):
    _write_frame_dir(tmp_path / "b", 5)
    index = pd.DataFrame({"clip_id": ["b"], "path": ["b"], "label": [1], "group": ["s"]})
    build_cache(
        index, tmp_path / "c", num_frames=4, image_size=16, face_crop=False, source_root=tmp_path
    )
    ds = ClipDataset(ClipCache(tmp_path / "c"), ["b"], num_classes=2, normalization="clip")
    video, label = ds[0]
    assert video.shape == (4, 3, 16, 16) and video.dtype == torch.float32 and label == 1
    expected = (16 / 255 - 0.48145466) / 0.26862954  # first frame = 16 (_write_frame_dir)
    assert video[0, 0, 0, 0].item() == pytest.approx(expected, rel=1e-5)
    with pytest.raises(ValueError, match="label"):
        ClipDataset(ClipCache(tmp_path / "c"), ["b"], num_classes=1, normalization="clip")
