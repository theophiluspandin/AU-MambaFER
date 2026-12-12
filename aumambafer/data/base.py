"""Clip dataset over the frame cache, and the train / validation / test loaders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from ..engine.losses import ImbalancePlan
from ..models.backbone_lora import NORM_STATS
from ..utils.seed import worker_init_fn
from .au_sequence import load_clip, sample_sequence
from .augment import ClipAugment
from .cache import ClipCache
from .sampling import sample_weights
from .splits import Fold


class ClipDataset(Dataset):
    """Yields (video [T, 3, S, S] float, normalised; label). `label` in the cache index is the
    class position in the config's class list.

    With `au_dir` (doc 14 P2-A) it yields ((video, au [au_len, 53]), label): `au_len` uniformly
    spaced blendshape frames over the whole clip plus a face-found channel. The AU sequence is
    not augmented (it comes from the original clip)."""

    def __init__(
        self,
        cache: ClipCache,
        clip_ids: list[str],
        num_classes: int,
        normalization: str,
        augment: ClipAugment | None = None,
        au_dir: str | Path | None = None,
        au_len: int = 64,
    ):
        self.cache, self.augment = cache, augment
        self.rows = cache.rows(clip_ids)
        self.au_dir, self.au_len = (Path(au_dir) if au_dir else None), au_len
        if self.au_dir is not None:
            ids = cache.index.clip_id.to_numpy()[self.rows]
            missing = [c for c in ids if not (self.au_dir / f"{c}.npz").exists()]
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)} clips without AU file in {self.au_dir}, e.g. {missing[:3]}"
                )
            self.au_ids = list(ids)
        self.labels = cache.index.label.to_numpy()[self.rows].astype(np.int64)
        if len(self.labels) and (self.labels.min() < 0 or self.labels.max() >= num_classes):
            raise ValueError(f"cache label outside [0, {num_classes}) for this config's classes")
        mean, std = NORM_STATS[normalization]
        self.mean = torch.tensor(mean).view(1, 3, 1, 1)
        self.std = torch.tensor(std).view(1, 3, 1, 1)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        frames = np.array(self.cache.frames[self.rows[i]])  # copy out of the read-only memmap
        if self.augment is not None:
            frames = self.augment(frames)
        video = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).float() / 255
        video = (video - self.mean) / self.std
        if self.au_dir is None:
            return video, int(self.labels[i])
        shapes, valid = sample_sequence(
            load_clip(self.au_dir / f"{self.au_ids[i]}.npz"), self.au_len
        )
        au = torch.from_numpy(np.concatenate([shapes, valid[:, None].astype(np.float32)], axis=1))
        return (video, au), int(self.labels[i])

    def reseed(self, seed: int) -> None:
        if self.augment is not None:
            self.augment.reseed(seed)


def to_device(x, device, non_blocking: bool = False):
    """A video tensor, or the (video, au) pair of the AU stream (doc 14 P2-A), on `device`."""
    if isinstance(x, tuple | list):
        return type(x)(t.to(device, non_blocking=non_blocking) for t in x)
    return x.to(device, non_blocking=non_blocking)


def au_kwargs(cfg: dict[str, Any], cache: ClipCache) -> dict[str, Any]:
    """ClipDataset arguments of the AU stream: none when model.au_stream is off or absent. The
    blendshape files live beside the frame cache in `<cache>/../au_blendshapes/`."""
    au = cfg["model"].get("au_stream") or {}
    if not au.get("enabled", False):
        return {}
    return {"au_dir": Path(cache.dir).parent / "au_blendshapes", "au_len": au.get("seq_len", 64)}


def _limited(ids: list[str], limit: int | None) -> list[str]:
    """Smoke-test subset: `limit` clips drawn with a fixed seed (tools/train.py allows it only in
    a stage ending in -smoke). None keeps every clip."""
    if limit is None:
        return ids
    pick = np.random.default_rng(0).permutation(len(ids))[:limit]
    return [ids[i] for i in sorted(pick)]


def check_cache(cfg: dict[str, Any], cache: ClipCache) -> None:
    """The cache must have been built with the config's frames, size and face-crop setting."""
    d, p = cfg["data"], cache.manifest["params"]
    for key in ("num_frames", "image_size", "face_crop"):
        if p[key] != d[key]:
            raise ValueError(f"cache {cache.dir} has {key}={p[key]!r}, config wants {d[key]!r}")


def _loader(
    dataset: Dataset, cfg: dict[str, Any], train: bool, pin_memory: bool, **kwargs
) -> DataLoader:
    t = cfg["train"]
    workers = t["num_workers"]
    return DataLoader(
        dataset,
        batch_size=t["batch_size"] if train else t["eval_batch_size"],
        drop_last=train,  # the linear head's BatchNorm cannot take a training batch of one clip
        num_workers=workers,
        worker_init_fn=worker_init_fn if workers else None,
        persistent_workers=workers > 0,
        pin_memory=pin_memory,
        **kwargs,
    )


def make_loaders(
    cfg: dict[str, Any],
    cache: ClipCache,
    fold: Fold,
    plan: ImbalancePlan,
    seed: int,
    pin_memory: bool = False,
) -> tuple[DataLoader, DataLoader]:
    """Training loader (augmented; minority sampler when the plan boosts one) and validation
    loader. There is no test loader here: see `make_test_loader` (C4)."""
    check_cache(cfg, cache)
    d, num_classes = cfg["data"], len(cfg["data"]["classes"])
    aug = ClipAugment(**d["augment"], image_size=d["image_size"], seed=seed)
    au = au_kwargs(cfg, cache)
    train = ClipDataset(
        cache,
        _limited(fold.train, d.get("limit_train")),
        num_classes,
        d["normalization"],
        aug,
        **au,
    )
    if d.get("shuffle_train_labels") is not None:  # label-shuffle control (dfer-experiment step 5)
        rng = np.random.default_rng(d["shuffle_train_labels"])
        train.labels = rng.permutation(train.labels)  # same class counts, labels unrelated to clips
    val = ClipDataset(
        cache, _limited(fold.val, d.get("limit_val")), num_classes, d["normalization"], **au
    )
    gen = torch.Generator().manual_seed(seed)
    weights = sample_weights(train.labels, plan)
    if weights is None:
        train_loader = _loader(train, cfg, True, pin_memory, shuffle=True, generator=gen)
    else:
        sampler = WeightedRandomSampler(weights.tolist(), len(weights), generator=gen)
        train_loader = _loader(train, cfg, True, pin_memory, sampler=sampler)
    return train_loader, _loader(val, cfg, False, pin_memory)


def make_test_loader(
    cfg: dict[str, Any], cache: ClipCache, test_ids: list[str], pin_memory: bool = False
) -> DataLoader:
    check_cache(cfg, cache)
    dataset = ClipDataset(
        cache,
        test_ids,
        len(cfg["data"]["classes"]),
        cfg["data"]["normalization"],
        **au_kwargs(cfg, cache),
    )
    return _loader(dataset, cfg, False, pin_memory)


def train_class_counts(cache: ClipCache, fold: Fold, num_classes: int) -> np.ndarray:
    labels = cache.index.label.to_numpy()[cache.rows(fold.train)]
    return np.bincount(labels, minlength=num_classes)
