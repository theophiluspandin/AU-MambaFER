"""Training augmentation (thesis ¶210) with decision D3.

Applied in the ¶210 order, as three groups:
- geometric: horizontal flip p=.5; shift 10 %, scale 20 %, rotation ±20° p=.5 (Affine with the
  ShiftScaleRotate limits, black border);
- photometric: brightness-contrast (±0.3) or HSV (15/30/15) p=.5; Gaussian noise (variance
  10-50), Gaussian blur (3-7) or motion blur (5) p=.3;
- occlusion: CoarseDropout of up to 6 holes of 40 px (at 224 px) p=.3.
Strengths that ¶210 does not print are those of thesis-v1 get_train_transform(strong_aug=True).

Each group is applied per clip ("clip": one draw for all T frames), per frame ("per_frame", ¶210)
or not at all ("none"). D3 makes the geometric group clip-consistent (fixes C16: per-frame flips
and rotations created motion that Mamba then modelled); photometric and occlusion stay per frame
as in ¶210 (D16).
"""

from __future__ import annotations

import albumentations as A
import cv2
import numpy as np

MODES = ("clip", "per_frame", "none")


class ClipAugment:
    def __init__(
        self,
        geometric: str = "clip",
        photometric: str = "per_frame",
        occlusion: str = "per_frame",
        image_size: int = 224,
        seed: int | None = None,
    ):
        self.modes = (geometric, photometric, occlusion)
        for mode in self.modes:
            if mode not in MODES:
                raise ValueError(f"augmentation mode must be one of {MODES}, got {mode!r}")
        self.geometric = A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.Affine(
                    translate_percent=(-0.1, 0.1),
                    scale=(0.8, 1.2),
                    rotate=(-20, 20),
                    border_mode=cv2.BORDER_CONSTANT,
                    p=0.5,
                ),
            ]
        )
        self.photometric = A.Compose(
            [
                A.OneOf(
                    [
                        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3),
                        A.HueSaturationValue(
                            hue_shift_limit=15, sat_shift_limit=30, val_shift_limit=15
                        ),
                    ],
                    p=0.5,
                ),
                A.OneOf(
                    [
                        A.GaussNoise(std_range=(10**0.5 / 255, 50**0.5 / 255)),
                        A.GaussianBlur(blur_limit=(3, 7)),
                        A.MotionBlur(blur_limit=5),
                    ],
                    p=0.3,
                ),
            ]
        )
        hole = max(1, round(40 * image_size / 224))
        self.occlusion = A.Compose(
            [
                A.CoarseDropout(
                    num_holes_range=(1, 6),
                    hole_height_range=(hole, hole),
                    hole_width_range=(hole, hole),
                    p=0.3,
                )
            ]
        )
        if seed is not None:
            self.reseed(seed)

    def _groups(self):
        return (self.geometric, self.photometric, self.occlusion)

    def reseed(self, seed: int) -> None:
        for i, transform in enumerate(self._groups()):
            transform.set_random_seed(seed + i)

    def __call__(self, frames: np.ndarray) -> np.ndarray:
        """frames [T, H, W, 3] uint8 -> same shape and dtype."""
        for transform, mode in zip(self._groups(), self.modes, strict=True):
            if mode == "clip":
                frames = transform(images=frames)["images"]
            elif mode == "per_frame":
                frames = np.stack([transform(image=f)["image"] for f in frames])
        return frames
