"""Inference shared by the web demo and the notebooks: a trained run directory -> class
probabilities for a clip, with the run's own preprocessing (uniform sampling, clip-level face
crop, normalisation)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import yaml

from ..data.cache import count_frames, read_frames
from ..data.face_crop import MediaPipeDetector, clip_box, crop_clip
from ..data.sampling import uniform_indices
from ..models import build_model
from ..models.backbone_lora import NORM_STATS
from ..utils.checkpoint import load_checkpoint


class Predictor:
    def __init__(
        self,
        run_dir: str | Path,
        device: str = "cpu",
        face_crop: bool | None = None,
        checkpoint: str = "best_uar.pt",
    ):
        run_dir = Path(run_dir)
        self.cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        meta = json.loads((run_dir / "run.json").read_text())
        torch.manual_seed(meta["seed"])  # same frozen weights as training if not pretrained
        self.model = build_model(self.cfg)
        load_checkpoint(run_dir / checkpoint, self.model)
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        d = self.cfg["data"]
        self.classes, self.num_frames, self.size = d["classes"], d["num_frames"], d["image_size"]
        self.face_crop = d["face_crop"] if face_crop is None else face_crop
        mean, std = NORM_STATS[d["normalization"]]
        self.mean = torch.tensor(mean).view(1, 3, 1, 1)
        self.std = torch.tensor(std).view(1, 3, 1, 1)
        self._detector = None

    def preprocess(self, frames: np.ndarray) -> torch.Tensor:
        """RGB uint8 frames [N, H, W, 3] -> normalised clip [T, 3, S, S]."""
        clip = frames[uniform_indices(len(frames), self.num_frames)]
        box = None
        if self.face_crop:
            self._detector = self._detector or MediaPipeDetector()
            box = clip_box([self._detector(f) for f in clip], *clip.shape[1:3])
        clip = crop_clip(clip, box, self.size)
        video = torch.from_numpy(clip).permute(0, 3, 1, 2).float() / 255
        return (video - self.mean) / self.std

    @torch.no_grad()
    def predict_frames(self, frames: np.ndarray) -> torch.Tensor:
        """Class probabilities [C] for one clip of RGB frames."""
        x = self.preprocess(frames).unsqueeze(0).to(self.device)
        return self.model(x).logits.softmax(dim=-1)[0].cpu()

    def predict_video(self, path: str | Path) -> torch.Tensor:
        frames = read_frames(path, uniform_indices(count_frames(path), self.num_frames))
        return self.predict_frames(frames)
