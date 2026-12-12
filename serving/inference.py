"""Clip-level inference with the same preprocessing as the evaluation caches
(aumambafer/data/cache.py): one median face box per clip, square crop, resize, normalise."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import numpy as np
import torch
import yaml

from aumambafer.data.face_crop import clip_box, crop_clip
from aumambafer.data.sampling import uniform_indices
from aumambafer.models import build_model
from aumambafer.models.backbone_lora import NORM_STATS
from aumambafer.utils.checkpoint import load_checkpoint
from aumambafer.utils.config import load_config


class Predictor:
    """Loads one checkpoint; `predict` takes RGB frames [N, H, W, 3] uint8 (N >= 1)."""

    def __init__(self, config: str | Path, checkpoint: str | Path | None, dataset: str = "dfew"):
        raw = yaml.safe_load(Path(config).read_text())
        # A run folder's config.yaml is already resolved (classes filled in); a configs/*.yaml
        # file still needs the dataset overrides.
        resolved = bool(raw.get("data", {}).get("classes"))
        self.cfg = raw if resolved else load_config(Path(config), dataset=dataset)
        data = self.cfg["data"]
        self.classes: list[str] = list(data["classes"])
        self.num_frames, self.size = int(data["num_frames"]), int(data["image_size"])
        mean, std = NORM_STATS[data.get("normalization", "clip")]
        self.mean = torch.tensor(mean).view(1, 3, 1, 1)
        self.std = torch.tensor(std).view(1, 3, 1, 1)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.checkpoint = str(checkpoint) if checkpoint else None
        self.model = None
        if checkpoint and Path(checkpoint).exists():
            model = build_model(self.cfg)
            load_checkpoint(checkpoint, model)
            self.model = model.to(self.device).eval()
        self._detector = None
        self._lock = threading.Lock()  # one clip on the GPU at a time

    @property
    def ready(self) -> bool:
        return self.model is not None

    def _detect(self, frames: np.ndarray):
        if self._detector is None:
            try:
                from aumambafer.data.face_crop import MediaPipeDetector

                self._detector = MediaPipeDetector()
            except ImportError:
                self._detector = False  # mediapipe missing: centre crop
        if self._detector is False:
            return None
        return clip_box([self._detector(f) for f in frames], *frames.shape[1:3])

    def preprocess(self, frames: np.ndarray, with_clip: bool = False):
        frames = frames[uniform_indices(len(frames), self.num_frames)]
        box = self._detect(frames)
        clip = crop_clip(frames, box, self.size)
        video = torch.from_numpy(np.ascontiguousarray(clip)).permute(0, 3, 1, 2).float() / 255
        video = ((video - self.mean) / self.std).unsqueeze(0)
        return (video, box is not None, clip) if with_clip else (video, box is not None)

    def explain(self, frames: np.ndarray) -> dict:
        """Grad-CAM at the apex frame, AU regions from landmarks, FACS match (doc 15, website)."""
        from .explain import explain_clip

        if not self.ready:
            raise RuntimeError("no model loaded")
        video, face, clip = self.preprocess(frames, with_clip=True)
        with self._lock:
            try:
                return explain_clip(
                    self.model, video.to(self.device), clip, self.classes, self.device
                )
            finally:
                if self.device == "cuda":
                    # return the backward-pass memory: the training queue's preflight needs
                    # 26 GB free at every run start (D37/D39)
                    torch.cuda.empty_cache()

    can_explain = True  # Grad-CAM attribution needs the v2 model (aumambafer.analysis)

    def _logits(self, video: torch.Tensor) -> torch.Tensor:
        return self.model(video).logits

    @torch.no_grad()
    def predict(self, frames: np.ndarray) -> dict:
        if not self.ready:
            raise RuntimeError("no model loaded")
        video, face = self.preprocess(frames)
        with (
            self._lock,
            torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"),
        ):
            logits = self._logits(video.to(self.device)).float()
        probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
        top = int(np.argmax(probs))
        return {
            "label": self.classes[top],
            "probs": dict(zip(self.classes, (round(p, 4) for p in probs), strict=True)),
            "face_found": face,
        }


def from_env() -> Predictor:
    return Predictor(
        os.environ.get("DEMO_CONFIG", "configs/pilot.yaml"),
        os.environ.get("DEMO_CHECKPOINT"),
        os.environ.get("DEMO_DATASET", "dfew"),
    )


class V1Predictor(Predictor):
    """An AU-MambaFER v1 checkpoint (serving/v1_models.py): ImageNet normalization, logits only."""

    can_explain = False

    def __init__(self, entry: dict, path: str | Path):
        from .v1_models import IMAGENET_MEAN, IMAGENET_STD, load_v1

        self.classes = list(entry["classes"])
        self.num_frames, self.size = 16, 224
        self.mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.checkpoint = str(path)
        model = load_v1(str(path), len(self.classes), entry["head"], entry["k"], entry["proj_gelu"])
        self.model = model.to(self.device)
        self._detector = None
        self._lock = threading.Lock()

    def _logits(self, video: torch.Tensor) -> torch.Tensor:
        return self.model(video)


V1_MANIFEST = Path(__file__).with_name("v1_models.json")


class ModelHub:
    """The main model plus the AU-MambaFER v1 options whose checkpoint is in `v1_dir`. One v1
    model is kept on the GPU at a time (about 1.3 GB); choosing another one replaces it."""

    def __init__(self, main: Predictor, v1_dir: str | Path | None, label: str):
        self.main, self.label = main, label
        entries = json.loads(V1_MANIFEST.read_text())["models"]
        root = Path(v1_dir) if v1_dir else None
        self.v1 = {e["id"]: e for e in entries if root and (root / e["file"]).is_file()}
        self.root = root
        self._loaded: tuple[str, V1Predictor] | None = None
        self._lock = threading.Lock()

    def options(self) -> list[dict]:
        main = {"id": "main", "label": self.label, "classes": self.main.classes, "explain": True}
        return [main] + [
            {
                "id": e["id"],
                "label": f"AU-MambaFER v1 \u00b7 best {e['dataset']}",
                "dataset": e["dataset"],
                "run": e["run"],
                "test_uar": e["test_uar"],
                "test_war": e["test_war"],
                "selection": e["selection"],
                "classes": e["classes"],
                "explain": False,
            }
            for e in self.v1.values()
        ]

    def is_loaded(self, model_id: str | None) -> bool:
        return model_id in (None, "", "main") or bool(self._loaded and self._loaded[0] == model_id)

    def get(self, model_id: str | None) -> Predictor:
        """Raises KeyError for an unknown id. Loading a v1 model takes a few seconds."""
        if model_id in (None, "", "main"):
            return self.main
        entry = self.v1[model_id]
        with self._lock:
            if self._loaded and self._loaded[0] == model_id:
                return self._loaded[1]
            if self._loaded:  # free the previous v1 model before loading the next one
                self._loaded = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            predictor = V1Predictor(entry, self.root / entry["file"])
            self._loaded = (model_id, predictor)
            return predictor


def hub_from_env(main: Predictor) -> ModelHub:
    return ModelHub(
        main,
        os.environ.get("DEMO_V1_DIR"),
        os.environ.get("DEMO_MAIN_LABEL", "AU-MambaFER v2 \u00b7 DFEW (main model)"),
    )
