import importlib.util
from pathlib import Path

import pytest
import torch

from aumambafer.utils.config import deep_merge, load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
TOOLS = Path(__file__).resolve().parents[1] / "tools"

# Random-init ViT-Tiny on 32x32 frames: same code path as ViT-L/14, CPU-sized.
TINY_MODEL = {
    "backbone": {
        "name": "vit_tiny_patch16_224",
        "pretrained": False,
        "grad_checkpointing": False,
        "timm_kwargs": {"img_size": 32},
    },
    "d_model": 32,
    "temporal": {"heads": 4},
}


# Placeholder class lists so loader/model tests can select a dataset; the real lists and their
# label order come with the dataset configs (S2b).
TEST_CLASSES = {
    "cremad": ["angry", "disgust", "fear", "happy", "neutral", "sad"],
    "meld": ["neutral", "surprise", "fear", "sad", "happy", "disgust", "angry"],
    "mafw": ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"],
}


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


@pytest.fixture
def make_cfg():
    """Load a config from configs/; tiny=True swaps in the CPU-sized backbone and width."""

    def _make(name="pilot.yaml", dataset=None, tiny=True, model=None):
        extra = {}
        if dataset in TEST_CLASSES:
            extra = {"dataset_overrides": {dataset: {"data": {"classes": TEST_CLASSES[dataset]}}}}
        cfg = load_config(CONFIGS / name, dataset=dataset, overrides=extra)
        if tiny:
            cfg["model"] = deep_merge(cfg["model"], TINY_MODEL)
        if model:
            cfg["model"] = deep_merge(cfg["model"], model)
        return cfg

    return _make


@pytest.fixture(scope="session")
def tool():
    """Import a script from tools/ (not a package) as a module."""

    def _load(name):
        spec = importlib.util.spec_from_file_location(f"tool_{name}", TOOLS / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return _load
