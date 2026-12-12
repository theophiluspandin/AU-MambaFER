"""Release export of a trained run: the files a model card / Hugging Face repo needs."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch
import yaml
from safetensors.torch import save_file


def export_release(
    run_dir: str | Path, out_dir: str | Path, checkpoint: str = "best_uar.pt"
) -> Path:
    """Write model.safetensors (`checkpoint`: trainable weights and buffers; the frozen backbone
    comes from timm), config.yaml, classes.json and the run README into `out_dir`."""
    run_dir, out = Path(run_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    state = torch.load(run_dir / checkpoint, map_location="cpu", weights_only=False)["model"]
    save_file({k: v.contiguous() for k, v in state.items()}, out / "model.safetensors")
    shutil.copy(run_dir / "config.yaml", out / "config.yaml")
    shutil.copy(run_dir / "README.md", out / "RUN_README.md")
    run_id = json.loads((run_dir / "run.json").read_text())["run_id"]
    classes = yaml.safe_load((run_dir / "config.yaml").read_text())["data"]["classes"]
    info = {"classes": classes, "run_id": run_id, "checkpoint": checkpoint}
    (out / "classes.json").write_text(json.dumps(info))
    return out
