"""Write the Phase 0.5 configs (C2 plan amendment 2026-11-04): six temporal variants that change
the gradient scale, all at 1x LoRA lr (P1-P6), plus on demand the 0.5x and 10x lr variants of the
variant that passes the gradient criterion. Three epochs on fold 1, validation only, telemetry
every 50 steps. Run: python tools/make_phase05.py [out_dir]."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

LORA_LR = 1.0e-4  # optim.lr; temporal_lr = multiplier x LoRA lr
MULTIPLIERS = (0.5, 1.0, 10.0)
VARIANTS = (  # id (also the preference order: closest to the original first), temporal keys, text
    ("P1", {"scan": "torch", "init": "default"}, "original S6, torch scan"),
    ("P2", {"scan": "torch", "init": "alt"}, "S6, Mamba-style init (A=-(1..n), out_proj gain 1)"),
    ("P3", {"scan": "torch", "init": "default", "res_gain": 10.0}, "S6, block residual gain 10"),
    ("P4", {"scan": "simple_v1", "init": "default"}, "thesis-v1 SSM as it was (dt factor 0.1)"),
    (
        "P5",
        {"scan": "simple_v1", "init": "default", "dt_scale": 1.0},
        "thesis-v1 SSM, dt factor 1 instead of 0.1",
    ),
    ("P6", {"scan": "simple_v1", "init": "alt"}, "thesis-v1 SSM, Mamba-style init"),
)


def _cfg(temporal: dict, mult: float) -> dict:
    return {
        "_base_": "../phase1/phase1_base.yaml",
        "model": {"temporal": dict(temporal)},
        "optim": {"temporal_lr": LORA_LR * mult},
        # final.yaml's dataset_overrides (30 epochs) win over a plain train.epochs
        "dataset_overrides": {"dfew": {"train": {"epochs": 3}}},
        "telemetry": {"every": 50, "probe_every": 500},
    }


def _write(path: Path, header: str, cfg: dict) -> Path:
    path.write_text(f"# {header}\n" + yaml.safe_dump(cfg, sort_keys=False))
    return path


def write_configs(out_dir: str | Path) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    return [
        _write(out / f"{vid}.yaml", f"Phase 0.5 {vid}: {text}; temporal lr 1x LoRA", _cfg(t, 1.0))
        for vid, t, text in VARIANTS
    ]


def write_multiplier_config(variant: str, mult: float, out_dir: str | Path) -> Path:
    if mult not in MULTIPLIERS:
        raise ValueError(f"multiplier must be one of {MULTIPLIERS}, got {mult}")
    spec = {v: (t, text) for v, t, text in VARIANTS}
    temporal, text = spec[variant]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    return _write(
        out / f"{variant}_m{mult:g}.yaml",
        f"Phase 0.5 {variant}: {text}; temporal lr {mult:g}x LoRA",
        _cfg(temporal, mult),
    )


if __name__ == "__main__":
    target = (
        Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parents[1] / "configs/phase05"
    )
    for p in write_configs(target):
        print(p)
