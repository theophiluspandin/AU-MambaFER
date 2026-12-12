"""Write the Phase 1 configurations (c2_plan section 6; temporal block P1 = original S6 after the
Phase 0.5 verdict of 2026-11-04) and list the run queue. Every config inherits phase1_base.yaml
and differs from C0 by one toggle, or by the temporal lr multiplier.
Run: python tools/make_phase1.py [out_dir]."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

LORA_LR = 1.0e-4
BASE_MULT = 0.5  # the v2 recipe (other_lr = 5e-5); the lr axis tests 1x and 10x
SEED_MAIN, SEEDS_KEY = 42, (43, 44)
KEY_CONTRASTS = ("C0", "T1", "T2", "A2")  # owner labels T0, T1, T2, A2
TOGGLES: dict[str, tuple[str, dict]] = {  # id -> (what it is, config delta)
    "C0": ("S6 + LN + dropout, AU prior (control)", {}),
    "T1": ("no temporal block (mamba_layers 0)", {"model": {"temporal": {"mamba_layers": 0}}}),
    "T2": (
        "residual LN + dropout only, no SSM",
        {"model": {"temporal": {"scan": "none"}}},
    ),
    "T3": ("thesis-v1 SSM + LN + dropout", {"model": {"temporal": {"scan": "simple_v1"}}}),
    "A1": ("no anchor head", {"model": {"anchor_head": {"enabled": False}}}),
    "A2": ("free anchors, AU losses off", {"model": {"anchor_head": {"au_prior": False}}}),
    "A3": ("AU-initialised anchors, AU losses off", {"loss": {"lambda": {"geo": 0.0, "au": 0.0}}}),
    "A4": (
        "random composition init, AU losses on",
        {"model": {"anchor_head": {"au_init": "random"}}},
    ),
    # E6 comparator (2026-11-05): C0 with the symmetric fusion of section 3.4, queued last
    "C0_sym": (
        "symmetric temporal fusion (E6 comparator of C0)",
        {"model": {"temporal": {"mode": "symmetric"}}},
    ),
}
COMPARATOR = "C0_sym"
LR_AXIS = (("C0", 1.0), ("C0", 10.0), ("T1", 1.0), ("T1", 10.0))


def _cfg(delta: dict, mult: float) -> dict:
    cfg = {
        "_base_": "phase1_base.yaml",
        "optim": {"temporal_lr": LORA_LR * mult},
        "telemetry": {"every": 50, "probe_every": 500},
    }
    for k, v in delta.items():
        cfg[k] = v
    return cfg


def _configs() -> dict[str, tuple[str, dict]]:
    out = {
        k: (text, _cfg(delta, BASE_MULT)) for k, (text, delta) in TOGGLES.items() if k != COMPARATOR
    }
    for base, mult in LR_AXIS:
        text, delta = TOGGLES[base]
        out[f"{base}_m{mult:g}"] = (f"{text}; temporal lr {mult:g}x LoRA", _cfg(delta, mult))
    text, delta = TOGGLES[COMPARATOR]
    out[COMPARATOR] = (text, _cfg(delta, BASE_MULT))
    return out


def write_configs(out_dir: str | Path) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, (text, cfg) in _configs().items():
        p = out / f"{name}.yaml"
        p.write_text(f"# Phase 1 {name}: {text}\n" + yaml.safe_dump(cfg, sort_keys=False))
        paths.append(p)
    return paths


def queue() -> list[tuple[str, int]]:
    """(config, seed) in run order: the 12 at seed 42 (C0 first, it is the gate run), the key
    contrasts at 43 and 44, then the symmetric comparator C0_sym at 42, 43 and 44."""
    runs = [(name, SEED_MAIN) for name in _configs() if name != COMPARATOR]
    runs += [(name, s) for s in SEEDS_KEY for name in KEY_CONTRASTS]
    return runs + [(COMPARATOR, s) for s in (SEED_MAIN, *SEEDS_KEY)]


if __name__ == "__main__":
    target = (
        Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parents[1] / "configs/phase1"
    )
    for p in write_configs(target):
        print(p)
