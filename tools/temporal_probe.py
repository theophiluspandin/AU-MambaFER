"""Temporal intervention probe (D41 W2): does a trained model use frame order and motion?

Evaluates the selected checkpoint on the validation split (test only after final_test.json)
with the frames of every clip intervened on in a fixed, seeded way:
  identity  original order (reference)
  reverse   frames in reverse order
  shuffle   frames in a random order (seed fixed per clip)
  static    the middle frame repeated T times (no motion at all)
Reports UAR/WAR per condition, the drop against identity (overall and per class), and how often
the predicted class changes. A model without a temporal block that pools frames (T1) should be
unchanged by reverse and shuffle, which checks the probe itself.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aumambafer.data.base import ClipDataset  # noqa: E402
from aumambafer.data.cache import ClipCache  # noqa: E402
from aumambafer.data.splits import get_fold, load_splits  # noqa: E402
from aumambafer.engine.metrics import classification_metrics  # noqa: E402
from aumambafer.models import build_model  # noqa: E402
from aumambafer.utils.checkpoint import load_checkpoint  # noqa: E402

CONDITIONS = ("identity", "reverse", "shuffle", "static")
PROBE_SEED = 20261109


def intervene(video: torch.Tensor, condition: str, seed: int) -> torch.Tensor:
    """video [T, C, H, W] -> intervened copy. `seed` fixes the shuffle order for this clip."""
    t = video.shape[0]
    if condition == "identity":
        return video
    if condition == "reverse":
        return video.flip(0)
    if condition == "shuffle":
        g = torch.Generator().manual_seed(seed)
        return video[torch.randperm(t, generator=g)]
    if condition == "static":
        return video[t // 2].expand_as(video).clone()
    raise ValueError(f"unknown condition {condition!r}")


@torch.no_grad()
def probe(model, ds, device, num_classes, batch_size=8, conditions=CONDITIONS, precision="bf16"):
    """Returns {condition: {"metrics": ..., "pred": [...]}} plus deltas against identity."""
    model.eval()
    amp = torch.bfloat16 if precision == "bf16" and torch.device(device).type == "cuda" else None
    out = {}
    labels = torch.tensor([int(ds.labels[i]) for i in range(len(ds))])
    for cond in conditions:
        logits = []
        for s in range(0, len(ds), batch_size):
            batch = torch.stack(
                [
                    intervene(ds[i][0], cond, PROBE_SEED + i)
                    for i in range(s, min(s + batch_size, len(ds)))
                ]
            )
            with torch.autocast(torch.device(device).type, dtype=amp, enabled=amp is not None):
                logits.append(model(batch.to(device)).logits.float().cpu())
        lg = torch.cat(logits)
        out[cond] = {
            "metrics": classification_metrics(lg, labels, num_classes),
            "pred": lg.argmax(1).tolist(),
        }
    ref = out["identity"]
    summary = {}
    for cond in conditions:
        m = out[cond]["metrics"]
        summary[cond] = {
            "uar": m["uar"],
            "war": m["war"],
            "per_class_recall": m["per_class_recall"],
            "uar_drop_pp": 100 * (ref["metrics"]["uar"] - m["uar"]),
            "war_drop_pp": 100 * (ref["metrics"]["war"] - m["war"]),
            "per_class_drop_pp": [
                100 * (a - b)
                for a, b in zip(
                    ref["metrics"]["per_class_recall"], m["per_class_recall"], strict=True
                )
            ],
            "pred_change_rate": sum(
                p != q for p, q in zip(ref["pred"], out[cond]["pred"], strict=True)
            )
            / len(labels),
        }
    return summary


def main() -> None:
    from tools.explain_run import remap  # same path remapping as the visual validation

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir")
    ap.add_argument("--split", choices=("val", "test"), default="val")
    ap.add_argument("--checkpoint", default="best_uar.pt")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, help="smoke test: first N clips, written to <split>_smoke")
    args = ap.parse_args()
    run = Path(args.run_dir)
    if args.split == "test" and not (run / "final_test.json").exists():
        sys.exit("refused: test probe only after the single test evaluation (final_test.json)")
    meta = json.loads((run / "run.json").read_text())
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    cfg["model"]["backbone"]["grad_checkpointing"] = False
    cfg["model"]["backbone"]["pretrained"] = True
    classes = list(cfg["data"]["classes"])
    model = build_model(cfg)
    load_checkpoint(run / args.checkpoint, model)
    model = model.to(args.device)
    cache = ClipCache(remap(meta["cache_dir"]))
    fold = get_fold(load_splits(remap(meta["split_file"])), meta["fold"])
    ids = fold.val if args.split == "val" else fold.test
    ids = ids[: args.limit] if args.limit else ids
    ds = ClipDataset(cache, ids, len(classes), cfg["data"].get("normalization", "clip"))
    res = probe(model, ds, args.device, len(classes), args.batch_size)
    dest = run / "probe" / (f"{args.split}_smoke" if args.limit else args.split)
    dest.mkdir(parents=True, exist_ok=True)
    payload = {
        "run": run.name,
        "split": args.split,
        "checkpoint": args.checkpoint,
        "classes": classes,
        "num_clips": len(ds),
        "seed": PROBE_SEED,
        "conditions": res,
    }
    (dest / "temporal.json").write_text(json.dumps(payload, indent=1))
    for c, r in res.items():
        print(
            f"{c:9s} UAR {100 * r['uar']:.2f}  drop {r['uar_drop_pp']:+.2f} pp  "
            f"pred changed {r['pred_change_rate']:.1%}"
        )
    print("wrote", dest / "temporal.json")


if __name__ == "__main__":
    main()
