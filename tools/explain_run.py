"""Visual validation of one trained run (doc 15): heatmaps, landmarks, AU regions, FACS checks.

usage: python tools/explain_run.py <run_dir> [--split val|test] [--per-class 10] [--deletion]
Writes <run_dir>/viz/<split>/ : figures, metrics.json, README.md. Reads the run read-only
otherwise. The test split is refused unless the run already has final_test.json (doc 15, §5).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aumambafer.data.base import ClipDataset  # noqa: E402
from aumambafer.data.cache import ClipCache  # noqa: E402
from aumambafer.data.splits import get_fold, load_splits  # noqa: E402
from aumambafer.models import build_model  # noqa: E402
from aumambafer.models.au_prior import AU_NAMES  # noqa: E402
from aumambafer.utils import paths  # noqa: E402
from aumambafer.utils.checkpoint import load_checkpoint  # noqa: E402
from aumambafer.viz import figures, metrics  # noqa: E402
from aumambafer.viz.gradcam import attribute, upsample  # noqa: E402
from aumambafer.viz.landmarks import LandmarkDetector  # noqa: E402
from aumambafer.viz.regions import face_hull, region_masks  # noqa: E402

PANEL_SEED = 20261109  # fixed panel: the same clips for every model (doc 15, §5)


def remap(p: str) -> Path:
    """Paths recorded at training time (old data drive) -> current FER_ROOT."""
    return Path(re.sub(r"^.*?/FER(?=/)", paths.get("FER_ROOT"), p, count=1))


def panel(ids: list[str], labels: np.ndarray, per_class: int) -> list[int]:
    rng = np.random.default_rng(PANEL_SEED)
    out = []
    for c in sorted(set(labels.tolist())):
        idx = np.flatnonzero(labels == c)
        out += sorted(rng.choice(idx, size=min(per_class, len(idx)), replace=False).tolist())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir")
    ap.add_argument("--split", choices=("val", "test"), default="val")
    ap.add_argument("--per-class", type=int, default=10)
    ap.add_argument("--checkpoint", default="best_uar.pt")
    ap.add_argument("--deletion", action="store_true", help="faithfulness curves (slower)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    run = Path(args.run_dir)
    if args.split == "test" and not (run / "final_test.json").exists():
        sys.exit("refused: test figures only after the single test evaluation (final_test.json)")
    meta = json.loads((run / "run.json").read_text())
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    cfg["model"]["backbone"]["grad_checkpointing"] = False
    cfg["model"]["backbone"]["pretrained"] = True
    classes = list(cfg["data"]["classes"])
    model = build_model(cfg)
    load_checkpoint(run / args.checkpoint, model)
    model = model.to(args.device).eval()

    cache = ClipCache(remap(meta["cache_dir"]))
    fold = get_fold(load_splits(remap(meta["split_file"])), meta["fold"])
    ids = fold.val if args.split == "val" else fold.test
    ds = ClipDataset(cache, ids, len(classes), cfg["data"].get("normalization", "clip"))
    chosen = panel(ids, ds.labels, args.per_class)
    out = run / "viz" / args.split
    (out / "clips").mkdir(parents=True, exist_ok=True)
    det = LandmarkDetector()
    size = cfg["data"]["image_size"]
    t0, records = time.time(), []
    for k, i in enumerate(chosen):
        video, label = ds[i]
        raw = np.array(cache.frames[ds.rows[i]])  # [T, S, S, 3] uint8, unnormalised
        with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == "cuda"):
            att = attribute(model, video[None].to(args.device))
        heat = upsample(att.gradcam, size)
        apex_t = int(np.argmax(att.apex if att.apex is not None else att.frame_mass))
        lm = det(raw[apex_t])
        rec = {
            "clip_id": ids[i],
            "true": classes[label],
            "pred": classes[att.target],
            "correct": att.target == label,
            "prob": float(att.probs[att.target]),
            "apex_frame": apex_t,
            "face_found": lm is not None,
            "temporal_stability": metrics.temporal_stability(heat),
        }
        if att.rollout is not None:
            rec["gradcam_rollout_corr"] = float(
                np.corrcoef(att.gradcam.ravel(), att.rollout.ravel())[0, 1]
            )
        if lm is not None:
            regions, face = region_masks(lm, size), face_hull(lm, size)
            h = heat[apex_t]
            rec["facs_alignment_true"] = metrics.facs_alignment(h, regions, face, classes[label])
            rec["facs_alignment_pred"] = metrics.facs_alignment(
                h, regions, face, classes[att.target]
            )
            rec["off_face_share"] = metrics.off_face_share(h, face)
            rec["au_importance"] = metrics.au_importance(h, regions, face)
            if k < 3 * len(classes) or not rec["correct"]:
                apex_args = (raw[apex_t], lm, regions, h, rec["au_importance"], rec["true"])
                apex_args += (rec["pred"], rec["prob"], rec["facs_alignment_true"])
                # face-only display (metrics above use the full map) and the full map, kept
                figures.apex_panel(
                    *apex_args,
                    out / "clips" / f"{ids[i]}_apex.png",
                    face=face,
                    off_face=rec["off_face_share"],
                )
                figures.apex_panel(*apex_args, out / "clips" / f"{ids[i]}_apex_full.png")
                faces = []
                for f in raw:
                    flm = det(f)
                    faces.append(None if flm is None else face_hull(flm, size))
                figures.clip_strip(
                    raw,
                    heat,
                    att.apex,
                    att.frame_mass,
                    out / "clips" / f"{ids[i]}_strip.png",
                    f"{ids[i]} · true {rec['true']} · pred {rec['pred']}"
                    f" ({100 * rec['prob']:.0f}%) · heat shown on the face only",
                    faces=faces,
                )
        if args.deletion:
            rec.update(
                metrics.deletion_insertion(
                    model, video[None].to(args.device), att.gradcam, att.target
                )
            )
        records.append(rec)
        print(f"{k + 1}/{len(chosen)} {ids[i]} {rec['true']}->{rec['pred']}", flush=True)
    det.close()
    summary = summarize(records, classes)
    mean_imp = np.array(
        [
            [
                (
                    np.nanmean(
                        [
                            r["au_importance"][a]
                            for r in records
                            if r["true"] == c and "au_importance" in r
                        ]
                    )
                    if any(r["true"] == c and "au_importance" in r for r in records)
                    else np.nan
                )
                for a in AU_NAMES
            ]
            for c in classes
        ]
    )
    figures.class_matrix(classes, np.nan_to_num(mean_imp), out / "class_theory_vs_model.png")
    (out / "metrics.json").write_text(
        json.dumps(
            {
                "run": run.name,
                "split": args.split,
                "checkpoint": args.checkpoint,
                "panel_seed": PANEL_SEED,
                "summary": summary,
                "clips": records,
            },
            indent=1,
            default=float,
        )
        + "\n"
    )
    write_readme(out, run.name, args.split, summary, time.time() - t0)
    print(json.dumps(summary["overall"], indent=1))


def _mean(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(xs)) if xs else None


def summarize(records: list[dict], classes: list[str]) -> dict:
    def block(rs):
        return {
            "n": len(rs),
            "accuracy": _mean([float(r["correct"]) for r in rs]),
            "facs_alignment_true": _mean([r.get("facs_alignment_true") for r in rs]),
            "off_face_share": _mean([r.get("off_face_share") for r in rs]),
            "temporal_stability": _mean([r.get("temporal_stability") for r in rs]),
            "gradcam_rollout_corr": _mean([r.get("gradcam_rollout_corr") for r in rs]),
            "deletion_gap": _mean([r.get("deletion_gap") for r in rs]),
            "insertion_gap": _mean([r.get("insertion_gap") for r in rs]),
            "face_found": _mean([float(r["face_found"]) for r in rs]),
        }

    return {
        "overall": block(records),
        "correct": block([r for r in records if r["correct"]]),
        "wrong": block([r for r in records if not r["correct"]]),
        "per_class": {c: block([r for r in records if r["true"] == c]) for c in classes},
    }


def write_readme(out: Path, run: str, split: str, s: dict, secs: float) -> None:
    def f(x, nd=2):
        return "-" if x is None else f"{x:.{nd}f}"

    rows = "\n".join(
        f"| {c} | {b['n']} | {f(b['accuracy'])} | {f(b['facs_alignment_true'])}"
        f" | {f(b['off_face_share'])} |"
        for c, b in s["per_class"].items()
    )
    o = s["overall"]
    (out / "README.md").write_text(
        f"""# Visual validation · {run} · {split}

Fixed panel (seed {PANEL_SEED}); Grad-CAM on the last ViT block for the predicted class; heat
pooled in MediaPipe landmark AU regions; reference = the model's FACS prior (au_prior.py).
A saliency map shows what the score reacts to, not a causal proof (doc 15, §2).
Figures show the heat on the face only (`*_apex.png`, `*_strip.png`) with the hidden share in
the title; the full maps are kept (`*_apex_full.png`). All numbers use the full maps.

| | value |
|---|---|
| clips | {o['n']} |
| panel accuracy | {f(o['accuracy'])} |
| FACS alignment (1.0 = chance) | {f(o['facs_alignment_true'])} |
| heat outside the face | {f(o['off_face_share'])} |
| frame-to-frame stability | {f(o['temporal_stability'])} |
| Grad-CAM vs rollout correlation | {f(o['gradcam_rollout_corr'])} |
| deletion gap / insertion gap | {f(o['deletion_gap'], 3)} / {f(o['insertion_gap'], 3)} |

| class | n | accuracy | FACS alignment | off-face heat |
|---|---|---|---|---|
{rows}

Figures: `clips/*_apex.png` (face only), `clips/*_apex_full.png`, `clips/*_strip.png`,
`class_theory_vs_model.png`.
Time {secs / 60:.1f} min.
"""
    )


if __name__ == "__main__":
    main()
