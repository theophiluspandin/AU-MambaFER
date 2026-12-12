"""Labelling page for the MELD speaker-selector check (stage S4a/S4b, PLANS/02 §2.2).

Writes one self-contained HTML page with `--n` random dev utterances (fixed seed): three frames
per clip with numbered face-track boxes, plus the annotated speaker name and line. The annotator
ticks every box that shows the speaking person (a camera cut can split one person into several
tracks) or "not visible"; answers are kept in the browser and saved with the button as
meld_speaker_qc.csv (clip_id, tracks: 0-based track indices joined by ";", -1 = not visible).
The page never shows the selectors' picks, so the labels are independent of them.

Example (from the FER folder):
    python github/tools/meld_label_tool.py --tracks cache/meld/face_tracks/dev.jsonl \\
        --root dataset/MELD --out cache/meld/speaker_qc/label_tool.html
"""

from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

COLORS = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (0, 0, 0)]


def frames_at(path: Path, wanted: list[int], short_side: int = 640) -> dict[int, np.ndarray]:
    cap, out, t = cv2.VideoCapture(str(path)), {}, 0
    while len(out) < len(wanted):
        ok, f = cap.read()
        if not ok:
            break
        if t in wanted:
            h, w = f.shape[:2]
            s = short_side / min(h, w)
            out[t] = cv2.resize(f, (round(w * s), round(h * s)))
        t += 1
    cap.release()
    return out


def draw(frame: np.ndarray, t: int, tracks: list[dict]) -> np.ndarray:
    img = frame.copy()
    for k, tr in enumerate(tracks):
        near = [i for i, ft in enumerate(tr["frames"]) if abs(ft - t) <= 2]
        if not near:
            continue
        x0, y0, x1, y1 = tr["boxes"][near[0]]
        c = COLORS[k % len(COLORS)]
        cv2.rectangle(img, (x0, y0), (x1, y1), c, 3)
        cv2.rectangle(img, (x0, max(y0 - 34, 0)), (x0 + 34, max(y0, 34)), c, -1)
        cv2.putText(img, str(k + 1), (x0 + 6, max(y0 - 8, 26)), 0, 0.9, (255, 255, 255), 2)
    return img


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--tracks", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--index", default="cache/meld/dataset_index.csv")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    recs = [json.loads(line) for line in Path(a.tracks).read_text().splitlines() if line]
    recs = [r for r in recs if r["n_frames"] > 0]
    pick = np.random.default_rng(a.seed).choice(len(recs), size=min(a.n, len(recs)), replace=False)
    index = pd.read_csv(a.index, dtype={"clip_id": str}).set_index("clip_id")
    meta = pd.read_csv(Path(a.root) / "dev_sent_emo.csv")
    meta["clip_id"] = (
        "dev_dia" + meta.Dialogue_ID.astype(str) + "_utt" + meta.Utterance_ID.astype(str)
    )
    meta = meta.set_index("clip_id")
    cards = []
    for n, i in enumerate(sorted(pick), 1):
        r = recs[i]
        cid, nf = r["clip_id"], r["n_frames"]
        ts = sorted({0, nf // 2, nf - 1})
        frames = frames_at(Path(a.root) / index.loc[cid, "path"], ts)
        strip = np.concatenate(
            [cv2.resize(draw(frames[t], t, r["tracks"]), (400, 225)) for t in ts if t in frames], 1
        )
        img = base64.b64encode(cv2.imencode(".jpg", strip, [cv2.IMWRITE_JPEG_QUALITY, 80])[1])
        who = html.escape(str(meta.loc[cid, "Speaker"])) if cid in meta.index else "?"
        line = html.escape(str(meta.loc[cid, "Utterance"])) if cid in meta.index else ""
        opts = "".join(
            f'<label><input type="checkbox" name="{cid}" value="{k}"> {k + 1}</label>'
            for k in range(len(r["tracks"]))
        )
        opts += (
            f'<label><input type="checkbox" name="{cid}" value="-1"> not visible / no box</label>'
        )
        cards.append(
            f'<div class="card"><b>{n}. {cid}</b> — speaker: <b>{who}</b> — “{line}”<br>'
            f'<img src="data:image/jpeg;base64,{img.decode()}"><div class="opts">{opts}</div></div>'
        )
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>MELD speaker labels</title>
<style>body{{font-family:sans-serif;margin:16px;max-width:1240px}}.card{{margin:18px 0;padding:10px;
border:1px solid #ccc;border-radius:8px}}img{{max-width:100%}}.opts label{{margin-right:18px;
font-size:18px}}#bar{{position:sticky;top:0;background:#fff;padding:8px 0}}</style></head><body>
<div id="bar"><b>Who is speaking?</b> Tick every box that shows the speaking person (one person can
have several numbers after a camera cut; start / middle / end frames shown).
<span id="count"></span>
<button onclick="save()">Save meld_speaker_qc.csv</button></div>
{"".join(cards)}
<script>
const KEY = "meld_speaker_qc";
const saved = JSON.parse(localStorage.getItem(KEY) || "{{}}");
document.querySelectorAll("input[type=checkbox]").forEach(r => {{
  if ((saved[r.name] || []).includes(r.value)) r.checked = true;
  r.addEventListener("change", () => {{
    const sel = `input[name="${{r.name}}"]:checked`;
    const on = [...document.querySelectorAll(sel)].map(x => x.value);
    if (on.length) saved[r.name] = on; else delete saved[r.name];
    localStorage.setItem(KEY, JSON.stringify(saved)); count(); }});
}});
function count() {{ document.getElementById("count").textContent =
  Object.keys(saved).length + " / {len(cards)} labelled"; }}
function save() {{
  const rows = ["clip_id,tracks"].concat(
    Object.entries(saved).map(([k, v]) => k + "," + v.join(";")));
  if (location.protocol.startsWith("http")) {{  // served by meld_label_server.py: save on disk
    fetch("/save", {{method: "POST", body: rows.join("\\n") + "\\n"}}).then(r => r.text())
      .then(t => alert(t)).catch(e => alert("save failed: " + e));
    return;
  }}
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([rows.join("\\n") + "\\n"], {{type: "text/csv"}}));
  a.download = "meld_speaker_qc.csv"; a.click();
}}
count();
</script></body></html>"""
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"{out}: {len(cards)} clips, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
