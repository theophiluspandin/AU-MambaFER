"""Montages of the per-fold confusion matrices for the README (tiles are the unchanged per-fold figures).
usage: python -I make_montages.py <folder with cm_*.png from gen_cm_folds.py> <output folder>"""
import json, sys, matplotlib
from PIL import Image, ImageDraw, ImageFont
src, out = sys.argv[1].rstrip("/") + "/", sys.argv[2].rstrip("/") + "/"
here = __file__.rsplit("/", 1)[0] + "/" if "/" in __file__ else ""
v1 = json.load(open(here + "v1_sym_decoded.json")); v2 = json.load(open(here + "v2_asym_counts.json"))
F = ImageFont.truetype(matplotlib.get_data_path() + "/fonts/ttf/DejaVuSans.ttf", 34)

def tile(name, lab, w):
    im = Image.open(src + name + ".png").convert("RGB"); im = im.resize((w, int(im.height * w / im.width)), Image.LANCZOS)
    t = Image.new("RGB", (w, im.height + 52), "white"); t.paste(im, (0, 0))
    d = ImageDraw.Draw(t); d.text(((w - d.textlength(lab, font=F)) / 2, im.height + 8), lab, fill="black", font=F)
    return t

def montage(rows, name):
    W = max(sum(t.width for t in r) + 16 * (len(r) - 1) for r in rows); H = sum(max(t.height for t in r) for r in rows) + 24 * (len(rows) - 1)
    m = Image.new("RGB", (W, H), "white"); y = 0
    for r in rows:
        x = 0
        for t in r: m.paste(t, (x, y)); x += t.width + 16
        y += max(t.height for t in r) + 24
    m.save(out + name, optimize=True)

uw = lambda u, w: f"{100*u:.2f} / {100*w:.2f}"
montage([[tile(f"cm_dfew_sym_K{k}_f{f}", f"K={k}, Fold {f}: {uw(v1[f'dfew_sym_K{k}_f{f}']['uar_log'], v1[f'dfew_sym_K{k}_f{f}']['war_log'])}", 1000) for f in range(1, 6)] for k in (1, 3, 5)], "dfew_symmetric_K1_K3_K5_folds.png")
montage([[tile(f"cm_dfew_asym_K3_f{f}", f"Fold {f}: {uw(v2[f'dfew_asym_K3_f{f}']['uar'], v2[f'dfew_asym_K3_f{f}']['war'])}", 1000) for f in range(1, 6)]], "dfew_asymmetric_K3_folds.png")
for tag, d, u, w in (("sym", v1, "uar_log", "war_log"), ("asym", v2, "uar", "war")):
    t = [tile(f"cm_mafw_{tag}_K3_f{f}", f"Fold {f}: {uw(d[f'mafw_{tag}_K3_f{f}'][u], d[f'mafw_{tag}_K3_f{f}'][w])}", 1300) for f in range(1, 6)]
    montage([t[:3], t[3:]], f"mafw_{'symmetric' if tag == 'sym' else 'asymmetric'}_K3_folds.png")
x = v2["ferv39k_asym_K3_s42"]
montage([[tile("cm_ferv39k_asym_K3_s42", f"FERV39K, seed 42: {uw(x['uar'], x['war'])}", 1300)]], "ferv39k_asymmetric_K3.png")
