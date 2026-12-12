"""
AU-MambaFER publication figures, generated from TemporalActionUnitAnchor
(train_AUmobilemamba_*.py / train_AUmambafer_*_paper_aligned.py):

  AU-MambaFER_fig1_paradigm   traditional vs. AU-anchored paradigm, plus real
                              DFEW clips with FACS AU regions and a
                              landmark-measured AU-intensity trace
  AU-MambaFER_fig2_overview   frame strips: onset / mid / apex phase chunks
                              -> visual & anchor branches -> gated fusion
  AU-MambaFER_fig3_pipeline   macro architecture (also saved as
                              architecture_output.{svg,png,pdf})
  AU-MambaFER_fig4_layers     layer details + zoom into the AU head
  AU-MambaFER_fig5_dataflow   token-level data flow: green->yellow colour =
                              target correlation, opacity = impact

Every module drawn maps to code in train_AUmobilemamba_*.py:
  backbone (CLIP ViT-L/14 + LoRALinear on qkv/proj/fc1/fc2) -> feat_proj
  -> AsymmetricTemporalFusion (MambaBlock x3 | TransformerEncoder x2 | gate)
  -> cls_head(mean_T(fused)) + TemporalActionUnitAnchorEvolution(a).

Values that need a trained checkpoint (apex weights, token/prototype
similarities) are drawn as schematic intensities and labelled as such.
AU regions / traces in Fig. 1 come from MediaPipe FaceMesh on real frames
(optional: skipped with a warning if mediapipe is not installed).

Usage:
    python generate_architecture.py                  # all figures, sans-serif
    python generate_architecture.py --font serif     # Times-like (IEEE look)
    python generate_architecture.py --figs 3 5 --out_dir figs/
Default output folder: ./AU-MambaFER_figures/ next to this script.
"""

from __future__ import annotations

import argparse
import itertools
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors as mcolors
from matplotlib.patches import (Circle, FancyArrowPatch, FancyBboxPatch,
                                Polygon, Rectangle)
from PIL import Image

# ============================ Configuration ==================================

# DFEW 16-frame 224x224 clip folders (<root>/<clip_id>/<t>.jpg). Override with the
# DFEW_FRAMES environment variable; the default is relative to FER_ROOT (as in fig/generate_paper_figures.py).
DFEW_FRAMES = os.environ.get(
    "DFEW_FRAMES",
    f"{os.environ.get('FER_ROOT', '.')}/dataset/Dynamic/DFEW/clip/clip_224x224_16f/clip_224x224_16f")
CLIP_HAPPY = "13968"     # DFEW label 1 (Happy): neutral -> smile, clear apex
CLIP_ANGRY = "16031"     # DFEW label 4 (Angry)

T_FRAMES, D_MODEL, K_PROTOS = 16, 512, 3

# Muted academic palette
PAL = dict(
    cyan="#d3ecf3", green="#dcefd8", blue="#dbe5f4", yellow="#faefc3",
    cream="#fdf8e9", pink="#f6dcd6", lavender="#e4dcec", gray="#ececec",
    white="#ffffff", edge="#3a3a3a", arrow="#2b2b2b", text="#141414",
    # saturated mid-tones for tensor bars
    teal="#3f8fa3", olive="#7ea653", mustard="#c9a227",
    # accents
    red="#c8372d", sky="#3aa0c8", lime="#4f9a3c", title_green="#4d6b2f",
    title_blue="#2f6690", train="#a8503a",
)

CMAP_GY = mcolors.LinearSegmentedColormap.from_list(
    "green_yellow", ["#2e9e48", "#7cc35a", "#c8d84e", "#f2cf3c", "#f2b134"])


def phase_chunks(T=T_FRAMES, K=K_PROTOS):
    """Frame ranges of the EMA prototype targets (TemporalActionUnitAnchorEvolution)."""
    out = []
    for k in range(K):
        s, e = int(round(k * T / K)), int(round((k + 1) * T / K))
        out.append((s, max(e, min(T, s + 1))))
    return out


def shade(color, f):
    r, g, b = mcolors.to_rgb(color)
    if f < 1:
        return (r * f, g * f, b * f)
    f -= 1
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


def set_font(kind):
    if kind == "serif":
        fam = {"font.family": "serif",
               "font.serif": ["Times New Roman", "Times", "Nimbus Roman",
                              "Liberation Serif", "DejaVu Serif"],
               "mathtext.fontset": "stix"}
    else:
        fam = {"font.family": "sans-serif",
               "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans",
                                   "DejaVu Sans"],
               "mathtext.fontset": "stixsans"}
    plt.rcParams.update({**fam, "svg.fonttype": "path", "pdf.fonttype": 42})


# ============================ Assets ========================================

def load_clip(vid):
    frames = []
    for t in range(1, T_FRAMES + 1):
        p = os.path.join(DFEW_FRAMES, vid, f"{t}.jpg")
        frames.append(np.asarray(Image.open(p).convert("RGB")))
    return frames


def face_landmarks(frames):
    """[T] list of (468,2) pixel landmarks or None (MediaPipe FaceMesh)."""
    try:
        import mediapipe as mp
    except ImportError:
        print("[warn] mediapipe not installed: AU regions/traces skipped")
        return [None] * len(frames)
    out = []
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                         refine_landmarks=False,
                                         min_detection_confidence=0.3) as fm:
        for f in frames:
            r = fm.process(f)
            if not r.multi_face_landmarks:
                out.append(None)
                continue
            h, w = f.shape[:2]
            out.append(np.array([(p.x * w, p.y * h)
                                 for p in r.multi_face_landmarks[0].landmark]))
    return out


def _mesh_idx(name):
    import mediapipe as mp
    edges = getattr(mp.solutions.face_mesh, name)
    return sorted({i for e in edges for i in e})


def au_regions(lm, emotion):
    """Pixel bboxes (x0,y0,x1,y1) of AU-relevant regions from the FACS prior."""
    if lm is None:
        return []
    def bb(idx, px=4, py=4, down=0.0):
        p = lm[idx]
        x0, y0 = p.min(0)
        x1, y1 = p.max(0)
        return (x0 - px, y0 - py, x1 + px, y1 + py + down * (y1 - y0))
    eyes = _mesh_idx("FACEMESH_LEFT_EYE") + _mesh_idx("FACEMESH_RIGHT_EYE")
    brows = _mesh_idx("FACEMESH_LEFT_EYEBROW") + _mesh_idx("FACEMESH_RIGHT_EYEBROW")
    lips = _mesh_idx("FACEMESH_LIPS")
    if emotion == "Happy":       # AU6 cheek raiser, AU12 lip-corner puller
        return [("AU6", bb(eyes, 5, 4, down=1.6)), ("AU12", bb(lips, 7, 5))]
    # Angry: AU4 brow lowerer + AU7 lid tightener, AU17/23/24 lips/chin
    return [("AU4+7", bb(brows + eyes, 4, 3)), ("AU17/23/24", bb(lips, 6, 4, down=0.6))]


def au_proxy(lms, emotion):
    """Landmark-measured AU-intensity proxy per frame (NaN if no face)."""
    vals = []
    for lm in lms:
        if lm is None:
            vals.append(np.nan)
            continue
        iod = np.linalg.norm(lm[33] - lm[263]) + 1e-6
        if emotion == "Happy":   # AU12: lip-corner distance
            vals.append(np.linalg.norm(lm[61] - lm[291]) / iod)
        else:                    # AU4: brow-eye gap (smaller gap = stronger AU4)
            gap = 0.5 * (np.linalg.norm(lm[105] - lm[159]) +
                         np.linalg.norm(lm[334] - lm[386]))
            vals.append(-gap / iod)
    return np.array(vals)


# ============================ Drawing toolkit ================================

class Canvas:
    def __init__(self, w, h, fs=13.0, scale=0.1):
        self.W, self.H, self.fs = w, h, fs
        self.fig = plt.figure(figsize=(w * scale, h * scale))
        ax = self.fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, w)
        ax.set_ylim(0, h)
        ax.set_aspect("equal")
        ax.set_autoscale_on(False)
        ax.axis("off")
        self.ax = ax
        self.contained = []

    # font sizes relative to the figure's base size
    def F(self, k=1.0):
        return self.fs * k

    # [RAPI] ink metrics: a text's layout box includes ascender/descender space and side bearings,
    # so "centered" text looks off-centre in a box. Measure the drawn glyphs instead.
    _ink_cache = {}

    def ink(self, s, k=1.0, bold=False, italic=False, rot=0):
        """(dx, dy, w, h) in canvas units: ink-box centre offset from the anchor of a
        center/center text, and the ink size."""
        # descenders (g, p, y, comma) should hang below the line, not push the word up: measure a
        # copy with descender letters swapped for same-width letters without one (outside math only)
        parts = s.split("$")
        s = "$".join(q.translate(str.maketrans("gjpqy,;", "oiooo..")) if i % 2 == 0 else q
                     for i, q in enumerate(parts))
        key = (s, self.F(k), bold, italic, rot)
        if key not in Canvas._ink_cache:
            dpi = 1200
            f = plt.figure(figsize=(6, 6), dpi=dpi)
            f.text(0.5, 0.5, s, fontsize=self.F(k), ha="center", va="center", rotation=rot,
                   fontweight="bold" if bold else "normal",
                   fontstyle="italic" if italic else "normal", linespacing=1.12)
            f.canvas.draw()
            img = np.asarray(f.canvas.buffer_rgba())[..., :3].min(axis=2) < 160
            plt.close(f)
            ys, xs = np.where(img)
            u = 1.0 / dpi / 0.1                        # pixels -> canvas units (1 unit = 0.1 in)
            n = img.shape[0]
            Canvas._ink_cache[key] = (((xs.min() + xs.max()) / 2 - n / 2) * u,
                                      (n / 2 - (ys.min() + ys.max()) / 2) * u,
                                      (xs.max() - xs.min()) * u, (ys.max() - ys.min()) * u)
        return Canvas._ink_cache[key]

    def text(self, x, y, s, k=1.0, ha="center", va="center", color=None,
             bold=False, italic=False, z=8, rot=0, ink=True, **kw):
        if ink and ha == "center" and s.strip():
            dx, dy, _, _ = self.ink(s, k, bold, italic, rot)   # [RAPI] centre the glyphs, not the layout box
            x = x - dx
            if va == "center":
                y = y - dy
        return self.ax.text(x, y, s, fontsize=self.F(k), ha=ha, va=va,
                            color=color or PAL["text"],
                            fontweight="bold" if bold else "normal",
                            fontstyle="italic" if italic else "normal",
                            rotation=rot, zorder=z, linespacing=1.12, **kw)

    def box(self, x, y, w, h, label=None, fc="white", ec=None, k=1.0, bold=True,
            ls="-", lw=1.1, r=0.5, z=4, rot=0, color=None, check=True):
        p = FancyBboxPatch((x, y), w, h,
                           boxstyle=f"round,pad=0,rounding_size={r}",
                           fc=fc, ec=ec or PAL["edge"], lw=lw, ls=ls, zorder=z)
        self.ax.add_patch(p)
        t = None
        if label:
            t = self.text(x + w / 2, y + h / 2, label, k=k, bold=bold, z=z + 1,
                          rot=rot, color=color)
            if check:
                self.contained.append((t, p))
        return t

    def panel(self, x, y, w, h, fc, ec, title=None, tcolor=None, k=1.0, r=1.0,
              lw=1.0, ls=(0, (4, 2.5)), z=1, title_pos="tl"):
        self.ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
            fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
        if title:
            if title_pos == "tl":
                self.text(x + 1.0, y + h - 0.8, title, k=k, ha="left", va="top",
                          bold=True, color=tcolor or ec, z=z + 1)
            else:
                self.text(x + w / 2, y + h - 0.8, title, k=k, va="top",
                          bold=True, color=tcolor or ec, z=z + 1)

    def block3d(self, x, y, w, h, d, fc, label=None, k=0.85, z=4, alpha=1.0,
                lcolor="white"):
        ec = shade(fc, 0.55)
        dy = d * 0.7
        faces = [
            Rectangle((x, y), w, h),
            Polygon([(x, y + h), (x + d, y + h + dy), (x + w + d, y + h + dy),
                     (x + w, y + h)]),
            Polygon([(x + w, y), (x + w + d, y + dy), (x + w + d, y + h + dy),
                     (x + w, y + h)]),
        ]
        for p, f in zip(faces, (1.0, 1.35, 0.8)):
            p.set_facecolor(shade(fc, f))
            p.set_edgecolor(ec)
            p.set_linewidth(0.8)
            p.set_alpha(alpha)
            p.set_zorder(z)
            self.ax.add_patch(p)
        if label:
            self.text(x + w / 2, y + h / 2, label, k=k, bold=True, color=lcolor,
                      z=z + 1)

    def op(self, x, y, kind="+", r=1.0, z=9, fc="white"):
        self.ax.add_patch(Circle((x, y), r, fc=fc, ec=PAL["edge"], lw=1.0, zorder=z))
        k = r * 0.6
        kw = dict(color=PAL["edge"], lw=1.0, zorder=z + 1, solid_capstyle="butt")
        if kind == "+":
            self.ax.plot([x - k, x + k], [y, y], **kw)
            self.ax.plot([x, x], [y - k, y + k], **kw)
        elif kind == "x":
            k *= 0.75
            self.ax.plot([x - k, x + k], [y - k, y + k], **kw)
            self.ax.plot([x - k, x + k], [y + k, y - k], **kw)
        else:
            self.text(x, y, kind, k=0.8, z=z + 1, bold=False)

    def arrow(self, pts, color=None, lw=1.1, ls="-", head=True, ms=10, z=6):
        color = color or PAL["arrow"]
        pts = list(pts)
        for (x0, y0), (x1, y1) in zip(pts[:-2], pts[1:-1]):
            self.ax.plot([x0, x1], [y0, y1], color=color, lw=lw, ls=ls, zorder=z,
                         solid_capstyle="round")
        self.ax.add_patch(FancyArrowPatch(
            pts[-2], pts[-1], arrowstyle="-|>" if head else "-",
            mutation_scale=ms, color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0,
            zorder=z))

    def darrow(self, p0, p1, color=None, lw=1.1, ms=9, z=6):
        """Double-headed (loss) arrow."""
        self.ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="<|-|>",
                                          mutation_scale=ms, lw=lw,
                                          color=color or PAL["arrow"], zorder=z))

    def curved(self, p0, p1, rad=0.4, color=None, lw=0.9, ms=7, z=6, ls="-"):
        self.ax.add_patch(FancyArrowPatch(
            p0, p1, arrowstyle="-|>", mutation_scale=ms,
            connectionstyle=f"arc3,rad={rad}", color=color or PAL["arrow"],
            lw=lw, ls=ls, shrinkA=0, shrinkB=0, zorder=z))

    def image(self, arr, x, y, w, h, z=3, alpha=1.0):
        self.ax.imshow(arr, extent=(x, x + w, y, y + h), zorder=z, alpha=alpha,
                       interpolation="bilinear")

    def rect(self, x, y, w, h, ec, lw=1.4, ls=(0, (3, 2)), z=7, fc="none"):
        self.ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, ls=ls,
                                    zorder=z))

    def bracket(self, x0, x1, y, label=None, k=0.95, down=True, z=6, bold=True):
        s = -1 if down else 1
        self.ax.plot([x0, x0, x1, x1], [y, y + s * 0.8, y + s * 0.8, y],
                     color=PAL["edge"], lw=1.0, zorder=z)
        if label:
            self.text((x0 + x1) / 2, y + s * 1.6, label, k=k, bold=bold,
                      va="top" if down else "bottom")

    def chevron(self, x, y, w, h, fc=None, label=None, k=0.9, rot=90):
        """Backbone glyph (pentagon pointing right)."""
        fc = fc or PAL["pink"]
        tip = w * 0.38
        self.ax.add_patch(Polygon(
            [(x, y), (x + w - tip, y), (x + w, y + h / 2), (x + w - tip, y + h),
             (x, y + h)], closed=True, fc=fc, ec=shade(fc, 0.8), lw=0.8, zorder=4))
        if label:
            self.text(x + (w - tip) / 2 + 0.3, y + h / 2, label, k=k, bold=True,
                      rot=rot, z=5)

    def vector(self, x, y, vals, s=1.2, gap=0.0, dots_after=None):
        """Column of grey squares (prediction / label vectors)."""
        n = len(vals)
        for i, v in enumerate(vals):
            yy = y + (n - 1 - i) * (s + gap)
            g = 1.0 - 0.85 * float(np.clip(v, 0, 1))
            self.ax.add_patch(Rectangle((x, yy), s, s, fc=(g, g, g),
                                        ec=PAL["edge"], lw=0.8, zorder=6))
        return (x, y, s, n * (s + gap))

    def token(self, x, y, w, h, val, impact, label=None, k=0.8, z=5, ec=None):
        """Feature block: colour = target correlation, alpha = impact."""
        fc = CMAP_GY(1.0 - float(np.clip(val, 0, 1)))  # 1 -> green (target)
        self.ax.add_patch(Rectangle((x, y), w, h, fc=fc,
                                    alpha=0.18 + 0.82 * float(np.clip(impact, 0, 1)),
                                    ec="none", zorder=z))
        self.ax.add_patch(Rectangle((x, y), w, h, fc="none",
                                    ec=ec or shade(fc[:3], 0.6), lw=0.7, zorder=z + 1))
        if label:
            self.text(x + w / 2, y + h / 2, label, k=k, z=z + 2)

    # ---- layout QA ----------------------------------------------------------
    def report(self, name):
        self.fig.canvas.draw()
        r = self.fig.canvas.get_renderer()
        texts = [t for t in self.ax.texts if t.get_text().strip()]
        bbs = [t.get_window_extent(renderer=r) for t in texts]
        issues = []
        for (i, a), (j, b) in itertools.combinations(enumerate(bbs), 2):
            if ":" in (texts[i].get_text(), texts[j].get_text()):  # [RAPI] legend colon is placed on ink
                continue
            if a.x0 + 1 < b.x1 and b.x0 + 1 < a.x1 and a.y0 + 1 < b.y1 and b.y0 + 1 < a.y1:
                issues.append(f"overlap: {texts[i].get_text()!r} <-> {texts[j].get_text()!r}")
        for t, p in self.contained:
            tb, pb = t.get_window_extent(renderer=r), p.get_window_extent(renderer=r)
            if tb.x0 < pb.x0 - 0.5 or tb.x1 > pb.x1 + 0.5 or tb.y0 < pb.y0 - 0.5 or tb.y1 > pb.y1 + 0.5:
                issues.append(f"exceeds box: {t.get_text()!r}")
        # [RAPI] text crossed by a drawn line or arrow shaft
        segs = []
        for ln in self.ax.lines:
            xy = self.ax.transData.transform(np.c_[ln.get_xdata(), ln.get_ydata()])
            segs += [(xy[i], xy[i + 1]) for i in range(len(xy) - 1)]
        for pa in self.ax.patches:
            if isinstance(pa, FancyArrowPatch):
                for poly in pa.get_path().to_polygons(closed_only=False):  # one sub-path at a time
                    v = self.ax.transData.transform(poly)
                    segs += [(v[i], v[i + 1]) for i in range(len(v) - 1)]
        for t, b in zip(texts, bbs):
            if len(t.get_text()) <= 4 and t.get_text() in ("c", "1", "2", "3", "4", "5", "cos", r"$\sigma$"):
                continue
            x0, x1, y0, y1 = b.x0 + 1.5, b.x1 - 1.5, b.y0 + 1.5, b.y1 - 1.5
            for a_, c_ in segs:
                pts = np.linspace(a_, c_, 40)
                if np.any((pts[:, 0] > x0) & (pts[:, 0] < x1) & (pts[:, 1] > y0) & (pts[:, 1] < y1)):
                    issues.append(f"line crosses text: {t.get_text()!r}"); break
        # [RAPI] text straddling the edge of a box, circle or panel (partly inside, partly out)
        for pa in self.ax.patches:
            if isinstance(pa, FancyArrowPatch) or pa.get_edgecolor()[3] == 0:
                continue
            e = pa.get_window_extent(renderer=r)
            for t, b in zip(texts, bbs):
                ix = min(b.x1, e.x1) - max(b.x0, e.x0); iy = min(b.y1, e.y1) - max(b.y0, e.y0)
                inside = b.x0 >= e.x0 - 1 and b.x1 <= e.x1 + 1 and b.y0 >= e.y0 - 1 and b.y1 <= e.y1 + 1
                if ix > 2 and iy > 2 and not inside and not (e.x0 >= b.x0 - 1 and e.x1 <= b.x1 + 1 and e.y0 >= b.y0 - 1 and e.y1 <= b.y1 + 1):
                    issues.append(f"text on edge of {type(pa).__name__}: {t.get_text()!r}")
        fb = self.fig.bbox
        for t, b in zip(texts, bbs):
            if b.x0 < fb.x0 or b.x1 > fb.x1 or b.y0 < fb.y0 or b.y1 > fb.y1:
                issues.append(f"off canvas: {t.get_text()!r}")
        print(f"[{name}] " + ("layout OK" if not issues else f"{len(issues)} issue(s)"))
        for s in issues:
            print("    " + s)

    def save(self, base):
        kw = dict(facecolor="white", bbox_inches="tight", pad_inches=0.04)  # [RAPI] trim empty margins
        for ext in ("svg", "pdf"):
            self.fig.savefig(f"{base}.{ext}", **kw)
        self.fig.savefig(f"{base}.png", dpi=600, **kw)


def legend_symbols(cv, x, y, items, k=0.9, gap=3.0):
    """Row of (kind, label) legend entries; kind in '+','x','c','ema'."""
    cx = x
    for kind, lab in items:
        if kind == "ema":
            draw_ema(cv, cx, y, r=0.8)
        else:
            cv.op(cx, y, kind, r=0.9)
        t = cv.text(cx + 1.6, y, lab, k=k, ha="left")
        cv.fig.canvas.draw()
        bb = t.get_window_extent(renderer=cv.fig.canvas.get_renderer())
        w = (bb.x1 - bb.x0) / cv.fig.dpi * 10.0
        cx += 1.6 + w + gap


def draw_ema(cv, x, y, r=0.7, color=None):
    """Circular-arrow glyph marking EMA-updated parameters."""
    color = color or PAL["edge"]
    th = np.linspace(np.deg2rad(40), np.deg2rad(330), 30)
    cv.ax.plot(x + r * np.cos(th), y + r * np.sin(th), color=color, lw=1.0, zorder=10)
    cv.ax.add_patch(FancyArrowPatch(
        (x + r * np.cos(th[-2]), y + r * np.sin(th[-2])),
        (x + r * np.cos(th[-1]) + 0.05, y + r * np.sin(th[-1]) + 0.25),
        arrowstyle="-|>", mutation_scale=6, color=color, lw=0.9, zorder=10))


# ============================ Fig. 1 =========================================

def fig1_paradigm(happy, angry, lm_h, lm_a):
    cv = Canvas(74, 56, fs=13)  # original font size (owner 2026-12-08)
    ax = cv.ax

    # ---------------- (a) paradigm comparison ---------------------------------
    cv.panel(1, 31.5, 72, 23.5, "#f7f7f7", "#9b9b9b", ls="-", r=1.6, lw=1.2)
    fx, fy, fw, fh = 3.0, 35.5, 13.0, 15.5
    ax.add_patch(Rectangle((fx, fy), fw, fh, fc="#222222", ec="none", zorder=2))
    cv.image(happy[-1], fx + 1.6, fy + 1.4, fw - 3.2, fh - 2.8, z=3)
    for i in range(6):
        for xx in (fx + 0.35, fx + fw - 1.15):
            ax.add_patch(Rectangle((xx, fy + 1.0 + i * 2.4), 0.8, 1.2, fc="white",
                                   ec="none", zorder=3))
    ax.add_patch(Polygon([(fx + fw - 3.2, fy + 1.6), (fx + fw - 1.9, fy + 2.6),
                          (fx + fw - 3.2, fy + 3.6)], fc="#f39c12", ec="white",
                         lw=0.6, zorder=4))

    yb, yg = 47.0, 39.0          # blue (traditional) / green (ours) lanes
    blue, green = PAL["sky"], PAL["lime"]
    dash = (0, (3, 1.6))
    cv.chevron(19.0, 35.0, 8.5, 16.5, label="Backbone", k=0.95)
    cv.arrow([(fx + fw, yb), (19.0, yb)], color=blue, lw=2.2, ms=12)
    cv.arrow([(fx + fw, yg), (19.0, yg)], color=green, lw=2.2, ls=dash, ms=12)
    cv.box(30.0, yb - 2.6, 12.5, 5.2, "Temporal\nPooling", fc="white", k=0.85)
    cv.box(45.0, yb - 2.6, 12.5, 5.2, "Linear\nClassifier", fc="white", k=0.85)
    cv.box(30.0, yg - 2.6, 12.5, 5.2, "Mamba SSM\nDynamics", fc=PAL["pink"],
           ec=PAL["red"], ls=(0, (3, 2)), k=0.85)
    cv.box(45.0, yg - 2.6, 12.5, 5.2, "FACS-AU\nPrototypes", fc=PAL["pink"],
           ec=PAL["red"], ls=(0, (3, 2)), k=0.85)
    for (x0, x1) in [(27.5, 30.0), (42.5, 45.0), (57.5, 60.6)]:
        cv.arrow([(x0, yb), (x1, yb)], color=blue, lw=2.2, ms=12)
        cv.arrow([(x0, yg), (x1, yg)], color=green, lw=2.2, ls=dash, ms=12)
    # outputs: opaque logits vs. AU-explained logits
    ax.add_patch(Rectangle((60.8, yb - 1.6), 2.6, 3.2, fc="#5b6f7d", ec="none", zorder=5))
    ax.add_patch(Rectangle((60.8, yg - 1.6), 2.6, 3.2, fc=green, ec="none", zorder=5))
    # paradigm legend on the right edge
    cv.arrow([(69.4, 50.5), (69.4, 36.0)], color=blue, lw=2.2, ms=12)
    cv.text(71.2, 43.2, "Traditional", k=0.75, rot=-90, color=blue, bold=True)
    cv.arrow([(66.6, 36.0), (66.6, 50.5)], color=green, lw=2.2, ls=dash, ms=12)
    cv.text(64.9, 43.2, "Ours", k=0.75, rot=90, color=green, bold=True)
    cv.text(38.0, 33.2, "(a)", k=0.95, bold=True)

    # ---------------- (b) real clips with AU regions --------------------------
    cv.panel(1, 1.0, 72, 29.5, "#ece6f2", "#a99abd", ls="-", r=1.6, lw=1.2)
    idx = list(range(0, T_FRAMES, 2))           # 8 frames: t = 1, 3, ..., 15
    s = 7.6
    x0 = 6.0
    rows = [("Happy", happy, lm_h, 17.6), ("Angry", angry, lm_a, 6.2)]
    for emo, frames, lms, y in rows:
        cv.text(3.4, y + s / 2, emo, k=0.95, rot=90, bold=True)
        for j, t in enumerate(idx):
            fx0 = x0 + j * s
            cv.image(frames[t], fx0, y, s, s, z=3)
            for name, (bx0, by0, bx1, by1) in au_regions(lms[t], emo):
                bx0, bx1 = np.clip([bx0, bx1], 1, 223)
                by0, by1 = np.clip([by0, by1], 1, 223)
                cv.rect(fx0 + bx0 / 224 * s, y + s - by1 / 224 * s,
                        (bx1 - bx0) / 224 * s, (by1 - by0) / 224 * s,
                        ec=PAL["red"], lw=1.1, ls="-", z=7)
        prox = au_proxy([lms[t] for t in idx], emo)
        ok = ~np.isnan(prox)
        if ok.sum() >= 2:
            p = (prox - np.nanmin(prox)) / (np.nanmax(prox) - np.nanmin(prox) + 1e-8)
            xs = x0 + (np.arange(len(idx)) + 0.5) * s
            ys = y + 0.9 + p * (s - 1.8)
            ax.plot(xs[ok], ys[ok], color="#18c0e8", lw=1.6, ls=(0, (4, 2.2)),
                    zorder=8, marker="o", ms=2.6, mfc="#18c0e8", mec="white", mew=0.4)
        au_lab = "AU6 · AU12" if emo == "Happy" else "AU4+7 · AU17/23/24"
        cv.text(x0 + 8 * s, y + s + 0.8, au_lab, k=0.7, ha="right", va="bottom",
                color=PAL["red"], bold=True)
    cv.text(x0, 17.6 + s + 0.8, "(b)   t = 1 → 15", k=0.8, ha="left", va="bottom",
            bold=True)
    # symbol key
    ky = 3.4
    cv.rect(x0, ky - 0.7, 2.0, 1.4, ec=PAL["red"], ls="-", lw=1.1)
    cv.text(x0 + 2.6, ky, "AU region from FACS prior", k=0.68, ha="left")
    ax.plot([x0 + 31.0, x0 + 35.0], [ky, ky], color="#18c0e8", lw=1.6,
            ls=(0, (4, 2.2)), zorder=8)
    cv.text(x0 + 35.6, ky, "landmark AU-intensity proxy", k=0.68, ha="left")
    return cv


# ============================ Fig. 2 =========================================

def fig2_overview(frames):
    cv = Canvas(136, 36.5, fs=13)  # [RAPI] canvas fitted to content (was 143 x 42)
    ax = cv.ax
    s = 6.3
    x0 = 2.0
    chunks = phase_chunks()
    names = ["onset", "mid", "apex"]
    ecs = [PAL["sky"], "#8a8a8a", PAL["red"]]
    states = ["neutral", "rising", "happy"]
    t = np.arange(T_FRAMES)
    alpha = np.exp(-0.5 * ((t - 12.5) / 2.8) ** 2)       # schematic apex weights
    alpha = 0.15 + 0.85 * alpha / alpha.max()

    def strip(y, faded):
        for i, f in enumerate(frames):
            cv.image(f, x0 + i * s, y, s, s, z=3)
            if faded:
                ax.add_patch(Rectangle((x0 + i * s, y), s, s, fc="white",
                                       alpha=0.72 * (1 - alpha[i]), ec="none", zorder=4))

    # top strip: chunks define the K = 3 prototype targets
    yt = 26.0
    strip(yt, faded=False)
    for k, (a, b) in enumerate(chunks):
        cv.rect(x0 + a * s + 0.25, yt + 0.25, (b - a) * s - 0.5, s - 0.5, ec=ecs[k], lw=2.0)
        cv.text(x0 + (a + b) / 2 * s, yt + s + 1.3, f"{names[k]}  (k = {k + 1})",
                k=0.95, bold=True)
        cv.bracket(x0 + a * s + 0.4, x0 + b * s - 0.4, yt - 0.8, states[k], k=0.9)

    # bottom strip: opacity follows apex attention
    yl = 7.0
    strip(yl, faded=True)
    top = np.argsort(alpha)[-4:]
    a0, a1 = top.min(), top.max() + 1
    cv.rect(x0 + a0 * s + 0.25, yl + 0.25, (a1 - a0) * s - 0.5, s - 0.5, ec=PAL["red"], lw=2.0)
    cv.text(x0 + (a0 + a1) / 2 * s, yl + s + 1.3, "apex frames", k=0.95, bold=True)
    cv.text(x0 + 5 * s, yl + s + 1.3, r"opacity $\propto$ apex weight $\alpha_t$ (schematic)",
            k=0.85, italic=True, color="#444444")
    cv.bracket(x0 + 0.4, x0 + a0 * s - 0.4, yl - 0.8, r"low $\alpha_t$", k=0.9)
    cv.bracket(x0 + a0 * s + 0.4, x0 + a1 * s - 0.4, yl - 0.8, r"high $\alpha_t$", k=0.9)

    # branches + merge
    bx = x0 + 16 * s + 6.0
    cv.arrow([(x0 + 16 * s + 0.6, yt + s / 2), (bx, yt + s / 2)], lw=1.4)
    cv.arrow([(x0 + 16 * s + 0.6, yl + s / 2), (bx, yl + s / 2)], lw=1.4)
    cv.box(bx, yt + s / 2 - 3.2, 25.0, 6.4, "Visual Branch\n(Mamba SSM ×3)",
           fc="#fbe3c8", ec="#9c6b3b", r=1.4, k=0.9)
    cv.box(bx, yl + s / 2 - 3.2, 25.0, 6.4, "Anchor Branch\n(Transformer ×2)",
           fc="#cfe6f5", ec="#3d6f93", r=1.4, k=0.9)
    mx = bx + 12.5
    cv.arrow([(mx, yt + s / 2 - 3.2), (mx, 22.4)], lw=1.4)
    cv.arrow([(mx, yl + s / 2 + 3.2), (mx, 17.8)], lw=1.4)
    cv.box(mx - 8.5, 17.8, 17.0, 4.6, "Gated Fusion", fc="white", r=1.2, k=0.95)  # [RAPI]
    return cv


# ============================ Fig. 3 =========================================

def fig3_pipeline(frames):
    cv = Canvas(143, 52, fs=13)  # original font size
    ax = cv.ax
    yu, yc, yl = 34.0, 25.0, 16.0          # upper / centre / lower lanes

    # --- top legend -------------------------------------------------------------
    ly = 49.2
    lx = 2.0
    # [RAPI] legend spacing measured on the drawn ink, not on text boxes: italic math symbols carry
    # side bearings that made the gap before ":" uneven. Every entry: symbol ink, G, ":" ink, S, label ink.
    G, S = 0.30, 0.75
    def ink(s_, bold):
        """(left bearing, ink width) of a text in canvas units, measured by rendering it alone."""
        f_ = plt.figure(figsize=(4, 1), dpi=1200); t_ = f_.text(0.05, 0.5, s_, fontsize=cv.F(0.85),
                                                                  fontweight="bold" if bold else "normal")
        f_.canvas.draw(); img = np.asarray(f_.canvas.buffer_rgba())[..., :3].min(axis=2) < 200
        cols = np.where(img.any(axis=0))[0]; x0 = t_.get_window_extent().x0
        plt.close(f_)
        return (cols[0] - x0) / 1200 * 10, (cols[-1] - cols[0] + 1) / 1200 * 10
    def put(x_ink, s_, bold=True):                    # place text so its ink starts at x_ink
        lb, w_ = ink(s_, bold); cv.text(x_ink - lb, ly, s_, k=0.85, ha="left", bold=bold)
        return x_ink + w_
    def entry(x_sym_end, label):
        return put(put(x_sym_end + G, ":") + S, label) + 4.2
    for sym, lab in ((r"$T$", "Frames (16)"), (r"$D$", "Feature Dim (512)"), (r"$C$", "Classes"),
                     (r"$\ell_{ce}$", "CE Loss"), (r"$\mathcal{L}_{AU}$", "AU Losses")):
        lx = entry(put(lx, sym), lab)
    cv.arrow([(lx, ly), (lx + 4.0, ly)], lw=1.3)
    lx = entry(lx + 4.0 - 0.13, "Forward")  # arrow head ink stops ~0.13 before its end point
    cv.chevron(lx, ly - 1.0, 2.6, 2.0)
    entry(lx + 2.6, "Backbone (frozen + LoRA)")

    # --- bottom band + section separators ------------------------------------------
    ax.add_patch(Rectangle((0.5, 0.6), 142.0, 5.2, fc=PAL["lavender"], ec="none", zorder=1))
    secs = [(0.5, 19.5, "Video"), (19.5, 58.0, "Frame Encoding"),
            (58.0, 112.0, "Asymmetric Temporal Modeling"),
            (112.0, 142.5, "AU-Anchored Prediction")]
    for a, b, name in secs:
        cv.text((a + b) / 2, 3.2, name, k=1.1, bold=True)
    for xsep in (19.5, 58.0, 112.0):
        ax.plot([xsep, xsep], [0.6, 46.8], color="#333333", lw=1.1, ls=(0, (4, 3)), zorder=2)

    # --- video stack (real frames) ---------------------------------------------------
    s = 8.0
    for i, t in enumerate([0, 3, 6]):
        cv.image(frames[t], 4.0 + i * 0.9, 37.0 - i * 3.2, s, s, z=3 + i)
    for dy in (-1.2, 0.0, 1.2):
        ax.add_patch(Circle((9.0, 28.6 + dy), 0.28, fc=PAL["edge"], ec="none", zorder=9))
    for i, t in enumerate([10, 13, 15]):
        cv.image(frames[t], 4.0 + i * 0.9, 18.5 - i * 3.2, s, s, z=6 + i)
    cv.text(10.0, 9.4, r"$T\times3\times224\times224$", k=0.85, bold=True)

    # --- frame encoding ---------------------------------------------------------------
    cv.arrow([(14.6, yc), (21.0, yc)], lw=1.3)
    cv.text(17.6, yc + 1.4, r"$x_t$", k=0.9, bold=True)
    cv.chevron(21.3, yc - 9.0, 8.0, 18.0, label="ViT-L/14 + LoRA", k=0.85)
    cv.text(27.2, yc - 11.0, "shared, per frame", k=0.7, italic=True, color="#444444")  # [RAPI] off the separator
    cv.arrow([(29.6, yc), (31.6, yc)], lw=1.3)
    cv.block3d(31.8, yc - 1.4, 11.0, 2.8, 1.6, PAL["teal"], label="[CLS]", k=0.75)
    cv.text(37.3, yc - 3.2, r"$T\times1024$", k=0.85, bold=True, va="top")
    cv.arrow([(44.6, yc), (46.2, yc)], lw=1.3)
    cv.box(46.4, yc - 2.6, 4.2, 5.2, "Proj", fc="white", k=0.72, r=0.6)
    cv.arrow([(50.8, yc), (52.2, yc)], lw=1.3)
    cv.block3d(52.4, yc - 1.4, 3.2, 2.8, 1.4, PAL["teal"])
    cv.text(54.0, yc - 3.2, r"$T\!\times\!D$", k=0.85, bold=True, va="top")

    # [RAPI] labels under/over 3-D blocks are centred on the block's front face, like its 'T'
    # --- temporal branches --------------------------------------------------------------
    cv.arrow([(57.3, yc), (59.0, yc), (59.0, yu), (60.6, yu)], lw=1.3)
    cv.arrow([(59.0, yc), (59.0, yl), (60.6, yl)], lw=1.3)
    for lane, col, lab, name, rep in ((yu, PAL["olive"], "v", "Mamba Block", r"$\times3$"),
                                      (yl, PAL["mustard"], "a", "Transformer", r"$\times2$")):
        cv.block3d(60.8, lane - 1.4, 5.0, 2.8, 1.4, col, label="T", k=0.7)
        cv.text(63.3, lane - 3.2, r"$T\!\times\!D$", k=0.85, bold=True, va="top")
        cv.arrow([(67.3, lane), (69.0, lane)], lw=1.3)
        cv.box(69.2, lane - 7.6, 6.0, 15.2, None, fc="white", r=1.6)
        _, _, _, hn = cv.ink(name, 0.88, True, False, 90); _, _, _, hr = cv.ink(rep, 1.0, True)
        tot = hn + 1.6 + hr                                    # [RAPI] name and count centred as one group
        cv.text(72.2, lane + tot / 2 - hn / 2, name, k=0.88, bold=True, rot=90)
        cv.text(72.2, lane - tot / 2 + hr / 2, rep, k=1.0, bold=True)
        cv.arrow([(75.4, lane), (77.0, lane)], lw=1.3)
        cv.block3d(77.2, lane - 1.4, 5.0, 2.8, 1.4, col, label="T", k=0.7)
        cv.text(79.7, lane - 3.2, r"$T\!\times\!D$", k=0.85, bold=True, va="top")
        cv.text(79.7, lane + 3.4, rf"$\mathbf{{{lab}}}$", k=1.0)
    gx = 87.0
    cv.arrow([(83.7, yu), (gx - 0.2, yu)], lw=1.3)
    cv.arrow([(83.7, yl), (gx - 0.2, yl)], lw=1.3)
    cv.box(gx, 9.5, 6.0, 31.0, None, fc="white", r=1.6)
    cv.text(gx + 3.0, 9.5 + 31.0 / 2, "Gated Fusion", k=0.95, bold=True, rot=90)  # [RAPI] box centre
    cv.arrow([(gx + 6.2, yu), (98.0, yu)], lw=1.3)
    cv.block3d(98.2, yu - 1.4, 5.0, 2.8, 1.4, "#5d9d8a", label="T", k=0.7)
    cv.text(100.7, yu - 3.2, r"$T\!\times\!D$", k=0.85, bold=True, va="top")
    cv.text(100.7, yu + 3.4, "fused", k=0.9, bold=True)
    # anchor features bypass to the AU head
    cv.arrow([(85.0, yl), (85.0, 8.0), (108.0, 8.0), (108.0, yl), (113.6, yl)], lw=1.3)
    cv.text(100.8, 9.5, r"anchor feats $\mathbf{a}$", k=0.8, bold=True)  # [RAPI]
    cv.arrow([(104.6, yu), (113.6, yu)], lw=1.3)

    # --- prediction ----------------------------------------------------------------------------
    cv.box(113.8, yu - 6.0, 6.0, 12.0, None, fc="white", r=1.6)
    cv.text(116.8, yu, "Mean, MLP", k=0.85, bold=True, rot=90)
    cv.box(113.8, yl - 6.0, 6.0, 12.0, None, fc=PAL["yellow"], r=1.6)
    cv.text(116.8, yl, "AU Head", k=0.85, bold=True, rot=90)
    vz = [0.9, 0.2, 0.35, 0.1, 0.5, 0.15, 0.25]
    cv.arrow([(120.0, yu), (122.0, yu)], lw=1.3)
    cv.vector(122.2, yu - 4.2, vz, s=1.2)
    cv.text(122.8, yu + 5.6, r"$\mathbf{z}_{lin}$", k=0.95)
    cv.arrow([(120.0, yl), (122.0, yl)], lw=1.3)
    cv.vector(122.2, yl - 4.2, [0.8, 0.3, 0.2, 0.15, 0.4, 0.1, 0.2], s=1.2)
    cv.text(123.1, yl - 5.4, r"$\mathbf{z}_{anc}$", k=0.95, va="top")
    ox = 127.6
    cv.arrow([(123.6, yu - 4.4), (123.6, yu - 6.0), (ox, yu - 6.0), (ox, yc + 1.0)], lw=1.3)
    cv.arrow([(123.6, yl + 4.4), (123.6, yl + 6.0), (ox, yl + 6.0), (ox, yc - 1.0)], lw=1.3)
    cv.op(ox, yc, "+", r=1.0)
    cv.arrow([(ox + 1.0, yc), (130.6, yc)], lw=1.3)
    cv.vector(130.8, yc - 4.2, [0.95, 0.2, 0.3, 0.1, 0.45, 0.1, 0.2], s=1.2)
    cv.text(131.4, yc + 5.6, r"$\hat{y}$", k=1.0)  # [RAPI]
    cv.vector(137.6, yc - 4.2, [1, 0, 0, 0, 0, 0, 0], s=1.2)
    cv.text(138.2, yc + 5.6, "Label", k=0.85, bold=True)  # [RAPI]
    cv.darrow((132.4, yc + 1.2), (137.2, yc + 1.2), ms=8)
    cv.text(134.8, yc + 2.6, r"$\ell_{ce}$", k=0.95)
    cv.text(134.6, yc - 5.4, "$+\\ \\mathcal{L}_{AU}$\n(align, geo, KL)", k=0.7,
            color=PAL["train"], va="top")  # [RAPI]
    return cv


# ============================ Fig. 4 =========================================

def fig4_layers():
    cv = Canvas(76, 84, fs=13)  # original font size
    ax = cv.ax

    def row_title(y, s):
        cv.text(1.5, y + 4.2, s, k=1.0, bold=True, ha="left")

    def chain(y, items, x=6.4, gap=2.4):
        """Boxes left->right joined by arrows; returns right edge."""
        for i, (lab, w) in enumerate(items):
            if i:
                cv.arrow([(x - gap + 0.2, y), (x - 0.2, y)])
            cv.box(x, y - 2.0, w, 4.0, lab, k=0.95)
            x += w + gap
        return x - gap

    # --- Row 1: Mamba block ------------------------------------------------------------
    y = 76.0
    row_title(y, "Mamba Block  (visual branch, ×3)")
    cv.text(2.5, y, r"$\mathbf{x}$", k=1.1)
    cv.arrow([(3.6, y), (6.2, y)])
    xe = chain(y, [("LN", 6.0), ("Mamba SSM", 18.0), ("Dropout", 11.0)])
    cv.arrow([(xe + 0.2, y), (xe + 2.0, y)])
    cv.op(xe + 3.0, y, "+")
    cv.arrow([(xe + 4.0, y), (xe + 7.4, y)])
    cv.arrow([(4.8, y), (4.8, y - 3.6), (xe + 3.0, y - 3.6), (xe + 3.0, y - 1.0)])

    # --- Row 2: Transformer layer ---------------------------------------------------------
    y = 62.5
    row_title(y, "Transformer Layer  (anchor branch, ×2, pre-LN)")
    cv.text(2.5, y, r"$\mathbf{x}$", k=1.1)
    cv.arrow([(3.6, y), (6.2, y)])
    xe = chain(y, [("LN", 6.0), ("Self-attention", 21.0)])  # [RAPI] wider box
    cv.arrow([(xe + 0.2, y), (xe + 2.0, y)])
    cv.op(xe + 3.0, y, "+")
    cv.arrow([(4.8, y), (4.8, y - 3.6), (xe + 3.0, y - 3.6), (xe + 3.0, y - 1.0)])
    x2 = xe + 4.0
    cv.arrow([(x2, y), (x2 + 4.6, y)])
    xe2 = chain(y, [("LN", 6.0), ("FFN", 9.0)], x=x2 + 4.8)
    cv.arrow([(xe2 + 0.2, y), (xe2 + 2.0, y)])
    cv.op(xe2 + 3.0, y, "+")
    cv.arrow([(x2 + 2.0, y), (x2 + 2.0, y + 2.8), (xe2 + 3.0, y + 2.8), (xe2 + 3.0, y + 1.0)])
    cv.arrow([(xe2 + 4.0, y), (xe2 + 6.4, y)])

    # --- Row 3: gated fusion --------------------------------------------------------------
    y = 49.0
    cv.text(1.5, y + 5.0, "Gated Fusion", k=1.0, bold=True, ha="left")  # [RAPI] title raised for the input arrows
    cv.text(2.2, y + 2.6, r"$\mathbf{v}$", k=1.0)
    cv.text(2.2, y - 2.6, r"$\mathbf{a}$", k=1.0)
    cv.arrow([(3.4, y + 2.6), (7.0, y + 2.6), (7.0, y + 1.05)], ms=8)  # [RAPI] longer runs, clear turn before the glyph
    cv.arrow([(3.4, y - 2.6), (7.0, y - 2.6), (7.0, y - 1.05)], ms=8)
    cv.op(7.0, y, "c")
    cv.arrow([(8.0, y), (9.8, y)])
    xe = chain(y, [(r"Linear", 9.0), ("LN", 5.0)], x=10.0)
    cv.arrow([(xe + 0.2, y), (xe + 2.0, y)])
    cv.op(xe + 3.0, y, r"$\sigma$")
    cv.text(xe + 3.0, y + 2.2, r"$g$", k=1.0)
    cv.arrow([(xe + 4.0, y), (xe + 6.2, y)])
    xe = chain(y, [(r"$g\,\mathbf{v}+(1-g)\,\mathbf{a}$", 19.0), ("LN", 5.0)], x=xe + 6.4)
    cv.arrow([(xe + 0.2, y), (xe + 3.4, y)])
    cv.text(xe + 3.8, y, "fused", k=0.9, ha="left", bold=True)

    # --- Row 4: AU head (macro) + zoom ------------------------------------------------------
    y = 35.5
    row_title(y, "AU-Anchored Head")
    cv.text(2.5, y, r"$\mathbf{a}$", k=1.1)
    cv.arrow([(3.6, y), (6.2, y)])
    xe = chain(y, [("Dual Pooling", 17.0), (r"cos$(\cdot,P)$", 12.0),  # [RAPI] wider boxes
                   (r"$\div\,\tau_c$", 8.0), (r"LSE$_K$", 8.0)])
    cv.arrow([(xe + 0.2, y), (xe + 3.0, y)])
    cv.text(xe + 3.4, y, r"$\mathbf{z}_{anc}$", k=1.0, ha="left")
    ax.plot([6.4, 1.5], [y - 2.0, 31.9], color="#555555", lw=0.9, ls=(0, (1, 2)), zorder=2)
    ax.plot([23.4, 74.5], [y - 2.0, 31.9], color="#555555", lw=0.9, ls=(0, (1, 2)), zorder=2)

    # --- Detail: dual temporal pooling (green) -------------------------------------------------
    cv.panel(1.5, 18.6, 43.0, 13.3, PAL["green"], "#6f8f5e", "Dual Temporal Pooling",
             tcolor=PAL["title_green"], k=0.9)
    ya_m, ya_l = 27.4, 22.2            # mean lane / apex lane
    cv.text(2.6, 24.8, r"$\mathbf{a}$", k=1.05)
    ax.plot([3.6, 4.6], [24.8, 24.8], color=PAL["arrow"], lw=1.1, zorder=6)
    ax.plot([4.6, 4.6], [19.1, ya_m], color=PAL["arrow"], lw=1.1, zorder=6)
    cv.arrow([(4.6, ya_m), (6.8, ya_m)])
    cv.box(7.0, ya_m - 1.7, 9.0, 3.4, r"Mean$_T$", k=0.85)
    cv.arrow([(4.6, ya_l), (6.8, ya_l)])
    for i, lab in enumerate(["Linear", "tanh", "Linear"]):
        cv.box(7.0 + i * 3.3, ya_l - 2.4, 3.0, 4.8, None, r=0.35)  # [RAPI] shorter, clear of the bypass
        cv.text(8.5 + i * 3.3, ya_l, lab, k=0.7, bold=True, rot=-90)  # [RAPI]
    cv.arrow([(16.9, ya_l), (18.4, ya_l)])
    cv.box(18.6, ya_l - 1.7, 8.4, 3.4, r"softmax$_T$", k=0.8)  # [RAPI]
    cv.arrow([(27.2, ya_l), (29.4, ya_l)])
    cv.text(28.3, ya_l + 1.1, r"$\alpha$", k=0.9)
    cv.op(30.4, ya_l, "x")
    cv.arrow([(4.6, 19.1), (30.4, 19.1), (30.4, ya_l - 1.0)], ms=8)  # [RAPI] bypass 0.6 below the stack
    cv.arrow([(31.4, ya_l), (35.0, ya_l), (35.0, 23.9)], ms=8)
    cv.text(33.0, ya_l + 1.1, r"$\Sigma_t$", k=0.85)
    cv.arrow([(16.2, ya_m), (35.0, ya_m), (35.0, 25.9)], ms=8)
    cv.text(31.0, ya_m + 1.1, r"$\bar{\mathbf{f}}$", k=0.9)  # [RAPI] clear of the panel title
    cv.text(33.0, ya_l - 1.5, r"$\mathbf{f}_{apex}$", k=0.75, va="top")
    cv.op(35.0, 24.9, "c")
    cv.arrow([(36.0, 24.9), (38.0, 24.9)])
    cv.box(38.2, 19.8, 3.4, 10.4, None, r=0.35)
    cv.text(39.9, 25.0, "Lin·LN·GELU", k=0.7, bold=True, rot=-90)  # [RAPI]

    # --- Detail: AU prototype bank (blue) -------------------------------------------------------
    cv.panel(1.5, 3.4, 43.0, 13.8, PAL["blue"], "#5f7fa6", "AU Prototype Bank",
             tcolor=PAL["title_blue"], k=0.9)
    yb = 10.6
    cv.box(2.8, yb - 2.4, 10.4, 4.8, "FACS prior\n" r"$M_{C\times17}$", k=0.8)
    cv.arrow([(13.4, yb), (15.2, yb)])
    cv.box(15.4, yb - 1.8, 8.4, 3.6, "softmax", k=0.82)
    cv.text(19.6, yb - 3.1, r"init $M\!+\!0.1$", k=0.65, va="top", color="#333333")
    cv.arrow([(24.0, yb), (25.8, yb)])
    cv.op(26.8, yb, "x")
    cv.box(23.6, 4.4, 5.6, 3.0, r"$E_{17\times D}$", k=0.72, bold=False)
    cv.arrow([(26.8, 7.6), (26.8, yb - 1.0)], ms=8)
    cv.arrow([(27.8, yb), (30.6, yb)])
    cv.op(31.6, yb, "+")
    cv.box(30.0, 4.4, 7.4, 3.0, r"$R_{C\times K\times D}$", k=0.66, bold=False)
    draw_ema(cv, 38.6, 5.9, r=0.7)
    cv.arrow([(31.6, 7.6), (31.6, yb - 1.0)], ms=8)
    cv.arrow([(32.6, yb), (38.0, yb)])
    cv.text(35.4, yb + 1.2, r"$\ell_2$", k=0.85)
    cv.text(38.3, yb, r"$P$", k=1.05, ha="left")

    # --- similarity -> LogSumExp ------------------------------------------------------------------
    yc = 17.9
    cv.arrow([(41.8, 25.0), (49.0, 25.0), (49.0, yc + 1.5)])
    cv.text(46.7, 26.2, r"$\mathbf{g}$", k=0.95)  # [RAPI] off the panel border
    cv.arrow([(40.2, yb), (49.0, yb), (49.0, yc - 1.5)])
    cv.op(49.0, yc, "cos", r=1.5)  # [RAPI] room for the larger label
    cv.arrow([(50.5, yc), (52.6, yc)])
    cv.text(56.3, yc + 2.8, r"$B\!\times\!C\!\times\!K$", k=0.55, va="bottom")  # [RAPI]
    cv.box(52.8, yc - 2.2, 7.0, 4.4, r"$\div\,\tau_c$", k=0.95)
    cv.text(56.3, yc - 3.2, r"$\tau_c\!\in\![0.03,0.3]$", k=0.62, va="top")
    cv.arrow([(60.0, yc), (62.0, yc)])
    cv.box(62.2, 6.0, 4.4, 24.0, None, r=0.4)
    cv.text(64.4, yc, "LogSumExp over K", k=0.85, bold=True, rot=-90)
    cv.arrow([(66.8, yc), (70.0, yc)])
    cv.text(70.4, yc, r"$\mathbf{z}_{anc}$", k=1.0, ha="left")

    # --- legend -------------------------------------------------------------------------------------
    legend_symbols(cv, 3.2, 1.4, [("+", "Addition"), ("x", "Multiplication"),
                                  ("c", "Concatenation"), ("ema", "EMA-updated")],
                   k=0.85, gap=3.2)
    return cv


# ============================ Fig. 5 =========================================

def fig5_dataflow(frames):
    cv = Canvas(88, 60, fs=12)
    ax = cv.ax
    w, h = 5.0, 3.4
    x0 = 4.0
    T = T_FRAMES
    t = np.arange(T)
    # schematic per-frame quantities (no trained checkpoint on disk)
    corr = np.clip(0.15 + 0.85 / (1 + np.exp(-(t - 9.0) / 1.6)), 0, 1)   # target corr.
    alpha = np.exp(-0.5 * ((t - 12.5) / 2.8) ** 2)
    alpha = 0.12 + 0.88 * alpha / alpha.max()
    corr_v = np.convolve(np.r_[corr[0], corr[0], corr], np.ones(3) / 3, "valid")

    def xs(i):
        return x0 + i * w

    # frames + shared backbone
    yf = 1.2
    for i, f in enumerate(frames):
        cv.image(f, xs(i) + 0.15, yf, w - 0.3, w - 0.3, z=3)
    cv.bracket(xs(0) + 0.3, xs(T) - 0.3, yf + w + 0.1, None, down=False)
    cv.text(xs(T // 2), yf + w + 1.9, "ViT-L/14 + LoRA  (shared weights, per frame)",
            k=0.85, bold=True)

    # (1) frame tokens f_t
    y1 = 11.2
    for i in range(T):
        cv.token(xs(i), y1, w, h, corr[i], 0.75, label=rf"$f_{{{i + 1}}}$", k=0.72)
    cv.op(1.8, y1 + h / 2, "1", r=1.1)

    # (2) Mamba causal scan v_t
    y2 = 18.6
    for i in range(T):
        cv.token(xs(i), y2, w, h, corr_v[i], 0.75, label=rf"$v_{{{i + 1}}}$", k=0.72)
        cv.arrow([(xs(i) + w / 2, y1 + h + 0.15), (xs(i) + w / 2, y2 - 0.15)], ms=6, lw=0.8)
    for i in range(T - 1):
        cv.curved((xs(i) + w * 0.65, y2 + h + 0.15), (xs(i + 1) + w * 0.35, y2 + h + 0.15),
                  rad=-0.6, lw=0.8, ms=6)
    cv.op(1.8, y2 + h / 2, "2", r=1.1)
    cv.text(xs(T), y2 + h + 3.1,  # [RAPI]
            r"visual branch, causal scan $h_t = \bar{A}_t h_{t-1} + \bar{B}_t f_t$",
            k=0.8, ha="right", italic=True)

    # (3) anchor tokens a_t; opacity = apex weight alpha_t
    y3 = 29.2
    for i in range(T):
        cv.token(xs(i), y3, w, h, corr[i], alpha[i], label=rf"$a_{{{i + 1}}}$", k=0.72)
    cv.op(1.8, y3 + h / 2, "3", r=1.1)
    cv.text(xs(0), y3 - 1.1,
            r"anchor branch (Transformer); opacity = apex weight $\alpha_t$",
            k=0.8, ha="left", va="top", italic=True)

    # (4) phase chunks -> K prototypes (EMA)
    y4 = 39.6
    ecs = [PAL["sky"], "#8a8a8a", PAL["red"]]
    names = ["onset", "mid", "apex"]
    for k, (a, b) in enumerate(phase_chunks()):
        cv.rect(xs(a) + 0.15, y3 - 0.45, (b - a) * w - 0.3, h + 0.9, ec=ecs[k], lw=1.5, z=8)
        cx = (xs(a) + xs(b)) / 2
        cv.arrow([(cx, y3 + h + 0.5), (cx, y4 - 0.2)], color=ecs[k], lw=1.1,
                 ls=(0, (3, 2)), ms=7)
        cv.text(cx + 0.6, y3 + h + 2.4, f"Avg({names[k]})", k=0.75, ha="left",
                bold=True, color=shade(ecs[k], 0.8))
        cv.token(cx - 4.0, y4, 8.0, h, corr[a:b].mean(), 0.9,
                 label=rf"$P_{{c,{k + 1}}}$", k=0.8)
        draw_ema(cv, cx + 5.2, y4 + h / 2, r=0.75)
    cv.op(1.8, y4 + h / 2, "4", r=1.1)

    # (5) dual pooling -> g -> similarity to prototypes
    y5 = 48.0
    bw = 16.0
    cv.token(xs(0), y5 + 0.6, bw, 3.0, corr.mean(), 0.6,
             label=r"$\bar{f}=$ Mean$_T(a_t)$", k=0.72)
    cv.token(xs(0), y5 - 3.6, bw, 3.0, (alpha * corr).sum() / alpha.sum(), 1.0,
             label=r"$f_{apex}=\Sigma_t\,\alpha_t a_t$", k=0.72)
    cxc = xs(0) + bw + 3.0
    yc5 = y5 - 0.3
    ax.plot([xs(0) + bw, cxc - 0.75], [y5 + 2.1, yc5 + 0.55], color=PAL["arrow"], lw=1.0, zorder=6)
    ax.plot([xs(0) + bw, cxc - 0.75], [y5 - 2.1, yc5 - 0.55], color=PAL["arrow"], lw=1.0, zorder=6)
    cv.op(cxc, yc5, "c", r=0.95)
    cv.arrow([(cxc + 0.95, yc5), (cxc + 3.2, yc5)], ms=7)
    cv.token(cxc + 3.4, yc5 - h / 2, 6.0, h, 0.85, 0.95, label=r"$\mathbf{g}$", k=0.85)
    cv.arrow([(cxc + 9.6, yc5), (cxc + 12.0, yc5)], ms=7)
    cv.text(cxc + 12.4, yc5,
            r"cos$(\mathbf{g}, P_{c,k}) / \tau_c$  →  LSE$_k$  →  $\mathbf{z}_{anc}$",
            k=0.85, ha="left")
    cv.op(1.8, yc5, "5", r=1.1)

    # legend
    ly = 56.8
    lx = xs(0)
    cv.text(lx, ly, "Target", k=0.85, ha="left", bold=True, color=PAL["lime"])
    ax.imshow(np.linspace(0, 1, 256)[None, :], cmap=CMAP_GY, aspect="auto",
              extent=(lx + 7.2, lx + 29.2, ly - 0.7, ly + 0.7), zorder=5)
    cv.text(lx + 30.0, ly, "Non-target", k=0.85, ha="left", bold=True, color="#c98a10")
    draw_ema(cv, lx + 46.0, ly, r=0.75)
    cv.text(lx + 47.4, ly, ": EMA update", k=0.85, ha="left", bold=True)
    cv.text(xs(T), ly, "(schematic intensities)", k=0.8, ha="right", italic=True,
            color="#555555")
    return cv


# ============================ Main ===========================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "AU-MambaFER_figures"))
    ap.add_argument("--font", choices=["sans", "serif"], default="sans")
    ap.add_argument("--figs", nargs="*", type=int, default=[1, 2, 3, 4, 5])
    args = ap.parse_args()
    set_font(args.font)
    os.makedirs(args.out_dir, exist_ok=True)

    happy = load_clip(CLIP_HAPPY)
    out = lambda n: os.path.join(args.out_dir, n)

    if 1 in args.figs:
        angry = load_clip(CLIP_ANGRY)
        cv = fig1_paradigm(happy, angry, face_landmarks(happy), face_landmarks(angry))
        cv.report("fig1"); cv.save(out("AU-MambaFER_fig1_paradigm")); plt.close(cv.fig)
    if 2 in args.figs:
        cv = fig2_overview(happy)
        cv.report("fig2"); cv.save(out("AU-MambaFER_fig2_overview")); plt.close(cv.fig)
    if 3 in args.figs:
        cv = fig3_pipeline(happy)
        cv.report("fig3"); cv.save(out("AU-MambaFER_fig3_pipeline"))
        cv.save(out("architecture_output")); plt.close(cv.fig)
    if 4 in args.figs:
        cv = fig4_layers()
        cv.report("fig4"); cv.save(out("AU-MambaFER_fig4_layers")); plt.close(cv.fig)
    if 5 in args.figs:
        cv = fig5_dataflow(happy)
        cv.report("fig5"); cv.save(out("AU-MambaFER_fig5_dataflow")); plt.close(cv.fig)
    print(f"Saved figures to {args.out_dir}")


if __name__ == "__main__":
    main()
