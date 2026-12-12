"""New designs (owner request 2026-12-08) for Fig. 1(a), Fig. 3 and supplementary Fig. S2, chosen
from the design references in figures/referensi_desain/ and made different from PTH-Net:
  fig1  (a) the paradigm drawn as feature-space geometry (label-only vs. AU-anchored prototypes),
        prototype positions = classical MDS of 1 - AU Jaccard from the FACS matrix (Table I);
        (b) unchanged real DFEW clips with AU regions (same code as gen_rapi.fig1_paradigm)
  fig3  overview row + three zoom panels (causal scan, bidirectional attention, AU prototype matching)
  fig5  token data flow: causal scan, phase chunks -> EMA, similarity matrix g vs P_{c,k} -> LogSumExp
Colour = emotion class (same hues as the t-SNE / confusion figures); schematic values are labelled.
Reuses Canvas, assets and QA from gen_rapi.py.
usage: DFEW_FRAMES=... python gen_v2.py OUT_DIR"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Rectangle, FancyArrowPatch
from matplotlib import colors as mcolors
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_rapi as G
from gen_rapi import Canvas, PAL, shade, T_FRAMES

SL, TE, AM = "#3d5466", "#2a8c88", "#c98a1c"          # slate / teal / amber
SL_L, TE_L, AM_L = "#e9eef2", "#e1f1ef", "#fbf0dc"
CLS = ["Happy", "Sad", "Neutral", "Angry", "Surprise", "Disgust", "Fear"]
HUE = {"Happy": "#E69F00", "Sad": "#0072B2", "Neutral": "#9a9a9a", "Angry": "#D55E00",
       "Surprise": "#56B4E9", "Disgust": "#009E73", "Fear": "#CC79A7"}
AUS = [1, 2, 4, 5, 6, 7, 9, 10, 12, 15, 17, 20, 23, 24, 25, 26, 27]
ACTIVE = {"Happy": [6, 12], "Sad": [1, 4, 15, 17], "Neutral": [], "Angry": [4, 7, 17, 23, 24],
          "Surprise": [1, 2, 5, 26, 27], "Disgust": [4, 9, 10, 17], "Fear": [1, 2, 4, 5, 20, 25, 26]}
KAU = np.array([[1 if a in ACTIVE[c] else 0 for a in AUS] for c in CLS], float)   # Table I


def jaccard():
    inter = KAU @ KAU.T
    n = KAU.sum(1)
    return inter / (n[:, None] + n[None, :] - inter + 1e-8)


def mds_positions():
    """Classical MDS of D = 1 - J (exact, no randomness); Neutral (all-zero row) has D = 1 to all."""
    J = jaccard()
    D = 1 - J
    np.fill_diagonal(D, 0)
    n = len(D)
    H = np.eye(n) - 1 / n
    B = -0.5 * H @ (D ** 2) @ H
    w, V = np.linalg.eigh(B)
    i = np.argsort(w)[::-1][:2]
    X = V[:, i] * np.sqrt(np.maximum(w[i], 0))
    X -= X.mean(0)
    return X / np.abs(X).max(0)


def star(ax, x, y, r, fc, ec, z=8, hollow=False):
    a = np.pi / 2 + np.arange(10) * np.pi / 5
    rr = np.where(np.arange(10) % 2 == 0, r, r * 0.45)
    ax.add_patch(Polygon(np.c_[x + rr * np.cos(a), y + rr * np.sin(a)], closed=True,
                         fc="white" if hollow else fc, ec=ec, lw=0.9, zorder=z))


def kau_glyph(cv, x, y, cell=0.42, rows=CLS):
    """7 x 17 binary FACS matrix; active cells in the class hue."""
    for i, c in enumerate(rows):
        for j in range(len(AUS)):
            fc = HUE[c] if KAU[CLS.index(c), j] else "white"
            cv.ax.add_patch(Rectangle((x + j * cell, y + (len(rows) - 1 - i) * cell), cell, cell,
                                      fc=fc, ec="#b8c2ca", lw=0.3, zorder=6))
    cv.ax.add_patch(Rectangle((x, y), len(AUS) * cell, len(rows) * cell, fc="none", ec=SL, lw=0.8, zorder=7))
    return len(AUS) * cell, len(rows) * cell


def class_legend(cv, x, y, k=0.66, gap=1.6, marker="o"):
    cx = x
    for c in CLS:
        if marker == "o":
            cv.ax.add_patch(Circle((cx + 0.45, y), 0.45, fc=HUE[c], ec="none", zorder=8))
        else:
            cv.ax.add_patch(Rectangle((cx, y - 0.45), 0.9, 0.9, fc=HUE[c], ec="none", zorder=8))
        t = cv.text(cx + 1.25, y, c, k=k, ha="left")
        cv.fig.canvas.draw()
        bb = t.get_window_extent(renderer=cv.fig.canvas.get_renderer())
        cx += 1.25 + (bb.x1 - bb.x0) / cv.fig.dpi * 10.0 + gap
    return cx


# ================================ Fig. 1 ======================================================
def fig1(happy, angry, lm_h, lm_a):
    cv = Canvas(74, 56, fs=13)
    ax = cv.ax
    rng = np.random.default_rng(7)
    cv.panel(1, 31.5, 72, 23.5, "#f7f9fa", "#9aa7b1", ls="-", r=1.6, lw=1.2)
    ax.plot([37, 37], [35.0, 54.0], color="#9aa7b1", lw=1.0, ls=(0, (4, 2.5)), zorder=2)
    cv.text(20.0, 53.1, "Label-only feature space", k=0.8, bold=True, color=SL)
    cv.text(55.0, 53.1, "AU-anchored prototype space (ours)", k=0.8, bold=True, color=TE)

    # left: free clusters, boundaries learned from labels only (schematic)
    x0, y0, w, h = 3.0, 35.6, 32.0, 15.6
    cv.ax.add_patch(Rectangle((x0, y0), w, h, fc="white", ec="#c3ccd3", lw=0.8, zorder=2))
    cen = {"Happy": (.16, .74), "Sad": (.83, .76), "Neutral": (.50, .52), "Angry": (.30, .22),
           "Surprise": (.62, .86), "Disgust": (.40, .27), "Fear": (.80, .32)}
    P = np.array([cen[c] for c in CLS])
    gx, gy = np.meshgrid(np.linspace(0, 1, 400), np.linspace(0, 1, 200))
    lab = np.argmin(((gx[..., None] - P[:, 0]) ** 2 + (gy[..., None] - P[:, 1]) ** 2), -1)
    ax.contour(x0 + gx * w, y0 + gy * h, lab, levels=np.arange(7) - 0.5, colors="#8a97a1",
               linewidths=0.7, linestyles="-", zorder=3)
    for c in CLS:
        cx, cy = cen[c]
        s = 0.075 if c in ("Angry", "Disgust") else 0.06
        pts = np.c_[cx + rng.normal(0, s, 14), cy + rng.normal(0, s * 1.4, 14)]
        pts = np.clip(pts, 0.03, 0.97)
        ax.scatter(x0 + pts[:, 0] * w, y0 + pts[:, 1] * h, s=7, color=HUE[c], zorder=5, lw=0)
    from matplotlib.patches import Ellipse
    ax.add_patch(Ellipse((x0 + 0.35 * w, y0 + 0.245 * h), 0.34 * w, 0.36 * h, fc="none", ec=SL, lw=0.9,
                         ls=(0, (3, 2)), zorder=6))
    cv.text(x0 + 0.63 * w, y0 + 0.04 * h, "Angry–Disgust overlap", k=0.56, italic=True, color=SL,
            ha="left", va="bottom")

    # right: K_AU -> prototypes placed by AU Jaccard (MDS); edge width = J
    gw, gh = kau_glyph(cv, 39.0, 41.0, cell=0.36)
    cv.text(39.0 + gw / 2, 41.0 + gh + 1.0, r"FACS prior $K_{AU}$", k=0.62, color=SL, va="bottom")
    cv.text(39.0 + gw / 2, 40.0, "7 classes × 17 AUs", k=0.55, color=SL, va="top")
    cv.arrow([(39.0 + gw + 0.4, 43.0), (47.8, 43.0)], color=TE, lw=1.6, ms=10)
    bx, by, bw, bh = 48.5, 35.6, 23.5, 15.6
    cv.ax.add_patch(Rectangle((bx, by), bw, bh, fc="white", ec="#c3ccd3", lw=0.8, zorder=2))
    order = ["Happy", "Neutral", "Surprise", "Fear", "Sad", "Disgust", "Angry"]   # AU-sharing pairs adjacent
    ccx, ccy, rx, ry = bx + bw / 2, by + bh / 2 - 0.3, 5.0, 5.2
    ang = {c: np.pi / 2 + 2 * np.pi * i / 7 for i, c in enumerate(order)}
    pos = {c: (ccx + rx * np.cos(ang[c]), ccy + ry * np.sin(ang[c])) for c in order}
    J = jaccard()
    for i in range(7):
        for j in range(i + 1, 7):
            if J[i, j] > 0:
                (xa, ya), (xb, yb) = pos[CLS[i]], pos[CLS[j]]
                ax.plot([xa, xb], [ya, yb], color=TE, lw=0.6 + 3.0 * J[i, j], alpha=0.45,
                        zorder=3, solid_capstyle="round")
    for c in CLS:
        cx, cy = pos[c]
        pts = np.c_[cx + rng.normal(0, 0.6, 10), cy + rng.normal(0, 0.6, 10)]
        ax.scatter(pts[:, 0], pts[:, 1], s=5, color=HUE[c], alpha=0.55, zorder=4, lw=0)
        star(ax, cx, cy, 0.95, HUE[c], shade(HUE[c], 0.6), hollow=(c == "Neutral"))
    # labels placed away from the cloud centre
    for c in CLS:
        cx, cy = pos[c]
        ux, uy = np.cos(ang[c]), np.sin(ang[c])
        cv.text(cx + 1.6 * ux, cy + 1.6 * uy, c, k=0.58, color=shade(HUE[c], 0.7), bold=True,
                ha="left" if ux > 0.3 else ("right" if ux < -0.3 else "center"),
                va="bottom" if uy > 0.3 else ("top" if uy < -0.3 else "center"))
    J_fs = J[CLS.index("Fear"), CLS.index("Surprise")]
    (xa, ya), (xb_, yb_) = pos["Fear"], pos["Surprise"]
    cv.text((xa + xb_) / 2 - 0.9, (ya + yb_) / 2 - 0.4, f"J={J_fs:.2f}", k=0.5, color=TE, ha="right")
    # key
    ky = 33.2
    class_legend(cv, 3.0, ky, k=0.56, gap=0.9)
    star(ax, 56.0, ky, 0.7, "#cccccc", "#777777")
    cv.text(57.0, ky, "prototype", k=0.6, ha="left")
    ax.plot([63.4, 65.6], [ky, ky], color=TE, lw=2.2, alpha=0.6)
    cv.text(66.1, ky, "AU Jaccard", k=0.6, ha="left")

    # (b) unchanged
    cv.panel(1, 1.0, 72, 29.5, "#ece6f2", "#a99abd", ls="-", r=1.6, lw=1.2)
    idx = list(range(0, T_FRAMES, 2))
    s, xb0 = 7.6, 6.0
    for emo, frames, lms, y in [("Happy", happy, lm_h, 17.6), ("Angry", angry, lm_a, 6.2)]:
        cv.text(3.4, y + s / 2, emo, k=0.95, rot=90, bold=True)
        for j, t in enumerate(idx):
            fx0 = xb0 + j * s
            cv.image(frames[t], fx0, y, s, s, z=3)
            for name, (a0, b0, a1, b1) in G.au_regions(lms[t], emo):
                a0, a1 = np.clip([a0, a1], 1, 223); b0, b1 = np.clip([b0, b1], 1, 223)
                cv.rect(fx0 + a0 / 224 * s, y + s - b1 / 224 * s, (a1 - a0) / 224 * s,
                        (b1 - b0) / 224 * s, ec=PAL["red"], lw=1.1, ls="-", z=7)
        prox = G.au_proxy([lms[t] for t in idx], emo)
        ok = ~np.isnan(prox)
        if ok.sum() >= 2:
            p = (prox - np.nanmin(prox)) / (np.nanmax(prox) - np.nanmin(prox) + 1e-8)
            xs = xb0 + (np.arange(len(idx)) + 0.5) * s
            ax.plot(xs[ok], (y + 0.9 + p * (s - 1.8))[ok], color="#18c0e8", lw=1.6, ls=(0, (4, 2.2)),
                    zorder=8, marker="o", ms=2.6, mfc="#18c0e8", mec="white", mew=0.4)
        cv.text(xb0 + 8 * s, y + s + 0.8, "AU6 · AU12" if emo == "Happy" else "AU4+7 · AU17/23/24",
                k=0.7, ha="right", va="bottom", color=PAL["red"], bold=True)
    cv.text(xb0, 17.6 + s + 0.8, "(b)   t = 1 → 15", k=0.8, ha="left", va="bottom", bold=True)
    ky = 3.4
    cv.rect(xb0, ky - 0.7, 2.0, 1.4, ec=PAL["red"], ls="-", lw=1.1)
    cv.text(xb0 + 2.6, ky, "AU region from FACS prior", k=0.68, ha="left")
    ax.plot([xb0 + 31.0, xb0 + 35.0], [ky, ky], color="#18c0e8", lw=1.6, ls=(0, (4, 2.2)), zorder=8)
    cv.text(xb0 + 35.6, ky, "landmark AU-intensity proxy", k=0.68, ha="left")
    cv.text(2.6, 53.1, "(a)", k=0.8, bold=True, ha="left")
    return cv


# ================================ Fig. 3 ======================================================
def fig3(frames):
    cv = Canvas(143, 64, fs=13)
    ax = cv.ax
    yt = 50.0                                   # centre line of the overview row
    # clip
    for i, t in enumerate((0, 7, 15)):
        cv.image(frames[t], 2.0 + i * 1.3, yt - 3.6 - i * 1.0 + 1.0, 7.2, 7.2, z=3 + i)
    cv.text(7.2, yt - 6.6, "clip, T = 16", k=0.68, va="top")
    cv.arrow([(12.4, yt), (15.0, yt)], color=SL, lw=1.4)
    cv.box(15.0, yt - 4.5, 15.0, 9.0, "ViT-L/14 CLIP\n+ LoRA\n(shared, per frame)", fc=SL_L, ec=SL,
           k=0.7, lw=1.0)
    cv.arrow([(30.0, yt), (33.0, yt)], color=SL, lw=1.4)
    cv.box(33.0, yt - 3.2, 8.4, 6.4, "Proj.\n1024→512", fc=SL_L, ec=SL, k=0.66, lw=1.0)
    cv.text(43.8, yt + 0.9, r"$F$", k=0.8, va="bottom")
    ax.plot([41.4, 45.5], [yt, yt], color=SL, lw=1.4, zorder=6)
    ym, ytr = yt + 6.0, yt - 6.0
    cv.arrow([(45.5, yt), (45.5, ym), (49.0, ym)], color=TE, lw=1.4)
    cv.arrow([(45.5, yt), (45.5, ytr), (49.0, ytr)], color=AM, lw=1.4)
    cv.box(49.0, ym - 2.8, 19.0, 5.6, "Mamba ×3 (causal)  (b)", fc=TE_L, ec=TE, k=0.7, lw=1.0)
    cv.box(49.0, ytr - 2.8, 19.0, 5.6, "Transformer ×2 (bidir.)  (c)", fc=AM_L, ec=AM, k=0.7, lw=1.0)
    cv.text(70.0, ym + 0.6, r"$\mathbf{v}$", k=0.85, ha="left", va="bottom")
    cv.text(70.0, ytr + 0.6, r"$\mathbf{a}$", k=0.85, ha="left", va="bottom")
    cv.box(75.0, yt - 3.0, 10.0, 6.0, "Gated\nfusion", fc="white", ec=SL, k=0.68, lw=1.0)
    cv.arrow([(68.0, ym), (73.0, ym), (73.0, yt + 1.6), (75.0, yt + 1.6)], color=TE, lw=1.4)
    cv.arrow([(68.0, ytr), (73.0, ytr), (73.0, yt - 1.6), (75.0, yt - 1.6)], color=AM, lw=1.4)
    # heads
    cv.box(90.0, ym - 2.8, 17.0, 5.6, "Mean pool + linear", fc=SL_L, ec=SL, k=0.68, lw=1.0)
    cv.box(90.0, ytr - 2.8 - 3.0, 17.0, 5.6, "AU anchor head  (d)", fc=TE_L, ec=TE, k=0.7, lw=1.0)
    cv.arrow([(85.0, yt), (87.5, yt), (87.5, ym), (90.0, ym)], color=SL, lw=1.4)
    cv.arrow([(71.0, ytr), (71.0, ytr - 3.0), (90.0, ytr - 3.0)], color=AM, lw=1.4)
    cv.op(113.0, yt - 1.5, "+", r=1.1)
    cv.arrow([(107.0, ym), (113.0, ym), (113.0, yt - 0.4)], color=SL, lw=1.4)
    cv.arrow([(107.0, ytr - 3.0), (113.0, ytr - 3.0), (113.0, yt - 2.6)], color=TE, lw=1.4)
    cv.text(108.6, ym + 0.6, r"$\mathbf{z}_{lin}$", k=0.8, ha="left", va="bottom")
    cv.text(108.6, ytr - 2.4, r"$\mathbf{z}_{anc}$", k=0.8, ha="left", va="bottom")
    cv.arrow([(114.1, yt - 1.5), (118.0, yt - 1.5)], color=SL, lw=1.4)
    cv.box(118.0, yt - 5.3, 19.0, 7.6, r"$\ell_{ce}(\mathbf{z},y)$" + "\n" + r"$+\ \mathcal{L}_{AU}$ (6 terms)",
           fc="white", ec=SL, k=0.7, bold=False, lw=1.0)
    # zoom tags
    cv.text(2.0, 62.6, "(a) Overview", k=0.8, bold=True, ha="left", va="top", color=SL)

    # ---------------- bottom: three zoom panels --------------------------------------------------
    yb0, hb = 1.0, 33.0
    cv.panel(1.0, yb0, 45.5, hb, "#f6fafa", TE, title="(b) Causal selective scan (Mamba)", k=0.72, r=1.2)
    cv.panel(48.5, yb0, 45.5, hb, "#fdf9f1", AM, title="(c) Bidirectional attention (Transformer)",
             k=0.72, r=1.2)
    cv.panel(96.0, yb0, 46.0, hb, "#f6fafa", TE, title="(d) AU prototype matching", k=0.72, r=1.2)
    idx = list(range(0, T_FRAMES, 2))
    s = 4.6
    # (b)
    xs = [3.6 + j * 5.25 for j in range(8)]
    for j, t in enumerate(idx):
        cv.image(frames[t], xs[j], 4.0, s, s, z=3)
        cv.arrow([(xs[j] + s / 2, 4.0 + s + 0.2), (xs[j] + s / 2, 13.6)], color=SL, lw=0.9, ms=7)
        ax.add_patch(Circle((xs[j] + s / 2, 15.2), 1.5, fc=TE_L, ec=TE, lw=0.9, zorder=6))
        cv.text(xs[j] + s / 2, 15.2, r"$h_{%d}$" % (t + 1), k=0.52, z=9)
        cv.arrow([(xs[j] + s / 2, 16.7), (xs[j] + s / 2, 19.4)], color=TE, lw=0.9, ms=7)
        ax.add_patch(Rectangle((xs[j] + s / 2 - 1.0, 19.4), 2.0, 1.6, fc=TE, ec="none", zorder=6,
                               alpha=0.35 + 0.08 * j))
        if j:
            cv.arrow([(xs[j - 1] + s / 2 + 1.5, 15.2), (xs[j] + s / 2 - 1.5, 15.2)], color=TE, lw=1.1, ms=7)
    cv.text(23.75, 23.4, r"$h_t=\bar{A}_t\,h_{t-1}+\bar{B}_t\,x_t,\quad y_t=C_t^{\top}h_t$", k=0.66, va="bottom")
    cv.text(23.75, 27.6, "state carries the past only; no access to later frames", k=0.58,
            italic=True, color=SL, va="bottom")
    cv.text(2.6, 20.2, r"$y_t$", k=0.66)
    # (c)
    xs2 = [51.1 + j * 5.25 for j in range(8)]
    for j, t in enumerate(idx):
        cv.image(frames[t], xs2[j], 4.0, s, s, z=3, alpha=0.9)
        ax.add_patch(Rectangle((xs2[j] + 0.8, 11.0), s - 1.6, 2.2, fc=AM_L, ec=AM, lw=0.8, zorder=6))
        cv.arrow([(xs2[j] + s / 2, 4.0 + s + 0.2), (xs2[j] + s / 2, 11.0)], color=SL, lw=0.9, ms=7)
    q = 5
    for j in range(8):
        if j == q:
            continue
        x0_, x1_ = xs2[q] + s / 2, xs2[j] + s / 2
        cv.ax.add_patch(FancyArrowPatch((x1_, 13.3), (x0_, 13.3), arrowstyle="-|>", mutation_scale=7,
                        connectionstyle=f"arc3,rad={-0.5 if j < q else 0.5}", color=AM, lw=0.9,
                        alpha=0.4 + 0.6 * np.exp(-abs(j - q) / 3), shrinkA=0, shrinkB=0, zorder=5))
    ax.add_patch(Rectangle((xs2[q] + 0.8, 11.0), s - 1.6, 2.2, fc=AM, ec=AM, lw=0.8, zorder=7))
    cv.text(71.25, 27.6, "each anchor token attends to all 16 frames", k=0.58, italic=True, color=SL,
            va="bottom")
    cv.text(71.25, 23.4, r"$\mathrm{softmax}(QK^{\top}/\sqrt{d})\,V$", k=0.66, va="bottom")
    # (d)
    gw, gh = kau_glyph(cv, 98.0, 16.0, cell=0.38)
    cv.text(98.0 + gw / 2, 15.2, r"$K_{AU}$ (7×17)", k=0.6, va="top")
    cv.arrow([(98.0 + gw + 0.3, 17.3), (106.6, 17.3)], color=TE, lw=1.1, ms=8)
    cv.box(106.6, 14.6, 8.4, 5.4, "softmax\n" + r"$\cdot\,E$", fc="white", ec=TE, k=0.6, lw=0.9)
    cv.arrow([(115.0, 17.3), (117.4, 17.3)], color=TE, lw=1.1, ms=8)
    # prototype grid P_{c,k}: 7 classes x K = 3
    pc = 1.05
    for i, c in enumerate(CLS):
        for k in range(3):
            ax.add_patch(Rectangle((117.6 + i * pc, 14.8 + k * pc), pc, pc, fc=HUE[c],
                                   alpha=0.55 + 0.15 * k, ec="white", lw=0.4, zorder=6))
    cv.text(117.6 + 3.5 * pc, 14.8 + 3 * pc + 0.5, r"$P_{c,k}$ (7×$K$)", k=0.6, va="bottom")
    G.draw_ema(cv, 117.6 + 7 * pc + 1.2, 16.4, r=0.7)
    cv.text(117.6 + 7 * pc + 2.1, 16.4, "EMA", k=0.55, ha="left")
    # g, cosine, LSE, bars
    cv.box(98.0, 4.0, 10.0, 5.0, r"$\mathbf{g}$ = [mean;" + "\napex pool]", fc="white", ec=AM, k=0.56,
           bold=False, lw=0.9)
    cv.arrow([(108.0, 6.5), (111.0, 6.5)], color=SL, lw=1.0, ms=7)
    cv.text(116.0, 6.5, r"$\cos(\mathbf{g},P_{c,k})/\tau_c$", k=0.6)
    cv.arrow([(121.6, 14.4), (121.6, 9.0)], color=SL, lw=0.9, ms=7)
    cv.arrow([(121.2, 6.5), (124.0, 6.5)], color=SL, lw=1.0, ms=7)
    cv.text(126.0, 6.5, r"LSE$_k$", k=0.6)
    vals = [0.95, 0.25, 0.4, 0.3, 0.35, 0.15, 0.2]           # schematic, target = Happy
    for i, c in enumerate(CLS):
        ax.add_patch(Rectangle((129.0 + i * 1.6, 4.0), 1.2, 0.6 + 5.4 * vals[i], fc=HUE[c], ec="none",
                               zorder=6))
    ax.plot([128.6, 140.6], [4.0, 4.0], color=SL, lw=0.8, zorder=7)
    cv.text(134.6, 11.2, r"$\mathbf{z}_{anc}$", k=0.66, va="bottom")
    cv.text(119.0, 27.6, "anchors start at the FACS composition of each class", k=0.58, italic=True,
            color=SL, va="bottom")
    cv.text(119.0, 23.4, r"$a_c=\mathrm{softmax}(W_{comp}[c])^{\top}E$", k=0.66, va="bottom")
    # zoom connectors
    class_legend(cv, 52.0, 37.2, k=0.6, gap=1.2, marker="s")
    return cv


# ================================ Fig. 5 (supplementary S2) ===================================
def fig5(frames):
    cv = Canvas(88, 56, fs=12)
    ax = cv.ax
    T = T_FRAMES
    w = 5.0
    x0 = 4.0
    ax.set_ylim(-2.0, 54.0)
    xs = [x0 + i * w for i in range(T)]
    # row 1: frames -> f_t -> causal scan h_t
    for i, f in enumerate(frames):
        cv.image(f, xs[i] + 0.3, 1.0, w - 0.6, w - 0.6, z=3)
        cv.text(xs[i] + w / 2, 0.3, str(i + 1), k=0.5, va="top")
    cv.text(1.6, 3.2, "(1)", k=0.7, bold=True)
    for i in range(T):
        cv.arrow([(xs[i] + w / 2, 5.6), (xs[i] + w / 2, 7.4)], color=SL, lw=0.7, ms=5)
        ax.add_patch(Rectangle((xs[i] + 1.0, 7.4), w - 2.0, 1.6, fc=SL_L, ec=SL, lw=0.6, zorder=6))
        ax.add_patch(Circle((xs[i] + w / 2, 12.0), 1.25, fc=TE_L, ec=TE, lw=0.8, zorder=6))
        cv.arrow([(xs[i] + w / 2, 9.0), (xs[i] + w / 2, 10.75)], color=SL, lw=0.7, ms=5)
        if i:
            cv.arrow([(xs[i - 1] + w / 2 + 1.25, 12.0), (xs[i] + w / 2 - 1.25, 12.0)], color=TE, lw=0.9, ms=6)
    cv.text(85.4, 8.2, r"$f_t$", k=0.75, ha="left")
    cv.text(85.4, 12.0, r"$h_t$", k=0.75, ha="left")
    cv.text(1.6, 12.0, "(2)", k=0.7, bold=True)
    cv.text(x0 + T * w / 2, 14.2, r"causal scan  $h_t=\bar{A}_t h_{t-1}+\bar{B}_t f_t$  (visual branch)",
            k=0.66, va="bottom")
    # row 2: phase chunks of the anchor tokens
    yc = 20.0
    apex = np.exp(-0.5 * ((np.arange(T) - 12.5) / 2.8) ** 2)
    apex = 0.15 + 0.85 * apex / apex.max()
    for i in range(T):
        ax.add_patch(Rectangle((xs[i] + 1.0, yc), w - 2.0, 1.6, fc=AM, alpha=apex[i], ec=AM, lw=0.6, zorder=6))
    cv.text(1.6, yc + 0.8, r"$a_t$", k=0.75)
    cv.text(1.6, yc + 4.2, "(3)", k=0.7, bold=True)
    names = ["onset", "mid", "apex"]
    for k, (s0, e0) in enumerate(G.phase_chunks()):
        cv.bracket(xs[s0] + 0.6, xs[e0 - 1] + w - 0.6, yc + 2.2, label=f"{names[k]} (k={k + 1})",
                   k=0.6, down=False, bold=False)
    cv.text(x0 + T * w - 0.2, yc - 0.6, r"opacity = apex weight $\alpha_t$ (schematic)", k=0.55,
            ha="right", va="top", italic=True, color=SL)
    # row 3: EMA -> prototype matrix, g -> cosine -> LSE -> z_anc
    ym = 30.0
    pc_w, pc_h = 5.4, 3.0
    mx = 26.0
    vals = np.array([[.62, .20, .30, .22, .28, .12, .18],
                     [.78, .22, .33, .25, .30, .14, .20],
                     [.95, .18, .28, .24, .36, .12, .22]])         # schematic, target = Happy
    for k in range(3):
        for i, c in enumerate(CLS):
            y = ym + (2 - k) * pc_h
            ax.add_patch(Rectangle((mx + i * pc_w, y), pc_w, pc_h, fc=HUE[c], alpha=0.12 + 0.85 * vals[k, i],
                                   ec="white", lw=0.8, zorder=5))
            cv.text(mx + i * pc_w + pc_w / 2, y + pc_h / 2, f"{vals[k, i]:.2f}", k=0.5,
                    color="white" if vals[k, i] > 0.6 else "#333333")
        cv.text(mx - 0.6, ym + (2 - k) * pc_h + pc_h / 2, f"k={k + 1}", k=0.55, ha="right")
    for i, c in enumerate(CLS):
        cv.text(mx + i * pc_w + pc_w / 2, ym + 3 * pc_h + 0.5, c, k=0.55, va="bottom", rot=0,
                color=shade(HUE[c], 0.7), bold=True)
    cv.text(mx + 3.5 * pc_w + 1.2, ym + 3 * pc_h + 3.4, r"$\cos(\mathbf{g},P_{c,k})/\tau_c$  (schematic)",
            k=0.62, ha="left")
    # EMA arrows from the three chunks into the matrix rows
    G.draw_ema(cv, 22.0, ym + 1.5 * pc_h, r=0.8)
    cv.text(22.0, ym + 1.5 * pc_h - 1.6, "EMA", k=0.55, va="top")
    cv.arrow([(6.0, yc + 3.1), (6.0, ym + 1.5 * pc_h), (20.8, ym + 1.5 * pc_h)], color=AM, lw=0.9, ms=6)
    cv.text(6.6, yc + 5.6, "chunk means", k=0.52, ha="left", italic=True, color=SL)
    cv.text(1.6, ym + 3.4, "(4)", k=0.7, bold=True)
    # g
    cv.box(4.0, 44.0, 14.0, 4.6, r"$\mathbf{g}$ = [mean ; apex pool]", fc="white", ec=AM, k=0.56,
           bold=False, lw=0.8)
    cv.arrow([(18.0, 46.3), (mx + 3.5 * pc_w, 46.3), (mx + 3.5 * pc_w, ym + 3 * pc_h + 2.6)], color=SL,
             lw=0.9, ms=6)
    cv.text(1.6, 46.3, "(5)", k=0.7, bold=True)
    # LSE + bars
    xr = mx + 7 * pc_w + 2.0
    cv.arrow([(mx + 7 * pc_w + 0.2, ym + 1.5 * pc_h), (xr + 2.0, ym + 1.5 * pc_h)], color=SL, lw=0.9, ms=6)
    cv.text(xr + 0.9, ym + 1.5 * pc_h + 1.0, r"LSE$_k$", k=0.6, va="bottom")
    lse = np.log(np.exp(vals / 0.1).sum(0)) * 0.1
    lse = (lse - lse.min()) / (lse.max() - lse.min())
    for i, c in enumerate(CLS):
        ax.add_patch(Rectangle((xr + 2.4, ym + 0.2 + i * 1.25), 0.5 + 6.0 * lse[6 - i],
                               0.95, fc=HUE[CLS[6 - i]], ec="none", zorder=6))
    cv.text(xr + 6.0, ym + 9.6, r"$\mathbf{z}_{anc}$", k=0.66, va="bottom")
    class_legend(cv, 36.0, 51.6, k=0.55, gap=1.0, marker="s")
    cv.text(34.8, 51.6, "class hue:", k=0.55, ha="right")
    return cv


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    G.set_font("sans")
    happy = G.load_clip(G.CLIP_HAPPY)
    angry = G.load_clip(G.CLIP_ANGRY)
    J = jaccard()
    print("J(Fear,Surprise) =", round(J[CLS.index("Fear"), CLS.index("Surprise")], 2))
    for name, cv in [("AU-MambaFER_fig1_paradigm_v2", fig1(happy, angry, G.face_landmarks(happy),
                                                          G.face_landmarks(angry))),
                     ("AU-MambaFER_fig3_pipeline_v2", fig3(happy)),
                     ("AU-MambaFER_fig5_dataflow_v2", fig5(happy))]:
        cv.report(name)
        cv.save(os.path.join(out, name))
        plt.close(cv.fig)


if __name__ == "__main__":
    main()
