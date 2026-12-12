"""Version 5 (owner request 2026-12-09): one figure per topic for both variants of AU-MambaFER.
  fig_pipeline  overview + zoom panels; symmetric (main) and asymmetric paths in one drawing
  fig_layers    layer details of both variants; asymmetric-only layers on an amber panel
  fig_phase     phase chunks and apex weights; one temporal encoder box naming both variants
  fig_dataflow  token-level data flow; the two variants differ only in the scan formula and tokens
Upright Arial-metric font everywhere (Liberation Sans, also for math), no slanted text or lines.
usage: DFEW_FRAMES=... python gen_v5.py OUT_DIR"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_rapi as G
from gen_rapi import Canvas, PAL, T_FRAMES, draw_ema, legend_symbols, shade
from gen_v2 import SL, TE, AM, SL_L, TE_L, AM_L, CLS, HUE, kau_glyph, class_legend

DASH = (0, (4, 2))
FONT = "Liberation Sans"                                   # metric clone of Arial


def set_word_font():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [FONT, "Arial"],
                         "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": FONT,
                         "mathtext.bf": f"{FONT}:bold", "mathtext.sf": FONT,
                         "mathtext.fallback": "stixsans", "svg.fonttype": "path", "pdf.fonttype": 42})


_text = Canvas.text


def _upright_text(self, *a, **kw):
    kw["italic"] = False
    return _text(self, *a, **kw)


Canvas.text = _upright_text


def line_legend(cv, x, y, k=0.6):
    items = [(SL, "-", "shared"), (TE, "-", "symmetric (main model)"), (AM, DASH, "asymmetric variant only")]
    cx = x
    for c, ls, lab in items:
        cv.ax.plot([cx, cx + 3.2], [y, y], color=c, lw=1.6, ls=ls, zorder=8)
        t = cv.text(cx + 3.8, y, lab, k=k, ha="left")
        cv.fig.canvas.draw()
        bb = t.get_window_extent(renderer=cv.fig.canvas.get_renderer())
        cx += 3.8 + (bb.x1 - bb.x0) / cv.fig.dpi * 10.0 + 2.4
    return cx


# ================================ pipeline ================================================
def fig_pipeline(frames):
    cv = Canvas(143, 67, fs=13)
    ax = cv.ax
    yu, yd = 57.0, 45.0                                    # upper row (shared path), lower row
    for i, t in enumerate((0, 7, 15)):
        cv.image(frames[t], 2.0 + i * 1.3, yu - 3.6 - i * 1.0 + 1.0, 7.2, 7.2, z=3 + i)
    cv.text(7.2, yu - 6.6, "clip, T = 16", k=0.68, va="top")
    cv.arrow([(12.4, yu), (15.0, yu)], color=SL, lw=1.4)
    cv.box(15.0, yu - 4.5, 15.0, 9.0, "ViT-L/14 CLIP\n+ LoRA\n(shared, per frame)", fc=SL_L, ec=SL, k=0.7, lw=1.0)
    cv.arrow([(30.0, yu), (33.0, yu)], color=SL, lw=1.4)
    cv.box(33.0, yu - 3.2, 8.4, 6.4, "Proj.\n1024→512", fc=SL_L, ec=SL, k=0.66, lw=1.0)
    cv.text(43.0, yu + 0.8, r"$F$", k=0.8, va="bottom")
    cv.arrow([(41.4, yu), (47.0, yu)], color=SL, lw=1.4)
    cv.box(47.0, yu - 2.8, 19.0, 5.6, "Mamba ×3 (causal)  (b)", fc=TE_L, ec=TE, k=0.7, lw=1.0)
    # asymmetric branch: F -> Transformer (one corner)
    cv.arrow([(44.5, yu), (44.5, yd), (47.0, yd)], color=AM, lw=1.4, ls=DASH)
    cv.box(47.0, yd - 2.8, 19.0, 5.6, "Transformer ×2 (bidir.)  (c)", fc=AM_L, ec=AM, k=0.7, lw=1.0, ls=DASH)
    # normalization / gated fusion
    cv.arrow([(66.0, yu), (70.0, yu)], color=SL, lw=1.4)
    cv.text(68.0, yu + 0.8, r"$X_{vis}$", k=0.62, va="bottom")
    cv.box(70.0, yu - 3.4, 14.0, 6.8, "LN  (sym.)\nGate + LN  (asym.)", fc="white", ec=SL, k=0.6, lw=1.0)
    cv.text(71.5, yd + 0.8, r"$X_{anc}$", k=0.62, va="bottom")
    cv.arrow([(77.0, yd), (77.0, yu - 3.4)], color=AM, lw=1.4, ls=DASH)
    # heads
    cv.arrow([(84.0, yu), (90.0, yu)], color=SL, lw=1.4)
    cv.text(86.6, yu + 0.8, r"$X$ / $X_{fused}$", k=0.6, va="bottom")
    cv.box(90.0, yu - 2.8, 17.0, 5.6, "Mean pool + linear", fc=SL_L, ec=SL, k=0.68, lw=1.0)
    cv.box(90.0, yd - 2.8, 17.0, 5.6, "AU anchor head  (d)", fc=TE_L, ec=TE, k=0.7, lw=1.0)
    ax.plot([66.0, 86.8], [yd, yd], color=AM, lw=1.4, ls=DASH, zorder=6)          # X_anc -> head (asym.)
    ax.plot([86.8, 86.8], [yu, yd], color=TE, lw=1.4, zorder=6)                   # X -> head (sym.)
    ax.add_patch(Circle((86.8, yu), 0.35, fc=TE, ec="none", zorder=7))
    cv.arrow([(86.8, yd), (90.0, yd)], color=SL, lw=1.4)
    cv.op(113.0, yu, "+", r=1.1)
    cv.arrow([(107.0, yu), (111.9, yu)], color=SL, lw=1.4)
    cv.arrow([(107.0, yd), (113.0, yd), (113.0, yu - 1.1)], color=SL, lw=1.4)
    cv.text(108.0, yu + 0.8, r"$\mathbf{z}_{lin}$", k=0.8, ha="left", va="bottom")
    cv.text(108.0, yd + 0.8, r"$\mathbf{z}_{anc}$", k=0.8, ha="left", va="bottom")
    cv.arrow([(114.1, yu), (118.0, yu)], color=SL, lw=1.4)
    cv.box(118.0, yu - 3.8, 19.0, 7.6, r"$\ell_{ce}(\mathbf{z},y)$" + "\n" + r"$+\ \mathcal{L}_{AU}$ (6 terms)",
           fc="white", ec=SL, k=0.7, bold=False, lw=1.0)
    cv.text(2.0, 65.6, "(a) Overview", k=0.8, bold=True, ha="left", va="top", color=SL)
    line_legend(cv, 2.0, 38.6)
    class_legend(cv, 80.0, 38.6, k=0.6, gap=1.2, marker="s")

    # ---------------- zoom panels ----------------------------------------------------------
    yb0, hb = 1.0, 34.5
    cv.panel(1.0, yb0, 49.5, hb, "#f6fafa", TE, title="(b) Causal selective scan (Mamba)", k=0.72, r=1.2)
    cv.panel(52.5, yb0, 42.0, hb, "#fdf9f1", AM, title="(c) Transformer attention (asym. only)", k=0.72, r=1.2)
    cv.panel(96.5, yb0, 45.5, hb, "#f6fafa", TE, title="(d) AU prototype matching", k=0.72, r=1.2)
    idx = list(range(0, T_FRAMES, 2))
    s = 4.6
    # (b)
    xs = [3.8 + j * 5.85 for j in range(8)]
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
    cv.text(2.6, 20.2, r"$y_t$", k=0.66)
    cb = 25.75
    cv.text(cb, 29.4, "the state carries the past only", k=0.58, color=SL, va="bottom")
    cv.box(3.0, 22.3, 45.5, 6.4, None, fc="white", ec=SL, lw=0.8, r=0.5)
    cv.text(cb, 27.0, r"sym.:  $h_t=e^{-\Delta_t|A|}\odot h_{t-1}+B\odot\tilde{x}_t,\ \ y_t=C^{\top}h_t+D\odot\tilde{x}_t$",
            k=0.56, color=TE)
    cv.text(cb, 24.0, r"asym.:  $h_t=\bar{A}_t\,h_{t-1}+\bar{B}_t\,x_t,\ \ y_t=C_t^{\top}h_t$", k=0.56, color=AM)
    # (c)
    xs2 = [54.9 + j * 4.9 for j in range(8)]
    s2 = 4.3
    for j, t in enumerate(idx):
        cv.image(frames[t], xs2[j], 4.0, s2, s2, z=3, alpha=0.9)
        ax.add_patch(Rectangle((xs2[j] + 0.7, 11.0), s2 - 1.4, 2.2, fc=AM_L, ec=AM, lw=0.8, zorder=6))
        cv.arrow([(xs2[j] + s2 / 2, 4.0 + s2 + 0.2), (xs2[j] + s2 / 2, 11.0)], color=SL, lw=0.9, ms=7)
    q = 5
    for j in range(8):
        if j == q:
            continue
        x0_, x1_ = xs2[q] + s2 / 2, xs2[j] + s2 / 2
        ax.add_patch(FancyArrowPatch((x1_, 13.3), (x0_, 13.3), arrowstyle="-|>", mutation_scale=7,
                                     connectionstyle=f"arc3,rad={-0.5 if j < q else 0.5}", color=AM, lw=0.9,
                                     alpha=0.4 + 0.6 * np.exp(-abs(j - q) / 3), shrinkA=0, shrinkB=0, zorder=5))
    ax.add_patch(Rectangle((xs2[q] + 0.7, 11.0), s2 - 1.4, 2.2, fc=AM, ec=AM, lw=0.8, zorder=7))
    cc = 73.5
    cv.text(cc, 29.4, "each token attends to all 16 frames", k=0.58, color=SL, va="bottom")
    cv.box(cc - 11.0, 22.3, 22.0, 4.6, r"$\mathrm{softmax}(QK^{\top}/\sqrt{d})\,V$", fc="white", ec=AM,
           k=0.62, bold=False, lw=0.8)
    # (d): three centred rows; the P column sits right above the cosine box
    cd = 119.25
    cv.text(cd, 29.4, "anchors start at the FACS composition of each class", k=0.58, color=SL, va="bottom")
    cv.box(cd - 14.0, 23.0, 28.0, 4.6, r"$a_c=\mathrm{softmax}(W_{comp}[c])^{\top}E$", fc="white", ec=TE,
           k=0.62, bold=False, lw=0.8)
    xp = 117.9                                             # centre of P grid and cosine box
    pc = 1.05
    gx = 98.4
    gw, gh = kau_glyph(cv, gx, 15.6, cell=0.34)
    ym = 15.6 + gh / 2
    cv.text(gx + gw / 2, 14.9, r"$K_{AU}$ (7×17)", k=0.56, va="top")
    cv.arrow([(gx + gw + 0.2, ym), (106.0, ym)], color=TE, lw=1.1, ms=8)
    cv.box(106.0, ym - 2.4, 7.0, 4.8, "softmax\n" + r"$\cdot\,E$", fc="white", ec=TE, k=0.56, lw=0.9)
    gx0 = xp - 3.5 * pc
    cv.arrow([(113.0, ym), (gx0 - 0.2, ym)], color=TE, lw=1.1, ms=8)
    for i, c in enumerate(CLS):
        for k in range(3):
            ax.add_patch(Rectangle((gx0 + i * pc, ym - 1.5 * pc + k * pc), pc, pc, fc=HUE[c],
                                   alpha=0.55 + 0.15 * k, ec="white", lw=0.4, zorder=6))
    cv.text(xp, ym + 1.5 * pc + 0.4, r"$P_{c,k}$ (7×$K$)", k=0.56, va="bottom")
    draw_ema(cv, gx0 + 7 * pc + 1.1, ym, r=0.65)
    cv.text(gx0 + 7 * pc + 2.0, ym, "EMA", k=0.52, ha="left")
    yb = 6.5
    cv.box(98.0, yb - 2.5, 9.6, 5.0, r"$\mathbf{g}$ = [mean;" + "\napex pool]", fc="white", ec=TE, k=0.54,
           bold=False, lw=0.9)
    cv.arrow([(107.6, yb), (xp - 5.0, yb)], color=SL, lw=1.0, ms=7)
    cv.box(xp - 5.0, yb - 2.0, 10.0, 4.0, r"$\cos(\mathbf{g},P_{c,k})/\tau_c$", fc="white", ec=SL, k=0.54,
           bold=False, lw=0.9)
    cv.arrow([(xp, ym - 1.5 * pc - 0.2), (xp, yb + 2.0)], color=SL, lw=0.9, ms=7)
    cv.arrow([(xp + 5.0, yb), (124.4, yb)], color=SL, lw=1.0, ms=7)
    cv.box(124.4, yb - 2.0, 4.8, 4.0, r"LSE$_k$", fc="white", ec=SL, k=0.54, bold=False, lw=0.9)
    cv.arrow([(129.2, yb), (130.7, yb)], color=SL, lw=1.0, ms=7)
    vals = [0.95, 0.25, 0.4, 0.3, 0.35, 0.15, 0.2]         # schematic, target = Happy
    for i, c in enumerate(CLS):
        ax.add_patch(Rectangle((131.0 + i * 1.45, 4.0), 1.1, 0.6 + 5.4 * vals[i], fc=HUE[c], ec="none", zorder=6))
    ax.plot([130.8, 141.2], [4.0, 4.0], color=SL, lw=0.8, zorder=7)
    cv.text(136.0, 10.8, r"$\mathbf{z}_{anc}$", k=0.62, va="bottom")
    return cv


# ================================ layers ==================================================
def fig_layers():
    cv = Canvas(76, 114, fs=13)
    ax = cv.ax

    def row_title(y, s, color=None, dy=4.2):
        cv.text(1.5, y + dy, s, k=1.0, bold=True, ha="left", color=color)

    def chain(y, items, x=6.4, gap=2.4):
        for i, (lab, w) in enumerate(items):
            if i:
                cv.arrow([(x - gap + 0.2, y), (x - 0.2, y)])
            cv.box(x, y - 2.0, w, 4.0, lab, k=0.95)
            x += w + gap
        return x - gap

    # Row 1: Mamba block (both variants)
    y = 107.0
    row_title(y, "Mamba Block  (×3, pre-LN; both variants)")
    cv.text(2.5, y, r"$\mathbf{x}$", k=1.1)
    cv.arrow([(3.6, y), (6.2, y)])
    xe = chain(y, [("LN", 6.0), ("Selective SSM", 18.0), ("Dropout", 11.0)])
    cv.arrow([(xe + 0.2, y), (xe + 2.0, y)])
    cv.op(xe + 3.0, y, "+")
    cv.arrow([(xe + 4.0, y), (xe + 7.4, y)])
    cv.arrow([(4.8, y), (4.8, y - 3.6), (xe + 3.0, y - 3.6), (xe + 3.0, y - 1.0)])

    # Row 2: selective SSM; the variants differ in the scan formula
    y = 93.5
    row_title(y, "Selective SSM  (inside each Mamba block)")
    cv.text(2.5, y, r"$\mathbf{x}$", k=1.1)
    cv.arrow([(3.6, y), (6.2, y)])
    cv.box(6.4, y - 2.0, 7.0, 4.0, "Linear", k=0.95)
    cv.arrow([(13.6, y), (15.6, y)])
    xe = chain(y, [("tanh", 6.0), (r"Scan  $h_t$, $\Delta_t$", 20.0)], x=15.8)
    cv.text(23.0, y + 1.0, r"$\tilde{x}$", k=0.85, va="bottom")
    cv.arrow([(xe + 0.2, y), (xe + 2.0, y)])
    cv.op(xe + 3.0, y, "x")
    cv.arrow([(xe + 4.0, y), (xe + 5.8, y)])
    cv.box(xe + 6.0, y - 2.0, 7.0, 4.0, "Linear", k=0.95)
    cv.arrow([(xe + 13.2, y), (xe + 15.4, y)])
    cv.text(xe + 15.8, y, r"$\mathbf{y}$", k=1.0, ha="left")
    yz = y - 4.4
    ax.plot([12.0, 12.0], [y - 2.0, yz], color=PAL["arrow"], lw=1.1, zorder=6)
    cv.text(11.2, yz + 0.9, r"$z$", k=0.85, ha="right")
    cv.arrow([(12.0, yz), (xe - 6.2, yz)])
    cv.box(xe - 6.0, yz - 1.3, 6.0, 2.6, "tanh", k=0.8)
    cv.arrow([(xe, yz), (xe + 3.0, yz), (xe + 3.0, y - 1.0)], ms=8)
    cv.box(1.5, 79.6, 73.0, 6.4, None, fc="white", ec=SL, lw=0.8, r=0.5)
    cv.text(3.0, 84.3, r"sym.:  $\tilde{x}_t=\tanh(W_x x_t)$,  $h_t=e^{-\Delta_t|A|}\odot h_{t-1}+B\odot\tilde{x}_t$",
            k=0.7, ha="left", color=TE)
    cv.text(3.0, 81.3, r"asym.:  conv (width 4),  $h_t=e^{\Delta_t A}\odot h_{t-1}+\Delta_t B_t\odot x_t$,  "
            r"$y_t=C_t^{\top}h_t$", k=0.7, ha="left", color=AM)

    # Rows 3-4: asymmetric-only layers on an amber panel
    cv.panel(0.8, 55.6, 74.4, 22.6, "#fdf6ea", AM, None, k=0.9, ls=DASH)
    y = 71.0
    row_title(y, "Transformer Layer  (×2, pre-LN; asym. only)", color=AM, dy=4.4)
    cv.text(2.5, y, r"$\mathbf{x}$", k=1.1)
    cv.arrow([(3.6, y), (6.2, y)])
    xe = chain(y, [("LN", 6.0), ("Self-attention", 21.0)])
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
    y = 60.2
    row_title(y, "Gated Fusion  (asym. only)", color=AM, dy=4.4)
    cv.text(2.6, y + 2.6, r"$X_{vis}$", k=0.8)
    cv.text(2.6, y - 2.6, r"$X_{anc}$", k=0.8)
    cv.arrow([(4.6, y + 2.6), (7.0, y + 2.6), (7.0, y + 1.05)], ms=8)
    cv.arrow([(4.6, y - 2.6), (7.0, y - 2.6), (7.0, y - 1.05)], ms=8)
    cv.op(7.0, y, "c")
    cv.arrow([(8.0, y), (9.8, y)])
    xe = chain(y, [("Linear", 9.0), ("LN", 5.0)], x=10.0)
    cv.arrow([(xe + 0.2, y), (xe + 2.0, y)])
    cv.op(xe + 3.0, y, r"$\sigma$")
    cv.text(xe + 3.0, y + 2.2, r"$g$", k=1.0)
    cv.arrow([(xe + 4.0, y), (xe + 6.2, y)])
    xe = chain(y, [(r"$g\,X_{vis}+(1-g)\,X_{anc}$", 21.0), ("LN", 5.0)], x=xe + 6.4)
    cv.arrow([(xe + 0.2, y), (xe + 2.6, y)])
    cv.text(xe + 2.9, y, r"$X_{fused}$", k=0.85, ha="left")

    # Row 5: output and heads
    y = 46.5
    cv.text(1.5, y + 6.2, "Output and Heads", k=1.0, bold=True, ha="left")
    cv.text(2.4, y, r"$X^{(L)}$", k=0.9)
    cv.arrow([(4.4, y), (5.6, y)])
    cv.box(5.8, y - 2.0, 5.0, 4.0, "LN", k=0.95)
    ax.plot([11.0, 13.2], [y, y], color=PAL["arrow"], lw=1.1, zorder=6)
    cv.text(12.1, y + 0.9, r"$X$", k=0.85, va="bottom")
    yu, yd = y + 2.8, y - 2.8
    cv.arrow([(13.2, y), (13.2, yu), (15.4, yu)], ms=8)
    cv.arrow([(13.2, y), (13.2, yd), (15.4, yd)], ms=8)
    xe = chain(yu, [(r"Mean$_T$", 9.0), ("Linear head", 15.0)], x=15.6)
    cv.box(15.6, yd - 1.6, 26.4, 3.2, "AU-Anchored Head (below)", k=0.8)
    cv.arrow([(xe + 0.2, yu), (xe + 5.0, yu), (xe + 5.0, y + 1.0)], ms=8)
    cv.arrow([(42.2, yd), (xe + 5.0, yd), (xe + 5.0, y - 1.0)], ms=8)
    cv.text(xe + 1.0, yu + 0.9, r"$\mathbf{z}_{lin}$", k=0.85, ha="left", va="bottom")
    cv.text(43.0, yd - 0.9, r"$\mathbf{z}_{anc}$", k=0.85, ha="left", va="top")
    cv.op(xe + 5.0, y, "+")
    cv.arrow([(xe + 6.0, y), (xe + 8.4, y)])
    cv.text(xe + 8.8, y, r"$\mathbf{z}$", k=1.0, ha="left")
    cv.text(1.5, y - 5.6, r"asym.: the linear head reads $X_{fused}$ and the anchor head reads $X_{anc}$",
            k=0.7, ha="left", color=AM)

    # Row 6: AU head (unchanged), zoom marked by one straight dotted line
    y = 33.5
    row_title(y, "AU-Anchored Head")
    cv.text(2.6, y, r"$X$ / $X_{anc}$", k=0.8, ha="left")
    cv.arrow([(8.4, y), (9.6, y)])
    xe = chain(y, [("Dual Pooling", 15.0), (r"cos$(\cdot,P)$", 11.0),
                   (r"$\div\,\tau_c$", 7.0), (r"LSE$_K$", 8.0)], x=9.8)
    cv.arrow([(xe + 0.2, y), (xe + 3.0, y)])
    cv.text(xe + 3.4, y, r"$\mathbf{z}_{anc}$", k=1.0, ha="left")
    ax.plot([17.3, 17.3], [y - 2.0, 29.9], color="#555555", lw=0.9, ls=(0, (1, 2)), zorder=2)

    dy = -2.0                                              # lower blocks shifted as one unit
    cv.panel(1.5, 18.6 + dy, 43.0, 13.3, PAL["green"], "#6f8f5e", "Dual Temporal Pooling",
             tcolor=PAL["title_green"], k=0.9)
    ya_m, ya_l = 27.4 + dy, 22.2 + dy
    cv.text(2.6, 24.8 + dy, r"$X$", k=1.0)
    ax.plot([3.6, 4.6], [24.8 + dy, 24.8 + dy], color=PAL["arrow"], lw=1.1, zorder=6)
    ax.plot([4.6, 4.6], [19.1 + dy, ya_m], color=PAL["arrow"], lw=1.1, zorder=6)
    cv.arrow([(4.6, ya_m), (6.8, ya_m)])
    cv.box(7.0, ya_m - 1.7, 9.0, 3.4, r"Mean$_T$", k=0.85)
    cv.arrow([(4.6, ya_l), (6.8, ya_l)])
    for i, lab in enumerate(["Linear", "tanh", "Linear"]):
        cv.box(7.0 + i * 3.3, ya_l - 2.4, 3.0, 4.8, None, r=0.35)
        cv.text(8.5 + i * 3.3, ya_l, lab, k=0.7, bold=True, rot=-90)
    cv.arrow([(16.9, ya_l), (18.4, ya_l)])
    cv.box(18.6, ya_l - 1.7, 8.4, 3.4, r"softmax$_T$", k=0.8)
    cv.arrow([(27.2, ya_l), (29.4, ya_l)])
    cv.text(28.3, ya_l + 1.1, r"$\alpha$", k=0.9)
    cv.op(30.4, ya_l, "x")
    cv.arrow([(4.6, 19.1 + dy), (30.4, 19.1 + dy), (30.4, ya_l - 1.0)], ms=8)
    cv.arrow([(31.4, ya_l), (35.0, ya_l), (35.0, 23.9 + dy)], ms=8)
    cv.text(33.0, ya_l + 1.1, r"$\Sigma_t$", k=0.85)
    cv.arrow([(16.2, ya_m), (35.0, ya_m), (35.0, 25.9 + dy)], ms=8)
    cv.text(31.0, ya_m + 1.6, r"$\bar{\mathbf{f}}$", k=0.9)
    cv.text(33.0, ya_l - 1.5, r"$\mathbf{f}_{apex}$", k=0.75, va="top")
    cv.op(35.0, 24.9 + dy, "c")
    cv.arrow([(36.0, 24.9 + dy), (38.0, 24.9 + dy)])
    cv.box(38.2, 19.8 + dy, 3.4, 10.4, None, r=0.35)
    cv.text(39.9, 25.0 + dy, "Lin·LN·GELU", k=0.7, bold=True, rot=-90)

    cv.panel(1.5, 3.4, 43.0, 12.6, PAL["blue"], "#5f7fa6", "AU Prototype Bank", tcolor=PAL["title_blue"], k=0.9)
    yb = 10.0
    cv.box(2.8, yb - 2.4, 10.4, 4.8, "FACS prior\n" r"$M_{C\times17}$", k=0.8)
    cv.arrow([(13.4, yb), (15.2, yb)])
    cv.box(15.4, yb - 1.8, 8.4, 3.6, "softmax", k=0.82)
    cv.text(19.6, yb - 3.1, r"init $M\!+\!0.1$", k=0.65, va="top", color="#333333")
    cv.arrow([(24.0, yb), (25.8, yb)])
    cv.op(26.8, yb, "x")
    cv.box(23.6, 4.0, 5.6, 3.0, r"$E_{17\times D}$", k=0.72, bold=False)
    cv.arrow([(26.8, 7.2), (26.8, yb - 1.0)], ms=8)
    cv.arrow([(27.8, yb), (30.6, yb)])
    cv.op(31.6, yb, "+")
    cv.box(30.0, 4.0, 7.4, 3.0, r"$R_{C\times K\times D}$", k=0.66, bold=False)
    draw_ema(cv, 38.6, 5.5, r=0.7)
    cv.arrow([(31.6, 7.2), (31.6, yb - 1.0)], ms=8)
    cv.arrow([(32.6, yb), (38.0, yb)])
    cv.text(35.4, yb + 1.2, r"$\ell_2$", k=0.85)
    cv.text(38.3, yb, r"$P$", k=1.05, ha="left")

    yg = 24.9 + dy
    cv.arrow([(41.8, yg), (49.0, yg), (49.0, 17.6)])
    cv.text(46.7, yg + 1.2, r"$\mathbf{g}$", k=0.95)
    cv.arrow([(40.2, yb), (49.0, yb), (49.0, 14.6)])
    yc = 16.1
    cv.op(49.0, yc, "cos", r=1.5)
    cv.arrow([(50.5, yc), (52.6, yc)])
    cv.text(56.3, yc + 2.8, r"$B\!\times\!C\!\times\!K$", k=0.55, va="bottom")
    cv.box(52.8, yc - 2.2, 7.0, 4.4, r"$\div\,\tau_c$", k=0.95)
    cv.text(56.3, yc - 3.2, r"$\tau_c\!\in\![0.03,0.3]$", k=0.62, va="top")
    cv.arrow([(60.0, yc), (62.0, yc)])
    cv.box(62.2, 4.4, 4.4, 23.4, None, r=0.4)
    cv.text(64.4, yc, "LogSumExp over K", k=0.85, bold=True, rot=-90)
    cv.arrow([(66.8, yc), (70.0, yc)])
    cv.text(70.4, yc, r"$\mathbf{z}_{anc}$", k=1.0, ha="left")

    legend_symbols(cv, 3.2, 1.4, [("+", "Addition"), ("x", "Multiplication"),
                                  ("c", "Concatenation"), ("ema", "EMA-updated")], k=0.85, gap=3.2)
    return cv


# ================================ phase ===================================================
def fig_phase(frames):
    cv = Canvas(146, 36.5, fs=13)
    ax = cv.ax
    s, x0 = 6.3, 2.0
    names = ["onset", "mid", "apex"]
    ecs = [PAL["sky"], "#8a8a8a", PAL["red"]]
    states = ["neutral", "rising", "happy"]
    t = np.arange(T_FRAMES)
    alpha = np.exp(-0.5 * ((t - 12.5) / 2.8) ** 2)
    alpha = 0.15 + 0.85 * alpha / alpha.max()

    def strip(y, faded):
        for i, f in enumerate(frames):
            cv.image(f, x0 + i * s, y, s, s, z=3)
            if faded:
                ax.add_patch(Rectangle((x0 + i * s, y), s, s, fc="white", alpha=0.72 * (1 - alpha[i]),
                                       ec="none", zorder=4))

    yt = 26.0
    strip(yt, False)
    for k, (a, b) in enumerate(G.phase_chunks()):
        cv.rect(x0 + a * s + 0.25, yt + 0.25, (b - a) * s - 0.5, s - 0.5, ec=ecs[k], lw=2.0)
        cv.text(x0 + (a + b) / 2 * s, yt + s + 1.3, f"{names[k]}  (k = {k + 1})", k=0.95, bold=True)
        cv.bracket(x0 + a * s + 0.4, x0 + b * s - 0.4, yt - 0.8, states[k], k=0.9)
    yl = 7.0
    strip(yl, True)
    top = np.argsort(alpha)[-4:]
    a0, a1 = top.min(), top.max() + 1
    cv.rect(x0 + a0 * s + 0.25, yl + 0.25, (a1 - a0) * s - 0.5, s - 0.5, ec=PAL["red"], lw=2.0)
    cv.text(x0 + (a0 + a1) / 2 * s, yl + s + 1.3, "apex frames", k=0.95, bold=True)
    cv.text(x0 + 5 * s, yl + s + 1.3, r"opacity $\propto$ apex weight $\alpha_t$ (schematic)", k=0.85,
            color="#444444")
    cv.bracket(x0 + 0.4, x0 + a0 * s - 0.4, yl - 0.8, r"low $\alpha_t$", k=0.9)
    cv.bracket(x0 + a0 * s + 0.4, x0 + a1 * s - 0.4, yl - 0.8, r"high $\alpha_t$", k=0.9)

    xe = x0 + 16 * s
    mb = xe + 3.4
    cv.arrow([(xe + 0.6, yt + s / 2), (mb, yt + s / 2)], lw=1.4)
    cv.arrow([(xe + 0.6, yl + s / 2), (mb, yl + s / 2)], lw=1.4)
    cv.box(mb, yl, 10.0, yt + s - yl, None, fc="#fbe3c8", ec="#9c6b3b", r=1.4)
    cv.text(mb + 5.0, (yl + yt + s) / 2, "sym.: Mamba ×3 + LN\nasym.: Transformer ×2", k=0.8, bold=True, rot=-90)
    bx = mb + 15.0
    for yy in (yt + s / 2, yl + s / 2):
        cv.arrow([(mb + 10.0, yy), (bx, yy)], lw=1.4)
        cv.text(mb + 12.5, yy + 0.8, r"$X$ / $X_{anc}$", k=0.72, va="bottom")
    cv.box(bx, yt + s / 2 - 3.2, 19.0, 6.4, "Phase-aware EMA\nof " + r"$P_{c,k}$ (chunk means)",
           fc="#cfe6f5", ec="#3d6f93", r=1.4, k=0.8)
    cv.box(bx, yl + s / 2 - 3.2, 19.0, 6.4, "Apex-attention pool\n" + r"(weights $\alpha_t$)",
           fc="#cfe6f5", ec="#3d6f93", r=1.4, k=0.8)
    return cv


# ================================ data flow ===============================================
def fig_dataflow(frames):
    cv = Canvas(88, 59, fs=12)
    ax = cv.ax
    T, w, x0 = T_FRAMES, 5.0, 4.0
    ax.set_ylim(-2.0, 57.0)
    xs = [x0 + i * w for i in range(T)]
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
    cx = x0 + T * w / 2
    cv.box(cx - 30.0, 14.2, 60.0, 5.6, None, fc="white", ec=SL, lw=0.6, r=0.4)
    cv.text(cx, 18.4, r"sym.:  $h_t=e^{-\Delta_t|A|}\odot h_{t-1}+B\odot\tilde{x}_t$  (Mamba ×3);  token $x_t$ = LN output",
            k=0.56, color=TE)
    cv.text(cx, 15.6, r"asym.:  $h_t=\bar{A}_t h_{t-1}+\bar{B}_t f_t$  (Mamba branch);  token $a_t$ = Transformer output",
            k=0.56, color=AM)
    yc = 23.0
    apex = np.exp(-0.5 * ((np.arange(T) - 12.5) / 2.8) ** 2)
    apex = 0.15 + 0.85 * apex / apex.max()
    for i in range(T):
        ax.add_patch(Rectangle((xs[i] + 1.0, yc), w - 2.0, 1.6, fc=TE, alpha=apex[i], ec=TE, lw=0.6, zorder=6))
    cv.text(2.4, yc + 0.8, r"$x_t$ / $a_t$", k=0.6)
    cv.text(1.6, yc + 4.2, "(3)", k=0.7, bold=True)
    names = ["onset", "mid", "apex"]
    for k, (s0, e0) in enumerate(G.phase_chunks()):
        cv.bracket(xs[s0] + 0.6, xs[e0 - 1] + w - 0.6, yc + 2.2, label=f"{names[k]} (k={k + 1})",
                   k=0.6, down=False, bold=False)
    cv.text(x0 + T * w - 0.2, yc - 0.6, r"opacity = apex weight $\alpha_t$ (schematic)", k=0.55,
            ha="right", va="top", color=SL)
    ym, pc_w, pc_h, mx = 33.0, 5.4, 3.0, 26.0
    vals = np.array([[.62, .20, .30, .22, .28, .12, .18],
                     [.78, .22, .33, .25, .30, .14, .20],
                     [.95, .18, .28, .24, .36, .12, .22]])  # schematic, target = Happy
    for k in range(3):
        for i, c in enumerate(CLS):
            y = ym + (2 - k) * pc_h
            ax.add_patch(Rectangle((mx + i * pc_w, y), pc_w, pc_h, fc=HUE[c], alpha=0.12 + 0.85 * vals[k, i],
                                   ec="white", lw=0.8, zorder=5))
            cv.text(mx + i * pc_w + pc_w / 2, y + pc_h / 2, f"{vals[k, i]:.2f}", k=0.5,
                    color="white" if vals[k, i] > 0.6 else "#333333")
        cv.text(mx - 0.6, ym + (2 - k) * pc_h + pc_h / 2, f"k={k + 1}", k=0.55, ha="right")
    for i, c in enumerate(CLS):
        cv.text(mx + i * pc_w + pc_w / 2, ym + 3 * pc_h + 0.5, c, k=0.55, va="bottom", color=shade(HUE[c], 0.7),
                bold=True)
    cv.text(mx + 3.5 * pc_w + 1.2, ym + 3 * pc_h + 3.4, r"$\cos(\mathbf{g},P_{c,k})/\tau_c$  (schematic)",
            k=0.62, ha="left")
    draw_ema(cv, 22.0, ym + 1.5 * pc_h, r=0.8)
    cv.text(22.0, ym + 1.5 * pc_h - 1.6, "EMA", k=0.55, va="top")
    cv.arrow([(6.0, yc + 3.1), (6.0, ym + 1.5 * pc_h), (20.8, ym + 1.5 * pc_h)], color=TE, lw=0.9, ms=6)
    cv.text(6.6, yc + 5.6, "chunk means", k=0.52, ha="left", color=SL)
    cv.text(1.6, ym + 3.4, "(4)", k=0.7, bold=True)
    cv.box(4.0, 47.0, 14.0, 4.6, r"$\mathbf{g}$ = [mean ; apex pool]", fc="white", ec=TE, k=0.56, bold=False, lw=0.8)
    cv.arrow([(18.0, 49.3), (mx + 3.5 * pc_w, 49.3), (mx + 3.5 * pc_w, ym + 3 * pc_h + 2.6)], color=SL, lw=0.9, ms=6)
    cv.text(1.6, 49.3, "(5)", k=0.7, bold=True)
    xr = mx + 7 * pc_w + 2.0
    cv.arrow([(mx + 7 * pc_w + 0.2, ym + 1.5 * pc_h), (xr + 2.0, ym + 1.5 * pc_h)], color=SL, lw=0.9, ms=6)
    cv.text(xr + 0.9, ym + 1.5 * pc_h + 1.0, r"LSE$_k$", k=0.6, va="bottom")
    lse = np.log(np.exp(vals / 0.1).sum(0)) * 0.1
    lse = (lse - lse.min()) / (lse.max() - lse.min())
    for i, c in enumerate(CLS):
        ax.add_patch(Rectangle((xr + 2.4, ym + 0.2 + i * 1.25), 0.5 + 6.0 * lse[6 - i], 0.95,
                               fc=HUE[CLS[6 - i]], ec="none", zorder=6))
    cv.text(xr + 6.0, ym + 9.6, r"$\mathbf{z}_{anc}$", k=0.66, va="bottom")
    class_legend(cv, 36.0, 54.6, k=0.55, gap=1.0, marker="s")
    cv.text(34.8, 54.6, "class hue:", k=0.55, ha="right")
    return cv


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    set_word_font()
    happy = G.load_clip(G.CLIP_HAPPY)
    for name, cv in [("AU-MambaFER_pipeline_v5", fig_pipeline(happy)),
                     ("AU-MambaFER_layers_v5", fig_layers()),
                     ("AU-MambaFER_phase_v5", fig_phase(happy)),
                     ("AU-MambaFER_dataflow_v5", fig_dataflow(happy))]:
        cv.report(name)
        cv.save(os.path.join(out, name))
        plt.close(cv.fig)


if __name__ == "__main__":
    main()
