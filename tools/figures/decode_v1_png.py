"""Read the two-decimal values of a seaborn confusion-matrix PNG (thesis-v1 runs) by glyph matching.
usage: python -I decode_v1_png.py <png> <n_classes>  -> prints JSON {"R": [[...]]}"""
import sys, json, numpy as np
from PIL import Image
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage

def templates(h):
    out = {}
    for ch in "0123456789.":
        fig = plt.figure(figsize=(1, 1), dpi=300); fig.text(0.1, 0.3, ch, fontsize=10); fig.canvas.draw()
        a = np.asarray(fig.canvas.buffer_rgba())[..., 0] < 128; plt.close(fig)
        ys, xs = np.nonzero(a); out[ch] = norm(a[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
    return out

def norm(g):
    return np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize((16, 24), Image.BILINEAR), float) / 255

def region(im):
    tint = (im[..., 2].astype(int) - im[..., 0].astype(int) > 2) | (np.abs(im.astype(int) - 255).sum(-1) > 30)
    cols = ndimage.binary_closing(tint.mean(0) > 0.3, np.ones(31)); rows = ndimage.binary_closing(tint.mean(1) > 0.3, np.ones(31))
    def run(v):  # first long run
        best, s = None, None
        for i, x in enumerate(list(v) + [False]):
            if x and s is None: s = i
            if not x and s is not None:
                if best is None or i - s > best[1] - best[0]: best = (s, i)
                s = None
        return best
    return run(rows), run(cols)

def main(path, n):
    im = np.asarray(Image.open(path).convert("RGB"))
    (r0, r1), (c0, c1) = region(im)
    ch, cw = (r1 - r0) / n, (c1 - c0) / n
    T = templates(None); R = np.zeros((n, n)); bg = np.zeros((n, n, 3))
    for i in range(n):
        for j in range(n):
            y0, y1, x0, x1 = int(r0 + i * ch + 15), int(r0 + (i + 1) * ch - 15), int(c0 + j * cw + 15), int(c0 + (j + 1) * cw - 15)
            cell = im[y0:y1, x0:x1].astype(int)
            b = np.median(cell[:12].reshape(-1, 3), 0); bg[i, j] = b
            txt = np.abs(cell - b).sum(-1) > 150
            lab, k = ndimage.label(txt); objs = ndimage.find_objects(lab)
            glyphs = sorted([o for o in objs if (o[0].stop - o[0].start) * (o[1].stop - o[1].start) > 4 and o[0].start > 0 and o[1].start > 0 and o[0].stop < txt.shape[0] and o[1].stop < txt.shape[1]], key=lambda o: o[1].start)
            s = ""
            for o in glyphs:
                g = norm(txt[o]); hh = o[0].stop - o[0].start
                if hh < 0.4 * max(q[0].stop - q[0].start for q in glyphs): s += "."; continue
                s += min("0123456789", key=lambda c: ((T[c] - g) ** 2).sum())
            R[i, j] = float(s)
    return R, bg

if __name__ == "__main__":
    R, bg = main(sys.argv[1], int(sys.argv[2]))
    np.save(sys.argv[1] + ".bg.npy", bg)
    print(json.dumps({"R": R.tolist()}))
