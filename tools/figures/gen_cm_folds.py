"""Per-fold confusion matrices for the supplementary material, drawn with the same plotting code and colour maps as
../cm_asli/cm_asli.py (the main-paper confusion matrices): seaborn heatmap, annot .2f, square cells, white 0.5 grid,
'Normalized Count' colour bar; DFEW Blues, FERV39K Greens, MAFW maroon.
Symmetric model (thesis v1): values decoded from the original per-epoch confusion-matrix PNGs at the epoch with the
highest test UAR (v1_sym_decoded.json; each diagonal within 0.005 of the logged per-class recall).
Asymmetric variant (v2): counts from the frozen test predictions of best_uar.pt, chosen on validation (v2_asym_counts.json).
usage: python -I gen_cm_folds.py"""
import json, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
MAROON = LinearSegmentedColormap.from_list("draft", ["#f4f8fc", "#f3e4e6", "#b06a7a", "#7a1f2b"])
SEVEN = ["Happy", "Sad", "Neutral", "Angry", "Surprise", "Disgust", "Fear"]
MAFW = ["Anger", "Disgust", "Fear", "Happiness", "Neutral", "Sadness", "Surprise", "Contempt", "Anxiety", "Helplessness", "Disappointment"]
v1 = json.load(open("v1_sym_decoded.json")); v2 = json.load(open("v2_asym_counts.json"))

def draw(R, names, cmap, out):  # identical to the loop body of cm_asli.py
    plt.figure(figsize=(12, 10))
    sns.heatmap(R, annot=True, fmt=".2f", cmap=cmap, xticklabels=names, yticklabels=names,
                cbar_kws={"label": "Normalized Count"}, square=True, linewidths=0.5)
    plt.title("Confusion Matrix (Normalized)", fontsize=16, fontweight="bold", pad=20)
    plt.ylabel("True Label", fontsize=14); plt.xlabel("Predicted Label", fontsize=14)
    plt.xticks(rotation=45, ha="right"); plt.yticks(rotation=0); plt.tight_layout()
    for ext in ("pdf", "png"): plt.savefig(f"{out}.{ext}", dpi=600, bbox_inches="tight")
    plt.close()

def counts(c):
    C = np.array(c, float); return C / (C.sum(1, keepdims=True) + 1e-8)

for k in (1, 3, 5):
    for f in range(1, 6):
        draw(np.array(v1[f"dfew_sym_K{k}_f{f}"]["R"]), SEVEN, "Blues", f"cm_dfew_sym_K{k}_f{f}")
for f in range(1, 6):
    draw(counts(v2[f"dfew_asym_K3_f{f}"]["counts"]), SEVEN, "Blues", f"cm_dfew_asym_K3_f{f}")
    draw(np.array(v1[f"mafw_sym_K3_f{f}"]["R"]), MAFW, MAROON, f"cm_mafw_sym_K3_f{f}")
    draw(counts(v2[f"mafw_asym_K3_f{f}"]["counts"]), MAFW, MAROON, f"cm_mafw_asym_K3_f{f}")
draw(counts(v2["ferv39k_asym_K3_s42"]["counts"]), SEVEN, "Greens", "cm_ferv39k_asym_K3_s42")
