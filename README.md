<div align="center">

# AU-MambaFER: Anatomically Grounded Prototypes with Mamba Temporal Modeling for Imbalanced Dynamic Facial Expression Recognition

**Theophilus Ezra Nugroho Pandin**$^{1}$, **Yi-Zeng Hsieh**$^{1}$

$^{1}$ Department of Electrical Engineering, National Taiwan University of Science and Technology (NTUST), Taiwan<br>
$^{1}$ Computational Intelligence and Human-Computer Interaction Lab (<a href="https://cihci.ee.ntust.edu.tw/ver190813/">CIHCI Lab</a>) NTUST

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Web demo](https://img.shields.io/badge/demo-live-orange.svg)](https://au-mambafer.tail749a31.ts.net)

</div>

## 🚀 News
- **(Dec 2026):** Per-fold confusion matrices for DFEW, MAFW, and FERV39K (symmetric model and asymmetric variant) and the new architecture figures are released.
- **(Nov 2026):** Public web demo online, and the v2 package (`aumambafer/`) with validation-based model selection is released.
- **(Oct 2026):** Training, ablation, and evaluation code of AU-MambaFER is released.

## 🎮 Interactive Demo

> Try AU-MambaFER in your browser, with no installation:

**[https://au-mambafer.tail749a31.ts.net](https://au-mambafer.tail749a31.ts.net)** (desktop and phone; it can be installed as an app from the browser menu)

**The demo supports:**
- 📹 **Live camera**: predictions every few frames over a WebSocket
- 🎬 **Video upload**: a short clip with one face (up to 30 MB)

Each inference returns:
- 🎯 The predicted expression with the probability of every class, and an expression timeline for uploaded videos
- 🔥 **"Why this prediction?"**: Grad-CAM on the face, MediaPipe landmarks with action-unit (AU) regions, and the regions ranked by attention next to the FACS AUs of the predicted class

The main model is the v2 asymmetric variant on DFEW Fold 1, chosen on a validation split and tested once (67.6% UAR on that fold). A menu also offers the best AU-MambaFER v1 checkpoint of each dataset (DFEW, MAFW, FERV39K, CREMA-D, RAVDESS, eNTERFACE'05) with its test numbers (details in the Web Demo section below). Frames are processed in memory and are not stored or logged. The model labels visible facial movement in short clips; it does not read feelings or intent.

A self-contained Colab notebook of the thesis demo is in [`notebooks/AU_MambaFER_Demo_Standalone.ipynb`](notebooks/AU_MambaFER_Demo_Standalone.ipynb) (download it, then upload it in Colab via File → Upload notebook).

## 📄 Abstract
<div align="justify">
Dynamic facial expression recognition (DFER) in the wild faces two problems. Most models learn class representations from labels alone and ignore how facial muscles produce expressions. In addition, minority classes such as Disgust and Fear are rare in training data and are often missed. In this paper, we propose AU-MambaFER, a DFER framework that anchors emotion prototypes in the Action Units (AUs) of the Facial Action Coding System (FACS) and models temporal dynamics with Mamba state space models. Specifically, we build class prototypes from a FACS AU knowledge matrix. A geometry-preservation loss keeps the cosine similarity of these prototypes close to the AU Jaccard similarity of their classes. We then model the frame sequence with stacked Mamba blocks and sum the logits of a linear head and the AU anchor head. In a three-seed ablation on one DFEW fold, Mamba raises the Weighted Average Recall (WAR) in every seed but not the Unweighted Average Recall (UAR). Additionally, we reduce class imbalance at three levels: weighted sampling of the data, prototype diversity in the features, and per-class temperatures at the decision boundary. On DFEW, AU-MambaFER reaches a 5-fold mean UAR of 68.43%, the highest among the compared visual-only methods. On FERV39K, a variant with learnable anchors instead of the AU prior reaches 46.39%. On MAFW, the 5-fold mean UAR is 44.32%. On DFEW, Fear recall reaches 51.66%.

<br><br>

**Keywords:** Action unit, class imbalance, dynamic facial expression recognition, facial action coding system, Mamba state space model, prototype learning.
</div>

---

## 🏗️ Architecture

<div align="center">
  <h3>Label-Only Versus AU-Anchored Prototypes</h3>
  <img src="assets/architecture/AU-MambaFER_fig1_paradigm_v2.png" alt="Label-only feature space versus the AU-anchored prototype space" width="600"/>
  <p><i>(a) Label-only feature space versus the AU-anchored prototype space of AU-MambaFER. (b) FACS AU regions on two DFEW clips.</i></p>

  <br>

  <h3>Overall Architecture</h3>
  <img src="assets/architecture/AU-MambaFER_pipeline_v5.png" alt="Overall architecture of AU-MambaFER and its asymmetric variant"/>
  <p><i>Overall architecture of AU-MambaFER and its asymmetric variant. (a) Overview. (b) Causal selective scan of the Mamba blocks. (c) Bidirectional attention of the Transformer branch. (d) AU prototype matching. Slate lines are shared by both variants, teal lines belong to the symmetric main model, and dashed amber parts belong only to the asymmetric variant.</i></p>

  <br>

  <h3>Layer Details</h3>
  <img src="assets/architecture/AU-MambaFER_layers_v5.png" alt="Layer details" width="600"/>
  <p><i>Layer details of AU-MambaFER and its asymmetric variant (amber: asymmetric variant only).</i></p>

  <br>

  <h3>Phase-Aware Prototypes and Data Flow</h3>
  <img src="assets/architecture/AU-MambaFER_phase_v5.png" alt="Phase-aware processing of a DFEW Happy clip"/>
  <p><i>Phase-aware processing of a DFEW Happy clip (K = 3). Top: the onset, mid, and apex chunks that drive the EMA update. Bottom: frame opacity shows the apex weight α<sub>t</sub> of the pooling (schematic).</i></p>
  <img src="assets/architecture/AU-MambaFER_dataflow_v5.png" alt="Token-level data flow of the AU anchor head" width="700"/>
  <p><i>Token-level data flow of the AU anchor head (schematic values).</i></p>
</div>

The scripts that draw these figures are in [`tools/figures/`](tools/figures/).

---

## ⚙️ Getting Started

### 1. Installation

Step 1: Clone the repository
```bash
git clone https://github.com/theophiluspandin/AU-MambaFER.git
cd AU-MambaFER
```

Step 2: Environment setup
```bash
conda create -n au-mambafer python=3.10 -y
conda activate au-mambafer
pip install -r requirements.txt
cp configs/paths.env.example configs/paths.env   # then set FER_ROOT, HF_HOME, FER_PYTHON
```

Step 3: Mamba CUDA kernels (training)
```bash
pip install mamba-ssm   # see https://github.com/state-spaces/mamba for build notes
```
The demos run without this step: they fall back to a pure-PyTorch Mamba with the same parameter names.

Step 4: Check the installation
```bash
pytest -m "not gpu and not slow"   # CPU tests
python scripts/reproduce.py        # recomputes the result tables from the run logs
```

### 2. Dataset Preparation

- **DFEW**: download from the [official DFEW page](https://dfew-dataset.github.io/).
- **FERV39K**: download from the [FERV39K page](https://wangyanckxx.github.io/Proj_CVPR2022_FERV39k.html).
- **MAFW**: download from the [MAFW page](https://mafw-database.github.io/MAFW/).
- **Lab-controlled sets**: [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D), [RAVDESS](https://zenodo.org/records/1188976), and eNTERFACE'05.

Keep the official train/test split files of each dataset. Point `FER_ROOT` in `configs/paths.env` to the folder that holds them; the split files used for validation-based selection are in [`splits/`](splits/).

### 3. Model Weights

Checkpoints are too large for git and are hosted on Google Drive (DFEW 5-fold runs, about 37 GB; demo models, about 15 GB). The download scripts and the full file list are in [`CHECKPOINTS_MANIFEST.md`](CHECKPOINTS_MANIFEST.md):
```bash
pip install gdown
python scripts/download_checkpoints.py   # DFEW training-run checkpoints
```

---

## 🚀 Training & Evaluation

**Symmetric model (thesis v1 scripts, one file per dataset).** These scripts evaluate the test fold after every epoch and keep the best epoch, the protocol of the main comparison tables.

```bash
# DFEW, 5-fold cross-validation, K = 1 prototype per class
python train/train_AUmobilemamba_DFEW.py --help
# FERV39K (official split) and MAFW (5 folds, 11 classes)
python train/train_AUmobilemamba_FERV39K.py --help
python train/train_AUmobilemamba_MAFW.py --help
# Ablations (no AU prior, no Mamba, no Mamba + no AU, backbone only)
python ablation/train_AUmobilemamba_DFEW_ablation.py --help
```

**v2 package (`aumambafer/`, asymmetric variant).** The checkpoint is chosen on a validation split (10% of each training fold), and with `--final-test` the test fold is evaluated once at the end. This is the command of the DFEW runs in the paper:

```bash
for fold in 1 2 3 4 5; do
    python tools/train.py --config configs/final.yaml --dataset dfew --fold $fold --seed 42 \
        --stage final --final-test --splits splits/dfew_official_folds_val10_seed42.json \
        --set model.backbone.grad_checkpointing=10
done
# re-evaluate a finished run on its test fold
python tools/test.py --run-dir runs/dfew/<run_folder>
```

See [`train/README.md`](train/README.md) and `python tools/train.py --help` for every option.

---

## 📈 Main Results

> Values as reported in the paper. In-the-wild rows use the epoch with the highest test UAR (the common protocol of the compared methods), so they are optimistic; validation-selected numbers are given below each table.

### DFEW (5-Fold Cross-Validation)
| Method | Dis. (%) | Fea. (%) | UAR (%) | WAR (%) |
|--------|---------|---------|---------|---------|
| MAE-DFER | 18.62 | 42.35 | 63.41 | 74.43 |
| A3lign-DFER | N/A | N/A | 64.09 | 74.20 |
| FineCLIPER | 20.47 | 38.72 | 65.98 | 76.21 |
| S4D | 27.59 | 44.57 | 66.80 | 76.68 |
| PTH-Net | 24.14 | 47.73 | 62.28 | 70.85 |
| CLAIP-Emo (audio-visual) | N/A | N/A | 69.52 | 80.14 |
| **AU-MambaFER (K=1), 5-fold mean** | **36.54** | **51.66** | **68.43** | **76.43** |

With validation-based selection, the asymmetric variant (K = 3) reaches a 5-fold mean UAR of 68.36% (seed 42) and 67.23% (seed 43).

### FERV39K (Official Split)
| Method | UAR (%) | WAR (%) |
|--------|---------|---------|
| MAE-DFER | 43.12 | 52.07 |
| UMBEnet | 44.01 | 52.10 |
| S4D | 43.41 | 53.65 |
| FineCLIPER | 45.22 | 53.98 |
| **AU-MambaFER (learnable anchors instead of the AU prior)** | **46.39** | **55.69** |

With validation-based selection, the AU-prior model with flip test-time augmentation reaches 45.11% / 45.16% UAR (seeds 42 / 43), and the asymmetric variant 44.08% / 43.57%.

### MAFW (5-Fold Cross-Validation, 11 Classes)
| Method | UAR (%) | WAR (%) |
|--------|---------|---------|
| MAE-DFER | 41.62 | 54.31 |
| S4D | 43.72 | 58.44 |
| FineCLIPER | 45.01 | 56.91 |
| UMBEnet (audio-visual) | 46.92 | 57.25 |
| **AU-MambaFER (K=3), 5-fold mean** | **44.32** | **54.82** |

With validation-based selection, the asymmetric variant reaches 42.48% (seed 42) and 43.87% (seed 43).

### Lab-Controlled Benchmarks (Subject-Independent Folds, Validation-Selected)
| Dataset | Classes | Folds | UAR (%) | WAR (%) |
|---------|---------|-------|---------|---------|
| CREMA-D | 6 | 5 | 74.10 ± 2.00 | 74.18 ± 2.00 |
| RAVDESS | 8 | 6 | 80.86 ± 6.47 | 79.93 ± 6.65 |
| eNTERFACE'05 | 6 | 5 | 57.95 ± 3.40 | 57.94 ± 3.41 |

Every number can be recomputed from the run logs with `python scripts/reproduce.py` (spec: [`results/paper_tables.yaml`](results/paper_tables.yaml)).

---

## 🧮 Confusion Matrices

Normalized per true class (rows: true labels). Each fold has one checkpoint. **Symmetric model:** the epoch with the highest test UAR, as in the main tables; the values were read back from the matrices saved during training, and every diagonal matches the logged per-class recall within 0.005. **Asymmetric variant:** the checkpoint chosen on the validation split, from the saved test predictions. The two variants follow different selection protocols, so their matrices are not a controlled comparison. Labels give UAR / WAR (%).

### DFEW, Symmetric Model (K = 1, 3, 5)
![DFEW symmetric, per fold](assets/results/confusion_matrices/dfew_symmetric_K1_K3_K5_folds.png)

The error pattern is the same for every K and fold: Happy has the highest recall (0.92–0.97), and the largest confusions are Disgust → Neutral (0.32–0.34 on average), Fear → Surprise (0.21–0.23), and Disgust → Angry (0.14–0.16). Disgust recall varies most across folds because each test fold has only 29 Disgust clips.

### DFEW, Asymmetric Variant (K = 3)
![DFEW asymmetric, per fold](assets/results/confusion_matrices/dfew_asymmetric_K3_folds.png)

Mean recall of Disgust 0.50 and Fear 0.65, with lower Neutral (0.62) and Angry (0.64): the variant trades majority-class recall for minority-class recall. K = 3 is the value selected on the DFEW Fold 1 validation split; K = 1 is the only other value run on all five folds (mean UAR 66.94% against 68.36%).

### MAFW, Symmetric Model (K = 3)
![MAFW symmetric, per fold](assets/results/confusion_matrices/mafw_symmetric_K3_folds.png)

### MAFW, Asymmetric Variant (K = 3)
![MAFW asymmetric, per fold](assets/results/confusion_matrices/mafw_asymmetric_K3_folds.png)

In both variants, Contempt, Helplessness, and Disappointment are the weakest classes (36–53 test clips per fold), confused with each other and with Anxiety and Neutral.

### FERV39K, Asymmetric Variant (K = 3, Seed 42)
<img src="assets/results/confusion_matrices/ferv39k_asymmetric_K3.png" alt="FERV39K asymmetric" width="450"/>

Disgust and Fear reach 0.38 and 0.34 recall, against 0.21 and 0.22 for the learnable-anchor model of the main table, while Neutral falls to 0.31.

The matrices of the main paper (DFEW Fold 2, FERV39K, MAFW Fold 4, and the pooled lab-controlled sets) are `cm_*.png` in [`assets/results/confusion_matrices/`](assets/results/confusion_matrices/). The per-fold data and the scripts that draw every matrix are in [`tools/figures/`](tools/figures/).

---

## 🖼️ Qualitative Results

### Grad-CAM Attention
![Grad-CAM heatmaps with MediaPipe AU landmark overlays](assets/results/gradcam_heatmaps.png)

*Grad-CAM heatmaps with MediaPipe AU landmark overlays: (top) DFEW, (middle) FERV39K, (bottom) MAFW.*

---

## 🖥️ Web Demo

| Desktop | Phone |
|:-------:|:-----:|
| ![Web demo, desktop](assets/demo/web_demo_desktop.png) | ![Web demo, phone](assets/demo/web_demo_phone.png) |

**Sample: "Why this prediction?" on a phone camera clip.** Grad-CAM on the face with the landmark regions of the most-attended action units (left), and the per-region AU breakdown, the FACS prototype of the predicted class, and the frame importance (right).

| Heatmap | Action units |
|:-------:|:------------:|
| <img src="assets/demo/sample_explain_heatmap.jpg" alt="Grad-CAM heatmap of a happy clip with AU regions" width="320"/> | <img src="assets/demo/sample_explain_action_units.jpg" alt="Action units behind the happy prediction" width="320"/> |

Run it yourself (GPU, Docker with the NVIDIA runtime):
```bash
# FER_HOST_ROOT: folder with pretrained/mediapipe; HF_HOST_HOME: Hugging Face cache with CLIP;
# CKPT_DIR: run folder with config.yaml and best_uar.pt
FER_HOST_ROOT=/path/to/FER HF_HOST_HOME=/path/to/hf_home CKPT_DIR=/path/to/run \
  docker compose up -d demo        # serves http://127.0.0.1:8000
```
Without Docker: `python -m uvicorn serving.app:app --port 8000` with `DEMO_CHECKPOINT` and `DEMO_CONFIG` set.

**Model choice.** Besides the main v2 model, the demo can serve the best AU-MambaFER v1 checkpoint of each dataset (DFEW, MAFW, FERV39K, CREMA-D, RAVDESS, eNTERFACE'05), listed with their test UAR/WAR in [`serving/v1_models.json`](serving/v1_models.json). Put those files in a folder and set `V1_MODEL_DIR` (Docker) or `DEMO_V1_DIR`; only the files present are offered. The DFEW, MAFW and FERV39K v1 checkpoints were picked on the test set (v1 protocol), so their numbers are optimistic. "Why this prediction?" works for the main model only.

The demo checkpoints of the Colab notebook are fetched by the notebook itself (see [`CHECKPOINTS_MANIFEST.md`](CHECKPOINTS_MANIFEST.md)).

---

## 📝 Citation
If you find this code or our paper useful in your research, please consider citing our work:

```bibtex
@misc{pandin2026aumambafer,
      title={AU-MambaFER: Anatomically Grounded Prototypes with Mamba Temporal Modeling for Imbalanced Dynamic Facial Expression Recognition},
      author={Theophilus Ezra Nugroho Pandin and Yi-Zeng Hsieh},
      year={2026},
      howpublished={\url{https://github.com/theophiluspandin/AU-MambaFER}},
}
```

## 🙏 Acknowledgements
This work builds upon the foundations provided by:
- [CLIP](https://github.com/openai/CLIP) - ViT-L/14 image encoder
- [Mamba](https://github.com/state-spaces/mamba) - Selective state space model and CUDA kernels
- [LoRA](https://github.com/microsoft/LoRA) - Low-rank adaptation of the backbone
- [MediaPipe](https://github.com/google-ai-edge/mediapipe) - Face landmarks and blendshapes for the AU overlays

## 📜 License
Code: MIT, see [LICENSE](LICENSE). DFEW, FERV39K, MAFW, CREMA-D, RAVDESS, and eNTERFACE'05 are distributed by their owners under their own research-only terms and are not included; checkpoints trained on them inherit those terms (see [`MODEL_CARD.md`](MODEL_CARD.md)).

<br>

<div align="center">
  <b>&copy; <a href="https://cihci.ee.ntust.edu.tw/ver190813/">CIHCI Lab</a></b>
</div>
