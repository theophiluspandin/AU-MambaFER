# Pretrained checkpoint manifest

`.pth` files are excluded from this git repo and hosted on Google Drive instead,
matching the reference PTH-Net repo's own approach.

## Status

- **DFEW training-run checkpoints (15 files, ~37GB): uploaded.**
  Google Drive folder: https://drive.google.com/drive/folders/1tI0HqZuhBCa0eIg1ykMUWssrKghI15xb
  This folder is a flat mirror of the original `AU-MambaFER/` folder (original names,
  spaces/parens intact) — 8 subfolders, each holding that run's plots/logs *and* its
  `.pth` checkpoint(s). `scripts/download_checkpoints.py` restores the `.pth` files to
  `results/DFEW_training_runs/` (created on download; the logs are not part of the git repo).
- **Demo model checkpoints (8 files, ~15GB): uploaded.**
  https://drive.google.com/drive/folders/1AabWQf-Yg8Wc_isg3GPS2luM3xZQ3niu
  (folder "AU-MambaFER-checkpoints", shared by link, flat). Verified in Google Colab on
  2026-10-05: `DFEWBestModel.pth` and `MAFWBestModel.pth` (2.68 GB each) were downloaded
  with `gdown` and loaded by the thesis-v1 Flask demo; the other six files are listed in the folder
  but were not downloaded or loaded during that run.

## Drive folder structure (as uploaded)

```
<Drive root — id 1tI0HqZuhBCa0eIg1ykMUWssrKghI15xb>/
├── Full_K1/            -> restores to results/DFEW_training_runs/Full_K1/Fold 1/
├── Full_K2/            -> restores to results/DFEW_training_runs/Full_K2/Fold 2/
├── Full_K3/            -> restores to results/DFEW_training_runs/Full_K3/Fold 5/
├── Full_K5/            -> restores to results/DFEW_training_runs/Full_K5/Fold 5/
├── Ablation_without_AU/                -> results/DFEW_training_runs/Ablation_without_AU/
├── Ablation_without_Mamba/             -> results/DFEW_training_runs/Ablation_without_Mamba/
├── Ablation_without_Mamba_AU/          -> results/DFEW_training_runs/Ablation_without_Mamba_AU/
└── Ablation_without_LoRA_Mamba_AU_(Backbone Only)/
        -> results/DFEW_training_runs/Ablation_without_LoRA_Mamba_AU_(Backbone Only)/EfficientNetV2s/
```

Note: each `Full_K*` Drive folder holds all 5 folds' plots/logs, but only the fold
that actually has a `.pth` in it (per the table below) needs its checkpoint restored —
the other folds in that K-run don't have saved checkpoints.

## Checkpoint files -> local destination

| Drive subfolder | File(s) | Local destination |
|---|---|---|
| `Full_K1/` | `best_uar_model_fold1.pth`, `best_war_model_fold1.pth` | `results/DFEW_training_runs/Full_K1/Fold 1/` |
| `Full_K2/` | `best_uar_model_fold2.pth`, `best_war_model_fold2.pth` | `results/DFEW_training_runs/Full_K2/Fold 2/` |
| `Full_K3/` | `best_uar_model_fold5.pth`, `best_war_model_fold5.pth` | `results/DFEW_training_runs/Full_K3/Fold 5/` |
| `Full_K5/` | `best_uar_model_fold5.pth`, `best_war_model_fold5.pth` | `results/DFEW_training_runs/Full_K5/Fold 5/` |
| `Ablation_without_AU/` | `best_uar_model_fold1.pth`, `best_war_model_fold1.pth` | `results/DFEW_training_runs/Ablation_without_AU/` |
| `Ablation_without_Mamba/` | `best_uar_model_fold1.pth`, `best_war_model_fold1.pth` | `results/DFEW_training_runs/Ablation_without_Mamba/` |
| `Ablation_without_Mamba_AU/` | `best_uar_model_fold1.pth`, `best_war_model_fold1.pth` | `results/DFEW_training_runs/Ablation_without_Mamba_AU/` |
| `Ablation_without_LoRA_Mamba_AU_(Backbone Only)/` | `best_model_fold4.pth` | `results/DFEW_training_runs/Ablation_without_LoRA_Mamba_AU_(Backbone Only)/EfficientNetV2s/` |

## Demo model checkpoints (thesis v1)

Google Drive folder ("AU-MambaFER-checkpoints"):
https://drive.google.com/drive/folders/1AabWQf-Yg8Wc_isg3GPS2luM3xZQ3niu

Flat upload of 8 files with their original names (Drive file IDs are what
`notebooks/AU_MambaFER_Demo_Standalone.ipynb` uses to fetch only what you ask for):

| File | Drive file ID | Checked in Colab |
|---|---|---|
| `DFEWBestModel.pth` | `1Y5b61Z4tPoS6JEWrPbk4qmPmnn0M5kI7` | downloaded + loaded |
| `MAFWBestModel.pth` | `1ZwhjNmoQzuh138Ai3WytkPW8502Weu5j` | downloaded + loaded + tested on 2 clips |
| `FERV39KBestModel.pth` | `1E2Km7YKAFlpRgm6WuASJUmHNbKWBl5ha` | not downloaded |
| `ViTBaseModel.pth` | `1erC6Aj-SYzoqdrBKFPtH3bNjFTcz2f3q` | not downloaded |
| `ViTLargeModel.pth` | `1Xkg5okxAlyYmv3fL0Ycwa4UNA7dI9StQ` | not downloaded |
| `ViT_LargeBaseModel.pth` | `1dsPe5Zl-7ViIH9CEuRV3oHmZAUD2effc` | not downloaded |
| `EfficientV2Model.pth` | `1i1PaoIqmkVuHJ0O0j5IM8tj4KGt8wJ07` | not downloaded |
| `ConvNextModel.pth` | `12-YXdceSvfo962EajwxQaO_yp7faBVM8` | not downloaded |

### What the checkpoints contain (inspected: `MAFWBestModel.pth`)

- A dict with `model`, `ema`, `optimizer`, `scheduler`, `config`, `epoch`, `monitor`,
  `uar`, `war` and minority-class stats. This file is epoch 3 of MAFW fold 4,
  UAR 50.18 / WAR 62.88 — the best-fold figures reported in the thesis.
- The temporal block is the simple selective-SSM layout (`A`/`B`/`C` parameters), **not**
  `mamba_ssm` weights. The demo app detects this from the checkpoint itself.
- `model` and `ema` each hold 544 parameter tensors and **neither stores BatchNorm running
  statistics** (`feat_proj.1`, `cls_head.2`). The two entries hold different values.
  Training evaluated with the EMA weights; the demo loads `model`. The effect of this
  difference on accuracy has not been measured (see "Known limitations" in the README).
- `DFEWBestModel.pth` and the other files were not inspected.

## Downloading

```bash
pip install gdown

# DFEW training-run checkpoints (15 files, ~37GB) -> results/DFEW_training_runs/
python scripts/download_checkpoints.py

# Demo model checkpoints: fetched by notebooks/AU_MambaFER_Demo_Standalone.ipynb (Cell 5)
```
