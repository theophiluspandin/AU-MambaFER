#!/usr/bin/env python3
"""
Download AU-MambaFER's DFEW training-run checkpoints from Google Drive and restore
them to their expected repo-relative locations.

See CHECKPOINTS_MANIFEST.md at the repo root for the full file list and the Drive
folder <-> local-path mapping this script implements.

The thesis-v1 demo checkpoints are not covered by this script: the Colab notebook
notebooks/AU_MambaFER_Demo_Standalone.ipynb downloads them itself (see CHECKPOINTS_MANIFEST.md).

Requires: pip install gdown

Usage:
    python scripts/download_checkpoints.py
"""
import shutil
import sys
from pathlib import Path

try:
    import gdown
except ImportError:
    sys.exit(
        "gdown is required for this script. Install it with:\n"
        "    pip install gdown"
    )

GOOGLE_DRIVE_FOLDER_ID = "1tI0HqZuhBCa0eIg1ykMUWssrKghI15xb"

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_ROOT = REPO_ROOT / "results" / "DFEW_training_runs"

# Drive subfolder name -> local destination directory (repo-relative). The Drive
# folder is a flat mirror of each run's directory (same names as the original
# AU-MambaFER/ source), but only some folds within each Full_K* run actually have a
# saved checkpoint — that's the fold this maps to.
PATH_MAP = {
    "Full_K1": RESULTS_ROOT / "Full_K1" / "Fold 1",
    "Full_K2": RESULTS_ROOT / "Full_K2" / "Fold 2",
    "Full_K3": RESULTS_ROOT / "Full_K3" / "Fold 5",
    "Full_K5": RESULTS_ROOT / "Full_K5" / "Fold 5",
    "Ablation_without_AU": RESULTS_ROOT / "Ablation_without_AU",
    "Ablation_without_Mamba": RESULTS_ROOT / "Ablation_without_Mamba",
    "Ablation_without_Mamba_AU": RESULTS_ROOT / "Ablation_without_Mamba_AU",
    "Ablation_without_LoRA_Mamba_AU_(Backbone Only)":
        RESULTS_ROOT / "Ablation_without_LoRA_Mamba_AU_(Backbone Only)" / "EfficientNetV2s",
}


def main():
    tmp_dir = REPO_ROOT / ".checkpoint_download_tmp"
    tmp_dir.mkdir(exist_ok=True)

    print(f"Downloading checkpoint folder (Drive ID: {GOOGLE_DRIVE_FOLDER_ID}) ...")
    gdown.download_folder(id=GOOGLE_DRIVE_FOLDER_ID, output=str(tmp_dir), quiet=False)

    found_any = False
    for drive_subfolder, dest_dir in PATH_MAP.items():
        src_dir = tmp_dir / drive_subfolder
        if not src_dir.exists():
            print(f"  [skip] {drive_subfolder} not found in downloaded folder")
            continue
        dest_dir.mkdir(parents=True, exist_ok=True)
        for f in src_dir.glob("*.pth"):
            target = dest_dir / f.name
            shutil.move(str(f), str(target))
            print(f"  [ok] {f.name} -> {target.relative_to(REPO_ROOT)}")
            found_any = True

    shutil.rmtree(tmp_dir, ignore_errors=True)
    if not found_any:
        print(
            "Warning: no .pth files were found/moved. The Drive folder structure may "
            "have changed — check CHECKPOINTS_MANIFEST.md against the current Drive "
            "contents."
        )
    print("Done. The demo checkpoints are fetched by notebooks/AU_MambaFER_Demo_Standalone.ipynb.")


if __name__ == "__main__":
    main()
