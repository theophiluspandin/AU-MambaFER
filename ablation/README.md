# thesis-v1 ablation scripts (legacy)

These scripts produced the thesis results. They are kept unchanged except for the default
paths (now read from `FER_ROOT`, see `configs/paths.env.example`).

Protocol: the scripts load the official **test** list as `val_csv` (for example
`train_AUmobilemamba_DFEW.py`, `val_csv = .../test(single-labeled)/set_{fold}.csv`) and keep
the epoch with the best UAR on it. Numbers from them are protocol (C), optimistic. Use
`python scripts/reproduce.py` for the same runs without selection (protocol B), and the v2
package (`tools/train.py`) for validation-based selection (protocol A).

The temporal blocks in these runs used the fallback SSM (input-independent A, B, C, D).
