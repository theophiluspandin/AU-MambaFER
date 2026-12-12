# Model card: AU-MambaFER

## Model

Dynamic facial expression recognition from a 16-frame face clip (224 x 224). CLIP ViT-L/14
backbone (frozen, LoRA r=16 on qkv, proj, fc1, fc2), projection to 512-d, three state-space
blocks, a linear head and an AU-prototype anchor head whose logits are summed.
Parameters: 315.8 M in total, 12.7 M trainable (6.3 M of them LoRA). One clip costs about
2.6 TFLOPs; inference takes about 26 ms per clip on an RTX 5090 (bf16).

Two lineages exist. **v1** (the thesis runs, scripts in `train/`, `ablation/`) used a
fallback SSM with input-independent A, B, C, D and selected the reported epoch on the test
fold. **v2** (`aumambafer/`) implements the selective S6 scan and selects on a validation
split.

## Intended use

Research on facial expression recognition: benchmarking, ablations, and qualitative
analysis on the datasets below. Demonstrations that clearly state the accuracy limits.

## Out of scope

Decisions about people: hiring, education, policing, border control, health, insurance,
credit, or any assessment of emotion, honesty, or intent of a real person. The model
predicts a label for the visible facial movement in a short clip; it does not measure an
internal emotional state.

## Training data

DFEW (movie clips, 7 classes), FERV39K (4 scene types, 7 classes), MAFW (11 classes), and
eNTERFACE'05 (acted, 6 classes). Each dataset is distributed by its owners under a
research-only agreement and is not included here. Checkpoints trained on them should be
shared only under terms compatible with those agreements.

Known biases: the in-the-wild datasets are drawn mostly from films and TV; the class
distribution is skewed (Disgust and Fear are rare); demographic coverage was not audited.

## Evaluation

| Dataset | Protocol | UAR (%) | WAR (%) |
|---|---|---|---|
| DFEW, 5 folds (v1) | best epoch on the test fold (optimistic) | 68.43 | 76.43 |
| DFEW, 5 folds (v1) | last epoch, no selection | 63.32 | 74.27 |
| eNTERFACE'05, 5 subject-independent folds (v1) | validation selection, test once | 57.9 ± 3.4 | 57.9 ± 3.4 |

Recompute with `python scripts/reproduce.py`. Per-class recall for Disgust and Fear is
much lower than for Happy and Neutral and varies by several points between folds.

## Limitations

- Accuracy around 63 % UAR on DFEW without epoch selection: one clip in three is
  misclassified on average, more for the rare classes.
- In a controlled 5-fold ablation the v1 state-space stack lowered UAR; the temporal
  module is not established as a contribution.
- Single seed per fold for every reported run.

## Licence

Code: MIT. Backbone weights: OpenAI CLIP (MIT). Fine-tuned checkpoints: subject to the
dataset agreements above.
