"""Evaluation metrics. The validation loss is plain NLL whatever the training loss (fixes C9)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


def confusion_matrix(pred: np.ndarray, target: np.ndarray, num_classes: int) -> np.ndarray:
    """[true, predicted] counts."""
    return np.bincount(target * num_classes + pred, minlength=num_classes**2).reshape(
        num_classes, num_classes
    )


def expected_calibration_error(
    probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 15
) -> float:
    """Σ_bins |accuracy - confidence| x share of samples, equal-width confidence bins."""
    conf, pred = probs.float().max(dim=1)
    correct = (pred == labels).float()
    bins = torch.clamp((conf * n_bins).long(), max=n_bins - 1)
    ece = 0.0
    for b in bins.unique():
        m = bins == b
        ece += m.float().mean().item() * abs(correct[m].mean().item() - conf[m].mean().item())
    return ece


def classification_metrics(
    logits: torch.Tensor, labels: torch.Tensor, num_classes: int
) -> dict[str, Any]:
    """WAR (accuracy), UAR (mean recall over classes present in `labels`), macro/weighted F1 (over
    classes present in labels or predictions, as sklearn), NLL, ECE, per-class recall (NaN for
    classes without samples), prediction histogram and the largest predicted-class share."""
    logits, labels = logits.detach().float().cpu(), labels.detach().cpu()
    pred = logits.argmax(dim=1)
    cm = confusion_matrix(pred.numpy(), labels.numpy(), num_classes)
    tp, support, predicted = np.diag(cm), cm.sum(axis=1), cm.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        recall = tp / support
    seen = (support + predicted) > 0
    f1 = 2 * tp[seen] / (support[seen] + predicted[seen])
    return {
        "war": float(tp.sum() / cm.sum()),
        "uar": float(np.nanmean(recall)),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float((f1 * support[seen]).sum() / support.sum()),
        "nll": F.cross_entropy(logits, labels).item(),
        "ece": expected_calibration_error(logits.softmax(dim=1), labels),
        "per_class_recall": recall.tolist(),
        "pred_hist": predicted.tolist(),
        "max_pred_share": float(predicted.max() / predicted.sum()),
    }
