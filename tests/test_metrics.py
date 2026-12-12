"""Metrics (doc 12 §7 "Metrics" row) and C9: the validation loss is plain NLL, whatever the
training loss."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from aumambafer.engine.losses import focal_loss
from aumambafer.engine.metrics import classification_metrics, expected_calibration_error

skm = pytest.importorskip("sklearn.metrics")


@pytest.mark.parametrize("seed", range(5))
def test_metrics_equal_sklearn_on_random_predictions(seed):
    g = torch.Generator().manual_seed(seed)
    C = 7
    labels = torch.randint(0, C, (300,), generator=g)
    logits = torch.randn(300, C, generator=g)
    if seed % 2:
        logits[:, 3] -= 100  # class 3 never predicted
    m = classification_metrics(logits, labels, C)
    y, p = labels.numpy(), logits.argmax(1).numpy()
    assert m["war"] == pytest.approx(skm.accuracy_score(y, p))
    assert m["uar"] == pytest.approx(skm.balanced_accuracy_score(y, p))
    assert m["macro_f1"] == pytest.approx(skm.f1_score(y, p, average="macro", zero_division=0))
    assert m["weighted_f1"] == pytest.approx(
        skm.f1_score(y, p, average="weighted", zero_division=0)
    )
    rec = skm.recall_score(y, p, average=None, labels=range(C), zero_division=0)
    np.testing.assert_allclose(m["per_class_recall"], rec)
    assert m["pred_hist"] == np.bincount(p, minlength=C).tolist()


def test_uar_ignores_classes_absent_from_labels():
    labels = torch.tensor([0, 0, 1, 1])
    logits = F.one_hot(torch.tensor([0, 0, 1, 2]), 3).float()
    m = classification_metrics(logits, labels, 3)
    assert m["uar"] == pytest.approx(0.75)
    assert np.isnan(m["per_class_recall"][2])


def test_c9_validation_loss_is_plain_nll():
    logits, labels = torch.randn(64, 7), torch.randint(0, 7, (64,))
    m = classification_metrics(logits, labels, 7)
    assert m["nll"] == pytest.approx(F.cross_entropy(logits, labels).item())
    train_loss = focal_loss(logits, labels, alpha=torch.rand(7), gamma=1.5).item()
    assert m["nll"] != pytest.approx(train_loss)


def test_ece_zero_when_confidence_equals_accuracy():
    probs = torch.tensor([[0.75, 0.25]] * 4)
    assert expected_calibration_error(probs, torch.tensor([0, 0, 0, 1])) == pytest.approx(0)
    assert expected_calibration_error(probs, torch.tensor([1, 1, 1, 1])) == pytest.approx(0.75)


def test_collapse_share():
    logits = torch.zeros(10, 4)
    logits[:, 2] = 1
    m = classification_metrics(logits, torch.arange(10) % 4, 4)
    assert m["max_pred_share"] == 1.0
