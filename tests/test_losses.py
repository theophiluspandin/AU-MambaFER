"""Loss terms (thesis §3.10, Eqs. 3.37-3.44), D5/D5b geometry scaling, R1 and C11/D8 imbalance."""

import math

import pytest
import torch
import torch.nn.functional as F

from aumambafer.engine.losses import (
    align_loss,
    apex_entropy,
    au_prior_kl,
    build_loss,
    class_balanced_weights,
    diversity_loss,
    focal_loss,
    geo_weight,
    geometry_loss,
    plan_imbalance,
    smoothness_loss,
)
from aumambafer.models import build_model
from aumambafer.models.au_prior import au_matrix, jaccard

DFEW = ["happy", "sad", "neutral", "angry", "surprise", "disgust", "fear"]


def _unit_protos(C, K, d=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    raw = torch.randn(C, K, d, generator=g, requires_grad=True)
    return raw, F.normalize(raw, dim=-1)


def _old_mean_geometry_loss(protos, target):
    """thesis-v1 `_compute_losses` (grep of train_AUmobilemamba_DFEW.py:515-520)."""
    C, K = protos.shape[:2]
    off_diag = 1.0 - torch.eye(C)
    loss = 0.0
    for k in range(K):
        sim_k = protos[:, k, :] @ protos[:, k, :].t()
        loss = loss + F.mse_loss(sim_k * off_diag, target * off_diag)
    return loss / K


# ---------------------------------------------------------------- D5 / D5b


@pytest.mark.parametrize("C", [6, 7, 8, 11])
@pytest.mark.parametrize("K", [1, 3])
def test_d5b_frobenius_with_inv_c2_has_the_old_mean_loss_gradients(C, K):
    if C == 7:
        J = jaccard(au_matrix(DFEW))
    else:
        g = torch.Generator().manual_seed(C)
        au = (torch.rand(C, 17, generator=g) < 0.3).float()
        au[0] = 0  # a Neutral-like class with no AU
        J = jaccard(au)
    raw_new, P_new = _unit_protos(C, K)
    raw_old, P_old = _unit_protos(C, K)
    new = geo_weight(0.5, C, "inv_num_classes_sq") * geometry_loss(P_new, J)
    old = 0.5 * _old_mean_geometry_loss(P_old, J)
    new.backward()
    old.backward()
    torch.testing.assert_close(new, old)
    torch.testing.assert_close(raw_new.grad, raw_old.grad)


def test_d5b_geo_weight_values():
    for C, w in [(6, 0.01389), (7, 0.01020), (8, 0.00781), (11, 0.00413)]:
        assert geo_weight(0.5, C, "inv_num_classes_sq") == pytest.approx(w, abs=5e-6)
    assert geo_weight(0.5, 7, "none") == 0.5
    with pytest.raises(ValueError):
        geo_weight(0.5, 7, "mean")


def test_geometry_loss_is_frobenius_sum_eq_3_41():
    P = F.normalize(torch.randn(4, 2, 8), dim=-1)
    J = torch.rand(4, 4)
    expected = (
        sum((((P[:, k] @ P[:, k].T - J) * (1 - torch.eye(4))) ** 2).sum() for k in range(2)) / 2
    )
    torch.testing.assert_close(geometry_loss(P, J), expected)
    J2 = J.clone()
    J2.fill_diagonal_(5.0)
    torch.testing.assert_close(geometry_loss(P, J2), expected)  # diagonal never enters


# ---------------------------------------------------------------- other auxiliary terms


def test_au_prior_kl_eq_3_42_direction_and_neutral_exclusion():
    """Eq. 3.42 as printed, sum_a w log(w / pi), is +inf whenever pi has a zero (always: w is a
    softmax). The finite direction KL(pi || w) is used, as in the thesis-v1 code."""
    au = au_matrix(DFEW)
    w = torch.softmax(au + 0.1 + 0.3 * torch.randn(7, 17), dim=-1)
    rows = au.sum(-1) > 0
    pi = au[rows] / au[rows].sum(-1, keepdim=True)
    expected = (torch.xlogy(pi, pi) - pi * w[rows].log()).sum(-1).mean()
    loss = au_prior_kl(w, au)
    assert torch.isfinite(loss)
    torch.testing.assert_close(loss, expected)
    old = F.kl_div(
        (w[rows] + 1e-8).log(), F.normalize(au[rows] + 1e-8, p=1, dim=-1), reduction="batchmean"
    )
    torch.testing.assert_close(loss, old, atol=1e-5, rtol=1e-5)


def test_apex_entropy_eq_3_43():
    uniform = torch.full((3, 16), 1 / 16)
    assert apex_entropy(uniform).item() == pytest.approx(math.log(16), rel=1e-5)
    assert apex_entropy(F.one_hot(torch.tensor([2, 5]), 16).float()).item() == pytest.approx(
        0, abs=1e-6
    )


def test_diversity_loss_eq_3_44():
    e = torch.eye(4)
    same = e[0].expand(3, 2, 4)
    assert diversity_loss(same).item() == pytest.approx(1.0)
    ortho = torch.stack([e[:2], e[2:]])
    assert diversity_loss(ortho).item() == 0
    assert diversity_loss(torch.stack([e[0], -e[0]]).unsqueeze(0)).item() == 0  # ReLU
    assert diversity_loss(same[:, :1]).item() == 0  # K = 1


def test_align_loss_eq_3_39_uses_best_phase_prototype():
    e = torch.eye(4)
    P = torch.stack([torch.stack([e[0], e[1]]), torch.stack([e[2], e[3]])])  # C=2, K=2
    z = torch.stack([e[1], e[2]])
    assert align_loss(z, P, torch.tensor([0, 1])).item() == pytest.approx(0)
    assert align_loss(z, P, torch.tensor([1, 0])).item() == pytest.approx(1.0)


def test_smoothness_loss_eq_3_40():
    x = torch.randn(2, 1, 8)
    assert smoothness_loss(x.expand(2, 5, 8)).item() == pytest.approx(0, abs=1e-6)
    alternating = torch.cat([x, -x, x], dim=1)
    assert smoothness_loss(alternating).item() == pytest.approx(2.0)


def test_focal_loss_eq_3_38():
    logits, y = torch.randn(6, 5), torch.tensor([0, 1, 2, 3, 4, 0])
    torch.testing.assert_close(focal_loss(logits, y), F.cross_entropy(logits, y))
    alpha = torch.rand(5)
    p_t = logits.softmax(-1).gather(1, y[:, None]).squeeze(1)
    expected = (-alpha[y] * (1 - p_t) ** 1.5 * p_t.log()).mean()
    torch.testing.assert_close(focal_loss(logits, y, alpha=alpha, gamma=1.5), expected)


def test_d17_label_smoothing():
    logits, y = torch.randn(6, 5), torch.tensor([0, 1, 2, 3, 4, 0])
    torch.testing.assert_close(
        focal_loss(logits, y, label_smoothing=0.1), F.cross_entropy(logits, y, label_smoothing=0.1)
    )
    alpha = torch.rand(5)
    logp = logits.log_softmax(-1)
    smoothed = -(0.9 * logp.gather(1, y[:, None]).squeeze(1) + 0.1 * logp.mean(-1))
    p_t = logp.exp().gather(1, y[:, None]).squeeze(1)
    expected = (alpha[y] * (1 - p_t) ** 1.5 * smoothed).mean()
    torch.testing.assert_close(focal_loss(logits, y, alpha, 1.5, label_smoothing=0.1), expected)


def test_d17_build_loss_reads_label_smoothing(make_cfg):
    cfg = make_cfg(dataset="enterface05")
    assert build_loss(cfg, [100] * 6).label_smoothing == 0.0  # base.yaml: thesis text, none
    cfg["loss"]["label_smoothing"] = 0.1
    assert build_loss(cfg, [100] * 6).label_smoothing == 0.1


# ---------------------------------------------------------------- R1, C11 / D8


def test_r1_class_weights_ignore_empty_classes():
    w = class_balanced_weights(torch.tensor([50, 0, 400, 30]), beta=0.9999)
    assert torch.isfinite(w).all() and w[1] == 0
    torch.testing.assert_close(w[[0, 2, 3]].mean(), torch.tensor(1.0))
    balanced = class_balanced_weights(torch.full((7,), 300), beta=0.9999)
    assert ((balanced >= 0.5) & (balanced <= 2)).all()


IMB = {
    "policy": "data_driven",
    "minority": [],
    "minority_ratio": 0.6,
    "sampler_boost": 5.0,
    "alpha_boost": 1.5,
    "focal_gamma": 1.5,
    "cb_beta": 0.9999,
}


def test_c11_balanced_data_gets_no_minority_boost():
    """CREMA-D-like counts: thesis-v1 fell back to indices [5, 6] and collapsed (C11)."""
    plan = plan_imbalance(torch.tensor([1271, 1271, 1271, 1271, 1087, 1271]), DFEW[:6], IMB)
    assert plan.minority == () and plan.alpha is None and plan.gamma == 0
    assert torch.equal(plan.sampler_boost, torch.ones(6))


def test_d8_minority_is_data_driven_never_index_based():
    counts = torch.tensor([90, 1000, 1100, 1000, 900, 1000, 500])  # happy and fear are small
    plan = plan_imbalance(counts, DFEW, IMB)
    assert plan.minority == (0, 6)  # < 0.6 x median (1000)
    assert plan.gamma == 1.5
    assert plan.sampler_boost.tolist() == [5, 1, 1, 1, 1, 1, 5]
    base = class_balanced_weights(counts, beta=0.9999)
    torch.testing.assert_close(plan.alpha, base * torch.tensor([1.5, 1, 1, 1, 1, 1, 1.5]))


def test_named_policy_resolves_names_and_rejects_unknown():
    cfg = dict(IMB, policy="named", minority=["disgust", "fear"])
    plan = plan_imbalance(torch.full((7,), 100), DFEW, cfg)
    assert plan.minority == (5, 6)
    with pytest.raises(ValueError, match="contempt"):
        plan_imbalance(torch.full((7,), 100), DFEW, dict(cfg, minority=["contempt"]))
    with pytest.raises(ValueError, match="data_driven"):
        plan_imbalance(torch.full((7,), 100), DFEW, dict(IMB, minority=["fear"]))


def test_empty_training_split_is_rejected():
    with pytest.raises(ValueError, match="empty training split"):
        plan_imbalance(torch.zeros(7, dtype=torch.long), DFEW, IMB)


# ---------------------------------------------------------------- composite loss


def _forward(make_cfg, model_overrides=None):
    cfg = make_cfg(model=model_overrides)
    model = build_model(cfg).train()
    labels = torch.tensor([1, 5])
    return cfg, model(torch.randn(2, 4, 3, 32, 32), labels), labels


def test_total_is_weighted_sum_eq_3_37(make_cfg):
    cfg, out, labels = _forward(make_cfg)
    loss = build_loss(cfg, class_counts=torch.full((7,), 100))
    res = loss(out, labels)
    assert set(res.terms) == {"cls", "align", "temp", "geo", "au", "apex", "div"}
    lam = dict(cfg["loss"]["lambda"], geo=0.5 / 49)  # pilot: D5b
    expected = res.terms["cls"] + sum(lam[k] * v for k, v in res.terms.items() if k != "cls")
    torch.testing.assert_close(res.total, expected)
    assert res.total.dtype == torch.float32


def test_ablation_switches_drop_their_loss_terms(make_cfg):
    counts = torch.full((7,), 100)
    cfg, out, labels = _forward(make_cfg, {"anchor_head": {"au_prior": False}})
    assert set(build_loss(cfg, counts)(out, labels).terms) == {
        "cls",
        "align",
        "temp",
        "apex",
        "div",
    }
    cfg, out, labels = _forward(make_cfg, {"anchor_head": {"enabled": False}})
    assert set(build_loss(cfg, counts)(out, labels).terms) == {"cls", "temp"}
