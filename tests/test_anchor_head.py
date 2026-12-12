"""AU prior and anchor head (thesis §3.6-3.9). Regression tests for C1 (EMA nudge no-op) and
C2 (frozen residual), plus the thesis-text structure (D2)."""

import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from aumambafer.models.anchor_head import AnchorHead, phase_bounds
from aumambafer.models.au_prior import AU_NAMES, au_matrix, jaccard

DFEW = ["happy", "sad", "neutral", "angry", "surprise", "disgust", "fear"]

# Thesis Table 3-3, transcribed row by row (AU x emotion, columns in DFEW order).
TABLE_3_3 = {
    "AU1": [0, 1, 0, 0, 1, 0, 1],
    "AU2": [0, 0, 0, 0, 1, 0, 1],
    "AU4": [0, 1, 0, 1, 0, 1, 1],
    "AU5": [0, 0, 0, 0, 1, 0, 1],
    "AU6": [1, 0, 0, 0, 0, 0, 0],
    "AU7": [0, 0, 0, 1, 0, 0, 0],
    "AU9": [0, 0, 0, 0, 0, 1, 0],
    "AU10": [0, 0, 0, 0, 0, 1, 0],
    "AU12": [1, 0, 0, 0, 0, 0, 0],
    "AU15": [0, 1, 0, 0, 0, 0, 0],
    "AU17": [0, 1, 0, 1, 0, 1, 0],
    "AU20": [0, 0, 0, 0, 0, 0, 1],
    "AU23": [0, 0, 0, 1, 0, 0, 0],
    "AU24": [0, 0, 0, 1, 0, 0, 0],
    "AU25": [0, 0, 0, 0, 0, 0, 1],
    "AU26": [0, 0, 0, 0, 1, 0, 1],
    "AU27": [0, 0, 0, 0, 1, 0, 0],
}


def _head(K=3, d=16, prior=True):
    au = au_matrix(DFEW) if prior else None
    return AnchorHead(d_model=d, num_classes=7, num_prototypes=K, au_matrix=au)


def _batch(B=4, T=6, d=16):
    return torch.randn(B, T, d), torch.tensor([0, 0, 3, 5])[:B]


# ---------------------------------------------------------------- AU prior


def test_au_matrix_equals_thesis_table_3_3():
    expected = torch.tensor([TABLE_3_3[a] for a in AU_NAMES], dtype=torch.float32).T
    assert torch.equal(au_matrix(DFEW), expected)


def test_au_matrix_rejects_unknown_class():
    with pytest.raises(KeyError, match="contempt"):
        au_matrix(["happy", "contempt"])


def test_jaccard_eq_3_27():
    J = jaccard(au_matrix(DFEW))
    assert J[0, 5] == 0  # Happy and Disgust share no AU (¶277)
    # Surprise {1,2,5,26,27} vs Fear {1,2,4,5,20,25,26}: |∩| = 4, |∪| = 8
    assert J[4, 6].item() == pytest.approx(0.5)
    assert torch.allclose(J, J.T)
    assert J[2, 2] == 0  # Neutral has no AU; eps keeps it finite


# ---------------------------------------------------------------- C1 / C2


def test_c1_thesis_v1_masked_add_is_a_noop():
    """Documents the bug: boolean indexing returns a copy, so add_ never reaches R."""
    R = torch.zeros(3, 2)
    R.data[torch.tensor([True, False, True])].add_(1.0)
    assert torch.equal(R, torch.zeros(3, 2))


def test_c1_ema_nudge_moves_residual_of_present_classes_only():
    head = _head().train()
    before = head.residual.detach().clone()
    seq, labels = _batch()
    head(seq, labels)
    changed = (head.residual.detach() - before).abs().amax(dim=(1, 2)) > 0
    assert changed.tolist() == [c in {0, 3, 5} for c in range(7)]
    assert head.last_nudge_norm > 0


def test_c1_no_nudge_in_eval_or_without_labels():
    head = _head()
    seq, labels = _batch()
    before = head.residual.detach().clone()
    head.eval()(seq, labels)
    head.train()(seq)
    assert torch.equal(head.residual.detach(), before)
    assert torch.count_nonzero(head.ema_anchors) == 0


def test_c2_residual_is_trainable_and_receives_gradient():
    head = _head().train()
    assert head.residual.requires_grad
    seq, labels = _batch()
    F.cross_entropy(head(seq, labels).logits, labels).backward()
    assert head.residual.grad is not None and head.residual.grad.abs().sum() > 0


# ---------------------------------------------------------------- phase EMA (§3.8)


def test_phase_bounds_eq_3_28():
    assert phase_bounds(16, 3) == [0, 5, 11, 16]  # ¶282
    assert phase_bounds(16, 1) == [0, 16]
    with pytest.raises(ValueError):
        phase_bounds(2, 3)


def test_ema_buffer_update_eq_3_29_3_30():
    head = _head().train()
    seq, labels = _batch(T=6)
    head(seq, labels)
    b = phase_bounds(6, 3)
    for c in (0, 3, 5):
        for k in range(3):
            mu = seq[labels == c, b[k] : b[k + 1]].mean(dim=(0, 1))
            torch.testing.assert_close(head.ema_anchors[c, k], 0.05 * F.normalize(mu, dim=0))
    assert torch.count_nonzero(head.ema_anchors[[1, 2, 4, 6]]) == 0


def test_nudge_eq_3_31_as_printed():
    """R[c] += 0.10 (Ê[c] ||P_unnorm[c]|| - P_unnorm[c]) with Ê used as stored (D12)."""
    head = _head()
    _, unnorm, _ = head.prototypes()
    unnorm = unnorm.detach()
    head.ema_anchors.copy_(0.3 * F.normalize(torch.randn_like(unnorm), dim=-1))  # |Ê| = 0.3
    before = head.residual.detach().clone()
    present = torch.tensor([0, 3])
    head._nudge(present, unnorm)
    p = unnorm[present]
    expected = before.clone()
    expected[present] += 0.10 * (head.ema_anchors[present] * p.norm(dim=-1, keepdim=True) - p)
    torch.testing.assert_close(head.residual.detach(), expected)


@pytest.mark.parametrize("target", ["printed", "normalized", "norm_preserving"])
def test_repeated_nudge_shrinks_prototypes_only_as_printed(target):
    """S3b smoke finding: with |Ê| < 1 the printed Eq. 3.31 contracts |P_unnorm| by about
    δ(1 - |Ê|) per batch toward 0 (no fixed point above 0); with a fixed Ê, normalize(Ê) aligns
    P and then keeps the magnitude; norm_preserving keeps it exactly at every step."""
    head = _head()
    head.nudge_target = target
    head.ema_anchors.copy_(0.3 * F.normalize(torch.randn_like(head.ema_anchors), dim=-1))
    present = torch.arange(head.residual.shape[0])
    start = head.prototypes()[1].norm(dim=-1).mean().item()
    for _ in range(100):
        head._nudge(present, head.prototypes()[1].detach())
    end = head.prototypes()[1].norm(dim=-1).mean().item()
    if target == "printed":
        assert end < 1e-2 * start  # (1 - 0.1 * 0.7)^100 ~ 7e-4
    elif target == "normalized":
        assert end == pytest.approx(start, rel=0.5)
    else:
        assert end == pytest.approx(start, rel=1e-4)
        e = F.normalize(head.ema_anchors, dim=-1)
        assert (head.prototypes()[0] * e).sum(-1).min() > 0.99  # direction pulled onto Ê


# ---------------------------------------------------------------- head structure (D2)


def test_composition_init_eq_3_23_and_softmax_eq_3_24():
    head = _head()
    torch.testing.assert_close(head.au_composition.detach(), au_matrix(DFEW) + 0.1)
    _, _, w = head.prototypes()
    torch.testing.assert_close(w.sum(-1), torch.ones(7))


def test_prototypes_are_unit_norm_eq_3_26():
    P, unnorm, _ = _head(K=3, d=16).prototypes()
    assert P.shape == unnorm.shape == (7, 3, 16)
    torch.testing.assert_close(P.norm(dim=-1), torch.ones(7, 3))


def test_dual_pool_order_lin_gelu_ln_eq_3_36():
    head = _head()
    assert [type(m) for m in head.pool_proj] == [nn.Linear, nn.GELU, nn.LayerNorm]
    assert head.pool_proj[0].in_features == 32 and head.pool_proj[0].out_features == 16
    assert [type(m) for m in head.apex_attn] == [nn.Linear, nn.Tanh, nn.Linear]
    assert head.apex_attn[0].out_features == 4  # d / 4 (¶290)


def test_anchor_logits_eq_3_45_3_46_with_tau_clamp():
    head = _head().eval()
    with torch.no_grad():
        head.log_tau.fill_(math.log(1.0))  # clamps to tau_max = 0.30
    seq, _ = _batch()
    out = head(seq)
    P, _, _ = head.prototypes()
    sim = torch.einsum("bd,ckd->bck", out.z, P) / 0.30
    torch.testing.assert_close(out.logits, sim.logsumexp(-1))
    torch.testing.assert_close(out.z.norm(dim=-1), torch.ones(4))
    torch.testing.assert_close(out.apex_weights.sum(-1), torch.ones(4))


def test_no_au_prior_uses_free_anchors():
    head = _head(prior=False)
    names = {n for n, _ in head.named_parameters()} | {n for n, _ in head.named_buffers()}
    assert "free_anchors" in names
    assert not names & {"au_composition", "au_basis", "au_matrix", "jaccard"}
    seq, labels = _batch()
    out = head.train()(seq, labels)
    assert out.au_weights is None and out.logits.shape == (4, 7)


def test_single_prototype_k1():
    head = _head(K=1).train()
    seq, labels = _batch()
    assert head(seq, labels).prototypes.shape == (7, 1, 16)


def test_au_init_random_keeps_the_au_targets_but_not_the_composition_init():
    """Phase 1 A4: random composition init, AU matrix and Jaccard (loss targets) unchanged."""
    torch.manual_seed(0)
    base = AnchorHead(16, 7, 3, au_matrix(DFEW))
    rnd = AnchorHead(16, 7, 3, au_matrix(DFEW), au_init="random")
    assert torch.equal(rnd.au_matrix, base.au_matrix) and torch.equal(rnd.jaccard, base.jaccard)
    assert torch.allclose(base.au_composition, base.au_matrix + 0.1)
    assert not torch.allclose(rnd.au_composition, rnd.au_matrix + 0.1)
    assert rnd.au_composition.shape == base.au_composition.shape
    assert rnd.au_composition.min() >= 0.1 and rnd.au_composition.max() <= 1.1  # same range


def test_au_init_unknown_value_raises():
    with pytest.raises(ValueError, match="au_init"):
        AnchorHead(16, 7, 3, au_matrix(DFEW), au_init="zeros")
