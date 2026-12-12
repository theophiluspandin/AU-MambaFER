"""Fidelity of the v2 temporal module to the thesis text (§3.4-3.5, Eqs. 3.12-3.22). The reference
code below is written from the equations in /tmp/fer-audit/thesis/spec_method.md, not from the
module, and runs in float64 with explicit loops. CPU only."""

import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from aumambafer.models.s6_mamba import S6
from aumambafer.models.temporal import MambaBlock, TemporalModule

D, DI, N, K = 512, 1024, 16, 4  # thesis dimensions: d_model, d_inner, d_state, d_conv


def ref_s6(m: S6, x: torch.Tensor, zoh_b: bool = False) -> torch.Tensor:
    """Eqs. 3.13-3.16 plus the text: in-projection, causal depthwise conv + SiLU, input-dependent
    B_t, C_t, Delta_t = softplus(.), A_t = exp(Delta A), B_t(bar) = Delta B (or exact ZOH),
    h_t = A_t h_(t-1) + B_t(bar) u_t, y_t = C_t h_t, SiLU gate, out-projection."""
    x = x.double()
    bsz, length, _ = x.shape
    u, z = (x @ m.in_proj.weight.double().T).chunk(2, dim=-1)
    ker, bias = m.conv1d.weight.double()[:, 0, :], m.conv1d.bias.double()
    ut = F.pad(u.transpose(1, 2), (ker.shape[1] - 1, 0))  # left pad only: causal
    conv = (
        torch.stack(
            [
                sum(ker[:, k][None, :] * ut[:, :, t + k] for k in range(ker.shape[1]))
                for t in range(length)
            ],
            dim=1,
        )
        + bias
    )
    u = F.silu(conv)
    dt_low, B, C = (u @ m.x_proj.weight.double().T).split([m.dt_rank, N, N], dim=-1)
    delta = F.softplus(dt_low @ m.dt_proj.weight.double().T + m.dt_proj.bias.double())
    A = -torch.exp(m.A_log.double())
    h = torch.zeros(bsz, u.shape[-1], N, dtype=torch.float64)
    ys = []
    for t in range(length):
        dA = delta[:, t, :, None] * A[None]
        a_bar = torch.exp(dA)
        b_bar = (
            (a_bar - 1.0) / A[None] * B[:, t, None, :]
            if zoh_b
            else delta[:, t, :, None] * B[:, t, None, :]
        )
        h = a_bar * h + b_bar * u[:, t, :, None]
        ys.append((h * C[:, t, None, :]).sum(-1))
    y = torch.stack(ys, dim=1)
    return (y * F.silu(z)) @ m.out_proj.weight.double().T


@pytest.fixture
def s6():
    torch.manual_seed(0)
    m = S6(d_model=D, d_state=N, d_conv=K, expand=2).eval()
    with torch.no_grad():  # move away from the symmetric init so every term matters
        m.A_log.add_(0.3 * torch.randn_like(m.A_log))
        m.x_proj.weight.mul_(4.0)
    return m


def test_s6_equals_an_independent_float64_reference_of_eqs_3_13_to_3_16(s6):
    x = torch.randn(2, 16, D)
    with torch.no_grad():
        ours = s6(x).double()
    ref = ref_s6(s6, x)
    err = (ours - ref).abs().max().item()
    assert err < 1e-4, err  # float32 module against float64 reference


def test_b_discretisation_is_delta_times_b_as_in_eq_3_14_not_the_exact_zoh(s6):
    """The thesis equation writes B(bar) = Delta B but calls the pair 'ZOH'. v2 follows the
    equation; the exact ZOH input matrix differs measurably, so the claim must say so."""
    x = torch.randn(2, 16, D)
    with torch.no_grad():
        ours = s6(x).double()
    euler, exact = ref_s6(s6, x), ref_s6(s6, x, zoh_b=True)
    assert (ours - euler).abs().max() < 1e-4
    rel = ((ours - exact).norm() / exact.norm()).item()
    assert rel > 1e-3, rel  # a real difference, not rounding


def test_mamba_block_is_prenorm_residual_dropout_eq_3_12():
    torch.manual_seed(1)
    blk = MambaBlock(D, dropout=0.5, scan="torch").eval()
    x = torch.randn(2, 8, D)
    with torch.no_grad():
        assert torch.allclose(blk(x), x + blk.mixer(blk.norm(x)), atol=1e-6)
    blk.train()
    torch.manual_seed(2)
    a = blk(x)
    assert not torch.allclose(a, x + blk.mixer(blk.norm(x)))  # dropout acts on the branch only
    assert isinstance(blk.norm, nn.LayerNorm) and blk.norm.normalized_shape == (D,)


def test_selection_is_input_dependent_and_delta_positive(s6):
    x1, x2 = torch.randn(1, 16, D), torch.randn(1, 16, D)
    with torch.no_grad():
        _, _, d1, B1, C1 = s6.selection(x1)
        _, _, d2, B2, C2 = s6.selection(x2)
    assert not torch.allclose(B1, B2) and not torch.allclose(C1, C2) and not torch.allclose(d1, d2)
    assert B1.std(dim=-1).min() > 0  # varies over time, not constant
    assert F.softplus(d1 + s6.dt_proj.bias[:, None]).min() > 0  # Eq. 3.13 softplus


def test_default_init_of_a_is_minus_one_and_shapes_follow_the_thesis():
    m = S6(d_model=D)
    assert torch.all(-torch.exp(m.A_log) == -1.0) and m.A_log.shape == (DI, N)
    assert m.in_proj.weight.shape == (2 * DI, D) and m.out_proj.weight.shape == (D, DI)
    assert m.conv1d.kernel_size == (K,) and m.conv1d.groups == DI


def _spec_params_block(dt_rank: int) -> int:
    """Parameters of one block from the thesis dimensions (dt_rank is not in the thesis: the
    Mamba default ceil(d/16) is assumed)."""
    ln = 2 * D
    inp = D * 2 * DI
    conv = DI * K + DI
    xproj = DI * (dt_rank + 2 * N)
    dtproj = dt_rank * DI + DI
    a = DI * N
    out = DI * D
    return ln + inp + conv + xproj + dtproj + a + out


def _spec_params_transformer_layer() -> int:
    attn = 3 * D * D + 3 * D + D * D + D
    ffn = D * 4 * D + 4 * D + 4 * D * D + D
    return attn + ffn + 2 * (2 * D)


def test_parameter_counts_follow_the_specification():
    sym = TemporalModule(D, "symmetric", 0.5)
    asym = TemporalModule(D, "asymmetric", 0.5)
    blocks = 3 * _spec_params_block(math.ceil(D / 16))
    n = lambda mod: sum(p.numel() for p in mod.parameters())  # noqa: E731
    assert n(sym.blocks) == blocks
    assert n(sym) == blocks + 2 * D  # final LN, Eq. 3.17
    extra = (
        2 * D  # LN on the anchor input, Eq. 3.19
        + 2 * _spec_params_transformer_layer()
        + 2 * D  # final LN of the encoder (not in Eq. 3.19, see spec_method.md section 7.6)
        + (2 * D * D + D)
        + 2 * D  # gate Linear(1024, 512) and its LN, Eq. 3.20
        + 2 * D  # output LN, Eq. 3.22
    )
    assert n(asym) == n(sym) + extra


def test_asymmetric_forward_is_eqs_3_18_to_3_22():
    torch.manual_seed(3)
    t = TemporalModule(D, "asymmetric", 0.0, mamba_layers=1).eval()
    x = torch.randn(2, 8, D)
    with torch.no_grad():
        out = t(x)
        visual = F.layer_norm(t.blocks(x), (D,), t.visual_norm.weight, t.visual_norm.bias)  # 3.18
        anchor = t.anchor_encoder(
            F.layer_norm(x, (D,), t.anchor_in_norm.weight, t.anchor_in_norm.bias)
        )
        lin, ln, _ = t.gate  # Linear, LayerNorm, Sigmoid
        logit = torch.cat([visual, anchor], dim=-1) @ lin.weight.T + lin.bias  # W_g [v || a] + b_g
        gate = torch.sigmoid(F.layer_norm(logit, (D,), ln.weight, ln.bias))  # 3.20
        fused = gate * visual + (1 - gate) * anchor  # 3.21
        f_out = F.layer_norm(fused, (D,), t.out_norm.weight, t.out_norm.bias)  # 3.22
    torch.testing.assert_close(out.gate, gate, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out.linear_seq, f_out, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out.anchor_seq, anchor, atol=1e-5, rtol=1e-5)  # raw F_anchor routing
    assert out.gate.shape == (2, 8, D) and lin.weight.shape == (D, 2 * D)


def test_symmetric_and_asymmetric_modes_change_the_graph():
    torch.manual_seed(4)
    x = torch.randn(2, 8, D)
    sym = TemporalModule(D, "symmetric", 0.0, mamba_layers=1).eval()
    asym = TemporalModule(D, "asymmetric", 0.0, mamba_layers=1).eval()
    o_s, o_a = sym(x), asym(x)
    assert o_s.gate is None and o_a.gate is not None
    assert o_s.linear_seq is o_s.anchor_seq  # Eq. 3.17 feeds both heads
    assert not torch.allclose(o_a.linear_seq, o_a.anchor_seq)
    assert not hasattr(sym, "anchor_encoder") and hasattr(asym, "anchor_encoder")
    asym.train()
    asym(x).anchor_seq.sum().backward()  # the anchor head's input reaches the Transformer
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in asym.anchor_encoder.parameters()
    )
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in asym.blocks.parameters())


def test_direction_mamba_stream_is_causal_transformer_stream_is_not():
    torch.manual_seed(5)
    t = TemporalModule(D, "asymmetric", 0.0, mamba_layers=2).eval()
    x = torch.randn(1, 12, D)
    x2 = x.clone()
    x2[:, -1] = torch.randn(
        1, D
    )  # change only the last frame (a constant shift would vanish in LN)
    with torch.no_grad():
        v1, v2 = t.blocks(x), t.blocks(x2)
        a1 = t.anchor_encoder(t.anchor_in_norm(x))
        a2 = t.anchor_encoder(t.anchor_in_norm(x2))
    assert torch.allclose(v1[:, :-1], v2[:, :-1], atol=1e-6)  # earlier frames untouched
    assert not torch.allclose(a1[:, :-1], a2[:, :-1], atol=1e-6)  # bidirectional attention


def test_three_blocks_and_transformer_dimensions_by_default():
    t = TemporalModule(D, "asymmetric", 0.5)
    assert len(t.blocks) == 3
    layer = t.anchor_encoder.layers[0]
    assert len(t.anchor_encoder.layers) == 2 and layer.self_attn.num_heads == 8
    assert layer.linear1.out_features == 4 * D and layer.norm_first is True
    assert layer.dropout.p == 0.5
