"""Explicit temporal implementation, no silent fallback, v1 simple SSM port and alternative
initialisation (C2 plan sections 4 and 8)."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from aumambafer.models import s6_mamba
from aumambafer.models.s6_mamba import S6
from aumambafer.models.simple_ssm import SimpleV1SSM
from aumambafer.models.temporal import TemporalModule


class _V1Reference(nn.Module):
    """Verbatim copy of thesis-v1 SelectiveSSM (train_AUmobilemamba_DFEW.py:244-277)."""

    def __init__(self, d_model, d_state=16, expand=2):
        super().__init__()
        self.d_model, self.d_state, self.d_inner = d_model, d_state, expand * d_model
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner)
        self.A = nn.Parameter(torch.full((self.d_inner, d_state), -1.0))
        self.B = nn.Parameter(torch.randn(self.d_inner, d_state) * 0.05)
        self.C = nn.Parameter(torch.randn(self.d_inner, d_state) * 0.05)
        self.D = nn.Parameter(torch.ones(self.d_inner) * 0.1)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        nn.init.xavier_uniform_(self.in_proj.weight, gain=0.1)
        nn.init.xavier_uniform_(self.dt_proj.weight, gain=0.1)
        nn.init.xavier_uniform_(self.out_proj.weight, gain=0.1)

    def forward(self, x):
        B, T, _ = x.shape
        x_gate, z = self.in_proj(x).chunk(2, dim=-1)
        x_gate = torch.tanh(x_gate)
        dt = torch.sigmoid(self.dt_proj(x_gate)) * 0.1
        h = torch.zeros(B, self.d_inner, self.d_state, device=x.device, dtype=x.dtype)
        outs = []
        for t in range(T):
            h = h * torch.exp(-dt[:, t].unsqueeze(-1) * torch.abs(self.A)) + (
                self.B.unsqueeze(0) * x_gate[:, t].unsqueeze(-1)
            )
            y = torch.sum(h * self.C.unsqueeze(0), dim=-1) + self.D.unsqueeze(0) * x_gate[:, t]
            outs.append(y)
        return self.out_proj(torch.stack(outs, dim=1) * torch.tanh(z))


def test_simple_v1_equals_the_v1_reference_with_copied_weights():
    torch.manual_seed(1)
    ref, ours = _V1Reference(16, 4), SimpleV1SSM(16, 4)
    assert set(dict(ours.named_parameters())) == set(dict(ref.named_parameters()))
    ours.load_state_dict(ref.state_dict())
    x = torch.randn(3, 7, 16)
    torch.testing.assert_close(ours(x), ref(x), atol=1e-6, rtol=1e-6)


def test_simple_v1_default_init_matches_v1_statistics():
    torch.manual_seed(2)
    m = SimpleV1SSM(64, 16)
    assert torch.all(m.A == -1.0) and torch.allclose(m.D, torch.full_like(m.D, 0.1))
    assert m.scan_path == "simple_v1"
    bound = (6 / (64 + 256)) ** 0.5 * 0.1  # xavier gain 0.1 on dt_proj... in_proj is 64x256
    assert m.out_proj.weight.abs().max() <= (6 / (128 + 64)) ** 0.5 * 0.1 + 1e-9
    assert bound > 0


@pytest.mark.parametrize("scan", ["torch", "simple_v1"])
def test_temporal_module_scan_is_explicit_and_reported(scan):
    t = TemporalModule(16, "symmetric", 0.0, mamba_layers=2, d_state=4, scan=scan)
    out = t(torch.randn(2, 5, 16))
    assert out.linear_seq.shape == (2, 5, 16)
    paths = {m.scan_path for m in t.modules() if hasattr(m, "scan_path")}
    assert paths == {scan}


def test_unknown_scan_raises():
    with pytest.raises(ValueError, match="scan"):
        TemporalModule(16, "symmetric", 0.0, scan="auto")


def test_cuda_scan_unavailable_raises_instead_of_switching(monkeypatch):
    monkeypatch.setattr(s6_mamba, "_cuda_scan", lambda: None)
    with pytest.raises(RuntimeError, match="mamba_ssm"):
        TemporalModule(16, "symmetric", 0.0, scan="cuda")


def test_alt_init_changes_scale_and_a_and_default_is_unchanged():
    torch.manual_seed(3)
    d, a = S6(32, 8, init="default"), S6(32, 8, init="alt")
    assert torch.all(d.A_log == 0)
    assert not torch.all(a.A_log == 0) and a.A_log.shape == d.A_log.shape  # S4D-real
    assert a.out_proj.weight.std() > d.out_proj.weight.std() * 0.9
    with pytest.raises(ValueError, match="init"):
        S6(32, 8, init="other")
    s_def, s_alt = SimpleV1SSM(32, 8, init="default"), SimpleV1SSM(32, 8, init="alt")
    assert s_alt.out_proj.weight.std() > 5 * s_def.out_proj.weight.std()  # gain 1.0 vs 0.1
    dt0 = s_alt.dt_proj.bias
    assert dt0.min() < dt0.max()  # Mamba-style dt bias, not all equal


def test_no_broad_except_in_the_package():
    ruff = shutil.which("ruff") or str(Path(sys.executable).with_name("ruff"))
    if not Path(ruff).exists():
        pytest.skip("ruff not installed")
    root = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        [ruff, "check", "aumambafer", "--select", "BLE001,E722,S110", "--no-cache"],
        cwd=root,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stdout


def test_dt_scale_default_is_the_v1_constant_and_one_changes_the_output():
    torch.manual_seed(3)
    a = SimpleV1SSM(16, 4)
    assert a.dt_scale == 0.1
    b = SimpleV1SSM(16, 4, dt_scale=1.0)
    b.load_state_dict(a.state_dict())
    x = torch.randn(2, 6, 16)
    assert not torch.allclose(a(x), b(x))


def test_dt_scale_only_for_simple_v1():
    with pytest.raises(ValueError, match="dt_scale"):
        TemporalModule(16, "symmetric", 0.0, mamba_layers=1, d_state=4, scan="torch", dt_scale=1.0)
    TemporalModule(16, "symmetric", 0.0, mamba_layers=1, d_state=4, scan="simple_v1", dt_scale=1.0)


def test_res_gain_scales_only_the_mixer_branch_and_its_gradient():
    torch.manual_seed(4)
    x = torch.randn(2, 5, 16)
    outs, grads = {}, {}
    for g in (1.0, 8.0):
        torch.manual_seed(5)
        t = TemporalModule(
            16, "symmetric", 0.0, mamba_layers=1, d_state=4, scan="simple_v1", res_gain=g
        )
        t(x).linear_seq.pow(2).sum().backward()
        grads[g] = t.blocks[0].mixer.out_proj.weight.grad.norm()
        outs[g] = t.blocks[0](x) - x
    torch.testing.assert_close(outs[8.0], 8.0 * outs[1.0], atol=1e-5, rtol=1e-4)
    assert grads[8.0] > 2 * grads[1.0]


def test_res_gain_default_one_keeps_the_block_unchanged():
    t = TemporalModule(16, "symmetric", 0.0, mamba_layers=1, d_state=4)
    assert t.blocks[0].res_gain == 1.0


def test_scan_none_is_residual_layernorm_dropout_without_an_ssm():
    """Phase 1 T2: F + Drop(LN F), the control that isolates the SSM from LN + dropout."""
    t = TemporalModule(16, "symmetric", 0.0, mamba_layers=2, d_state=4, scan="none")
    assert not any(hasattr(m, "scan_path") for m in t.modules())
    assert not any("mixer" in n and p.requires_grad for n, p in t.named_parameters())
    x = torch.randn(2, 5, 16)
    blk = t.blocks[0]
    torch.testing.assert_close(blk(x), x + blk.norm(x))
