"""C3: the temporal block must be a real selective SSM (Mamba S6), not the thesis-v1 fallback
with fixed B, C and a sigmoid step size."""

import pytest
import torch

from aumambafer.models.s6_mamba import S6, selective_scan


def _scan_inputs(b=2, d=8, n=4, length=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    u = torch.randn(b, d, length, generator=g)
    delta = torch.randn(b, d, length, generator=g)
    A = -torch.rand(d, n, generator=g) - 0.1
    B = torch.randn(b, n, length, generator=g)
    C = torch.randn(b, n, length, generator=g)
    D = torch.randn(d, generator=g)
    delta_bias = torch.randn(d, generator=g)
    return u, delta, A, B, C, D, delta_bias


def test_c3_selection_parameters_vary_over_time_and_input():
    s6 = S6(d_model=16, d_state=4).eval()
    x = torch.randn(2, 6, 16)
    _, _, delta, B, C = s6.selection(x)
    assert B.shape == (2, 4, 6) and C.shape == (2, 4, 6) and delta.shape == (2, 32, 6)
    for name, t in (("B", B), ("C", C), ("delta", delta)):
        assert not torch.allclose(t[..., 0], t[..., 1]), f"{name}_t is constant over time"
    _, _, delta2, B2, C2 = s6.selection(torch.randn(2, 6, 16))
    for name, a, b in (("B", B, B2), ("C", C, C2), ("delta", delta, delta2)):
        assert not torch.allclose(a, b), f"{name}_t does not depend on the input"


def test_c3_matches_mamba_ssm_reference_scan():
    ref = pytest.importorskip("mamba_ssm.ops.selective_scan_interface").selective_scan_ref
    u, delta, A, B, C, D, db = _scan_inputs()
    ours = selective_scan(u, delta, A, B, C, D, delta_bias=db, delta_softplus=True)
    theirs = ref(u, delta, A, B, C, D, delta_bias=db, delta_softplus=True)
    torch.testing.assert_close(ours, theirs, atol=1e-5, rtol=1e-5)


@pytest.mark.gpu
def test_c3_matches_mamba_ssm_cuda_kernel():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    iface = pytest.importorskip("mamba_ssm.ops.selective_scan_interface")
    args = [t.cuda() for t in _scan_inputs(b=4, d=64, n=16, length=16)]
    u, delta, A, B, C, D, db = args
    ours = selective_scan(u, delta, A, B, C, D, delta_bias=db, delta_softplus=True)
    kernel = iface.selective_scan_fn(u, delta, A, B, C, D, delta_bias=db, delta_softplus=True)
    torch.testing.assert_close(ours, kernel, atol=1e-4, rtol=1e-4)


def test_s6_is_causal():
    s6 = S6(d_model=16, d_state=4).eval()
    x = torch.randn(1, 8, 16)
    x2 = x.clone()
    x2[:, 5:] += torch.randn(1, 3, 16)
    with torch.no_grad():
        y, y2 = s6(x), s6(x2)
    torch.testing.assert_close(y[:, :5], y2[:, :5])
    assert not torch.allclose(y[:, 5:], y2[:, 5:])


def test_s6_thesis_init_and_shapes():
    s6 = S6(d_model=16, d_state=4, d_conv=4, expand=2)
    assert torch.equal(-torch.exp(s6.A_log), -torch.ones(32, 4))  # thesis ¶238: A = -1
    assert not hasattr(s6, "D")  # Eq. 3.16: y_t = C_t h_t, no skip term (D15)
    assert s6.conv1d.groups == 32 and s6.conv1d.kernel_size == (4,)
    assert s6(torch.randn(3, 5, 16)).shape == (3, 5, 16)
    assert s6.scan_path == "torch"


def test_scan_runs_in_fp32():
    u, delta, A, B, C, D, db = _scan_inputs()
    out = selective_scan(u.bfloat16(), delta.bfloat16(), A, B.bfloat16(), C.bfloat16(), D)
    assert out.dtype == torch.float32


@pytest.mark.gpu
def test_s6_cuda_dispatch_matches_torch_path():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    pytest.importorskip("mamba_ssm.ops.selective_scan_interface")
    s6 = S6(d_model=64, d_state=16, scan="cuda").cuda().eval()
    x = torch.randn(4, 16, 64, device="cuda")
    with torch.no_grad():
        y_kernel = s6(x)
        assert s6.scan_path == "cuda"
        s6.scan = "torch"
        y_torch = s6(x)
        assert s6.scan_path == "torch"
    torch.testing.assert_close(y_kernel, y_torch, atol=1e-4, rtol=1e-4)


@pytest.mark.gpu
def test_c3_scan_and_gradients_match_the_kernel_at_model_size():
    """Pilot shapes: B=8 clips, d_inner=1024, d_state=16, T=16; forward and backward <= 1e-4."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    iface = pytest.importorskip("mamba_ssm.ops.selective_scan_interface")
    inputs = [t.cuda() for t in _scan_inputs(b=8, d=1024, n=16, length=16, seed=1)]
    grads, outs = [], []
    for fn in (selective_scan, iface.selective_scan_fn):
        leaves = [t.clone().requires_grad_(True) for t in inputs]
        u, delta, A, B, C, D, db = leaves
        y = fn(u, delta, A, B, C, D, delta_bias=db, delta_softplus=True)
        y.backward(torch.ones_like(y) / y.numel() ** 0.5)
        outs.append(y.detach())
        grads.append([t.grad for t in leaves])
    torch.testing.assert_close(outs[0], outs[1], atol=1e-4, rtol=1e-4)
    for name, g_ours, g_kernel in zip(
        ["u", "delta", "A", "B", "C", "D", "bias"], *grads, strict=True
    ):
        torch.testing.assert_close(g_ours, g_kernel, atol=1e-4, rtol=1e-4, msg=name)
