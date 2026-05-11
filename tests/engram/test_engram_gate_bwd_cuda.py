"""
Test the CUDA implementation of engram_gate backward.

Compares CUDA outputs against PyTorch autograd through the reference forward.
Verifies:
  - grad_hidden_states matches x_ref.grad
  - grad_k matches k_ref.grad
  - grad_v matches v_ref.grad
  - grad_w_partial.sum(0) recomposed to grad_wh / grad_we matches wh_ref.grad / we_ref.grad
"""
import os
import pytest
import torch

os.environ['TILELANG_PRINT_ON_COMPILATION'] = '0'

from tile_kernels.engram.engram_gate_kernel import (
    engram_gate_bwd,
    _engram_gate_bwd_cuda,
    _engram_gate_bwd_tilelang,
    _load_cuda_bwd_module,
)
from tile_kernels.torch.engram import engram_gate_ref
from tile_kernels.testing.numeric import calc_diff


CUDA_AVAILABLE = _load_cuda_bwd_module() is not None


# (num_tokens, hc_mult, hidden_size)
TEST_PARAMS = [
    (1, 4, 512),
    (32, 4, 1024),
    (4001, 4, 2048),
    (4001, 4, 4096),
    (4001, 4, 7168),
    (8001, 4, 2560),
]


# Shapes the TileLang bwd kernel supports (hidden_size divisible by
# threads = 32 * 2 * hc_mult = 256, and large enough for go_blk_d / x_blk_d).
TILELANG_PARAMS = [
    (4001, 4, 2048),
    (4001, 4, 4096),
]


def _make_id(p):
    n, h, d = p
    return f'n{n}_h{h}_d{d}'


def _gen_data(num_tokens, hc_mult, hidden_size, seed=0):
    g = torch.Generator(device='cuda').manual_seed(seed)
    x  = torch.randn(num_tokens, hc_mult, hidden_size, dtype=torch.bfloat16, device='cuda', generator=g)
    k  = torch.randn(num_tokens, hc_mult, hidden_size, dtype=torch.bfloat16, device='cuda', generator=g)
    v  = torch.randn(num_tokens, hidden_size,          dtype=torch.bfloat16, device='cuda', generator=g)
    wh = torch.randn(hc_mult,    hidden_size,          dtype=torch.bfloat16, device='cuda', generator=g)
    we = torch.randn(hc_mult,    hidden_size,          dtype=torch.bfloat16, device='cuda', generator=g)
    go = torch.randn(num_tokens, hc_mult, hidden_size, dtype=torch.bfloat16, device='cuda', generator=g)
    weight_fused = wh.float() * we.float()
    eps = 1e-20
    clamp_value = 1e-6
    return x, k, v, wh, we, weight_fused, go, eps, clamp_value


def _reference_grads(x, k, v, wh, we, go, clamp_value, eps):
    """Run reference fwd+autograd bwd, returning (saved_dot, saved_gate, saved_rstdx,
    saved_rstdk, x.grad, k.grad, v.grad, wh.grad, we.grad)."""
    x_ref  = x.clone().detach().requires_grad_(True)
    k_ref  = k.clone().detach().requires_grad_(True)
    v_ref  = v.clone().detach().requires_grad_(True)
    wh_ref = wh.float().clone().detach().requires_grad_(True)
    we_ref = we.float().clone().detach().requires_grad_(True)
    o_ref, dot_ref, gate_ref, rstdx_ref, rstdk_ref = engram_gate_ref(
        x_ref, k_ref, v_ref, wh_ref, we_ref, clamp_value, eps, save_for_backward=True,
    )
    o_ref.backward(go)
    return (
        dot_ref.detach(), gate_ref.detach(), rstdx_ref.detach(), rstdk_ref.detach(),
        x_ref.grad, k_ref.grad, v_ref.grad, wh_ref.grad, we_ref.grad,
    )


# ---------------------------------------------------------------------------
# Correctness vs PyTorch autograd
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('params', TEST_PARAMS, ids=_make_id)
def test_gate_bwd_cuda_vs_autograd(params):
    """CUDA backward matches PyTorch autograd for all 5 gradients within calc_diff < 1e-8."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    n, h, d = params
    x, k, v, wh, we, wf, go, eps, cv = _gen_data(n, h, d, seed=n + h * 1000 + d)
    dot_r, gate_r, rx_r, rk_r, gx_ref, gk_ref, gv_ref, gwh_ref, gwe_ref = _reference_grads(
        x, k, v, wh, we, go, cv, eps,
    )

    grad_x, grad_k, grad_v, grad_w_partial = _engram_gate_bwd_cuda(
        go, x, k, v, wf, dot_r, gate_r, rx_r, rk_r, cv,
    )

    assert grad_x.dtype == torch.bfloat16
    assert grad_k.dtype == torch.bfloat16
    assert grad_v.dtype == torch.bfloat16
    assert grad_w_partial.dtype == torch.float32
    assert grad_x.shape == (n, h, d)
    assert grad_k.shape == (n, h, d)
    assert grad_v.shape == (n, d)
    assert grad_w_partial.shape[1:] == (h, d)
    assert grad_w_partial.shape[0] > 0

    grad_w_fused = grad_w_partial.sum(0)
    grad_wh_cuda = grad_w_fused * we.float()
    grad_we_cuda = grad_w_fused * wh.float()

    d_x  = calc_diff(grad_x,       gx_ref ).item()
    d_k  = calc_diff(grad_k,       gk_ref ).item()
    d_v  = calc_diff(grad_v,       gv_ref ).item()
    d_wh = calc_diff(grad_wh_cuda, gwh_ref).item()
    d_we = calc_diff(grad_we_cuda, gwe_ref).item()

    assert d_x  < 1e-8, f'grad_x  mismatch: {d_x :.6e}'
    assert d_k  < 1e-8, f'grad_k  mismatch: {d_k :.6e}'
    assert d_v  < 1e-8, f'grad_v  mismatch: {d_v :.6e}'
    assert d_wh < 1e-8, f'grad_wh mismatch: {d_wh:.6e}'
    assert d_we < 1e-8, f'grad_we mismatch: {d_we:.6e}'


@pytest.mark.parametrize('params', TEST_PARAMS, ids=_make_id)
def test_gate_bwd_public_api(params):
    """The public engram_gate_bwd() routes through CUDA and matches autograd."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    n, h, d = params
    x, k, v, wh, we, wf, go, eps, cv = _gen_data(n, h, d, seed=42 + n + d)
    dot_r, gate_r, rx_r, rk_r, gx_ref, gk_ref, gv_ref, gwh_ref, gwe_ref = _reference_grads(
        x, k, v, wh, we, go, cv, eps,
    )

    grad_x, grad_k, grad_v, grad_w_partial = engram_gate_bwd(
        go, x, k, v, wf, dot_r, gate_r, rx_r, rk_r, cv,
    )
    grad_w_fused = grad_w_partial.sum(0)
    assert calc_diff(grad_x,                          gx_ref ).item() < 1e-8
    assert calc_diff(grad_k,                          gk_ref ).item() < 1e-8
    assert calc_diff(grad_v,                          gv_ref ).item() < 1e-8
    assert calc_diff(grad_w_fused * we.float(),       gwh_ref).item() < 1e-8
    assert calc_diff(grad_w_fused * wh.float(),       gwe_ref).item() < 1e-8


# ---------------------------------------------------------------------------
# CUDA vs TileLang (skipped if the TileLang factory is unavailable)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('params', TILELANG_PARAMS, ids=_make_id)
def test_gate_bwd_cuda_vs_tilelang(params):
    """CUDA backward agrees with TileLang backward where TileLang supports the shape.

    The TileLang bwd factory also calls `get_max_smem_per_sm()` which uses
    `prop.shared_memory_per_multiprocessor`, absent on some PyTorch builds.
    We skip on AttributeError rather than fail.
    """
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    n, h, d = params
    x, k, v, wh, we, wf, go, eps, cv = _gen_data(n, h, d, seed=7 + d)
    dot_r, gate_r, rx_r, rk_r, *_ = _reference_grads(x, k, v, wh, we, go, cv, eps)

    grad_x_c, grad_k_c, grad_v_c, grad_w_c = _engram_gate_bwd_cuda(
        go, x, k, v, wf, dot_r, gate_r, rx_r, rk_r, cv,
    )
    try:
        grad_x_t, grad_k_t, grad_v_t, grad_w_t = _engram_gate_bwd_tilelang(
            go, x, k, v, wf, dot_r, gate_r, rx_r, rk_r, cv,
        )
    except AttributeError as e:
        pytest.skip(f'TileLang bwd unavailable on this PyTorch build: {e}')

    assert calc_diff(grad_x_c,            grad_x_t            ).item() < 1e-8
    assert calc_diff(grad_k_c,            grad_k_t            ).item() < 1e-8
    assert calc_diff(grad_v_c,            grad_v_t            ).item() < 1e-8
    assert calc_diff(grad_w_c.sum(0),     grad_w_t.sum(0)     ).item() < 1e-8


# ---------------------------------------------------------------------------
# Strided k support (last-dim stride == 1)
# ---------------------------------------------------------------------------

def test_gate_bwd_cuda_strided_k():
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    n, h, d = 32, 4, 1024
    x, _, v, wh, we, wf, go, eps, cv = _gen_data(n, h, d, seed=11)

    k_big = torch.randn(n, h + 2, d, dtype=torch.bfloat16, device='cuda')
    k_strided = k_big[:, :h, :]
    assert k_strided.stride(-1) == 1
    assert not k_strided.is_contiguous()

    dot_r, gate_r, rx_r, rk_r, gx_ref, gk_ref, gv_ref, gwh_ref, gwe_ref = _reference_grads(
        x, k_strided, v, wh, we, go, cv, eps,
    )

    grad_x, grad_k, grad_v, grad_w_partial = _engram_gate_bwd_cuda(
        go, x, k_strided, v, wf, dot_r, gate_r, rx_r, rk_r, cv,
    )
    grad_w_fused = grad_w_partial.sum(0)
    assert calc_diff(grad_x,                          gx_ref ).item() < 1e-8
    assert calc_diff(grad_k,                          gk_ref ).item() < 1e-8
    assert calc_diff(grad_v,                          gv_ref ).item() < 1e-8
    assert calc_diff(grad_w_fused * we.float(),       gwh_ref).item() < 1e-8
    assert calc_diff(grad_w_fused * wh.float(),       gwe_ref).item() < 1e-8


# ---------------------------------------------------------------------------
# grad_w_partial shape / layout
# ---------------------------------------------------------------------------

def test_gate_bwd_cuda_grad_w_partial_shape():
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    from tile_kernels.config import get_num_sms

    n, h, d = 32, 4, 1024
    x, k, v, wh, we, wf, go, eps, cv = _gen_data(n, h, d, seed=13)
    dot_r, gate_r, rx_r, rk_r, *_ = _reference_grads(x, k, v, wh, we, go, cv, eps)

    _, _, _, grad_w_partial = _engram_gate_bwd_cuda(
        go, x, k, v, wf, dot_r, gate_r, rx_r, rk_r, cv,
    )
    assert grad_w_partial.shape == (get_num_sms(), h, d)
    assert grad_w_partial.dtype == torch.float32
    assert grad_w_partial.device.type == 'cuda'


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def test_gate_bwd_cuda_invalid_device():
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')
    n, h, d = 4, 4, 512
    z_bf16 = lambda *s: torch.zeros(*s, dtype=torch.bfloat16, device='cpu')
    z_fp32 = lambda *s: torch.zeros(*s, dtype=torch.float32, device='cpu')
    with pytest.raises(Exception):
        _engram_gate_bwd_cuda(
            z_bf16(n, h, d), z_bf16(n, h, d), z_bf16(n, h, d), z_bf16(n, d),
            z_fp32(h, d), z_fp32(n, h), z_fp32(n, h), z_fp32(n, h), z_fp32(n, h),
            1e-6,
        )


def test_gate_bwd_cuda_invalid_dtype():
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')
    n, h, d = 4, 4, 512
    bad_x = torch.zeros(n, h, d, dtype=torch.float32, device='cuda')  # should be bf16
    z_bf16 = lambda *s: torch.zeros(*s, dtype=torch.bfloat16, device='cuda')
    z_fp32 = lambda *s: torch.zeros(*s, dtype=torch.float32, device='cuda')
    with pytest.raises(Exception):
        _engram_gate_bwd_cuda(
            z_bf16(n, h, d), bad_x, z_bf16(n, h, d), z_bf16(n, d),
            z_fp32(h, d), z_fp32(n, h), z_fp32(n, h), z_fp32(n, h), z_fp32(n, h),
            1e-6,
        )


def test_gate_bwd_cuda_dot_wrong_dtype():
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')
    n, h, d = 4, 4, 512
    z_bf16 = lambda *s: torch.zeros(*s, dtype=torch.bfloat16, device='cuda')
    z_fp32 = lambda *s: torch.zeros(*s, dtype=torch.float32, device='cuda')
    bad_dot = torch.zeros(n, h, dtype=torch.bfloat16, device='cuda')  # should be fp32
    with pytest.raises(Exception):
        _engram_gate_bwd_cuda(
            z_bf16(n, h, d), z_bf16(n, h, d), z_bf16(n, h, d), z_bf16(n, d),
            z_fp32(h, d), bad_dot, z_fp32(n, h), z_fp32(n, h), z_fp32(n, h),
            1e-6,
        )


def test_gate_bwd_cuda_invalid_shape():
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')
    n, h, d = 4, 4, 512
    z_bf16 = lambda *s: torch.zeros(*s, dtype=torch.bfloat16, device='cuda')
    z_fp32 = lambda *s: torch.zeros(*s, dtype=torch.float32, device='cuda')
    bad_k = torch.zeros(n, h, d + 8, dtype=torch.bfloat16, device='cuda')  # mismatched D
    with pytest.raises(Exception):
        _engram_gate_bwd_cuda(
            z_bf16(n, h, d), z_bf16(n, h, d), bad_k, z_bf16(n, d),
            z_fp32(h, d), z_fp32(n, h), z_fp32(n, h), z_fp32(n, h), z_fp32(n, h),
            1e-6,
        )


# ---------------------------------------------------------------------------
# Module load caching
# ---------------------------------------------------------------------------

def test_cuda_bwd_module_caching():
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')
    m1 = _load_cuda_bwd_module()
    m2 = _load_cuda_bwd_module()
    assert m1 is m2
    assert m1 is not None
