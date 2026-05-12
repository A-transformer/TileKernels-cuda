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

from tile_kernels.engram.engram_gate_kernel import engram_gate_bwd
from tile_kernels.engram.engram_fused_weight_kernel import _load_cuda_module
from tile_kernels.torch.engram import engram_gate_ref
from tile_kernels.testing.numeric import calc_diff


try:
    _mod = _load_cuda_module()
    CUDA_AVAILABLE = _mod is not None
except Exception:
    CUDA_AVAILABLE = False


# (num_tokens, hc_mult, hidden_size)
TEST_PARAMS = [
    (1, 4, 512),
    (32, 4, 1024),
    (4001, 4, 2048),
    (4001, 4, 4096),
    (4001, 4, 7168),
    (8001, 4, 2560),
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
    wf = (wh.float() * we.float()).contiguous()
    return x, k, v, wh, we, wf


@pytest.mark.parametrize('params', TEST_PARAMS, ids=_make_id)
def test_engram_gate_bwd_cuda_vs_autograd(params):
    """CUDA gate backward outputs match PyTorch autograd."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    n, hc, hid = params
    seed = n * 137 + hid // 13
    x, k, v, wh, we, wf = _gen_data(n, hc, hid, seed=seed)

    # Build autograd reference
    x_ref = x.detach().clone().requires_grad_()
    k_ref = k.detach().clone().requires_grad_()
    v_ref = v.detach().clone().requires_grad_(True)
    wh_ref = wh.detach().clone().requires_grad_()
    we_ref = we.detach().clone().requires_grad_()

    out_ref, dot_ref, gate_ref, rstd_x_ref, rstd_k_ref = engram_gate_ref(
        x_ref, k_ref, v_ref, wh_ref, we_ref,
        clamp_value=1e-6, eps=1e-6, save_for_backward=True,
    )
    grad_out = torch.randn_like(out_ref)
    out_ref.backward(grad_out, retain_graph=False)

    # Run CUDA backward directly
    grad_x, grad_k, grad_v, grad_w_partial = engram_gate_bwd(
        grad_out, x, k, v, wf,
        dot_ref, gate_ref, rstd_x_ref, rstd_k_ref,
        clamp_value=1e-6,
    )

    # Compare
    diff_x = calc_diff(grad_x, x_ref.grad)
    assert diff_x < 1e-6, f'grad_x mismatch: diff={diff_x:.6e}'

    diff_k = calc_diff(grad_k, k_ref.grad)
    assert diff_k < 1e-6, f'grad_k mismatch: diff={diff_k:.6e}'

    diff_v = calc_diff(grad_v, v_ref.grad)
    assert diff_v < 1e-6, f'grad_v mismatch: diff={diff_v:.6e}'

    # Recompute grad_wh / grad_we from grad_w_partial
    grad_wh_cuda = (grad_w_partial.sum(0) * we.float()).to(torch.float32)
    grad_we_cuda = (grad_w_partial.sum(0) * wh.float()).to(torch.float32)

    diff_wh = calc_diff(grad_wh_cuda, wh_ref.grad)
    assert diff_wh < 1e-4, f'grad_wh mismatch: diff={diff_wh:.6e}'

    diff_we = calc_diff(grad_we_cuda, we_ref.grad)
    assert diff_we < 1e-4, f'grad_we mismatch: diff={diff_we:.6e}'


def test_engram_gate_bwd_cuda_invalid_device():
    """CUDA kernel rejects non-CUDA inputs."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    x = torch.randn(4, 4, 2560, dtype=torch.bfloat16, device='cpu')
    with pytest.raises(Exception):
        engram_gate_bwd(x, x, x, x, x, x, x, x, x, x, 1e-6)
