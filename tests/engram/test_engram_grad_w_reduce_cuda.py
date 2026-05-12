"""
Test the CUDA implementation of grad_w_reduce.

Verifies that the CUDA kernel produces output numerically identical (within
fp32 reduction tolerance) to the inline PyTorch reference, and that it
preserves in-place accumulation semantics.
"""
import os
import pytest
import torch

os.environ['TILELANG_PRINT_ON_COMPILATION'] = '0'

from tile_kernels.engram.engram_grad_w_reduce_kernel import grad_w_reduce
from tile_kernels.engram.engram_fused_weight_kernel import _load_cuda_module
from tile_kernels.config import get_num_sms
from tile_kernels.testing.numeric import calc_diff


try:
    _mod = _load_cuda_module()
    CUDA_AVAILABLE = _mod is not None
except Exception:
    CUDA_AVAILABLE = False


def grad_w_reduce_ref(grad_w_partial, weight_hidden, weight_embed, grad_weight_hidden, grad_weight_embed):
    grad_w_sum = grad_w_partial.sum(0)
    grad_weight_hidden += grad_w_sum * weight_embed.float()
    grad_weight_embed += grad_w_sum * weight_hidden.float()


TEST_HIDDEN_SIZES = [
    512,
    1024,
    2048,
    4096,
    7168,
]


def _make_id(h):
    return f'h{h}'


# ---------------------------------------------------------------------------
# Correctness tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('hidden_size', TEST_HIDDEN_SIZES, ids=_make_id)
def test_grad_w_reduce_cuda_vs_ref(hidden_size):
    """CUDA grad_w_reduce matches the reference within float32 tolerance."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    hc_mult = 4
    npb = get_num_sms()
    g = torch.Generator(device='cuda').manual_seed(42)

    grad_w_partial = torch.randn(npb, hc_mult, hidden_size, dtype=torch.float32, device='cuda', generator=g)
    weight_hidden  = torch.randn(hc_mult, hidden_size, dtype=torch.bfloat16, device='cuda', generator=g)
    weight_embed   = torch.randn(hc_mult, hidden_size, dtype=torch.bfloat16, device='cuda', generator=g)

    # Reference: start from zero
    grad_wh_ref = torch.randn(hc_mult, hidden_size, dtype=torch.float32, device='cuda', generator=g)
    grad_we_ref = torch.randn(hc_mult, hidden_size, dtype=torch.float32, device='cuda', generator=g)

    grad_wh_cuda = grad_wh_ref.clone()
    grad_we_cuda = grad_we_ref.clone()

    grad_w_reduce_ref(grad_w_partial, weight_hidden, weight_embed, grad_wh_ref, grad_we_ref)
    grad_w_reduce(grad_w_partial, weight_hidden, weight_embed, grad_wh_cuda, grad_we_cuda)

    diff_wh = calc_diff(grad_wh_cuda, grad_wh_ref)
    assert diff_wh < 1e-10, f'grad_wh mismatch: diff={diff_wh:.6e}'

    diff_we = calc_diff(grad_we_cuda, grad_we_ref)
    assert diff_we < 1e-10, f'grad_we mismatch: diff={diff_we:.6e}'


def test_grad_w_reduce_inplace_accumulation():
    """grad_w_reduce accumulates in-place rather than overwriting."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    hidden_size = 4096
    hc_mult = 4
    npb = get_num_sms()
    g = torch.Generator(device='cuda').manual_seed(99)

    grad_w_partial = torch.randn(npb, hc_mult, hidden_size, dtype=torch.float32, device='cuda', generator=g)
    weight_hidden  = torch.randn(hc_mult, hidden_size, dtype=torch.bfloat16, device='cuda', generator=g)
    weight_embed   = torch.randn(hc_mult, hidden_size, dtype=torch.bfloat16, device='cuda', generator=g)

    initial_wh = torch.randn(hc_mult, hidden_size, dtype=torch.float32, device='cuda', generator=g)
    initial_we = torch.randn(hc_mult, hidden_size, dtype=torch.float32, device='cuda', generator=g)

    grad_wh = initial_wh.clone()
    grad_we = initial_we.clone()
    grad_w_reduce(grad_w_partial, weight_hidden, weight_embed, grad_wh, grad_we)

    # Subtract initial values to recover the pure contribution
    grad_wh_contrib = grad_wh - initial_wh
    grad_we_contrib = grad_we - initial_we

    # Recompute from scratch to verify
    grad_wh_check = torch.zeros_like(grad_wh)
    grad_we_check = torch.zeros_like(grad_we)
    grad_w_reduce_ref(grad_w_partial, weight_hidden, weight_embed, grad_wh_check, grad_we_check)

    diff_wh = calc_diff(grad_wh_contrib, grad_wh_check)
    assert diff_wh < 1e-10, f'In-place accumulation mismatch for grad_wh: diff={diff_wh:.6e}'

    diff_we = calc_diff(grad_we_contrib, grad_we_check)
    assert diff_we < 1e-10, f'In-place accumulation mismatch for grad_we: diff={diff_we:.6e}'
