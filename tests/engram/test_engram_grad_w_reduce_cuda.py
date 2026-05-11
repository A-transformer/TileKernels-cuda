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

from tile_kernels.engram.engram_grad_w_reduce_kernel import (
    grad_w_reduce,
    _grad_w_reduce_cuda,
    _grad_w_reduce_tilelang,
    _load_cuda_module,
)
from tile_kernels.testing.numeric import calc_diff


CUDA_AVAILABLE = _load_cuda_module() is not None


def grad_w_reduce_ref(grad_w_partial, weight_hidden, weight_embed, grad_weight_hidden, grad_weight_embed):
    grad_w_sum = grad_w_partial.sum(0)
    grad_weight_hidden += grad_w_sum * weight_embed.float()
    grad_weight_embed += grad_w_sum * weight_hidden.float()


# (num_persistent_blocks, hc_mult, hidden_size)
TEST_PARAMS = [
    (8, 4, 512),
    (8, 4, 1024),
    (132, 4, 2048),
    (132, 4, 4096),
    (132, 4, 7168),
    (16, 2, 512),
    (4, 4, 2048),
]


def _make_id(p):
    nb, h, d = p
    return f'b{nb}_h{h}_d{d}'


def _gen_data(num_persistent_blocks, hc_mult, hidden_size, seed=0):
    g = torch.Generator(device='cuda').manual_seed(seed)
    grad_w_partial = torch.randn(num_persistent_blocks, hc_mult, hidden_size,
                                 dtype=torch.float32, device='cuda', generator=g)
    weight_hidden = torch.randn(hc_mult, hidden_size, dtype=torch.bfloat16, device='cuda', generator=g)
    weight_embed = torch.randn(hc_mult, hidden_size, dtype=torch.bfloat16, device='cuda', generator=g)
    grad_wh_init = torch.randn(hc_mult, hidden_size, dtype=torch.float32, device='cuda', generator=g)
    grad_we_init = torch.randn(hc_mult, hidden_size, dtype=torch.float32, device='cuda', generator=g)
    return grad_w_partial, weight_hidden, weight_embed, grad_wh_init, grad_we_init


# ---------------------------------------------------------------------------
# Correctness tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('params', TEST_PARAMS, ids=_make_id)
def test_grad_w_reduce_cuda_vs_ref(params):
    """CUDA grad_w_reduce output must match the PyTorch reference within fp32 tolerance."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    nb, hc, hs = params
    gp, wh, we, gwh0, gwe0 = _gen_data(nb, hc, hs, seed=nb * 1000 + hc * 100 + hs)

    grad_wh_cuda = gwh0.clone()
    grad_we_cuda = gwe0.clone()
    _grad_w_reduce_cuda(gp, wh, we, grad_wh_cuda, grad_we_cuda)

    grad_wh_ref = gwh0.clone()
    grad_we_ref = gwe0.clone()
    grad_w_reduce_ref(gp, wh, we, grad_wh_ref, grad_we_ref)

    diff_wh = calc_diff(grad_wh_cuda, grad_wh_ref)
    diff_we = calc_diff(grad_we_cuda, grad_we_ref)
    assert diff_wh < 1e-10, f'grad_wh mismatch: {diff_wh:.6e} for params={params}'
    assert diff_we < 1e-10, f'grad_we mismatch: {diff_we:.6e} for params={params}'


@pytest.mark.parametrize('params', TEST_PARAMS, ids=_make_id)
def test_grad_w_reduce_cuda_vs_tilelang(params):
    """CUDA output must match TileLang output (where the TileLang variant supports the shape)."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    nb, hc, hs = params
    # TileLang kernel asserts hidden_size % 512 == 0 and num_persistent_blocks % 4 == 0
    if hs % 512 != 0 or nb % 4 != 0:
        pytest.skip(f'TileLang variant does not support params={params}')

    gp, wh, we, gwh0, gwe0 = _gen_data(nb, hc, hs, seed=hs + nb * 7)

    grad_wh_cuda = gwh0.clone()
    grad_we_cuda = gwe0.clone()
    _grad_w_reduce_cuda(gp, wh, we, grad_wh_cuda, grad_we_cuda)

    grad_wh_tl = gwh0.clone()
    grad_we_tl = gwe0.clone()
    _grad_w_reduce_tilelang(gp, wh, we, grad_wh_tl, grad_we_tl)

    diff_wh = calc_diff(grad_wh_cuda, grad_wh_tl)
    diff_we = calc_diff(grad_we_cuda, grad_we_tl)
    assert diff_wh < 1e-10, f'grad_wh (cuda vs tilelang) mismatch: {diff_wh:.6e}'
    assert diff_we < 1e-10, f'grad_we (cuda vs tilelang) mismatch: {diff_we:.6e}'


@pytest.mark.parametrize('params', TEST_PARAMS, ids=_make_id)
def test_grad_w_reduce_public_api(params):
    """Public grad_w_reduce() routes through CUDA when available and matches reference."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    nb, hc, hs = params
    gp, wh, we, gwh0, gwe0 = _gen_data(nb, hc, hs, seed=42 + hs)

    grad_wh = gwh0.clone()
    grad_we = gwe0.clone()
    rv = grad_w_reduce(gp, wh, we, grad_wh, grad_we)
    assert rv is None

    grad_wh_ref = gwh0.clone()
    grad_we_ref = gwe0.clone()
    grad_w_reduce_ref(gp, wh, we, grad_wh_ref, grad_we_ref)

    assert calc_diff(grad_wh, grad_wh_ref) < 1e-10
    assert calc_diff(grad_we, grad_we_ref) < 1e-10


# ---------------------------------------------------------------------------
# In-place semantics
# ---------------------------------------------------------------------------

def test_grad_w_reduce_cuda_inplace():
    """The CUDA wrapper must mutate accumulators in-place (no reallocation)."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    nb, hc, hs = 8, 4, 1024
    gp, wh, we, gwh0, gwe0 = _gen_data(nb, hc, hs, seed=1)

    grad_wh = gwh0.clone()
    grad_we = gwe0.clone()
    wh_ptr_before = grad_wh.data_ptr()
    we_ptr_before = grad_we.data_ptr()

    rv = _grad_w_reduce_cuda(gp, wh, we, grad_wh, grad_we)
    assert rv is None
    assert grad_wh.data_ptr() == wh_ptr_before, 'grad_weight_hidden was reallocated'
    assert grad_we.data_ptr() == we_ptr_before, 'grad_weight_embed was reallocated'

    # Sanity: the buffers actually changed (delta != 0)
    assert not torch.equal(grad_wh, gwh0)
    assert not torch.equal(grad_we, gwe0)


# ---------------------------------------------------------------------------
# Input validation tests
# ---------------------------------------------------------------------------

def test_grad_w_reduce_cuda_invalid_device():
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')
    gp = torch.zeros((4, 4, 512), dtype=torch.float32, device='cpu')
    wh = torch.zeros((4, 512), dtype=torch.bfloat16, device='cpu')
    we = torch.zeros((4, 512), dtype=torch.bfloat16, device='cpu')
    gwh = torch.zeros((4, 512), dtype=torch.float32, device='cpu')
    gwe = torch.zeros((4, 512), dtype=torch.float32, device='cpu')
    with pytest.raises(Exception):
        _grad_w_reduce_cuda(gp, wh, we, gwh, gwe)


def test_grad_w_reduce_cuda_invalid_dtype():
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')
    gp = torch.zeros((4, 4, 512), dtype=torch.float32, device='cuda')
    wh = torch.zeros((4, 512), dtype=torch.float32, device='cuda')  # should be bf16
    we = torch.zeros((4, 512), dtype=torch.bfloat16, device='cuda')
    gwh = torch.zeros((4, 512), dtype=torch.float32, device='cuda')
    gwe = torch.zeros((4, 512), dtype=torch.float32, device='cuda')
    with pytest.raises(Exception):
        _grad_w_reduce_cuda(gp, wh, we, gwh, gwe)


def test_grad_w_reduce_cuda_invalid_shape():
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')
    gp = torch.zeros((4, 4, 512), dtype=torch.float32, device='cuda')
    wh = torch.zeros((4, 256), dtype=torch.bfloat16, device='cuda')  # mismatched hidden
    we = torch.zeros((4, 512), dtype=torch.bfloat16, device='cuda')
    gwh = torch.zeros((4, 512), dtype=torch.float32, device='cuda')
    gwe = torch.zeros((4, 512), dtype=torch.float32, device='cuda')
    with pytest.raises(Exception):
        _grad_w_reduce_cuda(gp, wh, we, gwh, gwe)


def test_grad_w_reduce_cuda_noncontiguous_accumulator():
    """Non-contiguous accumulators are rejected (to preserve true in-place semantics)."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')
    gp, wh, we, gwh0, gwe0 = _gen_data(4, 4, 1024, seed=0)
    # Create a non-contiguous accumulator via transpose + transpose-back trick
    gwh_nc = gwh0.t().contiguous().t()  # back to original shape but with swapped strides
    assert not gwh_nc.is_contiguous()
    with pytest.raises(Exception):
        _grad_w_reduce_cuda(gp, wh, we, gwh_nc, gwe0.clone())


# ---------------------------------------------------------------------------
# Module load caching
# ---------------------------------------------------------------------------

def test_cuda_module_caching():
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')
    m1 = _load_cuda_module()
    m2 = _load_cuda_module()
    assert m1 is m2
    assert m1 is not None
