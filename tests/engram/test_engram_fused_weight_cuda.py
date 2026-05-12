"""
Test the CUDA implementation of fused_weight.

Verifies that the CUDA kernel produces identical results to the
reference PyTorch implementation: weight_hidden.float() * weight_embed.float().
"""
import os
import pytest
import torch

os.environ['TILELANG_PRINT_ON_COMPILATION'] = '0'

from tile_kernels.engram.engram_fused_weight_kernel import (
    fused_weight,
    _load_cuda_module,
)


def fused_weight_ref(weight_hidden, weight_embed):
    """Reference implementation: bf16 x bf16 -> fp32."""
    return weight_hidden.float() * weight_embed.float()


# Check availability eagerly once at module load
try:
    _mod = _load_cuda_module()
    CUDA_AVAILABLE = _mod is not None
except Exception:
    CUDA_AVAILABLE = False


# ---------------------------------------------------------------------------
# Test parameters
# ---------------------------------------------------------------------------

TEST_SHAPES = [
    (4, 256),    # minimum: hc_mult=4, hidden=256 (256/256=1 tile)
    (4, 1024),   # multiple tiles: hidden=1024 (1024/256=4 tiles)
    (4, 4096),   # tuned size
    (4, 7168),   # tuned size
]


def _make_id(shape):
    return f'hc{shape[0]}_h{shape[1]}'


# ---------------------------------------------------------------------------
# Correctness tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('shape', TEST_SHAPES, ids=_make_id)
def test_fused_weight_cuda_vs_torch(shape):
    """CUDA fused_weight output must match torch reference."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    hc_mult, hidden_size = shape
    wh = torch.randn(hc_mult, hidden_size, dtype=torch.bfloat16, device='cuda')
    we = torch.randn(hc_mult, hidden_size, dtype=torch.bfloat16, device='cuda')

    out_cuda = fused_weight(wh, we)
    out_ref = fused_weight_ref(wh, we)

    assert out_cuda.shape == out_ref.shape
    assert out_cuda.dtype == out_ref.dtype
    assert torch.allclose(out_cuda, out_ref), 'CUDA output does not match torch reference'


@pytest.mark.parametrize('shape', TEST_SHAPES, ids=_make_id)
def test_fused_weight_public_api(shape):
    """The public fused_weight() API works correctly."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    hc_mult, hidden_size = shape
    wh = torch.randn(hc_mult, hidden_size, dtype=torch.bfloat16, device='cuda')
    we = torch.randn(hc_mult, hidden_size, dtype=torch.bfloat16, device='cuda')

    out = fused_weight(wh, we)
    out_ref = fused_weight_ref(wh, we)

    assert out.shape == out_ref.shape
    assert out.dtype == out_ref.dtype
    assert torch.allclose(out, out_ref), 'Public API output does not match reference'


# ---------------------------------------------------------------------------
# Input validation tests (CUDA path only)
# ---------------------------------------------------------------------------

def test_fused_weight_cuda_invalid_device():
    """CUDA kernel rejects non-CUDA inputs."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    wh = torch.randn(4, 256, dtype=torch.bfloat16, device='cpu')
    we = torch.randn(4, 256, dtype=torch.bfloat16, device='cpu')
    with pytest.raises(Exception):
        fused_weight(wh, we)


def test_fused_weight_cuda_invalid_dtype():
    """CUDA kernel rejects non-bfloat16 inputs."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    wh = torch.randn(4, 256, dtype=torch.float32, device='cuda')
    we = torch.randn(4, 256, dtype=torch.float32, device='cuda')
    with pytest.raises(Exception):
        fused_weight(wh, we)


def test_fused_weight_cuda_invalid_shape():
    """CUDA kernel rejects mismatched shapes."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    wh = torch.randn(4, 256, dtype=torch.bfloat16, device='cuda')
    we = torch.randn(4, 512, dtype=torch.bfloat16, device='cuda')
    with pytest.raises(Exception):
        fused_weight(wh, we)


def test_fused_weight_cuda_invalid_ndim():
    """CUDA kernel rejects non-2D inputs."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    wh = torch.randn(4, 256, 1, dtype=torch.bfloat16, device='cuda')
    we = torch.randn(4, 256, 1, dtype=torch.bfloat16, device='cuda')
    with pytest.raises(Exception):
        fused_weight(wh, we)


# ---------------------------------------------------------------------------
# Smoke test: module load caching
# ---------------------------------------------------------------------------

def test_cuda_module_caching():
    """_load_cuda_module() returns the same object on repeated calls."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    mod1 = _load_cuda_module()
    mod2 = _load_cuda_module()
    assert mod1 is mod2, 'Module should be cached'
    assert mod1 is not None, 'Module should not be None'
