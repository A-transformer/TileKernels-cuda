"""
Test the CUDA implementation of engram_hash.

Verifies that the CUDA kernel produces output bitwise-identical to the
PyTorch reference (`engram_hash_ref`).
"""
import os
import pytest
import torch

os.environ['TILELANG_PRINT_ON_COMPILATION'] = '0'

from tile_kernels.engram.engram_hash_kernel import (
    engram_hash,
    _engram_hash_cuda,
    _engram_hash_tilelang,
    _load_cuda_module,
)
from tile_kernels.torch.engram import engram_hash_ref, make_offsets


CUDA_AVAILABLE = _load_cuda_module() is not None


# (num_tokens, max_ngram_size, num_ngram_layers, num_embed_table_per_ngram)
TEST_PARAMS = [
    (1, 3, 2, 8),
    (32, 3, 2, 8),
    (129, 3, 2, 8),
    (4001, 3, 2, 8),
    (8001, 3, 2, 8),
    (4001, 4, 3, 4),
]


def _make_id(p):
    n, m, l, k = p
    return f'n{n}_m{m}_l{l}_k{k}'


def _gen_data(num_tokens, max_ngram_size, num_ngram_layers, num_embed_table_per_ngram, seed=0, device='cuda'):
    g = torch.Generator(device=device).manual_seed(seed)
    ngram_token_ids = torch.randint(
        0, 100000, (num_tokens, max_ngram_size),
        dtype=torch.int32, device=device, generator=g)
    multipliers = torch.randint(
        0, 100000, (num_ngram_layers, max_ngram_size),
        dtype=torch.int64, device=device, generator=g)
    vocab_sizes = torch.randint(
        100000, 1000000, (num_ngram_layers, max_ngram_size - 1, num_embed_table_per_ngram),
        dtype=torch.int32, device=device, generator=g)
    offsets = make_offsets(vocab_sizes)
    return ngram_token_ids, multipliers, vocab_sizes, offsets


# ---------------------------------------------------------------------------
# Correctness tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('params', TEST_PARAMS, ids=_make_id)
def test_engram_hash_cuda_vs_ref(params):
    """CUDA engram_hash output must match the PyTorch reference exactly."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    n, m, l, k = params
    tok, mul, vs, off = _gen_data(n, m, l, k, seed=n + m * 31 + l * 7 + k)
    out_cuda = _engram_hash_cuda(tok, mul, vs, off)
    out_ref = engram_hash_ref(tok, mul, vs, off)

    assert out_cuda.shape == out_ref.shape
    assert out_cuda.dtype == out_ref.dtype
    assert torch.equal(out_cuda, out_ref), \
        f'CUDA output does not match reference for params={params}'


@pytest.mark.parametrize('params', TEST_PARAMS, ids=_make_id)
def test_engram_hash_cuda_vs_tilelang(params):
    """CUDA engram_hash output must match TileLang output exactly."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    n, m, l, k = params
    tok, mul, vs, off = _gen_data(n, m, l, k, seed=1234 + n)
    out_cuda = _engram_hash_cuda(tok, mul, vs, off)
    out_tl = _engram_hash_tilelang(tok, mul, vs, off)

    assert out_cuda.shape == out_tl.shape
    assert out_cuda.dtype == out_tl.dtype
    assert torch.equal(out_cuda, out_tl), \
        f'CUDA output does not match TileLang for params={params}'


@pytest.mark.parametrize('params', TEST_PARAMS, ids=_make_id)
def test_engram_hash_public_api(params):
    """Public engram_hash() API works correctly (uses CUDA when available)."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    n, m, l, k = params
    tok, mul, vs, off = _gen_data(n, m, l, k, seed=42 + n)
    out = engram_hash(tok, mul, vs, off)
    out_ref = engram_hash_ref(tok, mul, vs, off)

    assert out.shape == out_ref.shape
    assert out.dtype == out_ref.dtype
    assert torch.equal(out, out_ref)


def test_engram_hash_cuda_empty():
    """num_tokens == 0 returns an empty tensor of the right shape."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    max_ngram_size, num_ngram_layers, num_embed_table_per_ngram = 3, 2, 8
    num_out_cols = (max_ngram_size - 1) * num_embed_table_per_ngram

    tok = torch.empty((0, max_ngram_size), dtype=torch.int32, device='cuda')
    mul = torch.randint(0, 100000, (num_ngram_layers, max_ngram_size), dtype=torch.int64, device='cuda')
    vs = torch.randint(100000, 1000000, (num_ngram_layers, max_ngram_size - 1, num_embed_table_per_ngram),
                       dtype=torch.int32, device='cuda')
    off = make_offsets(vs)

    out = _engram_hash_cuda(tok, mul, vs, off)
    assert out.shape == (num_ngram_layers, 0, num_out_cols)
    assert out.dtype == torch.int32
    assert out.device.type == 'cuda'


# ---------------------------------------------------------------------------
# Input validation tests
# ---------------------------------------------------------------------------

def test_engram_hash_cuda_invalid_device():
    """CPU inputs are rejected."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    tok = torch.zeros((4, 3), dtype=torch.int32, device='cpu')
    mul = torch.zeros((2, 3), dtype=torch.int64, device='cpu')
    vs = torch.ones((2, 2, 8), dtype=torch.int32, device='cpu')
    off = make_offsets(vs)
    with pytest.raises(Exception):
        _engram_hash_cuda(tok, mul, vs, off)


def test_engram_hash_cuda_invalid_dtype():
    """Wrong dtype is rejected."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    tok = torch.zeros((4, 3), dtype=torch.int64, device='cuda')  # should be int32
    mul = torch.zeros((2, 3), dtype=torch.int64, device='cuda')
    vs = torch.ones((2, 2, 8), dtype=torch.int32, device='cuda')
    off = make_offsets(vs)
    with pytest.raises(Exception):
        _engram_hash_cuda(tok, mul, vs, off)


def test_engram_hash_cuda_invalid_shape():
    """Mismatched shapes are rejected."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    tok = torch.zeros((4, 3), dtype=torch.int32, device='cuda')
    mul = torch.zeros((2, 4), dtype=torch.int64, device='cuda')  # mismatched M
    vs = torch.ones((2, 2, 8), dtype=torch.int32, device='cuda')
    off = make_offsets(vs)
    with pytest.raises(Exception):
        _engram_hash_cuda(tok, mul, vs, off)


# ---------------------------------------------------------------------------
# Module load caching
# ---------------------------------------------------------------------------

def test_cuda_module_caching():
    """_load_cuda_module() returns the same object on repeated calls."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    m1 = _load_cuda_module()
    m2 = _load_cuda_module()
    assert m1 is m2
    assert m1 is not None
