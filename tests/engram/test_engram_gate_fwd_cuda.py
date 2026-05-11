"""
Test the CUDA implementation of engram_gate forward.

Verifies that the CUDA kernel produces output numerically close to the
PyTorch reference (`engram_gate_ref`) and that:
  - save_for_backward=True returns (output, dot, gate_score, rstd_x, rstd_k)
  - save_for_backward=False returns (output, None, None, None, None)
  - output is exactly equal between the two paths
"""
import os
import pytest
import torch

os.environ['TILELANG_PRINT_ON_COMPILATION'] = '0'

from tile_kernels.engram.engram_gate_kernel import (
    engram_gate_fwd,
    _engram_gate_fwd_cuda,
    _engram_gate_fwd_tilelang,
    _load_cuda_module,
)
from tile_kernels.torch.engram import engram_gate_ref
from tile_kernels.testing.numeric import assert_equal, calc_diff


CUDA_AVAILABLE = _load_cuda_module() is not None


# (num_tokens, hc_mult, hidden_size)
TEST_PARAMS = [
    (1, 4, 512),
    (32, 4, 1024),
    (4001, 4, 2048),
    (4001, 4, 4096),
    (4001, 4, 7168),
    (8001, 4, 2560),
]


# Shapes the TileLang fwd kernel supports (hidden_size % blk_d == 0 and
# hidden_size >= 2*blk_d for blk_d in {1024, 768, 512, 256}).
TILELANG_PARAMS = [
    (4001, 4, 2048),
    (4001, 4, 4096),
]


def _make_id(p):
    n, h, d = p
    return f'n{n}_h{h}_d{d}'


def _gen_data(num_tokens, hc_mult, hidden_size, seed=0):
    g = torch.Generator(device='cuda').manual_seed(seed)
    x = torch.randn(num_tokens, hc_mult, hidden_size, dtype=torch.bfloat16, device='cuda', generator=g)
    k = torch.randn(num_tokens, hc_mult, hidden_size, dtype=torch.bfloat16, device='cuda', generator=g)
    v = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device='cuda', generator=g)
    wh = torch.randn(hc_mult, hidden_size, dtype=torch.bfloat16, device='cuda', generator=g)
    we = torch.randn(hc_mult, hidden_size, dtype=torch.bfloat16, device='cuda', generator=g)
    weight_fused = wh.float() * we.float()
    eps = 1e-20
    clamp_value = 1e-6
    return x, k, v, wh, we, weight_fused, eps, clamp_value


# ---------------------------------------------------------------------------
# Correctness vs PyTorch reference
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('params', TEST_PARAMS, ids=_make_id)
def test_gate_fwd_cuda_save_vs_ref(params):
    """save_for_backward=True: all 5 outputs match reference within calc_diff < 2e-10."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    n, h, d = params
    x, k, v, wh, we, wf, eps, cv = _gen_data(n, h, d, seed=n + h * 1000 + d)

    out, dot, gate, rstdx, rstdk = _engram_gate_fwd_cuda(
        x, k, v, wf, eps, cv, save_for_backward=True,
    )
    out_r, dot_r, gate_r, rstdx_r, rstdk_r = engram_gate_ref(
        x, k, v, wh, we, cv, eps, save_for_backward=True,
    )

    assert out.dtype == torch.bfloat16
    assert out.shape == out_r.shape
    assert dot is not None and gate is not None and rstdx is not None and rstdk is not None
    assert dot.dtype == torch.float32
    assert gate.dtype == torch.float32
    assert rstdx.dtype == torch.float32
    assert rstdk.dtype == torch.float32

    diff_out = calc_diff(out, out_r).item()
    diff_dot = calc_diff(dot, dot_r).item()
    diff_gate = calc_diff(gate, gate_r).item()
    diff_rstdx = calc_diff(rstdx, rstdx_r).item()
    diff_rstdk = calc_diff(rstdk, rstdk_r).item()

    assert diff_out < 2e-10, f'output mismatch: {diff_out:.6e}'
    assert diff_dot < 2e-10, f'dot mismatch: {diff_dot:.6e}'
    assert diff_gate < 2e-10, f'gate_score mismatch: {diff_gate:.6e}'
    assert diff_rstdx < 2e-10, f'rstd_x mismatch: {diff_rstdx:.6e}'
    assert diff_rstdk < 2e-10, f'rstd_k mismatch: {diff_rstdk:.6e}'


@pytest.mark.parametrize('params', TEST_PARAMS, ids=_make_id)
def test_gate_fwd_cuda_no_save_vs_ref(params):
    """save_for_backward=False: returns (out, None, None, None, None), output matches reference."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    n, h, d = params
    x, k, v, wh, we, wf, eps, cv = _gen_data(n, h, d, seed=n + h * 1000 + d)

    out, dot, gate, rstdx, rstdk = _engram_gate_fwd_cuda(
        x, k, v, wf, eps, cv, save_for_backward=False,
    )
    assert dot is None and gate is None and rstdx is None and rstdk is None
    assert out.dtype == torch.bfloat16

    out_r = engram_gate_ref(x, k, v, wh, we, cv, eps, save_for_backward=False)
    diff = calc_diff(out, out_r).item()
    assert diff < 2e-10, f'output mismatch (no-save): {diff:.6e}'


# ---------------------------------------------------------------------------
# Output equality between save and no-save paths
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('params', TEST_PARAMS, ids=_make_id)
def test_gate_fwd_cuda_save_eq_no_save(params):
    """Output bytes must be identical between save_for_backward=True and =False."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    n, h, d = params
    x, k, v, _, _, wf, eps, cv = _gen_data(n, h, d, seed=n + h * 1000 + d)

    out_save, dot, gate, rstdx, rstdk = _engram_gate_fwd_cuda(
        x, k, v, wf, eps, cv, save_for_backward=True,
    )
    out_no_save, dn, gn, rxn, rkn = _engram_gate_fwd_cuda(
        x, k, v, wf, eps, cv, save_for_backward=False,
    )
    assert dn is None and gn is None and rxn is None and rkn is None
    assert_equal(out_save, out_no_save)


# ---------------------------------------------------------------------------
# CUDA vs TileLang fallback (shapes the TileLang variant supports)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('params', TILELANG_PARAMS, ids=_make_id)
def test_gate_fwd_cuda_vs_tilelang(params):
    """CUDA output must agree with TileLang output on supported shapes.

    The TileLang fwd kernel depends on `get_max_smem_per_sm()` which uses
    `torch.cuda.get_device_properties(...).shared_memory_per_multiprocessor`,
    an attribute that may be absent on the installed PyTorch version. When
    that happens we skip rather than fail — the primary correctness check
    (CUDA vs PyTorch reference) is covered by the dedicated tests above.
    """
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    n, h, d = params
    x, k, v, _, _, wf, eps, cv = _gen_data(n, h, d, seed=42 + d)

    out_c, dot_c, gate_c, rx_c, rk_c = _engram_gate_fwd_cuda(
        x, k, v, wf, eps, cv, save_for_backward=True,
    )
    try:
        out_t, dot_t, gate_t, rx_t, rk_t = _engram_gate_fwd_tilelang(
            x, k, v, wf, eps, cv, save_for_backward=True,
        )
    except AttributeError as e:
        pytest.skip(f'TileLang fwd unavailable on this PyTorch build: {e}')

    assert calc_diff(out_c, out_t).item() < 2e-10
    assert calc_diff(dot_c, dot_t).item() < 2e-10
    assert calc_diff(gate_c, gate_t).item() < 2e-10
    assert calc_diff(rx_c, rx_t).item() < 2e-10
    assert calc_diff(rk_c, rk_t).item() < 2e-10


# ---------------------------------------------------------------------------
# Public API dispatcher
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('params', TEST_PARAMS, ids=_make_id)
def test_gate_fwd_public_api(params):
    """The public engram_gate_fwd() routes through CUDA and matches reference."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    n, h, d = params
    x, k, v, wh, we, wf, eps, cv = _gen_data(n, h, d, seed=7 + n + d)

    out, dot, gate, rstdx, rstdk = engram_gate_fwd(
        x, k, v, wf, eps, cv, save_for_backward=True,
    )
    out_r, dot_r, gate_r, rstdx_r, rstdk_r = engram_gate_ref(
        x, k, v, wh, we, cv, eps, save_for_backward=True,
    )
    assert calc_diff(out, out_r).item() < 2e-10
    assert calc_diff(dot, dot_r).item() < 2e-10
    assert calc_diff(gate, gate_r).item() < 2e-10
    assert calc_diff(rstdx, rstdx_r).item() < 2e-10
    assert calc_diff(rstdk, rstdk_r).item() < 2e-10


# ---------------------------------------------------------------------------
# Strided k / v support (stride(-1) == 1)
# ---------------------------------------------------------------------------

def test_gate_fwd_cuda_strided_k():
    """Non-contiguous k (last-dim stride still 1) is handled correctly."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    n, h, d = 32, 4, 1024
    x, _, v, wh, we, wf, eps, cv = _gen_data(n, h, d, seed=7)

    # Build a strided k by slicing a larger allocation along the hc dimension.
    k_big = torch.randn(n, h + 2, d, dtype=torch.bfloat16, device='cuda')
    k_strided = k_big[:, :h, :]
    assert k_strided.stride(-1) == 1
    assert not k_strided.is_contiguous()

    out_c, _, _, _, _ = _engram_gate_fwd_cuda(
        x, k_strided, v, wf, eps, cv, save_for_backward=True,
    )
    out_r, _, _, _, _ = engram_gate_ref(
        x, k_strided, v, wh, we, cv, eps, save_for_backward=True,
    )
    assert calc_diff(out_c, out_r).item() < 2e-10


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def test_gate_fwd_cuda_invalid_device():
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')
    n, h, d = 4, 4, 512
    x = torch.zeros(n, h, d, dtype=torch.bfloat16, device='cpu')
    k = torch.zeros(n, h, d, dtype=torch.bfloat16, device='cpu')
    v = torch.zeros(n, d, dtype=torch.bfloat16, device='cpu')
    wf = torch.zeros(h, d, dtype=torch.float32, device='cpu')
    with pytest.raises(Exception):
        _engram_gate_fwd_cuda(x, k, v, wf, 1e-20, 1e-6, save_for_backward=True)


def test_gate_fwd_cuda_invalid_dtype():
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')
    n, h, d = 4, 4, 512
    x = torch.zeros(n, h, d, dtype=torch.float32, device='cuda')  # should be bf16
    k = torch.zeros(n, h, d, dtype=torch.bfloat16, device='cuda')
    v = torch.zeros(n, d, dtype=torch.bfloat16, device='cuda')
    wf = torch.zeros(h, d, dtype=torch.float32, device='cuda')
    with pytest.raises(Exception):
        _engram_gate_fwd_cuda(x, k, v, wf, 1e-20, 1e-6, save_for_backward=True)


def test_gate_fwd_cuda_weight_fused_wrong_dtype():
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')
    n, h, d = 4, 4, 512
    x = torch.zeros(n, h, d, dtype=torch.bfloat16, device='cuda')
    k = torch.zeros(n, h, d, dtype=torch.bfloat16, device='cuda')
    v = torch.zeros(n, d, dtype=torch.bfloat16, device='cuda')
    wf = torch.zeros(h, d, dtype=torch.bfloat16, device='cuda')  # should be fp32
    with pytest.raises(Exception):
        _engram_gate_fwd_cuda(x, k, v, wf, 1e-20, 1e-6, save_for_backward=True)


def test_gate_fwd_cuda_invalid_shape():
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')
    n, h, d = 4, 4, 512
    x = torch.zeros(n, h, d, dtype=torch.bfloat16, device='cuda')
    k = torch.zeros(n, h, d + 8, dtype=torch.bfloat16, device='cuda')  # mismatched D
    v = torch.zeros(n, d, dtype=torch.bfloat16, device='cuda')
    wf = torch.zeros(h, d, dtype=torch.float32, device='cuda')
    with pytest.raises(Exception):
        _engram_gate_fwd_cuda(x, k, v, wf, 1e-20, 1e-6, save_for_backward=True)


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
