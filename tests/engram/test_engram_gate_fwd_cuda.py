"""
Test the CUDA implementation of engram_gate forward.

Verifies that the CUDA kernel produces output numerically close to the
PyTorch reference (`engram_gate_ref`).
"""
import os
import pytest
import torch

os.environ['TILELANG_PRINT_ON_COMPILATION'] = '0'

from tile_kernels.engram.engram_gate_kernel import (
    engram_gate_fwd,
)
from tile_kernels.engram.engram_fused_weight_kernel import _load_cuda_module
from tile_kernels.torch.engram import engram_gate_ref
from tile_kernels.testing.numeric import assert_equal, calc_diff


try:
    _mod = _load_cuda_module()
    CUDA_AVAILABLE = _mod is not None
except Exception:
    CUDA_AVAILABLE = False


# (num_tokens, hc_mult, hidden_size)
TEST_PARAMS = [
    (1, 4, 4096),
    (4, 4, 4096),
    (8, 4, 4096),
    (128, 4, 4096),
    (1, 4, 7168),
    (4, 4, 7168),
    (128, 4, 7168),
]


def _make_id(p):
    n, hc, h = p
    return f'n{n}_hc{hc}_h{h}'


def _gen_inputs(num_tokens, hc_mult, hidden_size, seed=0, device='cuda', requires_backward=True):
    g = torch.Generator(device=device).manual_seed(seed)
    hidden_states = torch.randn(num_tokens, hc_mult, hidden_size,
                                dtype=torch.bfloat16, device=device,
                                generator=g)
    k = torch.randn(num_tokens, hc_mult, hidden_size,
                    dtype=torch.bfloat16, device=device,
                    generator=g)
    v = torch.randn(num_tokens, hidden_size,
                    dtype=torch.bfloat16, device=device,
                    generator=g)
    weight_hidden = torch.randn(hc_mult, hidden_size,
                                dtype=torch.bfloat16, device=device,
                                generator=g)
    weight_embed = torch.randn(hc_mult, hidden_size,
                               dtype=torch.bfloat16, device=device,
                               generator=g)
    weight_fused = (weight_hidden.float() * weight_embed.float()).contiguous()
    return hidden_states, k, v, weight_hidden, weight_embed, weight_fused


# ---------------------------------------------------------------------------
# Correctness tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('params', TEST_PARAMS, ids=_make_id)
def test_engram_gate_fwd_save_for_backward(params):
    """CUDA fwd with save_for_backward=True returns all intermediates."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    n, hc, hid = params
    x, k, v, wh, we, wf = _gen_inputs(n, hc, hid, seed=params[0] * 7 + 3)

    # CUDA
    out_cuda, dot_c, gate_c, rstd_x_c, rstd_k_c = engram_gate_fwd(
        x, k, v, wf, eps=1e-6, clamp_value=1e-6, save_for_backward=True)
    # Reference
    out_ref, dot_r, gate_r, rstd_x_r, rstd_k_r = engram_gate_ref(
        x, k, v, wh, we, clamp_value=1e-6, eps=1e-6, save_for_backward=True)

    assert out_cuda.shape == out_ref.shape
    assert out_cuda.dtype == out_ref.dtype
    diff = calc_diff(out_cuda, out_ref)
    assert diff < 1e-6, f'output diff={diff:.6e}'

    diff_dot = calc_diff(dot_c, dot_r)
    assert diff_dot < 1e-6, f'dot diff={diff_dot:.6e}'
    diff_gate = calc_diff(gate_c, gate_r)
    assert diff_gate < 1e-6, f'gate_score diff={diff_gate:.6e}'
    diff_rstdx = calc_diff(rstd_x_c, rstd_x_r)
    assert diff_rstdx < 1e-6, f'rstd_x diff={diff_rstdx:.6e}'
    diff_rstdk = calc_diff(rstd_k_c, rstd_k_r)
    assert diff_rstdk < 1e-6, f'rstd_k diff={diff_rstdk:.6e}'


@pytest.mark.parametrize('params', TEST_PARAMS, ids=_make_id)
def test_engram_gate_fwd_no_save(params):
    """CUDA fwd with save_for_backward=False returns None intermediates."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    n, hc, hid = params
    x, k, v, wh, we, wf = _gen_inputs(n, hc, hid, seed=999 - params[0])

    out_cuda, dot_c, gate_c, rstd_x_c, rstd_k_c = engram_gate_fwd(
        x, k, v, wf, eps=1e-6, clamp_value=1e-6, save_for_backward=False)

    assert out_cuda.shape == (n, hc, hid)
    assert dot_c is None
    assert gate_c is None
    assert rstd_x_c is None
    assert rstd_k_c is None


@pytest.mark.parametrize('params', TEST_PARAMS, ids=_make_id)
def test_engram_gate_fwd_inference_mode_consistency(params):
    """Output computed with save_for_backward=True and =False must match."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    n, hc, hid = params
    x, k, v, wh, we, wf = _gen_inputs(n, hc, hid, seed=params[0] * 2 + 11)

    out_t, _, _, _, _ = engram_gate_fwd(
        x.clone(), k.clone(), v.clone(), wf,
        eps=1e-6, clamp_value=1e-6, save_for_backward=True)
    out_f, _, _, _, _ = engram_gate_fwd(
        x.clone(), k.clone(), v.clone(), wf,
        eps=1e-6, clamp_value=1e-6, save_for_backward=False)

    assert_equal(out_t, out_f)


# ---------------------------------------------------------------------------
# Input validation tests
# ---------------------------------------------------------------------------

def test_engram_gate_fwd_cuda_invalid_device():
    """CUDA kernel rejects non-CUDA inputs."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    x = torch.randn(4, 4, 4096, dtype=torch.bfloat16, device='cpu')
    k = torch.randn(4, 4, 4096, dtype=torch.bfloat16, device='cpu')
    v = torch.randn(4, 4096, dtype=torch.bfloat16, device='cpu')
    wf = torch.randn(4, 4096, dtype=torch.float32, device='cpu')
    with pytest.raises(Exception):
        engram_gate_fwd(x, k, v, wf, eps=1e-6, clamp_value=1e-6)


def test_engram_gate_fwd_cuda_invalid_dtype():
    """CUDA kernel rejects non-bfloat16 inputs."""
    if not CUDA_AVAILABLE:
        pytest.skip('CUDA extension not available')

    x = torch.randn(4, 4, 4096, dtype=torch.float32, device='cuda')
    k = torch.randn(4, 4, 4096, dtype=torch.float32, device='cuda')
    v = torch.randn(4, 4096, dtype=torch.float32, device='cuda')
    wf = torch.randn(4, 4096, dtype=torch.float32, device='cuda')
    with pytest.raises(Exception):
        engram_gate_fwd(x, k, v, wf, eps=1e-6, clamp_value=1e-6)
