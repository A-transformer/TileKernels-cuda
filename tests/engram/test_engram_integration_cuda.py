"""
Integration tests — full Engram CUDA stack.

Validates the contracts between the CUDA kernels:

  Test A: gate_fwd CUDA  -> gate_bwd CUDA   end-to-end
  Test B: gate_bwd CUDA  -> grad_w_reduce CUDA linkage
  Test C: full CUDA gate stack (fwd -> bwd -> grad_w_reduce), end-to-end
  Test D: fused_weight CUDA -> gate_fwd CUDA consistency
"""
import pytest
import torch


from tile_kernels.engram import (
    fused_weight,
    engram_gate_fwd,
    engram_gate_bwd,
    grad_w_reduce,
)
from tile_kernels.engram.engram_fused_weight_kernel import _load_cuda_module
from tile_kernels.torch.engram import engram_gate_ref
from tile_kernels.testing.numeric import calc_diff


try:
    _mod = _load_cuda_module()
    CUDA_OK = torch.cuda.is_available() and _mod is not None
except Exception:
    CUDA_OK = False


SHAPES_SMALL_MEDIUM = [
    (32,   4, 1024),
    (4001, 4, 2048),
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
    return x, k, v, wh, we


# ---------------------------------------------------------------------------
# Test A: fwd -> bwd end-to-end
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('shape', SHAPES_SMALL_MEDIUM, ids=_make_id)
def test_a_fwd_to_bwd_e2e(shape):
    if not CUDA_OK:
        pytest.skip('CUDA extension not available')

    n, hc, hid = shape
    x, kf, vf, wh, we = _gen_data(n, hc, hid, seed=shape[0] * 7 + 1)
    wf = fused_weight(wh, we)

    out_cuda, dot, gate, rstd_x, rstd_k = engram_gate_fwd(
        x, kf, vf, wf, eps=1e-6, clamp_value=1e-6, save_for_backward=True)

    grad_out = torch.randn_like(out_cuda, generator=torch.Generator(device='cuda').manual_seed(77))
    grad_x, grad_k, grad_v, grad_w_partial = engram_gate_bwd(
        grad_out, x, kf, vf, wf,
        dot, gate, rstd_x, rstd_k, clamp_value=1e-6)

    assert grad_x.shape == x.shape
    assert grad_k.shape == kf.shape
    assert grad_v.shape == vf.shape
    assert grad_w_partial.shape[1:] == (hc, hid)


# ---------------------------------------------------------------------------
# Test B: bwd -> grad_w_reduce linkage
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('shape', SHAPES_SMALL_MEDIUM, ids=_make_id)
def test_b_bwd_to_grad_w_reduce(shape):
    if not CUDA_OK:
        pytest.skip('CUDA extension not available')

    n, hc, hid = shape
    x, kf, vf, wh, we = _gen_data(n, hc, hid, seed=shape[1] * 23 + 2)
    wf = fused_weight(wh, we)

    out, dot, gate, rstd_x, rstd_k = engram_gate_fwd(
        x, kf, vf, wf, eps=1e-6, clamp_value=1e-6, save_for_backward=True)

    grad_out = torch.randn_like(out, generator=torch.Generator(device='cuda').manual_seed(42))
    grad_x, grad_k, grad_v, grad_w_partial = engram_gate_bwd(
        grad_out, x, kf, vf, wf,
        dot, gate, rstd_x, rstd_k, clamp_value=1e-6)

    grad_wh = torch.zeros_like(wh, dtype=torch.float32)
    grad_we = torch.zeros_like(we, dtype=torch.float32)
    grad_w_reduce(grad_w_partial, wh, we, grad_wh, grad_we)

    # Sanity: outputs should be non-zero
    assert grad_wh.abs().sum().item() > 0
    assert grad_we.abs().sum().item() > 0


# ---------------------------------------------------------------------------
# Test C: full stack (fwd -> bwd -> grad_w_reduce) end-to-end
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('shape', SHAPES_SMALL_MEDIUM, ids=_make_id)
def test_c_full_stack_e2e(shape):
    if not CUDA_OK:
        pytest.skip('CUDA extension not available')

    n, hc, hid = shape
    x, kf, vf, wh, we = _gen_data(n, hc, hid, seed=shape[0] * 11 + 3)
    wf = fused_weight(wh, we)

    out, dot, gate, rstd_x, rstd_k = engram_gate_fwd(
        x, kf, vf, wf, eps=1e-6, clamp_value=1e-6, save_for_backward=True)

    grad_out = torch.randn_like(out, generator=torch.Generator(device='cuda').manual_seed(13))
    grad_x, grad_k, grad_v, grad_w_partial = engram_gate_bwd(
        grad_out, x, kf, vf, wf,
        dot, gate, rstd_x, rstd_k, clamp_value=1e-6)

    grad_wh_cuda = torch.zeros_like(wh, dtype=torch.float32)
    grad_we_cuda = torch.zeros_like(we, dtype=torch.float32)
    grad_w_reduce(grad_w_partial, wh, we, grad_wh_cuda, grad_we_cuda)

    # Compare against autograd through the reference fwd
    x_ref = x.detach().clone().requires_grad_()
    k_ref = kf.detach().clone().requires_grad_()
    v_ref = vf.detach().clone().requires_grad_()
    wh_ref = wh.detach().clone().requires_grad_()
    we_ref = we.detach().clone().requires_grad_()

    out_ref, _, _, _, _ = engram_gate_ref(
        x_ref, k_ref, v_ref, wh_ref, we_ref,
        clamp_value=1e-6, eps=1e-6, save_for_backward=True,
    )
    # Use the SAME upstream gradient that drove the CUDA path so the two
    # backward paths are computing dL/d(params) of the same scalar loss.
    out_ref.backward(grad_out)

    diff_wh = calc_diff(grad_wh_cuda, wh_ref.grad)
    assert diff_wh < 1e-4, f'Full stack grad_wh mismatch: diff={diff_wh:.6e}'

    diff_we = calc_diff(grad_we_cuda, we_ref.grad)
    assert diff_we < 1e-4, f'Full stack grad_we mismatch: diff={diff_we:.6e}'


# ---------------------------------------------------------------------------
# Test D: fused_weight -> gate_fwd consistency
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('shape', SHAPES_SMALL_MEDIUM, ids=_make_id)
def test_d_fused_weight_to_gate_fwd(shape):
    if not CUDA_OK:
        pytest.skip('CUDA extension not available')

    n, hc, hid = shape
    x, kf, vf, wh, we = _gen_data(n, hc, hid, seed=shape[1] * 29 + 4)
    wf = fused_weight(wh, we)

    out, _, _, _, _ = engram_gate_fwd(
        x, kf, vf, wf, eps=1e-6, clamp_value=1e-6, save_for_backward=False)

    # Reference forward (save_for_backward=False returns the output tensor only)
    out_ref = engram_gate_ref(
        x, kf, vf, wh, we, clamp_value=1e-6, eps=1e-6, save_for_backward=False)

    diff = calc_diff(out, out_ref)
    assert diff < 1e-6, f'fused_weight -> gate_fwd mismatch: diff={diff:.6e}'


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def randn_like(t):
    return torch.randn_like(t, generator=torch.Generator(device=t.device).manual_seed(1234))
