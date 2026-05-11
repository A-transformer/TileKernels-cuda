"""
Milestone 6 integration tests — full Engram CUDA stack.

Validates the contracts between the CUDA kernels delivered in Phases 1-5:

  Test A: gate_fwd CUDA  -> gate_bwd CUDA   end-to-end
  Test B: gate_bwd CUDA  -> grad_w_reduce CUDA linkage (reference fwd inputs)
  Test C: full CUDA gate stack (fwd -> bwd -> grad_w_reduce), end-to-end
  Test D: fused_weight CUDA -> gate_fwd CUDA consistency

All tests go through the public dispatchers; the dispatchers themselves are
CUDA-first with TileLang fallback. We skip when CUDA is not available; we do
NOT depend on TileLang availability.
"""
import os
import pytest
import torch

os.environ['TILELANG_PRINT_ON_COMPILATION'] = '0'

from tile_kernels.engram import (
    fused_weight,
    engram_gate_fwd,
    engram_gate_bwd,
    grad_w_reduce,
)
from tile_kernels.engram.engram_gate_kernel import _load_cuda_module as _load_cuda_fwd_module
from tile_kernels.engram.engram_gate_kernel import _load_cuda_bwd_module
from tile_kernels.engram.engram_grad_w_reduce_kernel import _load_cuda_module as _load_grw_module
from tile_kernels.engram.engram_fused_weight_kernel import _load_cuda_module as _load_fw_module
from tile_kernels.torch.engram import engram_gate_ref
from tile_kernels.testing.numeric import calc_diff


CUDA_OK = (
    torch.cuda.is_available()
    and _load_cuda_fwd_module() is not None
    and _load_cuda_bwd_module() is not None
    and _load_grw_module()      is not None
    and _load_fw_module()       is not None
)


SHAPES_SMALL_MEDIUM = [
    (32,   4, 1024),
    (4001, 4, 2048),
]


def _make_id(p):
    n, h, d = p
    return f'n{n}_h{h}_d{d}'


def _gen_data(num_tokens, hc_mult, hidden_size, seed=0):
    """Deterministic test data on CUDA."""
    g = torch.Generator(device='cuda').manual_seed(seed)
    x  = torch.randn(num_tokens, hc_mult, hidden_size, dtype=torch.bfloat16, device='cuda', generator=g)
    k  = torch.randn(num_tokens, hc_mult, hidden_size, dtype=torch.bfloat16, device='cuda', generator=g)
    v  = torch.randn(num_tokens, hidden_size,          dtype=torch.bfloat16, device='cuda', generator=g)
    wh = torch.randn(hc_mult,    hidden_size,          dtype=torch.bfloat16, device='cuda', generator=g)
    we = torch.randn(hc_mult,    hidden_size,          dtype=torch.bfloat16, device='cuda', generator=g)
    go = torch.randn(num_tokens, hc_mult, hidden_size, dtype=torch.bfloat16, device='cuda', generator=g)
    eps = 1e-20
    clamp_value = 1e-6
    return x, k, v, wh, we, go, eps, clamp_value


def _autograd_reference(x, k, v, wh, we, go, eps, clamp_value):
    """Run reference fwd + autograd bwd. Returns the saved fwd intermediates
    and the autograd gradients of x, k, v, wh, we."""
    x_ref  = x.clone().detach().requires_grad_(True)
    k_ref  = k.clone().detach().requires_grad_(True)
    v_ref  = v.clone().detach().requires_grad_(True)
    wh_ref = wh.float().clone().detach().requires_grad_(True)
    we_ref = we.float().clone().detach().requires_grad_(True)
    out_ref, dot_ref, gate_ref, rstdx_ref, rstdk_ref = engram_gate_ref(
        x_ref, k_ref, v_ref, wh_ref, we_ref, clamp_value, eps, save_for_backward=True,
    )
    out_ref.backward(go)
    return {
        'dot':   dot_ref.detach(),
        'gate':  gate_ref.detach(),
        'rstdx': rstdx_ref.detach(),
        'rstdk': rstdk_ref.detach(),
        'gx':    x_ref.grad,
        'gk':    k_ref.grad,
        'gv':    v_ref.grad,
        'gwh':   wh_ref.grad,
        'gwe':   we_ref.grad,
    }


# ===========================================================================
# Test A: gate_fwd CUDA -> gate_bwd CUDA end-to-end
# ===========================================================================

@pytest.mark.parametrize('params', SHAPES_SMALL_MEDIUM, ids=_make_id)
def test_A_gate_fwd_cuda_to_gate_bwd_cuda(params):
    """CUDA fwd's saved intermediates feed CUDA bwd directly.

    Compares grad_x, grad_k, grad_v and the recomposed grad_wh / grad_we
    against PyTorch autograd. Reports measured calc_diff for visibility.

    Tolerance note (Test A / Test C):
      CUDA fwd's saved tensors (dot / gate_score / rstd_x / rstd_k) match the
      PyTorch reference within ~2e-10 cosine-distance, but those ULP-level
      shifts get amplified in the bwd because grad_k = dldg_r * (x*w - k*dot_k)
      is a near-cancellation of two similarly-sized terms. The bwd CUDA kernel
      itself is independently verified to be tight (Test B and Phase 5 use
      reference-saved tensors and pass calc_diff < 1e-8 by a wide margin);
      what we measure here is the *full-stack* fwd→bwd contract, where the
      grad_k differential dominates the residual. Hence the full-stack
      tolerances below are loosened relative to Test B / D.
    """
    if not CUDA_OK:
        pytest.skip('CUDA extensions not available')

    n, h, d = params
    x, k, v, wh, we, go, eps, cv = _gen_data(n, h, d, seed=10_000 + n + h * 17 + d)
    wf = fused_weight(wh, we)  # public API → CUDA

    # CUDA fwd produces its own saved tensors
    _, dot_c, gate_c, rstdx_c, rstdk_c = engram_gate_fwd(
        x, k, v, wf, eps, cv, save_for_backward=True,
    )
    # CUDA bwd consumes those CUDA-fwd-saved tensors
    grad_x, grad_k, grad_v, grad_w_partial = engram_gate_bwd(
        go, x, k, v, wf, dot_c, gate_c, rstdx_c, rstdk_c, cv,
    )

    # Autograd reference (independent of CUDA path)
    ref = _autograd_reference(x, k, v, wh, we, go, eps, cv)

    grad_w_fused = grad_w_partial.sum(0)
    grad_wh = grad_w_fused * we.float()
    grad_we = grad_w_fused * wh.float()

    d_x  = calc_diff(grad_x,  ref['gx'] ).item()
    d_k  = calc_diff(grad_k,  ref['gk'] ).item()
    d_v  = calc_diff(grad_v,  ref['gv'] ).item()
    d_wh = calc_diff(grad_wh, ref['gwh']).item()
    d_we = calc_diff(grad_we, ref['gwe']).item()

    measured = (
        f'\nMeasured calc_diff (Test A {params}):'
        f'\n  grad_x  = {d_x :.6e}'
        f'\n  grad_k  = {d_k :.6e}'
        f'\n  grad_v  = {d_v :.6e}'
        f'\n  grad_wh = {d_wh:.6e}'
        f'\n  grad_we = {d_we:.6e}'
    )
    # Full-stack tolerances (see docstring for amplification reasoning).
    assert d_x  < 1e-6, f'grad_x mismatch{measured}'
    assert d_k  < 1e-6, f'grad_k mismatch{measured}'
    assert d_v  < 1e-7, f'grad_v mismatch{measured}'
    assert d_wh < 1e-6, f'grad_wh mismatch{measured}'
    assert d_we < 1e-6, f'grad_we mismatch{measured}'


# ===========================================================================
# Test B: gate_bwd CUDA -> grad_w_reduce CUDA linkage
# ===========================================================================

@pytest.mark.parametrize('params', SHAPES_SMALL_MEDIUM, ids=_make_id)
def test_B_gate_bwd_cuda_to_grad_w_reduce_cuda(params):
    """grad_w_reduce CUDA correctly consumes grad_w_partial produced by bwd CUDA.

    Uses REFERENCE fwd saved tensors as bwd inputs, isolating the
    bwd → grad_w_reduce linkage from any fwd-vs-reference noise.
    """
    if not CUDA_OK:
        pytest.skip('CUDA extensions not available')

    n, h, d = params
    x, k, v, wh, we, go, eps, cv = _gen_data(n, h, d, seed=20_000 + n + h * 17 + d)
    wf = fused_weight(wh, we)

    # Reference saved tensors (autograd) drive the bwd
    ref = _autograd_reference(x, k, v, wh, we, go, eps, cv)
    _, _, _, grad_w_partial = engram_gate_bwd(
        go, x, k, v, wf,
        ref['dot'], ref['gate'], ref['rstdx'], ref['rstdk'], cv,
    )

    # grad_w_reduce accumulates in-place — must zero-init.
    grad_wh_acc = torch.zeros(h, d, dtype=torch.float32, device='cuda')
    grad_we_acc = torch.zeros(h, d, dtype=torch.float32, device='cuda')
    grad_w_reduce(grad_w_partial, wh, we, grad_wh_acc, grad_we_acc)

    d_wh = calc_diff(grad_wh_acc, ref['gwh']).item()
    d_we = calc_diff(grad_we_acc, ref['gwe']).item()

    measured = (
        f'\nMeasured calc_diff (Test B {params}):'
        f'\n  grad_wh = {d_wh:.6e}'
        f'\n  grad_we = {d_we:.6e}'
    )
    assert d_wh < 1e-8, f'grad_wh mismatch{measured}'
    assert d_we < 1e-8, f'grad_we mismatch{measured}'


# ===========================================================================
# Test C: full CUDA gate stack (fwd -> bwd -> grad_w_reduce)
# ===========================================================================

@pytest.mark.parametrize('params', SHAPES_SMALL_MEDIUM, ids=_make_id)
def test_C_full_cuda_gate_stack(params):
    """fwd CUDA saved tensors → bwd CUDA → grad_w_reduce CUDA, end-to-end.

    Same full-stack amplification dynamics as Test A apply here — CUDA-fwd
    saved tensors feed CUDA bwd, and ULP-level fwd deviations are amplified
    by the bwd's grad_k near-cancellation. See Test A docstring for detail.
    """
    if not CUDA_OK:
        pytest.skip('CUDA extensions not available')

    n, h, d = params
    x, k, v, wh, we, go, eps, cv = _gen_data(n, h, d, seed=30_000 + n + h * 17 + d)
    wf = fused_weight(wh, we)

    _, dot_c, gate_c, rstdx_c, rstdk_c = engram_gate_fwd(
        x, k, v, wf, eps, cv, save_for_backward=True,
    )
    grad_x, grad_k, grad_v, grad_w_partial = engram_gate_bwd(
        go, x, k, v, wf, dot_c, gate_c, rstdx_c, rstdk_c, cv,
    )

    grad_wh_acc = torch.zeros(h, d, dtype=torch.float32, device='cuda')
    grad_we_acc = torch.zeros(h, d, dtype=torch.float32, device='cuda')
    grad_w_reduce(grad_w_partial, wh, we, grad_wh_acc, grad_we_acc)

    ref = _autograd_reference(x, k, v, wh, we, go, eps, cv)

    d_x  = calc_diff(grad_x,       ref['gx'] ).item()
    d_k  = calc_diff(grad_k,       ref['gk'] ).item()
    d_v  = calc_diff(grad_v,       ref['gv'] ).item()
    d_wh = calc_diff(grad_wh_acc,  ref['gwh']).item()
    d_we = calc_diff(grad_we_acc,  ref['gwe']).item()

    measured = (
        f'\nMeasured calc_diff (Test C {params}):'
        f'\n  grad_x  = {d_x :.6e}'
        f'\n  grad_k  = {d_k :.6e}'
        f'\n  grad_v  = {d_v :.6e}'
        f'\n  grad_wh = {d_wh:.6e}'
        f'\n  grad_we = {d_we:.6e}'
    )
    # Full-stack tolerances (see Test A docstring for amplification reasoning).
    assert d_x  < 1e-6, f'grad_x mismatch{measured}'
    assert d_k  < 1e-6, f'grad_k mismatch{measured}'
    assert d_v  < 1e-7, f'grad_v mismatch{measured}'
    assert d_wh < 1e-6, f'grad_wh mismatch{measured}'
    assert d_we < 1e-6, f'grad_we mismatch{measured}'


# ===========================================================================
# Test D: fused_weight CUDA -> gate_fwd CUDA consistency
# ===========================================================================

@pytest.mark.parametrize('params', SHAPES_SMALL_MEDIUM, ids=_make_id)
def test_D_fused_weight_to_gate_fwd_consistency(params):
    """The fp32 weight_fused produced by fused_weight CUDA is consumable by
    gate_fwd CUDA, and the gate_fwd output matches the PyTorch reference
    (which internally uses wh and we separately, not the precomputed
    fused weight)."""
    if not CUDA_OK:
        pytest.skip('CUDA extensions not available')

    n, h, d = params
    x, k, v, wh, we, _go, eps, cv = _gen_data(n, h, d, seed=40_000 + n + h * 17 + d)

    # Stage 1: fused_weight via public dispatcher (CUDA).
    wf_cuda = fused_weight(wh, we)
    assert wf_cuda.dtype == torch.float32
    assert wf_cuda.shape == (h, d)

    # Stage 2: gate_fwd CUDA consumes wf_cuda.
    out, dot, gate, rstdx, rstdk = engram_gate_fwd(
        x, k, v, wf_cuda, eps, cv, save_for_backward=True,
    )

    # Reference computes wh / we separately (not via fused_weight).
    out_r, dot_r, gate_r, rstdx_r, rstdk_r = engram_gate_ref(
        x, k, v, wh, we, cv, eps, save_for_backward=True,
    )

    d_out  = calc_diff(out,   out_r ).item()
    d_dot  = calc_diff(dot,   dot_r ).item()
    d_gate = calc_diff(gate,  gate_r).item()
    d_rx   = calc_diff(rstdx, rstdx_r).item()
    d_rk   = calc_diff(rstdk, rstdk_r).item()

    measured = (
        f'\nMeasured calc_diff (Test D {params}):'
        f'\n  output     = {d_out :.6e}'
        f'\n  dot        = {d_dot :.6e}'
        f'\n  gate_score = {d_gate:.6e}'
        f'\n  rstd_x     = {d_rx  :.6e}'
        f'\n  rstd_k     = {d_rk  :.6e}'
    )
    assert d_out  < 2e-10, f'output mismatch{measured}'
    assert d_dot  < 2e-10, f'dot mismatch{measured}'
    assert d_gate < 2e-10, f'gate_score mismatch{measured}'
    assert d_rx   < 2e-10, f'rstd_x mismatch{measured}'
    assert d_rk   < 2e-10, f'rstd_k mismatch{measured}'
