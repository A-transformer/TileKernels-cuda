import os

import torch
import tilelang
from tilelang import language as T


# ---------------------------------------------------------------------------
# TileLang kernel (original implementation, always available)
# ---------------------------------------------------------------------------

@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    },
)
def get_engram_fused_weight_kernel(hidden_size: int, hc_mult: int):
    """Elementwise bf16 x bf16 -> fp32 for weight_hidden * weight_embed."""
    threads = 32
    vec_size = 8
    blk_d = threads * vec_size
    assert hidden_size % blk_d == 0
    num_blk = hidden_size // blk_d

    @T.prim_func
    def engram_fused_weight_kernel(
        weight_hidden: T.Tensor[(hc_mult, hidden_size), T.bfloat16],
        weight_embed: T.Tensor[(hc_mult, hidden_size), T.bfloat16],
        weight_fused: T.Tensor[(hc_mult, hidden_size), T.float],
    ):
        with T.Kernel(hc_mult, num_blk, threads=threads) as (pid_h, pid_b):
            tid = T.get_thread_binding()
            a_local = T.alloc_local((vec_size,), T.float)
            b_local = T.alloc_local((vec_size,), T.float)
            for i_k in T.vectorized(vec_size):
                a_local[i_k] = weight_hidden[pid_h, pid_b * blk_d + tid * vec_size + i_k]
                b_local[i_k] = weight_embed[pid_h, pid_b * blk_d + tid * vec_size + i_k]
            for i_k in T.vectorized(vec_size):
                weight_fused[pid_h, pid_b * blk_d + tid * vec_size + i_k] = a_local[i_k] * b_local[i_k]

    return engram_fused_weight_kernel


def _fused_weight_tilelang(weight_hidden, weight_embed):
    """TileLang implementation."""
    hc_mult, hidden_size = weight_hidden.shape
    hidden_size_aligned = hidden_size
    assert hidden_size_aligned % 256 == 0, (
        f'_fused_weight_tilelang requires hidden_size divisible by 256, got {hidden_size}'
    )

    kernel = get_engram_fused_weight_kernel(hidden_size_aligned, hc_mult)
    if int(os.getenv('TK_PRINT_KERNEL_SOURCE', 0)):
        print(kernel.get_kernel_source())

    weight_fused = torch.empty(hc_mult, hidden_size, dtype=torch.float32, device=weight_hidden.device)
    kernel(weight_hidden, weight_embed, weight_fused)
    return weight_fused


# ---------------------------------------------------------------------------
# CUDA extension (JIT-compiled, optional)
# ---------------------------------------------------------------------------

_cuda_module = None


def _load_cuda_module():
    """Attempt to JIT-compile and load the CUDA extension.

    Returns the module on success, or None if CUDA is unavailable.
    The result is cached so the JIT compilation happens only once.
    """
    global _cuda_module
    if _cuda_module is not None:
        return _cuda_module  # already loaded (success or failure)

    try:
        import torch.utils.cpp_extension as ext

        csrc_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'csrc', 'engram')
        csrc_dir = os.path.abspath(csrc_dir)

        sources = [
            os.path.join(csrc_dir, 'fused_weight.cu'),
            os.path.join(csrc_dir, 'bindings.cpp'),
        ]

        # Verify sources exist
        for s in sources:
            if not os.path.isfile(s):
                raise FileNotFoundError(f'Missing source: {s}')

        _cuda_module = ext.load(
            name='_cuda_engram',
            sources=sources,
            extra_cflags=[],
            extra_cuda_cflags=['-O3', '--use_fast_math'],
            verbose=False,
        )
        return _cuda_module
    except Exception as e:
        _cuda_module = False  # mark as failed, don't retry
        if int(os.getenv('TK_CUDA_DEBUG', 0)):
            import sys
            print(f'[TileKernels] CUDA extension not loaded: {e}', file=sys.stderr)
        return None


def _fused_weight_cuda(weight_hidden, weight_embed):
    """CUDA implementation via JIT-compiled extension."""
    mod = _load_cuda_module()
    if mod is None:
        raise RuntimeError('CUDA extension is not available')
    return mod.fused_weight(weight_hidden, weight_embed)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def fused_weight(weight_hidden: torch.Tensor, weight_embed: torch.Tensor) -> torch.Tensor:
    """Compute weight_hidden * weight_embed in fp32.

    Uses the CUDA extension if available; otherwise falls back to TileLang.

    Args:
        weight_hidden: Shape (hc_mult, hidden_size), bfloat16.
        weight_embed: Shape (hc_mult, hidden_size), bfloat16.

    Returns:
        weight_fused: Shape (hc_mult, hidden_size), float32.
    """
    # Prefer CUDA extension if available
    if _load_cuda_module() is not None:
        return _fused_weight_cuda(weight_hidden, weight_embed)

    # Fall back to TileLang
    return _fused_weight_tilelang(weight_hidden, weight_embed)
