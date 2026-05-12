"""
CUDA kernel for elementwise bf16 x bf16 -> fp32 weight fusion.

Computes: weight_fused[h, d] = float(weight_hidden[h, d]) * float(weight_embed[h, d])
"""
import os
import torch

# ---------------------------------------------------------------------------
# CUDA extension (JIT-compiled)
# ---------------------------------------------------------------------------

_cuda_module = None


def _load_cuda_module():
    """Load the full CUDA engram extension (all kernels)."""
    global _cuda_module
    if _cuda_module is not None:
        return _cuda_module

    # First try to find a pre-built extension (installed via setup.py)
    try:
        import tile_kernels._cuda_engram  # type: ignore[import-not-found]
        _cuda_module = tile_kernels._cuda_engram
        return _cuda_module
    except ImportError:
        pass

    # Fall back to JIT compilation
    try:
        import torch.utils.cpp_extension as ext

        csrc_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'csrc', 'engram')
        csrc_dir = os.path.abspath(csrc_dir)

        sources = [
            os.path.join(csrc_dir, 'fused_weight.cu'),
            os.path.join(csrc_dir, 'gate_fwd.cu'),
            os.path.join(csrc_dir, 'gate_bwd.cu'),
            os.path.join(csrc_dir, 'grad_w_reduce.cu'),
            os.path.join(csrc_dir, 'hash.cu'),
            os.path.join(csrc_dir, 'bindings.cpp'),
        ]
        for s in sources:
            if not os.path.isfile(s):
                raise FileNotFoundError(f'Missing source: {s}')

        # bindings.cpp registers each Python-callable wrapper behind
        # `#ifdef TK_ENABLE_*` macros so callers can opt into a subset of the
        # API. The unified `_cuda_engram` extension wants ALL of them; pass
        # every enabling macro to the host/device compiler.
        #
        # NOTE: --use_fast_math must NOT be added. It rewrites `expf`, `sqrtf`,
        # `rsqrtf`, etc. to lower-precision intrinsics, which breaks the gate
        # forward (sigmoid / RMSNorm) and gate backward (signed-sqrt derivative)
        # numerical contracts with the PyTorch reference.
        enable_macros = [
            '-DTK_ENABLE_ENGRAM_HASH',
            '-DTK_ENABLE_GRAD_W_REDUCE',
            '-DTK_ENABLE_GATE_FWD',
            '-DTK_ENABLE_GATE_BWD',
        ]

        _cuda_module = ext.load(
            name='_cuda_engram',
            sources=sources,
            extra_cflags=enable_macros,
            extra_cuda_cflags=['-O3'] + enable_macros,
            verbose=bool(int(os.getenv('TK_CUDA_VERBOSE', 0))),
        )
        return _cuda_module
    except Exception as e:
        raise ImportError(
            'Engram CUDA extension could not be loaded. '
            'This project requires a CUDA-capable PyTorch installation and nvcc.\n'
            f'Underlying error: {e}'
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def fused_weight(weight_hidden: torch.Tensor, weight_embed: torch.Tensor) -> torch.Tensor:
    """Compute weight_hidden * weight_embed in fp32.

    Args:
        weight_hidden: Shape (hc_mult, hidden_size), bfloat16.
        weight_embed: Shape (hc_mult, hidden_size), bfloat16.

    Returns:
        weight_fused: Shape (hc_mult, hidden_size), float32.
    """
    mod = _load_cuda_module()
    return mod.fused_weight(weight_hidden, weight_embed)
