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
        tilelang.PassConfigKey.TL_DISABLE_VECTORIZE_256: True,
    },
)
def get_engram_hash_kernel(
    max_ngram_size: int = 3,
    num_ngram_layers: int = 2,
    num_embed_table_per_ngram: int = 8,
):
    num_tokens = T.dynamic('num_tokens')
    threads = 32
    blk_m = threads
    num_out_cols = (max_ngram_size - 1) * num_embed_table_per_ngram

    @T.prim_func
    def engram_hash_kernel(
        ngram_token_ids: T.Tensor[(num_tokens, max_ngram_size), T.int32],
        multipliers: T.Tensor[(num_ngram_layers, max_ngram_size), T.int64],
        vocab_sizes: T.Tensor[(num_ngram_layers, max_ngram_size - 1, num_embed_table_per_ngram), T.int32],
        offsets: T.Tensor[(num_ngram_layers, num_out_cols), T.int32],
        output: T.Tensor[(num_ngram_layers, num_tokens, num_out_cols), T.int32],
    ):
        with T.Kernel(num_ngram_layers, T.ceildiv(num_tokens, blk_m), threads=threads) as (pid_h, pid_s):
            tid = T.get_thread_binding()
            token_idx = pid_s * blk_m + tid
            if token_idx >= num_tokens:
                T.thread_return()
            x_local = T.alloc_local((max_ngram_size,), T.int32)
            multipliers_local = T.alloc_local((max_ngram_size,), T.int64)
            vocab_sizes_local = T.alloc_local((max_ngram_size - 1, num_embed_table_per_ngram), T.int32)
            offsets_local = T.alloc_local((num_out_cols,), T.int32)
            output_local = T.alloc_local((num_out_cols,), T.int32)
            hash_local = T.alloc_var(T.int64)

            T.copy(multipliers[pid_h, :], multipliers_local)
            T.copy(vocab_sizes[pid_h, :, :], vocab_sizes_local)
            T.copy(offsets[pid_h, :], offsets_local)
            T.copy(ngram_token_ids[token_idx, :], x_local)

            hash_local = 0
            for ngram_idx in T.unroll(0, max_ngram_size):
                hash_local = T.bitwise_xor(
                    hash_local,
                    T.cast(x_local[ngram_idx], T.int64) * multipliers_local[ngram_idx],
                )
                if ngram_idx > 0:
                    for j in T.unroll(num_embed_table_per_ngram):
                        col = (ngram_idx - 1) * num_embed_table_per_ngram + j
                        output_local[col] = (hash_local % T.cast(vocab_sizes_local[ngram_idx - 1, j], T.int64)) + offsets_local[col]

            T.copy(output_local, output[pid_h, token_idx, :])

    return engram_hash_kernel


def _engram_hash_tilelang(
    ngram_token_ids: torch.Tensor,
    multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    """TileLang implementation."""
    num_tokens, max_ngram_size = ngram_token_ids.shape
    num_ngram_layers, _, num_embed_table_per_ngram = vocab_sizes.shape
    num_out_cols = (max_ngram_size - 1) * num_embed_table_per_ngram

    output = torch.empty((num_ngram_layers, num_tokens, num_out_cols), dtype=torch.int32, device=ngram_token_ids.device)

    kernel = get_engram_hash_kernel(max_ngram_size, num_ngram_layers, num_embed_table_per_ngram)
    if int(os.getenv('TK_PRINT_KERNEL_SOURCE', 0)):
        print(kernel.get_kernel_source())

    if num_tokens > 0:
        kernel(ngram_token_ids, multipliers, vocab_sizes, offsets, output)

    return output


# ---------------------------------------------------------------------------
# CUDA extension (JIT-compiled, optional)
# ---------------------------------------------------------------------------

_cuda_module = None


def _load_cuda_module():
    """Attempt to JIT-compile and load the engram_hash CUDA extension.

    The hash extension is compiled into its own module (`_cuda_engram_hash`),
    separate from the fused_weight extension, so that we can build hash.cu
    in isolation without disturbing the fused_weight build.
    """
    global _cuda_module
    if _cuda_module is not None:
        return _cuda_module if _cuda_module is not False else None

    try:
        import torch.utils.cpp_extension as ext

        csrc_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'csrc', 'engram')
        csrc_dir = os.path.abspath(csrc_dir)

        sources = [
            os.path.join(csrc_dir, 'hash.cu'),
            os.path.join(csrc_dir, 'bindings.cpp'),
        ]
        for s in sources:
            if not os.path.isfile(s):
                raise FileNotFoundError(f'Missing source: {s}')

        cflags = ['-DTK_DISABLE_FUSED_WEIGHT', '-DTK_ENABLE_ENGRAM_HASH']

        _cuda_module = ext.load(
            name='_cuda_engram_hash',
            sources=sources,
            extra_cflags=cflags,
            extra_cuda_cflags=['-O3'] + cflags,
            verbose=False,
        )
        return _cuda_module
    except Exception as e:
        _cuda_module = False
        if int(os.getenv('TK_CUDA_DEBUG', 0)):
            import sys
            print(f'[TileKernels] CUDA extension for engram_hash not loaded: {e}', file=sys.stderr)
        return None


def _engram_hash_cuda(
    ngram_token_ids: torch.Tensor,
    multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    """CUDA implementation via JIT-compiled extension."""
    mod = _load_cuda_module()
    if mod is None:
        raise RuntimeError('CUDA extension is not available')
    return mod.engram_hash(ngram_token_ids, multipliers, vocab_sizes, offsets)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def engram_hash(
    ngram_token_ids: torch.Tensor,
    multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    """Compute n-gram hash embedding indices.

    Uses the CUDA extension if available; otherwise falls back to TileLang.

    Args:
        ngram_token_ids: N-gram token IDs, shape (num_tokens, max_ngram_size), int32.
        multipliers: Per-layer hash multipliers, shape (num_ngram_layers, max_ngram_size), int64.
        vocab_sizes: Per-layer embedding table sizes,
            shape (num_ngram_layers, max_ngram_size - 1, num_embed_table_per_ngram), int32.
        offsets: Per-layer embedding table offsets,
            shape (num_ngram_layers, (max_ngram_size - 1) * num_embed_table_per_ngram), int32.

    Returns:
        Embedding indices, shape (num_ngram_layers, num_tokens, (max_ngram_size - 1) * num_embed_table_per_ngram), int32.
    """
    # Prefer CUDA extension if available
    if _load_cuda_module() is not None:
        return _engram_hash_cuda(ngram_token_ids, multipliers, vocab_sizes, offsets)

    # Fall back to TileLang
    return _engram_hash_tilelang(ngram_token_ids, multipliers, vocab_sizes, offsets)
