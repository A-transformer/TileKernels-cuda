"""
CUDA kernel for n-gram hash embedding index computation.
"""
from .engram_fused_weight_kernel import _load_cuda_module


def engram_hash(ngram_token_ids, multipliers, vocab_sizes, offsets):
    """Compute n-gram hash embedding indices.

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
    mod = _load_cuda_module()
    return mod.engram_hash(ngram_token_ids, multipliers, vocab_sizes, offsets)
