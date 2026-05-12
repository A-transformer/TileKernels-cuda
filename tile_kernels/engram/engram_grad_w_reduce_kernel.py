"""
CUDA kernel for gradient reduction over persistent blocks, fused with weight multiply.
"""
from .engram_fused_weight_kernel import _load_cuda_module


def grad_w_reduce(grad_w_partial, weight_hidden, weight_embed,
                  grad_weight_hidden, grad_weight_embed):
    """Reduce grad_w_partial over persistent blocks, fused with weight multiply.

    Accumulates into grad_weight_hidden / grad_weight_embed in-place.

    Args:
        grad_w_partial: Partial weight gradients, shape (num_persistent_blocks, hc_mult, hidden_size), float32.
        weight_hidden: RMSNorm weight for hidden states, shape (hc_mult, hidden_size), bfloat16.
        weight_embed: RMSNorm weight for key embeddings, shape (hc_mult, hidden_size), bfloat16.
        grad_weight_hidden: Accumulated gradient for weight_hidden, shape (hc_mult, hidden_size), float32. Modified in-place.
        grad_weight_embed: Accumulated gradient for weight_embed, shape (hc_mult, hidden_size), float32. Modified in-place.
    """
    mod = _load_cuda_module()
    mod.engram_grad_w_reduce(
        grad_w_partial, weight_hidden, weight_embed,
        grad_weight_hidden, grad_weight_embed,
    )
