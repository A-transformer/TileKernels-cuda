"""
CUDA kernels for Engram Gate forward and backward passes.
"""
from tile_kernels.config import get_num_sms
from .engram_fused_weight_kernel import _load_cuda_module


def engram_gate_fwd(hidden_states, k, v, weight_fused, eps, clamp_value,
                    save_for_backward=True):
    """Engram gate forward pass.

    Args:
        hidden_states: Input of shape (num_tokens, hc_mult, hidden_size), bfloat16.
        k: Key embeddings of shape (num_tokens, hc_mult, hidden_size), bfloat16.
        v: Value embeddings of shape (num_tokens, hidden_size), bfloat16.
        weight_fused: Fused RMSNorm weight (weight_hidden * weight_embed),
            shape (hc_mult, hidden_size), float32.
        eps: Epsilon for RMSNorm numerical stability.
        clamp_value: Clamp threshold for signed-sqrt gate activation.
        save_for_backward: If True, saves dot/gate_score/rstd_x/rstd_k for backward.
            If False, returns None for those intermediates (inference mode).

    Returns:
        tuple: (output, dot, gate_score, rstd_x, rstd_k).
            When save_for_backward=False, dot/gate_score/rstd_x/rstd_k are None.
    """
    mod = _load_cuda_module()
    return tuple(mod.engram_gate_fwd(
        hidden_states, k, v, weight_fused,
        float(eps), float(clamp_value), bool(save_for_backward),
    ))


def engram_gate_bwd(grad_out, hidden_states, k, v, weight_fused,
                    dot, gate_score, rstd_x, rstd_k, clamp_value):
    """Engram gate backward: computes grad_hidden_states, grad_k, grad_v, grad_w_partial.

    Args:
        grad_out: Gradient of output, shape (num_tokens, hc_mult, hidden_size), bfloat16.
        hidden_states: Original input from forward, shape (num_tokens, hc_mult, hidden_size), bfloat16.
        k: Original key embeddings from forward, shape (num_tokens, hc_mult, hidden_size), bfloat16.
        v: Original value embeddings from forward, shape (num_tokens, hidden_size), bfloat16.
        weight_fused: Fused RMSNorm weight, shape (hc_mult, hidden_size), float32.
        dot: Saved raw_dot from forward (un-normalized), shape (num_tokens, hc_mult), float32.
        gate_score: Saved gate scores from forward, shape (num_tokens, hc_mult), float32.
        rstd_x: Saved reciprocal std of x from forward, shape (num_tokens, hc_mult), float32.
        rstd_k: Saved reciprocal std of k from forward, shape (num_tokens, hc_mult), float32.
        clamp_value: Clamp threshold for signed-sqrt gate activation.

    Returns:
        tuple: (grad_hidden_states, grad_k, grad_v, grad_w_partial).
            grad_w_partial has shape (num_persistent_blocks, hc_mult, hidden_size)
            and needs further reduction via grad_w_reduce.
    """
    mod = _load_cuda_module()
    num_persistent_blocks = get_num_sms()
    return tuple(mod.engram_gate_bwd(
        grad_out, hidden_states, k, v, weight_fused,
        dot, gate_score, rstd_x, rstd_k,
        float(clamp_value), int(num_persistent_blocks),
    ))
