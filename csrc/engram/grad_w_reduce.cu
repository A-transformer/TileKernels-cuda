#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

// engram_grad_w_reduce_kernel: correctness-first scalar reduction.
//
// For each output element (h, d):
//   S[h, d] = sum_{b in [0, num_persistent_blocks)} grad_w_partial[b, h, d]
//   grad_weight_hidden[h, d] += S[h, d] * float(weight_embed [h, d])
//   grad_weight_embed [h, d] += S[h, d] * float(weight_hidden[h, d])
//
// One CUDA thread is exclusively responsible for one (h, d). The reduction
// over `num_persistent_blocks` is serial in-thread, so:
//   - no atomic adds, no cross-thread reduction
//   - bitwise-deterministic outputs
//   - in-place semantics are preserved (we only read+write each accumulator
//     element once, no copy)
__global__ void engram_grad_w_reduce_kernel(
    const float* __restrict__ grad_w_partial,         // (B, H, D)
    const __nv_bfloat16* __restrict__ weight_hidden,  // (H, D)
    const __nv_bfloat16* __restrict__ weight_embed,   // (H, D)
    float* __restrict__ grad_weight_hidden,           // (H, D), in-place
    float* __restrict__ grad_weight_embed,            // (H, D), in-place
    int num_persistent_blocks,
    int hc_mult,
    int hidden_size)
{
    int h = blockIdx.x;
    int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (h >= hc_mult || d >= hidden_size) {
        return;
    }

    const int64_t weight_idx = (int64_t)h * hidden_size + d;
    const int64_t partial_stride_block = (int64_t)hc_mult * hidden_size;
    const float* partial_col = grad_w_partial + (int64_t)h * hidden_size + d;

    float acc = 0.0f;
    for (int b = 0; b < num_persistent_blocks; ++b) {
        acc += partial_col[(int64_t)b * partial_stride_block];
    }

    float wh = __bfloat162float(weight_hidden[weight_idx]);
    float we = __bfloat162float(weight_embed[weight_idx]);

    grad_weight_hidden[weight_idx] = grad_weight_hidden[weight_idx] + acc * we;
    grad_weight_embed [weight_idx] = grad_weight_embed [weight_idx] + acc * wh;
}

void launch_engram_grad_w_reduce(
    const void* grad_w_partial,
    const void* weight_hidden,
    const void* weight_embed,
    void* grad_weight_hidden,
    void* grad_weight_embed,
    int num_persistent_blocks,
    int hc_mult,
    int hidden_size,
    cudaStream_t stream)
{
    if (hc_mult <= 0 || hidden_size <= 0) {
        return;
    }
    const int threads = 128;
    dim3 grid(hc_mult, (hidden_size + threads - 1) / threads, 1);
    dim3 block(threads, 1, 1);
    engram_grad_w_reduce_kernel<<<grid, block, 0, stream>>>(
        (const float*)grad_w_partial,
        (const __nv_bfloat16*)weight_hidden,
        (const __nv_bfloat16*)weight_embed,
        (float*)grad_weight_hidden,
        (float*)grad_weight_embed,
        num_persistent_blocks,
        hc_mult,
        hidden_size);
}
