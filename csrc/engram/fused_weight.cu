#include <cuda_runtime.h>
#include <cuda_bf16.h>

// fused_weight_kernel: elementwise bf16 x bf16 -> fp32
//   weight_fused[h, d] = float(weight_hidden[h, d]) * float(weight_embed[h, d])
//
// Correctness-first scalar kernel. One thread per element.
//
// Note: previous vec4/float4 paths reinterpreted bf16 input memory with a
// stride that did not match the float4 output stride, producing misaligned
// output. They are intentionally removed here; vectorization can be revisited
// after correctness is validated.
__global__ void fused_weight_kernel(
    const __nv_bfloat16* __restrict__ weight_hidden,
    const __nv_bfloat16* __restrict__ weight_embed,
    float* __restrict__ weight_fused,
    int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float a = __bfloat162float(weight_hidden[idx]);
        float b = __bfloat162float(weight_embed[idx]);
        weight_fused[idx] = a * b;
    }
}

void launch_fused_weight(
    const void* weight_hidden,
    const void* weight_embed,
    void* weight_fused,
    int hc_mult,
    int hidden_size,
    cudaStream_t stream)
{
    int N = hc_mult * hidden_size;
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    fused_weight_kernel<<<blocks, threads, 0, stream>>>(
        (const __nv_bfloat16*)weight_hidden,
        (const __nv_bfloat16*)weight_embed,
        (float*)weight_fused,
        N);
}
