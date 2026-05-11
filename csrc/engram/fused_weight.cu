#include <cuda_runtime.h>
#include <cuda_bf16.h>

// fused_weight_kernel: elementwise bf16 x bf16 -> fp32
//   weight_fused[h, d] = float(weight_hidden[h, d]) * float(weight_embed[h, d])
//
// 1D grid over the flattened array: gridDim.x = ceil(N / blockDim.x)
// Each thread processes one element.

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

// fused_weight_kernel_v2: vectorized version (4 elements per thread = 128 bits)
// Each thread loads two bf16 pairs (float2 equivalent of 2x bf16 -> float),
// and writes one float4 result.
__global__ void fused_weight_kernel_vec4(
    const __nv_bfloat162* __restrict__ weight_hidden,
    const __nv_bfloat162* __restrict__ weight_embed,
    float4* __restrict__ weight_fused,
    int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        __nv_bfloat162 a_packed = weight_hidden[idx];
        __nv_bfloat162 b_packed = weight_embed[idx];
        float4 result;
        result.x = __bfloat162float(a_packed.x) * __bfloat162float(b_packed.x);
        result.y = __bfloat162float(a_packed.y) * __bfloat162float(b_packed.y);
        weight_fused[idx] = result;
    }
}

// fused_weight_kernel_vec8: vectorized version (8 elements per thread = 256 bits)
// Each thread loads 8 bf16 values (__nv_bfloat162[2] = 128-bit x2) and writes
// 8 fp32 values (float4[2]).
__global__ void fused_weight_kernel_vec8(
    const __nv_bfloat162* __restrict__ weight_hidden,
    const __nv_bfloat162* __restrict__ weight_embed,
    float4* __restrict__ weight_fused,
    int N)
{
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 2;  // 2 chunks of float4
    if (idx < N) {
        __nv_bfloat162 a0 = weight_hidden[idx];
        __nv_bfloat162 a1 = weight_hidden[idx + 1];
        __nv_bfloat162 b0 = weight_embed[idx];
        __nv_bfloat162 b1 = weight_embed[idx + 1];

        float4 r0, r1;
        r0.x = __bfloat162float(a0.x) * __bfloat162float(b0.x);
        r0.y = __bfloat162float(a0.y) * __bfloat162float(b0.y);
        r1.x = __bfloat162float(a1.x) * __bfloat162float(b1.x);
        r1.y = __bfloat162float(a1.y) * __bfloat162float(b1.y);
        weight_fused[idx] = r0;
        weight_fused[idx + 1] = r1;
    }
}

// Dispatch helper: choose the best vectorization level based on alignment and size.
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
    int vec8_N = N / 8;  // number of float4-pairs

    if (N % 8 == 0) {
        int blocks = (vec8_N + threads - 1) / threads;
        fused_weight_kernel_vec8<<<blocks, threads, 0, stream>>>(
            (const __nv_bfloat162*)weight_hidden,
            (const __nv_bfloat162*)weight_embed,
            (float4*)weight_fused,
            vec8_N);
    } else if (N % 4 == 0) {
        int vec4_N = N / 4;
        int blocks = (vec4_N + threads - 1) / threads;
        fused_weight_kernel_vec4<<<blocks, threads, 0, stream>>>(
            (const __nv_bfloat162*)weight_hidden,
            (const __nv_bfloat162*)weight_embed,
            (float4*)weight_fused,
            vec4_N);
    } else {
        int blocks = (N + threads - 1) / threads;
        fused_weight_kernel<<<blocks, threads, 0, stream>>>(
            (const __nv_bfloat16*)weight_hidden,
            (const __nv_bfloat16*)weight_embed,
            (float*)weight_fused,
            N);
    }
}
