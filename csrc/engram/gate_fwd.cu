#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <math.h>

// engram_gate_fwd_kernel: correctness-first scalar gate forward.
//
// For each (t, h):
//   sum_x2  = Σ_d x[t,h,d]^2
//   sum_k2  = Σ_d k[t,h,d]^2
//   raw_dot = Σ_d x[t,h,d] * weight_fused[h,d] * k[t,h,d]
//
//   rstd_x  = rsqrt(sum_x2 / hidden_size + eps)
//   rstd_k  = rsqrt(sum_k2 / hidden_size + eps)
//   dot_n   = raw_dot * rstd_x * rstd_k * scalar          (scalar = D^-0.5)
//   ssqrt   = (dot_n == 0) ? 0 : copysign(sqrt(max(|dot_n|, clamp_value)), dot_n)
//   gate    = sigmoid(ssqrt) = 1 / (1 + exp(-ssqrt))
//
//   output[t,h,d] = bf16(float(x[t,h,d]) + gate * float(v[t,d]))
//
// Layout:
//   gridDim  = (num_tokens, hc_mult)        — one CTA per (t, h)
//   blockDim = (BLOCK_THREADS, 1, 1)        — BLOCK_THREADS = 128 (4 warps)
//
// Memory:
//   - hidden_states, output: contiguous (T, H, D)
//   - weight_fused: contiguous (H, D), fp32
//   - k: strided (k_stride_s, k_stride_h, 1)
//   - v: strided (v_stride_s, 1)
//   - dot_out / gate_score_out / rstd_x_out / rstd_k_out: contiguous (T, H) or nullptr
//
// Determinism: each CTA handles one (t, h) exclusively. No atomics. Block
// reduction uses warp-shuffle + shared memory, deterministic per launch.
//
// `save_for_backward` is a runtime flag — the gate-computation arithmetic does
// not depend on it, so the bf16 output is bitwise-identical for both paths.

static constexpr int BLOCK_THREADS = 128;
static constexpr int WARP_SIZE = 32;
static constexpr int MAX_WARPS = BLOCK_THREADS / WARP_SIZE;  // 4

__device__ __forceinline__ float warp_reduce_sum(float v) {
    const unsigned int FULL_MASK = 0xffffffffu;
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(FULL_MASK, v, offset);
    }
    return v;
}

__global__ void engram_gate_fwd_kernel(
    const __nv_bfloat16* __restrict__ hidden_states,  // (T, H, D), stride (H*D, D, 1)
    const __nv_bfloat16* __restrict__ k_in,           // (T, H, D), stride (k_s, k_h, 1)
    const __nv_bfloat16* __restrict__ v_in,           // (T, D),    stride (v_s, 1)
    const float*          __restrict__ weight_fused,  // (H, D),    stride (D, 1)
    __nv_bfloat16*        __restrict__ output,        // (T, H, D), stride (H*D, D, 1)
    float* __restrict__ dot_out,                      // (T, H) or nullptr
    float* __restrict__ gate_score_out,               // (T, H) or nullptr
    float* __restrict__ rstd_x_out,                   // (T, H) or nullptr
    float* __restrict__ rstd_k_out,                   // (T, H) or nullptr
    int hidden_size,
    int hc_mult,
    int64_t k_stride_s,
    int64_t k_stride_h,
    int64_t v_stride_s,
    float eps,
    float scalar,
    float clamp_value,
    bool save_for_backward)
{
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;

    const int warp_id = tid >> 5;       // tid / 32
    const int lane_id = tid & 31;       // tid % 32
    const int num_warps = (BLOCK_THREADS + WARP_SIZE - 1) / WARP_SIZE;

    const int64_t D = (int64_t)hidden_size;
    const int64_t H = (int64_t)hc_mult;

    // Row pointers
    const int64_t x_row_offset = ((int64_t)t * H + (int64_t)h) * D;
    const __nv_bfloat16* x_row   = hidden_states + x_row_offset;
    const __nv_bfloat16* k_row   = k_in + (int64_t)t * k_stride_s + (int64_t)h * k_stride_h;
    const __nv_bfloat16* v_row   = v_in + (int64_t)t * v_stride_s;
    const float*          w_row  = weight_fused + (int64_t)h * D;
    __nv_bfloat16*        out_row = output + x_row_offset;

    // ============ Pass 1: 3-way reduction ============
    float sum_x2  = 0.0f;
    float sum_k2  = 0.0f;
    float sum_xwk = 0.0f;

    for (int d = tid; d < hidden_size; d += BLOCK_THREADS) {
        float x = __bfloat162float(x_row[d]);
        float kf = __bfloat162float(k_row[d]);
        float w = w_row[d];
        sum_x2  += x * x;
        sum_k2  += kf * kf;
        sum_xwk += x * w * kf;
    }

    sum_x2  = warp_reduce_sum(sum_x2);
    sum_k2  = warp_reduce_sum(sum_k2);
    sum_xwk = warp_reduce_sum(sum_xwk);

    __shared__ float smem_x2 [MAX_WARPS];
    __shared__ float smem_k2 [MAX_WARPS];
    __shared__ float smem_xwk[MAX_WARPS];
    __shared__ float gate_smem;

    if (lane_id == 0) {
        smem_x2 [warp_id] = sum_x2;
        smem_k2 [warp_id] = sum_k2;
        smem_xwk[warp_id] = sum_xwk;
    }
    __syncthreads();

    if (warp_id == 0) {
        float wx   = (lane_id < num_warps) ? smem_x2 [lane_id] : 0.0f;
        float wk   = (lane_id < num_warps) ? smem_k2 [lane_id] : 0.0f;
        float wxwk = (lane_id < num_warps) ? smem_xwk[lane_id] : 0.0f;
        wx   = warp_reduce_sum(wx);
        wk   = warp_reduce_sum(wk);
        wxwk = warp_reduce_sum(wxwk);

        if (lane_id == 0) {
            float raw_dot = wxwk;
            float inv_D = 1.0f / (float)hidden_size;
            float rstd_x = rsqrtf(wx * inv_D + eps);
            float rstd_k = rsqrtf(wk * inv_D + eps);
            float dot_norm = raw_dot * rstd_x * rstd_k * scalar;

            float ssqrt;
            if (dot_norm == 0.0f) {
                ssqrt = 0.0f;
            } else {
                float abs_dn = fabsf(dot_norm);
                float clamped = (abs_dn > clamp_value) ? abs_dn : clamp_value;
                ssqrt = copysignf(sqrtf(clamped), dot_norm);
            }
            // Precise sigmoid: 1 / (1 + exp(-x)). Uses expf, NOT __expf.
            float gate = 1.0f / (1.0f + expf(-ssqrt));

            gate_smem = gate;

            if (save_for_backward) {
                int64_t meta_idx = (int64_t)t * H + (int64_t)h;
                dot_out       [meta_idx] = raw_dot;
                gate_score_out[meta_idx] = gate;
                rstd_x_out    [meta_idx] = rstd_x;
                rstd_k_out    [meta_idx] = rstd_k;
            }
        }
    }
    __syncthreads();

    float gate = gate_smem;

    // ============ Pass 2: output ============
    for (int d = tid; d < hidden_size; d += BLOCK_THREADS) {
        float x = __bfloat162float(x_row[d]);
        float vf = __bfloat162float(v_row[d]);
        float val = x + gate * vf;
        out_row[d] = __float2bfloat16_rn(val);
    }
}

void launch_engram_gate_fwd(
    const void* hidden_states,
    const void* k,
    const void* v,
    const void* weight_fused,
    void* output,
    void* dot_out,
    void* gate_score_out,
    void* rstd_x_out,
    void* rstd_k_out,
    int num_tokens,
    int hc_mult,
    int hidden_size,
    int64_t k_stride_s,
    int64_t k_stride_h,
    int64_t v_stride_s,
    float eps,
    float scalar,
    float clamp_value,
    bool save_for_backward,
    cudaStream_t stream)
{
    if (num_tokens <= 0 || hc_mult <= 0 || hidden_size <= 0) {
        return;
    }
    dim3 grid(num_tokens, hc_mult, 1);
    dim3 block(BLOCK_THREADS, 1, 1);
    engram_gate_fwd_kernel<<<grid, block, 0, stream>>>(
        (const __nv_bfloat16*)hidden_states,
        (const __nv_bfloat16*)k,
        (const __nv_bfloat16*)v,
        (const float*)weight_fused,
        (__nv_bfloat16*)output,
        (float*)dot_out,
        (float*)gate_score_out,
        (float*)rstd_x_out,
        (float*)rstd_k_out,
        hidden_size,
        hc_mult,
        k_stride_s,
        k_stride_h,
        v_stride_s,
        eps,
        scalar,
        clamp_value,
        save_for_backward);
}
