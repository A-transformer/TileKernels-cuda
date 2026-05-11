#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <math.h>

// engram_gate_bwd: correctness-first scalar backward for the gate forward.
//
// Forward (saved):
//   raw_dot[t,h] = Σ_d x[t,h,d] * weight_fused[h,d] * k[t,h,d]
//   rstd_x[t,h]  = (Σ_d x²/D + eps)^(-1/2)
//   rstd_k[t,h]  = (Σ_d k²/D + eps)^(-1/2)
//   dot_n[t,h]   = raw_dot * rstd_x * rstd_k * scalar       (scalar = D^-0.5)
//   gate[t,h]    = sigmoid(sign(dot_n) * sqrt(max(|dot_n|, clamp_value)))
//   output[t,h,d] = bf16(x + gate * v)
//
// Backward (this file):
//   dldg[t,h]    = Σ_d grad_out[t,h,d] * v[t,d]              # ∂L/∂gate
//   dldg_r[t,h]  = if |dot_n| < clamp_value : 0
//                  else dldg * gate * (1-gate) * 0.5 *
//                       sqrt(scalar * rstd_x * rstd_k / |raw_dot|)
//   dot_x[t,h]   = raw_dot * rstd_x^2 / D
//   dot_k[t,h]   = raw_dot * rstd_k^2 / D
//
//   grad_x[t,h,d]  = bf16( grad_out[t,h,d]
//                        + dldg_r * (k * weight_fused - x * dot_x) )
//   grad_k[t,h,d]  = bf16( dldg_r * (x * weight_fused - k * dot_k) )
//   grad_v[t,d]    = bf16( Σ_h grad_out[t,h,d] * gate[t,h] )
//   grad_w_partial[p, h, d] += dldg_r * x * k    (accumulated over tokens
//                                                 assigned to persistent block p)
//
// Split into two kernels for clarity / determinism:
//   Kernel A (xkw): grid (num_persistent_blocks, hc_mult), each CTA iterates
//                   over its token slice, writes grad_x / grad_k and
//                   accumulates grad_w_partial.
//   Kernel B (v):   grid (num_tokens, 1),         each CTA computes grad_v[t]
//                   by reducing across hc_mult.
//
// No atomics anywhere. Each output element has exactly one writing thread.

static constexpr int BLOCK_BWD     = 256;
static constexpr int WARP_SIZE_BWD = 32;
static constexpr int MAX_WARPS_BWD = BLOCK_BWD / WARP_SIZE_BWD;  // 8
static constexpr int MAX_HC_MULT   = 16;  // upper bound for grad_v gate cache

__device__ __forceinline__ float bwd_warp_reduce_sum(float v) {
    const unsigned int FULL_MASK = 0xffffffffu;
    #pragma unroll
    for (int offset = WARP_SIZE_BWD / 2; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(FULL_MASK, v, offset);
    }
    return v;
}

// ============================================================================
// Kernel A: grad_x / grad_k / grad_w_partial
// ============================================================================
__global__ void engram_gate_bwd_xkw_kernel(
    const __nv_bfloat16* __restrict__ grad_out,        // (T, H, D)
    const __nv_bfloat16* __restrict__ hidden_states,   // (T, H, D)
    const __nv_bfloat16* __restrict__ k_in,            // (T, H, D), strided
    const __nv_bfloat16* __restrict__ v_in,            // (T, D),    strided
    const float*          __restrict__ weight_fused,   // (H, D)
    const float*          __restrict__ raw_dot,        // (T, H)
    const float*          __restrict__ gate_score,     // (T, H)
    const float*          __restrict__ rstd_x_in,      // (T, H)
    const float*          __restrict__ rstd_k_in,      // (T, H)
    __nv_bfloat16*        __restrict__ grad_x,         // (T, H, D)
    __nv_bfloat16*        __restrict__ grad_k,         // (T, H, D)
    float*                __restrict__ grad_w_partial, // (P, H, D)
    int num_tokens,
    int hc_mult,
    int hidden_size,
    int num_persistent_blocks,
    int64_t k_stride_s,
    int64_t k_stride_h,
    int64_t v_stride_s,
    float scalar,
    float clamp_value)
{
    const int pid_p = blockIdx.x;
    const int h     = blockIdx.y;
    const int tid   = threadIdx.x;
    const int warp_id = tid / WARP_SIZE_BWD;
    const int lane_id = tid % WARP_SIZE_BWD;
    const int num_warps = (BLOCK_BWD + WARP_SIZE_BWD - 1) / WARP_SIZE_BWD;

    const int64_t D = (int64_t)hidden_size;
    const int64_t H = (int64_t)hc_mult;
    const float inv_D = 1.0f / (float)hidden_size;

    // Dynamic shared memory: grad_w accumulator, sized hidden_size * sizeof(float).
    extern __shared__ float grad_w_smem[];

    // Static shared memory for cross-warp dldg reduction and scalar broadcasts.
    __shared__ float smem_dldg_warps[MAX_WARPS_BWD];
    __shared__ float dldg_r_smem;
    __shared__ float dot_x_smem;
    __shared__ float dot_k_smem;

    // Zero-initialise grad_w accumulator (each thread its own d-slots).
    for (int d = tid; d < hidden_size; d += BLOCK_BWD) {
        grad_w_smem[d] = 0.0f;
    }

    // Token slice owned by this persistent block.
    const int per_block = (num_tokens + num_persistent_blocks - 1) / num_persistent_blocks;
    const int t_start   = min(per_block * pid_p,       num_tokens);
    const int t_end     = min(per_block * (pid_p + 1), num_tokens);

    const float* w_row = weight_fused + (int64_t)h * D;
    float* grad_w_row  = grad_w_partial + ((int64_t)pid_p * H + (int64_t)h) * D;

    __syncthreads();  // ensure grad_w_smem zero-init is visible to all threads

    for (int t = t_start; t < t_end; ++t) {
        const int64_t x_row_offset = ((int64_t)t * H + (int64_t)h) * D;
        const __nv_bfloat16* x_row  = hidden_states + x_row_offset;
        const __nv_bfloat16* k_row  = k_in + (int64_t)t * k_stride_s
                                          + (int64_t)h * k_stride_h;
        const __nv_bfloat16* v_row  = v_in + (int64_t)t * v_stride_s;
        const __nv_bfloat16* go_row = grad_out + x_row_offset;
        __nv_bfloat16*       gx_row = grad_x   + x_row_offset;
        __nv_bfloat16*       gk_row = grad_k   + x_row_offset;

        // ---- Pass 1: dldg = sum_d grad_out * v, block-wide reduction ----
        float local_dldg = 0.0f;
        for (int d = tid; d < hidden_size; d += BLOCK_BWD) {
            float go = __bfloat162float(go_row[d]);
            float vf = __bfloat162float(v_row[d]);
            local_dldg += go * vf;
        }
        local_dldg = bwd_warp_reduce_sum(local_dldg);
        if (lane_id == 0) {
            smem_dldg_warps[warp_id] = local_dldg;
        }
        __syncthreads();

        if (warp_id == 0) {
            float w_sum = (lane_id < num_warps) ? smem_dldg_warps[lane_id] : 0.0f;
            w_sum = bwd_warp_reduce_sum(w_sum);

            if (lane_id == 0) {
                const int64_t meta_idx = (int64_t)t * H + (int64_t)h;
                const float rd = raw_dot   [meta_idx];
                const float rx = rstd_x_in [meta_idx];
                const float rk = rstd_k_in [meta_idx];
                const float gs = gate_score[meta_idx];

                const float abs_rd = fabsf(rd);
                float dldg_r;
                // |dot_n| < clamp_value  ⇔  |raw_dot| * scalar * rstd_x * rstd_k < clamp_value
                if (abs_rd * scalar * rx * rk < clamp_value) {
                    dldg_r = 0.0f;
                } else {
                    // dldg_r = dldg * gate * (1-gate) * 0.5 *
                    //          sqrt(scalar * rstd_x * rstd_k / |raw_dot|)
                    dldg_r = w_sum * gs * (1.0f - gs) * 0.5f
                             * sqrtf(scalar * rx * rk / abs_rd);
                }
                dldg_r_smem = dldg_r;
                dot_x_smem  = rd * rx * rx * inv_D;
                dot_k_smem  = rd * rk * rk * inv_D;
            }
        }
        __syncthreads();

        const float dldg_r = dldg_r_smem;
        const float dot_x  = dot_x_smem;
        const float dot_k  = dot_k_smem;

        // ---- Pass 2: write grad_x, grad_k; accumulate grad_w_smem ----
        for (int d = tid; d < hidden_size; d += BLOCK_BWD) {
            const float x  = __bfloat162float(x_row[d]);
            const float kf = __bfloat162float(k_row[d]);
            const float w  = w_row[d];
            const float go = __bfloat162float(go_row[d]);

            const float gx_val = go + dldg_r * (kf * w - x * dot_x);
            const float gk_val = dldg_r * (x * w - kf * dot_k);

            gx_row[d] = __float2bfloat16_rn(gx_val);
            gk_row[d] = __float2bfloat16_rn(gk_val);

            grad_w_smem[d] += dldg_r * x * kf;
        }
        // No sync needed: each thread only touches its own d-slot in grad_w_smem.
        // The next iter's first __syncthreads() (after smem_dldg_warps writes)
        // also serves as the barrier between iterations.
    }

    // Write grad_w_partial[pid_p, h, :] = grad_w_smem (also handles the
    // empty-slice case: zero-initialised smem propagates zeros).
    __syncthreads();
    for (int d = tid; d < hidden_size; d += BLOCK_BWD) {
        grad_w_row[d] = grad_w_smem[d];
    }
}

// ============================================================================
// Kernel B: grad_v
// ============================================================================
__global__ void engram_gate_bwd_v_kernel(
    const __nv_bfloat16* __restrict__ grad_out,    // (T, H, D)
    const float*          __restrict__ gate_score, // (T, H)
    __nv_bfloat16*        __restrict__ grad_v,     // (T, D)
    int hidden_size,
    int hc_mult)
{
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;

    const int64_t D = (int64_t)hidden_size;
    const int64_t H = (int64_t)hc_mult;

    __shared__ float gate_smem[MAX_HC_MULT];

    // Load gate_score[t, :] once per CTA.
    for (int h = tid; h < hc_mult; h += BLOCK_BWD) {
        gate_smem[h] = gate_score[(int64_t)t * H + (int64_t)h];
    }
    __syncthreads();

    const __nv_bfloat16* go_base = grad_out + (int64_t)t * H * D;
    __nv_bfloat16*       gv_row  = grad_v   + (int64_t)t * D;

    for (int d = tid; d < hidden_size; d += BLOCK_BWD) {
        float acc = 0.0f;
        for (int h = 0; h < hc_mult; ++h) {
            const float go = __bfloat162float(go_base[(int64_t)h * D + d]);
            acc += go * gate_smem[h];
        }
        gv_row[d] = __float2bfloat16_rn(acc);
    }
}

// ============================================================================
// Launch wrapper
// ============================================================================
void launch_engram_gate_bwd(
    const void* grad_out,
    const void* hidden_states,
    const void* k,
    const void* v,
    const void* weight_fused,
    const void* raw_dot,
    const void* gate_score,
    const void* rstd_x,
    const void* rstd_k,
    void* grad_x,
    void* grad_k,
    void* grad_v,
    void* grad_w_partial,
    int num_tokens,
    int hc_mult,
    int hidden_size,
    int num_persistent_blocks,
    int64_t k_stride_s,
    int64_t k_stride_h,
    int64_t v_stride_s,
    float scalar,
    float clamp_value,
    cudaStream_t stream)
{
    if (num_persistent_blocks <= 0 || hc_mult <= 0 || hidden_size <= 0) {
        return;
    }

    // Kernel A always launches P * H CTAs (even when num_tokens == 0) so that
    // grad_w_partial is fully zero-initialised by the kernel itself.
    {
        dim3 grid(num_persistent_blocks, hc_mult, 1);
        dim3 block(BLOCK_BWD, 1, 1);
        const size_t smem_bytes = (size_t)hidden_size * sizeof(float);
        engram_gate_bwd_xkw_kernel<<<grid, block, smem_bytes, stream>>>(
            (const __nv_bfloat16*)grad_out,
            (const __nv_bfloat16*)hidden_states,
            (const __nv_bfloat16*)k,
            (const __nv_bfloat16*)v,
            (const float*)weight_fused,
            (const float*)raw_dot,
            (const float*)gate_score,
            (const float*)rstd_x,
            (const float*)rstd_k,
            (__nv_bfloat16*)grad_x,
            (__nv_bfloat16*)grad_k,
            (float*)grad_w_partial,
            num_tokens,
            hc_mult,
            hidden_size,
            num_persistent_blocks,
            k_stride_s,
            k_stride_h,
            v_stride_s,
            scalar,
            clamp_value);
    }

    // Kernel B: grad_v.
    if (num_tokens > 0) {
        dim3 grid(num_tokens, 1, 1);
        dim3 block(BLOCK_BWD, 1, 1);
        engram_gate_bwd_v_kernel<<<grid, block, 0, stream>>>(
            (const __nv_bfloat16*)grad_out,
            (const float*)gate_score,
            (__nv_bfloat16*)grad_v,
            hidden_size,
            hc_mult);
    }
}
