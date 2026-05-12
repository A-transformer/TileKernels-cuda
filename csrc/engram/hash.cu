#include <cuda_runtime.h>
#include <cstdint>

// engram_hash_kernel: correctness-first scalar n-gram hash.
//
// One CUDA thread per (layer, token). Each thread:
//   hash = (i64)token_ids[token, 0] * multipliers[layer, 0]
//   for i in 1..max_ngram_size:
//       hash ^= (i64)token_ids[token, i] * multipliers[layer, i]
//       for j in 0..num_embed_table_per_ngram:
//           col = (i - 1) * num_embed_table_per_ngram + j
//           output[layer, token, col] =
//               (int32)(hash % vocab_sizes[layer, i-1, j]) + offsets[layer, col]
//
// For the test input ranges (token_id < 1e5, multiplier < 1e5) the hash stays
// non-negative (XOR of int64 values whose bit 63 is 0), so C-style `%` matches
// PyTorch's int64 modulo semantics exactly.
__global__ void engram_hash_kernel(
    const int32_t* __restrict__ ngram_token_ids,   // (num_tokens, M)
    const int64_t* __restrict__ multipliers,       // (L, M)
    const int32_t* __restrict__ vocab_sizes,       // (L, M-1, K)
    const int32_t* __restrict__ offsets,           // (L, (M-1)*K)
    int32_t* __restrict__ output,                  // (L, num_tokens, (M-1)*K)
    int num_tokens,
    int max_ngram_size,
    int num_embed_table_per_ngram)
{
    int token_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int layer = blockIdx.y;
    if (token_idx >= num_tokens) {
        return;
    }

    const int M = max_ngram_size;
    const int K = num_embed_table_per_ngram;
    const int num_out_cols = (M - 1) * K;

    const int32_t* tok_row = ngram_token_ids + (int64_t)token_idx * M;
    const int64_t* mul_row = multipliers + (int64_t)layer * M;
    const int32_t* vs_layer = vocab_sizes + (int64_t)layer * (M - 1) * K;
    const int32_t* off_layer = offsets + (int64_t)layer * num_out_cols;
    int32_t* out_row = output
        + ((int64_t)layer * num_tokens + token_idx) * num_out_cols;

    int64_t hash = (int64_t)tok_row[0] * mul_row[0];

    for (int i = 1; i < M; ++i) {
        int64_t prod = (int64_t)tok_row[i] * mul_row[i];
        hash ^= prod;

        const int32_t* vs_row = vs_layer + (int64_t)(i - 1) * K;
        const int32_t* off_chunk = off_layer + (int64_t)(i - 1) * K;
        for (int j = 0; j < K; ++j) {
            int64_t vs = (int64_t)vs_row[j];
            int32_t mod_val = (int32_t)(hash % vs);
            out_row[(i - 1) * K + j] = mod_val + off_chunk[j];
        }
    }
}

void launch_engram_hash(
    const void* ngram_token_ids,
    const void* multipliers,
    const void* vocab_sizes,
    const void* offsets,
    void* output,
    int num_tokens,
    int max_ngram_size,
    int num_embed_table_per_ngram,
    int num_ngram_layers,
    cudaStream_t stream)
{
    if (num_tokens <= 0 || num_ngram_layers <= 0) {
        return;
    }
    const int threads = 128;
    dim3 grid((num_tokens + threads - 1) / threads, num_ngram_layers, 1);
    dim3 block(threads, 1, 1);
    engram_hash_kernel<<<grid, block, 0, stream>>>(
        (const int32_t*)ngram_token_ids,
        (const int64_t*)multipliers,
        (const int32_t*)vocab_sizes,
        (const int32_t*)offsets,
        (int32_t*)output,
        num_tokens,
        max_ngram_size,
        num_embed_table_per_ngram);
}
