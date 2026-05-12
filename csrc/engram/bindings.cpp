#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

namespace py = pybind11;

// Default build (no macros) compiles only the fused_weight binding, matching
// the legacy fused_weight extension. Hash binding is opt-in to avoid pulling
// `launch_engram_hash` (defined in hash.cu) into the fused_weight build.

#ifndef TK_DISABLE_FUSED_WEIGHT
// Declaration of the launch function from fused_weight.cu
void launch_fused_weight(
    const void* weight_hidden,
    const void* weight_embed,
    void* weight_fused,
    int hc_mult,
    int hidden_size,
    cudaStream_t stream);

// Python-callable wrapper
torch::Tensor fused_weight_cuda(
    const torch::Tensor& weight_hidden,
    const torch::Tensor& weight_embed)
{
    // Input validation
    TORCH_CHECK(weight_hidden.device().is_cuda(), "weight_hidden must be a CUDA tensor");
    TORCH_CHECK(weight_embed.device().is_cuda(), "weight_embed must be a CUDA tensor");
    TORCH_CHECK(weight_hidden.dim() == 2, "weight_hidden must be 2D (hc_mult, hidden_size)");
    TORCH_CHECK(weight_embed.dim() == 2, "weight_embed must be 2D (hc_mult, hidden_size)");
    TORCH_CHECK(weight_hidden.dtype() == torch::kBFloat16, "weight_hidden must be bfloat16");
    TORCH_CHECK(weight_embed.dtype() == torch::kBFloat16, "weight_embed must be bfloat16");
    TORCH_CHECK(weight_hidden.sizes() == weight_embed.sizes(),
                "weight_hidden and weight_embed must have the same shape");

    // Ensure contiguous
    auto wh = weight_hidden.contiguous();
    auto we = weight_embed.contiguous();

    int hc_mult = wh.size(0);
    int hidden_size = wh.size(1);

    // Allocate output
    auto weight_fused = torch::empty({hc_mult, hidden_size},
                                     torch::dtype(torch::kFloat32).device(wh.device()));

    // Launch kernel
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(wh.device().index());
    launch_fused_weight(
        wh.data_ptr(),
        we.data_ptr(),
        weight_fused.data_ptr(),
        hc_mult,
        hidden_size,
        stream);

    return weight_fused;
}
#endif  // TK_DISABLE_FUSED_WEIGHT

#ifdef TK_ENABLE_ENGRAM_HASH
// Declaration of the launch function from hash.cu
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
    cudaStream_t stream);

torch::Tensor engram_hash_cuda(
    const torch::Tensor& ngram_token_ids,
    const torch::Tensor& multipliers,
    const torch::Tensor& vocab_sizes,
    const torch::Tensor& offsets)
{
    TORCH_CHECK(ngram_token_ids.device().is_cuda(), "ngram_token_ids must be a CUDA tensor");
    TORCH_CHECK(multipliers.device().is_cuda(), "multipliers must be a CUDA tensor");
    TORCH_CHECK(vocab_sizes.device().is_cuda(), "vocab_sizes must be a CUDA tensor");
    TORCH_CHECK(offsets.device().is_cuda(), "offsets must be a CUDA tensor");

    TORCH_CHECK(ngram_token_ids.dim() == 2, "ngram_token_ids must be 2D (num_tokens, max_ngram_size)");
    TORCH_CHECK(multipliers.dim() == 2, "multipliers must be 2D (num_ngram_layers, max_ngram_size)");
    TORCH_CHECK(vocab_sizes.dim() == 3,
                "vocab_sizes must be 3D (num_ngram_layers, max_ngram_size-1, num_embed_table_per_ngram)");
    TORCH_CHECK(offsets.dim() == 2,
                "offsets must be 2D (num_ngram_layers, (max_ngram_size-1)*num_embed_table_per_ngram)");

    TORCH_CHECK(ngram_token_ids.dtype() == torch::kInt32, "ngram_token_ids must be int32");
    TORCH_CHECK(multipliers.dtype() == torch::kInt64, "multipliers must be int64");
    TORCH_CHECK(vocab_sizes.dtype() == torch::kInt32, "vocab_sizes must be int32");
    TORCH_CHECK(offsets.dtype() == torch::kInt32, "offsets must be int32");

    int num_tokens = ngram_token_ids.size(0);
    int max_ngram_size = ngram_token_ids.size(1);
    int num_ngram_layers = multipliers.size(0);
    int num_embed_table_per_ngram = vocab_sizes.size(2);
    int num_out_cols = (max_ngram_size - 1) * num_embed_table_per_ngram;

    TORCH_CHECK(multipliers.size(1) == max_ngram_size,
                "multipliers.size(1) must match ngram_token_ids.size(1)");
    TORCH_CHECK(vocab_sizes.size(0) == num_ngram_layers,
                "vocab_sizes.size(0) must match multipliers.size(0)");
    TORCH_CHECK(vocab_sizes.size(1) == max_ngram_size - 1,
                "vocab_sizes.size(1) must equal max_ngram_size - 1");
    TORCH_CHECK(offsets.size(0) == num_ngram_layers,
                "offsets.size(0) must match num_ngram_layers");
    TORCH_CHECK(offsets.size(1) == num_out_cols,
                "offsets.size(1) must equal (max_ngram_size-1) * num_embed_table_per_ngram");

    auto tok = ngram_token_ids.contiguous();
    auto mul = multipliers.contiguous();
    auto vs = vocab_sizes.contiguous();
    auto off = offsets.contiguous();

    auto output = torch::empty({num_ngram_layers, num_tokens, num_out_cols},
                               torch::dtype(torch::kInt32).device(tok.device()));

    if (num_tokens > 0 && num_ngram_layers > 0) {
        cudaStream_t stream = c10::cuda::getCurrentCUDAStream(tok.device().index());
        launch_engram_hash(
            tok.data_ptr(),
            mul.data_ptr(),
            vs.data_ptr(),
            off.data_ptr(),
            output.data_ptr(),
            num_tokens,
            max_ngram_size,
            num_embed_table_per_ngram,
            num_ngram_layers,
            stream);
    }

    return output;
}
#endif  // TK_ENABLE_ENGRAM_HASH

#ifdef TK_ENABLE_GRAD_W_REDUCE
// Declaration of the launch function from grad_w_reduce.cu
void launch_engram_grad_w_reduce(
    const void* grad_w_partial,
    const void* weight_hidden,
    const void* weight_embed,
    void* grad_weight_hidden,
    void* grad_weight_embed,
    int num_persistent_blocks,
    int hc_mult,
    int hidden_size,
    cudaStream_t stream);

// Python-callable wrapper. Returns None and mutates `grad_weight_hidden` and
// `grad_weight_embed` in place — do NOT `.contiguous()` them, that would
// silently allocate a new buffer and break the in-place contract.
void engram_grad_w_reduce_cuda(
    const torch::Tensor& grad_w_partial,
    const torch::Tensor& weight_hidden,
    const torch::Tensor& weight_embed,
    torch::Tensor& grad_weight_hidden,
    torch::Tensor& grad_weight_embed)
{
    TORCH_CHECK(grad_w_partial.device().is_cuda(), "grad_w_partial must be a CUDA tensor");
    TORCH_CHECK(weight_hidden.device().is_cuda(), "weight_hidden must be a CUDA tensor");
    TORCH_CHECK(weight_embed.device().is_cuda(), "weight_embed must be a CUDA tensor");
    TORCH_CHECK(grad_weight_hidden.device().is_cuda(), "grad_weight_hidden must be a CUDA tensor");
    TORCH_CHECK(grad_weight_embed.device().is_cuda(), "grad_weight_embed must be a CUDA tensor");

    TORCH_CHECK(grad_w_partial.dim() == 3,
                "grad_w_partial must be 3D (num_persistent_blocks, hc_mult, hidden_size)");
    TORCH_CHECK(weight_hidden.dim() == 2, "weight_hidden must be 2D (hc_mult, hidden_size)");
    TORCH_CHECK(weight_embed.dim() == 2, "weight_embed must be 2D (hc_mult, hidden_size)");
    TORCH_CHECK(grad_weight_hidden.dim() == 2, "grad_weight_hidden must be 2D (hc_mult, hidden_size)");
    TORCH_CHECK(grad_weight_embed.dim() == 2, "grad_weight_embed must be 2D (hc_mult, hidden_size)");

    TORCH_CHECK(grad_w_partial.dtype() == torch::kFloat32, "grad_w_partial must be float32");
    TORCH_CHECK(weight_hidden.dtype() == torch::kBFloat16, "weight_hidden must be bfloat16");
    TORCH_CHECK(weight_embed.dtype() == torch::kBFloat16, "weight_embed must be bfloat16");
    TORCH_CHECK(grad_weight_hidden.dtype() == torch::kFloat32, "grad_weight_hidden must be float32");
    TORCH_CHECK(grad_weight_embed.dtype() == torch::kFloat32, "grad_weight_embed must be float32");

    int num_persistent_blocks = grad_w_partial.size(0);
    int hc_mult = grad_w_partial.size(1);
    int hidden_size = grad_w_partial.size(2);

    TORCH_CHECK(weight_hidden.size(0) == hc_mult && weight_hidden.size(1) == hidden_size,
                "weight_hidden shape must match (hc_mult, hidden_size)");
    TORCH_CHECK(weight_embed.size(0) == hc_mult && weight_embed.size(1) == hidden_size,
                "weight_embed shape must match (hc_mult, hidden_size)");
    TORCH_CHECK(grad_weight_hidden.size(0) == hc_mult && grad_weight_hidden.size(1) == hidden_size,
                "grad_weight_hidden shape must match (hc_mult, hidden_size)");
    TORCH_CHECK(grad_weight_embed.size(0) == hc_mult && grad_weight_embed.size(1) == hidden_size,
                "grad_weight_embed shape must match (hc_mult, hidden_size)");

    TORCH_CHECK(grad_w_partial.is_contiguous(), "grad_w_partial must be contiguous");
    TORCH_CHECK(weight_hidden.is_contiguous(), "weight_hidden must be contiguous");
    TORCH_CHECK(weight_embed.is_contiguous(), "weight_embed must be contiguous");
    TORCH_CHECK(grad_weight_hidden.is_contiguous(), "grad_weight_hidden must be contiguous (in-place)");
    TORCH_CHECK(grad_weight_embed.is_contiguous(), "grad_weight_embed must be contiguous (in-place)");

    if (hc_mult == 0 || hidden_size == 0) {
        return;
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(grad_w_partial.device().index());
    launch_engram_grad_w_reduce(
        grad_w_partial.data_ptr(),
        weight_hidden.data_ptr(),
        weight_embed.data_ptr(),
        grad_weight_hidden.data_ptr(),
        grad_weight_embed.data_ptr(),
        num_persistent_blocks,
        hc_mult,
        hidden_size,
        stream);
}
#endif  // TK_ENABLE_GRAD_W_REDUCE

#ifdef TK_ENABLE_GATE_FWD
// Declaration of the launch function from gate_fwd.cu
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
    cudaStream_t stream);

// Python-callable wrapper. Returns a 5-tuple:
//   (output, dot, gate_score, rstd_x, rstd_k)
// When save_for_backward is false, the last four elements are None.
py::tuple engram_gate_fwd_cuda(
    const torch::Tensor& hidden_states,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& weight_fused,
    double eps,
    double clamp_value,
    bool save_for_backward)
{
    TORCH_CHECK(hidden_states.device().is_cuda(), "hidden_states must be a CUDA tensor");
    TORCH_CHECK(k.device().is_cuda(), "k must be a CUDA tensor");
    TORCH_CHECK(v.device().is_cuda(), "v must be a CUDA tensor");
    TORCH_CHECK(weight_fused.device().is_cuda(), "weight_fused must be a CUDA tensor");

    TORCH_CHECK(hidden_states.dim() == 3, "hidden_states must be 3D (num_tokens, hc_mult, hidden_size)");
    TORCH_CHECK(k.dim() == 3, "k must be 3D (num_tokens, hc_mult, hidden_size)");
    TORCH_CHECK(v.dim() == 2, "v must be 2D (num_tokens, hidden_size)");
    TORCH_CHECK(weight_fused.dim() == 2, "weight_fused must be 2D (hc_mult, hidden_size)");

    TORCH_CHECK(hidden_states.dtype() == torch::kBFloat16, "hidden_states must be bfloat16");
    TORCH_CHECK(k.dtype() == torch::kBFloat16, "k must be bfloat16");
    TORCH_CHECK(v.dtype() == torch::kBFloat16, "v must be bfloat16");
    TORCH_CHECK(weight_fused.dtype() == torch::kFloat32, "weight_fused must be float32");

    int num_tokens = hidden_states.size(0);
    int hc_mult = hidden_states.size(1);
    int hidden_size = hidden_states.size(2);

    TORCH_CHECK(k.size(0) == num_tokens && k.size(1) == hc_mult && k.size(2) == hidden_size,
                "k shape must match hidden_states");
    TORCH_CHECK(v.size(0) == num_tokens && v.size(1) == hidden_size,
                "v shape must match (num_tokens, hidden_size)");
    TORCH_CHECK(weight_fused.size(0) == hc_mult && weight_fused.size(1) == hidden_size,
                "weight_fused shape must match (hc_mult, hidden_size)");

    TORCH_CHECK(hidden_states.is_contiguous(), "hidden_states must be contiguous");
    TORCH_CHECK(weight_fused.is_contiguous(), "weight_fused must be contiguous");
    TORCH_CHECK(k.stride(-1) == 1, "k must have stride(-1) == 1");
    TORCH_CHECK(v.stride(-1) == 1, "v must have stride(-1) == 1");

    auto opts_bf16 = torch::dtype(torch::kBFloat16).device(hidden_states.device());
    auto opts_fp32 = torch::dtype(torch::kFloat32).device(hidden_states.device());

    auto output = torch::empty({num_tokens, hc_mult, hidden_size}, opts_bf16);

    torch::Tensor dot_t, gate_t, rstdx_t, rstdk_t;
    void* dot_ptr = nullptr;
    void* gate_ptr = nullptr;
    void* rstdx_ptr = nullptr;
    void* rstdk_ptr = nullptr;
    if (save_for_backward) {
        dot_t   = torch::empty({num_tokens, hc_mult}, opts_fp32);
        gate_t  = torch::empty({num_tokens, hc_mult}, opts_fp32);
        rstdx_t = torch::empty({num_tokens, hc_mult}, opts_fp32);
        rstdk_t = torch::empty({num_tokens, hc_mult}, opts_fp32);
        dot_ptr   = dot_t  .data_ptr();
        gate_ptr  = gate_t .data_ptr();
        rstdx_ptr = rstdx_t.data_ptr();
        rstdk_ptr = rstdk_t.data_ptr();
    }

    if (num_tokens > 0 && hc_mult > 0 && hidden_size > 0) {
        float scalar = 1.0f / sqrtf((float)hidden_size);
        cudaStream_t stream = c10::cuda::getCurrentCUDAStream(hidden_states.device().index());
        launch_engram_gate_fwd(
            hidden_states.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            weight_fused.data_ptr(),
            output.data_ptr(),
            dot_ptr,
            gate_ptr,
            rstdx_ptr,
            rstdk_ptr,
            num_tokens,
            hc_mult,
            hidden_size,
            (int64_t)k.stride(0),
            (int64_t)k.stride(1),
            (int64_t)v.stride(0),
            (float)eps,
            scalar,
            (float)clamp_value,
            save_for_backward,
            stream);
    }

    if (save_for_backward) {
        return py::make_tuple(output, dot_t, gate_t, rstdx_t, rstdk_t);
    }
    return py::make_tuple(output, py::none(), py::none(), py::none(), py::none());
}
#endif  // TK_ENABLE_GATE_FWD

#ifdef TK_ENABLE_GATE_BWD
// Declaration of the launch function from gate_bwd.cu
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
    cudaStream_t stream);

// Python-callable wrapper. Returns a 4-tuple:
//   (grad_hidden_states, grad_k, grad_v, grad_w_partial)
// where grad_w_partial has shape (num_persistent_blocks, hc_mult, hidden_size)
// and is intended to be reduced over axis 0 by the caller.
py::tuple engram_gate_bwd_cuda(
    const torch::Tensor& grad_out,
    const torch::Tensor& hidden_states,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& weight_fused,
    const torch::Tensor& dot,            // raw_dot from forward (un-normalized)
    const torch::Tensor& gate_score,
    const torch::Tensor& rstd_x,
    const torch::Tensor& rstd_k,
    double clamp_value,
    int64_t num_persistent_blocks)
{
    TORCH_CHECK(num_persistent_blocks > 0, "num_persistent_blocks must be positive");

    TORCH_CHECK(grad_out.device().is_cuda(),      "grad_out must be a CUDA tensor");
    TORCH_CHECK(hidden_states.device().is_cuda(), "hidden_states must be a CUDA tensor");
    TORCH_CHECK(k.device().is_cuda(),             "k must be a CUDA tensor");
    TORCH_CHECK(v.device().is_cuda(),             "v must be a CUDA tensor");
    TORCH_CHECK(weight_fused.device().is_cuda(),  "weight_fused must be a CUDA tensor");
    TORCH_CHECK(dot.device().is_cuda(),           "dot must be a CUDA tensor");
    TORCH_CHECK(gate_score.device().is_cuda(),    "gate_score must be a CUDA tensor");
    TORCH_CHECK(rstd_x.device().is_cuda(),        "rstd_x must be a CUDA tensor");
    TORCH_CHECK(rstd_k.device().is_cuda(),        "rstd_k must be a CUDA tensor");

    TORCH_CHECK(grad_out.dim()      == 3, "grad_out must be 3D (T, H, D)");
    TORCH_CHECK(hidden_states.dim() == 3, "hidden_states must be 3D (T, H, D)");
    TORCH_CHECK(k.dim()             == 3, "k must be 3D (T, H, D)");
    TORCH_CHECK(v.dim()             == 2, "v must be 2D (T, D)");
    TORCH_CHECK(weight_fused.dim()  == 2, "weight_fused must be 2D (H, D)");
    TORCH_CHECK(dot.dim()           == 2, "dot must be 2D (T, H)");
    TORCH_CHECK(gate_score.dim()    == 2, "gate_score must be 2D (T, H)");
    TORCH_CHECK(rstd_x.dim()        == 2, "rstd_x must be 2D (T, H)");
    TORCH_CHECK(rstd_k.dim()        == 2, "rstd_k must be 2D (T, H)");

    TORCH_CHECK(grad_out.dtype()      == torch::kBFloat16, "grad_out must be bfloat16");
    TORCH_CHECK(hidden_states.dtype() == torch::kBFloat16, "hidden_states must be bfloat16");
    TORCH_CHECK(k.dtype()             == torch::kBFloat16, "k must be bfloat16");
    TORCH_CHECK(v.dtype()             == torch::kBFloat16, "v must be bfloat16");
    TORCH_CHECK(weight_fused.dtype()  == torch::kFloat32,  "weight_fused must be float32");
    TORCH_CHECK(dot.dtype()           == torch::kFloat32,  "dot must be float32");
    TORCH_CHECK(gate_score.dtype()    == torch::kFloat32,  "gate_score must be float32");
    TORCH_CHECK(rstd_x.dtype()        == torch::kFloat32,  "rstd_x must be float32");
    TORCH_CHECK(rstd_k.dtype()        == torch::kFloat32,  "rstd_k must be float32");

    int num_tokens  = hidden_states.size(0);
    int hc_mult     = hidden_states.size(1);
    int hidden_size = hidden_states.size(2);

    TORCH_CHECK(hc_mult <= 16, "hc_mult must be <= 16 (grad_v shared-memory cache limit)");

    TORCH_CHECK(grad_out.size(0)  == num_tokens && grad_out.size(1)  == hc_mult && grad_out.size(2) == hidden_size,
                "grad_out shape must match hidden_states");
    TORCH_CHECK(k.size(0)         == num_tokens && k.size(1)         == hc_mult && k.size(2) == hidden_size,
                "k shape must match hidden_states");
    TORCH_CHECK(v.size(0)         == num_tokens && v.size(1)         == hidden_size,
                "v shape must match (T, D)");
    TORCH_CHECK(weight_fused.size(0)  == hc_mult && weight_fused.size(1) == hidden_size,
                "weight_fused shape must match (H, D)");
    TORCH_CHECK(dot.size(0)        == num_tokens && dot.size(1)        == hc_mult, "dot shape must match (T, H)");
    TORCH_CHECK(gate_score.size(0) == num_tokens && gate_score.size(1) == hc_mult, "gate_score shape must match (T, H)");
    TORCH_CHECK(rstd_x.size(0)     == num_tokens && rstd_x.size(1)     == hc_mult, "rstd_x shape must match (T, H)");
    TORCH_CHECK(rstd_k.size(0)     == num_tokens && rstd_k.size(1)     == hc_mult, "rstd_k shape must match (T, H)");

    TORCH_CHECK(grad_out.is_contiguous(),       "grad_out must be contiguous");
    TORCH_CHECK(hidden_states.is_contiguous(),  "hidden_states must be contiguous");
    TORCH_CHECK(weight_fused.is_contiguous(),   "weight_fused must be contiguous");
    TORCH_CHECK(dot.is_contiguous(),            "dot must be contiguous");
    TORCH_CHECK(gate_score.is_contiguous(),     "gate_score must be contiguous");
    TORCH_CHECK(rstd_x.is_contiguous(),         "rstd_x must be contiguous");
    TORCH_CHECK(rstd_k.is_contiguous(),         "rstd_k must be contiguous");
    TORCH_CHECK(k.stride(-1) == 1,              "k must have stride(-1) == 1");
    TORCH_CHECK(v.stride(-1) == 1,              "v must have stride(-1) == 1");

    auto opts_bf16 = torch::dtype(torch::kBFloat16).device(hidden_states.device());
    auto opts_fp32 = torch::dtype(torch::kFloat32).device(hidden_states.device());

    auto grad_hidden_states = torch::empty({num_tokens, hc_mult, hidden_size}, opts_bf16);
    auto grad_k_t           = torch::empty({num_tokens, hc_mult, hidden_size}, opts_bf16);
    auto grad_v_t           = torch::empty({num_tokens, hidden_size},          opts_bf16);
    auto grad_w_partial     = torch::empty(
        {(int64_t)num_persistent_blocks, hc_mult, hidden_size}, opts_fp32);

    if (hc_mult > 0 && hidden_size > 0) {
        float scalar = 1.0f / sqrtf((float)hidden_size);
        cudaStream_t stream = c10::cuda::getCurrentCUDAStream(hidden_states.device().index());
        launch_engram_gate_bwd(
            grad_out.data_ptr(),
            hidden_states.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            weight_fused.data_ptr(),
            dot.data_ptr(),
            gate_score.data_ptr(),
            rstd_x.data_ptr(),
            rstd_k.data_ptr(),
            grad_hidden_states.data_ptr(),
            grad_k_t.data_ptr(),
            grad_v_t.data_ptr(),
            grad_w_partial.data_ptr(),
            num_tokens,
            hc_mult,
            hidden_size,
            (int)num_persistent_blocks,
            (int64_t)k.stride(0),
            (int64_t)k.stride(1),
            (int64_t)v.stride(0),
            scalar,
            (float)clamp_value,
            stream);
    }

    return py::make_tuple(grad_hidden_states, grad_k_t, grad_v_t, grad_w_partial);
}
#endif  // TK_ENABLE_GATE_BWD

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#ifndef TK_DISABLE_FUSED_WEIGHT
    m.def("fused_weight", &fused_weight_cuda, "Elementwise bf16 x bf16 -> fp32 weight fusion");
#endif
#ifdef TK_ENABLE_ENGRAM_HASH
    m.def("engram_hash", &engram_hash_cuda, "Engram n-gram hash embedding indices");
#endif
#ifdef TK_ENABLE_GRAD_W_REDUCE
    m.def("engram_grad_w_reduce", &engram_grad_w_reduce_cuda,
          "Reduce grad_w_partial over persistent blocks, fused with weight multiply, in-place accumulate");
#endif
#ifdef TK_ENABLE_GATE_FWD
    m.def("engram_gate_fwd", &engram_gate_fwd_cuda,
          "Engram gate forward (RMSNorm + signed_sqrt + sigmoid gated residual)");
#endif
#ifdef TK_ENABLE_GATE_BWD
    m.def("engram_gate_bwd", &engram_gate_bwd_cuda,
          "Engram gate backward: grad_hidden_states, grad_k, grad_v, grad_w_partial");
#endif
}
