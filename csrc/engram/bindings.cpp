#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_weight", &fused_weight_cuda, "Elementwise bf16 x bf16 -> fp32 weight fusion");
}
