# Engram CUDA Kernels

CUDA-accelerated operators for the **Engram** gating mechanism — a bf16 hybrid
attention gate with fused RMSNorm, forward/backward passes, and weight gradient
reduction.

All kernels use native CUDA C++ (compiled via PyTorch's JIT extension loader or
setuptools build) and expose a clean Python API.

## Supported Operators

| Operator | Description |
|---|---|
| `fused_weight` | Elementwise bf16×bf16 → fp32 weight fusion |
| `engram_hash` | N-gram hash embedding index computation |
| `engram_gate_fwd` | Fused forward pass: RMSNorm + dot + signed-sqrt-gate + sigmoid + output |
| `engram_gate_bwd` | Backward pass for the engram gate |
| `grad_w_reduce` | Cross-persistent-block gradient reduction fused with weight multiply |

All operators are composed into a single `torch.autograd.Function` via
`tile_kernels.modeling.engram.engram_gate`.

## Requirements

- Python 3.10 or higher
- PyTorch 2.10 or higher (CUDA-enabled)
- NVIDIA GPU (SM89+, i.e., Hopper or later recommended)
- CUDA Toolkit 12.0+ and nvcc
- Linux (macOS/Windows not supported for CUDA kernels)

## Installation

### Development install (JIT compilation)

```bash
cd TileKernels-cuda
pip install -e ".[dev]" --no-build-isolation
```

The CUDA extension is compiled automatically on first import via
`torch.utils.cpp_extension.load`. Compiled objects are cached.

### Release install (pre-built extension)

```bash
pip install tile-kernels
```

## Testing

```bash
# Correctness tests (require CUDA GPU)
pytest tests/engram/test_engram_hash_cuda.py -v
pytest tests/engram/test_engram_gate_fwd_cuda.py -v
pytest tests/engram/test_engram_gate_bwd_cuda.py -v
pytest tests/engram/test_engram_grad_w_reduce_cuda.py -v
pytest tests/engram/test_engram_fused_weight_cuda.py -v
pytest tests/engram/test_engram_integration_cuda.py -v

# Run all engram tests
pytest tests/engram/ -v

# Pressure test
TK_FULL_TEST=1 pytest -n 4 --count 2 tests/engram/
```

## Project Structure

```
csrc/engram/              # CUDA kernel source files (.cu) and pybind11 bindings (.cpp)
  ├── fused_weight.cu     # Elementwise weight fusion
  ├── hash.cu             # N-gram hash index computation
  ├── gate_fwd.cu         # Engram gate forward
  ├── gate_bwd.cu         # Engram gate backward
  ├── grad_w_reduce.cu    # Weight gradient reduction
  └── bindings.cpp        # pybind11 bindings for all kernels

tile_kernels/
  ├── config.py           # GPU configuration utilities
  ├── engram/             # Python wrappers for Engram CUDA kernels
  │   ├── __init__.py
  │   ├── engram_fused_weight_kernel.py
  │   ├── engram_hash_kernel.py
  │   ├── engram_gate_kernel.py
  │   └── engram_grad_w_reduce_kernel.py
  ├── modeling/engram/    # High-level torch.autograd.Function wrapper
  ├── torch/engram.py     # PyTorch reference implementations (for testing)
  └── testing/            # Test utilities

tests/engram/             # Pytest test suite
```

## License

This code repository is released under [the MIT License](LICENSE).
