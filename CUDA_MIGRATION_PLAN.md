# CUDA Migration Plan for `tile_kernels/engram`

This document outlines the plan for migrating the `tile_kernels/engram` directory
from [TileLang](https://github.com/tile-ai/tilelang) kernels to native CUDA kernels.

---

## 1. Current `tile_kernels/engram/` File Inventory

| File | Lines | Purpose |
|---|---|---|
| `__init__.py` | 4 | Re-exports 4 public APIs |
| `engram_hash_kernel.py` | 97 | N-gram hash embedding index computation |
| `engram_gate_kernel.py` | 570 | Engram Gate fused forward + backward kernels |
| `engram_fused_weight_kernel.py` | 59 | Elementwise bf16×bf16 → fp32 weight fusion |
| `engram_grad_w_reduce_kernel.py` | 89 | Cross-persistent-block gradient reduction + weight multiply |

---

## 2. Public Python API

| API | File | Signature |
|---|---|---|
| `engram_hash` | `engram_hash_kernel.py` | `(ngram_token_ids, multipliers, vocab_sizes, offsets) -> Tensor` |
| `engram_gate_fwd` | `engram_gate_kernel.py` | `(hidden_states, k, v, weight_fused, eps, clamp_value, save_for_backward=True) -> (output, dot, gate_score, rstd_x, rstd_k)` |
| `engram_gate_bwd` | `engram_gate_kernel.py` | `(grad_out, hidden_states, k, v, weight_fused, dot, gate_score, rstd_x, rstd_k, clamp_value) -> (grad_x, grad_k, grad_v, grad_w_partial)` |
| `fused_weight` | `engram_fused_weight_kernel.py` | `(weight_hidden, weight_embed) -> Tensor` |
| `grad_w_reduce` | `engram_grad_w_reduce_kernel.py` | `(grad_w_partial, weight_hidden, weight_embed, grad_weight_hidden, grad_weight_embed) -> None` (in-place accumulate) |

The end user does not call these directly; they go through `EngramGateFn.apply`
in `tile_kernels/modeling/engram/engram_gate.py`, which is a `torch.autograd.Function`.

---

## 3. What Each TileLang Kernel Does

### 3a. `engram_fused_weight_kernel`

**Operation**: Elementwise multiply two bf16 tensors and produce fp32 output.

```
weight_fused[h, d] = float(weight_hidden[h, d]) * float(weight_embed[h, d])
```

**Grid**: `(hc_mult, hidden_size / 256)` blocks  
**Threads per block**: 32  
**Vectorization**: 8 elements per thread (256 elements per block)  
**Features used**: `vectorized` loads/stores, nothing else.

### 3b. `engram_hash_kernel`

**Operation**: For each token and each n-gram layer, compute hash indices into
embedding tables using cumulative bitwise-xor of (token_id × multiplier), then
modulo with vocab sizes.

**Grid**: `(num_ngram_layers, ceil(num_tokens / 32))` blocks  
**Threads per block**: 32  
**Features used**: `unroll`, `bitwise_xor`, `cast` (i32→i64), modulo, `thread_return`.

### 3c. `engram_gate_fwd_kernel`

**Operation**: A fused kernel that computes:

```
x_rms = RMSNorm(x, weight_fused)      # implicit in the dot computation
k_rms = RMSNorm(k, weight_fused)      # implicit in the dot computation
dot = sum(x_rms * k_rms)              # with scaling
gate = sigmoid(signed_sqrt(dot))
output = x + gate * v
```

**Grid**: `(hc_mult, num_persistent_blocks)` blocks, 1 block handles a slice of tokens  
**Threads per block**: 32  
**Features used**: `async_copy` + `ptx_wait_group` double-buffered pipeline,
shared memory for x/k/v, `warp_reduce_sum`, `StridedTensor` for non-contiguous
k/v, two-pass execution (reduce then output), persistent block scheduling.

### 3d. `engram_gate_bwd_kernel`

**Operation**: Backward pass for the engram gate, computing `grad_x`, `grad_k`,
`grad_v`, and `grad_w_partial` using the forward intermediates.

**Grid**: `(num_persistent_blocks)` blocks  
**Threads per block**: 256 (8 warps, 2 warps per head × 4 heads)  
**Features used**: `async_copy` double-buffered pipeline, cross-warp reduction
via shared memory (`dldg_smem`), `Fragment` with custom copy layout,
`StridedTensor`, multiple compute passes, per-head scalar gate derivatives,
persistent block scheduling.

### 3e. `engram_grad_w_reduce_kernel`

**Operation**: Reduce `grad_w_partial` (partial weight gradients from bwd kernel
produced per persistent block) to a single gradient, then multiply with the
corresponding weight to get the per-weight gradient:

```
grad_w_sum[d] = sum over blocks: grad_w_partial[block, h, d]
grad_weight_hidden[h, d] += grad_w_sum[d] * weight_embed[h, d].float()
grad_weight_embed[h, d] += grad_w_sum[d] * weight_hidden[h, d].float()
```

**Grid**: `(hc_mult, hidden_size / 512)` blocks  
**Threads per block**: 128  
**Features used**: `Pipelined` (double-buffered copy from global to shared),
`Parallel` for shared memory reduction, `Fragment` allocation.

---

## 4. Tensor Shape, Dtype, and Device Requirements

### 4a. `fused_weight`

| Tensor | Shape | Dtype | Device |
|---|---|---|---|
| `weight_hidden` | `(hc_mult, hidden_size)` | `bfloat16` | CUDA |
| `weight_embed` | `(hc_mult, hidden_size)` | `bfloat16` | CUDA |
| `weight_fused` (output) | `(hc_mult, hidden_size)` | `float32` | CUDA |

**Constraints**: `hidden_size` must be divisible by 256 (from `threads × vec_size = 32 × 8`).

### 4b. `engram_hash`

| Tensor | Shape | Dtype | Device |
|---|---|---|---|
| `ngram_token_ids` | `(num_tokens, max_ngram_size)` | `int32` | CUDA |
| `multipliers` | `(num_ngram_layers, max_ngram_size)` | `int64` | CUDA |
| `vocab_sizes` | `(num_ngram_layers, max_ngram_size-1, num_embed_table_per_ngram)` | `int32` | CUDA |
| `offsets` | `(num_ngram_layers, (max_ngram_size-1) × num_embed_table_per_ngram)` | `int32` | CUDA |
| output | `(num_ngram_layers, num_tokens, (max_ngram_size-1) × num_embed_table_per_ngram)` | `int32` | CUDA |

### 4c. `engram_gate_fwd`

| Tensor | Shape | Dtype | Device | Notes |
|---|---|---|---|---|
| `hidden_states` | `(num_tokens, hc_mult, hidden_size)` | `bfloat16` | CUDA | |
| `k` | `(num_tokens, hc_mult, hidden_size)` | `bfloat16` | CUDA | Strided (inner dim = 1) |
| `v` | `(num_tokens, hidden_size)` | `bfloat16` | CUDA | Strided (inner dim = 1) |
| `weight_fused` | `(hc_mult, hidden_size)` | `float32` | CUDA | |
| output | `(num_tokens, hc_mult, hidden_size)` | `bfloat16` | CUDA | |
| dot | `(num_tokens, hc_mult)` | `float32` | CUDA | None if `save_for_backward=False` |
| gate_score | `(num_tokens, hc_mult)` | `float32` | CUDA | None if `save_for_backward=False` |
| rstd_x | `(num_tokens, hc_mult)` | `float32` | CUDA | None if `save_for_backward=False` |
| rstd_k | `(num_tokens, hc_mult)` | `float32` | CUDA | None if `save_for_backward=False` |

**Constraints**:
- `hc_mult = 4` (hardcoded)
- `hidden_size` currently tuned for `{4096, 7168}`, but `hidden_size % blk_d == 0` and `hidden_size >= 2 × blk_d`
- `blk_d` chosen from `{1024, 768, 512, 256}` by `_choose_blk_d`
- Performs implicit RMSNorm inside the kernel (fused)

### 4d. `engram_gate_bwd`

| Tensor | Shape | Dtype | Device |
|---|---|---|---|
| `grad_out` | `(num_tokens, hc_mult, hidden_size)` | `bfloat16` | CUDA |
| `hidden_states` | `(num_tokens, hc_mult, hidden_size)` | `bfloat16` | CUDA |
| `k` | `(num_tokens, hc_mult, hidden_size)` | `bfloat16` | CUDA | Strided |
| `v` | `(num_tokens, hidden_size)` | `bfloat16` | CUDA | Strided |
| `weight_fused` | `(hc_mult, hidden_size)` | `float32` | CUDA | |
| `dot_in` | `(num_tokens, hc_mult)` | `float32` | CUDA | |
| `gate_in` | `(num_tokens, hc_mult)` | `float32` | CUDA | |
| `rstd_x_in` | `(num_tokens, hc_mult)` | `float32` | CUDA | |
| `rstd_k_in` | `(num_tokens, hc_mult)` | `float32` | CUDA | |
| grad_x | `(num_tokens, hc_mult, hidden_size)` | `bfloat16` | CUDA | |
| grad_k | `(num_tokens, hc_mult, hidden_size)` | `bfloat16` | CUDA | |
| grad_v | `(num_tokens, hidden_size)` | `bfloat16` | CUDA | |
| grad_w_partial | `(num_sms, hc_mult, hidden_size)` | `float32` | CUDA | |

**Constraints**:
- `hc_mult = 4` (hardcoded)
- `hidden_size % 256 == 0` (from `threads = 256`)
- Tuned for `hidden_size` in `{4096, 7168}`

### 4e. `grad_w_reduce`

| Tensor | Shape | Dtype | Device | Notes |
|---|---|---|---|---|
| `grad_w_partial` | `(num_persistent_blocks, hc_mult, hidden_size)` | `float32` | CUDA | |
| `weight_hidden` | `(hc_mult, hidden_size)` | `bfloat16` | CUDA | |
| `weight_embed` | `(hc_mult, hidden_size)` | `bfloat16` | CUDA | |
| `grad_weight_hidden` | `(hc_mult, hidden_size)` | `float32` | CUDA | In-out, accumulates in-place |
| `grad_weight_embed` | `(hc_mult, hidden_size)` | `float32` | CUDA | In-out, accumulates in-place |

**Constraints**:
- `hidden_size % 512 == 0`
- `num_persistent_blocks % 4 == 0`

---

## 5. CUDA Migration Order

| Phase | Kernel | Complexity | Dependencies | Estimated Effort |
|---|---|---|---|---|
| **Phase 1** | `engram_fused_weight_kernel.py` | ★☆☆☆☆ | None | Low |
| **Phase 2** | `engram_hash_kernel.py` | ★★☆☆☆ | None | Low–Medium |
| **Phase 3** | `engram_grad_w_reduce_kernel.py` | ★★★☆☆ | None | Medium |
| **Phase 4** | `engram_gate_fwd_kernel.py` (forward only) | ★★★★☆ | Phase 1 | High |
| **Phase 5** | `engram_gate_bwd_kernel.py` (backward) | ★★★★★ | Phase 1, 3, 4 | Very High |

Each phase is designed to build on the previous one. The forward gate requires
`fused_weight` (Phase 1). The backward gate requires both `fused_weight` and
`grad_w_reduce` (Phases 1 & 3). The backward also reuses the forward
intermediate tensors.

### Phase dependency graph

```
Phase 1 (fused_weight) ─────────────────────────────────────────────────────┐
                                                                             │
Phase 2 (engram_hash) ──────────── independent ──────────────────────────────┤
                                                                             │
Phase 3 (grad_w_reduce) ────────── independent ──────────────────────────────┤
                                                                             │
Phase 4 (gate_fwd) ─────────────── depends on Phase 1 ───────────────────────┤
                                                                             │
Phase 5 (gate_bwd) ─────────────── depends on Phase 1, 3, 4 ─────────────────┘
```

Phases 1, 2, 3 can be done in parallel. Phases 4 and 5 must be sequential.

---

## 6. Why `engram_fused_weight_kernel.py` Is Phase 1

| Factor | Analysis |
|---|---|
| **Code size** | 59 lines of Python, ~25 lines of actual kernel logic |
| **TileLang complexity** | Lowest — only `vectorized` memory access and `Serial` loop. No shared memory, no warp ops, no async copy, no synchronization |
| **Mathematical complexity** | Simplest possible: elementwise `a[i] = b[i] × c[i]` with type casting |
| **Kernel structure** | 1D grid, all threads independent, no cross-thread communication |
| **CUDA mapping** | Maps directly to standard CUDA: `blockIdx.x`, `threadIdx.x`, `blockDim.x`, vectorized `float2`/`float4` loads/stores |
| **Validation** | Trivially verifiable: `torch.allclose(out, wh.float() * we.float())` |
| **Dependencies** | Zero — completely standalone kernel |
| **Risk** | Minimal — if it breaks, nothing else breaks |

This kernel is the ideal "first CUDA kernel" because it exercises only the
most fundamental CUDA concepts (grid/block/thread decomposition, memory
coalescing, bf16↔fp32 conversion) without any of the complexity that makes
other kernels hard to debug.

---

## 7. Planned `csrc/engram` Directory Structure

```
csrc/
├── CMakeLists.txt                    # Top-level CMake for all CUDA sources
├── engram/
│   ├── fused_weight.cu               # Phase 1: elementwise weight fusion
│   ├── fused_weight.cuh              #   (CUDA kernel implementation)
│   ├── engram_hash.cu                # Phase 2: n-gram hash index computation
│   ├── engram_hash.cuh
│   ├── grad_w_reduce.cu              # Phase 3: gradient reduction + weight multiply
│   ├── grad_w_reduce.cuh
│   ├── engram_gate_fwd.cu            # Phase 4: gate forward kernel
│   ├── engram_gate_fwd.cuh
│   ├── engram_gate_bwd.cu            # Phase 5: gate backward kernel
│   ├── engram_gate_bwd.cuh
│   └── engram_common.cuh             # Shared utilities (e.g., bf16↔fp32 conversion)
├── bindings/
│   └── engram_bindings.cpp           # pybind11 bindings for all engram kernels
└── utils/
    └── cuda_utils.cuh                # Common CUDA helpers (div_ceil, grid config, etc.)
```

### Python-side structure (parallel to existing code)

After migration, the Python wrapper files in `tile_kernels/engram/` will import
from the compiled `.so` module instead of calling `tilelang.jit` kernels:

```
tile_kernels/engram/
├── __init__.py                       # Re-exports (unchanged API)
├── engram_fused_weight_kernel.py     # Updated: imports CUDA kernel via pybind
├── engram_hash_kernel.py             # Updated: imports CUDA kernel via pybind
├── engram_gate_kernel.py             # Updated: imports CUDA kernel via pybind
├── engram_grad_w_reduce_kernel.py    # Updated: imports CUDA kernel via pybind
```

The existing test files in `tests/engram/` will continue to work without
modification, since the Python API signature remains identical.

### Build system

Use `torch.utils.cpp_extension.load_inline` or a `setuptools` + CMake approach.
The binding layer will be thin — each Python function calls the corresponding
CUDA kernel via pybind11.

---

## 8. Testing Strategy

### 8a. Existing tests (unchanged)

All existing tests in `tests/engram/` will remain the same. The migration is
API-compatible, so these tests serve as the primary regression suite:

| Test file | What it covers |
|---|---|
| `test_engram_fused_weight.py` | Phase 1: correctness + benchmark |
| `test_engram_hash.py` | Phase 2: correctness + benchmark |
| `test_engram_grad_w_reduce.py` | Phase 3: correctness + benchmark |
| `test_engram_gate_fwd.py` | Phase 4: forward correctness + benchmark |
| `test_engram_gate_bwd.py` | Phase 5: backward correctness + benchmark |

Run all engram tests with:
```bash
pytest tests/engram/ -v
```

Run benchmarks with:
```bash
pytest tests/engram/ -v --benchmark --benchmark-only
```

### 8b. Per-phase validation checklist

For each migration phase:

1. **Compile** the CUDA kernel — no build errors.
2. **Run correctness test** — the existing pytest must pass identically to the
   TileLang version.
3. **Run benchmark test** — bandwidth/throughput must be >= TileLang version.
4. **Edge cases**: zero tokens (`num_tokens = 0`), minimum hidden sizes, etc.
5. **CI parity**: the TileLang kernel path and CUDA kernel path should produce
   bitwise-identical results where possible, or within `1e-5` relative error
   for floating-point ops.

### 8c. Comparison methodology

During migration, both the old TileLang kernel and new CUDA kernel will coexist
behind a feature flag (e.g., environment variable `TK_USE_CUDA_KERNEL=1`).

```python
def fused_weight(weight_hidden, weight_embed):
    if os.getenv('TK_USE_CUDA_KERNEL', '0') == '1':
        return _fused_weight_cuda(weight_hidden, weight_embed)
    return _fused_weight_tilelang(weight_hidden, weight_embed)
```

This allows A/B comparison in CI and easy rollback if issues are discovered.
Once a phase is fully validated, the TileLang path is removed and the CUDA path
becomes the default.

### 8d. Smoke test

A single smoke test that exercises the full `EngramGateFn` autograd path
(forward -> backward -> weight gradient accumulation) will catch any integration
issues between the migrated kernels:

```python
def test_engram_gate_full_autograd():
    """Full integration test: fwd + bwd + weight grad accumulation."""
    from tile_kernels.modeling.engram import engram_gate
    ...
```

### 8e. Performance regression criteria

| Metric | Threshold |
|---|---|
| Kernel execution time | Must not exceed TileLang baseline + 5% |
| Memory bandwidth | Must not fall below TileLang baseline - 5% |
| Numerical accuracy vs reference | `torch.allclose(rtol=1e-5, atol=1e-5)` |

---

## Appendix A: TileLang Features Used by Each Kernel

| Feature | `fused_weight` | `engram_hash` | `grad_w_reduce` | `gate_fwd` | `gate_bwd` |
|---|---|---|---|---|---|
| `T.prim_func` | yes | yes | yes | yes | yes |
| `T.Kernel` | yes | yes | yes | yes | yes |
| `T.alloc_local` | yes | yes | | yes | yes |
| `T.alloc_shared` | | | yes | yes | yes |
| `T.alloc_fragment` | | | yes | | |
| `T.alloc_var` | | | | | yes |
| `T.vectorized` | yes | | | yes | yes |
| `T.serial` | | yes | yes | yes | yes |
| `T.unroll` | | yes | | | yes |
| `T.Parallel` | | | yes | | |
| `T.Pipelined` | | | yes | | |
| `T.async_copy` | | | | yes | yes |
| `T.ptx_wait_group` | | | | yes | yes |
| `T.warp_reduce_sum` | | | | yes | yes |
| `T.copy` | | yes | yes | | yes |
| `T.clear` | | | yes | yes | yes |
| `T.Select` | | | | | yes |
| `T.Fragment` | | | | | yes |
| `T.StridedTensor` | | | | yes | yes |
| `T.dynamic` | | yes | | yes | yes |
| `T.thread_return` | | yes | | | |
| `T.get_thread_binding` | yes | yes | | yes | yes |
| `T.get_warp_idx` | | | | | yes |
| `T.get_lane_idx` | | | | | yes |
| `T.sync_threads` | | | | | yes |
| `T.rsqrt` | | | | yes | |
| `T.sigmoid` | | | | yes | |
| `T.bitwise_xor` | | yes | | | |
| `T.cast` | yes | yes | | | |
| `T.copysign` | | | | yes | |
| `T.clamp` | | | | yes | |
| `T.sqrt` | | | | yes | yes |
| `T.abs` | | | | yes | yes |

*This table serves as a reference for which CUDA features each migration phase requires.*
