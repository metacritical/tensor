# Backend availability, targets, and benchmarks

## What has actually run on this machine

The `:metal` device was validated locally on an Apple M2 Pro using public Metal Performance Shaders (MPS). It supports **rank-two float32 matrix multiplication only** on the default GPU, with synchronous upload, execution, completion, and CPU result readback. It does not provide GPU-resident arrays or general GPU tensor operations. The path does not depend on MLX. Accelerate CPU and experimental ANE are independent paths with separate operation/shape constraints. CPU remains the default.

There is **no implemented NVIDIA/CUDA, OpenCL, or AMD ROCm backend**. The M2 Pro is not a CUDA validation host, and a Linux target build or test under emulation cannot demonstrate NVIDIA GPU correctness or performance. For a future non-Apple GPU backend, start with CUDA/cuBLAS on a real NVIDIA-equipped Linux runner and verify dtype, shape, buffer ownership, synchronization, errors, numerical parity and packaging there. Deprioritize OpenCL, particularly on macOS where Apple has deprecated it; consider AMD ROCm later if actual deployment demand and a suitable AMD validation runner emerge. These are sequencing considerations, not claims of current support.

[MLX-C](https://github.com/ml-explore/mlx-c) is a separate CMake-built binding to MLX. A future integration would need an optional dependency and explicit memory ownership, device/stream residency, evaluation, error, and packaging contracts. No MLX-C installation was available in the normal local toolchain paths during this assessment; direct MPS met the scoped macOS GEMM use case using system frameworks. MLX-C is not implemented as a TensorRB backend, and it should not be presented as an already-tested CUDA bridge.

## End-to-end matmul results

Ruby 3.4.8, Apple M2 Pro, macOS 26.6.2, `OMP_NUM_THREADS=1`, five calls after warm-up per shape. Measurements include result allocation and synchronous GPU staging/copy-back. The sampled values matched CPU in this run.

| Square order | Accelerate CPU median | Metal median |
| ---: | ---: | ---: |
| 64 | 0.004 ms | 1.067 ms |
| 256 | 0.049 ms | 2.222 ms |
| 512 | 0.192 ms | 3.402 ms |
| 1024 | 1.579 ms | 5.268 ms |

Reproduce with `TENSOR_BENCH_ITERATIONS=5 OMP_NUM_THREADS=1 ruby -I. benchmark/matmul.rb 64 256 512 1024`. CPU remains the default. No-GVL execution is deferred: buffer pinning and mutation rules must prevent another Ruby thread from replacing or changing a buffer in use by a native kernel. Metal selection does not make execution asynchronous.

## Target validation is not cross-compilation or GPU parity

Run the target validation wrapper for each environment you can actually provide:

```sh
bash scripts/check-target.sh linux/arm64
bash scripts/check-target.sh linux/amd64
bash scripts/check-target.sh macos
```

These commands select a target check; they do not magically cross-compile a portable Ruby native extension from one host for every ABI or test a GPU that is not present. A Ruby target must compile and load the native extension on that platform or in a target-compatible container/emulated environment with its own Ruby ABI and dependencies. Container execution and CPU emulation can exercise the named target's packaging, build and CPU behavior, but are not a substitute for native hardware validation or CUDA, Metal, ANE, or ROCm parity/performance. A successful macOS Metal result says nothing about a hypothetical Linux GPU path; run GPU-specific tests on actual supported hardware. The public RubyGems **0.2.0** release does not include this development-checkout Metal path.

All 29 suites passed on the local M2 Pro with Metal required (MRI 3.4.8) and in CPU-only `linux/arm64` and emulated `linux/amd64` containers (MRI 3.4.13). The Metal harness intentionally disables ANE to verify that it is independent. A Windows build and non-Apple GPU execution have not been tested.

## Packaging and Spinel

A local gem archive was built, unpacked, and compiled in portable mode. The resulting extension loaded under Ruby 3.4.8. The local Ruby 3.4.8 package writer had an unrelated missing OpenSSL dylib, so the system RubyGems tool was used only to create the archive, not to run TensorRB.

Spinel `2026.09.12+4533 (50efd5577)` generated C for a pure Ruby source smoke test. With Tensor on the include path, its compile stopped at `cannot load such file -- tensor_ext` under `--require-gate`. The CRuby extension ABI is not a standalone Spinel binding. A separate C/FFI or runtime-specific adapter is needed before a Tensor workload can be benchmarked under Spinel.
