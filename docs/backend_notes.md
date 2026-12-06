# Backend assessment and benchmarks

## MPS versus MLX-C

The `:metal` device is a public Metal Performance Shaders matrix multiplication path. It supports float32 rank-two products on the default GPU; it does not require MLX or provide device-resident arrays. The bridge accepts results only after the GPU command completes successfully. Accelerate CPU and experimental ANE remain independent paths.

[MLX-C](https://github.com/ml-explore/mlx-c) is a separate CMake-built binding to MLX. It could provide broader GPU operations, lazy evaluation, and a path to CUDA on a supported Linux/NVIDIA host. Integration would require a versioned optional dependency and contracts for memory ownership, device/stream residency, evaluation, error handling, and packaging. No MLX-C installation is exposed by the host's normal toolchain paths and no NVIDIA test host was used. Direct MPS met the macOS GEMM use case with only system frameworks. A general MLX backend and CUDA are not implemented.

## End-to-end matmul results

Ruby 3.4.8, Apple M2 Pro, macOS 26.6.2, `OMP_NUM_THREADS=1`, five calls after warm-up per shape. Measurements include result allocation and synchronous GPU staging/copy-back. The sampled values matched CPU in this run.

| Square order | Accelerate CPU median | Metal median |
| ---: | ---: | ---: |
| 64 | 0.004 ms | 1.067 ms |
| 256 | 0.049 ms | 2.222 ms |
| 512 | 0.192 ms | 3.402 ms |
| 1024 | 1.579 ms | 5.268 ms |

Reproduce with `TENSOR_BENCH_ITERATIONS=5 OMP_NUM_THREADS=1 ruby -I. benchmark/matmul.rb 64 256 512 1024`. CPU remains the default. No-GVL execution is deferred: buffer pinning and mutation rules must prevent another Ruby thread from replacing or changing a buffer in use by a native kernel. Metal selection does not make execution asynchronous.

## Packaging and Spinel

A local gem archive was built, unpacked, and compiled in portable mode. The resulting extension loaded under Ruby 3.4.8. The local Ruby 3.4.8 package writer had an unrelated missing OpenSSL dylib, so the system RubyGems tool was used only to create the archive, not to run TensorRB.

Spinel `2026.09.12+4533 (50efd5577)` generated C for a pure Ruby source smoke test. With Tensor on the include path, its compile stopped at `cannot load such file -- tensor_ext` under `--require-gate`. The CRuby extension ABI is not a standalone Spinel binding. A separate C/FFI or runtime-specific adapter is needed before a Tensor workload can be benchmarked under Spinel.
