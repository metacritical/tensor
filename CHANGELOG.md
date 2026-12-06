# Changelog

## 0.3.0

### Breaking changes from 0.2.0

- `require "tensor"` no longer defines or replaces top-level `Matrix`. Use `Tensor` for native tensors, or `require "tensor/matrix"` for explicit conversion to and from the actual Ruby `Matrix` and `Vector` classes.
- Tensor `*` is broadcast elementwise multiplication. Use `matmul` (or `multiply`) for a matrix product. CPU matmul now also broadcasts leading batch axes; Metal and ANE remain rank-two only.
- Tensor shapes can be rank zero, empty, or N-dimensional. Total scalar count is `size`; indexed scalar assignment cannot resize a tensor. Slice/axis views are read-only; use `dup` for a writable copy. `relu` returns a new tensor; use `relu!` to mutate an owned tensor.

### Added and improved

- Fixed-shape `map_values!` on owned tensors updates existing views without partially writing block results that fail numeric conversion. Added a repeatable Metal/macOS and Linux arm64/amd64 build harness.
- Idiomatic Range literals such as `Tensor[0...6].step(2)`, shape-based `Tensor.build`, rank-one `slice` with positional arguments, and standard Ruby `sum`/`min`/`max` call forms alongside native axis reductions.
- Opt-in `.to_tensor` conversion for Ruby numeric values and collections, including `1.step(10, 2).to_tensor`, with no global core-class patches.
- Ruby-style constructors, range reads on vectors, explicit N-D indexing and gather, broadcasting, reductions and scans, mask comparisons and `where`, and integer `argmin`/`argmax`.
- CPU linear algebra, opt-in Metal Performance Shaders float32 matrix multiplication, and scoped device selection. Existing Accelerate, optional OpenBLAS, portable C, and experimental ANE paths are documented separately.
- Seeded sampling, safe numeric NumPy files and safetensors weights, and a small opt-in differentiation and training layer.
- A versioned MRI C API for extension-to-extension buffer interoperability (resolver requires MRI 3.3+), with a compile-tested consumer example.
- A gem-first documentation site with language-aware code highlighting, 14 runnable tutorial chapters, NumPy migration recipes, and a Ruby compatibility ledger.
