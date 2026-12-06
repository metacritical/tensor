# Tensor Gem (Native Matrix/Tensor Extension)

This repository provides a native Ruby extension for fast matrix/tensor operations, packaged as the `tensor` gem. Matrix multiplication runs on CPU by default, with optional Metal GPU and experimental Apple Neural Engine (ANE) paths on macOS.

[RubyGems package](https://rubygems.org/gems/tensor) · [Project site](https://selfdotsend.com/tensor/) · [API reference](https://selfdotsend.com/tensor/api.html) · [Tutorials](docs/tutorials.html) · [MRI C API](docs/c-api.html)

## Installation

```sh
gem install tensor
```

RubyGems runs `extconf.rb` and compiles the native extension during installation. You need a [C build toolchain](#build-requirements), but you do **not** need to clone the repository or run `make` yourself. For Bundler projects, add `gem "tensor"` to your Gemfile and run `bundle install`.

Try [TensorRB 0.3.0](https://rubygems.org/gems/tensor/versions/0.3.0):

```sh
ruby -rtensor -e 'x = Tensor[[1, 2], [3, 4]]; p x.matmul(x).to_a'
# => [[7.0, 10.0], [15.0, 22.0]]
```

### Build from source (optional)

To contribute, run tests, or try unreleased APIs, clone and build a checkout containing those changes:

```sh
git clone https://github.com/metacritical/tensor.git
cd tensor
ruby extconf.rb
make
```

Run scripts with `ruby -I. -Ilib your_script.rb` to load the checkout instead of the installed gem.

**Upgrading from 0.2.0?** `require "tensor"` no longer installs the legacy top-level `Matrix` alias. Tensor `*` multiplies elementwise; use `matmul` for matrix products. See the [changelog](CHANGELOG.md) for migration notes.

```ruby
require "tensor"

x = Tensor[[1, 2], [3, 4]]
y = Tensor[10, 20]
(x + y).to_a      # => [[11.0, 22.0], [13.0, 24.0]]
x.mean            # => 2.5
x.mean(axis: 1).to_a # => [1.5, 3.5]
x.first           # => 1.0 (first element in logical order)
```

## Think in tensor ranks

```ruby
Tensor.ones(5)                                  # shape [5], rank one
Tensor.scalar(1)                                # shape [], rank zero
Tensor.build([2, 3, 4]) { |b, r, c| b * 100 + r * 10 + c }
```

Creation, views, broadcasting, reductions, and joining support N-dimensional shapes. CPU matmul broadcasts leading batch axes; a matrix product acts on the final two axes. Matrix-only operations are documented separately. `map` is Ruby Enumerable and returns an Array. `map_values` preserves shape and dtype. See the [Ruby compatibility ledger](docs/compatibility.md) and [NumPy migration recipes](docs/numpy.html).

Other MRI C extensions can use the [versioned C API](docs/c-api.html) to construct tensors from native buffers and copy logical bytes out. It is not a standalone C library. See `include/tensor_api.h` and `examples/c_extension/`.

For elementwise comparisons, use `x.gt(0)` or `x.eq(y)` to get an immutable `Tensor::Mask`. Ruby `==` is unchanged. Use `Tensor.where(mask, x, 0)` to select values with broadcasting, or `x.argmax(axis: -1)` to get Ruby integer indices rather than maximum values. See the [comparison lesson](docs/tutorials.html#masks).

### Ruby first, tensor semantics where they matter

```ruby
Tensor[1..10].step(2).to_a                # => [1.0, 3.0, 5.0, 7.0, 9.0]
Tensor.build([2, 3]) { |row, col| row + col }
Tensor[10, 20, 30].slice(1..2).to_a       # => [20.0, 30.0]
Tensor[1, 2, 3].sum(10) { |x| x * x }     # => 24.0
Tensor[1, 2, 3].max(2)                    # => [3.0, 2.0]
```

To use Ruby's own sequence first and convert only at the end, opt into a lexical refinement (no global core-class changes):

```ruby
require "tensor/conversions"
using Tensor::Conversions

1.step(10, 2).to_tensor.to_a         # => [1.0, 3.0, 5.0, 7.0, 9.0]
(1..10).step(2).to_tensor            # Same values, still a Tensor
[[1, 2], [3, 4]].to_tensor           # Shape [2, 2]
Tensor.convert((1..10).step(2))      # Works without the refinement
```

The conversion also supports real scalars, finite numeric ranges, and Ruby `Matrix`/`Vector` objects. A Tensor converts to itself unless `dtype:` is supplied. Unbounded sequences and arbitrary enumerators are not consumed.

The Ruby forms are preferred in new code. Named tensor operations still express shape, axes, dtypes, and device choices without overloading unrelated Ruby behavior. See [Tensors and Ruby Collections](docs/tensors-and-collections.md) for construction, indexing and numerical operations, and [Integrations and File Formats](docs/integrations.md) for Ruby Matrix conversions, file formats and training.

## Ruby Matrix and Vector compatibility

```ruby
require "tensor/matrix"  # also loads tensor and the standard matrix gem

exact = Tensor::Matrix[[Rational(1, 3), 0], [0, 2]]
exact.determinant          # => (2/3), standard Ruby exact arithmetic
exact.row(0)               # => a standard Ruby Vector

native = Tensor.from_matrix(exact, dtype: :float64) # explicit rounding boundary
native.matmul(native)     # native matrix multiplication
native.to_matrix          # independent standard Ruby Matrix

vector = Tensor.from_vector(Tensor::Vector[1, 2, 3], dtype: :float32)
vector.ndim               # => 1
vector.to_vector          # independent standard Ruby Vector
```

`Tensor::Matrix` and `Tensor::Vector` are aliases of the **real standard gem classes**, not accelerated replacements or monkey patches. Their complete Ruby API and exact/object numeric behavior remain implemented by the `matrix` gem. Compatibility is targeted at the 0.4.x API, with 0.4.3 as the tested baseline (`~> 0.4.3` dependency). A separate opt-in refinement can use the native CPU for compatible Float matrix products.

Conversions require an explicit dtype; conversion to floating storage may round rationals or large integers. Complex values are rejected by these conversion helpers until complex Tensor storage exists. Empty matrices and vectors retain their shape on round-trip. `to_matrix` requires rank 2; `to_vector` requires rank 1. Conversion copies data in both directions.

Keep the semantics separate: `Matrix#rank` is mathematical matrix rank; `Tensor#ndim` (also currently `rank`) is dimension count. Standard Matrix `*` is matrix multiplication; Tensor `*` is broadcasted elementwise multiplication; use `.matmul` for matrix multiplication.

**Migration from the legacy alias:** change code that used `Matrix.new(rows, cols, dtype: ...)` to `Tensor.new(...)`, and other native calls to the `Tensor` name. The implicit `Matrix = Tensor` alias has been removed. Rebuild the extension and restart existing Ruby processes; a loaded old native extension cannot be replaced in-process. `require "matrix"` and `require "tensor"` may now occur in either order.

### Optional native Matrix products

```ruby
require "tensor/matrix_acceleration"
using Tensor::MatrixAcceleration  # only in this lexical scope

Matrix[[1.0, 2.0]] * Matrix[[3.0], [4.0]] # => Matrix[[11.0]]
```

This refinement routes compatible, nonempty matrices containing only finite Ruby `Float` values through float64 CPU matmul. Result rounding can differ from the Ruby implementation; copying is involved and speedup is not guaranteed. Exact, mixed-numeric, complex, non-finite, empty and other operands use ordinary Ruby Matrix behavior. This does not change the global classes or accelerate Vector, and explicit Tensor device scopes do not affect the refinement.

## Ruby-first API

| Task | Preferred form |
| --- | --- |
| Literal matrix or vector | `Tensor[[1, 2], [3, 4]]`, `Tensor[10, 20]` |
| Convert existing Ruby data | `Tensor.array(values, dtype: :float64)` |
| Scalar tensor | `Tensor.scalar(3.5)` |
| Allocate or generate | `Tensor.zeros([2, 3])`, `Tensor.ones([2, 3])`, `Tensor.full([2, 3], 7)`, `Tensor.eye(3)`, `Tensor[0...6].step(2)` |
| Inspect shape and dtype | `x.shape`, `x.ndim`, `x.size` / `x.length`, `x.dtype`, `x.inspect` |
| Extract or iterate | `x[0, 1]`, `x.first`, `x.each`, `x.to_a`; `.item`, `.to_f`, and `.to_i` require exactly one element |
| Compute | `x + y`, `2 * x`, `x / 2`, `x.matmul(x.t)`, `x.sum(axis: 0)`, `x.mean` |
| Copy or change layout | `x.dup`, `x.astype(:float64)`, `x.t`, `x.reshape(4)`, `x.flatten` |
| Share a read-only view | `x.permute(1, 0)`, `x.slice(axis: 0, start: 0, length: 1)` |

`Tensor[...]` treats each argument as an element of the outer axis, like Ruby's `Array[]`: `Tensor[[1, 2]]` is a one-row matrix, `Tensor[1, 2]` is a vector, and `Tensor[7]` is a one-element vector. Use `Tensor.array(values)` when the outer array already exists. For numeric sequences, `Tensor[0...6].step(2)` gives `[0.0, 2.0, 4.0]`, while `Tensor[0..6].step(2)` includes `6.0`; descending ranges require an explicit negative step, e.g. `Tensor[6..0].step(-2)`. Both range endpoints and the step must be finite real numbers. `Tensor[range]` is already a usable tensor; `.step(n)` resamples its original Range, including fractional steps and descending ranges. Select dtype inside the brackets if needed, e.g. `Tensor[0...6, dtype: :float64].step(2)`. The older `Tensor.arange(0, 6, 2)` remains for compatibility. Pass dtype names as symbols or strings; `dtype` still returns a string. Most arithmetic is floating-point, with `:int8` and `:int16` supported for storage, conversion, and reductions.

`Tensor` includes `Enumerable`. `each` traverses logical row-major elements (including views), so `first(2)`, `map`, and `select` follow Ruby collection conventions and produce Ruby values or arrays. `to_a` preserves nesting instead. Use `x.sum { |value| value * value }` for a Ruby block, or `x.sum(axis: 0)` for a native axis reduction. `min` and `max` also accept Ruby count and comparator forms.

Existing `from_array(data, dtype)`, `from_arrays(rows, 32_or_64)`, `zeros(shape: ...)`, `to_dtype`, `transpose`, `rank`, and `multiply` remain available. `multiply` is the legacy name for `matmul`, not for elementwise `*`.

## Solve, factor, and sample

```ruby
matrix = Tensor[[4, 2], [2, 3]]
matrix.solve(Tensor[6, 5]).to_a  # => [1.0, 1.0]
matrix.det                     # => 8.0
lower = matrix.cholesky         # matrix ≈ lower.matmul(lower.t)
q, r = matrix.qr                # Reduced factors, on Accelerate builds
u, s, vt = matrix.svd           # Reduced singular value decomposition

require "tensor/random"
Tensor.random([2, 3], seed: 42)
Tensor.randn([2, 3], seed: 42)  # Standard normal samples
```

`solve(rhs)`, `inverse` (`inv`), `determinant` (`det`), and `cholesky` use float64 CPU computation on finite square float tensors. `solve` accepts a vector or multiple right-hand-side columns. LU uses Accelerate LAPACK when available in the build and a portable partial-pivoting implementation otherwise. Singular solve/inverse and non-positive-definite Cholesky raise `ArgumentError`. Cholesky requires a symmetric input. These routines do not use the Metal or ANE device scope. Reduced `qr` and `svd` currently require Accelerate LAPACK and raise `NotImplementedError` on portable builds. They return `[q, r]` and `[u, singular_values, vt]` respectively.

Random sampling accepts `seed:` or an explicit Ruby `Random` via `rng:`, not both. `random` supports a custom finite ascending `range:`. Generated tensors can use `:float32` or `:float64`.

## Save arrays and train small models

```ruby
require "tensor/npy"
Tensor[1, 2, 3].save_npy("example.npy")
Tensor.load_npy("example.npy")

require "tensor/nn"
require "tensor/safetensors"
layer = Tensor::NN::Linear.new(2, 2, seed: 42)
optimizer = Tensor::NN::SGD.new(layer.parameters, lr: 0.2)
input = Tensor[[2, 0], [0, 2]]
30.times do
  optimizer.zero_grad!
  layer.call(input).cross_entropy([0, 1]).backward
  optimizer.step
end
Tensor.save_weights(layer.state_dict, "linear.safetensors")
layer.load_state_dict!(Tensor.load_weights("linear.safetensors"))
```

`.npy` supports row-major float32/64 and int8/16 arrays including scalars and empties, with a 16 MiB payload limit. It does not support object arrays, pickle or Fortran order. Safetensors stores named `F32`, `F64`, `I8` and `I16` weights. It does not export a computation graph or executable model. Both paths were tested with their Python counterparts.

`require "tensor/grad"` enables explicit reverse-mode graphs: `x = Tensor.variable(Tensor[1, 2, 3])`; `(x * x).sum.backward`; `x.grad`. It supports floating broadcast arithmetic, rank-two matmul, ReLU, sum/mean and stable logits cross-entropy. `Tensor#cross_entropy(labels, gradient: true)` returns `[mean_loss, logits_gradient]` without a graph. Gradients accumulate until cleared; non-scalar backward requires a seed tensor of the output shape. This is a small training layer, not a full ML framework, and optimizer updates are CPU-based.

## Devices and matrix multiplication

```ruby
x = Tensor[[1, 2, 3], [4, 5, 6]]
y = Tensor[[2, 3], [4, 5], [6, 7]]

Tensor.devices                   # Available execution devices, always includes :cpu
Tensor.device                    # => :cpu unless inside a device scope
Tensor.device_available?(:metal) # Check this build and host

x.matmul(y, device: :metal)      # One call on the Metal GPU
Tensor.with_device(:metal) do
  x.matmul(y)                    # Metal within this block
  x.matmul(y, device: :cpu)      # Explicit override
end
```

`with_device` is scoped to the current Ruby fiber and restores the previous device even when a block raises. It returns the block's value and optionally yields the canonical device symbol. `:mps` is an alias for `:metal`; `backend:` and `multiply` remain legacy alternatives to `device:` and `matmul`. Do not provide both keywords. An explicit unavailable device raises `RuntimeError`; it never falls back silently.

| Device | Supported matmul | Execution |
| --- | --- | --- |
| `:cpu` | Float32/float64, matching input dtypes; broadcast batch axes for rank ≥ 2 | Accelerate, OpenBLAS, or portable C; inspect with `Tensor.cpu_backend` |
| `:metal` (`:mps`) | Rank-two float32 | Public `MPSMatrixMultiplication` on the default Metal GPU; 512 MiB combined staging limit; opt out with `--disable-metal` |
| `:ane` | Rank-two float32 (float16 computation) | Experimental private ANE runtime; opt out with `--disable-ane` |

This API selects **where matmul runs**, not where a tensor lives. Tensor storage remains CPU-owned. Metal uploads inputs to shared buffers, executes synchronously, and copies the result back. Other operations still use CPU; the scope does not move tensor storage or accelerate reductions, broadcasting, or training. There is currently no CUDA or general MLX backend.

The ANE path uses Apple's private Neural Engine API and IOSurface buffers. Both operands are runtime inputs. Use CPU for float64, exceptional values, or tighter numerical agreement. ANE rejects some shapes and unsupported macOS versions; each dimension is limited to 2048, shapes are padded internally, and the process retains up to eight compiled shapes.

After building, require hardware in tests instead of allowing a skip:

```sh
TENSOR_REQUIRE_METAL=1 OMP_NUM_THREADS=1 ruby -I. test/test_devices.rb
TENSOR_REQUIRE_ANE=1 OMP_NUM_THREADS=1 ruby -I. test/test_tensor.rb
```

### ANE credits

Thanks to [@mechramc](https://github.com/mechramc) and the Orion contributors.
TensorGem adapted Orion's private ANE model loading and request evaluation
sequence from [`core/ane_runtime.m`](https://github.com/mechramc/Orion/blob/4dcc1c2a626c9ee1f35576bd0b290d489db17d08/core/ane_runtime.m).
TensorGem adds its own matrix multiplication program, shape cache, and Ruby
interface. Orion's MIT notice, which credits Murai Labs, is included in
[LICENSE-Orion](LICENSE-Orion).

## N-D Tensor API

- Create tensors by shape:
  - `Tensor.zeros([batch, channels, height, width], dtype: :float32)`
  - `t.shape #=> [b, c, h, w]`, `t.ndim`, `t.size`.
- Build from nested Ruby arrays:
  - `Tensor.array(nested, dtype: :float32)` where `nested` is a rectangular N-D array.
- N-D indexing:
  - `t[batch, channel, i, j]` to get/set a scalar element (Integer indices, including negative indices).
  - `t.to_a` returns nested arrays matching `t.shape`.

Elementwise `scale`, `subtract`, `hadamard`, `relu`, `relu!`, `relu_grad`, and `to_dtype` preserve N-D shapes (floating-point arithmetic only). `matmul`, `transpose`, `row`, `softmax`, and `cross_entropy_loss` reject tensors other than rank 2 rather than silently flattening them. Batched linear algebra and axis-aware softmax remain planned.

### Scalars, empty shapes, broadcasting, and reductions

```ruby
scalar = Tensor.scalar(3.5, dtype: :float64)
scalar.shape                         # => []
scalar.item                          # => 3.5 (also scalar[] and scalar.to_a)
empty = Tensor.zeros([2, 0, 3])
empty.size                           # => 0

x = Tensor[[1, 2], [3, 4]]
y = Tensor[10, 20]
(x + y).to_a                         # => [[11.0, 22.0], [13.0, 24.0]]
x.sum(axis: -1, keepdims: true).to_a   # => [[3.0], [7.0]]
x.mean                               # => 2.5
```

- `item` extracts the value of any tensor with exactly one element. Nested arrays cannot express dimensions after their first empty axis; use `zeros(shape: ...)` to preserve those dimensions. Empty tensors have zero strides and no addressable elements.
- `+`, `-`, `*`, `/` (also `add`, `subtract`, `hadamard`, `divide`) accept floating tensors or a real Ruby scalar on either side. Trailing dimensions must match or be `1`; a zero-length dimension broadcasts against `1` to length zero. Mixed float32/float64 inputs yield float64; a Ruby scalar is converted to the tensor dtype. Integer tensor arithmetic is not implemented. Division uses floating-point `/` semantics, including infinity and NaN.
- `sum`, `mean`, `min`, and `max` return a Ruby number when the result is rank zero, and a tensor otherwise. Use `as: :tensor` to keep a rank-zero result (`x.mean(as: :tensor).item` is the previous form). `axis:` accepts `nil` (all axes), an integer, or an array of distinct integers; negative axes count from the end. `axis: []` reduces no axes. `keepdims: true` retains reduced axes at length one. `sum` and `mean` accumulate in float64 and return float64 even for integer inputs; `min` and `max` preserve dtype. NaN propagates. An empty group sums to `0.0` and has mean `NaN`; its min/max raises `ArgumentError`. A reduction with no output groups returns an empty tensor.
- CPU matmul handles empty operands, including a zero inner dimension (zero-filled result). Explicit `backend: :ane` rejects empty operands. Rank-2 softmax preserves empty shapes; cross-entropy requires a nonempty batch and class axis.

### Reshaping and flattening

```ruby
t = Tensor[[[1, 2], [3, 4]], [[5, 6], [7, 8]]]
t.reshape(4, 2).shape     # => [4, 2]
t.reshape([2, -1]).shape # => [2, 4], infer exactly one dimension
t.flatten.shape         # => [8]
```

`reshape` and `flatten` currently return **independent C-order copies**, including a reshape to the existing shape. They preserve dtype and element count. Shapes accept nonnegative integer dimensions and one optional `-1`. Inference is rejected when an explicit zero dimension makes the result ambiguous. Pass `[]` explicitly to reshape one value to a scalar. No aliasing/view behavior is implied. This is intentionally more conservative than NumPy reshape's view-or-copy behavior.

`row_count` and `column_count` now require rank 2. Use `shape`, `ndim`, and `size` for N-D metadata; trailing axes are no longer represented internally as flattened columns.

### Read-only shared views

```ruby
matrix = Tensor[[1, 2, 3], [4, 5, 6], dtype: :float64]
view = matrix.permute(1, 0)                        # [[1, 4], [2, 5], [3, 6]]
view.strides                                       # => [1, 3], in elements
matrix.slice(axis: 1, start: -2, length: 2)         # [[2, 3], [5, 6]]
```

`permute` takes every axis exactly once (positional or array), and `slice` takes a nonnegative-length range along one axis. Both support negative axes; `slice` also supports a negative start. They share the original buffer without copying. Writes through the source are visible in the view, but writes through the view raise `FrozenError`, even if the Ruby object itself is not frozen. Views keep their buffer alive after the source is collected or reinitialized. Use `dup` for a writable independent copy.

`view?` reports shared-view semantics, while `contiguous?` reports C-order layout (an offset slice can still be contiguous). `transpose`, `reshape`, and `flatten` remain copies; use `permute` for a transposed view. Current compute kernels can materialize strided or offset operands before computing, so a zero-copy view does not imply zero-copy execution.

### Correctness contracts and migration

- **Behavior change:** `relu` now returns an independent tensor and leaves its receiver unchanged. Use `relu!` for the old in-place behavior. `relu!`, indexing assignment, and reinitialization respect `freeze`.
- `dup`, `clone`, and `to_dtype` return independent storage; converting to the existing dtype preserves values. `clone` follows Ruby's frozen-object behavior.
- `dtype` returns a string such as `"float32"`; `ndim` is an alias of tensor `rank` (dimension count, **not** mathematical matrix rank).
- Integer storage reads return Ruby `Integer` values. Integer conversion truncates toward zero and rejects non-finite or out-of-range results rather than wrapping.
- Shapes support 0–64 nonnegative dimensions. Uninitialized `Tensor.allocate` objects reject storage operations until initialized.
- `from_arrays` accepts only bit-width arguments `32` and `64`; unknown keywords/dtypes are rejected rather than silently ignored.
- `cross_entropy_loss(labels)` is a **legacy probability-input** routine. It requires finite probabilities in `[0, 1]` with each row summing to one (absolute tolerance `1e-5`). It returns mean loss and the gradient **with respect to the logits preceding softmax**, `(probabilities - one_hot(labels)) / batch_size`, not the probability-input derivative. The loss clamps the target probability to `1e-7`; at the clamp the returned gradient is not the derivative of that clipped loss. Do not chain another softmax backward pass. A stable fused logits loss is planned with the ML layer.

### Running tests

Use a supported Ruby (3.0 or newer) to build, then run each standalone suite:

```sh
ruby extconf.rb
make
for test in test/test*.rb; do OMP_NUM_THREADS=1 ruby -I. "$test" || exit; done
OMP_NUM_THREADS=4 ruby -I. test/test_lifecycle.rb
```

Tests include numerical values, N-D shapes, copy/freeze behavior, invalid-input handling, and optional Metal and ANE checks. These checks do not constitute full Ruby Matrix or NumPy conformance.

## Single- vs Multi-threaded Execution (OpenMP)

- The C code uses OpenMP (`#pragma omp parallel for`) for:
  - Portable matrix multiplication (`multiply` / `matmul`)
  - Element-wise ops (`subtract`, `hadamard`, `scale`, ReLU, ReLU grad)
  - Cross-entropy loss and gradient
- The number of threads is chosen as:
  - `OMP_NUM_THREADS` (if set by your environment/OpenMP runtime), otherwise
  - `omp_get_max_threads()` at runtime; without OpenMP, native loops run serially.

To force single-threaded execution (for debugging or deterministic benchmarking), set:

```bash
export OMP_NUM_THREADS=1
```

To allow more parallelism (on a machine with many cores), set for example:

```bash
export OMP_NUM_THREADS=8
```

Note: the extension currently runs heavy OpenMP regions under Ruby’s Global VM Lock (GVL), so long-running operations can block other Ruby threads even though native work is parallelised internally. Use separate Ruby processes (e.g., via `Process.fork` or job systems) for true multi-process parallelism.

## Performance and compiler compatibility

Run `OMP_NUM_THREADS=1 ruby -I. benchmark/matmul.rb` to measure synchronized end-to-end speed and sample numerical error. `TENSOR_BENCH_DEVICES=cpu,metal,ane` selects paths; `TENSOR_BENCH_ITERATIONS=7` sets sample count. On the tested M2 Pro, CPU Accelerate was faster than this Metal bridge for square float32 matrices of order 64–1024; Metal buffer allocation, synchronization and copy-back are part of the measurement. There is no automatic GPU routing. Native calls still hold Ruby’s GVL; releasing it safely needs buffer pinning and mutation rules, not just an unchecked unlock around the kernels.

The CRuby extension is not currently compatible with standalone Spinel builds. The installed compiler handled a pure Ruby source smoke test but could not load `tensor_ext`. Compiling Ruby code does not accelerate already-native kernels automatically.

## Verify another build target

```sh
bash scripts/check-target.sh macos       # Requires real Metal hardware
bash scripts/check-target.sh linux/arm64 # Portable CPU in a Linux container
bash scripts/check-target.sh linux/amd64 # Portable CPU; emulated on Apple Silicon
```

Run these from a source checkout. Set `RUBY=/path/to/ruby` to select the macOS MRI, or `CONTAINER_ENGINE=podman` to select a compatible Linux container runtime. Linux uses the target image's Ruby and compiler (`TENSOR_RUBY_IMAGE` overrides the default `ruby:3.4`). The checkout is read-only in the container and each run builds in a fresh scratch directory. These checks don't validate NVIDIA GPU execution. See [backend and target notes](docs/backend_notes.md) for the hardware test requirements.

## Build Requirements

- Ruby with development headers (e.g., via `rbenv`/`rvm` and `ruby-build`).
- A C toolchain:
  - macOS: Xcode Command Line Tools (`xcode-select --install`).
  - Linux: `gcc`, `make`, and standard build tools.
- Optional but recommended:
  - OpenMP runtime (`libomp` on macOS, `libgomp`/`libomp` on Linux) for multi-threaded kernels.
  - OpenBLAS for CPU matrix multiplication on platforms without Accelerate.

On macOS with Homebrew:

```bash
brew install libomp
```

The extension uses the macOS system Accelerate framework without an OpenBLAS dependency. Linux builds can pick up OpenBLAS via `pkg-config` or `OPENBLAS_DIR`.

Configuration switches:

- `--disable-blas`: use the portable CPU multiplication kernel.
- `--disable-openmp`: compile without OpenMP (serial native loops).
- `--disable-metal`: omit the public Metal/MPS GPU path.
- `--disable-ane`: omit the optional private ANE bridge, independent of BLAS/OpenMP.
- `--enable-native`: opt into `-march=native` for a machine-local build. It is off by default; header detection no longer forces AVX2 instructions.

For a portable reference build, configure a clean build directory with `ruby extconf.rb --disable-blas --disable-openmp --disable-ane --disable-metal`, then run the same test suites. Never compare timings from different builds without recording their configuration.
