# Integrations and File Formats

`require "tensor"` gives you numerical storage and core operations. Other Ruby interfaces and file formats are explicit opt-ins. The examples below keep conversion, file ownership, numeric dtype, and unsupported features visible rather than treating Tensor as a drop-in NumPy array, standard `Matrix`, or machine-learning estimator.

## Convert Ruby values at the boundary

`require "tensor/conversions"` supplies an explicit `Tensor.convert(value, dtype: nil)` and a *lexical* refinement for `to_tensor`. Loading the file does not globally modify `Numeric`, `Array`, `Range`, or the standard Matrix classes. Put `using Tensor::Conversions` at top level or inside a module/class body, not inside a method.

```ruby
require "tensor/conversions"
using Tensor::Conversions

1.step(10, 2).to_tensor.to_a     # => [1.0, 3.0, 5.0, 7.0, 9.0]
(1..10).step(2).to_tensor.to_a # => [1.0, 3.0, 5.0, 7.0, 9.0]
[1, 2].to_tensor.to_a          # => [1.0, 2.0]
7.to_tensor.shape              # => []
Tensor.convert([1, 2]).to_a    # => [1.0, 2.0], no refinement required
```

Conversion accepts numeric scalars, nested numeric Arrays, finite numeric Ranges, MRI `Enumerator::ArithmeticSequence` objects, and standard Matrix/Vector. It does **not** extend arbitrary Enumerators or accept unbounded sequences. These numerical sources default to float32 except Matrix/Vector, which default to float64. Pass `dtype:` explicitly if precision matters. Already-native `tensor.to_tensor` requires no refinement: without `dtype:` it returns the same object, with an explicit different dtype it casts. `Tensor[0...6].step(2)` remains a direct Range constructor/resampler without a refinement. For exact Rational arithmetic, stay with standard Ruby Matrix; native float conversion can round, and Complex dtype is unsupported.

## Standard Ruby Matrix and Vector

`require "tensor/matrix"` exposes aliases `Tensor::Matrix` and `Tensor::Vector` to the *real* standard classes. It does not replace them, monkeypatch their operators, or add native acceleration by default. Conversion copies into/out of typed native storage; `Tensor.from_matrix(matrix, dtype:)` and `Tensor.from_vector(vector, dtype:)` require an explicit dtype, while `Tensor.convert(matrix)` or the lexical `matrix.to_tensor` default to float64. Empty matrix/vector shapes are preserved where supported.

```ruby
require "tensor/matrix"
exact = Tensor::Matrix[[Rational(1, 3), 0], [0, 2]]
exact.determinant              # => (2/3), exact Ruby arithmetic
native = Tensor.from_matrix(exact, dtype: :float64)
native.shape                   # => [2, 2]
ruby_matrix = native.to_matrix # => a new standard Matrix
```

Standard `Matrix#*` means matrix multiplication; Tensor `#*` is elementwise and `#matmul` performs matrix multiplication. `Matrix#rank` is mathematical rank; Tensor `#rank`/`#ndim` counts axes and `#algebraic_rank` is an approximate numerical rank. The separate `require "tensor/matrix_acceleration"; using Tensor::MatrixAcceleration` refinement may accelerate compatible finite nonempty float64 standard Matrix products on CPU; other cases retain standard Ruby behavior. It does not accelerate Vector, and exact arithmetic stays in Matrix.

## Read and write NumPy `.npy` files

Load `tensor/npy` explicitly for numeric `.npy` interchange through paths or compatible IO. `Tensor.load_npy(source)` constructs a Tensor; `tensor.save_npy(destination)` writes its current numeric shape and dtype. This is *not* NumPy's entire IO subsystem or a Python object loader. Object/pickle arrays, `.npz`, memory mapping and executable model graphs are outside this API.

```ruby
require "tensor/npy"
require "stringio"

buffer = StringIO.new("".b)
Tensor[[1, 2], [3, 4]].save_npy(buffer)
buffer.rewind
Tensor.load_npy(buffer).to_a # => [[1.0, 2.0], [3.0, 4.0]]
```

`to_a` moves data into nested Ruby objects; a scalar returns a Ruby number. Keep large numerical work in Tensor kernels and convert only at the boundary. `.npy` is a numerical exchange file, not a guarantee that Tensor has the NumPy C ABI, ndarray protocol, Array API standard, or every NumPy dtype. NumPy's [I/O reference](https://numpy.org/doc/stable/reference/routines.io.html) and [user guide](https://numpy.org/doc/stable/user/index.html) describe a broader Python ecosystem. See the [NumPy migration guide](numpy.html) for operation-by-operation differences.

## Save named safetensors weights

`require "tensor/safetensors"` adds `Tensor.save_weights(weights, path_or_io, metadata: {})` and `Tensor.load_weights(path_or_io)`. `weights` is a hash of names to numeric Tensors, not executable code or a model graph. A loader returns named tensors; keep architecture, preprocessing, labels, and version information separately when you deploy a model. The implementation validates bounded headers and offsets instead of evaluating serialized Ruby/Python objects.

```ruby
require "tensor/safetensors"
require "stringio"

weights = {"linear.weight" => Tensor[[1, 2], [3, 4]]}
buffer = StringIO.new("".b)
Tensor.save_weights(weights, buffer)
buffer.rewind
Tensor.load_weights(buffer).fetch("linear.weight").shape # => [2, 2]
```

There is no pickle/joblib loader, ONNX exporter, or model inference runtime here. Do not interpret weight files as a complete model or load executable serialization as a fallback.

## Deterministic numeric sampling

`require "tensor/random"` adds `Tensor.random(shape, rng: ..., seed: ..., dtype: ..., range: ...)` for uniform samples and `Tensor.randn(shape, rng: ..., seed: ..., dtype: ...)` for standard-normal samples. Supply either a local Ruby `Random` instance or `seed:`, not both. Seeded calls use a local RNG without invoking the process-global `srand`.

```ruby
require "tensor/random"
a = Tensor.random([2, 3], seed: 17)
b = Tensor.random([2, 3], seed: 17)
a.to_a == b.to_a # => true for the same Ruby/runtime implementation
```

This is not NumPy's `Generator`/BitGenerator or a promise of byte-identical streams across Ruby versions. For a reproducible train/test partition, shuffle Ruby indices with `indices.shuffle(random: Random.new(seed))`, gather rows, and fit preprocessing **only** on training data. Scikit-learn's [user guide](https://scikit-learn.org/stable/user_guide.html) describes estimators, pipelines, evaluation and leakage prevention; TensorRB provides dense numerical primitives, not a scikit-learn `fit`/`predict` protocol or its model catalog.

## Native extension and backend boundaries

The [TensorRB C API](c-api.html) is a versioned MRI extension interface for native buffers, *not* the NumPy C ABI. CPU is the default execution path. Explicit `Tensor.with_device(:metal) { ... }` scopes supported accelerator execution; device availability does not mean the Tensor lives on that device. Metal handles supported rank-two float32 matmul with synchronous transfer; ANE is experimental, hardware/build dependent and narrower still. CPU supports broadcast leading batch dimensions for matmul. Check [`Tensor.devices` and backend details](api.html#backends) before selecting a device; unsupported requests raise rather than silently changing the computation.

For runnable starting points, read [Tensors and Ruby Collections](tensors-and-collections.html), [Learn TensorRB](tutorials.html), and the [API reference](api.html).
