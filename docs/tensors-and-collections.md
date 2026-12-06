# Tensors and Ruby Collections

A `Tensor` is a homogeneous numeric container with a shape. `require "tensor"` loads the native storage plus Ruby-friendly constructors, indexing, `Enumerable` methods, shape helpers, matrix conveniences, and boolean masks. Its elements are stored in float32 or float64 (or storage-oriented int8/int16), rather than arbitrary Ruby objects. Use a Ruby `Array`, `Range`, or standard `Matrix` when its exact/object semantics matter; convert explicitly when you need tensor operations.

## Shape comes first

```ruby
require "tensor"

Tensor.scalar(7).shape             # => []: rank zero, one value
Tensor[7].shape                    # => [1]: one-element vector
Tensor[[7]].shape                  # => [1, 1]: one-row matrix
Tensor[[1, 2], [3, 4]].shape       # => [2, 2]
Tensor.zeros([2, 0, 3]).size       # => 0: an empty axis
Tensor.ones(5).shape               # => [5]
```

`Tensor[...]` normally treats each argument as one outer-axis element, like `Array[]`; `Tensor.array([1, 2])` instead accepts an already assembled Ruby Array and produces a vector. A single finite numeric Range is an intentional special case: `Tensor[0...4]` is a four-element vector, and `Tensor[0..4]` includes the endpoint. `Tensor[0...6].step(2)` resamples the original Range; `.step` is not a general tensor stride. Descending sequences need an explicit negative step (`Tensor[6..0].step(-2)`). A `Tensor[range]` is usable without `.step`. You can specify `dtype: :float64` in the brackets.

Coordinate-based construction is explicit; a single shape argument to `build` can have any rank. The older two-dimensional `build(rows, columns)` defaults to float64, while `build(shape)` defaults to float32.

```ruby
Tensor.build([2, 3]) { |row, column| row * 10 + column }.to_a
# => [[0.0, 1.0, 2.0], [10.0, 11.0, 12.0]]
Tensor.linspace(0, 1, 5).to_a # => [0.0, 0.25, 0.5, 0.75, 1.0]
```

Other shape-preserving factories include `zeros`, `ones`, `full`, `eye`, `diagonal`, and `zeros_like`/`ones_like`/`full_like`. `Tensor.concatenate([a, b], axis: 0)` joins an existing axis; `Tensor.stack([a, b], axis: 0)` adds a new one. They require compatible shapes and matching dtypes and return new storage.

## Ruby iteration versus numeric operations

`Tensor` includes `Enumerable`. `each` yields scalar values in flat logical row-major order, including from a noncontiguous view. `each_index` yields flat offsets, not coordinate tuples; `reverse_each` also iterates flat values. `size`/`length` count all elements, not just the outer dimension. `map` and `select` produce Ruby Arrays; `map_values` returns an independent Tensor of the same shape and dtype, casting the block result under native assignment rules. For owned, unfrozen tensors, `map_values!` stages and casts the block results before writing them into the existing storage. It returns the receiver; any existing views see the updated values. Both mapping forms return sized enumerators without a block. `last` reads flat values; `reverse` instead copies and reverses the *outer axis*.

```ruby
x = Tensor[[1, 2], [3, 4]]
x.each.to_a                  # => [1.0, 2.0, 3.0, 4.0]
x.first(2)                   # => [1.0, 2.0]
x.sum { |n| n * n }          # => 30.0 (Enumerable block)
x.sum(axis: 1).to_a         # => [3.0, 7.0] (native reduction)
x.to_a                      # => [[1.0, 2.0], [3.0, 4.0]]
x.map_values { |n| n * 2 }.to_a # => [[2.0, 4.0], [6.0, 8.0]]
```

`sum`, `min`, and `max` use Ruby `Enumerable` behavior when passed collection-style arguments or blocks, and tensor reduction behavior with axis keywords. Do not combine a Ruby block with reduction keywords. `mean`, `variance`, and `stddev` are numeric tensor reductions; all-axis numeric reductions normally return a Ruby scalar, while axis reductions return Tensors. `as: :tensor` requests a rank-zero tensor where supported. `argmin`/`argmax` return a Ruby Integer for an all-axis reduction or nested Ruby Arrays of Integer for an axis reduction; they do **not** return int8/int16 Tensor indices. Empty groups and nonfinite values have operation-specific rules: consult the [API reference](api.html#reductions).

A scalar `Tensor#to_a` yields its Ruby number, not an Array. `item`, `to_f`, and `to_i` require exactly one element; `to_dtype`/`astype` convert *all* elements into independent typed storage and can round. `dtype` returns a string, even though constructors accept a symbol or string.

## Indexing, copies, and views

Vectors offer Array-like integer and positional Range reads: an out-of-bounds rank-one `[]` returns `nil`, and a positional slice creates an independent writable tensor. Higher ranks require complete integer coordinates; writes remain strict at every rank. For rank-one values, `at`, `fetch`, `fetch_values`, and `values_at` supply familiar Ruby access patterns. For higher ranks, use a full coordinate Array for `fetch([row, column], fallback)`; `dig` checks complete coordinates rather than traversing Ruby objects.

```ruby
v = Tensor[1, 2, 3]
v[1]                     # => 2.0
v[10]                    # => nil
v[0..1].to_a             # => [1.0, 2.0] (independent copy)
v.slice(0, 2).to_a        # => [1.0, 2.0] (independent copy)

base = Tensor[[1, 2, 3], [4, 5, 6]]
view = base.slice(axis: 1, start: 1, length: 2)
view.to_a                 # => [[2.0, 3.0], [5.0, 6.0]]
base[0, 1] = 20
view[0, 0]               # => 20.0 (same storage, read-only view)
```

Named `slice(axis:, start:, length:)` and `select_axis` share read-only storage; `permute`, `swap_axes`, and `move_axis` also produce read-only views. `gather(indices, axis:)`, `reshape`, `flatten`, `expand_dims`, `squeeze`, rank-two `transpose`/`t`, `rotate`, `reverse`, and `dup` own independent data. A contiguous view still shares storage; check `view?` and `contiguous?` separately. `row` and `column` on a matrix return Ruby Arrays, not `Vector` objects.

## Arithmetic and comparison

Tensor `+`, `-`, `*`, `/` broadcast from trailing axes. `*` is elementwise; use `matmul` for matrix multiplication (CPU supports broadcast leading batch axes, while Metal/ANE matmul is rank-two only). Ruby's standard `Matrix#*` retains its separate matrix-product semantics. `rank`/`ndim` report the number of axes, while `algebraic_rank` estimates mathematical matrix rank; `Matrix#rank` is a different mathematical operation that can work on exact Ruby values.

```ruby
scores = Tensor[[1, 2], [3, 4]]
(scores + Tensor[10, 20]).to_a # => [[11.0, 22.0], [13.0, 24.0]]
(scores * scores).to_a         # => [[1.0, 4.0], [9.0, 16.0]]
scores.matmul(scores).to_a     # => [[7.0, 10.0], [15.0, 22.0]]

mask = scores.gt(2)
mask.to_a                     # => [[false, false], [true, true]]
Tensor.where(mask, 1, 0).to_a # => [[0.0, 0.0], [1.0, 1.0]]
```

Named `eq`, `ne`, `lt`, `le`, `gt`, and `ge` return a separate immutable `Tensor::Mask` with boolean elements, not a numeric boolean Tensor. Masks combine with `&`, `|`, `^`, and `~`; these are elementwise, not Ruby's short-circuit `&&`/`||`. A mask object itself is truthy inside `if`: use `mask.item` for one element or inherited `any?`/`all?` for a collection. Ruby `==` is object equality, not elementwise comparison. `Tensor.where(mask, truthy, falsy)` chooses numeric branches and preserves broadcast shape.

For full signatures and backend limits, use the [Ruby API reference](api.html), [tutorials](tutorials.html), and [integration guide](integrations.html).
