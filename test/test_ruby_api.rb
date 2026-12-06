# Standalone Ruby-first Tensor API regression checks. Run after a fresh build.
require_relative "../lib/tensor"

module TensorRubyApiTests
  module_function

  def assert(condition, context)
    raise context unless condition
  end

  def assert_equal(expected, actual, context)
    assert(expected == actual, "#{context}: expected #{expected.inspect}, got #{actual.inspect}")
  end

  def assert_raises(error_class, context)
    begin
      yield
    rescue error_class
      return
    end
    raise "#{context}: expected #{error_class}"
  end

  def test_bracket_and_explicit_array_constructors
    {matrix: [Tensor[[1, 2], [3, 4]], [2, 2], [[1, 2], [3, 4]]],
     vector: [Tensor[10, 20], [2], [10, 20]],
     singleton: [Tensor[7], [1], [7]],
     empty: [Tensor[], [0], []],
     single_array: [Tensor[[1, 2]], [1, 2], [[1, 2]]],
     splatted_vector: [Tensor[*[1, 2]], [2], [1, 2]],
     explicit_vector: [Tensor.array([1, 2]), [2], [1, 2]],
     explicit_row: [Tensor.array([[1, 2]]), [1, 2], [[1, 2]]]}.each do |name, (value, dims, expected)|
      assert_equal dims, value.shape, "#{name} shape"
      assert_equal dims.length, value.ndim, "#{name} dimension count"
      assert_equal expected, value.to_a, "#{name} nested values"
      assert_equal dims.inject(1, :*), value.size, "#{name} element count"
      assert_equal "float32", value.dtype, "#{name} default dtype"
    end
    data = [1, 2]
    constructed = Tensor.array(data, dtype: "float64")
    data[0] = 99
    assert_equal [1.0, 2.0], constructed.to_a, "array constructor owns numeric values"
    assert_equal "float64", constructed.dtype, "explicit array dtype"
    assert_equal 7.0, Tensor.scalar(7, dtype: "float64").item, "explicit scalar values"
    assert_equal [], Tensor.scalar(7).shape, "scalar rank zero"
  end

  def test_ruby_range_construction
    assert_equal [0.0, 2.0, 4.0], Tensor[0...6].step(2).to_a,
                 "exclusive range leaves out the endpoint"
    assert_equal [0.0, 2.0, 4.0, 6.0], Tensor[0..6].step(2).to_a,
                 "inclusive range includes the reachable endpoint"
    assert_equal [6, 4, 2], Tensor[6...0, dtype: :int8].step(-2).to_a,
                 "descending range with an explicit negative step"
    assert_equal [1.0, 2.0, 3.0], Tensor[1..3].to_a, "default step is one"
    assert_equal [4.0], Tensor[4..4].step(-2).to_a, "inclusive singleton"
    assert_equal [0], Tensor[4...4].shape, "exclusive singleton is empty"
    assert_equal [], Tensor[6..0].to_a, "step pointing away from endpoint"
    ranges = [0.0..0.3, 0.0...0.3, Rational(3, 10)..Rational(0)]
    ranges.zip([0.1, 0.1, Rational(-1, 10)]) do |range, step|
      expected = range.step(step).map(&:to_f)
      assert_equal expected, Tensor[range, dtype: :float64].step(step).to_a,
                   "fractional values match Ruby Range#step"
    end
    assert_raises(ArgumentError, "step is only for range-backed literals") { Tensor[1, 2].step(2) }
    assert_raises(ArgumentError, "step uses a chained call, not a keyword") { Tensor[0..6, step: 2] }
    assert_raises(ArgumentError, "an explicitly nil step is invalid") { Tensor[0..6].step(nil) }
    literal = Tensor[0..6]
    yielded = []
    assert_equal literal, literal.step(3) { |value| yielded << value }, "block form returns receiver"
    assert_equal [0, 3, 6], yielded, "block visits stepped values"
    assert_equal [0, 2, 4, 6], literal.dup.step(2).to_a, "dup preserves range origin"
    assert_raises(ArgumentError, "failed writes do not lose origin") { literal[12] = 0 }
    assert_equal [0, 3, 6], literal.step(3).to_a, "failed write leaves the range intact"
    literal[1] = 99
    assert_raises(ArgumentError, "edited tensor is no longer range-backed") { literal.step(2) }
    changed = Tensor[-3..3]
    changed.relu!
    assert_raises(ArgumentError, "in-place ReLU invalidates the range") { changed.step(2) }
    reused = Tensor[0..3]
    reused.send(:initialize, 1, 2)
    assert_raises(ArgumentError, "reinitialization invalidates the range") { reused.step(2) }
    raise "Range constructor should not expose a separate factory" if Tensor.respond_to?(:from_range)
    assert_raises(ArgumentError, "requires both endpoints") { Tensor[1..] }
    assert_raises(ArgumentError, "requires both endpoints") { Tensor[..6] }
    assert_raises(ArgumentError, "requires real endpoints") { Tensor['a'..'c'] }
    assert_raises(ArgumentError, "requires finite endpoints") { Tensor[1..Float::INFINITY] }
    assert_raises(ArgumentError, "rejects zero step") { Tensor[0..3].step(0) }
    assert_raises(ArgumentError, "rejects nonfinite step") { Tensor[0..3].step(Float::NAN) }
    assert_raises(RangeError, "rejects unaddressable lengths") { Tensor[0..(2**100)] }
  end

  def test_filled_zeros_eye_and_arange
    assert_equal [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                 Tensor.zeros([2, 3]).to_a, "positional zeros"
    assert_equal [[0.0, 0.0], [0.0, 0.0]],
                 Tensor.zeros(shape: [2, 2]).to_a, "existing keyword zeros"
    assert_equal [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
                 Tensor.ones([2, 3]).to_a, "ones matrix"
    assert_equal [1.0, 1.0], Tensor.ones([2], dtype: "float64").to_a,
                 "ones explicit dtype"
    assert_equal [[7.0, 7.0], [7.0, 7.0]],
                 Tensor.full([2, 2], 7).to_a, "full fill"
    assert_equal "int16", Tensor.full([2], 7, dtype: "int16").dtype,
                 "full integer dtype"
    assert_equal [[1.0, 0.0], [0.0, 1.0]], Tensor.eye(2).to_a,
                 "square identity"
    assert_equal [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                 Tensor.eye(2, 3).to_a, "rectangular identity"
    assert_equal [0.0, 1.0, 2.0, 3.0], Tensor.arange(4).to_a,
                 "single-stop exclusive range"
    assert_equal [1.0, 3.0, 5.0], Tensor.arange(1, 6, 2).to_a,
                 "positive-step exclusive range"
    assert_equal [5.0, 3.0, 1.0], Tensor.arange(5, 0, -2).to_a,
                 "negative-step exclusive range"
    assert_equal [], Tensor.arange(0).to_a, "empty range"
    assert_equal "float64", Tensor.arange(3, dtype: "float64").dtype,
                 "range explicit dtype"
    assert_raises(ArgumentError, "range cannot have zero step") { Tensor.arange(0, 2, 0) }
  end

  def test_aliases_transpose_and_simple_scalar_access
    input = Tensor.array([[1.0, 2.0], [3.0, 4.0]], dtype: "float32")
    assert_equal 2, input.ndim, "ndim alias"
    assert_equal input.rank, input.ndim, "ndim agrees with rank"
    assert_equal [2, 2], input.shape, "shape"
    assert_equal 4, input.size, "size"
    converted = input.astype("float64")
    assert_equal "float64", converted.dtype, "astype alias converts dtype"
    converted[0, 0] = 9.0
    assert_equal 1.0, input[0, 0], "astype copy independent"
    transposed = input.t
    assert_equal [[1.0, 3.0], [2.0, 4.0]], transposed.to_a, "t transpose values"
    transposed[0, 0] = 9.0
    assert_equal 1.0, input[0, 0], "t remains independent copy"
    assert_equal 1.0, input.first, "first flat value"
    assert_equal nil, Tensor[].first, "first of empty tensor"
    assert_equal 5.0, Tensor.scalar(5).to_f, "to_f exact-one conversion"
    assert_equal 5, Tensor.array([5]).to_i, "to_i exact-one conversion"
    assert_raises(ArgumentError, "to_f rejects multiple elements") { input.to_f }
    assert_raises(ArgumentError, "to_i rejects empty tensor") { Tensor[].to_i }
  end

  def test_each_is_logical_flat_enumerator_and_block_returns_self
    input = Tensor.array([[1, 2], [3, 4]])
    enumerator = input.each
    assert_equal Enumerator, enumerator.class, "each without block returns Enumerator"
    assert_equal [1.0, 2.0, 3.0, 4.0], enumerator.to_a, "each row-major values"
    collected = []
    returned = input.each { |element| collected << element }
    assert_equal input, returned, "each with block returns receiver"
    assert_equal [1.0, 2.0, 3.0, 4.0], collected, "each yields every element"
    assert(input.is_a?(Enumerable), "Tensor includes Enumerable")
    assert_equal [1.0, 2.0], input.first(2), "Enumerable first(n) uses flat order"
    assert_equal [2.0, 4.0, 6.0, 8.0], input.map { |element| element * 2 },
                 "Enumerable map returns Ruby Array"
    view = input.permute(1, 0)
    assert_equal [1.0, 3.0, 2.0, 4.0], view.each.to_a,
                 "each respects view logical order"
    assert_equal [], Tensor[].each.to_a, "empty iterator"
    assert_equal [7.0], Tensor.scalar(7).each.to_a, "scalar iterator"
  end

  def test_ruby_scalar_coercion_symbols_and_bounded_inspect
    vector = Tensor[1, 2, dtype: :float32]
    assert_equal [2.0, 4.0], (2 * vector).to_a, "scalar on left multiplies elementwise"
    assert_equal [6.0, 5.0], (7 - vector).to_a, "left subtraction preserves order"
    assert_equal [8.0, 4.0], (8 / vector).to_a, "left division preserves order"
    assert_equal "float32", (2 + vector).dtype, "scalar preserves tensor dtype"
    base = Tensor[16_777_216]
    assert_equal [0.0], (16_777_217 - base).to_a, "left scalar converted to float32"
    assert_equal [0.0], (base - 16_777_217).to_a, "right scalar converted to float32"
    assert_equal "int8", vector.astype(:int8).dtype, "symbol cast"
    assert_equal 2, vector.each.size, "enumerator size"
    assert_equal 2, vector.length, "length measures elements"
    assert Tensor[].empty?, "empty tensor is empty"
    assert(!Tensor.scalar(0).empty?, "rank zero is not empty")
    view = Tensor.arange(200).permute(0)
    assert(view.inspect.include?("shape=[200] dtype=float32 view"), "inspect describes metadata")
    assert(view.inspect.include?("...") && view.inspect.size < 160, "inspect preview is bounded")
    assert_raises(ArgumentError, "duplicate shape") { Tensor.zeros([1], shape: [1]) }
    assert_equal 7.0, vector.sum { |value| value + 2 }, "sum uses Ruby block semantics"
    assert_equal 7.0, vector.each.sum { |value| value + 2 }, "Enumerable sum with block via each"
  end

  def test_reduction_scalar_unwrap_and_tensor_opt_in
    input = Tensor.array([[1, 2], [3, 4]], dtype: "float32")
    {sum: 10.0, mean: 2.5, min: 1.0, max: 4.0}.each do |name, expected|
      native = input.public_send(name)
      assert_equal expected, native, "#{name} full reduction scalar"
      assert(native.is_a?(Numeric), "#{name} scalar reduction returns Ruby Numeric")
      explicit = input.public_send(name, as: :tensor)
      assert_equal [], explicit.shape, "#{name} explicit rank-zero tensor"
      assert_equal expected, explicit.item, "#{name} explicit scalar value"
      assert_raises(ArgumentError, "#{name} unknown output mode") do
        input.public_send(name, as: :unsupported)
      end
    end
    assert_equal "float64", input.sum(as: :tensor).dtype, "sum tensor output dtype"
    assert_equal "float32", input.min(as: :tensor).dtype, "min tensor output dtype"
    assert_equal [4.0, 6.0], input.sum(axis: 0).to_a, "axis reduction stays Tensor"
    assert_equal [1.5, 3.5], input.mean(axis: 1).to_a, "axis mean stays Tensor"
    assert_equal [10.0], input.sum(axis: [0, 1], keepdims: true).to_a.flatten,
                 "keepdims prevents scalar unwrap"
    scalar = Tensor.scalar(7)
    assert_equal 7.0, scalar.sum, "rank-zero sum native number"
    assert_equal [], scalar.sum(as: :tensor).shape, "rank-zero sum opt-in Tensor"
  end
end

methods = TensorRubyApiTests.singleton_methods.grep(/^test_/).sort
failures = []
methods.each do |name|
  begin
    TensorRubyApiTests.public_send(name)
    puts "#{name}: OK"
  rescue StandardError => error
    failures << name
    warn "#{name}: FAILED (#{error.class}: #{error.message})"
  end
end
abort "#{failures.size} of #{methods.size} Ruby API tests failed" unless failures.empty?
puts "All #{methods.size} Ruby API tests passed."
