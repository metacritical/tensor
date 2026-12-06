# Standalone elementwise broadcast and reduction tests. Run after rebuilding tensor_ext.
require_relative "../lib/tensor"

module TensorBroadcastReduceTests
  module_function

  def assert_equal(expected, actual, context)
    raise "#{context}: expected #{expected.inspect}, got #{actual.inspect}" unless expected == actual
  end

  def assert_close(expected, actual, tolerance, context)
    raise "#{context}: expected #{expected.inspect}, got #{actual.inspect}" unless (expected - actual).abs <= tolerance
  end

  def assert_raises(error_class, context)
    begin
      yield
    rescue error_class
      return
    end
    raise "#{context}: expected #{error_class}"
  end

  def tensor(values, dtype = "float64")
    Tensor.from_array(values, dtype)
  end

  def test_binary_tensor_broadcast_and_aliases
    ["float32", "float64"].each do |dtype|
      left = tensor([[[2.0, 4.0, 8.0]], [[10.0, 20.0, 40.0]]], dtype)
      right = tensor([1.0, 2.0, 4.0], dtype)
      cases = {
        add: [left.add(right), [[[3.0, 6.0, 12.0]], [[11.0, 22.0, 44.0]]]],
        plus: [left + right, [[[3.0, 6.0, 12.0]], [[11.0, 22.0, 44.0]]]],
        subtract: [left.subtract(right), [[[1.0, 2.0, 4.0]], [[9.0, 18.0, 36.0]]]],
        minus: [left - right, [[[1.0, 2.0, 4.0]], [[9.0, 18.0, 36.0]]]],
        hadamard: [left.hadamard(right), [[[2.0, 8.0, 32.0]], [[10.0, 40.0, 160.0]]]],
        times: [left * right, [[[2.0, 8.0, 32.0]], [[10.0, 40.0, 160.0]]]],
        divide: [left.divide(right), [[[2.0, 2.0, 2.0]], [[10.0, 10.0, 10.0]]]],
        slash: [left / right, [[[2.0, 2.0, 2.0]], [[10.0, 10.0, 10.0]]]]
      }
      cases.each do |name, (result, expected)|
        assert_equal [2, 1, 3], result.shape, "#{dtype} #{name} broadcast shape"
        assert_equal expected, result.to_a, "#{dtype} #{name} broadcast values"
        assert_equal dtype, result.dtype, "#{dtype} #{name} broadcast dtype"
      end
      assert_equal [[[2.0, 4.0, 8.0]], [[10.0, 20.0, 40.0]]], left.to_a,
                   "#{dtype} input unchanged"
    end
    matrix = tensor([[1.0, 2.0], [3.0, 4.0]])
    assert_equal [[7.0, 10.0], [15.0, 22.0]], matrix.multiply(matrix).to_a,
                 "legacy multiply remains matrix multiplication"
    assert_equal [[1.0, 4.0], [9.0, 16.0]], (matrix * matrix).to_a,
                 "operator star is elementwise"
  end

  def test_mixed_float_dtype_promotion_and_rhs_scalars
    float32 = tensor([2.0, 4.0], "float32")
    float64 = tensor([1.0, 2.0], "float64")
    [[float32 + float64, [3.0, 6.0]],
     [float32 - float64, [1.0, 2.0]],
     [float32 * float64, [2.0, 8.0]],
     [float32 / float64, [2.0, 2.0]]].each do |result, expected|
      assert_equal "float64", result.dtype, "mixed floating dtype promotion"
      assert_equal expected, result.to_a, "mixed floating dtype result"
    end
    ["float32", "float64"].each do |dtype|
      input = tensor([2.0, 4.0], dtype)
      {plus: [input + 2, [4.0, 6.0]], minus: [input - 2, [0.0, 2.0]],
       times: [input * 2, [4.0, 8.0]], divide: [input / 2, [1.0, 2.0]]}.each do |name, (value, expected)|
        assert_equal expected, value.to_a, "#{dtype} scalar #{name} result"
        assert_equal dtype, value.dtype, "#{dtype} scalar #{name} dtype"
      end
      assert_equal [3.5, 5.5], (input + Rational(3, 2)).to_a,
                   "#{dtype} Ruby real Numeric scalar"
    end
  end

  def test_scalar_zero_dimension_and_incompatible_shapes
    scalar = tensor(2.0)
    vector = tensor([1.0, 3.0])
    assert_equal [], (scalar + tensor(3.0)).shape, "scalar plus scalar remains rank zero"
    assert_equal 5.0, (scalar + tensor(3.0)).item, "scalar plus scalar value"
    assert_equal [3.0, 5.0], (scalar + vector).to_a, "scalar broadcasts over vector"
    assert_equal [3.0, 5.0], (vector + scalar).to_a, "vector broadcasts scalar tensor"
    empty = Tensor.zeros(shape: [2, 0, 3], dtype: "float32")
    singleton = Tensor.zeros(shape: [1, 1, 3], dtype: "float32")
    result = empty + singleton
    assert_equal [2, 0, 3], result.shape, "zero axis versus singleton broadcasts to zero"
    assert_equal [[], []], result.to_a, "zero axis broadcast empty values"
    assert_raises(ArgumentError, "non-singleton mismatched dimension") do
      tensor([[1.0, 2.0], [3.0, 4.0]]) + tensor([1.0, 2.0, 3.0])
    end
    assert_raises(ArgumentError, "zero dimension versus non-singleton") do
      empty + Tensor.zeros(shape: [1, 2, 3], dtype: "float32")
    end
    integers = tensor([1, 2], "int16")
    [:add, :subtract, :hadamard, :divide].each do |name|
      assert_raises(ArgumentError, "integer arithmetic #{name} rejected") do
        integers.public_send(name, integers)
      end
    end
  end

  def test_broadcast_views_and_offsets_read_logical_elements
    base = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    view = base.slice(axis: 0, start: 1, length: 2).permute(1, 0)
    assert_equal [[4.0, 7.0], [5.0, 8.0], [6.0, 9.0]], view.to_a,
                 "noncontiguous offset view fixture"
    result = view + tensor([10.0, 20.0])
    assert_equal [[14.0, 27.0], [15.0, 28.0], [16.0, 29.0]], result.to_a,
                 "broadcast uses logical order of offset view"
    assert_equal [3, 2], result.shape, "broadcast view output shape"
    assert_equal false, result.view?, "broadcast output owns storage"
    base[1, 0] = 40.0
    assert_equal 40.0, view[0, 0], "view still observes source"
    assert_equal 14.0, result[0, 0], "result independent of source mutation"
  end

  def test_reduction_axes_keepdims_and_dtype
    float = tensor([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]], "float32")
    summed = float.sum(axis: [0, -1])
    assert_equal [2], summed.shape, "multi-axis sum shape"
    assert_equal [14.0, 22.0], summed.to_a, "multi-axis sum values"
    assert_equal "float64", summed.dtype, "sum accumulates and outputs float64"
    kept = float.mean(axis: [0, 2], keepdims: true)
    assert_equal [1, 2, 1], kept.shape, "multi-axis mean keepdims shape"
    assert_equal [[[3.5], [5.5]]], kept.to_a, "multi-axis mean values"
    assert_equal "float64", kept.dtype, "mean outputs float64"
    assert_equal 36.0, float.sum, "full sum"
    assert_equal 4.5, float.mean, "full mean"
    unchanged = float.sum(axis: [])
    assert_equal float.shape, unchanged.shape, "empty axis list preserves shape"
    assert_equal float.to_a, unchanged.to_a, "empty axis list preserves values"
    assert_equal "float64", unchanged.dtype, "empty sum still outputs float64"
    integer = tensor([[1, 2], [3, 4]], "int16")
    assert_equal "float64", integer.sum(axis: 0).dtype, "integer sum promotes to float64"
    assert_equal [4.0, 6.0], integer.sum(axis: 0).to_a, "integer sum values"
    assert_equal "float64", integer.mean(axis: 1).dtype, "integer mean promotes to float64"
    assert_equal [1.5, 3.5], integer.mean(axis: 1).to_a, "integer mean values"
    assert_equal "int16", integer.min(axis: 0).dtype, "min preserves integer dtype"
    assert_equal [1, 2], integer.min(axis: 0).to_a, "min values"
    assert_equal "int16", integer.max(axis: 1).dtype, "max preserves integer dtype"
    assert_equal [2, 4], integer.max(axis: 1).to_a, "max values"
  end

  def test_reductions_on_views_and_negative_axes
    base = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    view = base.slice(axis: 0, start: 1, length: 2).permute(1, 0)
    assert_equal [15.0, 24.0], view.sum(axis: 0).to_a, "offset view axis-zero sum"
    assert_equal [5.5, 6.5, 7.5], view.mean(axis: -1).to_a,
                 "offset view negative-axis mean"
    assert_equal [7.0, 8.0, 9.0], view.max(axis: -1).to_a,
                 "offset view negative-axis max"
    assert_equal [4.0, 5.0, 6.0], view.min(axis: 1).to_a,
                 "offset view axis-one min"
  end

  def test_empty_reduction_groups_and_nan_propagation
    empty_groups = Tensor.zeros(shape: [2, 0], dtype: "float32")
    sum = empty_groups.sum(axis: 1)
    assert_equal [2], sum.shape, "sum empty groups output shape"
    assert_equal [0.0, 0.0], sum.to_a, "sum empty groups identity"
    mean = empty_groups.mean(axis: 1)
    assert_equal [2], mean.shape, "mean empty groups output shape"
    assert_equal true, mean.to_a.all?(&:nan?), "mean empty groups returns NaNs"
    [:min, :max].each do |name|
      assert_raises(ArgumentError, "#{name} rejects empty reduction groups") do
        empty_groups.public_send(name, axis: 1)
      end
    end
    empty_outputs = Tensor.zeros(shape: [0, 2], dtype: "int8")
    [:min, :max].each do |name|
      result = empty_outputs.public_send(name, axis: 1)
      assert_equal [0], result.shape, "#{name} empty output shape"
      assert_equal [], result.to_a, "#{name} empty output values"
      assert_equal "int8", result.dtype, "#{name} empty output dtype"
    end
    source = tensor([[Float::NAN, 2.0], [1.0, 3.0]])
    [:sum, :mean, :min, :max].each do |name|
      result = source.public_send(name, axis: 0).to_a
      assert_equal true, result[0].nan?, "#{name} NaN propagates"
    end
  end

  def test_rank_zero_and_invalid_reduction_axes
    scalar = tensor(5.0)
    assert_equal [], scalar.sum(as: :tensor).shape, "rank-zero full sum shape"
    assert_equal 5.0, scalar.sum, "rank-zero full sum value"
    assert_equal 5.0, scalar.mean(axis: []), "rank-zero no-axis mean"
    assert_equal 5.0, scalar.min(axis: []), "rank-zero no-axis min"
    assert_equal 5.0, scalar.max, "rank-zero full max"
    assert_raises(ArgumentError, "rank-zero integer axis invalid") { scalar.sum(axis: 0) }
    vector = tensor([1.0, 2.0])
    [[0, 0], [1], [-2]].each do |axes|
      assert_raises(ArgumentError, "invalid axes #{axes.inspect}") { vector.sum(axis: axes) }
    end
    assert_raises(ArgumentError, "out-of-range integer axis") { vector.mean(axis: 1) }
  end
end

methods = TensorBroadcastReduceTests.singleton_methods.grep(/^test_/).sort
failures = []
methods.each do |name|
  begin
    TensorBroadcastReduceTests.public_send(name)
    puts "#{name}: OK"
  rescue StandardError => error
    failures << name
    warn "#{name}: FAILED (#{error.class}: #{error.message})"
  end
end
abort "#{failures.size} of #{methods.size} broadcast/reduce tests failed" unless failures.empty?
puts "All #{methods.size} broadcast/reduce tests passed."
