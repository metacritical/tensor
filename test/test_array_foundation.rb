# Standalone N-D shape/storage checks. Run after rebuilding tensor_ext.
require_relative "../lib/tensor"

module TensorArrayFoundation
  module_function

  def assert_equal(expected, actual, context)
    raise "#{context}: expected #{expected.inspect}, got #{actual.inspect}" unless expected == actual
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

  def test_canonical_nd_metadata_and_matrix_only_dimensions
    {"float64" => [-2.0, 3.0], "float32" => [-2.0, 3.0],
     "int16" => [-2, 3], "int8" => [-2, 3]}.each do |dtype, vector_values|
      vector = tensor(vector_values, dtype)
      cube = tensor([[[vector_values[0], vector_values[1]]],
                     [[vector_values[1], vector_values[0]]]], dtype)
      [[vector, [2], 2], [cube, [2, 1, 2], 4]].each do |value, dims, count|
        assert_equal dtype, value.dtype, "#{dtype} dtype"
        assert_equal dims, value.shape, "#{dtype} canonical dims"
        assert_equal dims.length, value.rank, "#{dtype} rank"
        assert_equal count, value.size, "#{dtype} element count"
        assert_raises(ArgumentError, "#{dtype} rank #{dims.length} row_count") { value.row_count }
        assert_raises(ArgumentError, "#{dtype} rank #{dims.length} column_count") { value.column_count }
      end
    end
    matrix = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert_equal 2, matrix.row_count, "rank-two row count"
    assert_equal 3, matrix.column_count, "rank-two column count"
  end

  def test_nd_elementwise_values_preserve_shape
    ["float64", "float32"].each do |dtype|
      [1, 3].each do |rank_class|
        values = rank_class == 1 ? [-2.0, 3.0, 0.0, -4.0] :
          [[[-2.0, 3.0]], [[0.0, -4.0]]]
        other_values = rank_class == 1 ? [5.0, -2.0, 1.0, 3.0] :
          [[[5.0, -2.0]], [[1.0, 3.0]]]
        expected_subtract = rank_class == 1 ? [-7.0, 5.0, -1.0, -7.0] :
          [[[-7.0, 5.0]], [[-1.0, -7.0]]]
        expected_product = rank_class == 1 ? [-10.0, -6.0, 0.0, -12.0] :
          [[[-10.0, -6.0]], [[0.0, -12.0]]]
        expected_scaled = rank_class == 1 ? [-4.0, 6.0, 0.0, -8.0] :
          [[[-4.0, 6.0]], [[0.0, -8.0]]]
        expected_relu_grad = rank_class == 1 ? [0.0, 1.0, 0.0, 0.0] :
          [[[0.0, 1.0]], [[0.0, 0.0]]]
        input = tensor(values, dtype)
        other = tensor(other_values, dtype)
        {subtract: [input.subtract(other), expected_subtract],
         hadamard: [input.hadamard(other), expected_product],
         scale: [input.scale(2), expected_scaled],
         relu_grad: [input.relu_grad, expected_relu_grad]}.each do |method, (result, expected)|
          assert_equal input.shape, result.shape, "#{dtype} #{input.rank}D #{method} shape"
          assert_equal expected, result.to_a, "#{dtype} #{input.rank}D #{method} values"
          assert_equal dtype, result.dtype, "#{dtype} #{input.rank}D #{method} dtype"
        end
        assert_equal values, input.to_a, "#{dtype} #{input.rank}D source remains unchanged"
        assert_equal other_values, other.to_a, "#{dtype} #{input.rank}D other remains unchanged"
      end
    end
  end

  def test_rank_two_transpose_and_rectangular_matmul
    ["float64", "float32"].each do |dtype|
      left = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype)
      right = tensor([[2.0, 3.0], [4.0, 5.0], [6.0, 7.0]], dtype)
      transposed = left.transpose
      assert_equal [3, 2], transposed.shape, "#{dtype} transpose shape"
      assert_equal [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]], transposed.to_a,
                   "#{dtype} transpose values"
      result = left.matmul(right, backend: :cpu)
      assert_equal [2, 2], result.shape, "#{dtype} rectangular matmul shape"
      assert_equal [[28.0, 34.0], [64.0, 79.0]], result.to_a,
                   "#{dtype} rectangular matmul values"
    end
  end

  def test_reshape_accepts_dimensions_or_array_and_infers_one_axis
    input = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    by_args = input.reshape(3, 2)
    by_array = input.reshape([3, 2])
    inferred = input.reshape(3, -1)
    leading = input.reshape([-1, 3, 1])
    {by_args: [by_args, [3, 2], [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]],
     by_array: [by_array, [3, 2], [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]],
     inferred: [inferred, [3, 2], [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]],
     leading: [leading, [2, 3, 1], [[[1.0], [2.0], [3.0]], [[4.0], [5.0], [6.0]]]]}.each do |name, (result, dims, values)|
      assert_equal dims, result.shape, "#{name} shape"
      assert_equal values, result.to_a, "#{name} row-major values"
      assert_equal input.dtype, result.dtype, "#{name} dtype"
    end
    assert_equal [2, 3], input.shape, "reshape leaves source shape intact"
    assert_equal [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], input.to_a,
                 "reshape leaves source values intact"
  end

  def test_reshape_and_flatten_are_independent_copies
    ["float64", "float32", "int16", "int8"].each do |dtype|
      source = tensor([[1, 2], [3, 4]], dtype)
      reshaped = source.reshape([4])
      flat = source.flatten
      assert_equal [4], reshaped.shape, "#{dtype} reshaped rank-one shape"
      assert_equal [4], flat.shape, "#{dtype} flatten rank-one shape"
      assert_equal [1, 2, 3, 4], reshaped.to_a, "#{dtype} reshaped values"
      assert_equal [1, 2, 3, 4], flat.to_a, "#{dtype} flattened values"
      reshaped[0] = 9
      assert_equal 1, source[0, 0], "#{dtype} reshape must not share source data"
      assert_equal 1, flat[0], "#{dtype} reshape must not share flatten data"
      flat[1] = 8
      assert_equal 2, source[0, 1], "#{dtype} flatten must not share source data"
      assert_equal 2, reshaped[1], "#{dtype} flatten must not share reshape data"
      source[1, 1] = 7
      assert_equal 4, flat[3], "#{dtype} source must not change flattened copy"
      assert_equal 4, reshaped[3], "#{dtype} source must not change reshaped copy"
    end
    vector = tensor([1.0, 2.0])
    vector.flatten[0] = 9.0
    assert_equal [1.0, 2.0], vector.to_a, "flatten copies even rank-one source"
  end

  def test_reshape_rejects_invalid_shapes
    input = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    {mismatch: [4, 2], repeated_inference: [-1, -1],
     zero_axis: [0, 6], negative_axis: [-2, 3],
     nondivisible_inference: [-1, 4]}.each do |name, dims|
      assert_raises(ArgumentError, "reshape rejects #{name}") { input.reshape(*dims) }
    end
    assert_raises(ArgumentError, "reshape rejects zero axis in array") { input.reshape([2, 0, 3]) }
    assert_raises(ArgumentError, "reshape rejects absent dimensions") { input.reshape }
  end
end

methods = TensorArrayFoundation.singleton_methods.grep(/^test_/).sort
failures = []
methods.each do |name|
  begin
    TensorArrayFoundation.public_send(name)
    puts "#{name}: OK"
  rescue StandardError => error
    failures << name
    warn "#{name}: FAILED (#{error.class}: #{error.message})"
  end
end
abort "#{failures.size} of #{methods.size} array foundation tests failed" unless failures.empty?
puts "All #{methods.size} array foundation tests passed."
