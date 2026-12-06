# Standalone correctness checks: ruby test/test_regressions.rb (after rebuilding tensor_ext).
require_relative "../lib/tensor"

module TensorRegressions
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

  def test_same_dtype_conversion_copies_all_storage_types
    {"float64" => [-2.5, 3.25], "float32" => [-2.5, 3.25],
     "int16" => [-25, 32], "int8" => [-25, 32]}.each do |dtype, values|
      original = tensor(values, dtype)
      converted = original.to_dtype(dtype)
      assert_equal dtype, original.dtype, "#{dtype} source dtype"
      assert_equal dtype, converted.dtype, "#{dtype} converted dtype"
      assert_equal [2], converted.shape, "#{dtype} converted shape"
      assert_equal values, converted.to_a, "#{dtype} conversion values"
      converted[0] = 7
      assert_equal values, original.to_a, "#{dtype} conversion must not share storage"
      original[1] = 9
      assert_equal values[1], converted[1], "#{dtype} source must not change copy"
    end
  end

  def test_shape_retention_on_elementwise_results
    {1 => [-2.0, 3.0],
     3 => [[[-2.0, 3.0]], [[4.0, -5.0]]]}.each do |rank, values|
      input = tensor(values)
      other = tensor(values)
      expected = input.shape
      {scale: input.scale(2), subtract: input.subtract(other),
       hadamard: input.hadamard(other), relu_grad: input.relu_grad,
       to_dtype: input.to_dtype("float32")}.each do |method, result|
        assert_equal expected, result.shape, "rank #{rank} #{method} shape"
        assert_equal rank, result.ndim, "rank #{rank} #{method} ndim"
      end
    end
  end

  def test_incompatible_shapes_are_not_flattened
    left = tensor([[[1.0, 2.0]], [[3.0, 4.0]], [[5.0, 6.0]]]) # [3, 1, 2]
    right = tensor([[[1.0, 2.0, 3.0]], [[4.0, 5.0, 6.0]]]) # [2, 1, 3]
    assert_raises(ArgumentError, "subtract incompatible shapes") { left.subtract(right) }
    assert_raises(ArgumentError, "hadamard incompatible shapes") { left.hadamard(right) }
  end

  def test_relu_is_nonmutating_and_relu_bang_is_in_place
    original = tensor([[-2.0, 0.0, 3.0]])
    activated = original.relu
    assert_equal [[-2.0, 0.0, 3.0]], original.to_a, "relu must not mutate receiver"
    assert_equal [[0.0, 0.0, 3.0]], activated.to_a, "relu values"
    assert_equal [1, 3], activated.shape, "relu shape"
    activated[0, 2] = 8.0
    assert_equal 3.0, original[0, 2], "relu result must be independent"
    assert_equal original, original.relu!, "relu! returns receiver"
    assert_equal [[0.0, 0.0, 3.0]], original.to_a, "relu! values"

    vector = tensor([-2.0, 0.0, 3.0])
    assert_equal [3], vector.relu.shape, "rank-one relu shape"
    assert_equal [-2.0, 0.0, 3.0], vector.to_a, "rank-one relu source"
    assert_equal [3], vector.relu!.shape, "rank-one relu! shape"
  end

  def test_frozen_tensor_rejects_mutation
    input = tensor([-2.0, 3.0]).freeze
    assert_raises(FrozenError, "frozen []=") { input[0] = 4.0 }
    assert_raises(FrozenError, "frozen relu!") { input.relu! }
    assert_equal [-2.0, 3.0], input.to_a, "frozen tensor remains intact"
    assert_equal [0.0, 3.0], input.relu.to_a, "pure relu works on frozen input"
  end

  def test_matrix_only_methods_reject_other_ranks
    [tensor([0.4, 0.6]), tensor([[[0.4, 0.6]]])].each do |input|
      assert_raises(ArgumentError, "transpose rank #{input.rank}") { input.transpose }
      assert_raises(ArgumentError, "row rank #{input.rank}") { input.row(0) }
      assert_raises(ArgumentError, "softmax rank #{input.rank}") { input.softmax }
      assert_raises(ArgumentError, "cross_entropy_loss rank #{input.rank}") do
        input.cross_entropy_loss([0])
      end
    end
  end

  def test_scalar_indexing_dtype_and_ndim
    ["int8", "int16"].each do |dtype|
      input = tensor([[-3, 7]], dtype)
      assert_equal dtype, input.dtype, "#{dtype} dtype reader"
      assert_equal 2, input.ndim, "#{dtype} ndim"
      assert_equal 2, input.rank, "#{dtype} rank"
      assert_equal(-3, input[0, 0], "#{dtype} scalar value")
      assert_equal Integer, input[0, 0].class, "#{dtype} scalar type"
    end
    ["float32", "float64"].each do |dtype|
      input = tensor([1.0], dtype)
      assert_equal dtype, input.dtype, "#{dtype} dtype reader"
      assert_equal 1, input.ndim, "#{dtype} ndim"
      assert_equal input.rank, input.ndim, "#{dtype} ndim alias"
    end
  end

  def test_cross_entropy_rejects_invalid_probabilities
    {nan: [Float::NAN, 1.0], negative: [-0.1, 1.1],
     above_one: [1.1, -0.1], low_row_sum: [0.2, 0.7],
     high_row_sum: [0.6, 0.6]}.each do |case_name, row|
      probs = tensor([row])
      assert_raises(ArgumentError, "invalid probabilities #{case_name}") do
        probs.cross_entropy_loss([0])
      end
    end
  end

  def test_cross_entropy_clamps_zero_target_probability
    # A valid probability distribution with a zero target remains finite via the
    # documented lower clamp in the log loss; gradient uses original probabilities.
    probs = tensor([[0.0, 1.0]])
    loss, gradient = probs.cross_entropy_loss([0])
    assert_close(-Math.log(1e-7), loss, 1e-12, "zero target loss clamp")
    assert_equal [[-1.0, 1.0]], gradient.to_a, "zero target logit gradient"
  end

  def test_legacy_probability_cross_entropy_logit_gradient
    # This legacy API takes probabilities; its gradient is dL/dlogits = (p - one_hot)/batch.
    [["float64", 1e-12], ["float32", 1e-6]].each do |dtype, tolerance|
      probs = tensor([[0.75, 0.25], [0.2, 0.8]], dtype)
      loss, gradient = probs.cross_entropy_loss([0, 1])
      assert_close(-0.5 * (Math.log(0.75) + Math.log(0.8)), loss, tolerance,
                   "#{dtype} averaged cross entropy")
      assert_equal [2, 2], gradient.shape, "#{dtype} gradient shape"
      [[-0.125, 0.125], [0.1, -0.1]].zip(gradient.to_a).each_with_index do |(expected_row, actual_row), row|
        expected_row.zip(actual_row).each_with_index do |(expected, actual), col|
          assert_close expected, actual, tolerance, "#{dtype} gradient [#{row},#{col}]"
        end
      end
      assert_equal [[0.75, 0.25], [0.2, 0.8]], probs.to_a, "input probabilities unchanged" if dtype == "float64"
    end
  end
end

methods = TensorRegressions.singleton_methods.grep(/^test_/).sort
failures = []
methods.each do |name|
  begin
    TensorRegressions.public_send(name)
    puts "#{name}: OK"
  rescue StandardError => error
    failures << name
    warn "#{name}: FAILED (#{error.class}: #{error.message})"
  end
end
abort "#{failures.length} of #{methods.length} regression tests failed" unless failures.empty?
puts "All #{methods.length} regression tests passed."
