# Standalone rank-zero and empty-axis tests. Run only after rebuilding tensor_ext.
require_relative "../lib/tensor"

module TensorScalarEmptyTests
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

  def test_rank_zero_dtype_scalar_index_and_item
    {"float64" => 1.5, "float32" => 1.5, "int16" => -7, "int8" => -7}.each do |dtype, number|
      created = Tensor.from_array(number, dtype)
      zero = Tensor.zeros(shape: [], dtype: dtype)
      [[created, number], [zero, dtype.start_with?("float") ? 0.0 : 0]].each do |value, expected|
        assert_equal [], value.shape, "#{dtype} scalar shape"
        assert_equal 0, value.rank, "#{dtype} scalar rank"
        assert_equal 1, value.size, "#{dtype} scalar count"
        assert_equal dtype, value.dtype, "#{dtype} scalar dtype"
        assert_equal expected, value.to_a, "#{dtype} scalar to_a is a number"
        assert_equal expected, value.item, "#{dtype} scalar item"
        assert_equal expected, value[], "#{dtype} zero-index read"
        value.send(:[]=, number)
        assert_equal number, value[], "#{dtype} zero-index write"
      end
    end
    assert_equal 3.0, Tensor.from_array([3.0]).item, "rank-one singleton item"
    assert_equal 5.0, Tensor.from_array([[5.0]]).item, "rank-two singleton item"
    assert_raises(ArgumentError, "item rejects zero elements") { Tensor.zeros(shape: [0]).item }
    assert_raises(ArgumentError, "item rejects multiple elements") { Tensor.from_array([1, 2]).item }
    assert_raises(ArgumentError, "rank-zero indexing rejects indices") do
      Tensor.from_array(1.0)[0]
    end
  end

  def test_zero_dimension_constructors_and_nested_empty_arrays
    ["float64", "float32", "int16", "int8"].each do |dtype|
      {"vector" => [[0], []], "matrix" => [[2, 0], [[], []]],
       "cube" => [[2, 0, 3], [[], []]]}.each do |name, (dims, expected)|
        value = Tensor.zeros(shape: dims, dtype: dtype)
        assert_equal dims, value.shape, "#{dtype} #{name} zero dims"
        assert_equal 0, value.size, "#{dtype} #{name} zero count"
        assert_equal expected, value.to_a, "#{dtype} #{name} nested empty values"
      end
      from_nested = Tensor.from_array([[], []], dtype)
      assert_equal [2, 0], from_nested.shape, "#{dtype} nested empty inference"
      assert_equal [[], []], from_nested.to_a, "#{dtype} nested empty values"
    end
    assert_equal [0, 2], Tensor.new(0, 2, dtype: "float32").shape,
                 "Tensor.new permits zero rows"
    assert_equal [2, 0], Tensor.new(2, 0, dtype: "float32").shape,
                 "Tensor.new permits zero columns"
    assert_equal [2, 0], Tensor.from_arrays([[], []], 32).shape,
                 "from_arrays zero columns"
    assert_equal [0, 2], Tensor.build(0, 2, dtype: "float64") { |_row, _col| 1.0 }.shape,
                 "Tensor.build zero rows"
    assert_equal [2, 0], Tensor.build(2, 0, dtype: "float64") { |_row, _col| 1.0 }.shape,
                 "Tensor.build zero columns"
  end

  def test_reshape_zero_count_and_scalar_cases
    singleton = Tensor.from_array([7.0])
    scalar = singleton.reshape([])
    assert_equal [], scalar.shape, "reshape singleton to scalar"
    assert_equal 7.0, scalar.item, "reshape scalar value"
    scalar.send(:[]=, 9.0)
    assert_equal 7.0, singleton[0], "reshape scalar remains a copy"
    matrix = Tensor.from_array([[[1.0]]]).reshape(1, 1)
    assert_equal [[1.0]], matrix.to_a, "reshape scalar-compatible nonempty dims"

    empty = Tensor.zeros(shape: [0, 2], dtype: "int16")
    [[0, 2], [2, 0], [1, 0, 3], [0]].each do |dims|
      reshaped = empty.reshape(dims)
      assert_equal dims, reshaped.shape, "empty reshape #{dims.inspect} shape"
      assert_equal 0, reshaped.size, "empty reshape #{dims.inspect} count"
    end
    inferred = empty.reshape(2, -1)
    assert_equal [2, 0], inferred.shape, "unique inferred zero axis"
    assert_raises(ArgumentError, "zero times inferred zero is ambiguous") do
      empty.reshape(0, -1)
    end
    assert_raises(ArgumentError, "zero element count cannot become scalar") do
      empty.reshape([])
    end
    assert_raises(ArgumentError, "nonzero count cannot reshape to zero") do
      singleton.reshape(0)
    end
  end

  def test_zero_length_slices_and_view_copy_boundaries
    base = Tensor.from_array([[1.0, 2.0], [3.0, 4.0]])
    trailing = base.slice(axis: 0, start: 2, length: 0)
    assert_equal [0, 2], trailing.shape, "boundary slice shape"
    assert_equal [], trailing.to_a, "boundary slice values"
    assert_equal true, trailing.view?, "boundary slice remains view"
    empty_inner = base.slice(axis: -1, start: -1, length: 0)
    assert_equal [2, 0], empty_inner.shape, "negative start zero length shape"
    assert_equal [[], []], empty_inner.to_a, "negative start zero length values"
    assert_raises(FrozenError, "empty view still read-only") do
      empty_inner.send(:initialize, 2, 2, dtype: "float64")
    end
    [trailing.dup, trailing.clone, trailing.to_dtype("float32"), trailing.flatten,
     trailing.reshape(0, 2)].each do |copy|
      assert_equal 0, copy.size, "empty view dense copy count"
      assert_equal false, copy.view?, "empty view dense copy ownership"
      assert_equal true, copy.contiguous?, "empty view dense copy layout"
    end
    one = Tensor.from_array([[[5.0]]])
    scalar_view = one.slice(axis: 0, start: 0, length: 1).permute(2, 1, 0)
    assert_equal 5.0, scalar_view.item, "singleton view item"
  end

  def test_empty_transpose_matmul_softmax_and_loss
    [[0, 3], [2, 0]].each do |dims|
      empty = Tensor.zeros(shape: dims, dtype: "float64")
      transposed = empty.transpose
      assert_equal dims.reverse, transposed.shape, "empty transpose #{dims.inspect} shape"
      assert_equal 0, transposed.size, "empty transpose #{dims.inspect} count"
      assert_equal false, transposed.view?, "transpose remains copy"
      assert_equal dims, transposed.transpose.shape, "empty double transpose #{dims.inspect} shape"
      softened = empty.softmax
      assert_equal dims, softened.shape, "empty softmax #{dims.inspect} shape"
      assert_equal 0, softened.size, "empty softmax #{dims.inspect} count"
      assert_raises(ArgumentError, "empty cross entropy #{dims.inspect}") do
        empty.cross_entropy_loss([])
      end
    end
    zero_rows = Tensor.zeros(shape: [0, 3], dtype: "float32")
    nonempty = Tensor.from_array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    product = zero_rows.matmul(nonempty.to_dtype("float32"), backend: :cpu)
    assert_equal [0, 2], product.shape, "zero output rows matmul"
    assert_equal [], product.to_a, "zero output rows values"
    zero_inner = Tensor.zeros(shape: [2, 0], dtype: "float64")
    zero_inner_rhs = Tensor.zeros(shape: [0, 3], dtype: "float64")
    product = zero_inner.matmul(zero_inner_rhs, backend: :cpu)
    assert_equal [2, 3], product.shape, "zero inner dimension matmul"
    assert_equal [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], product.to_a,
                 "zero inner dimension returns zeros"
    assert_raises(RuntimeError, "ANE rejects zero-size matmul") do
      zero_inner.matmul(zero_inner_rhs, backend: :ane)
    end
  end
end

methods = TensorScalarEmptyTests.singleton_methods.grep(/^test_/).sort
failures = []
methods.each do |name|
  begin
    TensorScalarEmptyTests.public_send(name)
    puts "#{name}: OK"
  rescue StandardError => error
    failures << name
    warn "#{name}: FAILED (#{error.class}: #{error.message})"
  end
end
abort "#{failures.size} of #{methods.size} scalar/empty tests failed" unless failures.empty?
puts "All #{methods.size} scalar/empty tests passed."
