# Standalone numeric comparison, immutable boolean mask, and where tests.
# Run with: ruby -I. test/test_mask.rb (after parent adds the Mask implementation).
require_relative "../lib/tensor"

module TensorMaskTests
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

  def assert_rejected(context)
    begin
      yield
    rescue TypeError, ArgumentError, NoMethodError, FrozenError
      return
    end
    raise "#{context}: expected a rejected operation"
  end

  def test_named_comparisons_and_dtype_independent_scalar_precision
    {"float64" => [1.0, 2.0, 3.0], "float32" => [1.0, 2.0, 3.0],
     "int16" => [1, 2, 3], "int8" => [1, 2, 3]}.each do |dtype, values|
      tensor = Tensor.from_array(values, dtype)
      {eq: [false, true, false], ne: [true, false, true],
       lt: [true, false, false], le: [true, true, false],
       gt: [false, false, true], ge: [false, true, true]}.each do |method, expected|
        result = tensor.public_send(method, 2)
        assert_equal Tensor::Mask, result.class, "#{dtype} #{method} returns separate Mask"
        assert_equal false, result.is_a?(Tensor), "#{dtype} #{method} is not Tensor"
        assert_equal [3], result.shape, "#{dtype} #{method} shape"
        assert_equal expected, result.to_a, "#{dtype} #{method} scalar values"
      end
      assert_equal values, tensor.to_a, "#{dtype} named comparisons leave input unchanged"
    end
    float32 = Tensor.from_array([1.0], "float32")
    precise = 1.0 + 2.0**-25
    assert_equal [true], float32.lt(precise).to_a,
                 "Ruby scalar comparison does not first narrow to float32"
    int8 = Tensor.from_array([127], "int8")
    assert_equal [true], int8.lt(128).to_a, "scalar comparison does not narrow into int8"
    assert_equal [false], int8.eq(128).to_a, "out-of-dtype scalar remains numeric"
    assert_equal [true], Tensor.from_array([-128], "int8").lt(-127).to_a,
                 "signed integer comparison"
  end

  def test_ieee_nan_and_no_boolean_truthiness_of_tensor
    value = Tensor.from_array([Float::NAN, Float::INFINITY, -Float::INFINITY, 0.0], "float64")
    assert_equal [false, true, true, true], value.eq(value).to_a, "NaN unequal to itself"
    assert_equal [true, false, false, false], value.ne(value).to_a, "NaN not-equal to itself"
    assert_equal [false, false, true, false], value.lt(0).to_a, "NaN unordered for less-than"
    assert_equal [false, true, false, true], value.ge(0).to_a, "NaN unordered for greater-or-equal"
    nan_mask = Tensor.scalar(Float::NAN, dtype: "float32").eq(Float::NAN)
    assert_equal [], nan_mask.shape, "float32 NaN comparison keeps scalar mask"
    assert_equal false, nan_mask.item, "float32 NaN scalar comparison is false"
    # Ruby's ordinary == and object truthiness are intentionally not replaced.
    tensor = Tensor.from_array([1, 2], "int16")
    assert_equal true, !!tensor, "Tensor itself remains a truthy Ruby object"
    assert_equal false, tensor.equal?(tensor.eq(1)), "named equality does not return a Tensor"
  end

  def test_mask_rank_zero_empty_iteration_index_and_immutability
    scalar = Tensor.scalar(4, dtype: "int16").ge(4)
    assert_equal [], scalar.shape, "rank-zero mask shape"
    assert_equal 0, scalar.ndim, "rank-zero mask ndim"
    assert_equal 1, scalar.size, "rank-zero mask size"
    assert_equal true, scalar.to_a, "rank-zero mask to_a boolean"
    assert_equal true, scalar.item, "rank-zero mask item boolean"
    assert_equal true, scalar[], "rank-zero mask complete coordinate access"
    assert_equal [true], scalar.each.to_a, "rank-zero mask flat enumeration"
    assert_equal 1, scalar.count, "rank-zero mask Enumerable count"
    assert_equal true, scalar.all?, "rank-zero mask all? without block"
    assert_equal true, scalar.any?, "rank-zero mask any? without block"
    assert_rejected("rank-zero mask rejects coordinate mutation") { scalar.send(:[]=, false) }
    assert_raises(ArgumentError, "rank-zero mask rejects extra coordinate") { scalar[0] }

    mask = Tensor.from_array([[1, 2], [3, 4]], "int8").gt(2)
    assert_equal [2, 2], mask.shape, "matrix mask shape"
    assert_equal 2, mask.ndim, "matrix mask rank"
    assert_equal 4, mask.size, "matrix mask element count"
    assert_equal [[false, false], [true, true]], mask.to_a, "nested Ruby boolean conversion"
    assert_equal [false, false, true, true], mask.each.to_a, "logical flat iteration"
    assert_equal 2, mask.count(true), "count true via Enumerable"
    assert_equal false, mask[0, -1], "negative index each complete coordinate"
    assert_equal true, mask[-1, -1], "negative index last coordinate"
    assert_equal false, mask.all?, "mask all? booleans without block"
    assert_equal true, mask.any?, "mask any? booleans without block"
    assert_rejected("mask forbids assignment") { mask[0, 0] = true }
    assert_equal true, mask.frozen?, "Mask instance is frozen"
    assert_equal true, mask.dup.frozen?, "duplicated Mask remains immutable"
    assert_equal true, mask.shape.frozen?, "Mask shape cannot be mutated"
    assert_raises(ArgumentError, "mask.item only for single element") { mask.item }
    assert_raises(ArgumentError, "mask rejects partial matrix coordinates") { mask[0] }

    empty = Tensor.zeros([2, 0, 3], dtype: "float32").eq(0)
    assert_equal [2, 0, 3], empty.shape, "empty mask retains axes"
    assert_equal [[], []], empty.to_a, "empty mask nested arrays"
    assert_equal 0, empty.size, "empty mask element count"
    assert_equal [], empty.each.to_a, "empty mask iteration"
    assert_equal true, empty.all?, "empty mask all? identity"
    assert_equal false, empty.any?, "empty mask any? identity"
    assert_raises(ArgumentError, "empty mask has no item") { empty.item }
  end

  def test_broadcast_numeric_comparisons_and_strided_view
    source = Tensor.from_array([[1, 2, 3], [4, 5, 6]], "int16")
    vector = Tensor.from_array([2, 2, 6], "int8")
    assert_equal [[false, true, false], [false, false, true]], source.eq(vector).to_a,
                 "mixed integer dtype trailing-axis comparison"
    assert_equal [[true, false, true], [false, false, false]], source.lt(vector).to_a,
                 "comparison broadcasts vector over rows"
    left = source.slice(axis: 0, start: 1, length: 1).permute(1, 0)
    assert_equal [3, 1], left.shape, "strided comparison fixture shape"
    assert_equal [[false, true, false], [false, false, false], [false, false, false]],
                 left.eq(Tensor.from_array([1, 4, 7], "float64")).to_a,
                 "strided data broadcasts against rank-one Tensor"
    assert_equal [[true], [true], [true]], left.gt(3).to_a,
                 "comparison reads strided offset view"
    assert_equal [[], []], Tensor.zeros([2, 0, 3]).eq(Tensor.zeros([1, 1, 3])).to_a,
                 "zero axis broadcasts against singleton"
    assert_equal [], Tensor.scalar(2).lt(Tensor.scalar(1)).shape,
                 "tensor scalar versus tensor scalar keeps rank zero"
    assert_raises(ArgumentError, "incompatible non-singleton shapes") do
      source.eq(Tensor.zeros([4]))
    end
  end

  def test_mask_boolean_operations_broadcast_and_type_rejections
    first = Tensor.from_array([[0, 1, 2], [2, 1, 0]]).gt(0)
    second = Tensor.from_array([1, 1, 0]).eq(1)
    assert_equal [[false, true, false], [true, true, false]], (first & second).to_a,
                 "boolean AND trailing broadcast"
    assert_equal [[true, true, true], [true, true, false]], (first | second).to_a,
                 "boolean OR trailing broadcast"
    assert_equal [[true, false, true], [false, false, false]], (first ^ second).to_a,
                 "boolean XOR trailing broadcast"
    assert_equal [[true, false, false], [false, false, true]], (~first).to_a,
                 "boolean NOT preserves shape"
    assert_equal false, (first & second).is_a?(Tensor), "mask operations stay Masks"
    assert_equal [], (Tensor.scalar(1).gt(0) & Tensor.scalar(1).lt(0)).shape,
                 "rank-zero mask logic"
    assert_equal [[], []], (Tensor.zeros([2, 0, 3]).eq(0) &
                            Tensor.zeros([1, 1, 3]).eq(0)).to_a,
                 "empty mask logic broadcast"
    assert_rejected("Mask AND rejects numbers") { first & 1 }
    assert_rejected("Mask OR rejects Tensor") { first | Tensor.scalar(1) }
    assert_raises(ArgumentError, "Mask operations reject incompatible shapes") do
      first ^ Tensor.zeros([4]).eq(0)
    end
  end

  def test_where_rank_zero_scalar_and_branch_promotion
    truth = Tensor.scalar(3).gt(0)
    assert_equal [], Tensor.where(truth, 5, 7).shape, "where scalar shape"
    assert_equal 5.0, Tensor.where(truth, 5, 7).item, "where scalar true result"
    assert_equal "float64", Tensor.where(truth, 5, 7).dtype, "two Ruby scalar branches default float64"
    assert_equal 7.0, Tensor.where(~truth, 5, 7).item, "where scalar false result"
    mask = Tensor.from_array([0, 1, 0, 1], "int8").gt(0)
    integer_branch = Tensor.from_array([1, 2, 3, 4], "int8")
    result = Tensor.where(mask, integer_branch, -1)
    assert_equal [4], result.shape, "where vector shape"
    assert_equal [(-1), 2, (-1), 4], result.to_a, "where vector values"
    assert_equal "int8", result.dtype, "integer scalar fitting branch keeps int8"
    assert_equal "float64", Tensor.where(mask, integer_branch, 0.25).dtype,
                 "fractional scalar promotes integer tensor branch to float64"
    assert_equal [0.25, 2.0, 0.25, 4.0],
                 Tensor.where(mask, integer_branch, 0.25).to_a,
                 "fractional false branch retains value"
    assert_equal "float64", Tensor.where(mask,
      Tensor.from_array([2, 3, 4, 5], "float64"),
      Tensor.from_array([6, 7, 8, 9], "float32")).dtype,
      "float64 dominates float32 branch"
    assert_equal "int16", Tensor.where(mask,
      Tensor.from_array([2, 3, 4, 5], "int16"), integer_branch).dtype,
      "int16 dominates int8 branch"
  end

  def test_where_three_input_broadcast_views_and_empty
    mask = Tensor.from_array([[1, 0, 1], [0, 1, 0]], "int8").eq(1)
    selected = Tensor.where(mask, Tensor.from_array([10, 20, 30], "float32"),
                            Tensor.scalar(-1, dtype: "float32"))
    assert_equal [2, 3], selected.shape, "where broadcasts mask, vector and scalar"
    assert_equal [[10.0, -1.0, 30.0], [-1.0, 20.0, -1.0]], selected.to_a,
                 "where broadcasts three inputs in logical order"
    assert_equal "float32", selected.dtype, "matching tensor branches preserve dtype"
    base = Tensor.from_array([[1, 2, 3], [4, 5, 6]], "float64")
    view = base.permute(1, 0)
    view_mask = view.gt(2)
    assert_equal [[0.0, 4.0], [0.0, 5.0], [3.0, 6.0]],
                 Tensor.where(view_mask, view, 0).to_a,
                 "where selects from strided branch and mask"
    selected_view = Tensor.where(view_mask, view, 0)
    base[1, 0] = 7
    assert_equal 4.0, selected_view[0, 1],
                 "where result is independent from strided input storage"
    assert_equal [[10.0, -1.0, 30.0], [-1.0, 20.0, -1.0]], selected.to_a,
                 "unrelated where result remains unchanged"
    empty = Tensor.zeros([2, 0, 3], dtype: "int8")
    empty_result = Tensor.where(empty.eq(0), empty, Tensor.zeros([1, 1, 3], dtype: "int16"))
    assert_equal [2, 0, 3], empty_result.shape, "where empty output shape"
    assert_equal "int16", empty_result.dtype, "where empty output dtype still promotes"
    assert_equal [[], []], empty_result.to_a, "where empty output nested conversion"
  end

  def test_large_empty_shape_and_scalar_range_guards
    huge = Tensor.zeros([5_000_000, 0]).eq(0)
    raise 'Expected shape to survive without materializing anything' unless huge.shape == [5_000_000, 0] && huge.size.zero?
    assert_raises(RangeError, 'Boxed mask output is bounded') { huge.to_a }
    source = Tensor[1, dtype: :int8]
    assert_raises(RangeError, 'Integer branch checked before selection') { Tensor.where(source.eq(1), source, 128) }
  end

  def test_argument_errors_and_no_implicit_mask_boolean_conversions
    tensor = Tensor.from_array([1, 2], "int8")
    mask = tensor.eq(1)
    [nil, true, false, "1", Complex(1, 1), [1, 2], mask].each do |operand|
      assert_rejected("numeric comparison rejects #{operand.inspect}") { tensor.eq(operand) }
    end
    assert_rejected("where requires Mask condition") { Tensor.where(tensor, 1, 0) }
    assert_rejected("where rejects Ruby Array branch") { Tensor.where(mask, [1, 2], 0) }
    assert_rejected("where rejects boolean branch") { Tensor.where(mask, true, 0) }
    assert_raises(ArgumentError, "where rejects incompatible three-input shape") do
      Tensor.where(mask, Tensor.zeros([3]), 0)
    end
    assert_raises(ArgumentError, "where rejects second incompatible branch") do
      Tensor.where(mask, 0, Tensor.zeros([3]))
    end
    assert_equal [true, false], mask.to_a, "invalid operations did not mutate mask"
    assert_equal [1, 2], tensor.to_a, "invalid operations did not mutate Tensor"
  end
end

methods = TensorMaskTests.singleton_methods.grep(/^test_/).sort
failures = []
methods.each do |name|
  begin
    TensorMaskTests.public_send(name)
    puts "#{name}: OK"
  rescue StandardError => error
    failures << name
    warn "#{name}: FAILED (#{error.class}: #{error.message})"
  end
end
abort "#{failures.size} of #{methods.size} Mask tests failed" unless failures.empty?
puts "All #{methods.size} Mask tests passed."
