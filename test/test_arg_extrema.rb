# Standalone argmin/argmax contract checks. Rebuild tensor_ext first.
require_relative "../lib/tensor"

module TensorArgExtremaTests
  module_function

  def equal(expected, actual, context)
    raise "#{context}: expected #{expected.inspect}, got #{actual.inspect}" unless expected == actual
  end

  def raises(error, context)
    begin
      yield
    rescue error
      return
    end
    raise "#{context}: expected #{error}"
  end

  def test_flat_first_ties_and_flat_indices
    values = Tensor.array([[4, 1, 2], [1, 7, 7]], dtype: :float64)
    equal 1, values.argmin, "global argmin is first flat tie"
    equal 4, values.argmax, "global argmax is first flat tie"
    equal 1, values.permute(1, 0).argmin, "strided global argmin uses logical order"
    equal 3, values.permute(1, 0).argmax, "strided global argmax uses logical order"
    equal 0, Tensor.scalar(11).argmin, "scalar index"
    equal 0, Tensor.scalar(11).argmax, "scalar index max"
    equal 1, Tensor.array([2, -4, 5], dtype: :int16).argmin, "int16 flat min"
    equal 2, Tensor.array([2, -4, 5], dtype: :int8).argmax, "int8 flat max"
  end

  def test_axis_negative_and_keepdims_integer_array
    values = Tensor.array([[4, 1, 2], [1, 7, 7]], dtype: :float32)
    equal [1, 0, 0], values.argmin(axis: 0), "argmin down rows"
    equal [0, 1, 1], values.argmax(axis: 0), "argmax down rows"
    equal [1, 0], values.argmin(axis: -1), "negative axis argmin"
    equal [0, 1], values.argmax(axis: 1), "first per-row max tie"
    equal [[1], [0]], values.argmin(axis: 1, keepdims: true), "keepdims nested shape"
    equal [[0, 1, 1]], values.argmax(axis: 0, keepdims: true), "keepdims axis zero"
    equal [[1]], values.argmin(keepdims: true), "all-axis keepdims"
    equal 0, Tensor.scalar(3).argmax(keepdims: true), "scalar keepdims remains integer"
    equal 1, Tensor.array([2, 0, 5], dtype: :int8).argmin(axis: -1), "rank-one axis result"
  end

  def test_nan_first_policy_and_nonfinite
    values = Tensor.array([[5.0, Float::NAN, 1.0], [Float::NAN, 2.0, 3.0]], dtype: :float64)
    equal 1, values.argmin, "first global NaN min"
    equal 1, values.argmax, "first global NaN max"
    equal [1, 0], values.argmin(axis: 1), "first NaN in each row"
    equal [1, 0, 1], values.argmax(axis: 0), "NaN outranks finite value"
    equal 0, Tensor.array([Float::INFINITY, -Float::INFINITY]).argmax, "positive Infinity max"
    equal 1, Tensor.array([Float::INFINITY, -Float::INFINITY]).argmin, "negative Infinity min"
  end

  def test_empty_group_and_no_group_result
    [Tensor.zeros([0]), Tensor.zeros([2, 0])].each do |empty|
      raises(ArgumentError, "empty global argmin") { empty.argmin }
      raises(ArgumentError, "empty global argmax") { empty.argmax }
    end
    raises(ArgumentError, "empty axis per group") { Tensor.zeros([2, 0]).argmin(axis: 1) }
    raises(ArgumentError, "empty axis max per group") { Tensor.zeros([2, 0]).argmax(axis: -1) }
    equal [], Tensor.zeros([0, 3]).argmin(axis: 1), "no groups argmin array"
    equal [], Tensor.zeros([0, 3]).argmax(axis: -1), "no groups argmax array"
    # Nested Ruby Arrays alone cannot retain [0, 1] versus [0, 3] metadata.
    equal [], Tensor.zeros([0, 3]).argmin(axis: 1, keepdims: true), "empty keepdims result"
  end

  def test_boxed_shape_limit
    huge = Tensor.zeros([5_000_000, 0, 1])
    raises(RangeError, 'a large boxed parent array is bounded even with zero leaves') { huge.argmax(axis: 2) }
  end

  def test_invalid_options
    value = Tensor.array([[1, 2]])
    raises(ArgumentError, "invalid axis") { value.argmax(axis: 2) }
    raises(ArgumentError, "invalid negative axis") { value.argmin(axis: -3) }
    raises(TypeError, "noninteger axis") { value.argmin(axis: 0.5) }
    raises(TypeError, "keepdims must be boolean") { value.argmax(keepdims: :yes) }
    raises(ArgumentError, "scalar has no axis zero") { Tensor.scalar(1).argmin(axis: 0) }
  end
end

methods = TensorArgExtremaTests.singleton_methods.grep(/^test_/).sort
methods.each { |method| TensorArgExtremaTests.public_send(method); puts "#{method}: OK" }
puts "All #{methods.length} arg-extrema tests passed."
