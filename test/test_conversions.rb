require_relative '../lib/tensor/conversions'

module TensorConversionTests
  module_function

  def check(expected, actual)
    raise "Expected #{expected.inspect}, got #{actual.inspect}" unless expected == actual
  end

  def rejects(error)
    yield
    raise "Expected #{error}"
  rescue error
  end

  def unrefined?
    [[], 1, 1..3, 1.step(3), Matrix[[1]], Vector[1]].none? { |value| value.respond_to?(:to_tensor) }
  end

  check(true, unrefined?)
  using Tensor::Conversions

  def test_ruby_sequences_match_the_original_enumeration
    [1.step(10, 2), (1..10).step(2), (0...6).step(2), (6..0).step(-2),
     (0.0..0.3).step(0.1), 4.step(1, 1)].each do |sequence|
      result = sequence.to_tensor(dtype: :float64)
      check([sequence.size], result.shape)
      check(sequence.map(&:to_f), result.to_a)
    end
    check([1, 3, 5, 7, 9], 1.step(10, 2).to_tensor(dtype: :int16).to_a)
    check([1, 2, 3], (1..3).to_tensor.to_a)
    check([1, 2], (1...3).to_tensor.to_a)
    check([], (3..1).to_tensor.to_a)
  end

  def test_numeric_arrays_and_matrix_vector
    check([], Rational(3, 2).to_tensor.shape)
    check(1.5, Rational(3, 2).to_tensor.item)
    check([2, 2], [[1, 2], [3, 4]].to_tensor.shape)
    check([0], [].to_tensor.shape)
    check([[1, 2]], Matrix[[1, 2]].to_tensor.to_a)
    check('float64', Matrix[[1, 2]].to_tensor.dtype)
    check([2, 0], Matrix.empty(2, 0).to_tensor.shape)
    check([1], Vector[1].to_tensor.shape)
    check('int8', Vector[1].to_tensor(dtype: :int8).dtype)
  end

  def test_identity_cast_and_explicit_fallback
    view = Tensor[[1, 2], [3, 4]].slice(axis: 0, start: 1, length: 1)
    check(true, view.to_tensor.equal?(view))
    check(true, Tensor.convert(view).equal?(view))
    converted = view.to_tensor(dtype: :int16)
    check(false, converted.view?)
    check('int16', converted.dtype)
    check([[3, 4]], converted.to_a)
    check([1, 3, 5], Tensor.convert(1.step(5, 2)).to_a)
    check(true, unrefined?)
  end

  def test_reject_infinite_or_non_numeric_input
    rejects(RangeError) { 1.step.to_tensor }
    rejects(RangeError) { (1..).step(2).to_tensor }
    rejects(ArgumentError) { (1..).to_tensor }
    rejects(ArgumentError) { 1.step(10, Float::INFINITY).to_tensor }
    rejects(ArgumentError) { 1.step(Float::INFINITY, 2).to_tensor }
    rejects(ArgumentError) { ('a'..'c').to_tensor }
    rejects(TypeError) { Complex(1, 2).to_tensor }
    rejects(TypeError) { Matrix[[Complex(1, 2)]].to_tensor }
    rejects(TypeError) { Tensor.convert(1.upto(4)) }
    rejects(TypeError) { Tensor.convert('123') }
    check(false, 1.upto(4).respond_to?(:to_tensor))
  end
end

checks = TensorConversionTests.singleton_methods(false).grep(/^test_/).sort
checks.each { |test| TensorConversionTests.public_send(test); puts "#{test}: OK" }
puts "All #{checks.size} conversion tests passed."
