require_relative 'matrix'

class Tensor
  # Explicit conversion for callers who prefer not to activate a refinement.
  def self.convert(value, dtype: nil)
    case value
    when Tensor
      value.to_tensor(dtype: dtype)
    when Array
      array(value, dtype: dtype || :float32)
    when Numeric
      scalar(value, dtype: dtype || :float32)
    when Range
      self[value, dtype: dtype || :float32]
    when Enumerator::ArithmeticSequence
      sequence_tensor(value, dtype || :float32)
    when ::Matrix
      from_matrix(value, dtype: dtype || :float64)
    when ::Vector
      from_vector(value, dtype: dtype || :float64)
    else
      raise TypeError, "Cannot convert #{value.class} to Tensor"
    end
  end

  # Activation is lexical; loading this file alone does not modify Ruby types.
  module Conversions
    [Array, Numeric, Range, Enumerator::ArithmeticSequence, ::Matrix, ::Vector].each do |type|
      refine type do
        def to_tensor(dtype: nil)
          Tensor.convert(self, dtype: dtype)
        end
      end
    end
  end
end
