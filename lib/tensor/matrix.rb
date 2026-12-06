# Optional standard-library compatibility surface. These are the real Ruby
# classes, not accelerated replacements: exact/object numeric semantics stay
# with the matrix gem. Converting to native storage is deliberately explicit.
require_relative "../tensor"
require "matrix"

class Tensor
  Matrix = ::Matrix
  Vector = ::Vector

  def self.from_matrix(matrix, dtype:)
    raise TypeError, "Expected a Ruby Matrix" unless matrix.is_a?(::Matrix)
    raise ArgumentError, "dtype must be a String or Symbol" unless dtype.is_a?(String) || dtype.is_a?(Symbol)

    matrix.each do |value|
      raise TypeError, "Complex values require a complex Tensor dtype (not implemented)" if value.is_a?(Complex)
    end
    dimensions = [matrix.row_count, matrix.column_count]
    dimensions.include?(0) ? zeros(shape: dimensions, dtype: dtype) : from_array(matrix.to_a, dtype)
  end

  def self.from_vector(vector, dtype:)
    raise TypeError, "Expected a Ruby Vector" unless vector.is_a?(::Vector)
    raise ArgumentError, "dtype must be a String or Symbol" unless dtype.is_a?(String) || dtype.is_a?(Symbol)

    vector.each do |value|
      raise TypeError, "Complex values require a complex Tensor dtype (not implemented)" if value.is_a?(Complex)
    end
    from_array(vector.to_a, dtype)
  end

  def to_matrix
    raise ArgumentError, "to_matrix requires a rank-2 tensor" unless ndim == 2

    size.zero? ? ::Matrix.empty(*shape) : ::Matrix.rows(to_a)
  end

  def to_vector
    raise ArgumentError, "to_vector requires a rank-1 tensor" unless ndim == 1

    ::Vector.elements(to_a)
  end
end
