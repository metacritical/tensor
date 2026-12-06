require_relative "matrix"

class Tensor
  # Lexical opt-in: the standard Matrix class is never globally modified.
  # Only homogeneous, finite Float matrices take the native double path.
  module MatrixAcceleration
    def self.float_matrix?(matrix)
      matrix.instance_of?(::Matrix) && !matrix.empty? &&
        matrix.all? { |value| value.instance_of?(Float) && value.finite? }
    end
    private_class_method :float_matrix?

    refine ::Matrix do
      def *(other)
        if self.instance_of?(::Matrix) && other.instance_of?(::Matrix) &&
           column_count == other.row_count &&
           Tensor::MatrixAcceleration.send(:float_matrix?, self) &&
           Tensor::MatrixAcceleration.send(:float_matrix?, other)
          left = Tensor.array(to_a, dtype: :float64)
          right = Tensor.array(other.to_a, dtype: :float64)
          return left.matmul(right, device: :cpu).to_matrix
        end
        super
      end
    end
  end
end
