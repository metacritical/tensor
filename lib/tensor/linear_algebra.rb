# Small fixed-shape linear algebra conveniences. No Matrix monkeypatches.
class Tensor
  class << self
    # Preserve caller-selected storage dtype; never infer matrix dimensions
    # from a nested list. A rank-one Tensor or an Array supplies the diagonal.
    def diagonal(values, dtype: :float32)
      entries = case values
                when Tensor
                  raise ArgumentError, "diagonal values require a rank-one Tensor" unless values.rank == 1
                  values.to_a
                when Array then values
                else raise TypeError, "diagonal values must be an Array or rank-one Tensor"
                end
      result = zeros([entries.length, entries.length], dtype: dtype)
      entries.each_with_index { |value, index| result[index, index] = value }
      result
    end
  end

  # Extract one 2-D diagonal as an independent rank-one Tensor in source dtype.
  # offset > 0 selects columns above the main diagonal, offset < 0 rows below.
  # Out-of-range offsets produce an empty rank-one Tensor.
  def diagonal(offset = 0)
    raise ArgumentError, "diagonal requires a rank-two tensor" unless rank == 2
    raise TypeError, "diagonal offset must be an Integer" unless offset.is_a?(Integer)

    rows, columns = shape
    first_row = [-offset, 0].max
    first_column = [offset, 0].max
    count = [[rows - first_row, columns - first_column].min, 0].max
    result = Tensor.zeros([count], dtype: dtype)
    count.times { |index| result[index] = self[first_row + index, first_column + index] }
    result
  end

  # Ruby Float (double-precision accumulator), including empty diagonals (0.0).
  def trace(offset = 0)
    diagonal(offset).each.reduce(0.0) { |sum, value| sum + value }
  end

  # Match the legacy row(index) return type (Array), not Matrix#column's Vector.
  def column(index)
    raise ArgumentError, "column requires a rank-two tensor" unless rank == 2
    raise TypeError, "column index must be an Integer" unless index.is_a?(Integer)
    rows, columns = shape
    actual = index.negative? ? index + columns : index
    raise ArgumentError, "column index out of bounds" if actual.negative? || actual >= columns

    Array.new(rows) { |row| self[row, actual] }
  end

  def square?
    raise ArgumentError, "square? requires a rank-two tensor" unless rank == 2
    rows, columns = shape
    rows == columns
  end

  # Matrix predicates use absolute tolerance only. Nonfinite elements are
  # rejected even when they occur in positions a predicate would not inspect:
  # NaN and Infinity make approximate structural claims meaningless.
  def symmetric?(atol: 0.0)
    tolerance = tensor_matrix_tolerance(atol)
    rows, columns = tensor_finite_matrix_shape("symmetric?")
    raise ArgumentError, "symmetric? requires a square matrix" unless rows == columns

    rows.times do |row|
      (row + 1...columns).each do |column|
        return false unless (self[row, column].to_f - self[column, row].to_f).abs <= tolerance
      end
    end
    true
  end

  def diagonal?(atol: 0.0)
    tolerance = tensor_matrix_tolerance(atol)
    rows, columns = tensor_finite_matrix_shape("diagonal?")
    raise ArgumentError, "diagonal? requires a square matrix" unless rows == columns

    rows.times do |row|
      columns.times do |column|
        return false if row != column && self[row, column].to_f.abs > tolerance
      end
    end
    true
  end

  # Rectangular matrices follow standard Ruby Matrix's structural convention:
  # only cells strictly below/above the main diagonal must be near zero.
  def upper_triangular?(atol: 0.0)
    tolerance = tensor_matrix_tolerance(atol)
    rows, columns = tensor_finite_matrix_shape("upper_triangular?")
    rows.times do |row|
      [row, columns].min.times do |column|
        return false if self[row, column].to_f.abs > tolerance
      end
    end
    true
  end

  def lower_triangular?(atol: 0.0)
    tolerance = tensor_matrix_tolerance(atol)
    rows, columns = tensor_finite_matrix_shape("lower_triangular?")
    rows.times do |row|
      (row + 1...columns).each do |column|
        return false if self[row, column].to_f.abs > tolerance
      end
    end
    true
  end

  # Numerically estimated rank via partial-pivot elimination on globally
  # scaled Float64 entries. Default absolute cutoff = max(rows, columns) *
  # Float::EPSILON * max(abs(element)); atol: overrides that cutoff. Not exact rank,
  # not SVD singular-value rank, and poorly conditioned matrices may disagree.
  # Does not mutate the source and works on read-only strided views.
  def algebraic_rank(atol: nil)
    rows, columns = tensor_finite_matrix_shape("algebraic_rank")
    threshold_override = atol.nil? ? nil : tensor_matrix_tolerance(atol)
    return 0 if rows.zero? || columns.zero?

    data = Array.new(rows) { |row| Array.new(columns) { |column| self[row, column].to_f } }
    maximum = data.reduce(0.0) do |outer, values|
      values.reduce(outer) { |inner, value| [inner, value.abs].max }
    end
    return 0 if maximum.zero?

    threshold = threshold_override || [rows, columns].max * Float::EPSILON * maximum
    scaled_cutoff = threshold / maximum
    data.each { |values| values.map! { |value| value / maximum } }
    rank_count = 0
    columns.times do |column|
      break if rank_count == rows
      pivot = (rank_count...rows).max_by { |row| data[row][column].abs }
      next if data[pivot][column].abs <= scaled_cutoff

      data[rank_count], data[pivot] = data[pivot], data[rank_count]
      pivot_value = data[rank_count][column]
      (rank_count + 1...rows).each do |row|
        factor = data[row][column] / pivot_value
        data[row][column] = 0.0
        (column + 1...columns).each do |remaining|
          data[row][remaining] -= factor * data[rank_count][remaining]
        end
      end
      rank_count += 1
    end
    rank_count
  end

  # Ordinary right-handed three-dimensional vector cross product. Output is
  # independent float64 storage, even for integer input vectors.
  def cross(other)
    raise TypeError, "cross requires a Tensor" unless other.is_a?(Tensor)
    unless rank == 1 && other.rank == 1 && size == 3 && other.size == 3
      raise ArgumentError, "cross requires two length-three rank-one tensors"
    end
    left = 3.times.map { |index| self[index].to_f }
    right = 3.times.map { |index| other[index].to_f }
    raise ArgumentError, "cross requires finite values" unless (left + right).all?(&:finite?)
    Tensor.array([left[1] * right[2] - left[2] * right[1],
                  left[2] * right[0] - left[0] * right[2],
                  left[0] * right[1] - left[1] * right[0]], dtype: :float64)
  end

  # Float64 accumulation for every supported dtype. Only equal-sized vectors
  # have a dot product; this does not overload Tensor#* (Hadamard product).
  def dot(other)
    raise TypeError, "dot requires a Tensor" unless other.is_a?(Tensor)
    unless rank == 1 && other.rank == 1 && size == other.size
      raise ArgumentError, "dot requires equal-sized rank-one tensors"
    end

    result = 0.0
    size.times { |index| result += self[index].to_f * other[index].to_f }
    result
  end

  # hypot folds magnitudes without squaring huge elements prematurely.
  def norm
    raise ArgumentError, "norm requires a rank-one tensor" unless rank == 1

    each.reduce(0.0) { |magnitude, value| Math.hypot(magnitude, value.to_f) }
  end

  # Normalize into a new float64 vector, including integer source vectors.
  # There is no direction for empty or all-zero vectors.
  def normalize
    magnitude = norm
    raise ArgumentError, "cannot normalize a zero vector" if magnitude.zero?

    result = Tensor.zeros(shape, dtype: "float64")
    size.times { |index| result[index] = self[index].to_f / magnitude }
    result
  end

  private

  def tensor_matrix_tolerance(atol)
    raise TypeError, "atol must be a real Numeric" unless atol.is_a?(Numeric) && atol.real?
    tolerance = Float(atol)
    raise ArgumentError, "atol must be finite and nonnegative" unless tolerance.finite? && tolerance >= 0.0
    tolerance
  end

  def tensor_finite_matrix_shape(operation)
    raise ArgumentError, "#{operation} requires a rank-two tensor" unless rank == 2
    rows, columns = shape
    rows.times do |row|
      columns.times do |column|
        raise ArgumentError, "#{operation} requires finite values" unless self[row, column].to_f.finite?
      end
    end
    [rows, columns]
  end
end
