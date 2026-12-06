# The Ruby-facing convenience layer. Shape and arithmetic still use native storage.
class Tensor
  class << self
    # A sole Range constructs a vector; otherwise each argument is one element
    # on the outer axis, just like Array[].
    def [](*values, dtype: :float32)
      if values.length == 1 && values.first.is_a?(Range)
        return range_tensor(values.first, 1, dtype)
      end

      array(values, dtype: dtype)
    end

    def array(values, dtype: :float32)
      from_array(values, dtype)
    end

    def scalar(value, dtype: :float32)
      raise TypeError, "Expected a real numeric scalar" unless real_numeric?(value)

      array(value, dtype: dtype)
    end

    alias_method :build_matrix, :build
    private :build_matrix

    # Follow Matrix.build for block construction, with a shape for any rank.
    def build(*dimensions, **options, &block)
      return generate(dimensions.first, **options, &block) if dimensions.length == 1

      build_matrix(*dimensions, **options, &block)
    end

    def ones(shape, dtype: :float32)
      full(shape, 1, dtype: dtype)
    end

    # Preserve dtype by default; allow an explicit override for conversion.
    def zeros_like(tensor, dtype: tensor.dtype)
      zeros(tensor.shape, dtype: dtype)
    end

    def ones_like(tensor, dtype: tensor.dtype)
      ones(tensor.shape, dtype: dtype)
    end

    def full_like(tensor, value, dtype: tensor.dtype)
      full(tensor.shape, value, dtype: dtype)
    end

    # Unlike arange, the final endpoint is included unless endpoint: false.
    def linspace(start, stop, count = 50, endpoint: true, dtype: :float32)
      unless count.is_a?(Integer) && count >= 0
        raise ArgumentError, "linspace count must be a nonnegative Integer"
      end
      unless [start, stop].all? { |value| real_numeric?(value) && value.finite? }
        raise ArgumentError, "linspace bounds must be finite real numbers"
      end
      unless endpoint == true || endpoint == false
        raise ArgumentError, "endpoint: must be true or false"
      end
      denominator = endpoint ? count - 1 : count
      generate(count, dtype: dtype) do |index|
        if index.zero?
          start
        elsif endpoint && index == count - 1
          stop
        else
          ratio = index.fdiv(denominator)
          start * (1.0 - ratio) + stop * ratio
        end
      end
    end

    def eye(rows, columns = rows, dtype: :float32)
      result = zeros([rows, columns], dtype: dtype)
      [rows, columns].min.times { |index| result[index, index] = 1 }
      result
    end

    # Construct [start, stop) without an intermediate Ruby array.
    # Use integer counts so floating-point steps can't stall an iterator.
    def arange(start_or_stop, stop = nil, step = 1, dtype: :float32)
      start = stop.nil? ? 0 : start_or_stop
      stop = start_or_stop if stop.nil?
      unless [start, stop, step].all? { |value| real_numeric?(value) && value.finite? }
        raise ArgumentError, "arange bounds and step must be finite real numbers"
      end
      raise ArgumentError, "arange step must be nonzero" if step.zero?

      span = (stop.to_r - start.to_r) / step.to_r
      count = [span.ceil, 0].max
      result = zeros([count], dtype: dtype)
      count.times { |index| result[index] = start + index * step }
      result
    end

    private

    # Materialize Ruby's numeric Range#step in a rank-one tensor.
    def range_tensor(range, step, dtype)
      unless [range.begin, range.end, step].all? { |value| real_numeric?(value) && value.finite? }
        raise ArgumentError, "Range construction requires finite real endpoints and step"
      end
      raise ArgumentError, "Range step must be nonzero" if step.zero?

      result = sequence_tensor(range.step(step), dtype)
      result.instance_variable_set(:@tensor_source_range, range)
      result
    end

    # Fill native storage without an intermediate Ruby Array.
    def sequence_tensor(sequence, dtype)
      if sequence.begin.nil? || sequence.end.nil?
        raise RangeError, "Sequence must have both endpoints to materialize as a tensor"
      end
      unless [sequence.begin, sequence.end, sequence.step].all? { |value| real_numeric?(value) && value.finite? }
        raise ArgumentError, "Sequence requires finite real endpoints and step"
      end
      count = sequence.size
      unless count.is_a?(Integer) && count >= 0
        raise RangeError, "Sequence must have a finite size to materialize as a tensor"
      end
      result = zeros(count, dtype: dtype)
      filled = 0
      sequence.each do |value|
        result[filled] = value
        filled += 1
      end
      raise ArgumentError, "Sequence size changed during conversion" unless filled == count
      result
    end

    def real_numeric?(value)
      value.is_a?(Numeric) && value.real?
    end
  end

  # Resample the originating Range, rather than skipping elements of storage.
  def step(amount = 1)
    unless @tensor_source_range
      raise ArgumentError, "step requires an unmodified tensor constructed with Tensor[range]"
    end

    sampled = self.class.send(:range_tensor, @tensor_source_range, amount, dtype)
    return sampled unless block_given?

    sampled.each { |value| yield value }
    self
  end

  # No dtype request means no allocation or loss of view metadata.
  def to_tensor(dtype: nil)
    dtype.nil? ? self : to_dtype(dtype)
  end

  def empty?
    size.zero?
  end

  def to_f
    item.to_f
  end

  def to_i
    item.to_i
  end

  # Ruby calls this for expressions such as 2 * tensor. Keep the tensor dtype.
  def coerce(other)
    [self.class.scalar(other, dtype: dtype), self]
  end

  def inspect
    preview = each.take(8)
    values = preview.map(&:inspect).join(", ")
    values += ", ..." if size > preview.length
    view = view? ? " view" : ""
    "#<#{self.class} shape=#{shape.inspect} dtype=#{dtype}#{view} values=[#{values}]>"
  rescue ArgumentError
    # Tensor.allocate may be called before native storage is initialized.
    super
  end
end
