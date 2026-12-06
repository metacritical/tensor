# The Ruby-facing convenience layer. Shape and arithmetic still use native storage.
class Tensor
  class << self
    # Each argument is one element on the outer axis, just like Array[].
    def [](*values, dtype: :float32)
      array(values, dtype: dtype)
    end

    def array(values, dtype: :float32)
      from_array(values, dtype)
    end

    def scalar(value, dtype: :float32)
      raise TypeError, "Expected a real numeric scalar" unless real_numeric?(value)

      array(value, dtype: dtype)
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

    def real_numeric?(value)
      value.is_a?(Numeric) && value.real?
    end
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
