class Tensor
  # A boolean result, not a numeric dtype or a replacement for Ruby truthiness.
  # One byte per element, stored in C order. Construction is internal so that
  # no caller can introduce non-boolean bytes or inconsistent shapes.
  class Mask
    include Enumerable
    attr_reader :shape, :size

    def initialize(shape, bytes)
      @shape = shape.freeze
      @bytes = bytes.freeze
      @size = bytes.bytesize
      freeze
    end
    private_class_method :new, :allocate

    def initialize_copy(other)
      super
      freeze
    end
    private :initialize_copy

    def ndim = shape.length
    def empty? = size.zero?

    def each
      return enum_for(:each) { size } unless block_given?

      @bytes.each_byte { |byte| yield byte == 1 }
      self
    end

    def [](*indices)
      raise ArgumentError, "Expected #{ndim} mask indices" unless indices.length == ndim
      offset = 0
      indices.each_with_index do |index, axis|
        raise TypeError, 'Mask indices must be Integers' unless index.is_a?(Integer)
        extent = shape[axis]
        index += extent if index.negative?
        raise IndexError, 'Mask index out of bounds' unless index >= 0 && index < extent
        offset = offset * extent + index
      end
      @bytes.getbyte(offset) == 1
    end

    def item
      raise ArgumentError, 'item requires exactly one mask element' unless size == 1
      @bytes.getbyte(0) == 1
    end

    def to_a
      return item if ndim.zero?
      width = nodes = 1
      shape.each do |extent|
        width *= extent
        nodes += width
        raise RangeError, "Boxed mask result exceeds limit" if nodes > 4 * 1024 * 1024
        break if width.zero?
      end
      build_nested(each, 0)
    end

    def &(other) = combine(other) { |left, right| left && right }
    def |(other) = combine(other) { |left, right| left || right }
    def ^(other) = combine(other) { |left, right| left != right }

    def ~
      Mask.send(:new, shape, @bytes.tr("\x00\x01", "\x01\x00"))
    end

    private

    def build_nested(cursor, axis)
      return cursor.next if axis == ndim
      Array.new(shape[axis]) { build_nested(cursor, axis + 1) }
    end

    def combine(other)
      raise TypeError, 'Mask logic requires another Tensor::Mask' unless other.is_a?(Mask)
      plan = MaskBroadcast.new([self, other])
      Mask.send(:generate, plan.shape) { |coordinates| yield(*plan.values(coordinates)) }
    end

    def self.generate(shape)
      bytes = String.new(encoding: Encoding::BINARY)
      MaskBroadcast.each_coordinate(shape) { |coordinates| bytes << (yield(coordinates) ? 1 : 0) }
      new(shape, bytes)
    end
    private_class_method :generate
  end

  # Shared trailing-axis planner for numeric comparisons and ternary choices.
  class MaskBroadcast
    attr_reader :shape

    def initialize(operands)
      @operands = operands
      @shapes = operands.map { |operand| operand.is_a?(Tensor) || operand.is_a?(Mask) ? operand.shape : [] }
      rank = @shapes.map(&:length).max
      @shape = Array.new(rank, 1)
      @shapes.each do |dimensions|
        offset = rank - dimensions.length
        dimensions.each_with_index do |extent, axis|
          position = offset + axis
          existing = @shape[position]
          if existing == 1
            @shape[position] = extent
          elsif extent != 1 && extent != existing
            raise ArgumentError, 'Tensor and mask shapes are not broadcastable'
          end
        end
      end
    end

    def value(index, coordinates)
      operand = @operands[index]
      return operand unless operand.is_a?(Tensor) || operand.is_a?(Mask)
      dimensions = @shapes[index]
      offset = shape.length - dimensions.length
      operand[*dimensions.each_with_index.map { |extent, axis| extent == 1 ? 0 : coordinates[offset + axis] }]
    end

    def values(coordinates)
      @operands.each_index.map { |index| value(index, coordinates) }
    end

    def self.each_coordinate(shape)
      count = shape.include?(0) ? 0 : shape.reduce(1, :*)
      raise RangeError, 'Mask exceeds the 256 MiB payload limit' if count > 256 * 1024 * 1024
      coordinates = Array.new(shape.length, 0)
      count.times do
        yield coordinates
        (shape.length - 1).downto(0) do |axis|
          coordinates[axis] += 1
          break if coordinates[axis] < shape[axis]
          coordinates[axis] = 0
        end
      end
    end
  end
  private_constant :MaskBroadcast

  COMPARISONS = {eq: :==, ne: :!=, lt: :<, le: :<=, gt: :>, ge: :>=}.freeze
  private_constant :COMPARISONS

  COMPARISONS.each do |name, operator|
    define_method(name) do |other|
      self.class.send(:validate_mask_numeric, other)
      # Ruby Numeric comparisons preserve large Integer bounds exactly.
      plan = MaskBroadcast.new([self, other])
      Mask.send(:generate, plan.shape) do |coordinates|
        left = plan.value(0, coordinates)
        right = plan.value(1, coordinates)
        left.public_send(operator, right)
      end
    end
  end

  def self.where(mask, truthy, falsy)
    raise TypeError, 'where requires a Tensor::Mask' unless mask.is_a?(Mask)
    validate_mask_numeric(truthy)
    validate_mask_numeric(falsy)
    plan = MaskBroadcast.new([mask, truthy, falsy])
    branches = [truthy, falsy].grep(Tensor)
    dtypes = branches.map(&:dtype)
    integer_only = !dtypes.empty? && dtypes.none? { |dtype| dtype.start_with?('float') }
    scalars = [truthy, falsy].reject { |value| value.is_a?(Tensor) }
    dtype = if dtypes.empty? || (integer_only && scalars.any? { |value| !value.is_a?(Integer) })
              'float64'
            else
              %w[float64 float32 int16 int8].find { |candidate| dtypes.include?(candidate) }
            end
    # Validate both scalar branches before the computation (including empty results).
    if dtype.start_with?('int')
      allowed = dtype == 'int8' ? (-128..127) : (-32_768..32_767)
      raise RangeError, 'Scalar does not fit the output integer dtype' unless scalars.all? { |value| allowed.cover?(value) }
    end
    generate(plan.shape, dtype: dtype) do |*coordinates|
      plan.value(plan.value(0, coordinates) ? 1 : 2, coordinates)
    end
  end

  def self.validate_mask_numeric(value)
    return if value.is_a?(Tensor) || (value.is_a?(Numeric) && value.real?)
    raise TypeError, 'Expected a numeric Tensor or real scalar'
  end
  private_class_method :validate_mask_numeric
end
