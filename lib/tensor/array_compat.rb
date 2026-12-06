# Fixed-shape, numeric Array-friendly helpers; loaded by lib/tensor.rb.
# Deliberately retain Tensor's complete-coordinate #[], flat #each, numeric
# arithmetic, and size=element-count rather than pretending Array parity.
class Tensor
  # Preserve the native complete-coordinate contract for rank zero and N-D.
  # Only rank one gains Array-style scalar nil and range/positional extraction.
  # Slices are independent writable tensors; native #slice(axis:...) remains a
  # read-only shared view. Native #[]= stays strict at every rank.
  alias_method :array_compat_native_get, :[]
  private :array_compat_native_get

  def [](*coordinates)
    return array_compat_native_get(*coordinates) unless rank == 1

    case coordinates.length
    when 1
      index = coordinates.fetch(0)
      return array_compat_subsequence(index) if index.is_a?(Range)
      actual = array_compat_integer(index)
      return nil if actual < -size || actual >= size

      array_compat_native_get(actual)
    when 2
      raise TypeError, "no implicit conversion of Range into Integer" if coordinates.first.is_a?(Range)
      array_compat_subsequence(coordinates.fetch(0), coordinates.fetch(1))
    else
      array_compat_native_get(*coordinates)
    end
  end

  alias_method :tensor_axis_slice, :slice
  private :tensor_axis_slice

  # Array-style slicing makes an owned vector. Named axes still request views.
  def slice(*indices, **options)
    return tensor_axis_slice(**options) if indices.empty?
    raise ArgumentError, "slice accepts either positional indices or axis keywords" unless options.empty?
    raise ArgumentError, "positional slice requires a rank-one tensor" unless ndim == 1

    self[*indices]
  end

  # Preserve the fast no-argument and axis-aware native paths. When the caller
  # supplies a Ruby initial value, count, or block, use Enumerable itself.
  %i[sum min max].each do |operation|
    native_name = :"tensor_native_#{operation}"
    ruby_method = Enumerable.instance_method(operation)
    alias_method native_name, operation
    private native_name
    define_method(operation) do |*arguments, **options, &block|
      if arguments.empty? && !block
        send(native_name, **options)
      elsif options.empty?
        ruby_method.bind_call(self, *arguments, &block)
      else
        raise ArgumentError, "cannot combine Ruby collection arguments or a block with tensor reduction keywords"
      end
    end
  end

  def at(index)
    raise ArgumentError, "at requires a rank-one tensor" unless rank == 1
    self[array_compat_integer(index)]
  end

  # #last and #last(n) follow this Tensor's flat #first/#first(n) semantics.
  # The latter returns an Array; a scalar returns its value when n is omitted.
  def last(*arguments)
    raise ArgumentError, "wrong number of arguments" if arguments.length > 1
    if arguments.empty?
      return nil if size.zero?
      return self[-1] if rank == 1
      return self[*Tensor.send(:array_compat_coordinates, size - 1, shape)]
    end
    count = array_compat_integer(arguments.first)
    raise ArgumentError, "negative array size" if count.negative?
    dimensions = shape
    first = [size - count, 0].max
    Array.new(size - first) do |offset|
      self[*Tensor.send(:array_compat_coordinates, first + offset, dimensions)]
    end
  end

  # Rank-one fetch(index, default=nil) follows Array's index/default/block
  # selection; for any other rank pass the complete coordinate as one Array,
  # e.g. tensor.fetch([row, col], fallback). A scalar uses fetch([]).
  def fetch(coordinate, *defaults)
    raise ArgumentError, "wrong number of arguments" if defaults.length > 1
    indices = if rank == 1 && !coordinate.is_a?(Array)
                [coordinate]
              elsif coordinate.is_a?(Array)
                coordinate
              else
                raise ArgumentError, "N-D fetch requires an Array of coordinates"
              end
    raise ArgumentError, "expected #{rank} coordinates" unless indices.length == rank
    indices = indices.map { |index| rank == 1 ? array_compat_integer(index) : index }
    indices.each { |index| raise TypeError, "coordinate must be an Integer" unless index.is_a?(Integer) }
    dimensions = shape
    valid = indices.each_with_index.all? do |index, axis|
      index >= -dimensions[axis] && index < dimensions[axis]
    end
    return self[*indices] if valid

    return yield(coordinate) if block_given?
    return defaults.first unless defaults.empty?

    raise IndexError, "tensor coordinate #{coordinate.inspect} outside shape #{dimensions.inspect}"
  end

  # Array#values_at uses nil for invalid integer indices and pads positive
  # overhanging Ranges with nil; invalid negative Range starts raise RangeError.
  # Restrict this variant to rank one; N-D callers can flatten explicitly.
  def values_at(*indices)
    raise ArgumentError, "values_at requires a rank-one tensor" unless rank == 1
    indices.flat_map do |index|
      unless index.is_a?(Range)
        [self[array_compat_integer(index)]]
      else
        first = index.begin.nil? ? 0 : array_compat_integer(index.begin)
        last = index.end.nil? ? size - (index.exclude_end? ? 0 : 1) : array_compat_integer(index.end)
        raise RangeError, "range start out of bounds" if first < -size
        first += size if first.negative?
        last += size if last.negative?
        last -= 1 if index.exclude_end?
        count = [last - first + 1, 0].max
        raise RangeError, "range selection exceeds limit" if count > 1_000_000
        Array.new(count) { |step| self[first + step] }
      end
    end
  end

  def fetch_values(*indices, &fallback)
    raise ArgumentError, "fetch_values requires a rank-one tensor" unless rank == 1
    indices.map { |index| fetch(index, &fallback) }
  end

  # Logical flat offsets, not N-D coordinate tuples.
  def each_index
    return enum_for(:each_index) { size } unless block_given?

    size.times { |index| yield(index) }
    self
  end

  # Enumerable#map/#collect remain untouched and yield an ordinary Ruby Array.
  # map_values instead allocates a writable dense Tensor of the same shape and
  # dtype, casting each yielded number under native assignment rules.
  def map_values
    return enum_for(:map_values) { size } unless block_given?

    result = Tensor.zeros(shape: shape, dtype: dtype)
    dimensions = shape
    each_index do |flat_index|
      coordinates = Tensor.send(:array_compat_coordinates, flat_index, dimensions)
      result[*coordinates] = yield(self[*coordinates])
    end
    result
  end

  # Map numbers into a same-shape, same-dtype staging Tensor before committing
  # any updates. The native commit copies into existing storage (rather than
  # replacing it), so existing shared views observe the committed values and
  # Range-backed #step loses its now-stale source metadata. A block that itself
  # mutates this receiver is outside the all-or-nothing guarantee; the native
  # commit rechecks writable storage, shape, and dtype after callbacks.
  # Deliberately not an alias of Array#map!: fixed-shape native casting applies.
  def map_values!
    return enum_for(:map_values!) { size } unless block_given?
    raise FrozenError, "can't modify frozen Tensor" if frozen?
    raise FrozenError, "Tensor view is read-only; use dup for writable storage" if view?

    staged = map_values { |value| yield(value) }
    replace_mapped_values!(staged)
    self
  end

  # Reverse the outermost axis, preserving all trailing axes and dtype. This
  # returns an independent dense Tensor, including for noncontiguous views.
  # Rank-zero tensors have no outer axis and are copied unchanged.
  def reverse
    result = Tensor.zeros(shape: shape, dtype: dtype)
    dimensions = shape
    each_index do |flat_index|
      coordinates = Tensor.send(:array_compat_coordinates, flat_index, dimensions)
      source = coordinates.dup
      source[0] = dimensions[0] - 1 - source[0] unless source.empty?
      result[*coordinates] = self[*source]
    end
    result
  end

  # Flat reverse iteration, as with this Tensor's #each (not outer rows).
  def reverse_each
    return enum_for(:reverse_each) { size } unless block_given?

    dimensions = shape
    (size - 1).downto(0) do |flat_index|
      yield(self[*Tensor.send(:array_compat_coordinates, flat_index, dimensions)])
    end
    self
  end

  # Complete-coordinate scalar lookup only; never interpret a partial index
  # as nested Ruby object traversal or an implicit row extraction.
  def dig(*coordinates)
    raise ArgumentError, "expected #{rank} coordinates" unless coordinates.length == rank
    coordinates.each { |index| raise TypeError, "coordinate must be an Integer" unless index.is_a?(Integer) }
    dimensions = shape
    return nil unless coordinates.each_with_index.all? do |index, axis|
      index >= -dimensions[axis] && index < dimensions[axis]
    end

    self[*coordinates]
  end

  private

  def array_compat_integer(value)
    return value if value.is_a?(Integer)

    converted = value.respond_to?(:to_int) ? value.to_int : nil
    raise TypeError, "index must be an Integer" unless converted.is_a?(Integer)
    converted
  end

  def array_compat_subsequence(start_or_range, requested_length = nil)
    count = size
    if start_or_range.is_a?(Range)
      range = start_or_range
      first = range.begin.nil? ? 0 : array_compat_integer(range.begin)
      last = range.end.nil? ? count - (range.exclude_end? ? 0 : 1) : array_compat_integer(range.end)
      first += count if first.negative?
      return nil if first.negative? || first > count
      last += count if last.negative?
      last -= 1 if range.exclude_end?
      length = [[last - first + 1, 0].max, count - first].min
    else
      first = array_compat_integer(start_or_range)
      length = array_compat_integer(requested_length)
      return nil if length.negative?
      first += count if first.negative?
      return nil if first.negative? || first > count
      length = [length, count - first].min
    end
    # Native slice checks offsets against the shape, then dup materializes a
    # dense owned copy without elementwise Ruby numeric round-tripping.
    slice(axis: 0, start: first, length: length).dup
  end

  public

  def self.array_compat_coordinates(flat_index, dimensions)
    coordinates = Array.new(dimensions.length)
    (dimensions.length - 1).downto(0) do |axis|
      coordinates[axis] = flat_index % dimensions[axis]
      flat_index /= dimensions[axis]
    end
    coordinates
  end
  private_class_method :array_compat_coordinates
end
