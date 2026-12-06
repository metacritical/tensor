class Tensor
  class << self
    # Join existing axes or collect samples into a new axis; never flatten
    # operands to guess an intended shape.
    def concatenate(tensors, axis: 0)
      sources = shape_operands(tensors)
      first = sources.first
      axis = normalize_axis(axis, first.ndim)
      shape = first.shape
      sources.each do |tensor|
        unless tensor.ndim == shape.length && tensor.shape.each_with_index.all? { |length, index| index == axis || length == shape[index] }
          raise ArgumentError, 'Tensor shapes must match except along the concatenation axis'
        end
      end
      stops = sources.each_with_object([]) { |tensor, offsets| offsets << offsets.last.to_i + tensor.shape[axis] }
      shape[axis] = stops.last
      generate(shape, dtype: first.dtype) do |*coordinates|
        index = stops.bsearch_index { |stop| stop > coordinates[axis] }
        coordinates[axis] -= stops[index - 1] unless index.zero?
        sources[index][*coordinates]
      end
    end

    def stack(tensors, axis: 0)
      sources = shape_operands(tensors)
      shape = sources.first.shape
      raise ArgumentError, 'Stacked tensor shapes must match' unless sources.all? { |tensor| tensor.shape == shape }

      axis = normalize_axis(axis, shape.length + 1)
      concatenate(sources.map { |tensor| tensor.expand_dims(axis) }, axis: axis)
    end

    private

    def shape_operands(tensors)
      unless tensors.is_a?(Array) && !tensors.empty? && tensors.all? { |tensor| tensor.is_a?(Tensor) }
        raise ArgumentError, 'Expected a nonempty Array of tensors'
      end
      dtype = tensors.first.dtype
      raise ArgumentError, 'Tensor dtypes must match' unless tensors.all? { |tensor| tensor.dtype == dtype }

      tensors
    end

    def normalize_axis(axis, rank)
      raise TypeError, 'Axis must be an Integer' unless axis.is_a?(Integer)
      raise ArgumentError, "Axis #{axis} out of bounds for rank #{rank}" unless axis >= -rank && axis < rank

      axis % rank
    end
  end

  # Axis permutations preserve shape metadata and share read-only storage.
  def swap_axes(first, second)
    axes = (0...ndim).to_a
    first = Tensor.send(:normalize_axis, first, ndim)
    second = Tensor.send(:normalize_axis, second, ndim)
    axes[first], axes[second] = axes[second], axes[first]
    permute(axes)
  end

  def move_axis(source, destination)
    axes = (0...ndim).to_a
    source = Tensor.send(:normalize_axis, source, ndim)
    destination = Tensor.send(:normalize_axis, destination, ndim)
    axes.insert(destination, axes.delete_at(source))
    permute(axes)
  end

  def expand_dims(axis)
    position = Tensor.send(:normalize_axis, axis, ndim + 1)
    reshape(shape.insert(position, 1))
  end

  def squeeze(axis: nil)
    dimensions = shape
    return reshape(dimensions.reject { |dimension| dimension == 1 }) if axis.nil?

    axes = Array(axis).map { |index| Tensor.send(:normalize_axis, index, ndim) }
    raise ArgumentError, 'Duplicate squeeze axis' unless axes.uniq == axes
    raise ArgumentError, 'Cannot squeeze a dimension other than one' unless axes.all? { |index| dimensions[index] == 1 }

    reshape(dimensions.each_index.filter_map { |index| dimensions[index] unless axes.include?(index) })
  end
end
