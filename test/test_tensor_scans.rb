require_relative '../lib/tensor'

source = Tensor.generate([2, 3, 4], dtype: :int16) { |a, b, c| 1 + a + b * 2 + c * 3 }
view = source.permute(2, 0, 1).slice(axis: 0, start: 1, length: 3)
view.shape.length.times do |axis|
  sums = view.cumsum(axis: axis)
  products = view.cumprod(axis: axis - 3)
  raise unless sums.shape == view.shape && sums.dtype == 'float64'
  Tensor.generate(view.shape) do |*indices|
    last = indices[axis]
    values = (0..last).map do |coordinate|
      updated = indices.dup
      updated[axis] = coordinate
      view[*updated]
    end
    raise unless sums[*indices] == values.sum && products[*indices] == values.reduce(1, :*)
    0
  end
end
accumulator = 0.0
raise unless view.cumsum.to_a == view.map { |value| accumulator += value }
raise unless Tensor.scalar(3).cumprod.to_a == [3.0]
raise unless Tensor.zeros([0, 3, 1]).cumsum(axis: 0).shape == [0, 3, 1]
raise unless Tensor.zeros([2, 0]).cumprod.shape == [0]
raise unless Tensor[1, Float::NAN, 4].cumsum.to_a.drop(1).all?(&:nan?)
puts 'Cumulative scans passed for flat, strided, scalar, and empty inputs.'
