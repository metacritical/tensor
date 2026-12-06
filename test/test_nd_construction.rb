require_relative '../lib/tensor'

raise unless Tensor.ones(5).shape == [5] && Tensor.ones(5).to_a == [1.0] * 5
raise unless Tensor.zeros(3, dtype: :int16).to_a == [0, 0, 0]
raise unless Tensor.full(2, 7).to_a == [7.0, 7.0]
raise unless Tensor.generate([]) { |*indices| raise unless indices.empty?; 3 }.item == 3.0
raise unless Tensor.generate([2, 0, 5]) { raise }.shape == [2, 0, 5]
raise unless Tensor.build(3) { |index| index * 2 }.to_a == [0, 2, 4]
raise unless Tensor.build([2, 1, 3], dtype: :int16) { |batch, _, col| batch * 10 + col }.to_a == [[[0, 1, 2]], [[10, 11, 12]]]
raise unless Tensor.build([]) { 7 }.item == 7
raise unless Tensor.build(1, 2) { |_row, col| col }.dtype == 'float64'
source = Tensor.generate([2, 3, 4], dtype: :int16) { |batch, row, column| batch * 100 + row * 10 + column }
raise unless source[1, 2, 3] == 123
raise unless Tensor.ones_like(source).dtype == 'int16' && Tensor.zeros_like(source).shape == source.shape
raise unless Tensor.full_like(source, 0.25, dtype: :float64)[0, 0, 0] == 0.25
raise unless Tensor.linspace(0, 1, 5).to_a == [0, 0.25, 0.5, 0.75, 1]
raise unless Tensor.linspace(0, 1, 4, endpoint: false).to_a == [0, 0.25, 0.5, 0.75]
raise unless Tensor.linspace(2, 4, 1).to_a == [2] && Tensor.linspace(2, 4, 0).empty?
array = Tensor[[1, 2], [3, 4]].permute(1, 0)
raise unless Tensor.concatenate([array, Tensor.zeros([2, 0]), array], axis: -1).to_a == [[1, 3, 1, 3], [2, 4, 2, 4]]
raise unless Tensor.stack([Tensor.scalar(1), Tensor.scalar(2)]).to_a == [1, 2]
raise unless Tensor.stack([array, array], axis: -1).shape == [2, 2, 2]
raise unless source.expand_dims(-1).squeeze(axis: -1).to_a == source.to_a
raise unless Tensor.zeros([1, 0, 1]).squeeze.shape == [0]
puts 'All N-D construction and axis checks passed.'
