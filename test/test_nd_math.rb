require_relative '../lib/tensor'

def check(condition)
  raise 'N-D math check failed' unless condition
end

def rejects(error)
  yield
  raise "Expected #{error}"
rescue error
end

x = Tensor[[1, 2, 3], [4, 5, 6], dtype: :float64].permute(1, 0)
check((-x).abs.to_a == x.to_a)
check(x.exp.log.flatten.each.zip(x.flatten).all? { |a, b| (a - b).abs < 1e-12 })
check(Tensor.scalar(-1).sqrt.item.nan?)
check(Tensor.zeros([2, 0, 5]).sin.shape == [2, 0, 5])
check(Tensor[0, Math::PI, dtype: :float64].cos.to_a == [1, -1])
rejects(ArgumentError) { Tensor[2, dtype: :int8].sqrt }
check(x.variance(axis: 0).to_a == [2.0 / 3, 2.0 / 3])
check(x.stddev(axis: 0, ddof: 1, keepdims: true).to_a == [[1, 1]])
check(Tensor[10**12, 10**12 + 1, 10**12 + 2, dtype: :float64].variance(ddof: 1) == 1)
check(Tensor[].variance.nan? && Tensor[2].variance(ddof: 1).nan?)
check(Tensor[Float::INFINITY].stddev.nan?)
rejects(ArgumentError) { x.mean(ddof: 1) }
rejects(ArgumentError) { x.variance(ddof: -1) }

left = Tensor.generate([2, 1, 2, 3]) { |batch, _, row, col| 1 + batch * 3 + row * 2 + col }
right = Tensor.generate([3, 2, 3]) { |batch, row, col| batch + row + col }.permute(0, 2, 1)
result = left.matmul(right)
check(result.shape == [2, 3, 2, 2])
2.times do |a|
  3.times do |b|
    aa = Tensor.generate([2, 3]) { |r, c| left[a, 0, r, c] }
    bb = Tensor.generate([3, 2]) { |r, c| right[b, r, c] }
    expected = aa.matmul(bb).to_a
    check(expected == Array.new(2) { |r| Array.new(2) { |c| result[a, b, r, c] } })
  end
end
check(Tensor.zeros([2, 4, 0]).matmul(Tensor.zeros([0, 3])).shape == [2, 4, 3])
check(Tensor.zeros([0, 2, 3]).matmul(Tensor.zeros([3, 1])).shape == [0, 2, 1])
rejects(ArgumentError) { Tensor.zeros([2, 1, 1]).matmul(Tensor.zeros([3, 1, 1])) }
rejects(ArgumentError) { Tensor.ones([1, 2, 3]).matmul(Tensor.ones([2, 1])) }
if Tensor.metal_available?
  rejects(ArgumentError) { Tensor.ones([1, 2, 3]).matmul(Tensor.ones([3, 1]), device: :metal) }
end
puts 'N-D unary, statistics, and batched matmul checks passed.'
