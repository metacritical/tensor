# Assertions for the original runnable examples in docs/tutorials.html.
# Run from a freshly built checkout: ruby -Ilib test/test_tutorials.rb
require_relative "../lib/tensor"

def tutorial_check(expected, actual, context)
  raise "#{context}: expected #{expected.inspect}, got #{actual.inspect}" unless actual == expected
end

def tutorial_approx(expected, actual, context, tolerance = 1e-8)
  raise "#{context}: expected #{expected}, got #{actual}" unless (actual - expected).abs <= tolerance
end

# 01: shape is an N-dimensional contract, not a different container per rank.
scalar = Tensor.scalar(7)
vector = Tensor[7]
matrix = Tensor[[1, 2], [3, 4]]
cube = Tensor.zeros([2, 3, 4])
batch = Tensor.ones([2, 3, 4, 5])
tutorial_check([[], [1], [2, 2], [2, 3, 4], [2, 3, 4, 5]],
               [scalar.shape, vector.shape, matrix.shape, cube.shape, batch.shape], "rank zero to four")
tutorial_check([1, 1], Tensor[[7]].shape, "single-row matrix")
tutorial_check([5], Tensor.ones(5).shape, "integer shape shorthand")
tutorial_check(0, Tensor.zeros([2, 0, 3]).size, "empty axis")

# 02: generate coordinates and simple sequences.
grid = Tensor.build([2, 3]) { |row, column| row * 10 + column }
tutorial_check([[0.0, 1.0, 2.0], [10.0, 11.0, 12.0]], grid.to_a, "generated grid")
tutorial_check(12.0, grid[1, 2], "coordinate indexing")
tutorial_check([0.0, 0.25, 0.5, 0.75, 1.0], Tensor.linspace(0, 1, 5).to_a, "linspace")
tutorial_check([0.0, 2.0, 4.0], Tensor[0...6].step(2).to_a, "exclusive Range")

# 03: view reflects base changes but its dup is an independent writable copy.
base = Tensor[[1, 2, 3], [4, 5, 6]]
view = base.slice(axis: 1, start: 1, length: 2)
tutorial_check([2, 2], view.shape, "slice shape")
tutorial_check([[2.0, 3.0], [5.0, 6.0]], view.to_a, "slice contents")
tutorial_check(true, view.view?, "shared read-only view")
base[0, 1] = 20
tutorial_check(20.0, view[0, 0], "base mutation visible through view")
tutorial_check(false, view.dup.view?, "dup independent copy")
tutorial_check([3, 2], base.permute(1, 0).shape, "axis permutation")

# 04: right-aligned broadcast and reductions.
scores = Tensor[[1, 2], [3, 4]]
bias = Tensor[10, 20]
tutorial_check([[11.0, 22.0], [13.0, 24.0]], (scores + bias).to_a, "broadcast")
tutorial_check([3.0, 7.0], scores.sum(axis: 1).to_a, "axis reduction")
tutorial_check(2.5, scores.mean, "all-axis scalar reduction")
tutorial_check([], scores.mean(as: :tensor).shape, "rank-zero tensor result")
tutorial_check([2, 1], scores.mean(axis: 1, keepdims: true).shape, "keepdims")

# 05: Ruby collection boundary preserves flat iteration and nested to_a.
values = Tensor[[1, 2], [3, 4]]
tutorial_check([1.0, 2.0, 3.0, 4.0], values.each.to_a, "Enumerable order")
tutorial_check([1.0, 2.0], values.first(2), "Enumerable first(n)")
tutorial_check(30.0, values.sum { |value| value * value }, "Enumerable sum block")
tutorial_check([2.0, 3.0], Tensor[1, 2, 3].slice(1..2).to_a, "vector Range slice")
tutorial_check([1, 2, 3, 4], values.to_a.flatten.map(&:to_i), "nested Ruby array")
tutorial_check([1.0, 2.0, 3.0], Tensor.array([1, 2, 3]).to_a, "array vector")
row_view = values.select_axis(0)
values.map_values! { |n| n * 10 }
tutorial_check([10.0, 20.0], row_view.to_a, "existing row view sees mapped values")

# 06: intentionally tiny and well-conditioned linear regression example.
x = Tensor.array([[1, 0], [1, 1], [1, 2]], dtype: :float64)
y = Tensor.array([[1], [3], [5]], dtype: :float64)
weights = x.t.matmul(x).solve(x.t.matmul(y))
tutorial_approx(1.0, weights[0, 0], "intercept")
tutorial_approx(2.0, weights[1, 0], "slope")
tutorial_check([[1.0], [3.0], [5.0]], x.matmul(weights).to_a, "fitted values")

# 07: train only on training rows; score disjoint examples.
train = Tensor.array([[1, -2], [1, -1], [1, 1], [1, 2]], dtype: :float64)
labels = Tensor.array([[0], [0], [1], [1]], dtype: :float64)
weights = train.t.matmul(train).solve(train.t.matmul(labels))
held_out = Tensor.array([[1, -3], [1, 3]], dtype: :float64)
expected = [0, 1]
scores = held_out.matmul(weights)
predicted = (0...held_out.row_count).map { |row| scores[row, 0] >= 0.5 ? 1 : 0 }
tutorial_check([[0, 1], 2], [predicted, predicted.zip(expected).count { |a, b| a == b }],
               "held-out classifier predictions")

# 08: CPU batch multiplication treats the last two axes as a matrix.
points = Tensor[[[1, 2], [3, 4]], [[5, 6], [7, 8]]]
projection = Tensor[[2], [-1]]
tutorial_check([[[0.0], [2.0]], [[4.0], [6.0]]], points.matmul(projection, device: :cpu).to_a, "batched projection")

# 09: a portable array file stores a view's logical data.
require_relative "../lib/tensor/npy"
require "stringio"
buffer = StringIO.new("".b)
Tensor[[1, 2], [3, 4]].permute(1, 0).save_npy(buffer)
buffer.rewind
tutorial_check([[1.0, 3.0], [2.0, 4.0]], Tensor.load_npy(buffer).to_a, "logical NPY buffer")

# 10: fit population statistics only on training rows.
train = Tensor[[1, 8], [3, 8], dtype: :float64]
held_out = Tensor[[5, 8], dtype: :float64]
mean = train.mean(axis: 0)
scale = train.stddev(axis: 0).map_values { |x| x.zero? ? 1.0 : x }
tutorial_check([[3.0, 0.0]], ((held_out - mean) / scale).to_a, "train-only preprocessing")

# 11: a view drops an axis; gathering keeps it and preserves repetition.
samples = Tensor.build([3, 2, 2]) { |batch, row, col| batch * 10 + row * 2 + col }
tutorial_check([2, 2], samples.select_axis(1).shape, "single sample rank")
tutorial_check([[[20, 21], [22, 23]], [[0, 1], [2, 3]], [[20, 21], [22, 23]]],
               samples.gather([2, 0, 2]).to_a, "batch gathering")
tutorial_check([2, 2, 3], samples.move_axis(0, -1).shape, "axis move")

# 12: uniform samples estimate a simple event probability.
require_relative "../lib/tensor/random"
samples = Tensor.random(4_000, seed: 17, dtype: :float64)
estimate = samples.count { |value| value < 0.25 }.fdiv(samples.size)
tutorial_check(true, (0.22..0.28).cover?(estimate), "seeded estimate")

puts "TensorRB tutorial assertions passed."
