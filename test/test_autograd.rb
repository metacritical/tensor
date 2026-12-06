# Standalone reverse-mode autograd tests. Run after graph implementation is built.
require_relative "../lib/tensor/grad"

module TensorAutogradTests
  module_function

  def assert(condition, context)
    raise context unless condition
  end

  def assert_equal(expected, actual, context)
    assert(expected == actual, "#{context}: expected #{expected.inspect}, got #{actual.inspect}")
  end

  def assert_close(expected, actual, tolerance, context)
    assert((expected - actual).abs <= tolerance,
           "#{context}: expected #{expected.inspect}, got #{actual.inspect}")
  end

  def assert_tensor_close(expected, tensor, tolerance, context)
    expected_shape = Tensor.from_array(expected, tensor.dtype).shape
    assert_equal expected_shape, tensor.shape, "#{context} shape"
    expected.flatten.zip(tensor.to_a.flatten).each_with_index do |(target, actual), index|
      assert_close target, actual, tolerance, "#{context} element #{index}"
    end
  end

  def assert_raises(error_class, context)
    begin
      yield
    rescue error_class
      return
    end
    raise "#{context}: expected #{error_class}"
  end

  def finite_difference(values, index, epsilon = 1e-5)
    high = values.dup
    low = values.dup
    high[index] += epsilon
    low[index] -= epsilon
    (yield(high) - yield(low)) / (2 * epsilon)
  end

  def test_variable_snapshot_gradient_and_seed_validation
    original = Tensor.array([2.0, -3.0], dtype: "float64")
    node = Tensor.variable(original, requires_grad: true)
    assert_equal nil, node.grad, "no gradient before backward"
    assert(node.value.frozen?, "graph values are Ruby-frozen")
    assert_equal [2.0, -3.0], node.value.to_a, "initial snapshot"
    original[0] = 99.0
    assert_equal 2.0, node.value[0], "graph snapshot independent of source"
    assert_raises(FrozenError, "graph value cannot be mutated") { node.value[0] = 10.0 }
    assert_raises(ArgumentError, "vector backward needs explicit seed") { node.backward }
    assert_raises(ArgumentError, "seed shape must match output") do
      node.backward(Tensor.array([1.0], dtype: "float64"))
    end
    node.backward(Tensor.array([2.0, -1.0], dtype: "float64"))
    assert_tensor_close [2.0, -1.0], node.grad, 1e-12, "explicit vector seed"
    node.zero_grad!
    assert_equal nil, node.grad, "zero_grad! clears node gradient"
  end

  def test_shared_subgraph_repeated_backward_and_constants
    x = Tensor.variable(Tensor.scalar(2.0, dtype: "float64"))
    shared = x * x
    loss = shared + shared + 3.0
    assert_close 11.0, loss.value.item, 1e-12, "shared forward value"
    loss.backward
    assert_close 8.0, x.grad.item, 1e-12, "shared graph derivative"
    loss.backward
    assert_close 16.0, x.grad.item, 1e-12, "repeated backward accumulates"
    x.zero_grad!
    assert_equal nil, x.grad, "leaf gradient can be cleared independently"
    # The output graph remains reusable after clearing this leaf.
    loss.backward
    assert_close 8.0, x.grad.item, 1e-12, "cleared leaf receives one traversal"
  end

  def test_broadcast_arithmetic_gradients_against_finite_difference
    values = [1.3, -0.7]
    weights = Tensor.array([2.0, -3.0], dtype: "float64")
    x = Tensor.variable(Tensor.array(values, dtype: "float64"))
    y = Tensor.variable(weights)
    loss = ((x + y) * x / (y + 4.0) - y).sum
    loss.backward
    2.times do |index|
      numerical = finite_difference(values, index) do |candidate|
        candidate.zip(weights.to_a).sum do |a, b|
          (a + b) * a / (b + 4.0) - b
        end
      end
      assert_close numerical, x.grad[index], 1e-6, "finite difference x[#{index}]"
    end
    assert_tensor_close [-1.0 + (values[0] * (4.0 - values[0])) / 36.0,
                         -1.0 + (values[1] * (4.0 - values[1]))],
                        y.grad, 1e-10, "second operand derivative"
  end

  def test_broadcast_reduction_gradient_and_axis_mean
    x = Tensor.variable(Tensor.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype: "float64"))
    row_bias = Tensor.variable(Tensor.array([0.5, -1.0, 2.0], dtype: "float64"))
    loss = (x + row_bias).mean(axis: 0).sum
    loss.backward
    assert_tensor_close [[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]], x.grad,
                        1e-12, "mean-reduced input gradient"
    assert_tensor_close [1.0, 1.0, 1.0], row_bias.grad, 1e-12,
                        "broadcast bias gradient sums batch rows"
    # Keepdims and multi-axis reduction should restore the original input shape.
    another = Tensor.variable(Tensor.array([[1.0, 2.0], [3.0, 4.0]], dtype: "float64"))
    another.sum(axis: [0, 1], keepdims: true).sum.backward
    assert_tensor_close [[1.0, 1.0], [1.0, 1.0]], another.grad,
                        1e-12, "multi-axis keepdims backward"
  end

  def test_matrix_chain_and_snapshot_from_offset_view
    source = Tensor.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]], dtype: "float64")
    viewed = source.slice(axis: 0, start: 1, length: 2).permute(1, 0)
    left = Tensor.variable(viewed)
    source[1, 0] = 100.0
    assert_equal [[3.0, 6.0], [4.0, 7.0], [5.0, 8.0]], left.value.to_a,
                 "graph copies offset view logical order"
    right = Tensor.variable(Tensor.array([[2.0], [-1.0]], dtype: "float64"))
    loss = left.matmul(right).relu.sum
    assert_close 3.0, loss.value.item, 1e-12, "matmul and relu forward"
    loss.backward
    assert_tensor_close [[0.0, 0.0], [2.0, -1.0], [2.0, -1.0]], left.grad,
                        1e-12, "left matmul+relu gradient"
    assert_tensor_close [[9.0], [15.0]], right.grad,
                        1e-12, "right matmul+relu gradient"
  end

  def test_logits_cross_entropy_stable_extreme_and_gradient
    logits = Tensor.variable(Tensor.array([[1000.0, -1000.0], [-1000.0, 1000.0]],
                                          dtype: "float64"))
    loss = logits.cross_entropy([0, 1])
    assert_close 0.0, loss.value.item, 1e-12, "stable extreme correct-class loss"
    loss.backward
    assert_tensor_close [[0.0, 0.0], [0.0, 0.0]], logits.grad,
                        1e-12, "extreme correct-class gradient"
    logits.zero_grad!
    wrong = logits.cross_entropy([1, 0])
    assert_close 2000.0, wrong.value.item, 1e-9, "stable extreme wrong-class loss"
    wrong.backward
    assert_tensor_close [[0.5, -0.5], [-0.5, 0.5]], logits.grad,
                        1e-12, "stable extreme logit gradient"
  end
end

methods = TensorAutogradTests.singleton_methods.grep(/^test_/).sort
failures = []
methods.each do |name|
  begin
    TensorAutogradTests.public_send(name)
    puts "#{name}: OK"
  rescue StandardError => error
    failures << name
    warn "#{name}: FAILED (#{error.class}: #{error.message})"
  end
end
abort "#{failures.size} of #{methods.size} autograd tests failed" unless failures.empty?
puts "All #{methods.size} autograd tests passed."
