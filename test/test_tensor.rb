require_relative "../lib/tensor"

ENV["OMP_NUM_THREADS"] = "1"

def assert(condition, message = "assertion failed")
  raise message unless condition
end

def assert_equal(expected, actual, message = nil)
  message ||= "expected #{expected.inspect}, got #{actual.inspect}"
  assert(expected == actual, message)
end

def assert_in_delta(expected, actual, delta, message = nil)
  diff = (expected - actual).abs
  message ||= "expected #{actual} to be within #{delta} of #{expected} (diff #{diff})"
  assert(diff <= delta, message)
end

def assert_raises(error_class)
  raised = false
  begin
    yield
  rescue => e
    raise e unless e.is_a?(error_class)
    raised = true
  end
  assert(raised, "expected #{error_class} to be raised")
end

def test_tensor_creation_and_to_a
  m = Tensor.new(2, 2, dtype: "float32")
  assert_equal 2, m.row_count
  assert_equal 2, m.column_count
  array = m.to_a
  assert_equal [[0.0, 0.0], [0.0, 0.0]], array
end

def test_tensor_multiply_float32
  a = Tensor.from_arrays([[1.0, 2.0], [3.0, 4.0]], 32)
  b = Tensor.from_arrays([[5.0, 6.0], [7.0, 8.0]], 32)
  c = a.multiply(b)

  assert_equal [[19.0, 22.0], [43.0, 50.0]], c.to_a
end

def test_tensor_multiply_rejects_int_dtype
  a = Tensor.new(2, 2, dtype: "int16")
  b = Tensor.new(2, 2, dtype: "int16")
  assert_raises(ArgumentError) { a.multiply(b) }
end

def test_build_with_block_and_dtype
  m = Tensor.build(2, 3, dtype: "float64") { |i, j| i + j }
  assert_equal [[0.0, 1.0, 2.0], [1.0, 2.0, 3.0]], m.to_a
end

def test_from_arrays_validates_shape
  assert_raises(ArgumentError) do
    Tensor.from_arrays([[1.0, 2.0], [3.0]], 32)
  end
end

def test_softmax_rows_sum_to_one
  m = Tensor.from_arrays([[1.0, 2.0, 3.0]], 64)
  s = m.softmax
  row = s.to_a.first
  sum = row.inject(0.0, :+)
  assert_in_delta 1.0, sum, 1e-6
end

def test_cross_entropy_loss_and_gradient
  probs = Tensor.from_arrays([[0.7, 0.3], [0.1, 0.9]], 64)
  loss, grad = probs.cross_entropy_loss([0, 1])

  assert(loss.is_a?(Float), "loss should be a Float")
  assert_equal 2, grad.row_count
  assert_equal 2, grad.column_count
end

def test_cross_entropy_invalid_labels
  probs = Tensor.from_arrays([[0.7, 0.3]], 64)
  assert_raises(ArgumentError) { probs.cross_entropy_loss([2]) }
end

def test_int_storage_roundtrip
  m = Tensor.new(2, 2, dtype: "int16")
  m[0, 0] = 42
  m[1, 1] = -3
  array = m.to_a
  assert_equal [[42.0, 0.0], [0.0, -3.0]], array
end

def test_nd_zeros_and_shape_and_indexing
  t = Tensor.zeros(shape: [2, 3, 4], dtype: "float32")
  assert_equal [2, 3, 4], t.shape
  assert_equal 3, t.rank
  assert_equal 2 * 3 * 4, t.size

  t[0, 1, 2] = 5.0
  nested = t.to_a
  assert_equal 5.0, nested[0][1][2]
end

def test_nd_from_array_roundtrip
  nested = [
    [[1.0, 2.0], [3.0, 4.0]],
    [[5.0, 6.0], [7.0, 8.0]]
  ]
  t = Tensor.from_array(nested, "float32")
  assert_equal [2, 2, 2], t.shape
  assert_equal nested, t.to_a
end

def test_rectangular_cpu_matmul
  [32, 64].each do |dtype|
    left = Tensor.from_arrays([[1, 2, 3], [4, 5, 6]], dtype)
    right = Tensor.from_arrays([[2, 3], [4, 5], [6, 7]], dtype)
    expected = [[28.0, 34.0], [64.0, 79.0]]
    assert_equal expected, left.matmul(right, backend: :cpu).to_a
    assert_equal expected, left.multiply(right).to_a
    assert_raises(ArgumentError) { left.matmul(right, backend: :gpu) }
  end
end

def test_matmul_rejects_rank_below_two_or_nontensor
  vector = Tensor.zeros(shape: [2], dtype: "float32")
  assert_raises(ArgumentError) { vector.matmul(vector) }
  assert_raises(TypeError) { vector.matmul([]) }
end

def test_native_ane_matmul
  unless Tensor.ane_available?
    assert(ENV["TENSOR_REQUIRE_ANE"] != "1", "ANE runtime unavailable")
    m = Tensor.from_arrays([[1]], 32)
    assert_raises(RuntimeError) { m.matmul(m, backend: :ane) }
    return
  end

  rng = Random.new(42)
  left = Tensor.build(97, 145, dtype: "float32") { rng.rand(-0.5..0.5) }
  2.times do
    # Change the right operand to verify that cached programs use runtime inputs.
    right = Tensor.build(145, 161, dtype: "float32") { rng.rand(-0.5..0.5) }
    cpu = left.matmul(right, backend: :cpu).to_a.flatten
    ane = left.matmul(right, backend: :ane).to_a.flatten
    cpu.zip(ane).each { |expected, actual| assert_in_delta expected, actual, 0.003 }
  end

  double = Tensor.from_arrays([[1]], 64)
  assert_raises(RuntimeError) { double.matmul(double, backend: :ane) }
  out_of_range = Tensor.from_arrays([[Float::INFINITY]], 32)
  assert_raises(RuntimeError) { out_of_range.matmul(out_of_range, backend: :ane) }
end

tests = (methods + private_methods).grep(/^test_/)
failures = []

tests.each do |m|
  begin
    send(m)
    puts "#{m}: OK"
  rescue => e
    failures << [m, e]
    warn "#{m}: FAILED (#{e.class}: #{e.message})"
  end
end

if failures.empty?
  puts "All #{tests.size} tests passed."
else
  warn "#{failures.size} of #{tests.size} tests failed."
  exit 1
end
