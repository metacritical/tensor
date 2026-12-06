# Standalone device-selection and optional Metal tests. Run after fresh native build.
# Numeric parity checks test output, not proof of a particular GPU execution path.
require_relative "../lib/tensor"

module TensorDeviceTests
  module_function

  def assert(condition, context)
    raise context unless condition
  end

  def assert_equal(expected, actual, context)
    assert(expected == actual, "#{context}: expected #{expected.inspect}, got #{actual.inspect}")
  end

  def assert_raises(error_class, context)
    begin
      yield
    rescue error_class
      return
    end
    raise "#{context}: expected #{error_class}"
  end

  def matrix(data, dtype = "float32")
    Tensor.from_array(data, dtype)
  end

  def assert_matrix_close(expected, actual, tolerance, context)
    assert_equal expected.shape, actual.shape, "#{context} shape"
    expected.to_a.flatten.zip(actual.to_a.flatten).each_with_index do |(left, right), index|
      assert((left - right).abs <= tolerance,
             "#{context} element #{index}: expected #{left.inspect}, got #{right.inspect}")
    end
  end

  def test_device_inventory_and_alias
    available = Tensor.devices
    assert(available.is_a?(Array), "device inventory is Array")
    assert(available.all? { |name| name.is_a?(Symbol) }, "device names are symbols")
    assert_equal available.uniq, available, "device inventory has unique names"
    assert(available.include?(:cpu), "CPU is always available")
    assert((available - [:cpu, :metal, :ane]).empty?, "device inventory only advertises supported names")
    [:cpu, :metal, :ane].each do |name|
      assert_equal available.include?(name), Tensor.device_available?(name),
                   "#{name} availability agrees with inventory"
    end
    assert_equal Tensor.device_available?(:metal), Tensor.device_available?(:mps),
                 "MPS alias maps to Metal availability"
    assert_equal :cpu, Tensor.device, "default scoped device is CPU"
    assert_equal :cpu, Tensor.with_device(:cpu) { Tensor.device }, "CPU scope selection"
    assert_equal :cpu, Tensor.device, "CPU scope restores previous device"
    assert_raises(ArgumentError, "unknown device rejected") { Tensor.device_available?(:fictional) }
    assert_raises(ArgumentError, "unknown device scope rejected") do
      Tensor.with_device(:fictional) { :unreachable }
    end
  end

  def test_nested_scopes_exception_restoration_and_fiber_isolation
    alternate = Tensor.device_available?(:metal) ? :metal : :cpu
    Tensor.with_device(alternate) do
      assert_equal alternate, Tensor.device, "outer scoped device"
      Tensor.with_device(:cpu) { assert_equal :cpu, Tensor.device, "inner CPU scope" }
      assert_equal alternate, Tensor.device, "outer scope restored after nesting"
      seen = Fiber.new { Tensor.device }.resume
      assert_equal :cpu, seen, "new fiber starts at default CPU device"
      assert_raises(RuntimeError, "scope exception propagates") do
        Tensor.with_device(:cpu) { raise RuntimeError, "intentional scope exit" }
      end
      assert_equal alternate, Tensor.device, "scope restored after exception"
    end
    assert_equal :cpu, Tensor.device, "outer scope restored after exit"
    if Tensor.device_available?(:metal)
      assert_equal :metal, Tensor.with_device(:mps) { Tensor.device },
                   "MPS alias is canonical Metal scope"
    else
      assert_raises(RuntimeError, "unavailable Metal scope rejects explicitly") do
        Tensor.with_device(:metal) { :unreachable }
      end
    end
  end

  def test_per_call_device_selection_and_legacy_backend
    left = matrix([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    right = matrix([[2.0, 3.0], [4.0, 5.0], [6.0, 7.0]])
    expected = [[28.0, 34.0], [64.0, 79.0]]
    assert_equal expected, left.matmul(right, device: :cpu).to_a, "per-call CPU selection"
    assert_equal expected, left.matmul(right, backend: :cpu).to_a, "legacy CPU backend"
    assert_equal expected, left.multiply(right, device: :cpu).to_a,
                 "multiply alias accepts device keyword"
    assert_raises(ArgumentError, "device and backend keywords conflict") do
      left.matmul(right, device: :cpu, backend: :cpu)
    end
    assert_raises(ArgumentError, "unknown per-call device rejected") do
      left.matmul(right, device: :fictional)
    end
    if Tensor.device_available?(:metal)
      Tensor.with_device(:metal) do
        assert_equal expected, left.matmul(right, device: :cpu).to_a,
                     "per-call CPU overrides Metal scope"
        assert_equal expected, left.multiply(right, device: :cpu).to_a,
                     "multiply CPU override of Metal scope"
      end
    end
  end

  def test_optional_metal_parity_or_explicit_unavailable_errors
    available = Tensor.device_available?(:metal)
    assert(available || ENV["TENSOR_REQUIRE_METAL"] != "1",
           "TENSOR_REQUIRE_METAL=1 requires available Metal")
    left_base = matrix([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0],
                        [6.0, 7.0, 8.0], [9.0, 10.0, 11.0],
                        [12.0, 13.0, 14.0]])
    left = left_base.slice(axis: 0, start: 1, length: 4).permute(1, 0) # 3x4, offset/strided
    right_base = matrix([[0.0, 2.0, 4.0, 6.0], [1.0, 3.0, 5.0, 7.0],
                         [2.0, 4.0, 6.0, 8.0], [3.0, 5.0, 7.0, 9.0]])
    right = right_base.slice(axis: 0, start: 1, length: 3).permute(1, 0) # 4x3, offset/strided
    cpu = left.matmul(right, device: :cpu)
    if available
      assert_matrix_close(cpu, left.matmul(right, device: :metal), 0.003,
                          "Metal rectangular strided matmul")
      assert_matrix_close(cpu, left.matmul(right, device: :mps), 0.003,
                          "MPS alias rectangular strided matmul")
      Tensor.with_device(:metal) do
        assert_matrix_close(cpu, left.multiply(right), 0.003,
                            "scoped Metal multiply alias")
        assert_matrix_close(cpu, left.matmul(right), 0.003,
                            "scoped Metal matmul")
      end
      doubles = matrix([[1.0]], "float64")
      assert_raises(ArgumentError, "Metal rejects float64 explicitly") do
        doubles.matmul(doubles, device: :metal)
      end
      empty = Tensor.zeros(shape: [0, 3], dtype: "float32")
      result = empty.matmul(matrix([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), device: :metal)
      assert_equal [0, 2], result.shape, "Metal empty result shape"
      assert_equal [], result.to_a, "Metal empty result values"
    else
      assert_raises(RuntimeError, "unavailable Metal per-call selection rejects") do
        left.matmul(right, device: :metal)
      end
      assert_raises(RuntimeError, "unavailable MPS alias rejects") do
        left.matmul(right, device: :mps)
      end
    end
  end
end

methods = TensorDeviceTests.singleton_methods.grep(/^test_/).sort
failures = []
methods.each do |name|
  begin
    TensorDeviceTests.public_send(name)
    puts "#{name}: OK"
  rescue StandardError => error
    failures << name
    warn "#{name}: FAILED (#{error.class}: #{error.message})"
  end
end
abort "#{failures.size} of #{methods.size} device tests failed" unless failures.empty?
puts "All #{methods.size} device tests passed."
