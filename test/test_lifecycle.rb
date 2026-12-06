# Standalone lifecycle checks: rebuild tensor_ext, then ruby test/test_lifecycle.rb.
require_relative "../lib/tensor"

module TensorLifecycle
  module_function

  def assert_equal(expected, actual, context)
    raise "#{context}: expected #{expected.inspect}, got #{actual.inspect}" unless expected == actual
  end

  def assert_raises(error_class, context)
    begin
      yield
    rescue error_class
      return
    end
    raise "#{context}: expected #{error_class}"
  end

  def test_deep_dup_and_clone
    [
      [[1.0, 2.0], [3.0, 4.0]],
      [1, 2, 3],
      [[[1.0, 2.0]], [[3.0, 4.0]]]
    ].each do |values|
      original = Tensor.from_array(values)
      [original.dup, original.clone].each do |copy|
        context = "shape #{original.shape} #{copy.equal?(original) ? 'same object' : 'copy'}"
        raise "#{context}: copying must create a new object" if copy.equal?(original)
        assert_equal original.shape, copy.shape, "#{context} shape"
        assert_equal original.dtype, copy.dtype, "#{context} dtype"
        assert_equal values, copy.to_a, "#{context} contents"
        indices = Array.new(original.rank, 0)
        copy[*indices] = 9
        assert_equal 1, original[*indices], "#{context} copy does not alias source"
        original[*indices] = 7
        assert_equal 9, copy[*indices], "#{context} source does not alias copy"
        original[*indices] = 1
      end
    end
    GC.start
  end

  def test_frozen_copy_semantics
    source = Tensor.from_array([1.0, 2.0]).freeze
    copied = source.dup
    cloned = source.clone
    assert_equal false, copied.frozen?, "dup of frozen tensor is mutable"
    assert_equal true, cloned.frozen?, "clone of frozen tensor stays frozen"
    copied[0] = 5.0
    assert_equal [1.0, 2.0], source.to_a, "frozen source unchanged by dup"
    assert_equal [1.0, 2.0], cloned.to_a, "clone has independent contents"
    assert_raises(FrozenError, "frozen clone assignment") { cloned[0] = 8.0 }
  end

  def test_initialize_is_atomic_and_checks_frozen
    tensor = Tensor.from_array([[1.0, 2.0], [3.0, 4.0]])
    tensor.freeze
    assert_raises(FrozenError, "frozen initialize") { tensor.send(:initialize, 1, 2) }
    assert_equal [[1.0, 2.0], [3.0, 4.0]], tensor.to_a, "frozen tensor unchanged"

    tensor = Tensor.new(1, 2, dtype: "float64")
    tensor[0, 0] = 3.0
    tensor[0, 1] = 4.0
    [
      [ArgumentError, [-1, 2], {}],
      [ArgumentError, [2, 2], {dtype: "not-a-dtype"}],
      [TypeError, [1, 2], {dtype: Object.new}]
    ].each do |error_class, dimensions, keywords|
      assert_raises(error_class, "invalid reinitialize #{dimensions.inspect} #{keywords.inspect}") do
        tensor.send(:initialize, *dimensions, **keywords)
      end
      assert_equal [1, 2], tensor.shape, "failed reinitialize retains shape"
      assert_equal "float64", tensor.dtype, "failed reinitialize retains dtype"
      assert_equal [[3.0, 4.0]], tensor.to_a, "failed reinitialize retains contents"
    end
  end

  def test_uninitialized_objects_reject_storage_operations
    tensor = Tensor.allocate
    assert_raises(ArgumentError, "uninitialized indexing") { tensor[0, 0] }
    assert_raises(ArgumentError, "uninitialized assignment") { tensor[0, 0] = 1.0 }
    assert_raises(ArgumentError, "uninitialized scale") { tensor.scale(2.0) }
    assert_raises(ArgumentError, "uninitialized softmax") { tensor.softmax }
    assert_raises(ArgumentError, "uninitialized cross entropy") { tensor.cross_entropy_loss([0]) }
  end

  def test_invalid_inputs_survive_repeated_gc
    probabilities = Tensor.from_array([[0.75, 0.25], [0.2, 0.8]], "float64")
    5.times do
      assert_raises(ArgumentError, "negative label") { probabilities.cross_entropy_loss([-1, 1]) }
      assert_raises(ArgumentError, "label exceeds column count") { probabilities.cross_entropy_loss([0, 2]) }
      assert_raises(TypeError, "non-numeric label") { probabilities.cross_entropy_loss([0, Object.new]) }
      assert_raises(ArgumentError, "negative shape dimension") { Tensor.zeros(shape: [2, -1]) }
      assert_raises(TypeError, "non-numeric shape dimension") { Tensor.zeros(shape: [2, Object.new]) }
      assert_raises(ArgumentError, "ragged nested arrays") { Tensor.from_array([[1.0, 2.0], [3.0]]) }
      assert_raises(TypeError, "bad nested value conversion") { Tensor.from_array([[1.0, 2.0], [3.0, Object.new]]) }
      assert_raises(ArgumentError, "ragged matrix arrays") { Tensor.from_arrays([[1.0, 2.0], [3.0]]) }
      assert_raises(TypeError, "bad matrix value conversion") { Tensor.from_arrays([[1.0, 2.0], [3.0, Object.new]]) }
      assert_raises(ArgumentError, "nil block result") { Tensor.build(1, 2) { |_row, _column| nil } }
      assert_raises(TypeError, "bad block value conversion") { Tensor.build(1, 2) { |_row, _column| Object.new } }
      GC.start
      assert_equal [[0.75, 0.25], [0.2, 0.8]], probabilities.to_a, "source survives invalid loss input"
    end
  end

  def test_gc_stress_preserves_owned_results
    original_stress = GC.stress
    begin
      GC.stress = true
      tensor = Tensor.build(2, 2, dtype: "float64") { |row, column| row + column + 1 }
      copied = tensor.dup.to_dtype("float32")
      assert_equal [[1.0, 2.0], [2.0, 3.0]], copied.to_a, "owned result under GC stress"
      tensor.send(:initialize, 1, 3, dtype: "int16")
      assert_equal [1, 3], tensor.shape, "successful reinitialize shape"
      assert_equal [[0, 0, 0]], tensor.to_a, "successful reinitialize resets data"
      assert_equal [[1.0, 2.0], [2.0, 3.0]], copied.to_a, "copy survives reinitialize"
    ensure
      GC.stress = original_stress
    end
  end

  def test_float_to_integer_range_checks
    [128.0, Float::INFINITY, Float::NAN].each do |number|
      assert_raises(RangeError, "int8 array cast rejects #{number.inspect}") do
        Tensor.from_array([number], "int8")
      end
      assert_raises(RangeError, "int8 dtype cast rejects #{number.inspect}") do
        Tensor.from_array([number], "float64").to_dtype("int8")
      end
    end
    assert_equal [-128, 127], Tensor.from_array([-128.0, 127.0], "int8").to_a,
                 "int8 valid boundary values"
  end
end

methods = TensorLifecycle.singleton_methods.grep(/^test_/).sort
failures = []
methods.each do |name|
  begin
    TensorLifecycle.public_send(name)
    puts "#{name}: OK"
  rescue StandardError => error
    failures << name
    warn "#{name}: FAILED (#{error.class}: #{error.message})"
  end
end
abort "#{failures.length} of #{methods.length} lifecycle tests failed" unless failures.empty?
puts "All #{methods.length} lifecycle tests passed."
