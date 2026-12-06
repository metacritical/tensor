# Standalone opt-in random sampler checks: ruby -Ilib test/test_tensor_random.rb
require_relative "../lib/tensor/random"

module TensorRandomTests
  module_function

  def check(condition, message)
    raise message unless condition
  end

  def raises(error, message)
    begin
      yield
    rescue error
      return
    end
    raise "#{message}: expected #{error}"
  end

  def test_uniform_seed_dtype_and_shape
    %w[float32 float64].each do |dtype|
      first = Tensor.random([2, 3], seed: 713, dtype: dtype)
      second = Tensor.random([2, 3], seed: 713, dtype: dtype)
      check(first.shape == [2, 3] && first.dtype == dtype, "uniform shape and dtype #{dtype}")
      check(first.to_a == second.to_a, "uniform seeded reproducibility #{dtype}")
      check(first.each.all? { |value| value >= 0.0 && value < 1.0 }, "uniform bounds #{dtype}")
      check(first.view? == false && first.contiguous?, "uniform owns dense storage #{dtype}")
    end
    a = Tensor.random([3], seed: 28, range: -2.0...3.0)
    check(a.each.all? { |value| value >= -2.0 && value <= 3.0 }, "custom uniform range")
    seeded = Tensor.random([3], seed: 44).to_a
    check(seeded == Tensor.random([3], rng: Random.new(44)).to_a, "seed and explicit rng agree")
  end

  def test_normal_seed_and_independent_storage
    first = Tensor.randn([2, 3], seed: 81, dtype: :float64)
    second = Tensor.randn([2, 3], seed: 81, dtype: :float64)
    check(first.to_a == second.to_a, "normal seeded reproducibility")
    check(first.each.all?(&:finite?), "normal samples finite")
    first[0, 0] = 123.0
    check(second[0, 0] != 123.0, "normal samples own independent buffers")
    check(Tensor.randn([3], seed: 81, dtype: :float32).dtype == "float32", "normal float32")
  end

  def test_scalar_and_empty_shapes
    scalar = Tensor.random([], seed: 2)
    check(scalar.shape == [] && scalar.size == 1 && scalar.item >= 0.0, "uniform scalar")
    normal_scalar = Tensor.randn([], seed: 2)
    check(normal_scalar.shape == [] && normal_scalar.item.finite?, "normal scalar")
    [[0], [2, 0, 3]].each do |shape|
      [Tensor.random(shape, seed: 1), Tensor.randn(shape, seed: 1)].each do |tensor|
        check(tensor.shape == shape && tensor.size.zero? && tensor.each.to_a.empty?, "empty #{shape}")
      end
    end
  end

  def test_validation_and_local_generator_state
    raises(ArgumentError, "rng and seed exclusive") { Tensor.random([1], rng: Random.new(1), seed: 1) }
    raises(TypeError, "invalid generator") { Tensor.randn([1], rng: Object.new) }
    raises(TypeError, "invalid seed") { Tensor.random([1], seed: "1") }
    raises(ArgumentError, "integer dtype unsupported") { Tensor.randn([1], dtype: :int8) }
    raises(TypeError, "range requires Range") { Tensor.random([1], range: [0, 1]) }
    raises(ArgumentError, "range ascending") { Tensor.random([1], range: 3.0..2.0) }
    raises(ArgumentError, "nonfinite range") { Tensor.random([1], range: 0.0..Float::INFINITY) }
    raises(ArgumentError, "shape error") { Tensor.random([-1], seed: 1) }

    rng = Random.new(14)
    first = rng.rand
    Tensor.randn([3], seed: 99)
    check(rng.rand == Random.new(14).tap { |copy| copy.rand }.rand, "seeded call leaves independent RNG untouched")
    check(first >= 0.0, "rng state check")
    source = Random.new(14)
    actual = Tensor.random([2], rng: source).to_a
    expected = Random.new(14)
    check(actual == [expected.rand, expected.rand].map { |value| [value].pack('f').unpack1('f') }, "explicit RNG consumes expected draws")
  end
end

methods = TensorRandomTests.singleton_methods.grep(/^test_/).sort
methods.each do |method|
  TensorRandomTests.public_send(method)
  puts "#{method}: OK"
end
puts "All #{methods.length} random tests passed."
