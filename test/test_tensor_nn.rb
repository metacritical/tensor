require_relative '../lib/tensor/nn'

module TensorNNTests
  module_function

  def check(value, message)
    raise message unless value
  end

  def test_deterministic_linear_training_and_state_roundtrip
    layer = Tensor::NN::Linear.new(2, 2, seed: 42, dtype: :float64)
    clone = Tensor::NN::Linear.new(2, 2, seed: 42, dtype: :float64)
    input = Tensor[[2, 0], [0, 2], dtype: :float64]
    labels = [0, 1]
    initial = layer.call(input).cross_entropy(labels).value.item
    check(layer.state_dict.values.map(&:to_a) == clone.state_dict.values.map(&:to_a), 'Seed reproducibility')
    optimizer = Tensor::NN::SGD.new(layer.parameters, lr: 0.2)
    30.times do
      optimizer.zero_grad!
      layer.call(input).cross_entropy(labels).backward
      optimizer.step
    end
    final = layer.call(input).cross_entropy(labels).value.item
    check(final < initial / 3, 'SGD should lower classification loss')
    saved = layer.state_dict
    clone.load_state_dict!(saved)
    check(clone.call(input).value.to_a == layer.call(input).value.to_a, 'State round-trip gives equal scores')
    saved.fetch('weight')[0, 0] = 0
    check(saved.fetch('weight')[0, 0] != layer.weight.value[0, 0], 'State snapshot is independent')
  end

  def test_checkpoint_rejects_bad_shapes_before_updates
    layer = Tensor::NN::Linear.new(2, 2, seed: 1)
    before = layer.state_dict
    begin
      layer.load_state_dict!('weight' => Tensor.ones([2, 2]), 'bias' => Tensor[0])
      raise 'expected mismatched weights to fail'
    rescue ArgumentError
      check(layer.state_dict.values.map(&:to_a) == before.values.map(&:to_a), 'Invalid checkpoint must not change weights')
    end
  end
end

checks = TensorNNTests.singleton_methods.grep(/^test_/).sort
checks.each { |test| TensorNNTests.public_send(test); puts "#{test}: OK" }
puts "All #{checks.size} NN tests passed."
