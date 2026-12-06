require_relative 'grad'
require_relative 'random'

class Tensor
  module NN
    # A parameter owns mutable training state; a forward pass takes an isolated
    # Grad snapshot so later updates do not change the recorded computation.
    class Parameter
      attr_reader :value

      def initialize(value)
        @value = value.dup.freeze
      end

      def variable
        @variable ||= Tensor.variable(value)
      end

      def grad = @variable&.grad

      def zero_grad!
        @variable&.zero_grad!
        self
      end

      def replace!(replacement)
        unless replacement.is_a?(Tensor) && replacement.shape == value.shape && replacement.dtype == value.dtype
          raise ArgumentError, 'Parameter replacement must preserve shape and dtype'
        end
        @value = replacement.dup.freeze
        @variable = nil
        self
      end
    end

    class Module
      def named_parameters = {}
      def parameters = named_parameters.values
      def state_dict = named_parameters.transform_values { |parameter| parameter.value.dup }

      def load_state_dict!(weights)
        expected = named_parameters
        unless weights.is_a?(Hash) && weights.keys.sort == expected.keys.sort
          raise ArgumentError, 'Checkpoint parameter names do not match'
        end
        expected.each do |name, parameter|
          replacement = weights.fetch(name)
          unless replacement.is_a?(Tensor) && replacement.shape == parameter.value.shape && replacement.dtype == parameter.value.dtype
            raise ArgumentError, "Checkpoint tensor does not match parameter: #{name}"
          end
        end
        expected.each { |name, parameter| parameter.replace!(weights.fetch(name)) }
        self
      end
    end

    class Linear < Module
      attr_reader :weight, :bias

      def initialize(in_features, out_features, bias: true, seed: nil, dtype: :float32)
        unless [in_features, out_features].all? { |dimension| dimension.is_a?(Integer) && dimension.positive? }
          raise ArgumentError, 'Linear feature counts must be positive integers'
        end
        bound = 1.0 / Math.sqrt(in_features)
        @weight = Parameter.new(Tensor.random([in_features, out_features], seed: seed, dtype: dtype, range: -bound...bound))
        @bias = Parameter.new(Tensor.zeros([out_features], dtype: dtype)) if bias
      end

      def call(input)
        node = input.is_a?(Tensor::Grad) ? input : Tensor.variable(input, requires_grad: false)
        output = node.matmul(weight.variable)
        bias ? output + bias.variable : output
      end

      def named_parameters
        bias ? {'weight' => weight, 'bias' => bias} : {'weight' => weight}
      end
    end

    class SGD
      def initialize(parameters, lr:)
        @parameters = parameters.to_a.uniq
        unless @parameters.all? { |parameter| parameter.is_a?(Parameter) }
          raise TypeError, 'SGD parameters must be NN::Parameter objects'
        end
        @lr = Float(lr)
        raise ArgumentError, 'Learning rate must be positive and finite' unless @lr.positive? && @lr.finite?
      end

      def zero_grad!
        @parameters.each(&:zero_grad!)
        self
      end

      def step
        @parameters.each do |parameter|
          gradient = parameter.grad
          parameter.replace!(parameter.value - gradient * @lr) if gradient
        end
        self
      end
    end
  end
end
