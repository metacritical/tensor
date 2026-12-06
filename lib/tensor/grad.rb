require_relative '../tensor'

class Tensor
  def self.variable(tensor, requires_grad: true)
    Grad.new(tensor, requires_grad: requires_grad)
  end

  # An immutable forward snapshot with explicit reverse-mode edges. Gradients
  # are accumulated separately and never change the forward tensors.
  class Grad
    attr_reader :value, :grad

    def initialize(tensor, requires_grad: true, parents: [])
      unless tensor.is_a?(Tensor) && %w[float32 float64].include?(tensor.dtype)
        raise ArgumentError, 'Differentiation requires a floating-point Tensor'
      end
      @value = tensor.dup.freeze
      @requires_grad = requires_grad
      @parents = parents.freeze
    end

    def requires_grad? = @requires_grad

    def zero_grad!
      @grad = nil
      self
    end

    def backward(seed = nil)
      unless seed || value.ndim.zero?
        raise ArgumentError, 'Non-scalar backward requires a seed Tensor'
      end
      seed ||= Tensor.ones([], dtype: value.dtype)
      unless seed.is_a?(Tensor) && seed.shape == value.shape && %w[float32 float64].include?(seed.dtype)
        raise ArgumentError, 'Seed must be a floating Tensor with the output shape'
      end
      pending = { self => seed.astype(value.dtype) }
      topological_order.reverse_each do |node|
        next unless (incoming = pending[node]) && node.requires_grad?

        node.send(:accumulate, incoming)
        node.send(:parents).each do |parent, pullback|
          next unless parent.requires_grad?

          contribution = pullback.call(incoming).astype(parent.value.dtype)
          pending[parent] = pending.key?(parent) ? pending[parent] + contribution : contribution
        end
      end
      self
    end

    def +(other) = binary(other, :+)
    def -(other) = binary(other, :-)
    def *(other) = binary(other, :*)
    def /(other) = binary(other, :/)
    def -@ = self * -1

    def coerce(other) = [constant(other), self]

    def matmul(other, **options)
      right = constant(other)
      unless value.ndim == 2 && right.value.ndim == 2
        raise ArgumentError, "Differentiable matmul currently requires rank-two inputs"
      end
      result = value.matmul(right.value, **options)
      derived(result, [[self, ->(g) { g.matmul(right.value.t, device: :cpu) }],
                       [right, ->(g) { value.t.matmul(g, device: :cpu) }]])
    end

    def relu
      derived(value.relu, [[self, ->(g) { g * value.relu_grad }]])
    end

    def sum(axis: nil, keepdims: false) = reduce(:sum, axis, keepdims)
    def mean(axis: nil, keepdims: false) = reduce(:mean, axis, keepdims)

    def cross_entropy(labels)
      loss, slope = value.cross_entropy(labels, gradient: true)
      derived(Tensor.scalar(loss, dtype: :float64), [[self, ->(g) { slope * g }]])
    end

    private

    attr_reader :parents

    def accumulate(incoming)
      @grad = (@grad ? @grad + incoming : incoming.dup).freeze
    end

    def topological_order
      order = []
      visited = {}.compare_by_identity
      stack = [[self, false]]
      until stack.empty?
        node, processed = stack.pop
        if processed
          order << node
        elsif !visited[node]
          visited[node] = true
          stack << [node, true]
          node.send(:parents).reverse_each { |parent, _| stack << [parent, false] }
        end
      end
      order
    end

    def constant(other)
      return other if other.is_a?(Grad)

      data = other.is_a?(Tensor) ? other : Tensor.scalar(other, dtype: value.dtype)
      Grad.new(data, requires_grad: false)
    end

    def derived(output, edges)
      edges = edges.select { |parent, _| parent.requires_grad? }
      Grad.new(output, requires_grad: !edges.empty?, parents: edges)
    end

    def unbroadcast(gradient, target)
      padding = gradient.ndim - target.ndim
      source_shape = gradient.shape
      axes = target.shape.each_index.filter_map do |axis|
        axis + padding if target.shape[axis] == 1 && source_shape[axis + padding] != 1
      end
      axes = (0...padding).to_a + axes
      return gradient if axes.empty?

      gradient.sum(axis: axes, keepdims: true, as: :tensor).reshape(target.shape)
    end

    def binary(other, operator)
      right = constant(other)
      left_value = value
      right_value = right.value
      output = left_value.public_send(operator, right_value)
      left_edge, right_edge = case operator
                              when :+ then [->(g) { g }, ->(g) { g }]
                              when :- then [->(g) { g }, ->(g) { g * -1 }]
                              when :* then [->(g) { g * right_value }, ->(g) { g * left_value }]
                              when :/ then [->(g) { g / right_value }, ->(g) { g * left_value * -1 / (right_value * right_value) }]
                              end
      derived(output, [[self, ->(g) { unbroadcast(left_edge.call(g), left_value) }],
                       [right, ->(g) { unbroadcast(right_edge.call(g), right_value) }]])
    end

    def reduce(operation, requested_axes, keepdims)
      output = value.public_send(operation, axis: requested_axes, keepdims: keepdims, as: :tensor)
      axes = requested_axes.nil? ? (0...value.ndim).to_a : Array(requested_axes).map { |axis| axis % value.ndim }
      dims = value.shape
      kept = dims.each_with_index.map { |length, axis| axes.include?(axis) ? 1 : length }
      count = axes.reduce(1) { |product, axis| product * dims[axis] }
      derived(output, [[self, lambda do |gradient|
        grad_kept = keepdims ? gradient : gradient.reshape(kept)
        ones = Tensor.ones(dims, dtype: value.dtype)
        operation == :mean && count.nonzero? ? ones * grad_kept / count : ones * grad_kept
      end]])
    end
  end
end
