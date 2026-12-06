# Opt-in, local random sampling for dense Tensor storage.
require_relative "../tensor"

class Tensor
  class << self
    # Uniform real samples from a finite, ascending Range. A supplied rng must
    # be a Random instance; seed creates a local Random without touching srand.
    def random(shape, rng: nil, seed: nil, dtype: :float32, range: 0.0...1.0)
      generator = tensor_random_generator(rng, seed)
      lower, width = tensor_random_range(range)
      tensor = zeros(shape, dtype: tensor_random_dtype(dtype))
      tensor_random_fill(tensor) { lower + width * generator.rand }
    end

    # Standard normal samples using Box-Muller pairs. No global RNG state is
    # changed when seed: is given. A new unseeded Random is local to this call.
    def randn(shape, rng: nil, seed: nil, dtype: :float32)
      generator = tensor_random_generator(rng, seed)
      tensor = zeros(shape, dtype: tensor_random_dtype(dtype))
      spare = nil
      tensor_random_fill(tensor) do
        if spare
          sample, spare = spare, nil
          sample
        else
          radius = Math.sqrt(-2.0 * Math.log(1.0 - generator.rand))
          angle = 2.0 * Math::PI * generator.rand
          spare = radius * Math.sin(angle)
          radius * Math.cos(angle)
        end
      end
    end

    private

    def tensor_random_generator(rng, seed)
      raise ArgumentError, "Provide rng: or seed:, not both" if !rng.nil? && !seed.nil?
      raise TypeError, "rng: must be a Random instance" if !rng.nil? && !rng.is_a?(Random)
      return rng unless rng.nil?
      return Random.new if seed.nil?

      raise TypeError, "seed: must be an Integer" unless seed.is_a?(Integer)
      Random.new(seed)
    end

    def tensor_random_dtype(dtype)
      name = dtype.to_s
      return name if name == "float32" || name == "float64"

      raise ArgumentError, "random sampling requires float32 or float64 dtype"
    end

    def tensor_random_range(bounds)
      unless bounds.is_a?(Range) && bounds.begin.is_a?(Numeric) &&
             bounds.end.is_a?(Numeric) && bounds.begin.real? && bounds.end.real?
        raise TypeError, "range: must be a finite real numeric Range"
      end
      lower = Float(bounds.begin)
      upper = Float(bounds.end)
      width = upper - lower
      unless lower.finite? && upper.finite? && width.finite? && width.positive?
        raise ArgumentError, "range: must have finite ascending bounds and width"
      end
      [lower, width]
    end

    # Reuse one coordinate array rather than creating nested intermediate Ruby
    # arrays. Native []= performs the destination float32/float64 conversion.
    def tensor_random_fill(tensor)
      count = tensor.size
      shape = tensor.shape
      coordinates = Array.new(shape.length, 0)
      count.times do
        tensor.send(:[]=, *coordinates, yield)
        (shape.length - 1).downto(0) do |axis|
          coordinates[axis] += 1
          break if coordinates[axis] < shape[axis]
          coordinates[axis] = 0
        end
      end
      tensor
    end
  end
end
