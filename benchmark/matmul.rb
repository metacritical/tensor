require 'benchmark'
require_relative '../lib/tensor'

sizes = ARGV.empty? ? [64, 256, 512, 1024] : ARGV.map { |arg| Integer(arg, 10) }
iterations = Integer(ENV.fetch('TENSOR_BENCH_ITERATIONS', '7'), 10)
raise ArgumentError, 'Sizes and iterations must be positive' if iterations <= 0 || sizes.any? { |size| size <= 0 }
requested = ENV.fetch('TENSOR_BENCH_DEVICES', 'cpu,metal').split(',').map(&:to_sym)
devices = requested.select { |name| Tensor.device_available?(name) }
warn "Unavailable devices skipped: #{(requested - devices).join(', ')}" unless requested == devices
puts "Ruby #{RUBY_VERSION} #{RUBY_PLATFORM}; CPU #{Tensor.cpu_backend}; #{iterations} measured calls"
puts 'End-to-end synchronized matmul; allocated GPU buffers and copy-back included.'

sizes.each do |size|
  source = Tensor.build(size, size, dtype: :float32) { |row, col| ((row * 13 + col * 7) % 31 - 15) / 16.0 }
  reference = source.matmul(source, device: :cpu)
  devices.each do |device|
    result = source.matmul(source, device: device)
    delta = [[0, 0], [size / 2, size / 2], [size - 1, size - 1]].map do |row, col|
      (result[row, col] - reference[row, col]).abs
    end.max
    samples = Array.new(iterations) { Benchmark.realtime { source.matmul(source, device: device) } }.sort
    median = (samples[(iterations - 1) / 2] + samples[iterations / 2]) / 2 * 1_000
    printf "%4d × %-4d %-6s median %8.3f ms   sampled |error| %.3g\n", size, size, device, median, delta
  end
end
