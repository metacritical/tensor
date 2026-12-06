# Standalone safetensors checkpoint checks. Ruby 3.4.8 + freshly built extension.
require_relative "../lib/tensor/safetensors"
require "stringio"
require "tempfile"

module TensorSafetensorsTests
  module_function

  def check(condition, message)
    raise message unless condition
  end

  def rejects(error, message)
    begin
      yield
    rescue error
      return
    end
    raise "#{message}: expected #{error}"
  end

  def encode(header, payload = "".b)
    json = JSON.generate(header)
    [json.bytesize].pack("Q<") + json + payload
  end

  def test_empty_offset_is_sorted_before_nonempty_entry
    header = JSON.generate('first' => {'dtype' => 'I8', 'shape' => [1], 'data_offsets' => [0, 1]},
                           'empty' => {'dtype' => 'I8', 'shape' => [0], 'data_offsets' => [0, 0]})
    files = Tensor.load_weights(StringIO.new([header.bytesize].pack('Q<') + header.b + "\x07".b))
    raise 'Expected unrelated empty offset to be accepted' unless files.fetch('empty').shape == [0] && files.fetch('first').first == 7
  end

  def test_all_dtypes_scalar_empty_and_views_round_trip
    source = Tensor.array([[1.0, 2.5], [3.5, 4.0]], dtype: :float32)
    weights = {
      "float32-view" => source.permute(1, 0),
      "float64" => Tensor.array([-1.25, 2.5], dtype: :float64),
      "i8" => Tensor.array([-128, 127], dtype: :int8),
      "i16" => Tensor.array([-32768, 32767], dtype: :int16),
      "scalar" => Tensor.scalar(7.25, dtype: :float64),
      "empty" => Tensor.zeros([2, 0, 3], dtype: :int8)
    }
    io = StringIO.new("".b)
    Tensor.save_weights(weights, io, metadata: {"purpose" => "numeric weights"})
    io.rewind
    loaded = Tensor.load_weights(io)
    check(loaded.keys.sort == weights.keys.sort, "all names round trip")
    weights.each do |name, original|
      actual = loaded.fetch(name)
      check(actual.dtype == original.dtype && actual.shape == original.shape, "#{name} dtype and shape")
      check(actual.to_a == original.to_a, "#{name} logical content")
      check(!actual.view? && actual.contiguous?, "#{name} loads as dense owned storage")
    end
    source[0, 0] = 99
    check(loaded.fetch("float32-view").to_a == [[1.0, 3.5], [2.5, 4.0]], "checkpoint independent of source")
  end

  def test_payload_header_offsets_and_little_endian
    io = StringIO.new("".b)
    Tensor.save_weights({"x" => Tensor.array([1.0], dtype: :float32), "y" => Tensor.array([-2], dtype: :int16)}, io)
    bytes = io.string
    size = bytes.unpack1("Q<")
    header = JSON.parse(bytes.byteslice(8, size))
    check(header.fetch("x") == {"dtype" => "F32", "shape" => [1], "data_offsets" => [0, 4]}, "float32 descriptor")
    check(header.fetch("y") == {"dtype" => "I16", "shape" => [1], "data_offsets" => [4, 6]}, "int16 descriptor")
    check(bytes.byteslice(8 + size, 6) == [1.0].pack("e") + [-2].pack("s<"), "little-endian payload")
    Tempfile.create(["tensor-weights", ".safetensors"]) do |file|
      Tensor.save_weights({"x" => Tensor.scalar(3)}, file.path)
      check(Tensor.load_weights(file.path).fetch("x").item == 3.0, "path round trip")
    end
  end

  def test_malformed_headers_and_payloads_rejected
    descriptor = {"dtype" => "F32", "shape" => [1], "data_offsets" => [0, 4]}
    cases = [
      encode({"x" => descriptor}, "\x00".b),
      encode({"x" => descriptor}, "\x00".b * 5),
      encode({"x" => descriptor.merge("dtype" => "OBJECT")}, "\x00".b * 4),
      encode({"x" => descriptor.merge("shape" => [-1])}, "\x00".b * 4),
      encode({"x" => descriptor.merge("data_offsets" => [1, 5])}, "\x00".b * 5),
      encode({"x" => descriptor, "y" => descriptor}, "\x00".b * 4),
      encode({"__metadata__" => {"type" => 7}}),
      [Tensor::Safetensors::HEADER_LIMIT + 1].pack("Q<"),
      [13].pack("Q<") + "{}"
    ]
    cases.each_with_index do |bytes, index|
      rejects(ArgumentError, "malformed checkpoint #{index}") { Tensor.load_weights(StringIO.new(bytes)) }
    end
    duplicate = '{"x":{"dtype":"F32","dtype":"F64","shape":[1],"data_offsets":[0,4]}}'
    rejects(ArgumentError, "duplicate JSON object key") do
      Tensor.load_weights(StringIO.new([duplicate.bytesize].pack("Q<") + duplicate + "\0" * 4))
    end
  end

  def test_save_validation
    io = StringIO.new("".b)
    rejects(ArgumentError, "reserved metadata name") { Tensor.save_weights({"__metadata__" => Tensor.scalar(1)}, io) }
    rejects(ArgumentError, "metadata numeric value") { Tensor.save_weights({}, io, metadata: {"x" => 1}) }
    rejects(ArgumentError, "unsupported value") { Tensor.save_weights({"x" => Object.new}, io) }
    rejects(ArgumentError, "invalid weight name") { Tensor.save_weights({"" => Tensor.scalar(1)}, io) }
  end
end

methods = TensorSafetensorsTests.singleton_methods.grep(/^test_/).sort
methods.each do |method|
  TensorSafetensorsTests.public_send(method)
  puts "#{method}: OK"
end
puts "All #{methods.length} safetensors tests passed."
