# Standalone numerical NPY interoperability checks; no external test dependencies.
require "stringio"
require "tmpdir"
require_relative "../lib/tensor/npy"

module TensorNPYTests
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

  def fixture(descriptor, dims, payload, version = 1, fortran = false)
    shape = dims.empty? ? "()" : "(#{dims.join(', ')}#{dims.length == 1 ? ',' : ''})"
    header = "{'descr': '#{descriptor}', 'fortran_order': #{fortran ? 'True' : 'False'}, 'shape': #{shape}, }"
    prefix = version == 1 ? 10 : 12
    header << " " * ((16 - (prefix + header.bytesize + 1) % 16) % 16) << "\n"
    "\x93NUMPY".b + [version, 0].pack("C2") + [header.bytesize].pack(version == 1 ? "v" : "V") + header.b + payload.b
  end

  def test_all_dtype_io_roundtrip_scalar_and_empty
    {"float32" => [1.5, -2.25], "float64" => [1.5, -2.25],
     "int8" => [-127, 126], "int16" => [-30_000, 30_000]}.each do |dtype, numbers|
      source = Tensor.from_array([numbers], dtype)
      stream = StringIO.new("".b)
      assert_equal source, source.save_npy(stream), "#{dtype} save returns receiver"
      result = Tensor.load_npy(StringIO.new(stream.string))
      assert_equal [1, 2], result.shape, "#{dtype} loaded shape"
      assert_equal dtype, result.dtype, "#{dtype} loaded dtype"
      assert_equal source.to_a, result.to_a, "#{dtype} loaded values"
      source[0, 0] = numbers.last
      assert_equal numbers.first, result[0, 0], "#{dtype} loaded storage independent"
      scalar = Tensor.scalar(numbers.first, dtype: dtype)
      scalar_stream = StringIO.new("".b)
      scalar.save_npy(scalar_stream)
      loaded_scalar = Tensor.load_npy(StringIO.new(scalar_stream.string))
      assert_equal [], loaded_scalar.shape, "#{dtype} scalar shape"
      assert_equal numbers.first, loaded_scalar.item, "#{dtype} scalar value"
      empty = Tensor.zeros(shape: [2, 0, 3], dtype: dtype)
      empty_stream = StringIO.new("".b)
      empty.save_npy(empty_stream)
      loaded_empty = Tensor.load_npy(StringIO.new(empty_stream.string))
      assert_equal [2, 0, 3], loaded_empty.shape, "#{dtype} empty shape"
      assert_equal [[], []], loaded_empty.to_a, "#{dtype} empty values"
    end
  end

  def test_endian_versions_and_logical_view_order
    {"<f4" => [[1.25, -2.5].pack("e2"), "float32"],
     ">f4" => [[1.25, -2.5].pack("g2"), "float32"],
     "<f8" => [[1.25, -2.5].pack("E2"), "float64"],
     ">f8" => [[1.25, -2.5].pack("G2"), "float64"],
     "<i2" => [[-123, 456].pack("s<2"), "int16"],
     ">i2" => [[-123, 456].pack("s>2"), "int16"],
     "|i1" => [[-8, 7].pack("c2"), "int8"]}.each do |descriptor, (bytes, dtype)|
      [1, 2, 3].each do |version|
        result = Tensor.load_npy(StringIO.new(fixture(descriptor, [2], bytes, version)))
        assert_equal dtype, result.dtype, "#{descriptor} version #{version} dtype"
        expected = dtype.start_with?("float") ? [1.25, -2.5] : descriptor == "|i1" ? [-8, 7] : [-123, 456]
        assert_equal expected, result.to_a, "#{descriptor} version #{version} values"
      end
    end
    view = Tensor.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype: "float64").permute(1, 0)
    stream = StringIO.new("".b)
    view.save_npy(stream)
    result = Tensor.load_npy(StringIO.new(stream.string))
    assert_equal [3, 2], result.shape, "strided view shape"
    assert_equal [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]], result.to_a,
                 "strided view serialized in logical C order"
    assert_equal false, result.view?, "load owns dense independent storage"
    header_length = stream.string.byteslice(8, 2).unpack1("v")
    assert_equal 0, (10 + header_length) % 64, "saved NPY header aligns to 64 bytes"
  end

  def test_bit_patterns_nan_infinity_and_signed_zero
    ["float32", "float64"].each do |dtype|
      original = Tensor.from_array([Float::NAN, Float::INFINITY, -Float::INFINITY, -0.0], dtype)
      stream = StringIO.new("".b)
      original.save_npy(stream)
      restored = Tensor.load_npy(StringIO.new(stream.string)).to_a
      assert(restored[0].nan?, "#{dtype} NaN survives")
      assert_equal Float::INFINITY, restored[1], "#{dtype} positive infinity"
      assert_equal(-Float::INFINITY, restored[2], "#{dtype} negative infinity")
      assert_equal(-Float::INFINITY, 1.0 / restored[3], "#{dtype} negative zero sign")
    end
  end

  def test_short_writes_and_bounded_headers
    partial_writer = Class.new do
      attr_reader :bytes
      def initialize
        @bytes = "".b
      end
      def write(chunk)
        length = [chunk.bytesize, 3].min
        @bytes << chunk.byteslice(0, length)
        length
      end
    end.new
    Tensor.from_array([1.0, 2.0], "float32").save_npy(partial_writer)
    assert_equal [1.0, 2.0], Tensor.load_npy(StringIO.new(partial_writer.bytes)).to_a,
                 "partial IO writes are retried"
    oversized = "\x93NUMPY".b + [2, 0].pack("C2") + [Tensor::NPY::MAX_HEADER + 1].pack("V")
    assert_raises(ArgumentError, "header length checked before reading") do
      Tensor.load_npy(StringIO.new(oversized))
    end
    assert_raises(ArgumentError, "payload shape checked before reading") do
      Tensor.load_npy(StringIO.new(fixture("<f8", [Tensor::NPY::MAX_PAYLOAD], "".b)))
    end
  end

  def test_path_support_and_ordinary_invalid_files
    Dir.mktmpdir("tensor-npy") do |directory|
      path = File.join(directory, "tensor.npy")
      Tensor.from_array([[1.0, 2.0]], "float64").save_npy(path)
      assert_equal [[1.0, 2.0]], Tensor.load_npy(path).to_a, "path roundtrip"
    end
    assert_raises(ArgumentError, "bad magic") { Tensor.load_npy(StringIO.new("not an NPY")) }
    assert_raises(ArgumentError, "truncated payload") do
      Tensor.load_npy(StringIO.new(fixture("<i2", [2], [1].pack("s<"))))
    end
    assert_raises(ArgumentError, "unsupported object dtype") do
      Tensor.load_npy(StringIO.new(fixture("|O8", [1], "\0" * 8)))
    end
    assert_raises(ArgumentError, "Fortran order unsupported") do
      Tensor.load_npy(StringIO.new(fixture("<f8", [1], [1.0].pack("E"), 1, true)))
    end
    assert_raises(ArgumentError, "trailing payload rejected") do
      Tensor.load_npy(StringIO.new(fixture("|i1", [1], "\x01\x02".b)))
    end
  end
end

methods = TensorNPYTests.singleton_methods.grep(/^test_/).sort
failures = []
methods.each do |name|
  begin
    TensorNPYTests.public_send(name)
    puts "#{name}: OK"
  rescue StandardError => error
    failures << name
    warn "#{name}: FAILED (#{error.class}: #{error.message})"
  end
end
abort "#{failures.size} of #{methods.size} NPY tests failed" unless failures.empty?
puts "All #{methods.size} NPY tests passed."
