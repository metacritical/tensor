# Opt-in safetensors weight checkpoints. This serializes numeric values only:
# it does not serialize Ruby objects, model graphs, methods, or executable code.
require_relative "../tensor"
require "json"

class Tensor
  module Safetensors
    HEADER_LIMIT = 1 * 1024 * 1024
    PAYLOAD_LIMIT = 512 * 1024 * 1024
    CHUNK_ELEMENTS = 4096
    TYPES = { "float32" => ["F32", 4, "e"], "float64" => ["F64", 8, "E"],
              "int8" => ["I8", 1, "c"], "int16" => ["I16", 2, "s<"] }.freeze
    FORMATS = TYPES.to_h { |name, (format, width, packing)| [format, [name, width, packing]] }.freeze
    MAX_DIMENSION = (1 << (0.size * 8 - 2)) - 1

    # Reject duplicate JSON keys, including duplicates nested in metadata and
    # tensor descriptors. The ordinary JSON parser silently accepts the last.
    class UniqueObject < Hash
      def []=(key, value)
        raise ArgumentError, "Duplicate safetensors JSON key" if key?(key)
        super
      end
    end

    module_function

    def fail_format(reason)
      raise ArgumentError, "Invalid safetensors checkpoint: #{reason}"
    end

    def write_exact(io, data)
      offset = 0
      while offset < data.bytesize
        written = io.write(data.byteslice(offset, data.bytesize - offset))
        raise IOError, "Invalid checkpoint write count" unless written.is_a?(Integer) && written.positive? && written <= data.bytesize - offset
        offset += written
      end
    end

    def read_exact(io, length)
      value = String.new(encoding: Encoding::BINARY)
      while value.bytesize < length
        part = io.read(length - value.bytesize)
        fail_format("truncated checkpoint") unless part.is_a?(String) && !part.empty?
        fail_format("reader returned too many bytes") if part.bytesize > length - value.bytesize
        value << part.b
      end
      value
    end

    def validate_shape(shape, width)
      fail_format("shape must be an array of at most 64 dimensions") unless shape.is_a?(Array) && shape.length <= 64
      count = 1
      shape.each do |dimension|
        fail_format("shape dimensions must be nonnegative integers") unless dimension.instance_of?(Integer) && dimension >= 0 && dimension <= MAX_DIMENSION
        if dimension.zero?
          count = 0
        elsif !count.zero?
          fail_format("tensor exceeds payload limit") if count > PAYLOAD_LIMIT / width / dimension
          count *= dimension
        end
      end
      bytes = count * width
      fail_format("tensor exceeds payload limit") if bytes > PAYLOAD_LIMIT
      [count, bytes]
    end

    def validate_metadata(metadata)
      fail_format("metadata must be a string-to-string hash") unless metadata.is_a?(Hash)
      metadata.each do |key, value|
        fail_format("metadata keys and values must be strings") unless key.instance_of?(String) && value.instance_of?(String)
        fail_format("metadata strings must be valid UTF-8") unless key.dup.force_encoding(Encoding::UTF_8).valid_encoding? && value.dup.force_encoding(Encoding::UTF_8).valid_encoding?
      end
      metadata
    end

    def indices(shape, count)
      coordinates = Array.new(shape.length, 0)
      count.times do
        yield coordinates
        (shape.length - 1).downto(0) do |axis|
          coordinates[axis] += 1
          break if coordinates[axis] < shape[axis]
          coordinates[axis] = 0
        end
      end
    end

    def each_chunk(tensor, shape)
      chunk = []
      indices(shape, tensor.size) do |coordinates|
        chunk << tensor[*coordinates]
        if chunk.length == CHUNK_ELEMENTS
          yield chunk
          chunk = []
        end
      end
      yield chunk unless chunk.empty?
    end

    def save(weights, path_or_io, metadata: {})
      fail_format("weights must be a hash") unless weights.is_a?(Hash)
      validate_metadata(metadata)
      header = {}
      header["__metadata__"] = metadata unless metadata.empty?
      payload = 0
      weights.each do |name, tensor|
        fail_format("weight names must be nonempty strings") unless name.instance_of?(String) && !name.empty? && name != "__metadata__"
        fail_format("weight names must be valid UTF-8") unless name.dup.force_encoding(Encoding::UTF_8).valid_encoding?
        fail_format("weight values must be Tensors") unless tensor.is_a?(Tensor)
        dtype = TYPES[tensor.dtype]
        fail_format("unsupported tensor dtype") unless dtype
        shape = tensor.shape
        count, bytes = validate_shape(shape, dtype[1])
        fail_format("tensor size does not match shape") unless tensor.size == count
        fail_format("checkpoint exceeds payload limit") if payload > PAYLOAD_LIMIT - bytes
        header[name] = { "dtype" => dtype[0], "shape" => shape, "data_offsets" => [payload, payload + bytes] }
        payload += bytes
      end
      json = JSON.generate(header).b
      fail_format("JSON header exceeds size limit") if json.bytesize > HEADER_LIMIT
      with_output(path_or_io) do |io|
        write_exact(io, [json.bytesize].pack("Q<"))
        write_exact(io, json)
        weights.each do |_, tensor|
          format = TYPES.fetch(tensor.dtype)[2]
          each_chunk(tensor, tensor.shape) { |chunk| write_exact(io, chunk.pack("#{format}*")) }
        end
      end
      nil
    end

    def load(path_or_io)
      with_input(path_or_io) do |io|
        header_length = read_exact(io, 8).unpack1("Q<")
        fail_format("JSON header exceeds size limit") if header_length > HEADER_LIMIT
        header_json = read_exact(io, header_length)
        fail_format("header is not valid UTF-8") unless header_json.dup.force_encoding(Encoding::UTF_8).valid_encoding?
        begin
          header = JSON.parse(header_json, object_class: UniqueObject, max_nesting: 80)
        rescue JSON::ParserError, JSON::NestingError => error
          fail_format("invalid JSON header (#{error.class})")
        end
        fail_format("header must be a JSON object") unless header.is_a?(Hash)
        validate_metadata(header.delete("__metadata__")) if header.key?("__metadata__")
        entries = header.map do |name, description|
          fail_format("weight names must be nonempty strings") unless name.instance_of?(String) && !name.empty?
          fail_format("tensor descriptor must have dtype, shape and data_offsets") unless description.is_a?(Hash) && description.keys.sort == %w[data_offsets dtype shape]
          format = FORMATS[description["dtype"]]
          fail_format("unsupported tensor dtype") unless format
          shape = description["shape"]
          _count, bytes = validate_shape(shape, format[1])
          offsets = description["data_offsets"]
          fail_format("data_offsets must be two nonnegative integers") unless offsets.is_a?(Array) && offsets.length == 2 && offsets.all? { |offset| offset.instance_of?(Integer) && offset >= 0 && offset <= PAYLOAD_LIMIT }
          fail_format("data_offsets disagree with tensor size") unless offsets[1] >= offsets[0] && offsets[1] - offsets[0] == bytes
          [name, format, shape, offsets]
        end
        entries.sort_by! { |_, _, _, offsets| offsets }
        cursor = 0
        entries.each do |_, _, _, offsets|
          fail_format("payload has overlapping or missing byte ranges") unless offsets[0] == cursor
          cursor = offsets[1]
        end
        fail_format("checkpoint exceeds payload limit") if cursor > PAYLOAD_LIMIT
        result = {}
        entries.each do |name, (dtype, width, packing), shape, offsets|
          tensor = Tensor.zeros(shape, dtype: dtype)
          fail_format("tensor size does not match shape") unless tensor.size * width == offsets[1] - offsets[0]
          coordinates = Array.new(shape.length, 0)
          remaining = tensor.size
          while remaining.positive?
            chunk_size = [remaining, CHUNK_ELEMENTS].min
            values = read_exact(io, chunk_size * width).unpack("#{packing}*")
            values.each do |value|
              tensor.send(:[]=, *coordinates, value)
              (shape.length - 1).downto(0) do |axis|
                coordinates[axis] += 1
                break if coordinates[axis] < shape[axis]
                coordinates[axis] = 0
              end
            end
            remaining -= chunk_size
          end
          result[name] = tensor
        end
        trailing = io.read(1)
        fail_format("trailing data after payload") unless trailing.nil? || trailing == ""
        result
      end
    end

    def with_output(path_or_io)
      if path_or_io.respond_to?(:to_path)
        File.open(path_or_io.to_path, "wb") { |io| yield io }
      elsif path_or_io.is_a?(String)
        File.open(path_or_io, "wb") { |io| yield io }
      elsif path_or_io.respond_to?(:write)
        yield path_or_io
      else
        raise TypeError, "Expected a file path or writable IO"
      end
    end

    def with_input(path_or_io)
      if path_or_io.respond_to?(:to_path)
        File.open(path_or_io.to_path, "rb") { |io| yield io }
      elsif path_or_io.is_a?(String)
        File.open(path_or_io, "rb") { |io| yield io }
      elsif path_or_io.respond_to?(:read)
        yield path_or_io
      else
        raise TypeError, "Expected a file path or readable IO"
      end
    end
  end

  class << self
    def save_weights(weights, path_or_io, metadata: {})
      Safetensors.save(weights, path_or_io, metadata: metadata)
    end

    def load_weights(path_or_io)
      Safetensors.load(path_or_io)
    end
  end
end
