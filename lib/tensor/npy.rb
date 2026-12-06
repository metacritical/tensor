# Numeric NumPy .npy interoperability. Opt in with `require "tensor/npy"`.
# No pickle/object loading, eval, or code execution from file headers.
require_relative "../tensor"

class Tensor
  module NPY
    MAGIC = "\x93NUMPY".b.freeze
    MAX_HEADER = 65_536
    # Ruby arrays/boxed numbers and the intermediate native copy use substantially
    # more memory than the on-disk payload. Keep the in-memory work bounded.
    MAX_PAYLOAD = 16 * 1024 * 1024
    MAX_RANK = 32
    DESCRIPTORS = {
      "float32" => ["<f4", 4, "e", "g"],
      "float64" => ["<f8", 8, "E", "G"],
      "int8" => ["|i1", 1, "c", "c"],
      "int16" => ["<i2", 2, "s<", "s>"]
    }.freeze
    module_function

    def with_io(path_or_io, mode)
      if path_or_io.respond_to?(:to_path) || path_or_io.is_a?(String)
        File.open(path_or_io, mode) { |file| yield file }
      elsif path_or_io.respond_to?(mode == "rb" ? :read : :write)
        yield path_or_io
      else
        raise TypeError, "expected a path or binary IO"
      end
    end

    def write_exact(io, bytes)
      position = 0
      while position < bytes.bytesize
        written = io.write(bytes.byteslice(position, bytes.bytesize - position))
        raise IOError, "short NPY write" unless written.is_a?(Integer) && written.positive? && written <= bytes.bytesize - position
        position += written
      end
    end

    def read_exact(io, length)
      bytes = String.new(encoding: Encoding::BINARY)
      while bytes.bytesize < length
        part = io.read(length - bytes.bytesize)
        raise ArgumentError, "truncated NPY file" if part.nil? || part.empty?
        raise ArgumentError, "NPY IO returned excess data" if part.bytesize > length - bytes.bytesize
        bytes << part.b
      end
      bytes
    end

    # Strict tiny subset of Python literal syntax used by the NPY header. Header
    # dictionary entries may appear in any order, but no unknown entries exist.
    def parse_header(header)
      text = header.dup.force_encoding(Encoding::UTF_8)
      raise ArgumentError, "invalid NPY header encoding" unless text.valid_encoding?
      source = text.strip
      raise ArgumentError, "invalid NPY header" unless source.start_with?("{") && source.end_with?("}")
      source = source[1...-1].strip
      fields = {}
      until source.empty?
        matched = /\A\s*(['"])(descr|fortran_order|shape)\1\s*:\s*/.match(source)
        raise ArgumentError, "invalid NPY header field" unless matched
        key = matched[2]
        raise ArgumentError, "duplicate NPY header field" if fields.key?(key)
        source = source[matched[0].length..]
        value_match = case key
                      when "descr" then /\A(['"])([<>=|][fi][1248])\1/.match(source)
                      when "fortran_order" then /\A(True|False)/.match(source)
                      when "shape" then /\A\(\s*(?:[0-9]+\s*,\s*)*(?:[0-9]+\s*)?\)/.match(source)
                      end
        raise ArgumentError, "invalid NPY #{key}" unless value_match
        fields[key] = key == "descr" ? value_match[2] : value_match[0]
        source = source[value_match[0].length..].lstrip
        break if source.empty?
        raise ArgumentError, "invalid NPY header separator" unless source.start_with?(",")
        source = source[1..].lstrip
        break if source.empty? # Python permits one trailing dictionary comma.
      end
      raise ArgumentError, "incomplete NPY header" unless fields.keys.sort == %w[descr fortran_order shape]
      raise ArgumentError, "Fortran-order NPY arrays are not supported" if fields["fortran_order"] == "True"
      shape_body = fields["shape"][1...-1].strip
      tokens = shape_body.empty? ? [] : shape_body.split(",", -1).map(&:strip)
      tokens.pop if tokens.last == ""
      raise ArgumentError, "invalid NPY shape tuple" if tokens.any? { |digits| digits.empty? || !/\A[0-9]+\z/.match?(digits) }
      raise ArgumentError, "invalid NPY one-axis tuple" if tokens.length == 1 && !shape_body.end_with?(",")
      dimensions = tokens.map do |digits|
        raise ArgumentError, "NPY dimension too large" if digits.length > 20
        digits.to_i
      end
      raise ArgumentError, "NPY rank too large" if dimensions.length > MAX_RANK
      [fields["descr"], dimensions]
    end

    def descriptor_format(descriptor)
      byte_order, kind, width_text = descriptor.chars
      width = width_text.to_i
      dtype = case [kind, width]
              when ["f", 4] then "float32"
              when ["f", 8] then "float64"
              when ["i", 1] then "int8"
              when ["i", 2] then "int16"
              else raise ArgumentError, "unsupported NPY numeric dtype"
              end
      raise ArgumentError, "invalid byte order for multi-byte dtype" if byte_order == "|" && width != 1
      # '=' is NumPy's native byte order; numerical data is explicit otherwise.
      byte_order = ([1].pack("S").getbyte(0) == 1 ? "<" : ">") if byte_order == "="
      _native_descriptor, _size, little, big = DESCRIPTORS.fetch(dtype)
      [dtype, width, (byte_order == ">" ? big : little)]
    end

    def checked_count(dimensions, width)
      count = 1
      dimensions.each do |dimension|
        raise ArgumentError, "NPY shape exceeds byte limit" if dimension > MAX_PAYLOAD
        count = dimension.zero? ? 0 : count * dimension
        raise ArgumentError, "NPY payload exceeds byte limit" if count > MAX_PAYLOAD / width
      end
      raise ArgumentError, "NPY payload exceeds byte limit" if count > MAX_PAYLOAD / width
      count
    end

    def load(path_or_io)
      with_io(path_or_io, "rb") do |io|
        raise ArgumentError, "invalid NPY magic" unless read_exact(io, 6) == MAGIC
        major, minor = read_exact(io, 2).unpack("C2")
        raise ArgumentError, "unsupported NPY version" unless (1..3).cover?(major) && minor == 0
        header_length = read_exact(io, major == 1 ? 2 : 4).unpack1(major == 1 ? "v" : "V")
        raise ArgumentError, "NPY header exceeds limit" if header_length > MAX_HEADER
        descriptor, dimensions = parse_header(read_exact(io, header_length))
        dtype, width, format = descriptor_format(descriptor)
        count = checked_count(dimensions, width)
        bytes = read_exact(io, count * width)
        trailing = io.read(1)
        raise ArgumentError, "NPY file has trailing data" unless trailing.nil? || trailing.empty?
        flat = bytes.unpack("#{format}#{count}")
        Tensor.from_array(flat, dtype).reshape(dimensions)
      end
    end

    def save(tensor, path_or_io)
      descriptor, width, format = DESCRIPTORS.fetch(tensor.dtype) do
        raise ArgumentError, "unsupported NPY numeric dtype"
      end
      dimensions = tensor.shape
      raise ArgumentError, "NPY rank too large" if dimensions.length > MAX_RANK
      count = checked_count(dimensions, width)
      shape_tuple = dimensions.empty? ? "()" : "(#{dimensions.join(', ')}#{dimensions.length == 1 ? ',' : ''})"
      literal = "{'descr': '#{descriptor}', 'fortran_order': False, 'shape': #{shape_tuple}, }"
      prelude = MAGIC.bytesize + 2 + 2
      padding = (64 - (prelude + literal.bytesize + 1) % 64) % 64
      header = "#{literal}#{' ' * padding}\n".b
      raise ArgumentError, "NPY header exceeds v1 limit" if header.bytesize > 65_535
      payload = String.new(capacity: count * width, encoding: Encoding::BINARY)
      tensor.each { |number| payload << [number].pack(format) }
      raise ArgumentError, "tensor element count changed" unless payload.bytesize == count * width
      with_io(path_or_io, "wb") do |io|
        write_exact(io, MAGIC)
        write_exact(io, [1, 0].pack("C2"))
        write_exact(io, [header.bytesize].pack("v"))
        write_exact(io, header)
        write_exact(io, payload)
      end
      tensor
    end
  end

  def self.load_npy(path_or_io)
    NPY.load(path_or_io)
  end

  def save_npy(path_or_io)
    NPY.save(self, path_or_io)
  end
end
