# Standalone standard-library interop checks; run after rebuilding tensor_ext.
# These assertions test API semantics, not native BLAS/ANE acceleration.
require "rbconfig"
require "open3"
$LOAD_PATH.unshift(File.expand_path("../lib", __dir__))
require_relative "../lib/tensor"
require "tensor/conversions"

# Refinements are lexical; `using` belongs in a module body, not inside tests.
module TensorMatrixInteropRefined
  using Tensor::Conversions

  def self.convert(matrix, vector)
    [matrix.to_tensor, vector.to_tensor(dtype: :float32)]
  end
end

module TensorMatrixInterop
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

  def test_opt_in_standard_library_names_and_arithmetic
    # The explicit adapter must preserve every standard-library class identity.
    require "tensor/matrix"
    assert_equal ::Matrix, Tensor::Matrix, "Tensor::Matrix stdlib identity"
    assert_equal ::Vector, Tensor::Vector, "Tensor::Vector stdlib identity"
    left = ::Matrix[[1, 2], [3, 4]]
    right = ::Matrix[[2, 0], [0, 2]]
    assert_equal [[3, 2], [3, 6]], (left + right).to_a, "Matrix addition"
    assert_equal [[2, 4], [6, 8]], (left * right).to_a, "Matrix multiplication"
    singular = ::Matrix[[1, 2], [2, 4]]
    assert_equal 1, singular.rank, "Matrix rank retains linear algebra meaning"
    assert_equal 2, Tensor.from_matrix(singular, dtype: "float64").rank,
                 "Tensor rank means dimension count, not algebraic rank"
    assert_equal [2, 2], Tensor.from_matrix(left, dtype: "float64").shape,
                 "Tensor shape independent of Matrix rank meaning"
    assert_equal [1, 3], left.column(0).to_a, "Matrix column returns stdlib Vector"
  end

  def test_matrix_and_vector_round_trip_are_independent
    require "tensor/matrix"
    source = ::Matrix[[1.0, 2.0], [3.0, 4.0]]
    tensor = Tensor.from_matrix(source, dtype: "float64")
    assert_equal [2, 2], tensor.shape, "matrix conversion shape"
    assert_equal "float64", tensor.dtype, "matrix conversion dtype"
    assert_equal source.to_a, tensor.to_a, "matrix conversion values"
    assert_equal ::Matrix, tensor.to_matrix.class, "matrix conversion output type"
    output = tensor.to_matrix
    assert_equal source.to_a, output.to_a, "matrix round-trip values"
    tensor[0, 0] = 9.0
    assert_equal 1.0, source[0, 0], "source matrix is independent of tensor"
    assert_equal 1.0, output[0, 0], "output matrix is independent of tensor"
    assert_equal 9.0, tensor.to_matrix[0, 0], "new conversion reflects current tensor"

    vector = ::Vector[2.0, -3.0, 5.0]
    vector_tensor = Tensor.from_vector(vector, dtype: "float32")
    assert_equal [3], vector_tensor.shape, "vector conversion rank-one shape"
    assert_equal "float32", vector_tensor.dtype, "vector conversion dtype"
    assert_equal [2.0, -3.0, 5.0], vector_tensor.to_a, "vector conversion values"
    vector_output = vector_tensor.to_vector
    assert_equal ::Vector, vector_output.class, "vector conversion output type"
    assert_equal vector.to_a, vector_output.to_a, "vector round-trip values"
    vector_tensor[0] = 8.0
    assert_equal 2.0, vector[0], "source vector independent of tensor"
    assert_equal 2.0, vector_output[0], "output vector independent of tensor"
  end

  def test_stdlib_vector_exact_numeric_semantics
    require "tensor/matrix"
    rational = Rational(1, 3)
    complex = Complex(2, 3)
    std_vector = ::Vector[rational, complex]
    assert_equal rational, std_vector[0], "Vector keeps Rational exact"
    assert_equal Rational, std_vector[0].class, "Vector Rational type"
    assert_equal complex, std_vector[1], "Vector keeps Complex exact"
    assert_equal Complex, std_vector[1].class, "Vector Complex type"
    assert_equal ::Vector, (std_vector + ::Vector[0, 0]).class,
                 "Vector arithmetic remains stdlib"
    converted = Tensor.from_vector(::Vector[rational], dtype: "float64")
    assert_equal Float, converted[0].class, "explicit dtype converts Rational to Float"
    assert((converted[0] - rational.to_f).abs < 1e-15,
           "explicit Rational conversion value")
    from_matrix = Tensor.from_matrix(::Matrix[[rational]], dtype: "float64")
    assert_equal Float, from_matrix[0, 0].class, "explicit Matrix Rational conversion type"
    assert((from_matrix[0, 0] - rational.to_f).abs < 1e-15,
           "explicit Matrix Rational conversion value")
    assert_equal rational, std_vector[0], "Tensor conversion does not change stdlib Vector"
  end

  def test_conversion_rejects_unsupported_inputs
    require "tensor/matrix"
    matrix = ::Matrix[[1, 2]]
    vector = ::Vector[1, 2]
    assert_raises(ArgumentError, "matrix dtype required") { Tensor.from_matrix(matrix) }
    assert_raises(ArgumentError, "vector dtype required") { Tensor.from_vector(vector) }
    assert_raises(TypeError, "matrix type required") { Tensor.from_matrix([[1, 2]], dtype: "float64") }
    assert_raises(TypeError, "vector type required") { Tensor.from_vector([1, 2], dtype: "float64") }
    assert_raises(TypeError, "Complex matrix refused") do
      Tensor.from_matrix(::Matrix[[Complex(1, 2)]], dtype: "float64")
    end
    assert_raises(TypeError, "Complex vector refused") do
      Tensor.from_vector(::Vector[Complex(1, 2)], dtype: "float64")
    end
    assert_raises(ArgumentError, "rank-one tensor cannot become Matrix") do
      Tensor.from_vector(vector, dtype: "float64").to_matrix
    end
    assert_raises(ArgumentError, "rank-two tensor cannot become Vector") do
      Tensor.from_matrix(matrix, dtype: "float64").to_vector
    end
    assert_raises(ArgumentError, "rank-three tensor cannot become Matrix") do
      Tensor.from_array([[[1.0]]], "float64").to_matrix
    end
  end

  def test_empty_matrix_and_vector_keep_their_shape
    require "tensor/matrix"
    [[0, 0], [0, 3], [2, 0]].each do |rows, columns|
      source = ::Matrix.empty(rows, columns)
      native = Tensor.from_matrix(source, dtype: "float64")
      assert_equal [rows, columns], native.shape, "empty Matrix shape"
      assert_equal source, native.to_matrix, "empty Matrix round-trip"
    end
    vector = Tensor.from_vector(::Vector[], dtype: "float32")
    assert_equal [0], vector.shape, "empty Vector shape"
    assert_equal ::Vector[], vector.to_vector, "empty Vector round-trip"
  end

  def test_refined_conversions_match_explicit_boundary
    # Refinement is lexically activated in TensorMatrixInteropRefined above,
    # leaving Matrix/Vector globally unchanged and exact arithmetic intact.
    matrix = ::Matrix[[Rational(1, 3), 0], [0, 2]]
    vector = ::Vector[Rational(1, 3), 2]
    via_refinement, vector_tensor = TensorMatrixInteropRefined.convert(matrix, vector)
    assert_equal "float64", via_refinement.dtype, "Matrix refined default dtype"
    assert_equal "float32", vector_tensor.dtype, "Vector refined explicit dtype"
    assert_equal Tensor.convert(matrix).to_a, via_refinement.to_a,
                 "Matrix refined and direct convert agree"
    assert_equal Tensor.from_vector(vector, dtype: :float32).to_a, vector_tensor.to_a,
                 "Vector refined and explicit conversion agree"
    assert_equal Rational(2, 3), matrix.determinant, "source Matrix remains exact"
    assert_equal Rational(1, 3), vector[0], "source Vector remains exact"
    via_refinement[0, 0] = 9.0
    vector_tensor[0] = 9.0
    assert_equal Rational(1, 3), matrix[0, 0], "refined Matrix conversion copies"
    assert_equal Rational(1, 3), vector[0], "refined Vector conversion copies"
    assert_equal "float64", Tensor.convert(vector).dtype, "Vector direct convert default dtype"
    assert_raises(TypeError, "Matrix refined conversion rejects Complex") do
      Tensor.convert(::Matrix[[Complex(1, 2)]])
    end
    assert_raises(TypeError, "Vector refined conversion rejects Complex") do
      Tensor.convert(::Vector[Complex(1, 2)])
    end
  end

  def test_empty_refined_matrix_vector_and_scalar_rank_errors
    require "tensor/conversions"
    [[0, 0], [0, 4], [2, 0]].each do |rows, columns|
      source = ::Matrix.empty(rows, columns)
      converted = Tensor.convert(source)
      assert_equal "float64", converted.dtype, "empty Matrix default conversion dtype"
      assert_equal [rows, columns], converted.shape, "empty Matrix direct conversion shape"
      assert_equal source, converted.to_matrix, "empty Matrix direct conversion round-trip"
    end
    assert_equal [0], Tensor.convert(::Vector[]).shape, "empty Vector direct conversion shape"
    assert_equal ::Vector[], Tensor.convert(::Vector[]).to_vector, "empty Vector direct round-trip"
    assert_raises(ArgumentError, "scalar cannot convert to Matrix") { Tensor.scalar(3).to_matrix }
    assert_raises(ArgumentError, "scalar cannot convert to Vector") { Tensor.scalar(3).to_vector }
    assert_raises(ArgumentError, "rank-three tensor cannot convert to Vector") do
      Tensor.zeros([1, 1, 1]).to_vector
    end
  end

  def test_stdlib_precision_and_tensor_copy_boundaries
    require "tensor/matrix"
    exact = ::Matrix[[Rational(1, 10), 2**80]]
    assert_equal Rational(1, 10), exact[0, 0], "exact rational before conversion"
    assert_equal 2**80, exact[0, 1], "large Integer before conversion"
    native = Tensor.from_matrix(exact, dtype: :float32)
    assert_equal "float32", native.dtype, "explicit float32 conversion"
    assert_equal Float, native[0, 0].class, "Rational now floating"
    assert(native[0, 0] != exact[0, 0].to_f, "float32 rounds inexact Rational")
    assert_equal Rational(1, 10), exact[0, 0], "source Rational remains exact"
    assert_equal 2**80, exact[0, 1], "source large Integer remains exact"
    output = native.to_matrix
    assert_equal Float, output[0, 0].class, "back-conversion does not recover Rational"
    assert_equal Rational(1, 10), exact[0, 0], "source still exact after round-trip"
    native[0, 0] = 0
    assert(output[0, 0] != native[0, 0], "back-converted Matrix independent of Tensor")
  end

  def test_require_orders_in_clean_processes
    # Propagate this process's load path so subprocesses use the same freshly built
    # tensor_ext directory, rather than falling back to a stale in-tree bundle.
    require "matrix"
    extension_paths = [File.expand_path("../lib", __dir__), *$LOAD_PATH]
    script = <<~'RUBY'
      require ARGV.fetch(0)
      raise "Tensor changed stdlib Matrix" if defined?(::Matrix) && defined?(Tensor) && ::Matrix.equal?(Tensor)
      require ARGV.fetch(1)
      require "matrix"
      require "tensor/matrix"
      raise "Tensor::Matrix identity" unless Tensor::Matrix.equal?(::Matrix)
      raise "Tensor::Vector identity" unless Tensor::Vector.equal?(::Vector)
      raise "Tensor replaced stdlib Matrix" if ::Matrix.equal?(Tensor)
      raise "stdlib Matrix arithmetic" unless (::Matrix[[1, 2]] + ::Matrix[[2, 3]]).to_a == [[3, 5]]
      raise "stdlib Vector arithmetic" unless (::Vector[1, 2] + ::Vector[3, 4]).to_a == [4, 6]
    RUBY
    [["tensor", "tensor/matrix"], ["matrix", "tensor"]].each do |first, second|
      stdout, stderr, status = Open3.capture3(RbConfig.ruby, "-I", extension_paths.join(File::PATH_SEPARATOR),
                                              "-e", script, first, second)
      assert(status.success?, "require order #{first}, #{second} failed: #{stdout} #{stderr}")
    end
    # Requiring Tensor alone must not install a global Matrix alias, independently
    # of the outer process (which may already have loaded the standard library).
    stdout, stderr, status = Open3.capture3(RbConfig.ruby, "-I", extension_paths.join(File::PATH_SEPARATOR),
                                            "-e", 'require "tensor"; abort "global Matrix alias" if defined?(::Matrix)')
    assert(status.success?, "require tensor alone polluted globals: #{stdout} #{stderr}")
  end
end

methods = TensorMatrixInterop.singleton_methods.grep(/^test_/).sort
failures = []
methods.each do |name|
  begin
    TensorMatrixInterop.public_send(name)
    puts "#{name}: OK"
  rescue StandardError => error
    failures << name
    warn "#{name}: FAILED (#{error.class}: #{error.message})"
  end
end
abort "#{failures.size} of #{methods.size} matrix interop tests failed" unless failures.empty?
puts "All #{methods.size} matrix interop tests passed."
