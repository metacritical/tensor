# Lexically scoped stdlib Matrix acceleration contract; run after building adapter.
require_relative "../lib/tensor/matrix_acceleration"


module TensorMatrixAccelerationTests
  module_function

  def assert(condition, context)
    raise context unless condition
  end

  def assert_equal(expected, actual, context)
    assert(expected == actual, "#{context}: expected #{expected.inspect}, got #{actual.inspect}")
  end

  def assert_close(expected, actual, tolerance, context)
    assert((expected - actual).abs <= tolerance,
           "#{context}: expected #{expected.inspect}, got #{actual.inspect}")
  end

  def assert_matrix_close(expected, actual, context)
    assert_equal ::Matrix, actual.class, "#{context} result is stdlib Matrix"
    assert_equal expected.row_count, actual.row_count, "#{context} row count"
    assert_equal expected.column_count, actual.column_count, "#{context} column count"
    expected.to_a.flatten.zip(actual.to_a.flatten).each_with_index do |(target, value), index|
      assert_close target, value, 1e-10, "#{context} element #{index}"
    end
  end

  def assert_raises(error_class, context)
    begin
      yield
    rescue error_class
      return
    end
    raise "#{context}: expected #{error_class}"
  end

  def native_matmul_calls
    calls = []
    trace = TracePoint.new(:c_call) do |event|
      calls << event.method_id if [:matmul, :multiply].include?(event.method_id) &&
                                  event.defined_class == Tensor
    end
    trace.enable { yield }
    calls.length
  end

  # The `using` directive is lexical; this module's methods opt in, while the
  # surrounding test runner and caller code must retain stdlib behavior.
  module Refined
    using Tensor::MatrixAcceleration
    module_function

    def multiply(left, right)
      left * right
    end

    def multiply_in_device_scope(left, right, device)
      Tensor.with_device(device) { left * right }
    end
  end

  def test_refinement_is_lexical_and_preserves_standard_class_identity
    assert_equal ::Matrix, Tensor::Matrix, "adapter preserves stdlib Matrix alias"
    assert_equal ::Vector, Tensor::Vector, "adapter preserves stdlib Vector alias"
    left = ::Matrix[[1.0, 2.0], [3.0, 4.0]]
    right = ::Matrix[[2.0, 0.0], [0.0, 3.0]]
    global_calls = native_matmul_calls { left * right }
    assert_equal 0, global_calls, "non-refined call never reaches native matmul"
    global_result = left * right
    assert_equal [[2.0, 6.0], [6.0, 12.0]], global_result.to_a,
                 "global stdlib multiplication preserved"
    assert_equal ::Matrix, global_result.class, "global stdlib Matrix type"
    assert_equal 2, left.rank, "stdlib algebraic rank remains unaffected"
    refined_result = Refined.multiply(left, right)
    assert_matrix_close global_result, refined_result, "lexical refined result"
  end

  def test_eligible_float64_matrices_use_native_cpu_matmul
    left = ::Matrix[[1.25, -2.5, 3.0], [4.5, 0.25, -1.5]]
    right = ::Matrix[[2.0, 3.0], [4.0, -1.0], [6.0, 0.5]]
    expected = left * right
    result = nil
    calls = native_matmul_calls { result = Refined.multiply(left, right) }
    assert_equal 1, calls, "eligible exact finite Float matrices call native matmul once"
    assert_matrix_close expected, result, "rectangular native Float multiplication"
    assert_equal [[1.25, -2.5, 3.0], [4.5, 0.25, -1.5]], left.to_a,
                 "accelerated multiplication does not modify left input"
    assert_equal [[2.0, 3.0], [4.0, -1.0], [6.0, 0.5]], right.to_a,
                 "accelerated multiplication does not modify right input"
    assert_equal 0, native_matmul_calls { left * right },
                 "eligible operands outside refinement remain stdlib-only"
  end

  def test_ineligible_operands_fall_back_without_native_conversion
    integer = ::Matrix[[1, 2], [3, 4]]
    integer_result = nil
    assert_equal 0, native_matmul_calls { integer_result = Refined.multiply(integer, integer) },
                 "exact Integer operands use stdlib"
    assert_equal [[7, 10], [15, 22]], integer_result.to_a, "integer result remains exact"
    assert_equal Integer, integer_result[0, 0].class, "integer result retains type"

    rational = ::Matrix[[Rational(1, 3), Rational(2, 3)]]
    rational_result = nil
    rational_calls = native_matmul_calls do
      rational_result = Refined.multiply(rational, ::Matrix[[3], [3]])
    end
    assert_equal 0, rational_calls, "rational operands use stdlib"
    assert_equal 3, rational_result[0, 0], "rational result exact"

    mixed = ::Matrix[[1.0, 2]]
    mixed_result = nil
    assert_equal 0, native_matmul_calls { mixed_result = Refined.multiply(mixed, ::Matrix[[2.0], [3.0]]) },
                 "mixed Float/Integer matrix uses stdlib"
    assert_equal 8.0, mixed_result[0, 0], "mixed numeric fallback"

    complex = ::Matrix[[Complex(1, 2)]]
    complex_result = nil
    assert_equal 0, native_matmul_calls { complex_result = Refined.multiply(complex, ::Matrix[[2.0]]) },
                 "Complex matrix uses stdlib"
    assert_equal Complex(2, 4), complex_result[0, 0], "Complex fallback preserves value"
    assert_equal Complex, complex_result[0, 0].class, "Complex fallback preserves type"

    nonfinite = ::Matrix[[Float::INFINITY]]
    result = nil
    assert_equal 0, native_matmul_calls { result = Refined.multiply(nonfinite, ::Matrix[[2.0]]) },
                 "infinite Float falls back"
    assert_equal true, result[0, 0].infinite? != nil, "nonfinite stdlib result remains nonfinite"
    nan = ::Matrix[[Float::NAN]]
    assert_equal 0, native_matmul_calls { Refined.multiply(nan, ::Matrix[[1.0]]) },
                 "NaN Float falls back"

    scalar_result = nil
    assert_equal 0, native_matmul_calls { scalar_result = Refined.multiply(integer, 2) },
                 "Matrix times scalar falls back"
    assert_equal [[2, 4], [6, 8]], scalar_result.to_a, "scalar multiplication remains stdlib"
    vector_result = nil
    assert_equal 0, native_matmul_calls { vector_result = Refined.multiply(integer, ::Vector[1, 2]) },
                 "Matrix times Vector falls back"
    assert_equal ::Vector, vector_result.class, "Vector multiplication returns Vector"
    assert_equal [5, 11], vector_result.to_a, "Vector multiplication values"
  end

  def test_empty_or_mismatched_matrices_preserve_stdlib_behavior
    empty_left = ::Matrix.empty(0, 2)
    empty_right = ::Matrix.empty(2, 0)
    empty_result = nil
    assert_equal 0, native_matmul_calls { empty_result = Refined.multiply(empty_left, empty_right) },
                 "empty operands fall back"
    assert_equal [0, 0], [empty_result.row_count, empty_result.column_count],
                 "empty result dimensions preserved"
    assert_equal ::Matrix, empty_result.class, "empty result remains stdlib Matrix"

    left = ::Matrix[[1.0, 2.0]]
    right = ::Matrix[[1.0, 2.0]]
    expected_error = begin
      left * right
    rescue StandardError => error
      error.class
    end
    assert(expected_error, "stdlib mismatched dimensions raise")
    calls = native_matmul_calls do
      assert_raises(expected_error, "dimension mismatch keeps stdlib exception") do
        Refined.multiply(left, right)
      end
    end
    assert_equal 0, calls, "mismatched dimensions never invoke native matmul"
  end

  def test_explicit_cpu_backend_overrides_metal_scope
    return unless Tensor.device_available?(:metal)

    left = ::Matrix[[1.0, 2.0], [3.0, 4.0]]
    right = ::Matrix[[2.0, 3.0], [4.0, 5.0]]
    expected = left * right
    result = nil
    calls = native_matmul_calls do
      result = Refined.multiply_in_device_scope(left, right, :metal)
    end
    assert_equal 1, calls, "eligible matrices use native path inside Metal scope"
    assert_matrix_close expected, result, "explicit CPU overrides Metal scope"
    assert_equal :cpu, Tensor.device, "scope restored after refined multiplication"
  end
end

methods = TensorMatrixAccelerationTests.singleton_methods.grep(/^test_/).sort
failures = []
methods.each do |name|
  begin
    TensorMatrixAccelerationTests.public_send(name)
    puts "#{name}: OK"
  rescue StandardError => error
    failures << name
    warn "#{name}: FAILED (#{error.class}: #{error.message})"
  end
end
abort "#{failures.size} of #{methods.size} matrix acceleration tests failed" unless failures.empty?
puts "All #{methods.size} matrix acceleration tests passed."
