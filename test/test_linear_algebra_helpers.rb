# Standalone fixed-shape linear algebra helper tests.
require_relative "../lib/tensor"
require_relative "../lib/tensor/linear_algebra"
require "matrix"

module TensorLinearAlgebraHelperTests
  module_function

  def assert_equal(expected, actual, context)
    raise "#{context}: expected #{expected.inspect}, got #{actual.inspect}" unless expected == actual
  end

  def assert_close(expected, actual, tolerance, context)
    raise "#{context}: expected #{expected.inspect}, got #{actual.inspect}" unless (expected - actual).abs <= tolerance
  end

  def assert_raises(error_class, context)
    begin
      yield
    rescue error_class
      return
    end
    raise "#{context}: expected #{error_class}"
  end

  def test_diagonal_factory_dtype_copy_and_square
    {"float64" => [1.5, -2.5], "float32" => [1.5, -2.5],
     "int16" => [2, -3], "int8" => [2, -3]}.each do |dtype, values|
      built = Tensor.diagonal(values, dtype: dtype)
      assert_equal [2, 2], built.shape, "#{dtype} diagonal factory shape"
      assert_equal dtype, built.dtype, "#{dtype} diagonal factory dtype"
      expected = [[values[0], 0], [0, values[1]]]
      assert_equal expected, built.to_a, "#{dtype} diagonal factory values"
      assert_equal true, built.square?, "#{dtype} diagonal factory square"
      source = Tensor.from_array(values, dtype)
      separate = Tensor.diagonal(source, dtype: dtype)
      source[0] = 7
      assert_equal values[0], separate[0, 0], "#{dtype} factory doesn't alias vector"
      assert_equal values, built.diagonal.to_a, "#{dtype} extracted diagonal values"
      assert_equal dtype, built.diagonal.dtype, "#{dtype} extracted diagonal dtype"
    end
    assert_equal [0, 0], Tensor.diagonal([]).shape, "empty diagonal factory"
    assert_equal [], Tensor.diagonal([]).diagonal.to_a, "empty diagonal extraction"
    assert_raises(TypeError, "factory expects vector data") { Tensor.diagonal(3) }
    assert_raises(ArgumentError, "factory rejects non-vector Tensor") do
      Tensor.diagonal(Tensor.array([[1, 2]]))
    end
  end

  def test_rectangular_offset_diagonal_trace_and_matrix_parity
    input = Tensor.from_array([[1, 2, 3], [4, 5, 6]], "int16")
    standard = Matrix[[1, 2, 3], [4, 5, 6]]
    assert_equal standard.to_a.each_with_index.map { |row, i| row[i] }, input.diagonal.to_a,
                 "main diagonal agrees with stdlib coordinates"
    assert_equal [2, 6], input.diagonal(1).to_a, "positive offset diagonal"
    assert_equal [4], input.diagonal(-1).to_a, "negative offset diagonal"
    assert_equal [], input.diagonal(4).to_a, "offset beyond columns empty"
    assert_equal [], input.diagonal(-3).to_a, "offset beyond rows empty"
    assert_equal 6.0, input.trace, "main trace Float64 accumulator"
    assert_equal 8.0, input.trace(1), "offset trace Float64 accumulator"
    assert_equal 0.0, input.trace(4), "empty trace identity"
    assert_equal false, input.square?, "rectangular matrix not square"
    extracted = input.diagonal
    extracted[0] = 9
    assert_equal 1, input[0, 0], "diagonal result independent copy"
  end

  def test_strided_matrix_helpers_column_array_and_bounds
    source = Tensor.from_array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0],
                                [7.0, 8.0, 9.0]], "float64")
    view = source.slice(axis: 0, start: 1, length: 2).permute(1, 0)
    assert_equal [[4.0, 7.0], [5.0, 8.0], [6.0, 9.0]], view.to_a,
                 "strided offset matrix fixture"
    assert_equal [4.0, 5.0, 6.0], view.column(0), "column from strided offset view"
    assert_equal [7.0, 8.0, 9.0], view.column(-1), "negative column from view"
    assert_equal Array, view.column(0).class, "column returns Array like legacy row"
    assert_equal [4.0, 8.0], view.diagonal.to_a, "diagonal from strided view"
    assert_equal 12.0, view.trace, "trace from strided view"
    assert_equal false, view.square?, "view remains rectangular"
    source[1, 0] = 30.0
    assert_equal 30.0, view.column(0)[0], "view column reads updated base"
    assert_raises(ArgumentError, "positive column out of bounds") { view.column(2) }
    assert_raises(ArgumentError, "negative column out of bounds") { view.column(-3) }
    assert_raises(TypeError, "non-integer column index") { view.column(0.5) }
    assert_raises(TypeError, "non-integer diagonal offset") { view.diagonal(0.5) }
    assert_equal [], Tensor.zeros([0, 2]).column(0), "empty column returns empty Array"
    assert_equal [0], Tensor.zeros([0, 2]).diagonal.shape, "empty matrix diagonal shape"
    assert_raises(ArgumentError, "diagonal requires rank2") { Tensor.array([1, 2]).diagonal }
    assert_raises(ArgumentError, "column requires rank2") { Tensor.scalar(1).column(0) }
    assert_raises(ArgumentError, "square? requires rank2") { Tensor.array([1]).square? }
  end

  def test_dot_norm_normalize_float64_accumulation_and_vector_parity
    first = Tensor.from_array([3, 4], "int8")
    second = Tensor.from_array([2, -1], "int16")
    assert_equal 2.0, first.dot(second), "mixed integer dtype dot Float64 result"
    assert_equal Vector[3, 4].inner_product(Vector[2, -1]).to_f, first.dot(second),
                 "dot agrees with stdlib Vector for representable values"
    assert_equal 5.0, first.norm, "integer vector Euclidean norm"
    unit = first.normalize
    assert_equal "float64", unit.dtype, "integer normalization promotes to float64"
    assert_close 0.6, unit[0], 1e-12, "normalized first component"
    assert_close 0.8, unit[1], 1e-12, "normalized second component"
    assert_equal [3, 4], first.to_a, "normalize leaves source unchanged"
    a = Tensor.from_array([1e200, 1e200], "float64")
    assert_close Math.sqrt(2), a.norm / 1e200, 1e-12,
                 "hypot fold avoids intermediate squared overflow"
    assert_close 1.0, a.normalize.norm, 1e-12, "huge normalized vector unit norm"
    assert_equal 0.0, Tensor.zeros([0]).norm, "empty vector norm"
    assert_equal 0.0, Tensor.zeros([0]).dot(Tensor.zeros([0])), "empty vector dot identity"
    assert_raises(ArgumentError, "zero vector normalization undefined") do
      Tensor.array([0, 0]).normalize
    end
    assert_raises(ArgumentError, "empty vector normalization undefined") do
      Tensor.zeros([0]).normalize
    end
    assert_raises(ArgumentError, "dot mismatched vector lengths") do
      first.dot(Tensor.array([1]))
    end
    assert_raises(TypeError, "dot operand must be Tensor") { first.dot([1, 2]) }
    assert_raises(ArgumentError, "dot requires rank one") do
      Tensor.array([[1, 2]]).dot(first)
    end
    assert_raises(ArgumentError, "norm requires rank one") { Tensor.scalar(2).norm }
  end

  def test_matrix_predicates_stdlib_parity_and_tolerance
    fixtures = [
      [[1, 0], [0, 2]],
      [[1, 2], [2, 3]],
      [[1, 2], [0, 3]],
      [[1, 0], [4, 3]],
      [[1, 0, 0], [0, 2, 0]],
      [[1, 0], [0, 2], [0, 0]]
    ]
    predicates = [:diagonal?, :upper_triangular?, :lower_triangular?]
    fixtures.each do |values|
      native = Tensor.array(values, dtype: :float64)
      standard = Matrix.rows(values)
      predicates.each do |predicate|
        next if predicate == :diagonal? && values.length != values.first.length
        assert_equal standard.public_send(predicate), native.public_send(predicate),
                     "#{predicate} standard Matrix parity on #{values.inspect}"
      end
      if values.length == values.first.length
        assert_equal standard.symmetric?, native.symmetric?, "symmetric? standard parity"
      end
    end
    near = Tensor.array([[1, 1e-7], [0, 2]], dtype: :float64)
    assert_equal false, near.symmetric?, "strict symmetry"
    assert_equal true, near.symmetric?(atol: 1e-6), "absolute symmetry tolerance"
    assert_equal true, near.diagonal?(atol: 1e-6), "absolute diagonal tolerance"
    assert_equal true, near.upper_triangular?(atol: 1e-6), "upper triangle permits entries above diagonal"
  end

  def test_strided_empty_nonfinite_and_bad_tolerances
    source = Tensor.array([[1, 0, 0], [0, 2, 0], [0, 0, 3]], dtype: :float64)
    strided = source.permute(1, 0)
    assert_equal true, strided.symmetric?, "strided symmetry"
    assert_equal true, strided.diagonal?, "strided diagonal"
    assert_equal true, strided.upper_triangular?, "strided upper"
    assert_equal true, strided.lower_triangular?, "strided lower"
    empty = Tensor.zeros([0, 0])
    [:symmetric?, :diagonal?, :upper_triangular?, :lower_triangular?].each do |predicate|
      assert_equal true, empty.public_send(predicate), "empty square #{predicate}"
    end
    assert_equal true, Tensor.zeros([0, 2]).upper_triangular?, "empty rectangular upper"
    assert_raises(ArgumentError, "rectangular symmetry") { Tensor.zeros([2, 3]).symmetric? }
    assert_raises(ArgumentError, "rectangular diagonal") { Tensor.zeros([2, 3]).diagonal? }
    assert_raises(ArgumentError, "rank-one predicate") { Tensor.zeros([2]).diagonal? }
    assert_raises(ArgumentError, "negative tolerance") { source.diagonal?(atol: -0.1) }
    assert_raises(TypeError, "non-numeric tolerance") { source.symmetric?(atol: "0") }
    assert_raises(ArgumentError, "nonfinite tolerance") { source.upper_triangular?(atol: Float::INFINITY) }
    [Float::NAN, Float::INFINITY].each do |value|
      bad = Tensor.array([[1, 0], [0, value]], dtype: :float64)
      [:symmetric?, :diagonal?, :upper_triangular?, :lower_triangular?, :algebraic_rank].each do |predicate|
        assert_raises(ArgumentError, "#{predicate} rejects nonfinite") { bad.public_send(predicate) }
      end
    end
  end

  def test_numerical_rank_and_cross_product
    fixtures = [
      [[[1, 2], [3, 4]], 2],
      [[[1, 2], [2, 4]], 1],
      [[[0, 0], [0, 0]], 0],
      [[[1, 0, 0], [0, 1, 0]], 2]
    ]
    fixtures.each do |values, expected|
      native = Tensor.array(values, dtype: :float64)
      assert_equal expected, native.algebraic_rank, "numerical rank #{values.inspect}"
      assert_equal Matrix.rows(values).rank, native.algebraic_rank, "exact Matrix parity for small integer fixtures"
    end
    tiny = Tensor.array([[1.0, 0.0], [0.0, 1e-10]], dtype: :float64)
    assert_equal 2, tiny.algebraic_rank, "default scaled cutoff preserves clear small pivot"
    assert_equal 1, tiny.algebraic_rank(atol: 1e-8), "explicit absolute cutoff"
    # An older row-scaled pivot choice could select the tiny first row and
    # skip a valid larger pivot with a lower within-row ratio.
    competing = Tensor.array([[1e-8, 0], [1e-3, 1e3]], dtype: :float64)
    assert_equal 2, competing.algebraic_rank(atol: 1e-6), "pivot must clear absolute threshold"
    assert_equal 0, Tensor.zeros([0, 2]).algebraic_rank, "zero-row matrix"
    assert_equal 0, Tensor.zeros([2, 0]).algebraic_rank, "zero-column matrix"
    assert_raises(ArgumentError, "rank rejects invalid tolerance on empty matrix") do
      Tensor.zeros([0, 2]).algebraic_rank(atol: -1)
    end
    assert_raises(ArgumentError, "algebraic rank needs matrix") { Tensor.array([1, 2]).algebraic_rank }
    left = Tensor.array([1, 2, 3], dtype: :int16)
    right = Tensor.array([4, 5, 6], dtype: :int8)
    cross = left.cross(right)
    assert_equal [-3.0, 6.0, -3.0], cross.to_a, "right-handed cross"
    assert_equal Vector[1, 2, 3].cross(Vector[4, 5, 6]).to_a, cross.to_a,
                 "stdlib Vector cross parity"
    assert_equal "float64", cross.dtype, "cross output dtype"
    assert_raises(ArgumentError, "cross rejects wrong length") { left.cross(Tensor.array([1, 2])) }
    assert_raises(TypeError, "cross rejects non-Tensor") { left.cross([4, 5, 6]) }
  end
end

methods = TensorLinearAlgebraHelperTests.singleton_methods.grep(/^test_/).sort
failures = []
methods.each do |name|
  begin
    TensorLinearAlgebraHelperTests.public_send(name)
    puts "#{name}: OK"
  rescue StandardError => error
    failures << name
    warn "#{name}: FAILED (#{error.class}: #{error.message})"
  end
end
abort "#{failures.size} of #{methods.size} linear algebra helper tests failed" unless failures.empty?
puts "All #{methods.size} linear algebra helper tests passed."
