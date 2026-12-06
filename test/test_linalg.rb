require_relative '../lib/tensor'

module TensorLinalgTests
  module_function

  def check(condition, message)
    raise message unless condition
  end

  def close(expected, actual, tolerance: 1e-10)
    check(expected.shape == actual.shape, "Expected #{expected.shape}, got #{actual.shape}")
    expected.each.zip(actual.each).each do |left, right|
      check((left - right).abs <= tolerance, "Expected #{left}, got #{right}")
    end
  end

  def rejects(error)
    yield
    raise "Expected #{error}"
  rescue error
    nil
  end

  def test_solve_with_pivoting_and_multiple_rhs
    matrix = Tensor[[0, 2, 1], [1, 3, 0], [2, 1, 1], dtype: :float64]
    rhs = Tensor[[2, -1], [4, 2], [8, 0], dtype: :float64]
    values = matrix.solve(rhs)
    close(rhs, matrix.matmul(values))
    rank_one = matrix.solve(Tensor[2, 4, 8])
    check(rank_one.ndim == 1, 'vector RHS preserves rank')
    close(Tensor.array(values.t.row(0), dtype: :float64), rank_one)
    check(matrix[0, 0] == 0.0 && rhs[0, 0] == 2.0, 'inputs must not be changed')
  end

  def test_inverse_determinant_and_strided_inputs
    matrix = Tensor[[9, 9, 9], [0, 2, 9], [1, 3, 9], dtype: :float64]
    view = matrix.slice(axis: 0, start: 1, length: 2).slice(axis: 1, start: 0, length: 2).permute(1, 0)
    check((view.det + 2).abs < 1e-12, 'determinant includes pivot sign')
    close(Tensor.eye(2, dtype: :float64), view.matmul(view.inv))
    close(Tensor[[-1.5, 0.5], [1.0, 0.0], dtype: :float64], view.inverse)
  end

  def test_singular_nonfinite_and_incompatible_inputs
    singular = Tensor[[1, 2], [2, 4]]
    check(singular.det.zero?, 'singular determinant is zero')
    rejects(ArgumentError) { singular.inverse }
    rejects(ArgumentError) { singular.solve(Tensor[1, 2]) }
    rejects(ArgumentError) { Tensor[[Float::NAN]].det }
    rejects(ArgumentError) { Tensor[[1]].solve(Tensor[Float::INFINITY]) }
    rejects(ArgumentError) { Tensor[1, 2].inverse }
    rejects(ArgumentError) { Tensor[[1, 2]].det }
    rejects(ArgumentError) { Tensor[[1]].solve(Tensor[1, 2]) }
    rejects(TypeError) { Tensor[[1]].solve([1]) }
  end

  def test_cholesky_reconstructs_and_rejects_bad_inputs
    matrix = Tensor[[4, 2], [2, 3], dtype: :float64]
    lower = matrix.permute(1, 0).cholesky
    check(lower[0, 1].zero?, 'Cholesky returns a lower triangular matrix')
    close(matrix, lower.matmul(lower.t))
    rejects(ArgumentError) { Tensor[[1, 2], [2, 1]].cholesky }
    rejects(ArgumentError) { Tensor[[1, 1], [0, 1]].cholesky }
    rejects(ArgumentError) { Tensor[[Float::INFINITY]].cholesky }
    check(Tensor.zeros([0, 0]).cholesky.shape == [0, 0], 'empty Cholesky')
  end

  def test_reduced_qr_and_svd
    matrix = Tensor[[4, 2, 1], [0, 3, 2], dtype: :float64]
    if Tensor.cpu_backend != :accelerate
      rejects(NotImplementedError) { matrix.qr }
      rejects(NotImplementedError) { matrix.svd }
      return
    end
    [matrix, matrix.permute(1, 0)].each do |source|
      q, r = source.qr
      close(source, q.matmul(r))
      close(Tensor.eye(q.column_count, dtype: :float64), q.t.matmul(q))
      u, singular_values, vt = source.svd
      close(source, (u * singular_values).matmul(vt))
      check(singular_values[0] >= singular_values[1] && singular_values[1] >= 0, 'singular values sorted')
    end
    check(Tensor.zeros([3, 0]).qr.map(&:shape) == [[3, 0], [0, 0]], 'empty QR')
    check(Tensor.zeros([0, 3]).svd.map(&:shape) == [[0, 0], [0], [0, 3]], 'empty SVD')
    rejects(ArgumentError) { Tensor[[Float::NAN]].svd }
  end

  def test_empty_shapes_and_output_dtype
    empty = Tensor.zeros([0, 0])
    check(empty.det == 1.0, 'empty determinant is one')
    check(empty.inverse.shape == [0, 0], 'empty inverse keeps shape')
    check(empty.solve(Tensor[]).shape == [0], 'empty vector solution keeps rank')
    check(empty.solve(Tensor.zeros([0, 3])).shape == [0, 3], 'empty RHS preserves columns')
    check(Tensor[[1]].solve(Tensor.zeros([1, 0])).shape == [1, 0], 'no RHS columns')
    check(Tensor[[2]].inverse.dtype == 'float64', 'factorization always uses double precision')
  end
end

checks = TensorLinalgTests.singleton_methods.grep(/^test_/).sort
checks.each { |test| TensorLinalgTests.public_send(test); puts "#{test}: OK" }
puts "All #{checks.size} linear algebra tests passed."
