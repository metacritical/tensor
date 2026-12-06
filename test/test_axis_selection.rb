require_relative '../lib/tensor'

module TensorAxisSelectionTests
  module_function

  def check(expected, actual)
    raise "Expected #{expected.inspect}, got #{actual.inspect}" unless expected == actual
  end

  def rejects(error)
    yield
    raise "Expected #{error}"
  rescue error
  end

  def test_select_axis_preserves_storage_and_reduces_rank
    base = Tensor.generate([2, 3, 4], dtype: :int16) { |batch, row, col| batch * 100 + row * 10 + col }
    selected = base.permute(2, 0, 1).select_axis(-1, axis: 1)
    check([4, 3], selected.shape)
    check('int16', selected.dtype)
    check(true, selected.view?)
    check([[100, 110, 120], [101, 111, 121], [102, 112, 122], [103, 113, 123]], selected.to_a)
    base[1, 1, 2] = 44
    check(44, selected[2, 1])
    rejects(FrozenError) { selected[0, 0] = 0 }
    scalar = Tensor[2, 3].select_axis(1)
    check([], scalar.shape)
    check(3, scalar.item)
    check([0, 4], Tensor.zeros([2, 0, 4]).select_axis(1).shape)
    rejects(IndexError) { base.select_axis(2) }
    rejects(IndexError) { Tensor.zeros([0, 4]).select_axis(0) }
    rejects(ArgumentError) { Tensor.scalar(7).select_axis(0) }
    rejects(TypeError) { base.select_axis(1.5) }
  end

  def test_gather_preserves_rank_order_duplicates_and_empty_axes
    source = Tensor[[1, 2, 3], [4, 5, 6], dtype: :int8].permute(1, 0)
    result = source.gather([-1, 0, -1])
    check([[3, 6], [1, 4], [3, 6]], result.to_a)
    result[0, 0] = -4
    check(3, source[2, 0])
    check([[4, 1], [5, 2], [6, 3]], source.gather([1, 0], axis: -1).to_a)
    check([3, 0], source.gather([], axis: 1).shape)
    check([2, 0], Tensor.zeros([3, 0]).gather([2, 1]).shape)
    rejects(IndexError) { Tensor.zeros([3, 0]).gather([99], axis: 0) }
    rejects(IndexError) { source.gather([-4]) }
    rejects(TypeError) { source.gather([:first]) }
    rejects(ArgumentError) { source.gather([], method: :none) }
  end

  def test_rotate_matches_array_and_accepts_nd_axes
    values = [1, 2, 3, 4]
    vector = Tensor.array(values, dtype: :int16)
    [-12, -5, -1, 0, 1, 8, 11].each { |amount| check(values.rotate(amount), vector.rotate(amount).to_a) }
    check(values.rotate, vector.rotate.to_a)
    view = Tensor[[1, 2, 3], [4, 5, 6]].permute(1, 0)
    check([[4, 1], [5, 2], [6, 3]], view.rotate(axis: 1).to_a)
    check([2, 0], Tensor.zeros([2, 0]).rotate(axis: 1).shape)
    check(7, Tensor.scalar(7).rotate.item)
    rejects(TypeError) { vector.rotate(1.5) }
    rejects(ArgumentError) { vector.rotate(axis: 2) }
  end

  def test_axis_permutations_and_view_lifetime
    source = Tensor.generate([2, 3, 4, 5]) { |a, b, c, d| a * 1000 + b * 100 + c * 10 + d }
    check([2, 4, 3, 5], source.swap_axes(1, -2).shape)
    check([3, 4, 5, 2], source.move_axis(0, -1).shape)
    check(source.permute(0, 3, 1, 2).to_a, source.move_axis(-1, 1).to_a)
    result = source.move_axis(0, -1).select_axis(1, axis: -1)
    source = nil
    GC.start
    check(1234, result[2, 3, 4])
  end
end

checks = TensorAxisSelectionTests.singleton_methods(false).grep(/^test_/).sort
checks.each { |test| TensorAxisSelectionTests.public_send(test); puts "#{test}: OK" }
puts "All #{checks.size} axis selection tests passed."
