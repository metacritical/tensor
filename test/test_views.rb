# Standalone read-only shared-view tests. Run after rebuilding tensor_ext.
require_relative "../lib/tensor"

module TensorViewTests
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

  def tensor(values, dtype = "float64")
    Tensor.from_array(values, dtype)
  end

  def test_permute_rank_three_logical_order_and_strides
    base = tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                   [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]]])
    assert_equal [2, 2, 3], base.shape, "base shape"
    assert_equal [6, 3, 1], base.strides, "base element strides"
    assert_equal true, base.contiguous?, "base contiguous"
    assert_equal false, base.view?, "base owns storage"
    view = base.permute(2, 0, 1)
    assert_equal [3, 2, 2], view.shape, "permuted shape"
    assert_equal [1, 6, 3], view.strides, "permuted element strides"
    assert_equal false, view.contiguous?, "permuted layout noncontiguous"
    assert_equal true, view.view?, "permuted tensor is a view"
    assert_equal [[[1.0, 4.0], [7.0, 10.0]], [[2.0, 5.0], [8.0, 11.0]],
                  [[3.0, 6.0], [9.0, 12.0]]], view.to_a, "permuted logical values"
    assert_equal 12.0, view[2, 1, 1], "permuted indexing"
    base[1, 1, 2] = 19.0
    assert_equal 19.0, view[2, 1, 1], "view observes base mutation"
    negative_axes = base.permute([-1, 0, -2])
    assert_equal view.to_a, negative_axes.to_a, "negative axes and array form"
    assert_equal [1, 6, 3], negative_axes.strides, "negative axes strides"
  end

  def test_rank_one_and_contiguous_permutations
    vector = tensor([1.0, 2.0, 3.0])
    identity = vector.permute(0)
    assert_equal [3], identity.shape, "rank-one permutation shape"
    assert_equal [1], identity.strides, "rank-one permutation stride"
    assert_equal true, identity.contiguous?, "identity view stays contiguous"
    assert_equal true, identity.view?, "identity permutation is a view"
    vector[0] = 9.0
    assert_equal 9.0, identity[0], "rank-one view observes mutation"
    assert_equal [[1.0, 2.0], [3.0, 4.0]],
                 tensor([[1.0, 2.0], [3.0, 4.0]]).permute([0, 1]).to_a,
                 "array axes form accepts identity"
  end

  def test_slice_offsets_nested_views_and_integer_dtype
    base = tensor([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]], "int16")
    sliced = base.slice(axis: 0, start: 1, length: 2)
    assert_equal [2, 4], sliced.shape, "leading-axis slice shape"
    assert_equal [4, 1], sliced.strides, "leading-axis slice strides"
    assert_equal true, sliced.contiguous?, "complete trailing rows contiguous"
    assert_equal [[5, 6, 7, 8], [9, 10, 11, 12]], sliced.to_a,
                 "leading-axis offset values"
    inner = sliced.slice(axis: -1, start: -3, length: 2)
    assert_equal [2, 2], inner.shape, "nested slice shape"
    assert_equal [4, 1], inner.strides, "nested slice strides"
    assert_equal false, inner.contiguous?, "nested partial rows noncontiguous"
    assert_equal [[6, 7], [10, 11]], inner.to_a, "nested slice offset values"
    assert_equal Integer, inner[0, 0].class, "integer view indexing type"
    base[2, 2] = 29
    assert_equal 29, inner[1, 1], "nested view observes base mutation"
    narrow = base.slice(axis: 1, start: 1, length: 2)
    assert_equal [[2, 3], [6, 7], [10, 29]], narrow.to_a,
                 "trailing-axis partial slice"
  end

  def test_views_are_readonly_even_when_ruby_object_not_frozen
    base = tensor([[-2.0, 3.0], [4.0, -5.0]])
    view = base.permute(1, 0)
    assert_raises(FrozenError, "view []=") { view[0, 0] = 9.0 }
    assert_raises(FrozenError, "view relu!") { view.relu! }
    assert_raises(FrozenError, "view initialize") do
      view.send(:initialize, 2, 2, dtype: "float64")
    end
    assert_raises(FrozenError, "view initialize_copy") { view.send(:initialize_copy, base) }
    assert_equal [[-2.0, 4.0], [3.0, -5.0]], view.to_a,
                 "failed mutation leaves view intact"
    assert_equal [[-2.0, 3.0], [4.0, -5.0]], base.to_a,
                 "failed mutation leaves base intact"
  end

  def test_view_copy_paths_are_dense_writable_and_independent
    ["float64", "float32", "int16", "int8"].each do |dtype|
      base = tensor([[1, 2, 3], [4, 5, 6]], dtype)
      view = base.permute(1, 0)
      {dup: view.dup, clone: view.clone, to_dtype: view.to_dtype(dtype),
       reshape: view.reshape(2, 3), flatten: view.flatten}.each do |method, copy|
        expected = method == :reshape ? [[1, 4, 2], [5, 3, 6]] :
                   method == :flatten ? [1, 4, 2, 5, 3, 6] :
                   [[1, 4], [2, 5], [3, 6]]
        assert_equal expected, copy.to_a, "#{dtype} #{method} logical copy values"
        assert_equal true, copy.contiguous?, "#{dtype} #{method} copy contiguous"
        assert_equal false, copy.view?, "#{dtype} #{method} copy owns storage"
        indexes = copy.rank == 1 ? [0] : [0, 0]
        copy[*indexes] = 9
        assert_equal 1, view[0, 0], "#{dtype} #{method} copy independent of view"
      end
      base[0, 0] = 8
      assert_equal 8, view[0, 0], "#{dtype} base remains linked to view"
    end
  end

  def test_view_survives_base_gc_and_reinitialization
    base = tensor([[1.0, 2.0], [3.0, 4.0]])
    view = base.permute(1, 0)
    base.send(:initialize, 2, 2, dtype: "float64")
    assert_equal [[1.0, 3.0], [2.0, 4.0]], view.to_a,
                 "view retains prior storage after base reinitialize"
    base[0, 0] = 9.0
    assert_equal 1.0, view[0, 0], "new base storage does not affect old view"
    surviving = begin
      transient = tensor([[[1.0, 2.0]], [[3.0, 4.0]]])
      transient.permute(2, 0, 1).slice(axis: 1, start: 1, length: 1)
    end
    GC.start
    assert_equal [[[3.0]], [[4.0]]], surviving.to_a,
                 "nested views retain storage after base GC"
  end

  def test_math_uses_logical_view_order_and_transpose_is_copy
    left = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]).permute(1, 0)
    right = tensor([[2.0, 0.0], [0.0, 3.0]])
    assert_equal [[2.0, 12.0], [4.0, 15.0], [6.0, 18.0]],
                 left.matmul(right, backend: :cpu).to_a, "matmul reads logical view order"
    assert_equal [[0.0, 2.0], [3.0, 5.0], [6.0, 8.0]],
                 left.subtract(tensor([[1.0, 2.0], [-1.0, 0.0], [-3.0, -2.0]])).to_a,
                 "subtract reads logical view order"
    assert_equal [[2.0, 8.0], [4.0, 10.0], [6.0, 12.0]],
                 left.scale(2).to_a, "scale reads logical view order"
    assert_equal [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]],
                 left.hadamard(tensor([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])).to_a,
                 "hadamard reads logical view order"
    transpose = left.transpose
    assert_equal [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], transpose.to_a,
                 "transpose values in logical order"
    assert_equal false, transpose.view?, "transpose remains an independent copy"
    assert_equal true, transpose.contiguous?, "transpose copy dense"
    transpose[0, 0] = 10.0
    assert_equal 1.0, left[0, 0], "transpose copy independent of view"
    probabilities = tensor([[0.0, 0.0], [0.0, 2.0]]).permute(1, 0).softmax.to_a
    assert_close 0.5, probabilities[0][0], 1e-12, "softmax first logical row"
    assert_close 0.5, probabilities[0][1], 1e-12, "softmax first logical row complement"
    assert_close 1.0 / (1.0 + Math::E**2), probabilities[1][0], 1e-12,
                 "softmax second logical row"
  end

  def test_contiguous_offset_and_strided_operands_in_compute
    base = tensor([[99, 99], [0.75, 0.25], [0.2, 0.8]])
    view = base.slice(axis: 0, start: 1, length: 2)
    assert_equal [[0.75, 0.25], [0.2, 0.8]], view.scale(1).to_a, "offset dense input"
    loss, gradient = view.cross_entropy_loss([0, 1])
    assert_close -(Math.log(0.75) + Math.log(0.8)) / 2, loss, 1e-12, "offset loss input"
    assert_close(-0.1, gradient[1, 1], 1e-12, "offset gradient")
    relu = tensor([[-2, 3], [4, -5]]).permute(1, 0)
    assert_equal [[0, 4], [3, 0]], relu.relu.to_a, "strided activation"
    assert_equal [[0, 1], [1, 0]], relu.relu_grad.to_a, "strided gradient"
  end

  def test_assignment_respects_freeze_during_numeric_conversion
    base = tensor([[1.0]])
    value = Object.new
    value.define_singleton_method(:to_f) { base.freeze; 2.0 }
    assert_raises(FrozenError, "assignment after conversion freezes receiver") { base[0, 0] = value }
    assert_equal [[1.0]], base.to_a, "freeze during conversion prevents mutation"
  end

  def test_invalid_permutations_and_slice_bounds
    base = tensor([[[1.0, 2.0]], [[3.0, 4.0]]])
    [[0, 0, 1], [0, 1], [0, 1, 3], [-4, 0, 1]].each do |axes|
      assert_raises(ArgumentError, "invalid permutation #{axes.inspect}") { base.permute(*axes) }
    end
    assert_raises(ArgumentError, "out-of-bounds slice axis") do
      base.slice(axis: 3, start: 0, length: 1)
    end
    assert_raises(ArgumentError, "negative out-of-bounds slice axis") do
      base.slice(axis: -4, start: 0, length: 1)
    end
    [[0, -1], [2, 2], [-4, 1], [3, 0]].each do |start, length|
      assert_raises(ArgumentError, "invalid slice #{start}, #{length}") do
        base.slice(axis: 0, start: start, length: length)
      end
    end
  end
end

methods = TensorViewTests.singleton_methods.grep(/^test_/).sort
failures = []
methods.each do |name|
  begin
    TensorViewTests.public_send(name)
    puts "#{name}: OK"
  rescue StandardError => error
    failures << name
    warn "#{name}: FAILED (#{error.class}: #{error.message})"
  end
end
abort "#{failures.size} of #{methods.size} view tests failed" unless failures.empty?
puts "All #{methods.size} view tests passed."
