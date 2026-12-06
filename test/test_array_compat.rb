# Standalone fixed-shape Array-friendly interface checks.
require_relative "../lib/tensor"
require_relative "../lib/tensor/array_compat"

module TensorArrayCompatTests
  module_function

  def assert_equal(expected, actual, context)
    raise "#{context}: expected #{expected.inspect}, got #{actual.inspect}" unless expected == actual
  end

  def assert_raises(error_class, context)
    begin
      yield
    rescue error_class
      return
    end
    raise "#{context}: expected #{error_class}"
  end

  def test_rank_one_getter_matches_bounded_ruby_array_slices
    reference = [10, 20, 30]
    vector = Tensor.array(reference, dtype: "int16")
    [0, 2, 3, -1, -3, -4].each do |index|
      assert_equal reference[index], vector[index], "scalar index #{index}"
    end
    [0..1, 2..4, 3..5, 4..6, -3..1, -4..1,
     2...-1, (..1), (1..), (..-1), (3..)].each do |range|
      expected = reference[range]
      actual = vector[range]
      assert_equal expected.nil?, actual.nil?, "range #{range.inspect} nil status"
      next if expected.nil?
      assert_equal expected, actual.to_a, "range #{range.inspect} values"
      assert_equal "int16", actual.dtype, "range #{range.inspect} dtype"
      assert_equal false, actual.view?, "range #{range.inspect} returns copy"
    end
    [0, 3, 4, -1, -3, -4].product([0, 1, 5, -1]).each do |start, length|
      expected = reference[start, length]
      actual = vector[start, length]
      assert_equal expected.nil?, actual.nil?, "positional #{start},#{length} nil status"
      assert_equal expected, actual.to_a, "positional #{start},#{length} values" unless expected.nil?
    end
    extracted = vector[0..1]
    extracted[0] = 99
    assert_equal 10, vector[0], "rank-one slice owns independent storage"
    assert_equal nil, Tensor.zeros([0])[0], "empty rank-one lookup returns nil"
    [(0..), (0...), (..-1), (...-1), Range.new(nil, nil), Range.new(nil, nil, true), 0..0, (1..)].each do |range|
      expected = [][range]
      actual = Tensor.zeros([0])[range]
      assert_equal expected.nil?, actual.nil?, "empty #{range.inspect} nil status"
      assert_equal expected, actual.to_a, "empty #{range.inspect} selection" unless expected.nil?
    end
    assert_raises(TypeError, "range with second positional argument rejected") do
      vector[0..1, 1]
    end
    strict_matrix = Tensor.array([[1, 2]])
    assert_raises(ArgumentError, "rank-two native indexing remains strict") { strict_matrix[1, 0] }
    assert_raises(ArgumentError, "rank-one assignment remains strict") { vector[3] = 1 }
  end

  def test_at_last_fetch_values_and_values_at_ranges
    reference = [10, 20, 30]
    vector = Tensor.array(reference)
    [0, 3, -1, -4].each do |index|
      assert_equal reference.at(index), vector.at(index), "at index #{index}"
    end
    assert_equal reference.last, vector.last, "rank-one last element"
    [0, 1, 2, 5].each do |count|
      assert_equal reference.last(count), vector.last(count), "rank-one last(#{count})"
    end
    matrix = Tensor.array([[1, 2], [3, 4]])
    assert_equal 4.0, matrix.last, "rank-two last is flat scalar"
    assert_equal [3.0, 4.0], matrix.last(2), "rank-two last(n) is flat Array"
    assert_equal nil, Tensor.zeros([0, 2]).last, "empty tensor last nil"
    assert_equal [30.0, 10.0], vector.fetch_values(2, 0), "fetch_values order"
    assert_equal [10.0, :missing, 30.0], vector.fetch_values(0, 4, 2) { |index|
      index == 4 ? :missing : :unexpected
    }, "fetch_values block resolves missing indices in order"
    coercible = Object.new
    def coercible.to_int = 1
    assert_equal reference.fetch(coercible).to_f, vector.fetch(coercible),
                 "fetch rank-one accepts to_int indices"
    assert_equal [20.0], vector.fetch_values(coercible), "fetch_values coerces indices"
    assert_raises(IndexError, "fetch_values missing index raises") { vector.fetch_values(3) }
    assert_raises(ArgumentError, "fetch_values rank-two explicit restriction") do
      matrix.fetch_values(0)
    end
    ranges = [0..4, 3..5, 4..6, -3..1, (..1), (1..), 2...-1]
    ranges.each do |range|
      assert_equal reference.values_at(range), vector.values_at(range),
                   "values_at range #{range.inspect} parity"
    end
    assert_equal [10.0, 20.0, 30.0, nil], vector.values_at(0, 1..2, 4),
                 "mixed index and range selection"
    assert_raises(RangeError, "negative range start out of bounds") { vector.values_at(-4..1) }
    assert_raises(ArgumentError, "at requires rank one") { matrix.at(0) }
    assert_raises(ArgumentError, "last negative count") { vector.last(-1) }
  end

  def test_ruby_slice_and_reduction_protocols
    source = [4, 1, 2, 3]
    tensor = Tensor[*source]
    assert_equal source.slice(-1), tensor.slice(-1), "scalar slice"
    assert_equal source.slice(1...3), tensor.slice(1...3).to_a, "range slice"
    assert_equal source.slice(1, 2), tensor.slice(1, 2).to_a, "start and length"
    assert_equal nil, tensor.slice(9, 2), "out of bounds slice"
    assert_equal true, tensor.slice(axis: 0, start: 1, length: 2).view?, "axis slice remains a view"
    assert_raises(ArgumentError, "rank-two positional slice is ambiguous") { Tensor[[1, 2]].slice(0) }
    assert_equal source.sum(10) { |x| x * x }, tensor.sum(10) { |x| x * x }, "sum initial and block"
    assert_equal source.sum(10), tensor.sum(10), "sum initial value"
    assert_equal source.min(2), tensor.min(2), "min count"
    assert_equal source.max(2), tensor.max(2), "max count"
    assert_equal source.min { |a, b| b <=> a }, tensor.min { |a, b| b <=> a }, "min comparator"
    assert_equal source.max { |a, b| b <=> a }, tensor.max { |a, b| b <=> a }, "max comparator"
    assert_equal 0.0, Tensor[].sum, "native empty sum unchanged"
    assert_raises(ArgumentError, "native empty min unchanged") { Tensor[].min }
    assert_raises(ArgumentError, "mixed call rejected") { tensor.sum(axis: 0) { |x| x } }
  end

  def test_fetch_rank_one_default_block_and_index_errors
    vector = Tensor.array([10, 20, 30], dtype: "int16")
    assert_equal 20, vector.fetch(1), "rank-one fetch"
    assert_equal 30, vector.fetch(-1), "negative rank-one fetch"
    assert_equal 10, vector.fetch([0]), "explicit full-coordinate rank-one fetch"
    assert_equal 7, vector.fetch(9, 7), "out-of-bounds default"
    assert_equal :fallback, vector.fetch(9) { |index| index == 9 ? :fallback : :wrong },
                 "out-of-bounds block receives requested index"
    assert_equal :block, vector.fetch(9, :default) { :block },
                 "block wins over default, like Array#fetch"
    assert_raises(IndexError, "missing element without fallback") { vector.fetch(3) }
    assert_raises(TypeError, "noninteger index") { vector.fetch("1") }
    assert_raises(ArgumentError, "multiple defaults rejected") { vector.fetch(8, 7, 6) }
  end

  def test_fetch_nd_coordinates_scalar_and_view
    cube = Tensor.array([[[1.0, 2.0]], [[3.0, 4.0]]], dtype: "float64")
    assert_equal 4.0, cube.fetch([1, 0, -1]), "full N-D fetch"
    assert_equal nil, cube.fetch([3, 0, 0], nil), "full N-D missing coordinate default"
    assert_equal [3, 0, 0], cube.fetch([3, 0, 0]) { |indices| indices },
                 "N-D fallback block receives coordinate array"
    assert_raises(ArgumentError, "partial coordinate rejected") { cube.fetch([1, 0]) }
    assert_raises(ArgumentError, "N-D scalar coordinate rejected") { cube.fetch(1) }
    view = cube.permute(2, 0, 1)
    assert_equal 4.0, view.fetch([1, 1, 0]), "fetch reads noncontiguous view"
    scalar = Tensor.scalar(8.0)
    assert_equal 8.0, scalar.fetch([]), "rank-zero fetch"
    assert_raises(ArgumentError, "scalar fetch cannot accept axis") { scalar.fetch(0) }
  end

  def test_rank_one_values_at_preserves_nil_and_duplicates
    vector = Tensor.array([10, 20, 30], dtype: "int8")
    assert_equal [30, 10, nil, 30, nil], vector.values_at(2, 0, 3, -1, -4),
                 "rank-one values_at preserves order and nil for missing"
    assert_equal [], vector.values_at, "empty values_at selection"
    assert_raises(TypeError, "values_at requires integer indices") { vector.values_at("1") }
    assert_raises(ArgumentError, "N-D values_at requires explicit flatten") do
      Tensor.array([[1, 2]]).values_at(0)
    end
    assert_equal [1.0, 2.0], Tensor.array([[1, 2]]).flatten.values_at(0, 1),
                 "explicit flatten makes flat selection visible"
  end

  def test_index_iteration_and_enumerable_map_remain_array_like
    matrix = Tensor.array([[1, 2], [3, 4]], dtype: "float32")
    assert_equal [0, 1, 2, 3], matrix.each_index.to_a, "flat each_index enumerator"
    assert_equal 4, matrix.each_index.size, "each_index enumerator sized"
    indices = []
    assert_equal matrix, matrix.each_index { |index| indices << index },
                 "each_index block returns receiver"
    assert_equal [0, 1, 2, 3], indices, "each_index flat order"
    assert_equal [2.0, 3.0, 4.0, 5.0], matrix.map { |value| value + 1 },
                 "Enumerable map returns Array"
    assert_equal Array, matrix.collect { |value| value * 2 }.class,
                 "Enumerable collect returns Array"
    assert_equal [], Tensor.zeros(shape: [0]).each_index.to_a, "empty index iteration"
    assert_equal [0], Tensor.scalar(1).each_index.to_a, "scalar has one flat index"
  end

  def test_map_values_dense_tensor_same_dtype_shape_and_view_order
    ["float64", "float32", "int16", "int8"].each do |dtype|
      source = Tensor.array([[1, 2], [3, 4]], dtype: dtype)
      view = source.permute(1, 0)
      mapped = view.map_values { |value| value * 2 }
      assert_equal [[2, 6], [4, 8]], mapped.to_a, "#{dtype} map_values logical view order"
      assert_equal [2, 2], mapped.shape, "#{dtype} map_values shape"
      assert_equal dtype, mapped.dtype, "#{dtype} map_values dtype"
      assert_equal false, mapped.view?, "#{dtype} map_values creates owned Tensor"
      mapped[0, 0] = 9
      assert_equal 1, view[0, 0], "#{dtype} map_values independent of view"
      assert_equal 1, source[0, 0], "#{dtype} map_values independent of base"
      enumerator = view.map_values
      assert_equal Enumerator, enumerator.class, "#{dtype} map_values enumerator"
      assert_equal 4, enumerator.size, "#{dtype} map_values enumerator size"
      assert_equal mapped.shape, enumerator.each { |element| element }.shape,
                   "#{dtype} map_values enumerator executes mapping"
    end
    assert_equal [], Tensor.zeros(shape: [0, 2]).map_values { |value| value }.to_a,
                 "empty map_values preserves outer zero"
    assert_equal 12.0, Tensor.scalar(6.0).map_values { |value| value * 2 }.item,
                 "rank-zero map_values returns scalar Tensor"
  end

  def test_map_values_bang_preserves_shape_storage_and_alias_visibility
    ["float64", "float32", "int16", "int8"].each do |dtype|
      tensor = Tensor.array([[1, 2], [3, 4]], dtype: dtype)
      view = tensor.permute(1, 0)
      assert_equal tensor, tensor.map_values! { |value| value + 1 },
                   "#{dtype} map_values! returns same receiver"
      assert_equal [2, 2], tensor.shape, "#{dtype} map_values! shape unchanged"
      assert_equal dtype, tensor.dtype, "#{dtype} map_values! dtype unchanged"
      assert_equal [[2, 3], [4, 5]], tensor.to_a, "#{dtype} map_values! mapped values"
      assert_equal [[2, 4], [3, 5]], view.to_a,
                   "#{dtype} existing shared view observes in-place commit"
      assert_equal true, view.view?, "#{dtype} existing view stays a view"
      assert_equal false, tensor.view?, "#{dtype} original remains owned"
    end
    vector = Tensor.from_array([1, 2, 3], "float64")
    enumerator = vector.map_values!
    assert_equal Enumerator, enumerator.class, "map_values! no block returns Enumerator"
    assert_equal 3, enumerator.size, "map_values! Enumerator has size"
    assert_equal [1.0, 2.0, 3.0], vector.to_a, "Enumerator creation is lazy"
    assert_equal vector, enumerator.each { |value| value * 3 },
                 "map_values! Enumerator executes and returns receiver"
    assert_equal [3.0, 6.0, 9.0], vector.to_a, "map_values! Enumerator applies map"
    assert_equal false, vector.respond_to?(:map!), "Tensor does not alias Array#map!"
    scalar = Tensor.scalar(4, dtype: "int16")
    assert_equal scalar, scalar.map_values! { |value| value + 2 }, "scalar map_values! receiver"
    assert_equal 6, scalar.item, "scalar map_values! value"
    empty = Tensor.zeros(shape: [2, 0], dtype: "int8")
    invoked = false
    assert_equal empty, empty.map_values! { invoked = true; 9 }, "empty map_values! receiver"
    assert_equal false, invoked, "empty map_values! does not invoke block"
    assert_equal [[], []], empty.to_a, "empty map_values! shape remains intact"
  end

  def test_map_values_bang_rejects_mutation_before_yield_and_commits_atomically
    frozen = Tensor.array([1, 2], dtype: "int8").freeze
    yielded = false
    assert_raises(FrozenError, "frozen Tensor rejected before yielding") do
      frozen.map_values! { yielded = true; 3 }
    end
    assert_equal false, yielded, "frozen guard precedes block"
    base = Tensor.array([[1, 2], [3, 4]], dtype: "int8")
    readonly = base.permute(1, 0)
    yielded = false
    assert_raises(FrozenError, "view rejected before yielding") do
      readonly.map_values! { yielded = true; 3 }
    end
    assert_equal false, yielded, "view guard precedes block"
    assert_equal [[1, 2], [3, 4]], base.to_a, "view rejection does not alter base"

    tensor = Tensor.array([1, 2, 3], dtype: "int8")
    observed = tensor.slice(axis: 0, start: 0, length: 3)
    assert_raises(RangeError, "integer overflow validates before any commit") do
      tensor.map_values! { |value| value == 3 ? 128 : value + 1 }
    end
    assert_equal [1, 2, 3], tensor.to_a, "invalid numeric value leaves receiver unchanged"
    assert_equal [1, 2, 3], observed.to_a, "invalid numeric value leaves shared view unchanged"
    assert_raises(TypeError, "non-numeric result validates before any commit") do
      tensor.map_values! { |value| value == 3 ? :bad : value + 1 }
    end
    assert_equal [1, 2, 3], tensor.to_a, "invalid result does not partially write"
    assert_raises(ArgumentError, "block exception leaves original intact") do
      tensor.map_values! { |value| raise ArgumentError, "stop" if value == 3; value + 1 }
    end
    assert_equal [1, 2, 3], tensor.to_a, "block failure does not partially write"
    tensor.map_values! { |value| value + Rational(1, 2) }
    assert_equal [1, 2, 3], tensor.to_a, "integer dtype applies native cast rules"
    floating = Tensor.from_array([1.0, 2.0], "float32")
    floating.map_values! { |value| value / 2 }
    assert_equal [0.5, 1.0], floating.to_a, "float dtype preserves float assignment"
  end

  def test_map_values_bang_range_origin_and_revalidation_after_callbacks
    range_tensor = Tensor[0..6]
    assert_equal [0.0, 2.0, 4.0, 6.0], range_tensor.step(2).to_a,
                 "range-based step exists before mutation"
    assert_equal range_tensor, range_tensor.map_values! { |value| value + 1 },
                 "range-derived receiver updated"
    assert_raises(ArgumentError, "range origin invalidated after successful mutation") do
      range_tensor.step(2)
    end
    derived = Tensor[0..3, dtype: :int8]
    assert_raises(RangeError, "invalid mapping retains range origin") do
      derived.map_values! { |value| value == 3 ? 500 : value }
    end
    assert_equal [0, 2], derived.step(2).to_a,
                 "failed map retains original Range-based step behavior"
    mutable = Tensor.from_array([1.0, 2.0], "float64")
    assert_raises(FrozenError, "freeze during mapping rechecked before commit") do
      mutable.map_values! { |value| mutable.freeze if value == 2; value + 1 }
    end
    assert_equal [1.0, 2.0], mutable.to_a, "late freeze prevents commit"
    assert_equal [0.0, 1.0, 2.0, 3.0], derived.to_a,
                 "other untouched Range Tensor retains values"
  end

  def test_reverse_outer_axis_reverse_each_flat_and_dig
    tensor = Tensor.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
    reversed = tensor.reverse
    assert_equal [[[5.0, 6.0], [7.0, 8.0]], [[1.0, 2.0], [3.0, 4.0]]],
                 reversed.to_a, "reverse changes outer axis, not all flat elements"
    reversed[0, 0, 0] = 9
    assert_equal 5.0, tensor[1, 0, 0], "reverse is independent dense copy"
    assert_equal [8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
                 tensor.reverse_each.to_a, "reverse_each enumerates flat backwards"
    flat = []
    assert_equal tensor, tensor.reverse_each { |value| flat << value },
                 "reverse_each block returns receiver"
    assert_equal 8.0, flat.first, "reverse_each first yielded scalar"
    assert_equal 8.0, tensor.dig(-1, -1, -1), "dig complete negative coordinates"
    assert_equal nil, tensor.dig(2, 0, 0), "dig out of bounds returns nil"
    assert_raises(ArgumentError, "dig partial coordinates rejected") { tensor.dig(0, 0) }
    assert_raises(TypeError, "dig noninteger coordinate rejected") { tensor.dig(0, 0, "1") }
    assert_equal 7.0, Tensor.scalar(7.0).dig, "scalar dig with zero coordinates"
    assert_equal 5.0, Tensor.scalar(5.0).reverse.item, "reverse copies scalar"
    assert_equal [2.0, 1.0], Tensor.array([1, 2]).reverse.to_a,
                 "rank-one reverse matches Array behavior"
    assert_equal [[], []], Tensor.zeros(shape: [2, 0]).reverse.to_a,
                 "zero trailing axis reverse preserves empty shape"
  end
end

methods = TensorArrayCompatTests.singleton_methods.grep(/^test_/).sort
failures = []
methods.each do |name|
  begin
    TensorArrayCompatTests.public_send(name)
    puts "#{name}: OK"
  rescue StandardError => error
    failures << name
    warn "#{name}: FAILED (#{error.class}: #{error.message})"
  end
end
abort "#{failures.size} of #{methods.size} Array compatibility tests failed" unless failures.empty?
puts "All #{methods.size} Array compatibility tests passed."
