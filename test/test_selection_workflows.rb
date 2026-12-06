# Reproducible data-selection workflow, with train-only threshold learning.
# Requires a freshly rebuilt native extension providing Tensor#ge and Tensor.where.
require_relative "../lib/tensor"

module TensorSelectionWorkflowTests
  module_function

  def equal(expected, actual, context)
    raise "#{context}: expected #{expected.inspect}, got #{actual.inspect}" unless expected == actual
  end

  def test_seeded_holdout_classification
    # Independent Ruby RNG; no global srand or implicit random split in Tensor.
    permutation = (0...12).to_a.shuffle(random: Random.new(2025))
    equal [10, 5, 1, 7, 11, 6, 0, 4, 9, 3, 8, 2], permutation, "repeatable shuffle"
    train_ids = permutation.first(8)
    test_ids = permutation.drop(8)
    equal [], train_ids & test_ids, "strictly disjoint holdout"

    features = Tensor.array([-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6], dtype: :float64)
    labels = Tensor.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype: :int8)
    x_train = features.gather(train_ids, axis: 0)
    y_train = labels.gather(train_ids, axis: 0)
    x_test = features.gather(test_ids, axis: 0)
    y_test = labels.gather(test_ids, axis: 0)
    equal train_ids.map { |index| features[index] }, x_train.to_a, "training gather order"
    equal test_ids.map { |index| labels[index] }, y_test.to_a, "holdout gather order"

    # Fit a threshold using only training labels and training feature values.
    negative_rows = (0...y_train.size).select { |row| y_train[row] == 0 }
    positive_rows = (0...y_train.size).select { |row| y_train[row] == 1 }
    raise "both classes required in training partition" if negative_rows.empty? || positive_rows.empty?
    largest_negative = x_train.gather(negative_rows, axis: 0).max
    smallest_positive = x_train.gather(positive_rows, axis: 0).min
    threshold = (largest_negative + smallest_positive) / 2.0
    raise "classes not separated by training threshold" unless largest_negative < threshold && threshold < smallest_positive

    # Named comparison creates a mask; Tensor.where selects scalar class values.
    mask = x_test.ge(threshold)
    predictions = Tensor.where(mask, 1, 0)
    equal x_test.shape, mask.shape, "mask shape"
    equal x_test.shape, predictions.shape, "prediction shape"
    actual = predictions.to_a.map(&:to_i)
    truth = y_test.to_a.map(&:to_i)
    equal truth, actual, "held-out predictions"
    correct = actual.zip(truth).count { |prediction, label| prediction == label }
    equal [truth.length, truth.length], [correct, y_test.size], "perfect tiny holdout accuracy"
  end
end

methods = TensorSelectionWorkflowTests.singleton_methods.grep(/^test_/).sort
methods.each { |method| TensorSelectionWorkflowTests.public_send(method); puts "#{method}: OK" }
puts "All #{methods.length} selection workflow tests passed."
