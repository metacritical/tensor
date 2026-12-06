#include <tensor_api.h>
#include <limits.h>

static const tensor_rb_api_v1 *tensor_api;

static VALUE example_construct(VALUE module) {
    const size_t shape[] = {2, 3};
    const float values[] = {1, 2, 3, 4, 5, 6};
    return tensor_api->from_bytes(TENSOR_RB_FLOAT32, 2, shape, values, sizeof(values));
}

static VALUE example_bytes(VALUE module, VALUE tensor) {
    size_t bytes = tensor_api->byte_size(tensor);
    if (bytes > LONG_MAX) rb_raise(rb_eRangeError, "Tensor too large for a Ruby string");
    VALUE result = rb_str_new(NULL, (long)bytes);
    tensor_api->copy_bytes(tensor, RSTRING_PTR(result), bytes);
    RB_GC_GUARD(tensor);
    return result;
}

static VALUE example_dimension(VALUE module, VALUE tensor, VALUE axis) {
    return SIZET2NUM(tensor_api->dimension(tensor, NUM2SIZET(axis)));
}

static VALUE example_tensor_p(VALUE module, VALUE object) {
    return tensor_api->is_tensor(object) ? Qtrue : Qfalse;
}

static VALUE example_metadata(VALUE module, VALUE tensor) {
    return rb_ary_new_from_args(4, INT2NUM(tensor_api->dtype(tensor)),
                                SIZET2NUM(tensor_api->rank(tensor)),
                                SIZET2NUM(tensor_api->length(tensor)),
                                SIZET2NUM(tensor_api->byte_size(tensor)));
}

static VALUE example_empty(VALUE module) {
    const size_t shape[] = {0, 3};
    return tensor_api->zeros(TENSOR_RB_INT16, 2, shape);
}

static VALUE example_short_source(VALUE module) {
    const size_t shape[] = {2};
    const float values[] = {1};
    return tensor_api->from_bytes(TENSOR_RB_FLOAT32, 1, shape, values, sizeof(values));
}

static VALUE example_short_destination(VALUE module, VALUE tensor) {
    float destination = 0;
    tensor_api->copy_bytes(tensor, &destination, sizeof(destination));
    return DBL2NUM(destination);
}

void Init_tensor_api_example(void) {
    tensor_api = tensor_rb_load_api();
    VALUE module = rb_define_module("TensorAPIExample");
    rb_define_singleton_method(module, "construct", example_construct, 0);
    rb_define_singleton_method(module, "bytes", example_bytes, 1);
    rb_define_singleton_method(module, "dimension", example_dimension, 2);
    rb_define_singleton_method(module, "tensor?", example_tensor_p, 1);
    rb_define_singleton_method(module, "metadata", example_metadata, 1);
    rb_define_singleton_method(module, "empty", example_empty, 0);
    rb_define_singleton_method(module, "short_source", example_short_source, 0);
    rb_define_singleton_method(module, "short_destination", example_short_destination, 1);
}
