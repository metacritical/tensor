#include <ruby.h>
#include "include/tensor_api.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <limits.h>
#include <stdbool.h>

#if defined(TENSOR_ACCELERATE)
#include <Accelerate/Accelerate.h>
#elif defined(TENSOR_OPENBLAS)
#include <cblas.h>
#endif

#ifdef TENSOR_ANE
#include "tensor_ane.h"
#endif

#ifdef TENSOR_METAL
#include "tensor_metal.h"
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

// Define data types
typedef enum {
    DTYPE_FLOAT64,
    DTYPE_FLOAT32,
    DTYPE_INT16,
    DTYPE_INT8
} DataType;

// Storage references are managed under the GVL. Views never own a second buffer.
typedef struct {
    void *data;
    size_t bytes;
    size_t references;
} TensorStorage;

// Shape/strides/offset are per tensor; offset and strides use element units.
typedef struct {
    size_t count;       // Checked product of dims; authoritative element count
    TensorStorage *storage;
    size_t *strides;
    size_t offset;
    bool readonly_view;
    bool contiguous;
    DataType dtype;     // Data type of the tensor
    size_t rank;        // Tensor rank (2 for matrices)
    size_t *dims;       // Dimensions array of length rank for initialized tensors
} Matrix;

static Matrix *tensor_new_with_shape(size_t rank, const size_t *dims, DataType dtype);

static size_t tensor_dtype_size(DataType dtype) {
    switch (dtype) {
        case DTYPE_FLOAT64: return sizeof(double);
        case DTYPE_FLOAT32: return sizeof(float);
        case DTYPE_INT16: return sizeof(int16_t);
        case DTYPE_INT8: return sizeof(int8_t);
        default: rb_raise(rb_eArgError, "Unsupported data type");
    }
}

static void tensor_require_matrix(const Matrix *tensor, const char *operation) {
    if (tensor->rank != 2) {
        rb_raise(rb_eArgError, "%s requires a rank-2 tensor", operation);
    }
}

static void matrix_free(void *pointer);
static size_t tensor_memory_size(const void *pointer);
static const rb_data_type_t tensor_data_type = {
    .wrap_struct_name = "Tensor",
    .function = { .dfree = matrix_free, .dsize = tensor_memory_size },
    .flags = RUBY_TYPED_FREE_IMMEDIATELY
};

static Matrix *tensor_get(VALUE object) {
    Matrix *tensor;
    TypedData_Get_Struct(object, Matrix, &tensor_data_type, tensor);
    if (!tensor || !tensor->storage) {
        rb_raise(rb_eArgError, "Tensor is not initialized");
    }
    return tensor;
}

typedef struct {
    VALUE klass;
    Matrix *tensor;
} TensorWrap;

static VALUE tensor_wrap_protected(VALUE context) {
    TensorWrap *wrapper = (TensorWrap *)context;
    return TypedData_Wrap_Struct(wrapper->klass, &tensor_data_type, wrapper->tensor);
}

static VALUE tensor_wrap(VALUE klass, Matrix *tensor) {
    TensorWrap wrapper = { klass, tensor };
    int state = 0;
    VALUE object = rb_protect(tensor_wrap_protected, (VALUE)&wrapper, &state);
    if (state) {
        matrix_free(tensor);
        rb_jump_tag(state);
    }
    return object;
}

static size_t tensor_dimension(VALUE value) {
    if (!RB_INTEGER_TYPE_P(value)) rb_raise(rb_eTypeError, "Dimensions must be Integers");
    long dimension = NUM2LONG(value);
    if (dimension < 0) rb_raise(rb_eArgError, "Dimensions must be nonnegative");
    return (size_t)dimension;
}

static size_t tensor_shape_count(size_t rank, const size_t *dims) {
    if (rank > 64) rb_raise(rb_eArgError, "Tensor rank must not exceed 64");
    bool empty = false;
    for (size_t axis = 0; axis < rank; axis++) {
        if (dims[axis] > LONG_MAX) rb_raise(rb_eRangeError, "Dimension does not fit a Ruby index");
        empty |= dims[axis] == 0;
    }
    if (empty) return 0;
    size_t count = 1;
    for (size_t axis = 0; axis < rank; axis++) {
        if (count > SIZE_MAX / dims[axis]) rb_raise(rb_eRangeError, "Tensor element count is too large");
        count *= dims[axis];
    }
    return count;
}

static size_t tensor_checked_count(size_t rank, const size_t *dims, DataType dtype) {
    size_t count = tensor_shape_count(rank, dims);
    size_t overhead = sizeof(Matrix) + sizeof(TensorStorage) + 2 * rank * sizeof(size_t);
    if (count > ((size_t)SSIZE_MAX - overhead) / tensor_dtype_size(dtype)) {
        rb_raise(rb_eRangeError, "Tensor byte size is too large");
    }
    return count;
}

// Compute total number of elements in a tensor
static size_t tensor_numel(const Matrix *tensor) {
    return tensor->count;
}

// Compute row-major strides for each dimension
static void tensor_compute_strides(const Matrix *tensor, size_t *strides_out) {
    // No physical indexing is possible for an empty array. All-zero strides
    // avoid multiplying irrelevant dimensions even when their product is huge.
    size_t stride = tensor->count == 0 ? 0 : 1;
    for (size_t axis = tensor->rank; axis-- > 0;) {
        strides_out[axis] = stride;
        stride *= tensor->dims[axis];
    }
}

static size_t tensor_physical_index(const Matrix *tensor, size_t logical_index) {
    if (tensor->contiguous) return tensor->offset + logical_index;
    size_t physical = tensor->offset;
    for (size_t axis = tensor->rank; axis-- > 0;) {
        physical += (logical_index % tensor->dims[axis]) * tensor->strides[axis];
        logical_index /= tensor->dims[axis];
    }
    return physical;
}

static bool tensor_check_contiguous_layout(const Matrix *tensor) {
    if (tensor->count == 0) return true;
    size_t expected = 1;
    for (size_t axis = tensor->rank; axis-- > 0;) {
        if (tensor->dims[axis] > 1 && tensor->strides[axis] != expected) return false;
        expected *= tensor->dims[axis];
    }
    return true;
}

static void tensor_check_writable(VALUE object, const Matrix *tensor) {
    rb_check_frozen(object);
    if (tensor->readonly_view) rb_raise(rb_eFrozenError, "Tensor view is read-only; use dup for writable storage");
}

static void tensor_copy_logical_to_buffer(void *destination, const Matrix *source) {
    if (source->count == 0) return;
    size_t item_size = tensor_dtype_size(source->dtype);
    if (source->contiguous) {
        memcpy(destination, (const char *)source->storage->data + source->offset * item_size,
               source->count * item_size);
        return;
    }
    for (size_t index = 0; index < source->count; index++) {
        memcpy((char *)destination + index * item_size,
               (const char *)source->storage->data + tensor_physical_index(source, index) * item_size, item_size);
    }
}

static void tensor_copy_logical(Matrix *destination, const Matrix *source) {
    tensor_copy_logical_to_buffer(destination->storage->data, source);
}

// Read a scalar value at a given flat index
static VALUE tensor_value_at(const Matrix *tensor, size_t index) {
    index = tensor_physical_index(tensor, index);
    if (tensor->dtype == DTYPE_FLOAT64) {
        return DBL2NUM(((double *)tensor->storage->data)[index]);
    } else if (tensor->dtype == DTYPE_FLOAT32) {
        return DBL2NUM((double)((float *)tensor->storage->data)[index]);
    } else if (tensor->dtype == DTYPE_INT16) {
        return INT2NUM(((int16_t *)tensor->storage->data)[index]);
    } else if (tensor->dtype == DTYPE_INT8) {
        return INT2NUM(((int8_t *)tensor->storage->data)[index]);
    } else {
        rb_raise(rb_eArgError, "Unsupported data type in tensor_value_at");
    }
}

static double tensor_number_at_physical(const Matrix *tensor, size_t index) {
    switch (tensor->dtype) {
        case DTYPE_FLOAT64: return ((double *)tensor->storage->data)[index];
        case DTYPE_FLOAT32: return ((float *)tensor->storage->data)[index];
        case DTYPE_INT16: return ((int16_t *)tensor->storage->data)[index];
        case DTYPE_INT8: return ((int8_t *)tensor->storage->data)[index];
        default: return NAN; // All initialized storage has a known dtype.
    }
}

static double tensor_number_at(const Matrix *tensor, size_t index) {
    return tensor_number_at_physical(tensor, tensor_physical_index(tensor, index));
}

static void tensor_check_integer_cast(double value, DataType dtype) {
    double minimum = dtype == DTYPE_INT8 ? INT8_MIN : INT16_MIN;
    double maximum = dtype == DTYPE_INT8 ? INT8_MAX : INT16_MAX;
    if (!isfinite(value) || trunc(value) < minimum || trunc(value) > maximum) {
        rb_raise(rb_eRangeError, "Value does not fit the destination integer dtype");
    }
}

static void tensor_store_number(Matrix *tensor, size_t index, double value) {
    index = tensor_physical_index(tensor, index);
    switch (tensor->dtype) {
        case DTYPE_FLOAT64: ((double *)tensor->storage->data)[index] = value; break;
        case DTYPE_FLOAT32: ((float *)tensor->storage->data)[index] = (float)value; break;
        case DTYPE_INT16: ((int16_t *)tensor->storage->data)[index] = (int16_t)value; break;
        case DTYPE_INT8: ((int8_t *)tensor->storage->data)[index] = (int8_t)value; break;
    }
}

static void tensor_set_value_at(Matrix *tensor, size_t index, VALUE value) {
    double number;
    if (tensor->dtype == DTYPE_INT16 || tensor->dtype == DTYPE_INT8) {
        number = NUM2INT(value);
        tensor_check_integer_cast(number, tensor->dtype);
    } else {
        number = NUM2DBL(value);
    }
    tensor_store_number(tensor, index, number);
}

// Get number of available threads
static size_t get_num_threads() {
    #ifdef _OPENMP
        return omp_get_max_threads(); // Default to max threads
    #else
        return 1; // OpenMP pragmas are ignored in a serial build
    #endif
}

// Function to allocate a new Matrix
Matrix *matrix_new(size_t rows, size_t cols, DataType dtype) {
    size_t dims[] = { rows, cols };
    return tensor_new_with_shape(2, dims, dtype);
}

static size_t tensor_metadata_size(const Matrix *tensor) {
    return sizeof(Matrix) + (tensor->dims ? 2 * tensor->rank * sizeof(size_t) : 0);
}

static size_t tensor_storage_memory_size(const TensorStorage *storage) {
    return sizeof(TensorStorage) + (storage->bytes == 0 ? 1 : storage->bytes);
}

static size_t tensor_memory_size(const void *pointer) {
    const Matrix *tensor = pointer;
    if (!tensor) return 0;
    // Attribute storage to unique owners only. Shared payload remains tracked
    // by rb_gc_adjust_memory_usage until its last reference is released.
    size_t bytes = tensor_metadata_size(tensor);
    if (tensor->storage && tensor->storage->references == 1) bytes += tensor_storage_memory_size(tensor->storage);
    return bytes;
}

static void matrix_free(void *pointer) {
    Matrix *tensor = pointer;
    if (!tensor) return;
    rb_gc_adjust_memory_usage(-((ssize_t)tensor_metadata_size(tensor)));
    if (tensor->storage && --tensor->storage->references == 0) {
        rb_gc_adjust_memory_usage(-((ssize_t)(tensor_storage_memory_size(tensor->storage))));
        free(tensor->storage->data);
        free(tensor->storage);
    }
    free(tensor->strides);
    free(tensor->dims);
    free(tensor);
}

typedef enum { DEVICE_CPU, DEVICE_METAL, DEVICE_ANE } TensorDevice;

static VALUE device_cpu, device_metal, device_mps, device_ane;
static ID tensor_device_scope_key;

static TensorDevice tensor_device_enum(VALUE name) {
    if (name == device_cpu) return DEVICE_CPU;
    if (name == device_metal || name == device_mps) return DEVICE_METAL;
    if (name == device_ane) return DEVICE_ANE;
    rb_raise(rb_eArgError, "device must be :cpu, :metal (:mps), or :ane");
}

static bool tensor_device_supported(TensorDevice device) {
    switch (device) {
        case DEVICE_CPU: return true;
        case DEVICE_METAL:
#ifdef TENSOR_METAL
            return tensor_metal_available();
#else
            return false;
#endif
        case DEVICE_ANE:
#ifdef TENSOR_ANE
            return tensor_ane_available();
#else
            return false;
#endif
    }
    return false;
}

static VALUE tensor_device_symbol(TensorDevice device) {
    switch (device) {
        case DEVICE_CPU: return device_cpu;
        case DEVICE_METAL: return device_metal;
        case DEVICE_ANE: return device_ane;
    }
    return Qnil;
}

static void tensor_require_device(TensorDevice device) {
    if (!tensor_device_supported(device)) {
        rb_raise(rb_eRuntimeError, "Tensor device %"PRIsVALUE" is unavailable; select :cpu or check the build and hardware",
                 tensor_device_symbol(device));
    }
}

static VALUE rb_tensor_device(VALUE klass) {
    VALUE current = rb_thread_local_aref(rb_thread_current(), tensor_device_scope_key);
    return NIL_P(current) ? device_cpu : current;
}

static VALUE rb_tensor_device_available(VALUE klass, VALUE name) {
    return tensor_device_supported(tensor_device_enum(name)) ? Qtrue : Qfalse;
}

static VALUE rb_tensor_devices(VALUE klass) {
    VALUE available = rb_ary_new_from_args(1, device_cpu);
    if (tensor_device_supported(DEVICE_METAL)) rb_ary_push(available, device_metal);
    if (tensor_device_supported(DEVICE_ANE)) rb_ary_push(available, device_ane);
    return available;
}

static VALUE tensor_yield_device(VALUE name) {
    return rb_yield(name);
}

static VALUE tensor_restore_device(VALUE previous) {
    rb_thread_local_aset(rb_thread_current(), tensor_device_scope_key, previous);
    return Qnil;
}

static VALUE rb_tensor_with_device(VALUE klass, VALUE name) {
    if (!rb_block_given_p()) rb_raise(rb_eArgError, "with_device requires a block");
    TensorDevice device = tensor_device_enum(name);
    tensor_require_device(device);
    VALUE thread = rb_thread_current();
    VALUE previous = rb_thread_local_aref(thread, tensor_device_scope_key);
    VALUE selected = tensor_device_symbol(device);
    rb_thread_local_aset(thread, tensor_device_scope_key, selected);
    return rb_ensure(tensor_yield_device, selected, tensor_restore_device, previous);
}

static const char *tensor_accelerator_matmul(TensorDevice device, const Matrix *a,
                                             const Matrix *b, Matrix *result) {
#ifdef TENSOR_METAL
    if (device == DEVICE_METAL) {
        return tensor_metal_matmul(a->storage->data, b->storage->data, result->storage->data,
                                   a->dims[0], a->dims[1], b->dims[1]);
    }
#endif
#ifdef TENSOR_ANE
    if (device == DEVICE_ANE) {
        return tensor_ane_matmul(a->storage->data, b->storage->data, result->storage->data,
                                 a->dims[0], a->dims[1], b->dims[1]);
    }
#endif
    return "Requested Tensor accelerator was not built";
}

// Matrix multiplication with CPU BLAS or the portable OpenMP/scalar kernel.
static Matrix *matrix_multiply(const Matrix *a, const Matrix *b, TensorDevice device) {
    if (a->rank != 2 || b->rank != 2) {
        rb_raise(rb_eArgError, "matmul requires two rank-2 tensors");
    }
    if (a->dims[1] != b->dims[0] || a->dtype != b->dtype) {
        rb_raise(rb_eArgError, "Incompatible matrix dimensions or data types");
    }

    if (a->dtype != DTYPE_FLOAT64 && a->dtype != DTYPE_FLOAT32) {
        rb_raise(rb_eArgError, "matrix_multiply supports only float32/float64 matrices");
    }

    if (device == DEVICE_METAL && a->dtype != DTYPE_FLOAT32) {
        rb_raise(rb_eArgError, "Metal matmul requires float32 tensors; use dtype: :float32 or device: :cpu");
    }
    if (device == DEVICE_ANE && a->dtype != DTYPE_FLOAT32) {
        rb_raise(rb_eRuntimeError, "ANE matmul requires float32 tensors (float16 computation)");
    }
    bool empty = a->count == 0 || b->count == 0;
    if (device == DEVICE_ANE && empty) rb_raise(rb_eRuntimeError, "ANE matmul requires nonempty operands; use device: :cpu");
    Matrix *result = matrix_new(a->dims[0], b->dims[1], a->dtype);
    if (empty) return result; // A zero inner dimension yields a zero-filled result.
    if (device != DEVICE_CPU) {
        const char *error = tensor_accelerator_matmul(device, a, b, result);
        if (!error) return result;
        matrix_free(result);
        rb_raise(rb_eRuntimeError, "%s", error);
    }
#if defined(TENSOR_ACCELERATE) || defined(TENSOR_OPENBLAS)
    if (a->dims[0] <= INT_MAX && a->dims[1] <= INT_MAX && b->dims[1] <= INT_MAX) {
        int rows = (int)a->dims[0], inner = (int)a->dims[1], columns = (int)b->dims[1];
        if (a->dtype == DTYPE_FLOAT64) {
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, columns, inner,
                        1.0, a->storage->data, inner, b->storage->data, columns, 0.0, result->storage->data, columns);
        } else {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, columns, inner,
                        1.0f, a->storage->data, inner, b->storage->data, columns, 0.0f, result->storage->data, columns);
        }
        return result;
    }
#endif
    size_t num_threads = get_num_threads();

    if (a->dtype == DTYPE_FLOAT64) {
        #pragma omp parallel for schedule(dynamic) collapse(2) num_threads(num_threads)
        for (size_t i = 0; i < a->dims[0]; i++) {
            for (size_t j = 0; j < b->dims[1]; j++) {
                double sum = 0.0;
                for (size_t k = 0; k < a->dims[1]; k++) {
                    sum += ((double *)a->storage->data)[i * a->dims[1] + k] *
                           ((double *)b->storage->data)[k * b->dims[1] + j];
                }
                ((double *)result->storage->data)[i * result->dims[1] + j] = sum;
            }
        }
    } else { // DTYPE_FLOAT32
        #pragma omp parallel for schedule(dynamic) collapse(2) num_threads(num_threads)
        for (size_t i = 0; i < a->dims[0]; i++) {
            for (size_t j = 0; j < b->dims[1]; j++) {
                float sum = 0.0f;
                for (size_t k = 0; k < a->dims[1]; k++) {
                    sum += ((float *)a->storage->data)[i * a->dims[1] + k] *
                           ((float *)b->storage->data)[k * b->dims[1] + j];
                }
                ((float *)result->storage->data)[i * result->dims[1] + j] = sum;
            }
        }
    }
    return result;
}

// ReLU activation with OpenMP
void matrix_relu(Matrix *matrix) {
    size_t size = tensor_numel(matrix);
    size_t num_threads = get_num_threads();

    if (matrix->dtype != DTYPE_FLOAT64 && matrix->dtype != DTYPE_FLOAT32) {
        rb_raise(rb_eArgError, "relu supports only float32/float64 matrices");
    }

    if (matrix->dtype == DTYPE_FLOAT64) {
        double *data = (double *)matrix->storage->data;
        #pragma omp parallel for schedule(dynamic) num_threads(num_threads)
        for (size_t i = 0; i < size; i++) {
            data[i] = data[i] > 0 ? data[i] : 0;
        }
    } else { // DTYPE_FLOAT32
        float *data = (float *)matrix->storage->data;
        #pragma omp parallel for schedule(dynamic) num_threads(num_threads)
        for (size_t i = 0; i < size; i++) {
            data[i] = data[i] > 0 ? data[i] : 0;
        }
    }
}

// ReLU gradient with OpenMP
Matrix *matrix_relu_grad(const Matrix *input) {
    if (input->dtype != DTYPE_FLOAT64 && input->dtype != DTYPE_FLOAT32) {
        rb_raise(rb_eArgError, "relu_grad supports only float32/float64 matrices");
    }

    Matrix *output = tensor_new_with_shape(input->rank, input->dims, input->dtype);
    size_t size = tensor_numel(input);
    size_t num_threads = get_num_threads();

    if (input->dtype == DTYPE_FLOAT64) {
        double *in_data = (double *)input->storage->data;
        double *out_data = (double *)output->storage->data;
        #pragma omp parallel for schedule(dynamic) num_threads(num_threads)
        for (size_t i = 0; i < size; i++) {
            out_data[i] = in_data[i] > 0 ? 1.0 : 0.0;
        }
    } else { // DTYPE_FLOAT32
        float *in_data = (float *)input->storage->data;
        float *out_data = (float *)output->storage->data;
        #pragma omp parallel for schedule(dynamic) num_threads(num_threads)
        for (size_t i = 0; i < size; i++) {
            out_data[i] = in_data[i] > 0 ? 1.0f : 0.0f;
        }
    }
    return output;
}

// Recursive helper to convert tensor to nested Ruby arrays
static VALUE tensor_to_a_recursive(const Matrix *tensor, size_t depth, size_t base_index, const size_t *strides) {
    size_t dim = tensor->dims[depth];
    VALUE ary = rb_ary_new_capa((long)dim);
    if (depth == tensor->rank - 1) {
        // Last dimension: return scalars
        for (size_t i = 0; i < dim; i++) {
            size_t index = base_index + i * strides[depth];
            rb_ary_push(ary, tensor_value_at(tensor, index));
        }
    } else {
        // Nested arrays
        for (size_t i = 0; i < dim; i++) {
            size_t next_base = base_index + i * strides[depth];
            rb_ary_push(ary, tensor_to_a_recursive(tensor, depth + 1, next_base, strides));
        }
    }
    return ary;
}

// Convert tensor to nested Ruby arrays
VALUE matrix_to_a(const Matrix *matrix) {
    if (matrix->rank == 0) return tensor_value_at(matrix, 0);

    size_t strides[64];
    tensor_compute_strides(matrix, strides);
    VALUE result = tensor_to_a_recursive(matrix, 0, 0, strides);
    return result;
}

// Ruby method bindings
VALUE rb_tensor_class = Qnil;
static ID tensor_source_range_id;

static void tensor_clear_source_range(VALUE tensor) {
    if (!NIL_P(rb_ivar_get(tensor, tensor_source_range_id))) {
        rb_ivar_set(tensor, tensor_source_range_id, Qnil);
    }
}

static DataType tensor_parse_dtype(VALUE value, DataType fallback) {
    if (NIL_P(value)) return fallback;
    if (SYMBOL_P(value)) value = rb_sym2str(value);
    const char *name = StringValueCStr(value);
    if (strcmp(name, "float64") == 0) return DTYPE_FLOAT64;
    if (strcmp(name, "float32") == 0) return DTYPE_FLOAT32;
    if (strcmp(name, "int16") == 0) return DTYPE_INT16;
    if (strcmp(name, "int8") == 0) return DTYPE_INT8;
    rb_raise(rb_eArgError, "Unsupported data type: %s", name);
}

static DataType tensor_keyword_dtype(VALUE options, DataType fallback) {
    if (NIL_P(options)) return fallback;
    ID keys[] = { rb_intern("dtype") };
    VALUE dtype;
    rb_get_kwargs(options, keys, 0, 1, &dtype);
    return dtype == Qundef ? fallback : tensor_parse_dtype(dtype, fallback);
}

VALUE rb_matrix_allocate(VALUE klass) {
    Matrix *tensor = calloc(1, sizeof(Matrix));
    if (!tensor) rb_raise(rb_eNoMemError, "Failed to allocate tensor");
    rb_gc_adjust_memory_usage(sizeof(Matrix));
    return tensor_wrap(klass, tensor);
}

// Commit a fully initialized replacement only after all fallible work succeeds.
static void tensor_replace(Matrix *destination, Matrix *replacement) {
    Matrix previous = *destination;
    *destination = *replacement;
    *replacement = previous;
    matrix_free(replacement);
}

VALUE rb_matrix_initialize(int argc, VALUE *argv, VALUE self) {
    rb_check_frozen(self);
    VALUE rows, cols, kwargs;
    rb_scan_args(argc, argv, "2:", &rows, &cols, &kwargs);
    size_t row_count = tensor_dimension(rows);
    size_t column_count = tensor_dimension(cols);
    DataType dtype = tensor_keyword_dtype(kwargs, DTYPE_FLOAT32);
    Matrix *destination;
    TypedData_Get_Struct(self, Matrix, &tensor_data_type, destination);
    tensor_check_writable(self, destination);
    Matrix *replacement = matrix_new(row_count, column_count, dtype);
    tensor_clear_source_range(self);
    tensor_replace(destination, replacement);
    return self;
}

static VALUE rb_tensor_initialize_copy(VALUE self, VALUE other) {
    if (self == other) return self;
    rb_check_frozen(self);
    Matrix *source = tensor_get(other);
    Matrix *destination;
    TypedData_Get_Struct(self, Matrix, &tensor_data_type, destination);
    tensor_check_writable(self, destination);
    Matrix *replacement = tensor_new_with_shape(source->rank, source->dims, source->dtype);
    tensor_copy_logical(replacement, source);
    if (rb_ivar_get(self, tensor_source_range_id) != rb_ivar_get(other, tensor_source_range_id)) {
        tensor_clear_source_range(self);
    }
    tensor_replace(destination, replacement);
    return self;
}

// Publish a staged fixed-shape map without detaching existing views.
static VALUE rb_tensor_replace_mapped_values(VALUE self, VALUE other) {
    Matrix *destination = tensor_get(self);
    tensor_check_writable(self, destination);
    const Matrix *source = tensor_get(other);
    if (destination->dtype != source->dtype || destination->rank != source->rank ||
        (source->rank && memcmp(destination->dims, source->dims, source->rank * sizeof(size_t)) != 0)) {
        rb_raise(rb_eArgError, "Tensor shape or dtype changed during map_values!");
    }
    if (destination->storage == source->storage) {
        rb_raise(rb_eArgError, "Staged values must use independent storage");
    }
    tensor_clear_source_range(self);
    tensor_copy_logical(destination, source);
    return self;
}

Matrix *matrix_convert_dtype(const Matrix *input, DataType new_dtype) {
    size_t count = tensor_numel(input);
    if (input->dtype != new_dtype && (new_dtype == DTYPE_INT16 || new_dtype == DTYPE_INT8)) {
        for (size_t index = 0; index < count; index++) {
            tensor_check_integer_cast(tensor_number_at(input, index), new_dtype);
        }
    }
    Matrix *result = tensor_new_with_shape(input->rank, input->dims, new_dtype);
    if (input->dtype == new_dtype) {
        tensor_copy_logical(result, input);
    } else {
        for (size_t index = 0; index < count; index++) {
            tensor_store_number(result, index, tensor_number_at(input, index));
        }
    }
    return result;
}

// Existing BLAS/ANE and scalar kernels require zero-offset dense storage.
// Keep materialized Ruby owners rooted at wrapper call sites until work ends.
static VALUE tensor_dense_operand(VALUE object) {
    Matrix *tensor = tensor_get(object);
    if (tensor->offset == 0 && tensor->contiguous) return object;
    VALUE dense = tensor_wrap(rb_tensor_class, matrix_convert_dtype(tensor, tensor->dtype));
    RB_GC_GUARD(object);
    return dense;
}

// Reshape currently copies in logical C order; it never aliases its input.
static VALUE tensor_reshape_copy(VALUE self, size_t rank, const size_t *dims) {
    Matrix *source = tensor_get(self);
    size_t count = tensor_checked_count(rank, dims, source->dtype);
    if (count != source->count) rb_raise(rb_eArgError, "reshape must preserve the element count");
    Matrix *result = tensor_new_with_shape(rank, dims, source->dtype);
    tensor_copy_logical(result, source);
    VALUE owner = tensor_wrap(rb_tensor_class, result);
    RB_GC_GUARD(self);
    return owner;
}

static size_t tensor_reshape_shape(VALUE shape, size_t count, size_t *dims) {
    long rank = RARRAY_LEN(shape);
    if (rank > 64) rb_raise(rb_eArgError, "Tensor rank must not exceed 64");
    long inferred_axis = -1;
    for (long axis = 0; axis < rank; axis++) {
        VALUE value = rb_ary_entry(shape, axis);
        if (!RB_INTEGER_TYPE_P(value)) rb_raise(rb_eTypeError, "reshape dimensions must be integers");
        long dimension = NUM2LONG(value);
        if (dimension == -1) {
            if (inferred_axis != -1) rb_raise(rb_eArgError, "Only one reshape dimension may be inferred");
            inferred_axis = axis;
            dims[axis] = 1;
        } else {
            if (dimension < 0) rb_raise(rb_eArgError, "reshape dimensions must be nonnegative or -1");
            dims[axis] = (size_t)dimension;
        }
    }
    if (inferred_axis >= 0) {
        size_t known_count = tensor_shape_count((size_t)rank, dims);
        if (known_count == 0) rb_raise(rb_eArgError, "Cannot infer a dimension when another dimension is zero");
        if (count % known_count != 0) {
            rb_raise(rb_eArgError, "reshape dimensions do not divide the element count");
        }
        if (count / known_count > LONG_MAX) rb_raise(rb_eRangeError, "Inferred dimension is too large");
        dims[inferred_axis] = count / known_count;
    }
    return (size_t)rank;
}

static VALUE rb_tensor_reshape(int argc, VALUE *argv, VALUE self) {
    Matrix *source = tensor_get(self);
    if (argc < 1 || argc > 64) rb_raise(rb_eArgError, "reshape expects 1 to 64 dimensions or a shape array");
    VALUE shape = argc == 1 && RB_TYPE_P(argv[0], T_ARRAY) ? argv[0] : rb_ary_new_from_values(argc, argv);
    size_t dims[64];
    size_t rank = tensor_reshape_shape(shape, source->count, dims);
    VALUE result = tensor_reshape_copy(self, rank, dims);
    RB_GC_GUARD(shape);
    return result;
}

static VALUE rb_tensor_flatten(VALUE self) {
    Matrix *source = tensor_get(self);
    if (source->count > LONG_MAX) rb_raise(rb_eRangeError, "Flattened dimension is too large");
    size_t dims[] = { source->count };
    return tensor_reshape_copy(self, 1, dims);
}

static Matrix *tensor_new_view(const Matrix *source, size_t rank, const size_t *dims, const size_t *strides, size_t offset) {
    size_t count = tensor_checked_count(rank, dims, source->dtype);
    if (count == 0) {
        offset = 0; // No element is addressable, including a slice at the end.
    } else {
        size_t capacity = source->storage->bytes / tensor_dtype_size(source->dtype);
        size_t last = offset;
        if (last >= capacity) rb_raise(rb_eArgError, "View offset exceeds storage");
        for (size_t axis = 0; axis < rank; axis++) {
            size_t steps = dims[axis] - 1;
            if (steps != 0 && strides[axis] > (capacity - 1 - last) / steps) {
                rb_raise(rb_eArgError, "View exceeds storage bounds");
            }
            last += steps * strides[axis];
        }
    }
    if (source->storage->references == SIZE_MAX) rb_raise(rb_eRangeError, "Too many storage references");
    Matrix *view = calloc(1, sizeof(Matrix));
    if (!view) rb_raise(rb_eNoMemError, "Failed to allocate view");
    view->dims = rank ? malloc(rank * sizeof(size_t)) : NULL;
    view->strides = rank ? malloc(rank * sizeof(size_t)) : NULL;
    if (rank && (!view->dims || !view->strides)) {
        free(view->dims);
        free(view->strides);
        free(view);
        rb_raise(rb_eNoMemError, "Failed to allocate view metadata");
    }
    view->rank = rank;
    view->count = count;
    view->dtype = source->dtype;
    view->offset = offset;
    view->readonly_view = true;
    view->storage = source->storage;
    if (rank) {
        memcpy(view->dims, dims, rank * sizeof(size_t));
        if (count == 0) tensor_compute_strides(view, view->strides);
        else memcpy(view->strides, strides, rank * sizeof(size_t));
    }
    view->contiguous = tensor_check_contiguous_layout(view);
    view->storage->references++;
    rb_gc_adjust_memory_usage((ssize_t)tensor_metadata_size(view));
    return view;
}

static long tensor_axis(VALUE value, size_t rank) {
    if (!RB_INTEGER_TYPE_P(value)) rb_raise(rb_eTypeError, "Axis must be an Integer");
    long axis = NUM2LONG(value);
    if (axis < 0) axis += (long)rank;
    if (axis < 0 || (size_t)axis >= rank) rb_raise(rb_eArgError, "Axis out of bounds");
    return axis;
}

static VALUE rb_tensor_permute(int argc, VALUE *argv, VALUE self) {
    Matrix *source = tensor_get(self);
    if (argc < 1 || argc > 64) rb_raise(rb_eArgError, "Provide a permutation of every axis");
    VALUE axes = argc == 1 && RB_TYPE_P(argv[0], T_ARRAY) ? argv[0] : rb_ary_new_from_values(argc, argv);
    if ((size_t)RARRAY_LEN(axes) != source->rank) rb_raise(rb_eArgError, "Provide a permutation of every axis");
    size_t dims[64], strides[64];
    bool seen[64] = {false};
    for (size_t index = 0; index < source->rank; index++) {
        long axis = tensor_axis(rb_ary_entry(axes, (long)index), source->rank);
        if (seen[axis]) rb_raise(rb_eArgError, "Permutation axes must be unique");
        seen[axis] = true;
        dims[index] = source->dims[axis];
        strides[index] = source->strides[axis];
    }
    VALUE view = tensor_wrap(rb_tensor_class, tensor_new_view(source, source->rank, dims, strides, source->offset));
    RB_GC_GUARD(axes);
    RB_GC_GUARD(self);
    return view;
}

static VALUE rb_tensor_slice(int argc, VALUE *argv, VALUE self) {
    Matrix *source = tensor_get(self);
    VALUE options;
    rb_scan_args(argc, argv, "0:", &options);
    if (NIL_P(options)) rb_raise(rb_eArgError, "slice requires axis:, start:, length:");
    ID keys[] = { rb_intern("axis"), rb_intern("start"), rb_intern("length") };
    VALUE values[3];
    rb_get_kwargs(options, keys, 3, 0, values);
    long axis = tensor_axis(values[0], source->rank);
    if (!RB_INTEGER_TYPE_P(values[1]) || !RB_INTEGER_TYPE_P(values[2])) rb_raise(rb_eTypeError, "Slice start and length must be Integers");
    long start = NUM2LONG(values[1]);
    long length = NUM2LONG(values[2]);
    if (start < 0) start += (long)source->dims[axis];
    if (start < 0 || (size_t)start > source->dims[axis] || length < 0 || (size_t)length > source->dims[axis] - (size_t)start) {
        rb_raise(rb_eArgError, "Slice lies outside the axis or has negative length");
    }
    size_t dims[64];
    memcpy(dims, source->dims, source->rank * sizeof(size_t));
    dims[axis] = (size_t)length;
    size_t offset = source->count && length ? source->offset + (size_t)start * source->strides[axis] : 0;
    VALUE view = tensor_wrap(rb_tensor_class, tensor_new_view(source, source->rank, dims, source->strides, offset));
    RB_GC_GUARD(self);
    return view;
}

static size_t tensor_axis_coordinate(VALUE value, size_t extent) {
    if (!RB_INTEGER_TYPE_P(value)) rb_raise(rb_eTypeError, "Tensor indices must be Integers");
    long index = NUM2LONG(value);
    if (index < 0) index += (long)extent;
    if (index < 0 || (size_t)index >= extent) rb_raise(rb_eIndexError, "Index is outside the selected axis");
    return (size_t)index;
}

static void tensor_axis_options(VALUE options, size_t rank, long *axis) {
    ID keys[] = {rb_intern("axis")};
    VALUE selected = Qundef;
    if (!NIL_P(options)) rb_get_kwargs(options, keys, 0, 1, &selected);
    *axis = tensor_axis(selected == Qundef ? INT2FIX(0) : selected, rank);
}

static VALUE rb_tensor_select_axis(int argc, VALUE *argv, VALUE self) {
    Matrix *source = tensor_get(self);
    VALUE index, options;
    rb_scan_args(argc, argv, "1:", &index, &options);
    long axis;
    tensor_axis_options(options, source->rank, &axis);
    size_t selected = tensor_axis_coordinate(index, source->dims[axis]);
    size_t dims[64], strides[64];
    for (size_t read_axis = 0, write_axis = 0; read_axis < source->rank; read_axis++) {
        if ((long)read_axis != axis) {
            dims[write_axis] = source->dims[read_axis];
            strides[write_axis++] = source->strides[read_axis];
        }
    }
    size_t offset = source->count ? source->offset + selected * source->strides[axis] : 0;
    VALUE view = tensor_wrap(rb_tensor_class, tensor_new_view(source, source->rank - 1, dims, strides, offset));
    RB_GC_GUARD(self);
    return view;
}

// Copy payload bytes rather than round-tripping each selected element through Ruby.
static void tensor_copy_axis_selection(Matrix *output, const Matrix *source, size_t axis,
                                       const size_t *indices, size_t shift) {
    size_t width = tensor_dtype_size(source->dtype);
    char *destination = output->storage->data;
    const char *input = source->storage->data;
    for (size_t index = 0; index < output->count; index++) {
        size_t remaining = index, physical = source->offset;
        for (size_t dim = source->rank; dim-- > 0;) {
            size_t coordinate = remaining % output->dims[dim];
            remaining /= output->dims[dim];
            if (dim == axis) {
                size_t extent = source->dims[axis];
                coordinate = indices ? indices[coordinate] :
                    (coordinate >= extent - shift ? coordinate - (extent - shift) : coordinate + shift);
            }
            physical += coordinate * source->strides[dim];
        }
        memcpy(destination + index * width, input + physical * width, width);
    }
}

static VALUE rb_tensor_gather(int argc, VALUE *argv, VALUE self) {
    Matrix *source = tensor_get(self);
    VALUE index_array, options;
    rb_scan_args(argc, argv, "1:", &index_array, &options);
    Check_Type(index_array, T_ARRAY);
    long axis;
    tensor_axis_options(options, source->rank, &axis);
    size_t index_count = (size_t)RARRAY_LEN(index_array);
    VALUE index_owner = 0;
    size_t *indices = ALLOCV_N(size_t, index_owner, index_count);
    for (size_t index = 0; index < index_count; index++) {
        indices[index] = tensor_axis_coordinate(rb_ary_entry(index_array, (long)index), source->dims[axis]);
    }
    size_t dims[64];
    memcpy(dims, source->dims, source->rank * sizeof(size_t));
    dims[axis] = index_count;
    Matrix *output = tensor_new_with_shape(source->rank, dims, source->dtype);
    tensor_copy_axis_selection(output, source, (size_t)axis, indices, 0);
    ALLOCV_END(index_owner);
    VALUE copy = tensor_wrap(rb_tensor_class, output);
    RB_GC_GUARD(self);
    return copy;
}

static VALUE rb_tensor_rotate(int argc, VALUE *argv, VALUE self) {
    VALUE amount, options;
    int positional = rb_scan_args(argc, argv, "01:", &amount, &options);
    if (!positional) amount = INT2FIX(1);
    if (!RB_INTEGER_TYPE_P(amount)) rb_raise(rb_eTypeError, "Rotation must be an Integer");
    Matrix *source = tensor_get(self);
    long axis;
    if (source->rank == 0 && NIL_P(options)) return tensor_reshape_copy(self, 0, NULL);
    tensor_axis_options(options, source->rank, &axis);
    long extent = (long)source->dims[axis];
    long shift = NUM2LONG(amount);
    if (extent) {
        shift %= extent;
        if (shift < 0) shift += extent;
    }
    Matrix *output = tensor_new_with_shape(source->rank, source->dims, source->dtype);
    tensor_copy_axis_selection(output, source, (size_t)axis, NULL, (size_t)shift);
    VALUE copy = tensor_wrap(rb_tensor_class, output);
    RB_GC_GUARD(self);
    return copy;
}

static VALUE rb_tensor_strides(VALUE self) {
    Matrix *tensor = tensor_get(self);
    VALUE result = rb_ary_new_capa((long)tensor->rank);
    for (size_t axis = 0; axis < tensor->rank; axis++) rb_ary_push(result, SIZET2NUM(tensor->strides[axis]));
    return result;
}

static VALUE rb_tensor_contiguous(VALUE self) {
    return tensor_get(self)->contiguous ? Qtrue : Qfalse;
}

static VALUE rb_tensor_view(VALUE self) {
    return tensor_get(self)->readonly_view ? Qtrue : Qfalse;
}

// Ruby method for dtype conversion
VALUE rb_matrix_convert_dtype(VALUE self, VALUE dtype_arg) {
    Matrix *input;
    input = tensor_get(self);

    DataType new_dtype = tensor_parse_dtype(dtype_arg, input->dtype);

    Matrix *result = matrix_convert_dtype(input, new_dtype);
    return tensor_wrap(rb_tensor_class, result);
}

static size_t tensor_flat_index(const Matrix *tensor, int argc, const VALUE *argv) {
    if ((size_t)argc != tensor->rank) {
        rb_raise(rb_eArgError, "Expected %zu indices, got %d", tensor->rank, argc);
    }
    size_t index = 0;
    for (size_t axis = 0; axis < tensor->rank; axis++) {
        if (!RB_INTEGER_TYPE_P(argv[axis])) rb_raise(rb_eTypeError, "Tensor indices must be Integers");
        long coordinate = NUM2LONG(argv[axis]);
        long dimension = (long)tensor->dims[axis];
        if (coordinate < 0) coordinate += dimension;
        if (coordinate < 0 || coordinate >= dimension) rb_raise(rb_eArgError, "Index out of bounds");
        index = index * (size_t)dimension + (size_t)coordinate;
    }
    return index;
}

VALUE rb_matrix_get_element(int argc, VALUE *argv, VALUE self) {
    Matrix *tensor = tensor_get(self);
    return tensor_value_at(tensor, tensor_flat_index(tensor, argc, argv));
}

VALUE rb_matrix_set_element(int argc, VALUE *argv, VALUE self) {
    rb_check_frozen(self);
    if (argc < 1) rb_raise(rb_eArgError, "Value required for assignment");
    Matrix *tensor = tensor_get(self);
    tensor_check_writable(self, tensor);
    DataType dtype = tensor->dtype;
    VALUE value = argv[argc - 1];
    double number = dtype == DTYPE_INT16 || dtype == DTYPE_INT8 ? NUM2INT(value) : NUM2DBL(value);
    tensor_check_writable(self, tensor);
    if (tensor->dtype != dtype) rb_raise(rb_eArgError, "Tensor dtype changed during assignment");
    size_t index = tensor_flat_index(tensor, argc - 1, argv);
    if (dtype == DTYPE_INT16 || dtype == DTYPE_INT8) tensor_check_integer_cast(number, dtype);
    tensor_clear_source_range(self);
    tensor_store_number(tensor, index, number);
    return Qnil;
}

typedef struct {
    size_t dims[64];
    size_t left_strides[64];
    size_t right_strides[64];
    size_t batch_rank;
} TensorMatmulBatch;

static TensorMatmulBatch tensor_matmul_batch_plan(const Matrix *left, const Matrix *right) {
    size_t left_rank = left->rank - 2;
    size_t right_rank = right->rank - 2;
    TensorMatmulBatch plan = {.batch_rank = left_rank > right_rank ? left_rank : right_rank};
    size_t left_pad = plan.batch_rank - left_rank;
    size_t right_pad = plan.batch_rank - right_rank;
    for (size_t axis = 0; axis < plan.batch_rank; axis++) {
        size_t left_dim = axis < left_pad ? 1 : left->dims[axis - left_pad];
        size_t right_dim = axis < right_pad ? 1 : right->dims[axis - right_pad];
        if (left_dim != right_dim && left_dim != 1 && right_dim != 1) {
            rb_raise(rb_eArgError, "matmul batch axes are not broadcastable");
        }
        plan.dims[axis] = left_dim == 1 ? right_dim : left_dim;
        if (left_dim != 1) plan.left_strides[axis] = left->strides[axis - left_pad];
        if (right_dim != 1) plan.right_strides[axis] = right->strides[axis - right_pad];
    }
    plan.dims[plan.batch_rank] = left->dims[left_rank];
    plan.dims[plan.batch_rank + 1] = right->dims[right_rank + 1];
    return plan;
}

static void tensor_matmul_batch_compute(Matrix *output, const Matrix *left, const Matrix *right,
                                         const TensorMatmulBatch *plan) {
    size_t left_axis = left->rank - 2, right_axis = right->rank - 2;
    size_t rows = left->dims[left_axis], columns = right->dims[right_axis + 1];
    size_t inner = left->dims[left_axis + 1];
    if (!inner || !output->count) return;
    size_t matrix_size = rows * columns;
    #pragma omp parallel for schedule(static) if(output->count >= 4096) num_threads(get_num_threads())
    for (size_t index = 0; index < output->count; index++) {
        size_t row = (index / columns) % rows, column = index % columns;
        size_t left_base = left->offset + row * left->strides[left_axis];
        size_t right_base = right->offset + column * right->strides[right_axis + 1];
        size_t batch = index / matrix_size;
        for (size_t axis = plan->batch_rank; axis-- > 0;) {
            size_t coordinate = batch % plan->dims[axis];
            batch /= plan->dims[axis];
            left_base += coordinate * plan->left_strides[axis];
            right_base += coordinate * plan->right_strides[axis];
        }
        double sum = 0.0;
        for (size_t element = 0; element < inner; element++) {
            sum += tensor_number_at_physical(left, left_base + element * left->strides[left_axis + 1]) *
                   tensor_number_at_physical(right, right_base + element * right->strides[right_axis]);
        }
        tensor_store_number(output, index, sum);
    }
}

static VALUE tensor_matmul_batched(VALUE self, VALUE other, TensorDevice device) {
    Matrix *left = tensor_get(self), *right = tensor_get(other);
    if (left->rank < 2 || right->rank < 2) rb_raise(rb_eArgError, "matmul requires inputs of rank two or higher");
    if (device != DEVICE_CPU) rb_raise(rb_eArgError, "Batched matmul requires device: :cpu");
    if ((left->dtype != DTYPE_FLOAT32 && left->dtype != DTYPE_FLOAT64) || left->dtype != right->dtype ||
        left->dims[left->rank - 1] != right->dims[right->rank - 2]) {
        rb_raise(rb_eArgError, "matmul requires matching float dtypes and compatible contraction axes");
    }
    TensorMatmulBatch plan = tensor_matmul_batch_plan(left, right);
    Matrix *output = tensor_new_with_shape(plan.batch_rank + 2, plan.dims, left->dtype);
    tensor_matmul_batch_compute(output, left, right, &plan);
    VALUE result = tensor_wrap(rb_tensor_class, output);
    RB_GC_GUARD(self);
    RB_GC_GUARD(other);
    return result;
}

// Ruby method for matrix multiplication
static VALUE rb_matrix_multiply(int argc, VALUE *argv, VALUE self) {
    VALUE other, options;
    rb_scan_args(argc, argv, "1:", &other, &options);
    VALUE selected = rb_tensor_device(rb_tensor_class);
    if (!NIL_P(options)) {
        ID keys[] = { rb_intern("device"), rb_intern("backend") };
        VALUE values[2];
        rb_get_kwargs(options, keys, 0, 2, values);
        if (values[0] != Qundef && values[1] != Qundef) {
            rb_raise(rb_eArgError, "Provide either device: or backend:, not both");
        }
        if (values[0] != Qundef) selected = values[0];
        if (values[1] != Qundef) selected = values[1];
    }
    TensorDevice device = tensor_device_enum(selected);
    if (!rb_obj_is_kind_of(other, rb_tensor_class)) {
        rb_raise(rb_eTypeError, "matmul requires a Tensor operand");
    }
    tensor_require_device(device);
    if (tensor_get(self)->rank != 2 || tensor_get(other)->rank != 2) {
        return tensor_matmul_batched(self, other, device);
    }
    Matrix *a, *b;
    self = tensor_dense_operand(self);
    a = tensor_get(self);
    other = tensor_dense_operand(other);
    b = tensor_get(other);

    Matrix *result = matrix_multiply(a, b, device);
    VALUE returned = tensor_wrap(rb_tensor_class, result);
    RB_GC_GUARD(self);
    RB_GC_GUARD(other);
    return returned;
}

static VALUE rb_tensor_ane_available(VALUE klass) {
    return tensor_device_supported(DEVICE_ANE) ? Qtrue : Qfalse;
}

static VALUE rb_tensor_metal_available(VALUE klass) {
    return tensor_device_supported(DEVICE_METAL) ? Qtrue : Qfalse;
}

static VALUE rb_tensor_cpu_backend(VALUE klass) {
#if defined(TENSOR_ACCELERATE)
    return ID2SYM(rb_intern("accelerate"));
#elif defined(TENSOR_OPENBLAS)
    return ID2SYM(rb_intern("openblas"));
#else
    return ID2SYM(rb_intern("portable"));
#endif
}

typedef enum { BINARY_ADD, BINARY_SUBTRACT, BINARY_MULTIPLY, BINARY_DIVIDE } TensorBinaryOp;

typedef struct {
    size_t rank;
    size_t dims[64];
    size_t left_strides[64];
    size_t right_strides[64];
} TensorBroadcast;

static void tensor_broadcast_plan(const Matrix *left, const Matrix *right, TensorBroadcast *plan) {
    size_t right_rank = right ? right->rank : 0;
    plan->rank = left->rank > right_rank ? left->rank : right_rank;
    size_t left_padding = plan->rank - left->rank;
    size_t right_padding = plan->rank - right_rank;
    for (size_t axis = 0; axis < plan->rank; axis++) {
        size_t left_dim = axis < left_padding ? 1 : left->dims[axis - left_padding];
        size_t right_dim = axis < right_padding ? 1 : right->dims[axis - right_padding];
        if (left_dim != right_dim && left_dim != 1 && right_dim != 1) {
            rb_raise(rb_eArgError, "Tensor shapes cannot broadcast (incompatible axis %zu)", axis);
        }
        plan->dims[axis] = left_dim == 1 ? right_dim : left_dim;
        plan->left_strides[axis] = left_dim == 1 ? 0 : left->strides[axis - left_padding];
        plan->right_strides[axis] = right_dim == 1 ? 0 : right->strides[axis - right_padding];
    }
}

static double tensor_float_at_physical(const Matrix *tensor, size_t index) {
    return tensor->dtype == DTYPE_FLOAT32 ? ((const float *)tensor->storage->data)[index]
                                           : ((const double *)tensor->storage->data)[index];
}

static bool tensor_is_float(const Matrix *tensor) {
    return tensor->dtype == DTYPE_FLOAT32 || tensor->dtype == DTYPE_FLOAT64;
}

static double tensor_apply_binary(double left, double right, TensorBinaryOp operation) {
    switch (operation) {
        case BINARY_ADD: return left + right;
        case BINARY_SUBTRACT: return left - right;
        case BINARY_MULTIPLY: return left * right;
        case BINARY_DIVIDE: return left / right;
    }
    return NAN;
}

static void tensor_broadcast_compute(Matrix *output, const Matrix *left, const Matrix *right,
                                     double scalar, const TensorBroadcast *plan, TensorBinaryOp operation) {
    #pragma omp parallel for schedule(static) if(output->count >= 32768) num_threads(get_num_threads())
    for (size_t index = 0; index < output->count; index++) {
        size_t left_index = left->offset;
        size_t right_index = right ? right->offset : 0;
        size_t coordinates = index;
        for (size_t axis = plan->rank; axis-- > 0;) {
            size_t coordinate = coordinates % plan->dims[axis];
            coordinates /= plan->dims[axis];
            left_index += coordinate * plan->left_strides[axis];
            right_index += coordinate * plan->right_strides[axis];
        }
        double lhs = tensor_float_at_physical(left, left_index);
        double rhs = right ? tensor_float_at_physical(right, right_index) : scalar;
        double value = tensor_apply_binary(lhs, rhs, operation);
        if (output->dtype == DTYPE_FLOAT32) ((float *)output->storage->data)[index] = (float)value;
        else ((double *)output->storage->data)[index] = value;
    }
}

static VALUE tensor_binary(VALUE self, VALUE other, TensorBinaryOp operation) {
    bool tensor_operand = rb_obj_is_kind_of(other, rb_tensor_class);
    double scalar = 0;
    if (!tensor_operand) {
        if (!rb_obj_is_kind_of(other, rb_cNumeric) || rb_obj_is_kind_of(other, rb_cComplex)) {
            rb_raise(rb_eTypeError, "Expected a Tensor or real numeric scalar");
        }
        scalar = NUM2DBL(other);
    }
    Matrix *left = tensor_get(self);
    Matrix *right = tensor_operand ? tensor_get(other) : NULL;
    if (!tensor_is_float(left) || (right && !tensor_is_float(right))) {
        rb_raise(rb_eArgError, "Elementwise arithmetic requires float32 or float64 tensors");
    }
    DataType dtype = right && right->dtype == DTYPE_FLOAT64 ? DTYPE_FLOAT64 : left->dtype;
    // Match Ruby scalar coercion on the left of a float32 tensor.
    if (!right && dtype == DTYPE_FLOAT32) scalar = (float)scalar;
    TensorBroadcast plan;
    tensor_broadcast_plan(left, right, &plan);
    Matrix *output = tensor_new_with_shape(plan.rank, plan.dims, dtype);
    tensor_broadcast_compute(output, left, right, scalar, &plan, operation);
    VALUE result = tensor_wrap(rb_tensor_class, output);
    RB_GC_GUARD(self);
    RB_GC_GUARD(other);
    return result;
}

static VALUE rb_tensor_add(VALUE self, VALUE other) {
    return tensor_binary(self, other, BINARY_ADD);
}

VALUE rb_matrix_subtract(VALUE self, VALUE other) {
    return tensor_binary(self, other, BINARY_SUBTRACT);
}

static VALUE rb_tensor_divide(VALUE self, VALUE other) {
    return tensor_binary(self, other, BINARY_DIVIDE);
}

// Ruby method for ReLU activation
VALUE rb_matrix_relu(VALUE self) {
    Matrix *matrix;
    matrix = tensor_get(self);
    if (matrix->dtype != DTYPE_FLOAT64 && matrix->dtype != DTYPE_FLOAT32) {
        rb_raise(rb_eArgError, "relu supports only float32/float64 tensors");
    }
    Matrix *result = matrix_convert_dtype(matrix, matrix->dtype);
    matrix_relu(result);
    return tensor_wrap(rb_tensor_class, result);
}

static VALUE rb_matrix_relu_bang(VALUE self) {
    rb_check_frozen(self);
    Matrix *matrix;
    matrix = tensor_get(self);
    tensor_check_writable(self, matrix);
    matrix_relu(matrix);
    tensor_clear_source_range(self);
    return self;
}

// Ruby method for ReLU gradient
VALUE rb_matrix_relu_grad(VALUE self) {
    Matrix *matrix;
    self = tensor_dense_operand(self);
    matrix = tensor_get(self);

    Matrix *result = matrix_relu_grad(matrix);
    VALUE returned = tensor_wrap(rb_tensor_class, result);
    RB_GC_GUARD(self);
    return returned;
}

// Ruby method for transpose
VALUE rb_matrix_transpose(VALUE self) {
    Matrix *matrix;
    self = tensor_dense_operand(self);
    matrix = tensor_get(self);
    tensor_require_matrix(matrix, "transpose");

    if (matrix->dtype != DTYPE_FLOAT64 && matrix->dtype != DTYPE_FLOAT32) {
        rb_raise(rb_eArgError, "transpose supports only float32/float64 matrices");
    }

    Matrix *result = matrix_new(matrix->dims[1], matrix->dims[0], matrix->dtype);
    if (result->count == 0) return tensor_wrap(rb_tensor_class, result);
    size_t num_threads = get_num_threads();

    if (matrix->dtype == DTYPE_FLOAT64) {
        #pragma omp parallel for schedule(dynamic) num_threads(num_threads)
        for (size_t i = 0; i < matrix->dims[0]; i++) {
            for (size_t j = 0; j < matrix->dims[1]; j++) {
                ((double *)result->storage->data)[j * result->dims[1] + i] =
                    ((double *)matrix->storage->data)[i * matrix->dims[1] + j];
            }
        }
    } else { // DTYPE_FLOAT32
        #pragma omp parallel for schedule(dynamic) num_threads(num_threads)
        for (size_t i = 0; i < matrix->dims[0]; i++) {
            for (size_t j = 0; j < matrix->dims[1]; j++) {
                ((float *)result->storage->data)[j * result->dims[1] + i] =
                    ((float *)matrix->storage->data)[i * matrix->dims[1] + j];
            }
        }
    }

    VALUE returned = tensor_wrap(rb_tensor_class, result);
    RB_GC_GUARD(self);
    return returned;
}

// Elementwise product, distinct from matrix multiplication.
VALUE rb_matrix_hadamard(VALUE self, VALUE other) {
    return tensor_binary(self, other, BINARY_MULTIPLY);
}

typedef double (*TensorUnaryKernel)(double);

static VALUE tensor_unary(VALUE self, TensorUnaryKernel kernel) {
    Matrix *input = tensor_get(self);
    if (!tensor_is_float(input)) rb_raise(rb_eArgError, "Unary math requires float32 or float64 tensors; cast explicitly");
    Matrix *output = tensor_new_with_shape(input->rank, input->dims, input->dtype);
    #pragma omp parallel for schedule(static) if(input->count >= 32768) num_threads(get_num_threads())
    for (size_t index = 0; index < input->count; index++) {
        tensor_store_number(output, index, kernel(tensor_number_at(input, index)));
    }
    VALUE result = tensor_wrap(rb_tensor_class, output);
    RB_GC_GUARD(self);
    return result;
}

static double tensor_negate(double value) { return -value; }
static VALUE rb_tensor_negate(VALUE self) { return tensor_unary(self, tensor_negate); }
static VALUE rb_tensor_abs(VALUE self) { return tensor_unary(self, fabs); }
static VALUE rb_tensor_sqrt(VALUE self) { return tensor_unary(self, sqrt); }
static VALUE rb_tensor_exp(VALUE self) { return tensor_unary(self, exp); }
static VALUE rb_tensor_log(VALUE self) { return tensor_unary(self, log); }
static VALUE rb_tensor_sin(VALUE self) { return tensor_unary(self, sin); }
static VALUE rb_tensor_cos(VALUE self) { return tensor_unary(self, cos); }

typedef enum { REDUCE_SUM, REDUCE_MEAN, REDUCE_MIN, REDUCE_MAX, REDUCE_VARIANCE, REDUCE_STDDEV } TensorReductionOp;

typedef struct {
    bool reduced[64];
    size_t output_rank;
    size_t output_dims[64];
    size_t output_strides[64]; // Physical input strides for the output axes.
    size_t group_rank;
    size_t group_dims[64];
    size_t group_strides[64];
} TensorReduction;

static void tensor_reduction_axes(VALUE axes, size_t rank, bool *reduced) {
    if (NIL_P(axes)) {
        for (size_t axis = 0; axis < rank; axis++) reduced[axis] = true;
    } else if (!RB_TYPE_P(axes, T_ARRAY)) {
        reduced[tensor_axis(axes, rank)] = true;
    } else {
        long length = RARRAY_LEN(axes);
        if ((size_t)length > rank) rb_raise(rb_eArgError, "Too many reduction axes");
        for (long index = 0; index < length; index++) {
            long axis = tensor_axis(rb_ary_entry(axes, index), rank);
            if (reduced[axis]) rb_raise(rb_eArgError, "Reduction axes must be unique");
            reduced[axis] = true;
        }
    }
}

static void tensor_reduction_plan(const Matrix *input, bool keepdims, TensorReduction *plan) {
    for (size_t axis = 0; axis < input->rank; axis++) {
        if (plan->reduced[axis]) {
            size_t group_axis = plan->group_rank++;
            plan->group_dims[group_axis] = input->dims[axis];
            plan->group_strides[group_axis] = input->strides[axis];
            if (!keepdims) continue;
        }
        size_t outer_axis = plan->output_rank++;
        plan->output_dims[outer_axis] = plan->reduced[axis] ? 1 : input->dims[axis];
        plan->output_strides[outer_axis] = plan->reduced[axis] ? 0 : input->strides[axis];
    }
}

// Only called for an existing element, so the iterated dimensions are nonzero.
static size_t tensor_coordinate_offset(size_t index, size_t rank, const size_t *dims, const size_t *strides) {
    size_t offset = 0;
    for (size_t axis = rank; axis-- > 0;) {
        offset += (index % dims[axis]) * strides[axis];
        index /= dims[axis];
    }
    return offset;
}

static double tensor_variance_group(const Matrix *input, size_t base, size_t count,
                                    const TensorReduction *plan, size_t ddof) {
    if (count <= ddof) return NAN;
    double mean = 0.0, squared_deviations = 0.0;
    for (size_t index = 0; index < count; index++) {
        size_t offset = tensor_coordinate_offset(index, plan->group_rank, plan->group_dims, plan->group_strides);
        double next = tensor_number_at_physical(input, base + offset);
        if (!isfinite(next)) return NAN;
        double delta = next - mean;
        mean += delta / (double)(index + 1);
        squared_deviations += delta * (next - mean);
    }
    return squared_deviations / (double)(count - ddof);
}

static double tensor_reduce_group(const Matrix *input, size_t base, size_t group_count,
                                  const TensorReduction *plan, TensorReductionOp operation, size_t ddof) {
    if (operation == REDUCE_VARIANCE || operation == REDUCE_STDDEV) {
        double variance = tensor_variance_group(input, base, group_count, plan, ddof);
        return operation == REDUCE_STDDEV ? sqrt(variance) : variance;
    }
    double value = operation == REDUCE_MIN ? INFINITY : operation == REDUCE_MAX ? -INFINITY : 0.0;
    for (size_t index = 0; index < group_count; index++) {
        size_t offset = tensor_coordinate_offset(index, plan->group_rank, plan->group_dims, plan->group_strides);
        double next = tensor_number_at_physical(input, base + offset);
        switch (operation) {
            case REDUCE_MIN: if (isnan(next) || next < value) value = next; break;
            case REDUCE_MAX: if (isnan(next) || next > value) value = next; break;
            default: value += next; break;
        }
    }
    if (operation == REDUCE_MEAN) return group_count == 0 ? NAN : value / (double)group_count;
    return value;
}

static void tensor_reduce_compute(Matrix *output, const Matrix *input, size_t group_count,
                                  const TensorReduction *plan, TensorReductionOp operation, size_t ddof) {
    #pragma omp parallel for schedule(static) if(output->count >= 512 && input->count >= 32768) num_threads(get_num_threads())
    for (size_t index = 0; index < output->count; index++) {
        size_t base = input->offset + tensor_coordinate_offset(index, plan->output_rank, plan->output_dims,
                                                                plan->output_strides);
        double value = tensor_reduce_group(input, base, group_count, plan, operation, ddof);
        tensor_store_number(output, index, value);
    }
}

static VALUE tensor_reduce(int argc, VALUE *argv, VALUE self, TensorReductionOp operation) {
    if (rb_block_given_p()) rb_raise(rb_eArgError, "Tensor reductions do not accept a block; use each for Enumerable reductions");
    VALUE options;
    rb_scan_args(argc, argv, "0:", &options);
    bool moments = operation == REDUCE_VARIANCE || operation == REDUCE_STDDEV;
    ID keys[] = { rb_intern("axis"), rb_intern("keepdims"), rb_intern("as"), rb_intern("ddof") };
    VALUE values[] = { Qundef, Qundef, Qundef, Qundef };
    if (!NIL_P(options)) rb_get_kwargs(options, keys, 0, moments ? 4 : 3, values);
    size_t ddof = values[3] == Qundef ? 0 : tensor_dimension(values[3]);
    if (values[1] != Qundef && values[1] != Qtrue && values[1] != Qfalse) {
        rb_raise(rb_eTypeError, "keepdims must be true or false");
    }
    VALUE as_tensor = ID2SYM(rb_intern("tensor"));
    if (values[2] != Qundef && values[2] != as_tensor && values[2] != ID2SYM(rb_intern("auto"))) {
        rb_raise(rb_eArgError, "as must be :auto or :tensor");
    }
    Matrix *input = tensor_get(self);
    TensorReduction plan = {0};
    tensor_reduction_axes(values[0] == Qundef ? Qnil : values[0], input->rank, plan.reduced);
    tensor_reduction_plan(input, values[1] == Qtrue, &plan);
    size_t output_count = tensor_shape_count(plan.output_rank, plan.output_dims);
    size_t group_count = output_count == 0 ? 0 : input->count / output_count;
    bool extrema = operation == REDUCE_MIN || operation == REDUCE_MAX;
    if (extrema && output_count != 0 && group_count == 0) {
        rb_raise(rb_eArgError, "min/max cannot reduce an empty group");
    }
    Matrix *output = tensor_new_with_shape(plan.output_rank, plan.output_dims, extrema ? input->dtype : DTYPE_FLOAT64);
    tensor_reduce_compute(output, input, group_count, &plan, operation, ddof);
    VALUE result = tensor_wrap(rb_tensor_class, output);
    VALUE value = output->rank == 0 && values[2] != as_tensor ? tensor_value_at(output, 0) : result;
    RB_GC_GUARD(result);
    RB_GC_GUARD(self);
    return value;
}

static VALUE rb_tensor_sum(int argc, VALUE *argv, VALUE self) {
    return tensor_reduce(argc, argv, self, REDUCE_SUM);
}

static VALUE rb_tensor_mean(int argc, VALUE *argv, VALUE self) {
    return tensor_reduce(argc, argv, self, REDUCE_MEAN);
}

static VALUE rb_tensor_min(int argc, VALUE *argv, VALUE self) {
    return tensor_reduce(argc, argv, self, REDUCE_MIN);
}

static VALUE rb_tensor_max(int argc, VALUE *argv, VALUE self) {
    return tensor_reduce(argc, argv, self, REDUCE_MAX);
}

static VALUE rb_tensor_variance(int argc, VALUE *argv, VALUE self) {
    return tensor_reduce(argc, argv, self, REDUCE_VARIANCE);
}

static VALUE rb_tensor_stddev(int argc, VALUE *argv, VALUE self) {
    return tensor_reduce(argc, argv, self, REDUCE_STDDEV);
}

typedef struct {
    const Matrix *input;
    const TensorReduction *plan;
    size_t group_count;
    bool maximum;
} TensorIndexReduction;

static size_t tensor_arg_group(const TensorIndexReduction *reduction, size_t base) {
    const Matrix *input = reduction->input;
    const TensorReduction *plan = reduction->plan;
    double best = tensor_number_at_physical(input, base);
    size_t best_index = 0;
    if (isnan(best)) return best_index;
    for (size_t index = 1; index < reduction->group_count; index++) {
        size_t offset = tensor_coordinate_offset(index, plan->group_rank, plan->group_dims, plan->group_strides);
        double next = tensor_number_at_physical(input, base + offset);
        // The first NaN wins, as does the first equal extremum.
        if (isnan(next)) return index;
        if (reduction->maximum ? next > best : next < best) {
            best = next;
            best_index = index;
        }
    }
    return best_index;
}

static VALUE tensor_arg_nested(const TensorIndexReduction *reduction, size_t axis, size_t base) {
    const TensorReduction *plan = reduction->plan;
    if (axis == plan->output_rank) return SIZET2NUM(tensor_arg_group(reduction, base));
    size_t extent = plan->output_dims[axis];
    VALUE result = rb_ary_new_capa((long)extent);
    for (size_t index = 0; index < extent; index++) {
        VALUE item = tensor_arg_nested(reduction, axis + 1, base + index * plan->output_strides[axis]);
        rb_ary_push(result, item);
    }
    return result;
}

static VALUE tensor_arg_reduce(int argc, VALUE *argv, VALUE self, bool maximum) {
    VALUE options;
    rb_scan_args(argc, argv, "0:", &options);
    ID keys[] = {rb_intern("axis"), rb_intern("keepdims")};
    VALUE values[] = {Qundef, Qundef};
    if (!NIL_P(options)) rb_get_kwargs(options, keys, 0, 2, values);
    if (values[1] != Qundef && values[1] != Qtrue && values[1] != Qfalse) {
        rb_raise(rb_eTypeError, "keepdims must be true or false");
    }
    Matrix *input = tensor_get(self);
    VALUE axis = values[0] == Qundef ? Qnil : values[0];
    if (!NIL_P(axis) && !RB_INTEGER_TYPE_P(axis)) rb_raise(rb_eTypeError, "axis must be an Integer or nil");
    TensorReduction plan = {0};
    tensor_reduction_axes(axis, input->rank, plan.reduced);
    tensor_reduction_plan(input, values[1] == Qtrue, &plan);
    size_t output_count = tensor_shape_count(plan.output_rank, plan.output_dims);
    size_t group_count = output_count ? input->count / output_count : 0;
    if (output_count && !group_count) rb_raise(rb_eArgError, "Cannot find an extremum of an empty group");
    // Check the full boxed tree, not just its leaves: [huge, 0] still needs
    // huge copies of the empty Ruby Array. Keep the output explicitly bounded.
    const size_t node_limit = 4 * 1024 * 1024;
    size_t width = 1, nodes = 1;
    for (size_t dim = 0; dim < plan.output_rank && width; dim++) {
        size_t extent = plan.output_dims[dim];
        if (extent > (node_limit - nodes) / width) rb_raise(rb_eRangeError, "Boxed index result exceeds limit");
        width *= extent;
        nodes += width;
    }
    TensorIndexReduction reduction = {input, &plan, group_count, maximum};
    VALUE result = tensor_arg_nested(&reduction, 0, input->offset);
    RB_GC_GUARD(self);
    return result;
}

static VALUE rb_tensor_argmin(int argc, VALUE *argv, VALUE self) {
    return tensor_arg_reduce(argc, argv, self, false);
}

static VALUE rb_tensor_argmax(int argc, VALUE *argv, VALUE self) {
    return tensor_arg_reduce(argc, argv, self, true);
}

typedef enum { TENSOR_SCAN_SUM, TENSOR_SCAN_PRODUCT } TensorScanOp;

static void tensor_scan_axis(Matrix *output, const Matrix *input, size_t axis, TensorScanOp operation) {
    size_t trailing = output->strides[axis];
    size_t extent = output->dims[axis];
    size_t groups = output->count / extent;
    #pragma omp parallel for schedule(static) if(groups >= 128 && output->count >= 32768) num_threads(get_num_threads())
    for (size_t group = 0; group < groups; group++) {
        size_t logical = (group / trailing) * trailing * extent + group % trailing;
        size_t physical = tensor_physical_index(input, logical);
        double value = operation == TENSOR_SCAN_SUM ? 0.0 : 1.0;
        for (size_t index = 0; index < extent; index++) {
            double next = tensor_number_at_physical(input, physical + index * input->strides[axis]);
            value = operation == TENSOR_SCAN_SUM ? value + next : value * next;
            ((double *)output->storage->data)[logical + index * trailing] = value;
        }
    }
}

static VALUE tensor_scan(int argc, VALUE *argv, VALUE self, TensorScanOp operation) {
    VALUE options;
    rb_scan_args(argc, argv, "0:", &options);
    ID keys[] = {rb_intern("axis")};
    VALUE selected = Qundef;
    if (!NIL_P(options)) rb_get_kwargs(options, keys, 0, 1, &selected);
    Matrix *input = tensor_get(self);
    bool flatten = selected == Qundef || NIL_P(selected);
    long axis = flatten ? 0 : tensor_axis(selected, input->rank);
    size_t linear[] = {input->count};
    Matrix *output = tensor_new_with_shape(flatten ? 1 : input->rank, flatten ? linear : input->dims, DTYPE_FLOAT64);
    if (flatten) {
        double value = operation == TENSOR_SCAN_SUM ? 0.0 : 1.0;
        for (size_t index = 0; index < input->count; index++) {
            double next = tensor_number_at(input, index);
            value = operation == TENSOR_SCAN_SUM ? value + next : value * next;
            ((double *)output->storage->data)[index] = value;
        }
    } else if (output->count) {
        tensor_scan_axis(output, input, (size_t)axis, operation);
    }
    VALUE result = tensor_wrap(rb_tensor_class, output);
    RB_GC_GUARD(self);
    return result;
}

static VALUE rb_tensor_cumsum(int argc, VALUE *argv, VALUE self) {
    return tensor_scan(argc, argv, self, TENSOR_SCAN_SUM);
}

static VALUE rb_tensor_cumprod(int argc, VALUE *argv, VALUE self) {
    return tensor_scan(argc, argv, self, TENSOR_SCAN_PRODUCT);
}

// Ruby method for scalar multiplication
VALUE rb_matrix_scale(VALUE self, VALUE scalar) {
    double s = NUM2DBL(scalar);
    Matrix *matrix;
    self = tensor_dense_operand(self);
    matrix = tensor_get(self);

    if (matrix->dtype != DTYPE_FLOAT64 && matrix->dtype != DTYPE_FLOAT32) {
        rb_raise(rb_eArgError, "scale supports only float32/float64 matrices");
    }

    Matrix *result = tensor_new_with_shape(matrix->rank, matrix->dims, matrix->dtype);
    size_t num_threads = get_num_threads();
    size_t count = tensor_numel(matrix);

    if (matrix->dtype == DTYPE_FLOAT64) {
        #pragma omp parallel for schedule(static) num_threads(num_threads)
        for (size_t index = 0; index < count; index++) {
            ((double *)result->storage->data)[index] =
                ((double *)matrix->storage->data)[index] * s;
        }
    } else {
        #pragma omp parallel for schedule(static) num_threads(num_threads)
        for (size_t index = 0; index < count; index++) {
            ((float *)result->storage->data)[index] =
                ((float *)matrix->storage->data)[index] * (float)s;
        }
    }

    VALUE returned = tensor_wrap(rb_tensor_class, result);
    RB_GC_GUARD(self);
    return returned;
}

// Ruby method to convert matrix to a 2D array
VALUE rb_matrix_to_a(VALUE self) {
    Matrix *matrix;
    matrix = tensor_get(self);
    return matrix_to_a(matrix);
}

// Ruby methods for tensor metadata
VALUE rb_tensor_shape(VALUE self) {
    Matrix *tensor;
    tensor = tensor_get(self);

    VALUE ary = rb_ary_new_capa((long)tensor->rank);
    for (size_t i = 0; i < tensor->rank; i++) {
        rb_ary_push(ary, SIZET2NUM(tensor->dims[i]));
    }
    return ary;
}

static VALUE rb_tensor_item(VALUE self) {
    Matrix *tensor = tensor_get(self);
    if (tensor->count != 1) rb_raise(rb_eArgError, "item requires exactly one element");
    return tensor_value_at(tensor, 0);
}

VALUE rb_tensor_rank(VALUE self) {
    Matrix *tensor;
    tensor = tensor_get(self);
    return SIZET2NUM(tensor->rank);
}

VALUE rb_tensor_size(VALUE self) {
    Matrix *tensor;
    tensor = tensor_get(self);
    return SIZET2NUM(tensor_numel(tensor));
}

static VALUE rb_tensor_dtype(VALUE self) {
    Matrix *tensor;
    tensor = tensor_get(self);
    switch (tensor->dtype) {
        case DTYPE_FLOAT64: return rb_str_new_cstr("float64");
        case DTYPE_FLOAT32: return rb_str_new_cstr("float32");
        case DTYPE_INT16: return rb_str_new_cstr("int16");
        case DTYPE_INT8: return rb_str_new_cstr("int8");
        default: rb_raise(rb_eArgError, "Unsupported data type");
    }
}

// Ruby method to extract a specific row from the matrix
VALUE rb_matrix_row(VALUE self, VALUE row_index) {
    Matrix *matrix;
    matrix = tensor_get(self);
    tensor_require_matrix(matrix, "row");
    size_t r = NUM2SIZET(row_index);

    if (r >= matrix->dims[0]) {
        rb_raise(rb_eArgError, "Row index out of bounds");
    }

    VALUE row = rb_ary_new();
    for (size_t j = 0; j < matrix->dims[1]; j++) {
        size_t index = r * matrix->dims[1] + j;
        rb_ary_push(row, tensor_value_at(matrix, index));
    }
    return row;
}

static VALUE tensor_matrix_dimension(VALUE self, size_t axis) {
    Matrix *matrix = tensor_get(self);
    tensor_require_matrix(matrix, "row_count/column_count");
    return SIZET2NUM(matrix->dims[axis]);
}

VALUE rb_matrix_row_count(VALUE self) {
    return tensor_matrix_dimension(self, 0);
}

VALUE rb_matrix_column_count(VALUE self) {
    return tensor_matrix_dimension(self, 1);
}

// Create a matrix from a 2D array (Ruby Array of Arrays)
VALUE rb_matrix_from_arrays(int argc, VALUE *argv, VALUE klass) {
    VALUE arrays, dtype_arg;
    rb_scan_args(argc, argv, "11", &arrays, &dtype_arg);
    Check_Type(arrays, T_ARRAY);
    long row_count = RARRAY_LEN(arrays);
    long column_count = 0;
    if (row_count != 0) {
        VALUE first_row = rb_ary_entry(arrays, 0);
        Check_Type(first_row, T_ARRAY);
        column_count = RARRAY_LEN(first_row);
    }
    int bits = NIL_P(dtype_arg) ? 64 : NUM2INT(dtype_arg);
    if (bits != 32 && bits != 64) rb_raise(rb_eArgError, "dtype must be 32 or 64");
    Matrix *tensor = matrix_new(row_count, column_count, bits == 32 ? DTYPE_FLOAT32 : DTYPE_FLOAT64);
    VALUE owner = tensor_wrap(klass, tensor);
    for (long row_index = 0; row_index < row_count; row_index++) {
        VALUE row = rb_ary_entry(arrays, row_index);
        Check_Type(row, T_ARRAY);
        if (RARRAY_LEN(row) != column_count) rb_raise(rb_eArgError, "all rows must have the same length");
        for (long column = 0; column < column_count; column++) {
            tensor_set_value_at(tensor, row_index * column_count + column, rb_ary_entry(row, column));
        }
    }
    RB_GC_GUARD(owner);
    return owner;
}

// Helper to allocate a tensor with arbitrary shape
static Matrix *tensor_new_with_shape(size_t rank, const size_t *dims, DataType dtype) {
    size_t count = tensor_checked_count(rank, dims, dtype);
    Matrix *tensor = calloc(1, sizeof(Matrix));
    TensorStorage *storage = calloc(1, sizeof(TensorStorage));
    if (!tensor || !storage) {
        free(tensor);
        free(storage);
        rb_raise(rb_eNoMemError, "Failed to allocate tensor");
    }
    tensor->rank = rank;
    tensor->dtype = dtype;
    tensor->count = count;
    tensor->dims = rank ? malloc(rank * sizeof(size_t)) : NULL;
    tensor->strides = rank ? malloc(rank * sizeof(size_t)) : NULL;
    storage->bytes = count * tensor_dtype_size(dtype);
    storage->data = calloc(1, storage->bytes == 0 ? 1 : storage->bytes);
    if ((rank && (!tensor->dims || !tensor->strides)) || !storage->data) {
        free(tensor->dims);
        free(tensor->strides);
        free(storage->data);
        free(storage);
        free(tensor);
        rb_raise(rb_eNoMemError, "Failed to allocate tensor storage");
    }
    storage->references = 1;
    tensor->storage = storage;
    if (rank) memcpy(tensor->dims, dims, rank * sizeof(size_t));
    tensor_compute_strides(tensor, tensor->strides);
    tensor->contiguous = true;
    rb_gc_adjust_memory_usage((ssize_t)(tensor_metadata_size(tensor) + tensor_storage_memory_size(storage)));
    return tensor;
}

// Infer tensor shape from a nested Ruby array
static void infer_shape(VALUE array, size_t *rank_out, size_t *dims) {
    VALUE current = array;
    size_t rank = 0;
    while (RB_TYPE_P(current, T_ARRAY)) {
        if (rank == 64) rb_raise(rb_eArgError, "Tensor rank must not exceed 64");
        long length = RARRAY_LEN(current);
        dims[rank++] = (size_t)length;
        if (length == 0) break;
        current = rb_ary_entry(current, 0);
    }
    *rank_out = rank;
}

// Recursive helper to fill a tensor from a nested Ruby array
static void tensor_fill_from_array(VALUE value, Matrix *tensor, size_t depth, size_t base_index, const size_t *strides) {
    if (depth == tensor->rank - 1) {
        Check_Type(value, T_ARRAY);
        if ((size_t)RARRAY_LEN(value) != tensor->dims[depth]) {
            rb_raise(rb_eArgError, "All inner arrays must have the same length");
        }
        for (size_t i = 0; i < tensor->dims[depth]; i++) {
            VALUE elem = rb_ary_entry(value, (long)i);
            size_t index = base_index + i * strides[depth];
            tensor_set_value_at(tensor, index, elem);
        }
    } else {
        Check_Type(value, T_ARRAY);
        if ((size_t)RARRAY_LEN(value) != tensor->dims[depth]) {
            rb_raise(rb_eArgError, "All inner arrays must have the same length");
        }
        for (size_t i = 0; i < tensor->dims[depth]; i++) {
            VALUE sub = rb_ary_entry(value, (long)i);
            size_t next_base = base_index + i * strides[depth];
            tensor_fill_from_array(sub, tensor, depth + 1, next_base, strides);
        }
    }
}

// Ruby class method to create a tensor from a nested Ruby array (N-D)
VALUE rb_tensor_from_array(int argc, VALUE *argv, VALUE klass) {
    VALUE array, dtype_arg;
    rb_scan_args(argc, argv, "11", &array, &dtype_arg);
    if (!RB_TYPE_P(array, T_ARRAY) && !rb_obj_is_kind_of(array, rb_cNumeric)) {
        rb_raise(rb_eTypeError, "Expected a nested Array or a numeric scalar");
    }
    DataType dtype = tensor_parse_dtype(dtype_arg, DTYPE_FLOAT32);
    size_t rank, dims[64], strides[64];
    infer_shape(array, &rank, dims);
    Matrix *tensor = tensor_new_with_shape(rank, dims, dtype);
    VALUE owner = tensor_wrap(klass, tensor);
    tensor_compute_strides(tensor, strides);
    if (rank == 0) tensor_set_value_at(tensor, 0, array);
    else tensor_fill_from_array(array, tensor, 0, 0, strides);
    RB_GC_GUARD(owner);
    return owner;
}

// Softmax computation for a matrix
Matrix *matrix_softmax(const Matrix *input) {
    tensor_require_matrix(input, "softmax");
    if (input->dtype != DTYPE_FLOAT64 && input->dtype != DTYPE_FLOAT32) {
        rb_raise(rb_eArgError, "softmax supports only float32/float64 matrices");
    }

    // Create a result matrix with the same dimensions as the input
    Matrix *result = matrix_new(input->dims[0], input->dims[1], input->dtype);
    if (input->count == 0) return result;

    if (input->dtype == DTYPE_FLOAT64) {
        for (size_t i = 0; i < input->dims[0]; i++) {
            // Find the maximum value in the row for numerical stability
            double max_val = -INFINITY;
            for (size_t j = 0; j < input->dims[1]; j++) {
                double val = ((double *)input->storage->data)[i * input->dims[1] + j];
                if (val > max_val) max_val = val;
            }

            // Compute the sum of exponentials
            double sum = 0.0;
            for (size_t j = 0; j < input->dims[1]; j++) {
                double exp_val = exp(((double *)input->storage->data)[i * input->dims[1] + j] - max_val);
                sum += exp_val;
                ((double *)result->storage->data)[i * input->dims[1] + j] = exp_val;
            }

            // Normalize by dividing each element by the sum
            for (size_t j = 0; j < input->dims[1]; j++) {
                ((double *)result->storage->data)[i * input->dims[1] + j] /= sum;
            }
        }
    } else { // DTYPE_FLOAT32
        for (size_t i = 0; i < input->dims[0]; i++) {
            // Find the maximum value in the row for numerical stability
            float max_val = -INFINITY;
            for (size_t j = 0; j < input->dims[1]; j++) {
                float val = ((float *)input->storage->data)[i * input->dims[1] + j];
                if (val > max_val) max_val = val;
            }

            // Compute the sum of exponentials
            float sum = 0.0f;
            for (size_t j = 0; j < input->dims[1]; j++) {
                float exp_val = expf(((float *)input->storage->data)[i * input->dims[1] + j] - max_val);
                sum += exp_val;
                ((float *)result->storage->data)[i * input->dims[1] + j] = exp_val;
            }

            // Normalize by dividing each element by the sum
            for (size_t j = 0; j < input->dims[1]; j++) {
                ((float *)result->storage->data)[i * input->dims[1] + j] /= sum;
            }
        }
    }

    return result;
}

// Legacy probability loss. The returned gradient is with respect to the
// logits before softmax, NOT with respect to the probabilities supplied here.
static double matrix_cross_entropy_loss(const Matrix *probs, const char *labels, Matrix *gradient) {
    double loss = 0.0;
    size_t batch_size = probs->dims[0];
    #pragma omp parallel for schedule(static) reduction(+:loss) num_threads(get_num_threads())
    for (size_t row = 0; row < batch_size; row++) {
        int label;
        memcpy(&label, labels + row * sizeof(int), sizeof(int));
        size_t target = row * probs->dims[1] + (size_t)label;
        double probability = probs->dtype == DTYPE_FLOAT64
            ? ((const double *)probs->storage->data)[target] : ((const float *)probs->storage->data)[target];
        loss -= log(fmax(probability, 1e-7));
        for (size_t column = 0; column < probs->dims[1]; column++) {
            size_t index = row * probs->dims[1] + column;
            double value = probs->dtype == DTYPE_FLOAT64
                ? ((const double *)probs->storage->data)[index] : ((const float *)probs->storage->data)[index];
            if (column == (size_t)label) value -= 1.0;
            if (probs->dtype == DTYPE_FLOAT64) {
                ((double *)gradient->storage->data)[index] = value / batch_size;
            } else {
                ((float *)gradient->storage->data)[index] = (float)(value / batch_size);
            }
        }
    }
    return loss / batch_size;
}

static void tensor_validate_probabilities(const Matrix *probs) {
    for (size_t row = 0; row < probs->dims[0]; row++) {
        double sum = 0.0;
        for (size_t column = 0; column < probs->dims[1]; column++) {
            double value = tensor_number_at(probs, row * probs->dims[1] + column);
            if (!isfinite(value) || value < 0.0 || value > 1.0) {
                rb_raise(rb_eArgError, "Probabilities must be finite and between zero and one");
            }
            sum += value;
        }
        if (fabs(sum - 1.0) > 1e-5) rb_raise(rb_eArgError, "Probability rows must sum to one");
    }
}

static VALUE tensor_label_buffer(const Matrix *input, VALUE labels) {
    Check_Type(labels, T_ARRAY);
    size_t batch_size = RARRAY_LEN(labels);
    if (batch_size != input->dims[0]) rb_raise(rb_eArgError, "labels size must match number of input rows");
    VALUE label_buffer = rb_str_new(NULL, (long)(batch_size * sizeof(int)));
    for (size_t row = 0; row < batch_size; row++) {
        VALUE entry = rb_ary_entry(labels, (long)row);
        if (!RB_INTEGER_TYPE_P(entry)) rb_raise(rb_eTypeError, "Class labels must be Integers");
        int label = NUM2INT(entry);
        if (label < 0 || (size_t)label >= input->dims[1]) rb_raise(rb_eArgError, "Label index out of bounds");
        memcpy(RSTRING_PTR(label_buffer) + row * sizeof(int), &label, sizeof(int));
    }
    return label_buffer;
}

VALUE rb_matrix_cross_entropy_loss(VALUE self, VALUE labels) {
    self = tensor_dense_operand(self);
    Matrix *probs = tensor_get(self);
    tensor_require_matrix(probs, "cross_entropy_loss");
    if (probs->count == 0) rb_raise(rb_eArgError, "cross_entropy_loss requires a nonempty batch and class axis");
    if (probs->dtype != DTYPE_FLOAT32 && probs->dtype != DTYPE_FLOAT64) {
        rb_raise(rb_eArgError, "cross_entropy_loss supports only float32/float64 tensors");
    }
    VALUE label_buffer = tensor_label_buffer(probs, labels);
    tensor_validate_probabilities(probs);
    Matrix *gradient = matrix_new(probs->dims[0], probs->dims[1], probs->dtype);
    VALUE gradient_owner = tensor_wrap(rb_tensor_class, gradient);
    const char *c_labels = RSTRING_PTR(label_buffer);
    double loss = matrix_cross_entropy_loss(probs, c_labels, gradient);
    VALUE result = rb_ary_new_from_args(2, DBL2NUM(loss), gradient_owner);
    RB_GC_GUARD(label_buffer);
    RB_GC_GUARD(gradient_owner);
    VALUE returned = result;
    RB_GC_GUARD(self);
    return returned;
}

static double tensor_logits_kernel(const Matrix *logits, const char *labels, Matrix *gradient) {
    double loss = 0.0;
    size_t rows = logits->dims[0], cols = logits->dims[1];
    #pragma omp parallel for schedule(static) reduction(+:loss) if(logits->count >= 32768) num_threads(get_num_threads())
    for (size_t row = 0; row < rows; row++) {
        int target;
        memcpy(&target, labels + row * sizeof(int), sizeof(int));
        size_t start = row * cols;
        double maximum = -INFINITY;
        for (size_t col = 0; col < cols; col++) maximum = fmax(maximum, tensor_number_at(logits, start + col));
        double total = 0.0;
        for (size_t col = 0; col < cols; col++) total += exp(tensor_number_at(logits, start + col) - maximum);
        // Subtract before adding log(total) to retain the small correction.
        loss += ((maximum - tensor_number_at(logits, start + (size_t)target)) + log(total)) / (double)rows;
        if (gradient) for (size_t col = 0; col < cols; col++) {
            double probability = exp(tensor_number_at(logits, start + col) - maximum) / total;
            tensor_store_number(gradient, start + col, (probability - (col == (size_t)target)) / (double)rows);
        }
    }
    return loss;
}

static VALUE rb_tensor_cross_entropy(int argc, VALUE *argv, VALUE self) {
    VALUE labels, options;
    rb_scan_args(argc, argv, "1:", &labels, &options);
    ID keys[] = {rb_intern("gradient")};
    VALUE requested = Qundef;
    if (!NIL_P(options)) rb_get_kwargs(options, keys, 0, 1, &requested);
    if (requested != Qundef && requested != Qtrue && requested != Qfalse) {
        rb_raise(rb_eArgError, "gradient: must be true or false");
    }
    Matrix *logits = tensor_get(self);
    tensor_require_matrix(logits, "cross_entropy");
    if (!tensor_is_float(logits) || !logits->count) rb_raise(rb_eArgError, "cross_entropy requires nonempty floating logits");
    for (size_t i = 0; i < logits->count; i++) {
        if (!isfinite(tensor_number_at(logits, i))) rb_raise(rb_eArgError, "Logits must be finite");
    }
    VALUE label_buffer = tensor_label_buffer(logits, labels);
    Matrix *gradient = NULL;
    VALUE gradient_owner = Qnil;
    if (requested == Qtrue) {
        gradient = matrix_new(logits->dims[0], logits->dims[1], logits->dtype);
        gradient_owner = tensor_wrap(rb_tensor_class, gradient);
    }
    double loss = tensor_logits_kernel(logits, RSTRING_PTR(label_buffer), gradient);
    RB_GC_GUARD(label_buffer);
    RB_GC_GUARD(self);
    if (!gradient) return DBL2NUM(loss);
    return rb_ary_new_from_args(2, DBL2NUM(loss), gradient_owner);
}

// Ruby method for softmax
VALUE rb_matrix_softmax(VALUE self) {
    Matrix *input;
    self = tensor_dense_operand(self);
    input = tensor_get(self);

    Matrix *result = matrix_softmax(input);
    VALUE returned = tensor_wrap(rb_tensor_class, result);
    RB_GC_GUARD(self);
    return returned;
}

// Ruby class method to build a matrix using a block
VALUE rb_matrix_build(int argc, VALUE *argv, VALUE klass) {
    VALUE rows, cols, kwargs;
    rb_scan_args(argc, argv, "2:", &rows, &cols, &kwargs);
    size_t row_count = tensor_dimension(rows);
    size_t column_count = tensor_dimension(cols);
    if (!rb_block_given_p()) rb_raise(rb_eArgError, "Block is required for building the matrix");
    DataType dtype = tensor_keyword_dtype(kwargs, DTYPE_FLOAT64);
    Matrix *tensor = matrix_new(row_count, column_count, dtype);
    VALUE owner = tensor_wrap(klass, tensor);
    if (tensor->count == 0) return owner;
    for (size_t row = 0; row < row_count; row++) {
        for (size_t column = 0; column < column_count; column++) {
            VALUE value = rb_yield_values(2, SIZET2NUM(row), SIZET2NUM(column));
            if (NIL_P(value)) rb_raise(rb_eArgError, "Block must return a numeric value");
            tensor_set_value_at(tensor, row * column_count + column, value);
        }
    }
    RB_GC_GUARD(owner);
    return owner;
}

static size_t tensor_parse_shape(VALUE shape, size_t *dims) {
    if (RB_INTEGER_TYPE_P(shape)) {
        dims[0] = tensor_dimension(shape);
        return 1;
    }
    Check_Type(shape, T_ARRAY);
    long rank = RARRAY_LEN(shape);
    if (rank > 64) rb_raise(rb_eArgError, "Tensor rank must not exceed 64");
    for (long axis = 0; axis < rank; axis++) dims[axis] = tensor_dimension(rb_ary_entry(shape, axis));
    return (size_t)rank;
}

VALUE rb_tensor_zeros(int argc, VALUE *argv, VALUE klass) {
    VALUE shape, options;
    int positional = rb_scan_args(argc, argv, "01:", &shape, &options);
    ID keys[] = { rb_intern("shape"), rb_intern("dtype") };
    VALUE values[] = { Qundef, Qundef };
    if (!NIL_P(options)) rb_get_kwargs(options, keys, 0, 2, values);
    if (values[0] != Qundef) {
        if (positional) rb_raise(rb_eArgError, "Provide shape either positionally or by keyword, not both");
        shape = values[0];
    }
    if (NIL_P(shape)) rb_raise(rb_eArgError, "A shape is required; use [] for a scalar");
    DataType dtype = values[1] == Qundef ? DTYPE_FLOAT32 : tensor_parse_dtype(values[1], DTYPE_FLOAT32);
    size_t dims[64];
    size_t rank = tensor_parse_shape(shape, dims);
    return tensor_wrap(klass, tensor_new_with_shape(rank, dims, dtype));
}

static VALUE rb_tensor_full(int argc, VALUE *argv, VALUE klass) {
    VALUE shape, value, options;
    rb_scan_args(argc, argv, "2:", &shape, &value, &options);
    DataType dtype = tensor_keyword_dtype(options, DTYPE_FLOAT32);
    if (!rb_obj_is_kind_of(value, rb_cNumeric) || rb_obj_is_kind_of(value, rb_cComplex)) {
        rb_raise(rb_eTypeError, "Fill value must be a real number");
    }
    double number = NUM2DBL(value);
    if (dtype == DTYPE_INT16 || dtype == DTYPE_INT8) tensor_check_integer_cast(number, dtype);
    size_t dims[64];
    size_t rank = tensor_parse_shape(shape, dims);
    Matrix *output = tensor_new_with_shape(rank, dims, dtype);
    #pragma omp parallel for schedule(static) if(output->count >= 32768) num_threads(get_num_threads())
    for (size_t index = 0; index < output->count; index++) tensor_store_number(output, index, number);
    return tensor_wrap(klass, output);
}

// Array.new-style initialization with explicit N-D coordinates.
static VALUE rb_tensor_generate(int argc, VALUE *argv, VALUE klass) {
    VALUE shape, options;
    rb_scan_args(argc, argv, "1:", &shape, &options);
    if (!rb_block_given_p()) rb_raise(rb_eArgError, "Tensor.generate requires a block");
    DataType dtype = tensor_keyword_dtype(options, DTYPE_FLOAT32);
    size_t dims[64];
    size_t rank = tensor_parse_shape(shape, dims);
    Matrix *output = tensor_new_with_shape(rank, dims, dtype);
    VALUE owner = tensor_wrap(klass, output);
    for (size_t index = 0; index < output->count; index++) {
        VALUE coordinates[64];
        size_t remaining = index;
        for (size_t axis = rank; axis-- > 0;) {
            coordinates[axis] = SIZET2NUM(remaining % dims[axis]);
            remaining /= dims[axis];
        }
        tensor_set_value_at(output, index, rb_yield_values2((int)rank, coordinates));
    }
    return owner;
}

static VALUE tensor_each_size(VALUE self, VALUE args, VALUE enumerator) {
    (void)args;
    (void)enumerator;
    return SIZET2NUM(tensor_get(self)->count);
}

static VALUE rb_tensor_each(VALUE self) {
    RETURN_SIZED_ENUMERATOR(self, 0, NULL, tensor_each_size);
    Matrix *input = tensor_get(self);
    // Yield in logical order. A block can mutate/reinitialize its receiver;
    // reload its element count each iteration, as Ruby Array iteration does.
    for (size_t index = 0; index < input->count; index++) rb_yield(tensor_value_at(input, index));
    RB_GC_GUARD(self);
    return self;
}

// The reference implementation and LAPACK share column-major LU buffers.
#ifndef TENSOR_ACCELERATE
static int tensor_lu_portable(double *lu, int *pivots, int order) {
    size_t n = (size_t)order;
    for (size_t k = 0; k < n; k++) {
        size_t pivot = k;
        for (size_t row = k + 1; row < n; row++) {
            if (fabs(lu[k * n + row]) > fabs(lu[k * n + pivot])) pivot = row;
        }
        pivots[k] = (int)pivot + 1;
        if (lu[k * n + pivot] == 0.0) return (int)k + 1;
        for (size_t col = 0; col < n; col++) {
            double swap = lu[col * n + pivot];
            lu[col * n + pivot] = lu[col * n + k];
            lu[col * n + k] = swap;
        }
        for (size_t row = k + 1; row < n; row++) lu[k * n + row] /= lu[k * n + k];
        for (size_t col = k + 1; col < n; col++) {
            for (size_t row = k + 1; row < n; row++) lu[col * n + row] -= lu[k * n + row] * lu[col * n + k];
        }
    }
    return 0;
}

static void tensor_lu_solve_portable(const double *lu, const int *pivots, double *rhs, size_t n, size_t columns) {
    for (size_t col = 0; col < columns; col++) {
        double *values = rhs + col * n;
        for (size_t k = 0; k < n; k++) {
            size_t pivot = (size_t)(pivots[k] - 1);
            double swap = values[pivot];
            values[pivot] = values[k];
            values[k] = swap;
        }
        for (size_t row = 0; row < n; row++) {
            for (size_t k = 0; k < row; k++) values[row] -= lu[k * n + row] * values[k];
        }
        for (size_t row = n; row-- > 0;) {
            for (size_t k = row + 1; k < n; k++) values[row] -= lu[k * n + row] * values[k];
            values[row] /= lu[row * n + row];
        }
    }
}
#endif

static int tensor_lu_factor(double *lu, int *pivots, int order) {
#ifdef TENSOR_ACCELERATE
    int info;
    dgetrf_(&order, &order, lu, &order, pivots, &info);
    return info;
#else
    return tensor_lu_portable(lu, pivots, order);
#endif
}

static int tensor_lu_solve(double *lu, int *pivots, double *rhs, int order, int columns) {
#ifdef TENSOR_ACCELERATE
    int info;
    char trans = 'N';
    dgetrs_(&trans, &order, &columns, lu, &order, pivots, rhs, &order, &info);
    return info;
#else
    tensor_lu_solve_portable(lu, pivots, rhs, (size_t)order, (size_t)columns);
    return 0;
#endif
}

static size_t tensor_square_order(const Matrix *input) {
    tensor_require_matrix(input, "linear algebra");
    if (input->dims[0] != input->dims[1]) rb_raise(rb_eArgError, "Expected a square matrix");
    if (!tensor_is_float(input)) rb_raise(rb_eArgError, "Linear algebra requires a floating-point tensor");
    if (input->dims[0] > INT_MAX) rb_raise(rb_eRangeError, "Matrix dimension exceeds LAPACK limits");
    return input->dims[0];
}

static void tensor_copy_column_major(double *output, const Matrix *input, size_t rows, size_t cols) {
    for (size_t row = 0; row < rows; row++) {
        for (size_t col = 0; col < cols; col++) {
            double value = tensor_number_at(input, row * cols + col);
            if (!isfinite(value)) rb_raise(rb_eArgError, "Linear algebra requires finite values");
            output[col * rows + row] = value;
        }
    }
}

static VALUE rb_tensor_determinant(VALUE self) {
    Matrix *input = tensor_get(self);
    size_t n = tensor_square_order(input);
    if (n == 0) return DBL2NUM(1.0);
    Matrix *scratch = matrix_new(n, n, DTYPE_FLOAT64);
    VALUE workspace = tensor_wrap(rb_tensor_class, scratch);
    double *lu = scratch->storage->data;
    tensor_copy_column_major(lu, input, n, n);
    // Use Ruby's temporary-buffer API so exceptions cannot lose ownership.
    VALUE pivot_owner = 0;
    int *pivots = ALLOCV_N(int, pivot_owner, n);
    int info = tensor_lu_factor(lu, pivots, (int)n);
    double determinant = info == 0 ? 1.0 : 0.0;
    if (info == 0) {
        for (size_t k = 0; k < n; k++) {
            determinant *= pivots[k] == (int)k + 1 ? lu[k * n + k] : -lu[k * n + k];
        }
    }
    ALLOCV_END(pivot_owner);
    RB_GC_GUARD(workspace);
    RB_GC_GUARD(self);
    if (info < 0) rb_raise(rb_eRuntimeError, "LU factorization failed");
    return DBL2NUM(determinant);
}

static VALUE tensor_solve(VALUE self, VALUE right, bool inverse) {
    Matrix *input = tensor_get(self);
    size_t n = tensor_square_order(input);
    Matrix *rhs = inverse ? NULL : tensor_get(right);
    bool vector = rhs && rhs->rank == 1;
    if (rhs && ((!vector && rhs->rank != 2) || rhs->dims[0] != n || !tensor_is_float(rhs))) {
        rb_raise(rb_eArgError, "Expected a floating vector or matrix with matching row count");
    }
    size_t columns = rhs ? (vector ? 1 : rhs->dims[1]) : n;
    if (columns > INT_MAX) rb_raise(rb_eRangeError, "Right-hand side exceeds LAPACK limits");
    Matrix *scratch = matrix_new(n, n, DTYPE_FLOAT64);
    VALUE workspace = tensor_wrap(rb_tensor_class, scratch);
    Matrix *rhs_scratch = matrix_new(n, columns, DTYPE_FLOAT64);
    VALUE rhs_workspace = tensor_wrap(rb_tensor_class, rhs_scratch);
    double *lu = scratch->storage->data;
    double *values = rhs_scratch->storage->data;
    tensor_copy_column_major(lu, input, n, n);
    if (rhs) tensor_copy_column_major(values, rhs, n, columns);
    else for (size_t k = 0; k < n; k++) values[k * n + k] = 1.0;

    int info = 0;
    if (n != 0) {
        VALUE pivot_owner = 0;
        int *pivots = ALLOCV_N(int, pivot_owner, n);
        info = tensor_lu_factor(lu, pivots, (int)n);
        if (info == 0 && columns) info = tensor_lu_solve(lu, pivots, values, (int)n, (int)columns);
        ALLOCV_END(pivot_owner);
    }
    RB_GC_GUARD(workspace);
    if (info > 0) rb_raise(rb_eArgError, "Matrix is singular");
    if (info < 0) rb_raise(rb_eRuntimeError, "LU solve failed");
    size_t dims[] = {n, columns};
    Matrix *output = tensor_new_with_shape(vector ? 1 : 2, dims, DTYPE_FLOAT64);
    for (size_t row = 0; row < n; row++) {
        for (size_t col = 0; col < columns; col++) ((double *)output->storage->data)[row * columns + col] = values[col * n + row];
    }
    RB_GC_GUARD(rhs_workspace);
    RB_GC_GUARD(self);
    RB_GC_GUARD(right);
    return tensor_wrap(rb_tensor_class, output);
}

static VALUE rb_tensor_solve(VALUE self, VALUE right) {
    return tensor_solve(self, right, false);
}

static VALUE rb_tensor_inverse(VALUE self) {
    return tensor_solve(self, Qnil, true);
}

// Lower triangular Cholesky factor, with a portable reference implementation.
static bool tensor_cholesky_reference(double *values, size_t order) {
    for (size_t row = 0; row < order; row++) {
        for (size_t col = 0; col <= row; col++) {
            double residual = values[row * order + col];
            for (size_t k = 0; k < col; k++) residual -= values[row * order + k] * values[col * order + k];
            if (row == col) {
                if (!(residual > 0.0) || !isfinite(residual)) return false;
                values[row * order + col] = sqrt(residual);
            } else {
                values[row * order + col] = residual / values[col * order + col];
            }
        }
        for (size_t col = row + 1; col < order; col++) values[row * order + col] = 0.0;
    }
    return true;
}

static VALUE rb_tensor_cholesky(VALUE self) {
    Matrix *input = tensor_get(self);
    size_t n = tensor_square_order(input);
    Matrix *result = matrix_new(n, n, DTYPE_FLOAT64);
    VALUE owner = tensor_wrap(rb_tensor_class, result);
    double *values = result->storage->data;
    for (size_t row = 0; row < n; row++) {
        for (size_t col = 0; col <= row; col++) {
            double lower = tensor_number_at(input, row * n + col);
            double upper = tensor_number_at(input, col * n + row);
            if (!isfinite(lower) || lower != upper) rb_raise(rb_eArgError, "Cholesky requires a finite symmetric matrix");
            values[row * n + col] = lower;
        }
    }
    if (!tensor_cholesky_reference(values, n)) rb_raise(rb_eArgError, "Matrix is not positive definite");
    RB_GC_GUARD(self);
    return owner;
}

#ifdef TENSOR_ACCELERATE
static void tensor_decomposition_dims(const Matrix *input, int *rows, int *cols, int *rank) {
    tensor_require_matrix(input, "decomposition");
    if (!tensor_is_float(input)) rb_raise(rb_eArgError, "Decomposition requires floating-point tensors");
    if (input->dims[0] > INT_MAX || input->dims[1] > INT_MAX) rb_raise(rb_eRangeError, "Matrix exceeds LAPACK limits");
    *rows = (int)input->dims[0];
    *cols = (int)input->dims[1];
    *rank = *rows < *cols ? *rows : *cols;
}

static int tensor_lapack_workspace(double optimal, int info) {
    if (info || !isfinite(optimal) || optimal < 1 || optimal > INT_MAX) {
        rb_raise(rb_eRuntimeError, "LAPACK workspace query failed or exceeded limits");
    }
    return (int)ceil(optimal);
}

static void tensor_from_column_major(Matrix *result, const double *values, size_t rows, size_t cols) {
    double *data = result->storage->data;
    for (size_t row = 0; row < rows; row++) {
        for (size_t col = 0; col < cols; col++) data[row * cols + col] = values[col * rows + row];
    }
}
#endif

static VALUE rb_tensor_qr(VALUE self) {
#ifdef TENSOR_ACCELERATE
    Matrix *input = tensor_get(self);
    int rows, cols, k;
    tensor_decomposition_dims(input, &rows, &cols, &k);
    Matrix *q = matrix_new(rows, k, DTYPE_FLOAT64);
    VALUE q_owner = tensor_wrap(rb_tensor_class, q);
    Matrix *r = matrix_new(k, cols, DTYPE_FLOAT64);
    VALUE r_owner = tensor_wrap(rb_tensor_class, r);
    if (!k) return rb_ary_new_from_args(2, q_owner, r_owner);
    VALUE factors_owner = 0, tau_owner = 0, work_owner = 0;
    double *factors = ALLOCV_N(double, factors_owner, input->count);
    double *tau = ALLOCV_N(double, tau_owner, k);
    tensor_copy_column_major(factors, input, rows, cols);
    double optimal;
    int query = -1, info;
    dgeqrf_(&rows, &cols, factors, &rows, tau, &optimal, &query, &info);
    int work_size = tensor_lapack_workspace(optimal, info);
    double *work = ALLOCV_N(double, work_owner, work_size);
    dgeqrf_(&rows, &cols, factors, &rows, tau, work, &work_size, &info);
    ALLOCV_END(work_owner);
    if (info) rb_raise(rb_eRuntimeError, "LAPACK QR factorization failed");
    double *r_data = r->storage->data;
    for (int row = 0; row < k; row++) {
        for (int col = row; col < cols; col++) r_data[(size_t)row * cols + col] = factors[(size_t)col * rows + row];
    }
    dorgqr_(&rows, &k, &k, factors, &rows, tau, &optimal, &query, &info);
    work_size = tensor_lapack_workspace(optimal, info);
    work = ALLOCV_N(double, work_owner, work_size);
    dorgqr_(&rows, &k, &k, factors, &rows, tau, work, &work_size, &info);
    ALLOCV_END(work_owner);
    if (info) rb_raise(rb_eRuntimeError, "LAPACK orthogonal factor generation failed");
    tensor_from_column_major(q, factors, rows, k);
    ALLOCV_END(tau_owner);
    ALLOCV_END(factors_owner);
    RB_GC_GUARD(self);
    return rb_ary_new_from_args(2, q_owner, r_owner);
#else
    rb_raise(rb_eNotImpError, "qr requires a build with Accelerate LAPACK");
#endif
}

static VALUE rb_tensor_svd(VALUE self) {
#ifdef TENSOR_ACCELERATE
    Matrix *input = tensor_get(self);
    int rows, cols, k;
    tensor_decomposition_dims(input, &rows, &cols, &k);
    Matrix *u = matrix_new(rows, k, DTYPE_FLOAT64);
    VALUE u_owner = tensor_wrap(rb_tensor_class, u);
    Matrix *vt = matrix_new(k, cols, DTYPE_FLOAT64);
    VALUE vt_owner = tensor_wrap(rb_tensor_class, vt);
    size_t vector[] = {(size_t)k};
    Matrix *s = tensor_new_with_shape(1, vector, DTYPE_FLOAT64);
    VALUE s_owner = tensor_wrap(rb_tensor_class, s);
    if (!k) return rb_ary_new_from_args(3, u_owner, s_owner, vt_owner);
    VALUE factors_owner = 0, u_temp = 0, vt_temp = 0, work_owner = 0;
    double *factors = ALLOCV_N(double, factors_owner, input->count);
    double *u_col = ALLOCV_N(double, u_temp, u->count);
    double *vt_col = ALLOCV_N(double, vt_temp, vt->count);
    tensor_copy_column_major(factors, input, rows, cols);
    double optimal;
    int query = -1, info;
    char reduced = 'S';
    dgesvd_(&reduced, &reduced, &rows, &cols, factors, &rows, s->storage->data,
             u_col, &rows, vt_col, &k, &optimal, &query, &info);
    int work_size = tensor_lapack_workspace(optimal, info);
    double *work = ALLOCV_N(double, work_owner, work_size);
    dgesvd_(&reduced, &reduced, &rows, &cols, factors, &rows, s->storage->data,
             u_col, &rows, vt_col, &k, work, &work_size, &info);
    ALLOCV_END(work_owner);
    if (info) rb_raise(rb_eRuntimeError, "LAPACK SVD did not converge or failed");
    tensor_from_column_major(u, u_col, rows, k);
    tensor_from_column_major(vt, vt_col, k, cols);
    ALLOCV_END(vt_temp);
    ALLOCV_END(u_temp);
    ALLOCV_END(factors_owner);
    RB_GC_GUARD(self);
    return rb_ary_new_from_args(3, u_owner, s_owner, vt_owner);
#else
    rb_raise(rb_eNotImpError, "svd requires a build with Accelerate LAPACK");
#endif
}

static DataType tensor_rb_native_dtype(tensor_rb_dtype dtype) {
    switch (dtype) {
        case TENSOR_RB_FLOAT32: return DTYPE_FLOAT32;
        case TENSOR_RB_FLOAT64: return DTYPE_FLOAT64;
        case TENSOR_RB_INT16: return DTYPE_INT16;
        case TENSOR_RB_INT8: return DTYPE_INT8;
        default: rb_raise(rb_eArgError, "Unknown TensorRB C dtype");
    }
}

static int tensor_rb_is_tensor(VALUE object) {
    if (!rb_typeddata_is_kind_of(object, &tensor_data_type)) return 0;
    Matrix *tensor = RTYPEDDATA_DATA(object);
    return tensor && tensor->storage;
}

static VALUE tensor_rb_zeros(tensor_rb_dtype dtype, size_t rank, const size_t *shape) {
    if (rank && !shape) rb_raise(rb_eArgError, "Non-scalar tensor requires a shape pointer");
    return tensor_wrap(rb_tensor_class, tensor_new_with_shape(rank, shape, tensor_rb_native_dtype(dtype)));
}

static VALUE tensor_rb_from_bytes(tensor_rb_dtype dtype, size_t rank, const size_t *shape,
                                  const void *source, size_t bytes) {
    if (rank && !shape) rb_raise(rb_eArgError, "Non-scalar tensor requires a shape pointer");
    DataType native = tensor_rb_native_dtype(dtype);
    size_t expected = tensor_checked_count(rank, shape, native) * tensor_dtype_size(native);
    if (expected != bytes || (bytes && !source)) rb_raise(rb_eArgError, "TensorRB source byte length does not match shape and dtype");
    Matrix *tensor = tensor_new_with_shape(rank, shape, native);
    if (bytes) memcpy(tensor->storage->data, source, bytes);
    return tensor_wrap(rb_tensor_class, tensor);
}

static tensor_rb_dtype tensor_rb_get_dtype(VALUE object) {
    switch (tensor_get(object)->dtype) {
        case DTYPE_FLOAT32: return TENSOR_RB_FLOAT32;
        case DTYPE_FLOAT64: return TENSOR_RB_FLOAT64;
        case DTYPE_INT8: return TENSOR_RB_INT8;
        case DTYPE_INT16: return TENSOR_RB_INT16;
        default: rb_raise(rb_eArgError, "Unknown Tensor dtype");
    }
}

static size_t tensor_rb_rank(VALUE object) { return tensor_get(object)->rank; }
static size_t tensor_rb_length(VALUE object) { return tensor_get(object)->count; }

static size_t tensor_rb_dimension(VALUE object, size_t axis) {
    Matrix *tensor = tensor_get(object);
    if (axis >= tensor->rank) rb_raise(rb_eIndexError, "Tensor axis is out of bounds");
    return tensor->dims[axis];
}

static size_t tensor_rb_byte_size(VALUE object) {
    Matrix *tensor = tensor_get(object);
    return tensor->count * tensor_dtype_size(tensor->dtype);
}

static void tensor_rb_copy_bytes(VALUE object, void *destination, size_t capacity) {
    Matrix *tensor = tensor_get(object);
    size_t width = tensor_dtype_size(tensor->dtype);
    size_t bytes = tensor->count * width;
    if (capacity < bytes || (bytes && !destination)) rb_raise(rb_eArgError, "TensorRB destination buffer is too small");
    if (bytes) tensor_copy_logical_to_buffer(destination, tensor);
}

RUBY_FUNC_EXPORTED const tensor_rb_api_v1 *tensor_rb_get_api(uint32_t version) {
    static const tensor_rb_api_v1 api = {
        TENSOR_RB_ABI_V1, sizeof(tensor_rb_api_v1), tensor_rb_is_tensor,
        tensor_rb_zeros, tensor_rb_from_bytes, tensor_rb_get_dtype,
        tensor_rb_rank, tensor_rb_length, tensor_rb_dimension,
        tensor_rb_byte_size, tensor_rb_copy_bytes
    };
    return version == TENSOR_RB_ABI_V1 ? &api : NULL;
}

void Init_tensor_ext() {
    // Tensor does not replace the standard Ruby Matrix or Vector classes.
    rb_tensor_class = rb_define_class("Tensor", rb_cObject);
    tensor_source_range_id = rb_intern("@tensor_source_range");
    rb_define_alloc_func(rb_tensor_class, rb_matrix_allocate);
    device_cpu = ID2SYM(rb_intern("cpu"));
    device_metal = ID2SYM(rb_intern("metal"));
    device_mps = ID2SYM(rb_intern("mps"));
    device_ane = ID2SYM(rb_intern("ane"));
    tensor_device_scope_key = rb_intern("__tensor_current_device__");

    // Class Methods
    rb_define_singleton_method(rb_tensor_class, "from_arrays", rb_matrix_from_arrays, -1);
    rb_define_singleton_method(rb_tensor_class, "build", rb_matrix_build, -1);
    rb_define_singleton_method(rb_tensor_class, "zeros", rb_tensor_zeros, -1);
    rb_define_singleton_method(rb_tensor_class, "full", rb_tensor_full, -1);
    rb_define_singleton_method(rb_tensor_class, "generate", rb_tensor_generate, -1);
    rb_define_singleton_method(rb_tensor_class, "from_array", rb_tensor_from_array, -1);

    rb_define_singleton_method(rb_tensor_class, "ane_available?", rb_tensor_ane_available, 0);
    rb_define_singleton_method(rb_tensor_class, "cpu_backend", rb_tensor_cpu_backend, 0);
    rb_define_singleton_method(rb_tensor_class, "metal_available?", rb_tensor_metal_available, 0);
    rb_define_singleton_method(rb_tensor_class, "device", rb_tensor_device, 0);
    rb_define_singleton_method(rb_tensor_class, "devices", rb_tensor_devices, 0);
    rb_define_singleton_method(rb_tensor_class, "device_available?", rb_tensor_device_available, 1);
    rb_define_singleton_method(rb_tensor_class, "with_device", rb_tensor_with_device, 1);

    // Instance Methods
    rb_define_method(rb_tensor_class, "initialize", rb_matrix_initialize, -1);
    rb_define_private_method(rb_tensor_class, "initialize_copy", rb_tensor_initialize_copy, 1);
    rb_define_private_method(rb_tensor_class, "replace_mapped_values!", rb_tensor_replace_mapped_values, 1);
    rb_define_method(rb_tensor_class, "multiply", rb_matrix_multiply, -1);
    rb_define_method(rb_tensor_class, "add", rb_tensor_add, 1);
    rb_define_method(rb_tensor_class, "subtract", rb_matrix_subtract, 1);
    rb_define_method(rb_tensor_class, "divide", rb_tensor_divide, 1);
    rb_define_method(rb_tensor_class, "relu", rb_matrix_relu, 0);
    rb_define_method(rb_tensor_class, "relu!", rb_matrix_relu_bang, 0);
    rb_define_method(rb_tensor_class, "relu_grad", rb_matrix_relu_grad, 0);
    rb_define_method(rb_tensor_class, "transpose", rb_matrix_transpose, 0);
    rb_define_method(rb_tensor_class, "hadamard", rb_matrix_hadamard, 1);
    rb_define_method(rb_tensor_class, "scale", rb_matrix_scale, 1);
    rb_define_method(rb_tensor_class, "sum", rb_tensor_sum, -1);
    rb_define_method(rb_tensor_class, "mean", rb_tensor_mean, -1);
    rb_define_method(rb_tensor_class, "min", rb_tensor_min, -1);
    rb_define_method(rb_tensor_class, "max", rb_tensor_max, -1);
    rb_define_method(rb_tensor_class, "argmin", rb_tensor_argmin, -1);
    rb_define_method(rb_tensor_class, "argmax", rb_tensor_argmax, -1);
    rb_define_method(rb_tensor_class, "variance", rb_tensor_variance, -1);
    rb_define_method(rb_tensor_class, "stddev", rb_tensor_stddev, -1);
    rb_define_method(rb_tensor_class, "cumsum", rb_tensor_cumsum, -1);
    rb_define_method(rb_tensor_class, "cumprod", rb_tensor_cumprod, -1);
    rb_define_method(rb_tensor_class, "-@", rb_tensor_negate, 0);
    rb_define_method(rb_tensor_class, "abs", rb_tensor_abs, 0);
    rb_define_method(rb_tensor_class, "sqrt", rb_tensor_sqrt, 0);
    rb_define_method(rb_tensor_class, "exp", rb_tensor_exp, 0);
    rb_define_method(rb_tensor_class, "log", rb_tensor_log, 0);
    rb_define_method(rb_tensor_class, "sin", rb_tensor_sin, 0);
    rb_define_method(rb_tensor_class, "cos", rb_tensor_cos, 0);
    rb_include_module(rb_tensor_class, rb_mEnumerable);
    rb_define_method(rb_tensor_class, "each", rb_tensor_each, 0);
    rb_define_method(rb_tensor_class, "to_a", rb_matrix_to_a, 0);
    rb_define_method(rb_tensor_class, "item", rb_tensor_item, 0);
    rb_define_method(rb_tensor_class, "shape", rb_tensor_shape, 0);
    rb_define_method(rb_tensor_class, "reshape", rb_tensor_reshape, -1);
    rb_define_method(rb_tensor_class, "flatten", rb_tensor_flatten, 0);
    rb_define_method(rb_tensor_class, "permute", rb_tensor_permute, -1);
    rb_define_method(rb_tensor_class, "slice", rb_tensor_slice, -1);
    rb_define_method(rb_tensor_class, "select_axis", rb_tensor_select_axis, -1);
    rb_define_method(rb_tensor_class, "gather", rb_tensor_gather, -1);
    rb_define_method(rb_tensor_class, "rotate", rb_tensor_rotate, -1);
    rb_define_method(rb_tensor_class, "strides", rb_tensor_strides, 0);
    rb_define_method(rb_tensor_class, "contiguous?", rb_tensor_contiguous, 0);
    rb_define_method(rb_tensor_class, "view?", rb_tensor_view, 0);
    rb_define_method(rb_tensor_class, "rank", rb_tensor_rank, 0);
    rb_define_alias(rb_tensor_class, "ndim", "rank");
    rb_define_method(rb_tensor_class, "dtype", rb_tensor_dtype, 0);
    rb_define_method(rb_tensor_class, "size", rb_tensor_size, 0);
    rb_define_method(rb_tensor_class, "row_count", rb_matrix_row_count, 0);
    rb_define_method(rb_tensor_class, "column_count", rb_matrix_column_count, 0);
    rb_define_method(rb_tensor_class, "row", rb_matrix_row, 1);
    rb_define_method(rb_tensor_class, "softmax", rb_matrix_softmax, 0);
    rb_define_method(rb_tensor_class, "solve", rb_tensor_solve, 1);
    rb_define_method(rb_tensor_class, "inverse", rb_tensor_inverse, 0);
    rb_define_method(rb_tensor_class, "determinant", rb_tensor_determinant, 0);
    rb_define_method(rb_tensor_class, "cholesky", rb_tensor_cholesky, 0);
    rb_define_method(rb_tensor_class, "qr", rb_tensor_qr, 0);
    rb_define_method(rb_tensor_class, "svd", rb_tensor_svd, 0);
    rb_define_method(rb_tensor_class, "cross_entropy_loss", rb_matrix_cross_entropy_loss, 1);
    rb_define_method(rb_tensor_class, "cross_entropy", rb_tensor_cross_entropy, -1);
    rb_define_method(rb_tensor_class, "to_dtype", rb_matrix_convert_dtype, 1); // New method
    rb_define_method(rb_tensor_class, "[]", rb_matrix_get_element, -1);   // Getter
    rb_define_method(rb_tensor_class, "[]=", rb_matrix_set_element, -1); // Setter

    // Alias Methods
    rb_define_alias(rb_tensor_class, "matmul", "multiply");
    rb_define_alias(rb_tensor_class, "astype", "to_dtype");
    rb_define_alias(rb_tensor_class, "t", "transpose");
    rb_define_alias(rb_tensor_class, "length", "size");
    rb_define_alias(rb_tensor_class, "inv", "inverse");
    rb_define_alias(rb_tensor_class, "det", "determinant");
    rb_define_alias(rb_tensor_class, "+", "add");
    rb_define_alias(rb_tensor_class, "-", "subtract");
    rb_define_alias(rb_tensor_class, "*", "hadamard");
    rb_define_alias(rb_tensor_class, "/", "divide");
}
