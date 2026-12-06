#ifndef TENSOR_RB_API_H
#define TENSOR_RB_API_H

#include <ruby.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TENSOR_RB_ABI_V1 1u

typedef enum {
    TENSOR_RB_FLOAT32 = 1,
    TENSOR_RB_FLOAT64 = 2,
    TENSOR_RB_INT8 = 3,
    TENSOR_RB_INT16 = 4
} tensor_rb_dtype;

/* MRI only; all calls require the GVL and may raise a Ruby exception.
 * Buffer lengths are in bytes. Buffers use native byte order; tensors read
 * through views are copied to the destination in logical C order.
 * No function retains a caller pointer or exposes internal tensor pointers. */
typedef struct {
    uint32_t abi_version;
    size_t struct_size;
    int (*is_tensor)(VALUE object);
    VALUE (*zeros)(tensor_rb_dtype dtype, size_t rank, const size_t *shape);
    VALUE (*from_bytes)(tensor_rb_dtype dtype, size_t rank, const size_t *shape,
                        const void *source, size_t bytes);
    tensor_rb_dtype (*dtype)(VALUE tensor);
    size_t (*rank)(VALUE tensor);
    size_t (*length)(VALUE tensor);  /* Total scalar count, not outer extent. */
    size_t (*dimension)(VALUE tensor, size_t axis);
    size_t (*byte_size)(VALUE tensor);
    void (*copy_bytes)(VALUE tensor, void *destination, size_t capacity);
} tensor_rb_api_v1;

#ifdef HAVE_RB_EXT_RESOLVE_SYMBOL
/* Resolve after requiring the Tensor gem. No direct link to tensor_ext. */
static inline const tensor_rb_api_v1 *tensor_rb_load_api(void) {
    typedef const tensor_rb_api_v1 *(*resolver_fn)(uint32_t);
    rb_require("tensor");
    resolver_fn resolve = (resolver_fn)rb_ext_resolve_symbol("tensor_ext", "tensor_rb_get_api");
    const tensor_rb_api_v1 *api = resolve ? resolve(TENSOR_RB_ABI_V1) : NULL;
    if (!api || api->abi_version != TENSOR_RB_ABI_V1 || api->struct_size < sizeof(*api)) {
        rb_raise(rb_eLoadError, "TensorRB C API v1 is not available");
    }
    return api;
}
#endif

#ifdef __cplusplus
}
#endif
#endif
