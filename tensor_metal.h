#ifndef TENSOR_METAL_H
#define TENSOR_METAL_H

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Public Metal Performance Shaders backend. Returns NULL on success, otherwise
 * a static error string; it never falls back to CPU. Inputs and output are dense
 * row-major float32 matrices. No caller buffer is changed on failure. */
bool tensor_metal_available(void);
const char *tensor_metal_matmul(const float *left, const float *right, float *output,
                                size_t rows, size_t inner, size_t columns);

#ifdef __cplusplus
}
#endif

#endif
