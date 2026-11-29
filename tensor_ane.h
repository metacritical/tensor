#ifndef TENSOR_ANE_H
#define TENSOR_ANE_H

#include <stdbool.h>
#include <stddef.h>

bool tensor_ane_available(void);
const char *tensor_ane_matmul(const float *left, const float *right, float *output,
                             size_t rows, size_t inner, size_t columns);

#endif
