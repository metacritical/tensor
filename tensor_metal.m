#import "tensor_metal.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <limits.h>
#import <stdint.h>
#import <string.h>

/* Keep GPU staging bounded even when callers provide individually valid shapes.
 * Three buffers may exist simultaneously. This is a resource limit, not a shape
 * limit imposed by the public MPSMatrixMultiplication API. */
static const size_t kMaxStagingBytes = 512u * 1024u * 1024u;

static bool checked_multiply(size_t left, size_t right, size_t *result) {
    if (right != 0 && left > SIZE_MAX / right) return false;
    *result = left * right;
    return true;
}

static bool checked_add(size_t left, size_t right, size_t *result) {
    if (left > SIZE_MAX - right) return false;
    *result = left + right;
    return true;
}

/* MPS can choose a padded row stride. Validate both the physical staging size
 * and the logical row width before any CPU pointer arithmetic. */
static bool matrix_layout(id<MTLDevice> device, size_t rows, size_t columns,
                          size_t *row_bytes, size_t *length) {
    size_t logical_row_bytes;
    if (!checked_multiply(columns, sizeof(float), &logical_row_bytes)) return false;
    size_t stride = [MPSMatrixDescriptor rowBytesForColumns:columns dataType:MPSDataTypeFloat32];
    if (stride < logical_row_bytes || stride % sizeof(float) != 0) return false;
    if (!checked_multiply(rows, stride, length) || *length == 0 ||
        *length > kMaxStagingBytes || *length > NSUIntegerMax) return false;
    if (@available(macOS 10.14, *)) {
        if (*length > device.maxBufferLength) return false;
    }
    *row_bytes = stride;
    return true;
}

static void copy_to_buffer(id<MTLBuffer> buffer, const float *source,
                           size_t rows, size_t columns, size_t row_bytes) {
    size_t logical_bytes = columns * sizeof(float); // Already checked by matrix_layout.
    unsigned char *destination = (unsigned char *)buffer.contents;
    memset(destination, 0, buffer.length);
    for (size_t row = 0; row < rows; row++) {
        memcpy(destination + row * row_bytes, source + row * columns, logical_bytes);
    }
}

static void copy_from_buffer(float *destination, id<MTLBuffer> buffer,
                             size_t rows, size_t columns, size_t row_bytes) {
    size_t logical_bytes = columns * sizeof(float);
    const unsigned char *source = (const unsigned char *)buffer.contents;
    for (size_t row = 0; row < rows; row++) {
        memcpy(destination + row * columns, source + row * row_bytes, logical_bytes);
    }
}

bool tensor_metal_available(void) {
    @autoreleasepool {
        @try {
            if (@available(macOS 10.13, *)) {
                id<MTLDevice> device = MTLCreateSystemDefaultDevice();
                return device != nil && MPSSupportsMTLDevice(device);
            }
        } @catch (NSException *exception) {
            (void)exception;
        }
        return false;
    }
}

const char *tensor_metal_matmul(const float *left, const float *right, float *output,
                                size_t rows, size_t inner, size_t columns) {
    if (!left || !right || !output) return "Metal matmul requires non-null float32 buffers";
    if (rows == 0 || inner == 0 || columns == 0) return "Metal matmul requires nonempty matrices";
    if (rows > NSUIntegerMax || inner > NSUIntegerMax || columns > NSUIntegerMax)
        return "Metal matmul dimension exceeds platform limits";

    size_t input_count, weight_count, output_count;
    if (!checked_multiply(rows, inner, &input_count) ||
        !checked_multiply(inner, columns, &weight_count) ||
        !checked_multiply(rows, columns, &output_count) ||
        input_count > SIZE_MAX / sizeof(float) ||
        weight_count > SIZE_MAX / sizeof(float) ||
        output_count > SIZE_MAX / sizeof(float))
        return "Metal matmul element count exceeds platform limits";

    @autoreleasepool {
        @try {
            if (@available(macOS 10.13, *)) {
                id<MTLDevice> device = MTLCreateSystemDefaultDevice();
                if (!device || !MPSSupportsMTLDevice(device))
                    return "Metal Performance Shaders is unavailable on this device";

                size_t left_row_bytes, left_length, right_row_bytes, right_length;
                size_t result_row_bytes, result_length, total_length;
                if (!matrix_layout(device, rows, inner, &left_row_bytes, &left_length) ||
                    !matrix_layout(device, inner, columns, &right_row_bytes, &right_length) ||
                    !matrix_layout(device, rows, columns, &result_row_bytes, &result_length) ||
                    !checked_add(left_length, right_length, &total_length) ||
                    !checked_add(total_length, result_length, &total_length) ||
                    total_length > kMaxStagingBytes)
                    return "Metal matmul staging size exceeds supported limits";

                id<MTLCommandQueue> queue = [device newCommandQueue];
                if (!queue) return "Metal could not create a command queue";

                MPSMatrixDescriptor *left_descriptor =
                    [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:inner
                                                          rowBytes:left_row_bytes dataType:MPSDataTypeFloat32];
                MPSMatrixDescriptor *right_descriptor =
                    [MPSMatrixDescriptor matrixDescriptorWithRows:inner columns:columns
                                                          rowBytes:right_row_bytes dataType:MPSDataTypeFloat32];
                MPSMatrixDescriptor *result_descriptor =
                    [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:columns
                                                          rowBytes:result_row_bytes dataType:MPSDataTypeFloat32];
                if (!left_descriptor || !right_descriptor || !result_descriptor)
                    return "Metal could not create matrix descriptors";
                if (left_descriptor.matrixBytes > left_length ||
                    right_descriptor.matrixBytes > right_length ||
                    result_descriptor.matrixBytes > result_length)
                    return "Metal matrix descriptor exceeds allocated staging size";

                id<MTLBuffer> left_buffer = [device newBufferWithLength:left_length options:MTLResourceStorageModeShared];
                id<MTLBuffer> right_buffer = [device newBufferWithLength:right_length options:MTLResourceStorageModeShared];
                id<MTLBuffer> result_buffer = [device newBufferWithLength:result_length options:MTLResourceStorageModeShared];
                if (!left_buffer || !right_buffer || !result_buffer ||
                    !left_buffer.contents || !right_buffer.contents || !result_buffer.contents)
                    return "Metal could not allocate shared matrix buffers";

                copy_to_buffer(left_buffer, left, rows, inner, left_row_bytes);
                copy_to_buffer(right_buffer, right, inner, columns, right_row_bytes);
                memset(result_buffer.contents, 0, result_buffer.length);

                MPSMatrix *left_matrix = [[MPSMatrix alloc] initWithBuffer:left_buffer descriptor:left_descriptor];
                MPSMatrix *right_matrix = [[MPSMatrix alloc] initWithBuffer:right_buffer descriptor:right_descriptor];
                MPSMatrix *result_matrix = [[MPSMatrix alloc] initWithBuffer:result_buffer descriptor:result_descriptor];
                MPSMatrixMultiplication *kernel = [[MPSMatrixMultiplication alloc]
                    initWithDevice:device transposeLeft:NO transposeRight:NO
                    resultRows:rows resultColumns:columns interiorColumns:inner alpha:1.0 beta:0.0];
                if (!left_matrix || !right_matrix || !result_matrix || !kernel)
                    return "Metal could not create the MPS matrix operation";

                id<MTLCommandBuffer> command = [queue commandBuffer];
                if (!command) return "Metal could not create a command buffer";
                [kernel encodeToCommandBuffer:command leftMatrix:left_matrix
                                  rightMatrix:right_matrix resultMatrix:result_matrix];
                [command commit];
                [command waitUntilCompleted];
                if (command.status != MTLCommandBufferStatusCompleted)
                    return "Metal matrix multiplication did not complete";

                /* Only publish results after successful GPU completion. */
                copy_from_buffer(output, result_buffer, rows, columns, result_row_bytes);
                return NULL;
            }
            return "Metal Performance Shaders requires macOS 10.13 or newer";
        } @catch (NSException *exception) {
            (void)exception;
            return "Metal matrix multiplication raised an Objective-C exception";
        }
    }
}
