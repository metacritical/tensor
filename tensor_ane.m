// Model loading and request evaluation are adapted from Orion by @mechramc
// and contributors: https://github.com/mechramc/Orion/blob/4dcc1c2a626c9ee1f35576bd0b290d489db17d08/core/ane_runtime.m
// Orion copyright (c) 2026 Murai Labs. See LICENSE-Orion for the MIT terms.
#import "tensor_ane.h"
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <objc/message.h>
#import <dlfcn.h>
#import <math.h>
#import <unistd.h>

enum { MAX_PROGRAMS = 8, MAX_ATTEMPTS = 16, MAX_DIMENSION = 2048 };
typedef struct {
    size_t rows, inner, columns;
    CFTypeRef model;
    CFTypeRef directory;
} Program;

// Calls run under Ruby's GVL. Never reuse an inherited ANE connection after fork.
static pid_t owner;
static Class descriptor_class, model_class, request_class, surface_class;
static Program programs[MAX_PROGRAMS];
static size_t program_count, compile_attempts;

static void cleanup(void) {
    if (owner != getpid()) return;
    @autoreleasepool {
        for (size_t i = 0; i < program_count; i++) {
            Program *program = &programs[i];
            id model = (__bridge id)program->model;
            ((BOOL (*)(id, SEL, unsigned int, NSError **))objc_msgSend)
                (model, @selector(unloadWithQoS:error:), 21, NULL);
            [[NSFileManager defaultManager] removeItemAtPath:
                (__bridge NSString *)program->directory error:nil];
            CFRelease(program->directory);
            CFRelease(program->model);
        }
    }
}

bool tensor_ane_available(void) {
    if (owner) return owner == getpid() && request_class != Nil;
    owner = getpid();
    if (!dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine",
                RTLD_NOW | RTLD_LOCAL)) return false;
    descriptor_class = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    model_class = NSClassFromString(@"_ANEInMemoryModel");
    surface_class = NSClassFromString(@"_ANEIOSurfaceObject");
    Class request = NSClassFromString(@"_ANERequest");
    if (![descriptor_class respondsToSelector:@selector(modelWithMILText:weights:optionsPlist:)] ||
        ![model_class respondsToSelector:@selector(inMemoryModelWithDescriptor:)] ||
        ![model_class instancesRespondToSelector:@selector(hexStringIdentifier)] ||
        ![model_class instancesRespondToSelector:@selector(compileWithQoS:options:error:)] ||
        ![model_class instancesRespondToSelector:@selector(loadWithQoS:options:error:)] ||
        ![model_class instancesRespondToSelector:@selector(evaluateWithQoS:options:request:error:)] ||
        ![model_class instancesRespondToSelector:@selector(unloadWithQoS:error:)] ||
        ![surface_class respondsToSelector:@selector(objectWithIOSurface:)] ||
        ![request respondsToSelector:@selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:)])
        return false;
    if (atexit(cleanup) != 0) return false;
    request_class = request;
    return true;
}

static id load_program(size_t rows, size_t inner, size_t columns) {
    for (size_t i = 0; i < program_count; i++) {
        Program *entry = &programs[i];
        if (entry->rows == rows && entry->inner == inner && entry->columns == columns)
            return (__bridge id)entry->model;
    }
    // Orion observed a process-wide compile limit. Keep a small, bounded cache.
    if (program_count == MAX_PROGRAMS || compile_attempts == MAX_ATTEMPTS) return nil;
    NSString *left = [NSString stringWithFormat:@"[1,1,%zu,%zu]", rows, inner];
    NSString *right = [NSString stringWithFormat:@"[1,1,%zu,%zu]", inner, columns];
    NSString *out = [NSString stringWithFormat:@"[1,1,%zu,%zu]", rows, columns];
    NSString *mil = [NSString stringWithFormat:
        @"program(1.3)\n[buildInfo = dict<string,string>({{\"coremltools-version\",\"9.0\"}})]\n"
        "{ func main<ios18>(tensor<fp32,%@> a, tensor<fp32,%@> b) {\n"
        "string h=const()[name=string(\"h\"),val=string(\"fp16\")];\n"
        "tensor<fp16,%@> a16=cast(dtype=h,x=a)[name=string(\"a16\")];\n"
        "tensor<fp16,%@> b16=cast(dtype=h,x=b)[name=string(\"b16\")];\n"
        "bool no=const()[name=string(\"no\"),val=bool(false)];\n"
        "tensor<fp16,%@> c16=matmul(transpose_x=no,transpose_y=no,x=a16,y=b16)"
        "[name=string(\"tensor_matmul_%d\")];\n"
        "string f=const()[name=string(\"f\"),val=string(\"fp32\")];\n"
        "tensor<fp32,%@> c=cast(dtype=f,x=c16)[name=string(\"c\")];\n"
        "} -> (c); }", left, right, left, right, out, (int)owner, out];
    NSData *data = [mil dataUsingEncoding:NSUTF8StringEncoding];
    id descriptor = ((id (*)(Class, SEL, id, id, id))objc_msgSend)
        (descriptor_class, @selector(modelWithMILText:weights:optionsPlist:), data, @{}, nil);
    if (!descriptor) return nil;
    id model = ((id (*)(Class, SEL, id))objc_msgSend)
        (model_class, @selector(inMemoryModelWithDescriptor:), descriptor);
    if (!model) return nil;
    NSString *identifier = ((id (*)(id, SEL))objc_msgSend)(model, @selector(hexStringIdentifier));
    if (!identifier.length) return nil;
    NSString *directory = [NSTemporaryDirectory() stringByAppendingPathComponent:identifier];
    NSFileManager *files = [NSFileManager defaultManager];
    if (![files createDirectoryAtPath:directory withIntermediateDirectories:NO attributes:nil error:nil])
        return nil;
    BOOL written = [data writeToFile:[directory stringByAppendingPathComponent:@"model.mil"] atomically:YES];
    if (written) compile_attempts++;
    if (!written || !((BOOL (*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)
                (model, @selector(compileWithQoS:options:error:), 21, @{}, NULL) ||
        !((BOOL (*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)
                (model, @selector(loadWithQoS:options:error:), 21, @{}, NULL)) {
        [files removeItemAtPath:directory error:nil];
        return nil;
    }
    programs[program_count++] = (Program){rows, inner, columns,
                                         CFBridgingRetain(model), CFBridgingRetain(directory)};
    return model;
}

static IOSurfaceRef make_surface(size_t count) {
    size_t bytes = count * sizeof(float);
    return IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (id)kIOSurfaceWidth: @(bytes), (id)kIOSurfaceHeight: @1,
        (id)kIOSurfaceBytesPerElement: @1, (id)kIOSurfaceBytesPerRow: @(bytes),
        (id)kIOSurfaceAllocSize: @(bytes)
    });
}

static bool write_input(IOSurfaceRef surface, const float *data, size_t rows,
                        size_t columns, size_t stride, size_t padded_rows) {
    if (IOSurfaceLock(surface, 0, NULL) != kIOReturnSuccess) return false;
    float *dest = IOSurfaceGetBaseAddress(surface);
    memset(dest, 0, padded_rows * stride * sizeof(float));
    for (size_t row = 0; row < rows; row++)
        memcpy(dest + row * stride, data + row * columns, columns * sizeof(float));
    return IOSurfaceUnlock(surface, 0, NULL) == kIOReturnSuccess;
}

static bool evaluate(id model, IOSurfaceRef left, IOSurfaceRef right, IOSurfaceRef output) {
    id (*wrap)(Class, SEL, IOSurfaceRef) = (void *)objc_msgSend;
    id a = wrap(surface_class, @selector(objectWithIOSurface:), left);
    id b = wrap(surface_class, @selector(objectWithIOSurface:), right);
    id c = wrap(surface_class, @selector(objectWithIOSurface:), output);
    if (!a || !b || !c) return false;
    id request = ((id (*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)
        (request_class, @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
         @[a, b], @[@0, @1], @[c], @[@0], nil, nil, @0);
    return request && ((BOOL (*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)
        (model, @selector(evaluateWithQoS:options:request:error:), 21, @{}, request, NULL);
}

static size_t padded(size_t dimension) {
    return dimension < 128 ? 128 : (dimension + 31) & ~(size_t)31;
}

static bool fp16_range(const float *data, size_t count) {
    for (size_t i = 0; i < count; i++)
        if (!isfinite(data[i]) || fabsf(data[i]) > 65504.0f) return false;
    return true;
}

const char *tensor_ane_matmul(const float *left, const float *right, float *output,
                             size_t rows, size_t inner, size_t columns) {
    if (rows > MAX_DIMENSION || inner > MAX_DIMENSION || columns > MAX_DIMENSION)
        return "ANE matmul supports dimensions up to 2048";
    if (!fp16_range(left, rows * inner) || !fp16_range(right, inner * columns))
        return "ANE matmul inputs must be finite and fit in float16";
    size_t m = padded(rows), k = padded(inner), n = padded(columns);
    const char *failure = "ANE matmul failed. Use backend: :cpu on this system or shape";
    IOSurfaceRef a = NULL, b = NULL, c = NULL;
    @autoreleasepool {
        @try {
            if (!tensor_ane_available()) return "ANE runtime unavailable. Use backend: :cpu";
            id model = load_program(m, k, n);
            if (!model) return "ANE program unavailable or its cache is full. Use backend: :cpu";
            a = make_surface(m * k);
            b = make_surface(k * n);
            c = make_surface(m * n);
            if (!a || !b || !c ||
                !write_input(a, left, rows, inner, k, m) ||
                !write_input(b, right, inner, columns, n, k) ||
                !evaluate(model, a, b, c) ||
                IOSurfaceLock(c, kIOSurfaceLockReadOnly, NULL) != kIOReturnSuccess)
                return failure;
            const float *data = IOSurfaceGetBaseAddress(c);
            for (size_t row = 0; row < rows; row++)
                memcpy(output + row * columns, data + row * n, columns * sizeof(float));
            if (IOSurfaceUnlock(c, kIOSurfaceLockReadOnly, NULL) != kIOReturnSuccess) return failure;
            return fp16_range(output, rows * columns) ? NULL : "ANE matmul output exceeded float16 range";
        } @catch (NSException *exception) {
            return failure;
        } @finally {
            if (a) CFRelease(a);
            if (b) CFRelease(b);
            if (c) CFRelease(c);
        }
    }
}
