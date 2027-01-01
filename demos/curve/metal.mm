// A single pipeline owned by the single-threaded Curve Lab server.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstring>

static id<MTLDevice> device;
static id<MTLComputePipelineState> pipeline;
static id<MTLCommandQueue> queue;
static id<MTLBuffer> output;
static NSUInteger samples;

static const char *failure(NSString *message) {
    static char text[2048];
    snprintf(text, sizeof text, "%s", message.UTF8String ?: "Metal error");
    return text;
}

extern "C" const char *curve_init(const char *source, unsigned count) {
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        if (!device) return "Metal device unavailable";
        MTLCompileOptions *options = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) {
            options.mathMode = MTLMathModeSafe;
        } else {
            options.fastMathEnabled = NO;
        }
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:@(source) options:options error:&error];
        if (!lib) return failure(error.localizedDescription);
        id<MTLFunction> fn = [lib newFunctionWithName:@"curves"];
        if (!fn) return "Missing Metal function";
        pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
        if (!pipeline) return failure(error.localizedDescription);
        samples = count;
        queue = [device newCommandQueue];
        output = [device newBufferWithLength:8 * samples * sizeof(float)
                                     options:MTLResourceStorageModeShared];
        if (!output || !queue) return "Could not allocate Metal resources";
        return nullptr;
    }
}

extern "C" const char *curve_device() { return device.name.UTF8String; }

extern "C" const char *curve_run(const float *x, const float *coeffs, float *out, double *us) {
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [cmd computeCommandEncoder];
        if (!encoder) return "Could not create Metal command encoder";
        [encoder setComputePipelineState:pipeline];
        [encoder setBytes:x length:samples * sizeof(float) atIndex:0];
        [encoder setBytes:coeffs length:44 * sizeof(float) atIndex:1];
        [encoder setBuffer:output offset:0 atIndex:2];
        [encoder dispatchThreads:MTLSizeMake(samples, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth, 1, 1)];
        [encoder endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return failure(cmd.error.localizedDescription);
        *us = (cmd.GPUEndTime - cmd.GPUStartTime) * 1e6;
        memcpy(out, output.contents, output.length);
        return nullptr;
    }
}
