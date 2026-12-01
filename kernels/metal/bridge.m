// A tiny C API over Metal, called from Python via ctypes (engine/metal.py).
//
//   mtl_init(source)          compile kernels.metal at runtime, build pipelines
//   mtl_wrap(ptr, len)        expose existing memory (our mmap'd weights) to the GPU, no copy
//   mtl_alloc(len, &ptr)      allocate memory shared by CPU and GPU (KV cache, activations)
//   mtl_run(ops, n, pos)      encode a whole decode step into ONE command buffer and wait
//
// On Apple Silicon CPU and GPU share the same physical memory ("unified memory"), so a
// buffer is just a pointer both sides can use. No PCIe copies, unlike a discrete GPU.
//
// The decode step is a fixed list of ops that Python builds once (like a ggml graph or a
// CUDA graph). Each op is 16 int64s: opcode + operands. A buffer operand packs
// (buffer_id << 40) | byte_offset.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>

enum { OP_RMSNORM = 1, OP_GEMV, OP_ROPE, OP_KV_STORE, OP_ATTN, OP_SILU_MUL, OP_ADD };

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> p_gemv[4], p_rmsnorm, p_rope, p_kv, p_attn, p_silu, p_add;
static NSMutableArray<id<MTLBuffer>> *buffers;

static id<MTLComputePipelineState> pipeline(id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> f = [lib newFunctionWithName:name];
    if (!f) { NSLog(@"missing kernel %@", name); return nil; }
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&err];
    if (!p) NSLog(@"pipeline %@: %@", name, err);
    return p;
}

int mtl_init(const char *source) {
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) return -1;
        queue = [dev newCommandQueue];
        buffers = [NSMutableArray array];
        NSError *err = nil;
        MTLCompileOptions *opt = [MTLCompileOptions new];
        opt.mathMode = MTLMathModeSafe;     // no fast-math: keep results close to the CPU path
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:source] options:opt error:&err];
        if (!lib) { NSLog(@"Metal compile error: %@", err); return -2; }
        p_gemv[0] = pipeline(lib, @"gemv_f32");
        p_gemv[1] = pipeline(lib, @"gemv_bf16");
        p_gemv[2] = pipeline(lib, @"gemv_q8_0");
        p_gemv[3] = pipeline(lib, @"gemv_q4_0");
        p_rmsnorm = pipeline(lib, @"rmsnorm");
        p_rope = pipeline(lib, @"rope");
        p_kv = pipeline(lib, @"kv_store");
        p_attn = pipeline(lib, @"attention");
        p_silu = pipeline(lib, @"silu_mul");
        p_add = pipeline(lib, @"add_inplace");
        return 0;
    }
}

const char *mtl_device_name(void) { return dev ? [[dev name] UTF8String] : ""; }

// ptr and len must be multiples of the 16 KiB page size.
int mtl_wrap(void *ptr, size_t len) {
    id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:ptr length:len options:MTLResourceStorageModeShared deallocator:nil];
    if (!b) return -1;
    [buffers addObject:b];
    return (int)buffers.count - 1;
}

int mtl_alloc(size_t len, void **out_ptr) {
    id<MTLBuffer> b = [dev newBufferWithLength:len options:MTLResourceStorageModeShared];
    if (!b) return -1;
    [buffers addObject:b];
    *out_ptr = [b contents];
    return (int)buffers.count - 1;
}

static inline void bind(id<MTLComputeCommandEncoder> e, int64_t ref, int index) {
    [e setBuffer:buffers[(NSUInteger)(ref >> 40)] offset:(NSUInteger)(ref & ((1LL << 40) - 1)) atIndex:index];
}

static inline float f32bits(int64_t v) { union { int32_t i; float f; } u = {.i = (int32_t)v}; return u.f; }

// Returns GPU execution time in microseconds (from the command buffer's timestamps).
double mtl_run(const int64_t *ops, int n_ops, int pos) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
        // Serial dispatch (the default): each kernel finishes before the next starts, which
        // is what our data dependencies need.
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        MTLSize tg256 = MTLSizeMake(256, 1, 1);
        for (int k = 0; k < n_ops; k++) {
            const int64_t *o = ops + 16 * k;
            switch (o[0]) {
            case OP_RMSNORM: {
                struct { int n; float eps; } a = {(int)o[4], f32bits(o[5])};
                [e setComputePipelineState:p_rmsnorm];
                [e setBytes:&a length:sizeof a atIndex:0];
                bind(e, o[1], 1); bind(e, o[2], 2); bind(e, o[3], 3);
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:tg256];
                break;
            }
            case OP_GEMV: {
                struct { int rows, cols; } a = {(int)o[5], (int)o[6]};
                [e setComputePipelineState:p_gemv[o[1]]];
                [e setBytes:&a length:sizeof a atIndex:0];
                bind(e, o[2], 1); bind(e, o[3], 2); bind(e, o[4], 3);
                int rows_per_tg = 8 * 4;   // SG_PER_TG * ROWS_PER_SG
                [e dispatchThreadgroups:MTLSizeMake((a.rows + rows_per_tg - 1) / rows_per_tg, 1, 1) threadsPerThreadgroup:tg256];
                break;
            }
            case OP_ROPE: {
                struct { int n_heads, head_dim; float theta; int pos; } a = {(int)o[2], (int)o[3], f32bits(o[4]), pos};
                [e setComputePipelineState:p_rope];
                [e setBytes:&a length:sizeof a atIndex:0];
                bind(e, o[1], 1);
                [e dispatchThreads:MTLSizeMake(a.n_heads * a.head_dim / 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                break;
            }
            case OP_KV_STORE: {
                struct { int nq, nkv, hd, max_len, pos; } a = {(int)o[4], (int)o[5], (int)o[6], (int)o[7], pos};
                [e setComputePipelineState:p_kv];
                [e setBytes:&a length:sizeof a atIndex:0];
                bind(e, o[1], 1); bind(e, o[2], 2); bind(e, o[3], 3);
                [e dispatchThreads:MTLSizeMake(a.nkv * a.hd, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                break;
            }
            case OP_ATTN: {
                struct { int nq, nkv, hd, max_len, pos; } a = {(int)o[6], (int)o[7], (int)o[8], (int)o[9], pos};
                [e setComputePipelineState:p_attn];
                [e setBytes:&a length:sizeof a atIndex:0];
                bind(e, o[1], 1); bind(e, o[2], 2); bind(e, o[3], 3); bind(e, o[4], 4); bind(e, o[5], 5);
                [e dispatchThreadgroups:MTLSizeMake(a.nq, 1, 1) threadsPerThreadgroup:tg256];
                break;
            }
            case OP_SILU_MUL: {
                int n = (int)o[3];
                [e setComputePipelineState:p_silu];
                [e setBytes:&n length:sizeof n atIndex:0];
                bind(e, o[1], 1); bind(e, o[2], 2);
                [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:tg256];
                break;
            }
            case OP_ADD: {
                int n = (int)o[3];
                [e setComputePipelineState:p_add];
                [e setBytes:&n length:sizeof n atIndex:0];
                bind(e, o[1], 1); bind(e, o[2], 2);
                [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:tg256];
                break;
            }
            }
        }
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) NSLog(@"Metal error: %@", cb.error);
        return (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
    }
}
