// Metal compute kernels for single-token decode (DOC.md, step 5).
//
// Everything a Llama layer needs for T = 1: RMSNorm, GEMV in four weight formats, RoPE,
// KV-cache append, attention over the cache, SiLU*up, residual add.
//
// GPU vocabulary in one paragraph: a *thread* runs the kernel once. 32 threads form a
// *SIMD group* that executes in lock-step and can exchange values cheaply (simd_sum).
// Several SIMD groups form a *threadgroup* that shares fast on-chip memory. We launch
// a *grid* of threadgroups. The GPU hides memory latency by keeping thousands of threads
// in flight: while some wait for DRAM, others compute.

#include <metal_stdlib>
using namespace metal;

#define QK 32
struct block_q8_0 { half d; char  qs[QK]; };       // 34 bytes, same layout as the C kernels
struct block_q4_0 { half d; uchar qs[QK / 2]; };   // 18 bytes

// ---------------------------------------------------------------------------- GEMV
// y[r] = dot(W[r, :], x). Each SIMD group computes ROWS_PER_SG rows. Its 32 lanes stride
// over "units" of a row (4 values for f32/bf16, one 32-value block for q8_0/q4_0) and
// combine partial sums with simd_sum. Each lane loads its slice of x once into registers
// and reuses it for all of the SIMD group's rows.
// (MSL has no lambdas, so the per-format part is an overloaded dot_unit().)

#define ROWS_PER_SG 4
#define SG_PER_TG 8          // 8 SIMD groups = 256 threads per threadgroup

struct GemvArgs { int rows; int cols; };

inline float dot_unit(device const float *row, int u, thread const float *xv) {
    float4 w = ((device const float4 *)row)[u];
    return dot(w, float4(xv[0], xv[1], xv[2], xv[3]));
}
inline float dot_unit(device const ushort *row, int u, thread const float *xv) {
    ushort4 b = ((device const ushort4 *)row)[u];
    return dot(as_type<float4>(uint4(b) << 16), float4(xv[0], xv[1], xv[2], xv[3]));   // bf16 -> f32 is a shift
}
inline float dot_unit(device const block_q8_0 *row, int u, thread const float *xv) {
    // Read the 32 int8s as 16 x 16-bit words: fewer, wider loads (blocks are only 2-byte aligned).
    device const block_q8_0 &blk = row[u];
    device const ushort *q = (device const ushort *)blk.qs;
    float s = 0;
    for (int i = 0; i < QK / 2; i++) {
        ushort w = q[i];
        s += xv[2 * i] * float(as_type<char>(uchar(w & 0xFF))) + xv[2 * i + 1] * float(as_type<char>(uchar(w >> 8)));
    }
    return s * float(blk.d);
}
inline float dot_unit(device const block_q4_0 *row, int u, thread const float *xv) {
    // 16 bytes of nibbles read as 8 x 16-bit words. Byte j holds weights j (low) and j+16 (high).
    device const block_q4_0 &blk = row[u];
    device const ushort *q = (device const ushort *)blk.qs;
    float s = 0;
    for (int i = 0; i < QK / 4; i++) {
        ushort w = q[i];
        s += xv[2 * i]          * float(int(w & 0x000F) - 8)
           + xv[2 * i + 16]     * float(int((w >> 4) & 0x000F) - 8)
           + xv[2 * i + 1]      * float(int((w >> 8) & 0x000F) - 8)
           + xv[2 * i + 1 + 16] * float(int(w >> 12) - 8);
    }
    return s * float(blk.d);
}

// T: weight element type. UNIT: values per unit. VALS_PER_T: values per T (1, or 32 for blocks).
template <typename T, int UNIT, int VALS_PER_T>
inline void gemv_impl(constant GemvArgs &a, device const T *W, device const float *x, device float *y,
                      uint sg, uint lane, uint tg) {
    int r0 = (tg * SG_PER_TG + sg) * ROWS_PER_SG;
    if (r0 >= a.rows) return;
    int n_units = a.cols / UNIT, row_stride = a.cols / VALS_PER_T;
    float acc[ROWS_PER_SG] = {};
    for (int u = lane; u < n_units; u += 32) {
        float xv[UNIT];
        for (int i = 0; i < UNIT; i++) xv[i] = x[u * UNIT + i];
        for (int r = 0; r < ROWS_PER_SG; r++)
            if (r0 + r < a.rows) acc[r] += dot_unit(W + (size_t)(r0 + r) * row_stride, u, xv);
    }
    for (int r = 0; r < ROWS_PER_SG; r++) {
        float s = simd_sum(acc[r]);
        if (lane == 0 && r0 + r < a.rows) y[r0 + r] = s;
    }
}

#define GEMV_KERNEL(NAME, T, UNIT, VPT)                                                            \
    kernel void NAME(constant GemvArgs &a [[buffer(0)]], device const T *W [[buffer(1)]],          \
                     device const float *x [[buffer(2)]], device float *y [[buffer(3)]],           \
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
                     uint tg [[threadgroup_position_in_grid]]) {                                   \
        gemv_impl<T, UNIT, VPT>(a, W, x, y, sg, lane, tg);                                         \
    }

GEMV_KERNEL(gemv_f32, float, 4, 1)
GEMV_KERNEL(gemv_bf16, ushort, 4, 1)
GEMV_KERNEL(gemv_q8_0, block_q8_0, QK, QK)
GEMV_KERNEL(gemv_q4_0, block_q4_0, QK, QK)

// ---------------------------------------------------------------------------- RMSNorm
// One threadgroup of 256 threads: each sums a strided slice of x^2, then reduce.
struct NormArgs { int n; float eps; };

kernel void rmsnorm(constant NormArgs &a [[buffer(0)]], device const float *x [[buffer(1)]],
                    device const float *w [[buffer(2)]], device float *out [[buffer(3)]],
                    uint tid [[thread_position_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[8];
    float s = 0;
    for (int i = tid; i < a.n; i += 256) s += x[i] * x[i];
    s = simd_sum(s);
    if (lane == 0) partial[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (int i = 0; i < 8; i++) total += partial[i];
    float inv = rsqrt(total / a.n + a.eps);
    for (int i = tid; i < a.n; i += 256) out[i] = x[i] * inv * w[i];
}

// ---------------------------------------------------------------------------- RoPE
// In place on the q and k parts of the fused qkv vector. Pairs (i, i + Hd/2), like HF.
struct RopeArgs { int n_heads; int head_dim; float theta; int pos; };

kernel void rope(constant RopeArgs &a [[buffer(0)]], device float *qk [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    int half_d = a.head_dim / 2;
    int h = gid / half_d, i = gid % half_d;
    if (h >= a.n_heads) return;
    float inv_freq = 1.0f / pow(a.theta, float(2 * i) / a.head_dim);
    float ang = a.pos * inv_freq, c = cos(ang), s = sin(ang);
    device float *v = qk + h * a.head_dim;
    float x0 = v[i], x1 = v[i + half_d];
    v[i] = x0 * c - x1 * s;
    v[i + half_d] = x1 * c + x0 * s;
}

// ---------------------------------------------------------------------------- KV cache
// Copy this token's k and v (from the qkv vector) into the cache at `pos`.
// Cache layout per layer: [kv_heads, max_len, head_dim], same as engine/kv_cache.py.
struct KVArgs { int n_q_heads; int n_kv_heads; int head_dim; int max_len; int pos; };

kernel void kv_store(constant KVArgs &a [[buffer(0)]], device const float *qkv [[buffer(1)]],
                     device float *kc [[buffer(2)]], device float *vc [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    int n = a.n_kv_heads * a.head_dim;
    if ((int)gid >= n) return;
    int h = gid / a.head_dim, d = gid % a.head_dim;
    size_t dst = ((size_t)h * a.max_len + a.pos) * a.head_dim + d;
    kc[dst] = qkv[a.n_q_heads * a.head_dim + gid];
    vc[dst] = qkv[a.n_q_heads * a.head_dim + n + gid];
}

// ---------------------------------------------------------------------------- Attention
// One threadgroup (256 threads) per query head, attending over positions 0..pos.
//   1. scores[s] = q . k_s / sqrt(Hd)          threads stride over s
//   2. softmax: max and sum reductions across the threadgroup
//   3. out[d] = sum_s p[s] v_s[d]               4 slices of positions x 64 dims, then combine
struct AttnArgs { int n_q_heads; int n_kv_heads; int head_dim; int max_len; int pos; };

static float tg_reduce(float v, threadgroup float *buf, uint sg, uint lane, bool is_max) {
    v = is_max ? simd_max(v) : simd_sum(v);
    if (lane == 0) buf[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = buf[0];
    for (int i = 1; i < 8; i++) r = is_max ? max(r, buf[i]) : r + buf[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

kernel void attention(constant AttnArgs &a [[buffer(0)]], device const float *qkv [[buffer(1)]],
                      device const float *kc [[buffer(2)]], device const float *vc [[buffer(3)]],
                      device float *out [[buffer(4)]], device float *scores [[buffer(5)]],
                      uint h [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    threadgroup float part[4][128];
    int Hd = a.head_dim, S = a.pos + 1;
    int kvh = h / (a.n_q_heads / a.n_kv_heads);                  // GQA: which kv head serves this q head
    device const float *q = qkv + h * Hd;
    device const float *K = kc + (size_t)kvh * a.max_len * Hd;
    device const float *V = vc + (size_t)kvh * a.max_len * Hd;
    device float *sc = scores + (size_t)h * a.max_len;
    float scale = rsqrt(float(Hd));

    float mx = -INFINITY;
    for (int s = tid; s < S; s += 256) {
        float d = 0;
        for (int i = 0; i < Hd; i++) d += q[i] * K[(size_t)s * Hd + i];
        sc[s] = d * scale;
        mx = max(mx, sc[s]);
    }
    mx = tg_reduce(mx, red, sg, lane, true);
    float sum = 0;
    for (int s = tid; s < S; s += 256) { float e = exp(sc[s] - mx); sc[s] = e; sum += e; }
    sum = tg_reduce(sum, red, sg, lane, false);
    threadgroup_barrier(mem_flags::mem_device);

    int d = tid % Hd, slice = tid / Hd, n_slices = 256 / Hd;     // Hd = 64 -> 4 slices
    float acc = 0;
    if (slice < n_slices)
        for (int s = slice; s < S; s += n_slices) acc += sc[s] * V[(size_t)s * Hd + d];
    if (slice < 4) part[slice][d] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < (uint)Hd) {
        float t = 0;
        for (int i = 0; i < n_slices; i++) t += part[i][tid];
        out[h * Hd + tid] = t / sum;
    }
}

// ---------------------------------------------------------------------------- elementwise
struct NArgs { int n; };

kernel void silu_mul(constant NArgs &a [[buffer(0)]], device const float *gu [[buffer(1)]],
                     device float *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if ((int)i >= a.n) return;
    float g = gu[i];
    out[i] = g / (1.0f + exp(-g)) * gu[a.n + i];
}

kernel void add_inplace(constant NArgs &a [[buffer(0)]], device float *x [[buffer(1)]],
                        device const float *y [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if ((int)i < a.n) x[i] += y[i];
}
