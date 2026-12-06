// Hand-written CPU kernels for the hot loop of LLM inference: y = W @ x.
//
// Everything here computes, for T input vectors x_t (T=1 during decode):
//
//     y[t, r] = dot(W[r, :], x[t, :])        W: [rows, cols], row-major
//
// Variants, in the order the docs introduce them:
//   gemm_f32_naive   scalar C, 1 thread              -- the baseline a compiler gives you
//   gemm_f32         NEON SIMD + thread pool         -- DOC.md, step 2
//   gemm_bf16        weights in bf16 (2 bytes)       -- DOC.md, step 3
//   gemm_q8_0        weights in 8-bit blocks         -- DOC.md, step 3
//   gemm_q4_0        weights in 4-bit blocks         -- DOC.md, step 3
//
// Each row of W is visited once and dotted with all T inputs while it's hot in L1.
// That keeps the weight traffic at "read W once" for any T, which is what batching
// (DOC.md, step 6) relies on.

#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

// ============================================================================
// Thread pool
// ============================================================================
// A decode step makes ~170 kernel calls, each only a few microseconds long. Creating
// threads per call (~20 us each) would cost more than the work. So workers live forever
// and *spin* waiting for the next job (like llama.cpp's ggml threadpool). If no job shows
// up for a while they fall back to sleeping on a condition variable so an idle process
// doesn't burn 12 cores.

typedef void (*task_fn)(void *arg, int ith, int nth);

#define MAX_THREADS 64
#define SPIN_LIMIT (1 << 18)

static struct {
    int n;                          // total threads including the caller
    pthread_t th[MAX_THREADS];
    _Atomic unsigned gen;           // bumped once per job
    _Atomic int pending;            // workers still running the current job
    _Atomic int sleeping;
    task_fn fn;
    void *arg;
    pthread_mutex_t mu;
    pthread_cond_t cv;
} pool = {.n = 1, .mu = PTHREAD_MUTEX_INITIALIZER, .cv = PTHREAD_COND_INITIALIZER};

static void *worker_main(void *p) {
    int ith = (int)(intptr_t)p;
    // macOS has no API to pin a thread to a core, but QoS "user interactive" asks the
    // scheduler to prefer performance cores. Compute-bound kernels (q4/q8) care a lot.
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    unsigned seen = 0;
    for (;;) {
        int spins = 0;
        while (atomic_load(&pool.gen) == seen) {
            if (++spins < SPIN_LIMIT) {
                __asm__ volatile("yield");
            } else {
                pthread_mutex_lock(&pool.mu);
                atomic_fetch_add(&pool.sleeping, 1);
                while (atomic_load(&pool.gen) == seen) pthread_cond_wait(&pool.cv, &pool.mu);
                atomic_fetch_sub(&pool.sleeping, 1);
                pthread_mutex_unlock(&pool.mu);
            }
        }
        seen = atomic_load(&pool.gen);
        pool.fn(pool.arg, ith, pool.n);
        atomic_fetch_sub(&pool.pending, 1);
    }
    return NULL;
}

int pool_init(int nthreads) {
    if (pool.n > 1) return pool.n;  // already started; size is fixed for the process
    if (nthreads < 1) nthreads = 1;
    if (nthreads > MAX_THREADS) nthreads = MAX_THREADS;
    pool.n = nthreads;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);  // the calling thread is worker 0
    for (int i = 1; i < nthreads; i++) pthread_create(&pool.th[i], NULL, worker_main, (void *)(intptr_t)i);
    return pool.n;
}

int pool_threads(void) { return pool.n; }

// Run fn on all threads (the caller is thread 0) and wait for all of them.
static void pool_run(task_fn fn, void *arg, int use_threads) {
    if (!use_threads || pool.n == 1) { fn(arg, 0, 1); return; }
    pool.fn = fn;
    pool.arg = arg;
    atomic_store(&pool.pending, pool.n - 1);
    atomic_fetch_add(&pool.gen, 1);
    if (atomic_load(&pool.sleeping) > 0) {
        pthread_mutex_lock(&pool.mu);
        pthread_cond_broadcast(&pool.cv);
        pthread_mutex_unlock(&pool.mu);
    }
    fn(arg, 0, pool.n);
    while (atomic_load(&pool.pending) > 0) __asm__ volatile("yield");
}

// ============================================================================
// Work splitting
// ============================================================================
// The M4 Pro has 8 performance + 4 efficiency cores. A static "rows / nthreads" split
// makes everyone wait for the slow E-cores. Instead threads grab chunks of rows from a
// shared atomic counter until none are left (dynamic scheduling).

#define ROW_CHUNK 16

typedef struct {
    const void *W;      // weights (format depends on kernel)
    const void *x;      // inputs: f32 [T, cols], or q8_0 blocks [T, cols/32]
    float *y;           // outputs [T, rows]
    int rows, cols, T;
    _Atomic int next;   // next chunk to hand out
} gemm_args;

typedef void (*row_fn)(const gemm_args *a, int r);

static inline void run_chunks(gemm_args *a, row_fn f) {
    for (;;) {
        int c = atomic_fetch_add(&a->next, 1);
        int r0 = c * ROW_CHUNK;
        if (r0 >= a->rows) break;
        int r1 = r0 + ROW_CHUNK < a->rows ? r0 + ROW_CHUNK : a->rows;
        for (int r = r0; r < r1; r++) f(a, r);
    }
}

// ============================================================================
// fp32
// ============================================================================

static void row_f32_naive(const gemm_args *a, int r) {
    const float *w = (const float *)a->W + (size_t)r * a->cols;
    for (int t = 0; t < a->T; t++) {
        const float *x = (const float *)a->x + (size_t)t * a->cols;
        float s = 0.f;
        for (int i = 0; i < a->cols; i++) s += w[i] * x[i];
        a->y[(size_t)t * a->rows + r] = s;
    }
}

void gemm_f32_naive(const float *W, const float *x, float *y, int rows, int cols, int T) {
    gemm_args a = {W, x, y, rows, cols, T, 0};
    for (int r = 0; r < rows; r++) row_f32_naive(&a, r);
}

// NEON: 4 independent accumulators x 4 lanes = 16 multiply-adds in flight per loop.
// A single accumulator would serialize on the FMA latency (~4 cycles).
static inline float dot_f32(const float *w, const float *x, int n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(w + i), vld1q_f32(x + i));
        s1 = vfmaq_f32(s1, vld1q_f32(w + i + 4), vld1q_f32(x + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(w + i + 8), vld1q_f32(x + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(w + i + 12), vld1q_f32(x + i + 12));
    }
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < n; i++) s += w[i] * x[i];
    return s;
}

// Multi-token microkernel (step 6): load each chunk of the weight row ONCE and multiply
// it into 4 tokens' accumulators. Weight loads (and, for quantized formats, unpacking)
// are amortized over 4 tokens, which is what makes batched decode nearly free on the CPU.
// Requires n % 8 == 0 (our matrices are multiples of 32 wide).
static inline void dot4_f32(const float *w, const float *x, int n, float *out) {
    const float *x0 = x, *x1 = x + n, *x2 = x + 2 * n, *x3 = x + 3 * n;
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
    for (int i = 0; i < n; i += 8) {
        float32x4_t w0 = vld1q_f32(w + i), w1 = vld1q_f32(w + i + 4);
        a0 = vfmaq_f32(a0, w0, vld1q_f32(x0 + i)); b0 = vfmaq_f32(b0, w1, vld1q_f32(x0 + i + 4));
        a1 = vfmaq_f32(a1, w0, vld1q_f32(x1 + i)); b1 = vfmaq_f32(b1, w1, vld1q_f32(x1 + i + 4));
        a2 = vfmaq_f32(a2, w0, vld1q_f32(x2 + i)); b2 = vfmaq_f32(b2, w1, vld1q_f32(x2 + i + 4));
        a3 = vfmaq_f32(a3, w0, vld1q_f32(x3 + i)); b3 = vfmaq_f32(b3, w1, vld1q_f32(x3 + i + 4));
    }
    out[0] = vaddvq_f32(vaddq_f32(a0, b0)); out[1] = vaddvq_f32(vaddq_f32(a1, b1));
    out[2] = vaddvq_f32(vaddq_f32(a2, b2)); out[3] = vaddvq_f32(vaddq_f32(a3, b3));
}

// Shared driver: groups of 4 tokens through dot4, the remainder one at a time.
#define ROW_DRIVER(NAME, WTYPE, XTYPE, XSTRIDE, DOT1, DOT4)                                   \
    static void NAME(const gemm_args *a, int r) {                                              \
        const WTYPE *w = (const WTYPE *)a->W + (size_t)r * (XSTRIDE);                          \
        const XTYPE *x = (const XTYPE *)a->x;                                                  \
        int t = 0;                                                                             \
        float o[4];                                                                            \
        for (; t + 4 <= a->T; t += 4) {                                                        \
            DOT4(w, x + (size_t)t * (XSTRIDE), XSTRIDE, o);                                    \
            for (int j = 0; j < 4; j++) a->y[(size_t)(t + j) * a->rows + r] = o[j];            \
        }                                                                                      \
        for (; t < a->T; t++) a->y[(size_t)t * a->rows + r] = DOT1(w, x + (size_t)t * (XSTRIDE), XSTRIDE); \
    }

ROW_DRIVER(row_f32, float, float, a->cols, dot_f32, dot4_f32)
static void task_f32(void *p, int ith, int nth) { (void)ith; (void)nth; run_chunks(p, row_f32); }

void gemm_f32(const float *W, const float *x, float *y, int rows, int cols, int T, int use_threads) {
    gemm_args a = {W, x, y, rows, cols, T, 0};
    pool_run(task_f32, &a, use_threads);
}

// ============================================================================
// bf16 weights (2 bytes): half the bytes of fp32, converted on the fly
// ============================================================================
// bf16 -> f32 is "shift left by 16", which NEON does 4 lanes at a time (vshll_n_u16).

static inline float dot_bf16(const uint16_t *w, const float *x, int n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        uint16x8_t a = vld1q_u16(w + i), b = vld1q_u16(w + i + 8);
        s0 = vfmaq_f32(s0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(a), 16)), vld1q_f32(x + i));
        s1 = vfmaq_f32(s1, vreinterpretq_f32_u32(vshll_high_n_u16(a, 16)), vld1q_f32(x + i + 4));
        s2 = vfmaq_f32(s2, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16)), vld1q_f32(x + i + 8));
        s3 = vfmaq_f32(s3, vreinterpretq_f32_u32(vshll_high_n_u16(b, 16)), vld1q_f32(x + i + 12));
    }
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < n; i++) { uint32_t u = (uint32_t)w[i] << 16; float f; memcpy(&f, &u, 4); s += f * x[i]; }
    return s;
}

static inline void dot4_bf16(const uint16_t *w, const float *x, int n, float *out) {
    const float *x0 = x, *x1 = x + n, *x2 = x + 2 * n, *x3 = x + 3 * n;
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
    for (int i = 0; i < n; i += 8) {
        uint16x8_t v = vld1q_u16(w + i);                                   // convert once ...
        float32x4_t w0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v), 16));
        float32x4_t w1 = vreinterpretq_f32_u32(vshll_high_n_u16(v, 16));
        a0 = vfmaq_f32(a0, w0, vld1q_f32(x0 + i)); b0 = vfmaq_f32(b0, w1, vld1q_f32(x0 + i + 4));   // ... use 4x
        a1 = vfmaq_f32(a1, w0, vld1q_f32(x1 + i)); b1 = vfmaq_f32(b1, w1, vld1q_f32(x1 + i + 4));
        a2 = vfmaq_f32(a2, w0, vld1q_f32(x2 + i)); b2 = vfmaq_f32(b2, w1, vld1q_f32(x2 + i + 4));
        a3 = vfmaq_f32(a3, w0, vld1q_f32(x3 + i)); b3 = vfmaq_f32(b3, w1, vld1q_f32(x3 + i + 4));
    }
    out[0] = vaddvq_f32(vaddq_f32(a0, b0)); out[1] = vaddvq_f32(vaddq_f32(a1, b1));
    out[2] = vaddvq_f32(vaddq_f32(a2, b2)); out[3] = vaddvq_f32(vaddq_f32(a3, b3));
}

ROW_DRIVER(row_bf16, uint16_t, float, a->cols, dot_bf16, dot4_bf16)
static void task_bf16(void *p, int ith, int nth) { (void)ith; (void)nth; run_chunks(p, row_bf16); }

void gemm_bf16(const uint16_t *W, const float *x, float *y, int rows, int cols, int T, int use_threads) {
    gemm_args a = {W, x, y, rows, cols, T, 0};
    pool_run(task_bf16, &a, use_threads);
}

// ============================================================================
// Block quantization (llama.cpp's Q8_0 and Q4_0 formats)
// ============================================================================
// Weights are cut into blocks of 32 consecutive values that share one fp16 scale d:
//
//   Q8_0: w_i ≈ d * q_i,        q_i int8 in [-127, 127]   34 bytes / 32 weights = 8.5 bits
//   Q4_0: w_i ≈ d * (q_i - 8),  q_i 4-bit in [0, 15]      18 bytes / 32 weights = 4.5 bits
//
// The trick that makes them fast: we ALSO quantize the activation vector x to Q8_0, so
// each block's dot product is a pure int8 x int8 -> int32 sum. ARM's SDOT instruction
// (vdotq_s32) does 16 of those multiply-adds per instruction. Then one float multiply
// by d_w * d_x per block. (Most of the 4- and 8-bit kernels in llama.cpp work this way.)

#define QK 32

typedef struct { __fp16 d; int8_t qs[QK]; } block_q8_0;        // 34 bytes
typedef struct { __fp16 d; uint8_t qs[QK / 2]; } block_q4_0;   // 18 bytes: byte j = q[j] | q[j+16] << 4

_Static_assert(sizeof(block_q8_0) == 34, "q8_0 block size");
_Static_assert(sizeof(block_q4_0) == 18, "q4_0 block size");

// Quantize T rows of activations (each `cols` long) to Q8_0.
void quantize_q8_0(const float *x, block_q8_0 *out, int n_blocks) {
    for (int b = 0; b < n_blocks; b++) {
        const float *v = x + (size_t)b * QK;
        float32x4_t mx = vdupq_n_f32(0);
        for (int i = 0; i < QK; i += 4) mx = vmaxq_f32(mx, vabsq_f32(vld1q_f32(v + i)));
        float amax = vmaxvq_f32(mx);
        float d = amax / 127.f;
        float id = d ? 1.f / d : 0.f;
        out[b].d = (__fp16)d;
        for (int i = 0; i < QK; i += 4) {
            int32x4_t q = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(v + i), id));  // round to nearest
            int16x4_t q16 = vmovn_s32(q);
            out[b].qs[i + 0] = (int8_t)vget_lane_s16(q16, 0);
            out[b].qs[i + 1] = (int8_t)vget_lane_s16(q16, 1);
            out[b].qs[i + 2] = (int8_t)vget_lane_s16(q16, 2);
            out[b].qs[i + 3] = (int8_t)vget_lane_s16(q16, 3);
        }
    }
}

static inline float dot_q8_0_q8_0(const block_q8_0 *w, const block_q8_0 *x, int nb) {
    // Two blocks per iteration into two accumulators: the two halves are independent,
    // so the CPU overlaps their latencies (the same 4-accumulator idea as dot_f32).
    float32x4_t acc0 = vdupq_n_f32(0), acc1 = acc0;
    int b = 0;
    for (; b + 2 <= nb; b += 2) {
        const block_q8_0 *w0 = &w[b], *w1 = &w[b + 1], *x0 = &x[b], *x1 = &x[b + 1];
        int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w0->qs), vld1q_s8(x0->qs)),
                                 vld1q_s8(w0->qs + 16), vld1q_s8(x0->qs + 16));
        int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w1->qs), vld1q_s8(x1->qs)),
                                 vld1q_s8(w1->qs + 16), vld1q_s8(x1->qs + 16));
        acc0 = vmlaq_n_f32(acc0, vcvtq_f32_s32(p0), (float)w0->d * (float)x0->d);
        acc1 = vmlaq_n_f32(acc1, vcvtq_f32_s32(p1), (float)w1->d * (float)x1->d);
    }
    for (; b < nb; b++) {
        int32x4_t p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(w[b].qs), vld1q_s8(x[b].qs)),
                                vld1q_s8(w[b].qs + 16), vld1q_s8(x[b].qs + 16));
        acc0 = vmlaq_n_f32(acc0, vcvtq_f32_s32(p), (float)w[b].d * (float)x[b].d);
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
}

static inline int32x4_t dot_block_q4(const block_q4_0 *w, const block_q8_0 *x, uint8x16_t m4, int8x16_t s8) {
    uint8x16_t v = vld1q_u8(w->qs);
    int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, m4)), s8);   // weights 0..15
    int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), s8);  // weights 16..31
    return vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(x->qs)), hi, vld1q_s8(x->qs + 16));
}

static inline float dot_q4_0_q8_0(const block_q4_0 *w, const block_q8_0 *x, int nb) {
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const int8x16_t s8 = vdupq_n_s8(8);
    float32x4_t acc0 = vdupq_n_f32(0), acc1 = acc0;
    int b = 0;
    for (; b + 2 <= nb; b += 2) {
        int32x4_t p0 = dot_block_q4(&w[b], &x[b], m4, s8);
        int32x4_t p1 = dot_block_q4(&w[b + 1], &x[b + 1], m4, s8);
        acc0 = vmlaq_n_f32(acc0, vcvtq_f32_s32(p0), (float)w[b].d * (float)x[b].d);
        acc1 = vmlaq_n_f32(acc1, vcvtq_f32_s32(p1), (float)w[b + 1].d * (float)x[b + 1].d);
    }
    for (; b < nb; b++)
        acc0 = vmlaq_n_f32(acc0, vcvtq_f32_s32(dot_block_q4(&w[b], &x[b], m4, s8)), (float)w[b].d * (float)x[b].d);
    return vaddvq_f32(vaddq_f32(acc0, acc1));
}

// 4 tokens per weight block: the weight block is loaded (and for q4, unpacked) once.
static inline void dot4_q8_0_q8_0(const block_q8_0 *w, const block_q8_0 *x, int nb, float *out) {
    float32x4_t acc[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    for (int b = 0; b < nb; b++) {
        int8x16_t w0 = vld1q_s8(w[b].qs), w1 = vld1q_s8(w[b].qs + 16);
        float dw = (float)w[b].d;
        for (int j = 0; j < 4; j++) {
            const block_q8_0 *xb = &x[(size_t)j * nb + b];
            int32x4_t p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xb->qs)), w1, vld1q_s8(xb->qs + 16));
            acc[j] = vmlaq_n_f32(acc[j], vcvtq_f32_s32(p), dw * (float)xb->d);
        }
    }
    for (int j = 0; j < 4; j++) out[j] = vaddvq_f32(acc[j]);
}

static inline void dot4_q4_0_q8_0(const block_q4_0 *w, const block_q8_0 *x, int nb, float *out) {
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const int8x16_t s8 = vdupq_n_s8(8);
    float32x4_t acc[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    for (int b = 0; b < nb; b++) {
        uint8x16_t v = vld1q_u8(w[b].qs);
        int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, m4)), s8);
        int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), s8);
        float dw = (float)w[b].d;
        for (int j = 0; j < 4; j++) {
            const block_q8_0 *xb = &x[(size_t)j * nb + b];
            int32x4_t p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(xb->qs)), hi, vld1q_s8(xb->qs + 16));
            acc[j] = vmlaq_n_f32(acc[j], vcvtq_f32_s32(p), dw * (float)xb->d);
        }
    }
    for (int j = 0; j < 4; j++) out[j] = vaddvq_f32(acc[j]);
}

ROW_DRIVER(row_q8_0, block_q8_0, block_q8_0, a->cols / QK, dot_q8_0_q8_0, dot4_q8_0_q8_0)
static void task_q8_0(void *p, int ith, int nth) { (void)ith; (void)nth; run_chunks(p, row_q8_0); }

ROW_DRIVER(row_q4_0, block_q4_0, block_q8_0, a->cols / QK, dot_q4_0_q8_0, dot4_q4_0_q8_0)
static void task_q4_0(void *p, int ith, int nth) { (void)ith; (void)nth; run_chunks(p, row_q4_0); }

// x is f32 [T, cols]; it's quantized to Q8_0 into the caller-provided scratch buffer xq
// (T * cols/32 blocks) and then multiplied.
void gemm_q8_0(const block_q8_0 *W, const float *x, block_q8_0 *xq, float *y, int rows, int cols, int T, int use_threads) {
    quantize_q8_0(x, xq, T * (cols / QK));
    gemm_args a = {W, xq, y, rows, cols, T, 0};
    pool_run(task_q8_0, &a, use_threads);
}

void gemm_q4_0(const block_q4_0 *W, const float *x, block_q8_0 *xq, float *y, int rows, int cols, int T, int use_threads) {
    quantize_q8_0(x, xq, T * (cols / QK));
    gemm_args a = {W, xq, y, rows, cols, T, 0};
    pool_run(task_q4_0, &a, use_threads);
}

// ============================================================================
// Dequantize to f32 (used for prefill, where T is large)
// ============================================================================
// Decode (T=1) is memory-bound: the kernels above read compact weights and win.
// Prefill (T=hundreds) is compute-bound: there, Apple's sgemm (which uses the AMX matrix
// units) beats our row-at-a-time dot products by a mile. So for big T we expand the
// weights to f32 into a scratch buffer, multithreaded, and hand that to BLAS.

typedef struct { const void *W; float *out; int rows, cols, fmt; _Atomic int next; } deq_args;

static void deq_row(const deq_args *a, int r) {
    float *o = a->out + (size_t)r * a->cols;
    int nb = a->cols / QK;
    if (a->fmt == 1) {                                    // bf16
        const uint16_t *w = (const uint16_t *)a->W + (size_t)r * a->cols;
        for (int i = 0; i < a->cols; i += 8) {
            uint16x8_t v = vld1q_u16(w + i);
            vst1q_f32(o + i, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v), 16)));
            vst1q_f32(o + i + 4, vreinterpretq_f32_u32(vshll_high_n_u16(v, 16)));
        }
    } else if (a->fmt == 2) {                             // q8_0
        const block_q8_0 *w = (const block_q8_0 *)a->W + (size_t)r * nb;
        for (int b = 0; b < nb; b++) {
            float d = (float)w[b].d;
            for (int i = 0; i < QK; i++) o[b * QK + i] = d * w[b].qs[i];
        }
    } else {                                              // q4_0
        const block_q4_0 *w = (const block_q4_0 *)a->W + (size_t)r * nb;
        for (int b = 0; b < nb; b++) {
            float d = (float)w[b].d;
            for (int i = 0; i < QK / 2; i++) {
                o[b * QK + i] = d * ((w[b].qs[i] & 0x0F) - 8);
                o[b * QK + i + QK / 2] = d * ((w[b].qs[i] >> 4) - 8);
            }
        }
    }
}

static void task_deq(void *p, int ith, int nth) {
    (void)ith; (void)nth;
    deq_args *a = p;
    for (;;) {
        int r0 = atomic_fetch_add(&a->next, 1) * ROW_CHUNK;
        if (r0 >= a->rows) break;
        int r1 = r0 + ROW_CHUNK < a->rows ? r0 + ROW_CHUNK : a->rows;
        for (int r = r0; r < r1; r++) deq_row(a, r);
    }
}

// fmt: 1 = bf16, 2 = q8_0, 3 = q4_0
void dequantize_rows(const void *W, float *out, int rows, int cols, int fmt) {
    deq_args a = {W, out, rows, cols, fmt, 0};
    pool_run(task_deq, &a, 1);
}

// ============================================================================
// Paged attention for batched decode (step 7)
// ============================================================================
// B sequences each contribute ONE new query token. Their KV caches have different
// lengths and live in a shared pool of fixed-size blocks:
//
//     pool (one layer):  [num_blocks, kv_heads, BS, head_dim]
//     block_tables:      [B, max_blocks]   logical block i of seq b -> physical block id
//
// Token p of sequence b lives at block block_tables[b][p / BS], slot p % BS. This
// indirection is the whole of "PagedAttention": like a page table in virtual memory, a
// sequence's cache doesn't need to be contiguous, so memory is allocated one block at a
// time with no fragmentation.
//
// Softmax is computed online, one block at a time (running max m, running sum l, and a
// rescaled accumulator): no scratch buffer for the scores, a single pass over K and V.
// This is the same trick FlashAttention uses (DOC.md, step 10).

typedef struct {
    const float *q;            // [B, H, Hd]
    const float *kpool, *vpool;
    const int32_t *tables;     // [B, max_blocks]
    const int32_t *lens;       // [B] number of cached tokens to attend to (including the new one)
    float *out;                // [B, H, Hd]
    int B, H, K, Hd, BS, max_blocks;
    _Atomic int next;
} pattn_args;

static inline float dot_n(const float *a, const float *b, int n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0;
    for (int i = 0; i < n; i += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    return vaddvq_f32(vaddq_f32(s0, s1));
}

static void pattn_one(const pattn_args *a, int b, int h) {
    int Hd = a->Hd, BS = a->BS, kvh = h / (a->H / a->K), len = a->lens[b];
    const float *q = a->q + ((size_t)b * a->H + h) * Hd;
    const int32_t *table = a->tables + (size_t)b * a->max_blocks;
    float scale = 1.0f / sqrtf((float)Hd);
    float m = -INFINITY, l = 0.f, acc[256] = {0}, s[64];   // Hd <= 256, BS <= 64

    for (int start = 0; start < len; start += BS) {
        int n = len - start < BS ? len - start : BS;
        size_t base = (((size_t)table[start / BS] * a->K + kvh) * BS) * Hd;
        const float *kb = a->kpool + base, *vb = a->vpool + base;
        float mb = -INFINITY;
        for (int j = 0; j < n; j++) { s[j] = dot_n(q, kb + (size_t)j * Hd, Hd) * scale; mb = s[j] > mb ? s[j] : mb; }
        float m_new = mb > m ? mb : m;
        float corr = expf(m - m_new);                 // rescale what we accumulated so far
        l *= corr;
        float32x4_t c4 = vdupq_n_f32(corr);
        for (int d = 0; d < Hd; d += 4) vst1q_f32(acc + d, vmulq_f32(vld1q_f32(acc + d), c4));
        for (int j = 0; j < n; j++) {
            float p = expf(s[j] - m_new);
            l += p;
            float32x4_t p4 = vdupq_n_f32(p);
            const float *v = vb + (size_t)j * Hd;
            for (int d = 0; d < Hd; d += 4) vst1q_f32(acc + d, vfmaq_f32(vld1q_f32(acc + d), p4, vld1q_f32(v + d)));
        }
        m = m_new;
    }
    float *o = a->out + ((size_t)b * a->H + h) * Hd;
    float inv = 1.f / l;
    for (int d = 0; d < Hd; d++) o[d] = acc[d] * inv;
}

static void task_pattn(void *p, int ith, int nth) {
    (void)ith; (void)nth;
    pattn_args *a = p;
    for (;;) {
        int i = atomic_fetch_add(&a->next, 1);       // one (sequence, head) pair at a time
        if (i >= a->B * a->H) break;
        pattn_one(a, i / a->H, i % a->H);
    }
}

void paged_attention(const float *q, const float *kpool, const float *vpool, const int32_t *tables,
                     const int32_t *lens, float *out, int B, int H, int K, int Hd, int BS, int max_blocks) {
    pattn_args a = {q, kpool, vpool, tables, lens, out, B, H, K, Hd, BS, max_blocks, 0};
    pool_run(task_pattn, &a, 1);
}

// Scatter each sequence's new k, v ([B, K, Hd]) into its slot at position pos[b].
void paged_kv_write(const float *k, const float *v, float *kpool, float *vpool, const int32_t *tables,
                    const int32_t *pos, int B, int K, int Hd, int BS, int max_blocks) {
    for (int b = 0; b < B; b++) {
        int blk = tables[(size_t)b * max_blocks + pos[b] / BS], slot = pos[b] % BS;
        for (int h = 0; h < K; h++) {
            size_t dst = (((size_t)blk * K + h) * BS + slot) * Hd, src = ((size_t)b * K + h) * Hd;
            memcpy(kpool + dst, k + src, Hd * sizeof(float));
            memcpy(vpool + dst, v + src, Hd * sizeof(float));
        }
    }
}
