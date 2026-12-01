// Hand-written CPU kernels for the hot loop of LLM inference: y = W @ x.
//
// Everything here computes, for T input vectors x_t (T=1 during decode):
//
//     y[t, r] = dot(W[r, :], x[t, :])        W: [rows, cols], row-major
//
// Variants, in the order the docs introduce them:
//   gemm_f32_naive   scalar C, 1 thread              -- the baseline a compiler gives you
//   gemm_f32         NEON SIMD + thread pool         -- docs/02
//   gemm_bf16        weights in bf16 (2 bytes)       -- docs/03
//   gemm_q8_0        weights in 8-bit blocks         -- docs/03
//   gemm_q4_0        weights in 4-bit blocks         -- docs/03
//
// Each row of W is visited once and dotted with all T inputs while it's hot in L1.
// That keeps the weight traffic at "read W once" for any T, which is what batching
// (docs/07) relies on.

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
// A decode step makes ~200 kernel calls, each only a few microseconds long. Creating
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

static void row_f32(const gemm_args *a, int r) {
    const float *w = (const float *)a->W + (size_t)r * a->cols;
    for (int t = 0; t < a->T; t++)
        a->y[(size_t)t * a->rows + r] = dot_f32(w, (const float *)a->x + (size_t)t * a->cols, a->cols);
}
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

static void row_bf16(const gemm_args *a, int r) {
    const uint16_t *w = (const uint16_t *)a->W + (size_t)r * a->cols;
    for (int t = 0; t < a->T; t++)
        a->y[(size_t)t * a->rows + r] = dot_bf16(w, (const float *)a->x + (size_t)t * a->cols, a->cols);
}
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

static void row_q8_0(const gemm_args *a, int r) {
    int nb = a->cols / QK;
    const block_q8_0 *w = (const block_q8_0 *)a->W + (size_t)r * nb;
    for (int t = 0; t < a->T; t++)
        a->y[(size_t)t * a->rows + r] = dot_q8_0_q8_0(w, (const block_q8_0 *)a->x + (size_t)t * nb, nb);
}
static void task_q8_0(void *p, int ith, int nth) { (void)ith; (void)nth; run_chunks(p, row_q8_0); }

static void row_q4_0(const gemm_args *a, int r) {
    int nb = a->cols / QK;
    const block_q4_0 *w = (const block_q4_0 *)a->W + (size_t)r * nb;
    for (int t = 0; t < a->T; t++)
        a->y[(size_t)t * a->rows + r] = dot_q4_0_q8_0(w, (const block_q8_0 *)a->x + (size_t)t * nb, nb);
}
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
