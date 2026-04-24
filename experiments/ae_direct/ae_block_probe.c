// Stage A probe: single AE block in C + BNNS.
//
// Loads block-0 weights + suffix_embs + prefix_k[0] + prefix_v[0] from the
// Python exporter's weights/ dir; runs a single layer forward (matching
// paligemma_with_expert.forward's per-layer math); computes cos vs the
// PyTorch fp32 reference ae_ref_single_block.bin.
//
// Build:
//   cc -O3 -arch arm64 -std=c11 -Wno-deprecated-declarations \
//      -o build/ae_block_probe \
//      experiments/ae_direct/ae_block_probe.c \
//      -framework Accelerate
//
// Run:
//   ./build/ae_block_probe experiments/ae_direct/weights

#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const float RMS_EPS = 1e-6f;
static const float BIG_NEG = -2.3819763e38f;
static const int   HIDDEN = 1024;
static const int   HEAD_DIM = 256;
static const int   N_HEADS = 8;       // Q heads
static const int   N_KV_HEADS = 1;    // MQA
static const int   INTER = 4096;
static const int   PREFIX_LEN = 304;
static const int   SUFFIX_LEN = 51;
static const int   K_FULL = PREFIX_LEN + SUFFIX_LEN;  // 355
static const float ROPE_THETA = 10000.0f;

static double ms_now(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec / 1e6;
}

// macOS aligned_alloc requires size to be a multiple of alignment.
// This wrapper rounds up and aborts on NULL.
static void* aalloc(size_t bytes) {
    size_t rounded = (bytes + 127) & ~(size_t)127;
    void* p = aligned_alloc(128, rounded);
    if (!p) { fprintf(stderr, "aalloc(%zu -> %zu) failed\n", bytes, rounded); exit(99); }
    return p;
}

// --------- File I/O ----------------------------------------------------------

static void* read_file(const char* path, size_t expected_bytes) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "open %s: %s\n", path, strerror(errno)); return NULL; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    if (expected_bytes && (size_t)sz != expected_bytes) {
        fprintf(stderr, "size mismatch %s: got %ld, expected %zu\n", path, sz, expected_bytes);
        fclose(f); return NULL;
    }
    void* buf = aligned_alloc(128, ((size_t)sz + 127) & ~(size_t)127);
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fprintf(stderr, "read %s\n", path); fclose(f); free(buf); return NULL; }
    fclose(f);
    return buf;
}

static __fp16* load_fp16(const char* dir, const char* name, size_t n_elems) {
    char path[1024]; snprintf(path, sizeof(path), "%s/%s", dir, name);
    return (__fp16*)read_file(path, n_elems * sizeof(__fp16));
}

static int32_t* load_i32(const char* dir, const char* name, size_t n_elems) {
    char path[1024]; snprintf(path, sizeof(path), "%s/%s", dir, name);
    return (int32_t*)read_file(path, n_elems * sizeof(int32_t));
}

static uint8_t* load_u8(const char* dir, const char* name, size_t n_elems) {
    char path[1024]; snprintf(path, sizeof(path), "%s/%s", dir, name);
    return (uint8_t*)read_file(path, n_elems * sizeof(uint8_t));
}

static float* load_fp32(const char* dir, const char* name, size_t n_elems) {
    char path[1024]; snprintf(path, sizeof(path), "%s/%s", dir, name);
    return (float*)read_file(path, n_elems * sizeof(float));
}

// --------- BNNS matmul: C (M,N) = A (M,K) @ W^T (K,N); W stored (N,K) --------

// Workspace cache keyed by (M, K, N, transB) — matmul shapes are static across
// a 10-step x 18-layer AE forward, so ~8 distinct tuples cover everything.
typedef struct { size_t M, K, N; int transB; void* ws; size_t ws_bytes; } ws_entry_t;
static ws_entry_t ws_cache[32];
static int ws_cache_n = 0;

static void* ws_get(size_t M, size_t K, size_t N, int transB, size_t needed) {
    for (int i = 0; i < ws_cache_n; ++i) {
        ws_entry_t* e = &ws_cache[i];
        if (e->M == M && e->K == K && e->N == N && e->transB == transB && e->ws_bytes >= needed) return e->ws;
    }
    if (ws_cache_n >= 32) { fprintf(stderr, "ws_cache full\n"); exit(1); }
    ws_entry_t* e = &ws_cache[ws_cache_n++];
    e->M = M; e->K = K; e->N = N; e->transB = transB; e->ws_bytes = needed;
    e->ws = needed > 0 ? aalloc(needed) : NULL;
    return e->ws;
}

// A @ W^T: stored weight has shape (N, K) row-major (native nn.Linear layout).
static void matmul_xW_T(const __fp16* x, size_t M, size_t K,
                        const __fp16* W, size_t N, __fp16* out) {
    BNNSNDArrayDescriptor dA = { .layout = BNNSDataLayoutRowMajorMatrix, .data_type = BNNSDataTypeFloat16 };
    dA.size[0] = K; dA.size[1] = M; dA.data = (void*)x;
    BNNSNDArrayDescriptor dB = { .layout = BNNSDataLayoutRowMajorMatrix, .data_type = BNNSDataTypeFloat16 };
    dB.size[0] = K; dB.size[1] = N; dB.data = (void*)W;
    BNNSNDArrayDescriptor dC = { .layout = BNNSDataLayoutRowMajorMatrix, .data_type = BNNSDataTypeFloat16 };
    dC.size[0] = N; dC.size[1] = M; dC.data = out;
    ssize_t ws_bytes = BNNSMatMulWorkspaceSize(false, true, 1.0f, &dA, &dB, &dC, NULL);
    void* ws = ws_get(M, K, N, 1, ws_bytes > 0 ? (size_t)ws_bytes : 0);
    int rc = BNNSMatMul(false, true, 1.0f, &dA, &dB, &dC, ws, NULL);
    if (rc != 0) { fprintf(stderr, "BNNSMatMul rc=%d M=%zu K=%zu N=%zu\n", rc, M, K, N); exit(1); }
}

// A @ B (no transpose): B stored (K, N) row-major. For probs @ V.
static void matmul_xB(const __fp16* x, size_t M, size_t K,
                      const __fp16* B, size_t N, __fp16* out) {
    BNNSNDArrayDescriptor dA = { .layout = BNNSDataLayoutRowMajorMatrix, .data_type = BNNSDataTypeFloat16 };
    dA.size[0] = K; dA.size[1] = M; dA.data = (void*)x;
    BNNSNDArrayDescriptor dB = { .layout = BNNSDataLayoutRowMajorMatrix, .data_type = BNNSDataTypeFloat16 };
    dB.size[0] = N; dB.size[1] = K; dB.data = (void*)B;
    BNNSNDArrayDescriptor dC = { .layout = BNNSDataLayoutRowMajorMatrix, .data_type = BNNSDataTypeFloat16 };
    dC.size[0] = N; dC.size[1] = M; dC.data = out;
    ssize_t ws_bytes = BNNSMatMulWorkspaceSize(false, false, 1.0f, &dA, &dB, &dC, NULL);
    void* ws = ws_get(M, K, N, 0, ws_bytes > 0 ? (size_t)ws_bytes : 0);
    int rc = BNNSMatMul(false, false, 1.0f, &dA, &dB, &dC, ws, NULL);
    if (rc != 0) { fprintf(stderr, "BNNSMatMul(probs@V) rc=%d M=%zu K=%zu N=%zu\n", rc, M, K, N); exit(1); }
}

// --------- Ops in C ----------------------------------------------------------

// RMSNorm: y = x * (w + 1) / sqrt(mean(x^2) + eps)   — fp32 internals, fp16 out.
static void rms_norm(const __fp16* x, const __fp16* w, __fp16* y, int T, int D) {
    for (int t = 0; t < T; ++t) {
        const __fp16* xr = x + t * D;
        __fp16* yr = y + t * D;
        float ss = 0.0f;
        for (int d = 0; d < D; ++d) {
            float v = (float)xr[d];
            ss += v * v;
        }
        float inv = 1.0f / sqrtf(ss / (float)D + RMS_EPS);
        for (int d = 0; d < D; ++d) {
            float v = (float)xr[d];
            float scale = (float)w[d] + 1.0f;
            yr[d] = (__fp16)(v * inv * scale);
        }
    }
}

// gelu_pytorch_tanh: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
static void gelu_tanh_mul(const __fp16* gate, const __fp16* up, __fp16* out, int T, int D) {
    static const float SQRT_2_OVER_PI = 0.7978845608028654f;
    static const float GELU_C = 0.044715f;
    for (int i = 0; i < T * D; ++i) {
        float g = (float)gate[i];
        float u = (float)up[i];
        float t = SQRT_2_OVER_PI * (g + GELU_C * g * g * g);
        float gelu_g = 0.5f * g * (1.0f + tanhf(t));
        out[i] = (__fp16)(gelu_g * u);
    }
}

// Residual add: y = a + b (elementwise, fp16 in/out, fp32 accumulator).
static void residual_add(const __fp16* a, const __fp16* b, __fp16* y, int n) {
    for (int i = 0; i < n; ++i) y[i] = (__fp16)((float)a[i] + (float)b[i]);
}

// Apply RoPE to x of shape (T, H, D). positions has T int32 values.
// x_first_half rotates with x_second_half using (sin, cos) at freqs
// derived from timescale = ROPE_THETA ** (2i/D).
// Per-token per-head: for i in 0..D/2:
//   x1 = x[..i], x2 = x[..i + D/2]
//   out[..i]       = x1 * cos - x2 * sin
//   out[..i + D/2] = x2 * cos + x1 * sin
// cos/sin are recomputed per token (positions may differ).
static void apply_rope(__fp16* x, const int32_t* positions, int T, int H, int D) {
    int half = D / 2;
    // Pre-compute 1/timescale for each half-index: 1 / (theta ^ (2i/D)).
    float inv_ts[128];  // D/2 = 128 max
    if (half > 128) { fprintf(stderr, "D/2=%d > 128\n", half); exit(1); }
    for (int i = 0; i < half; ++i) {
        float exp_f = (2.0f / (float)D) * (float)i;
        inv_ts[i] = 1.0f / powf(ROPE_THETA, exp_f);
    }
    for (int t = 0; t < T; ++t) {
        float pos = (float)positions[t];
        for (int h = 0; h < H; ++h) {
            __fp16* row = x + (t * H + h) * D;
            for (int i = 0; i < half; ++i) {
                float radian = pos * inv_ts[i];
                float c = cosf(radian), s = sinf(radian);
                float x1 = (float)row[i];
                float x2 = (float)row[i + half];
                row[i]        = (__fp16)(x1 * c - x2 * s);
                row[i + half] = (__fp16)(x2 * c + x1 * s);
            }
        }
    }
}

// Attention with MQA (1 KV head broadcast to H Q heads).
// q: (Tq, H, D) contiguous; K, V: (Tk, 1, D) contiguous; mask: (Tq, Tk) uint8.
// Strategy: reshape q to (Tq*H, D) and compute Q @ K^T via BNNSMatMul for
// all heads at once (MQA allows this — all heads share the same K/V).
// Softmax in fp32 (per (token, head) row), then probs @ V via BNNSMatMul.
// out: (Tq, H, D) contiguous.
//
// Scratch buffers:
//   att_fp16: (Tq*H, Tk) fp16 — Q@K^T output, softmax input/output
//   probs_f32: (Tk) fp32 — per-row softmax workspace
static void attention_mqa_bnns(const __fp16* q, const __fp16* K, const __fp16* V,
                               const uint8_t* mask, int Tq, int Tk, int H, int D,
                               __fp16* att_fp16, __fp16* out) {
    float scale = 1.0f / sqrtf((float)D);

    // Q @ K^T: A=(Tq*H, D), B^T=(D, Tk) i.e. B=(Tk, D) stored row-major.
    matmul_xW_T(q, Tq * H, D, K, Tk, att_fp16);

    // Softmax per row with scaling and mask. Row i's (t, h) = (i / H, i % H).
    // Mask is per-token, shared across heads.
    float row_f32[K_FULL];
    for (int t = 0; t < Tq; ++t) {
        const uint8_t* mask_t = mask + t * Tk;
        for (int h = 0; h < H; ++h) {
            __fp16* row = att_fp16 + (t * H + h) * Tk;
            float m = -1e30f;
            for (int k = 0; k < Tk; ++k) {
                float v = (float)row[k] * scale;
                if (!mask_t[k]) v = BIG_NEG;
                row_f32[k] = v;
                if (v > m) m = v;
            }
            float sum = 0.0f;
            for (int k = 0; k < Tk; ++k) { row_f32[k] = expf(row_f32[k] - m); sum += row_f32[k]; }
            float inv_sum = 1.0f / sum;
            for (int k = 0; k < Tk; ++k) row[k] = (__fp16)(row_f32[k] * inv_sum);
        }
    }

    // probs @ V: (Tq*H, Tk) @ (Tk, D) = (Tq*H, D).
    matmul_xB(att_fp16, Tq * H, Tk, V, D, out);
}

// Cosine similarity between two equally-shaped buffers.
static double cos_sim_fp16_fp32(const __fp16* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double x = (double)(float)a[i], y = (double)b[i];
        dot += x * y; na += x * x; nb += y * y;
    }
    return dot / (sqrt(na) * sqrt(nb) + 1e-30);
}

static double max_abs_diff_fp16_fp32(const __fp16* a, const float* b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = fabs((double)(float)a[i] - (double)b[i]);
        if (d > m) m = d;
    }
    return m;
}

// --------- Main --------------------------------------------------------------

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <weights_dir>\n", argv[0]); return 1; }
    const char* W = argv[1];

    // --- Load inputs ---------------------------------------------------------
    __fp16* suffix_embs = load_fp16(W, "suffix_embs.bin", SUFFIX_LEN * HIDDEN);
    int32_t* suffix_pos = load_i32(W, "suffix_positions.bin", SUFFIX_LEN);
    uint8_t* suffix_mask = load_u8(W, "suffix_mask.bin", SUFFIX_LEN * SUFFIX_LEN);
    uint8_t* prefix_pad_2d = load_u8(W, "prefix_pad_2d.bin", SUFFIX_LEN * PREFIX_LEN);
    __fp16* prefix_k0 = load_fp16(W, "prefix_k_00.bin", PREFIX_LEN * N_KV_HEADS * HEAD_DIM);
    __fp16* prefix_v0 = load_fp16(W, "prefix_v_00.bin", PREFIX_LEN * N_KV_HEADS * HEAD_DIM);
    if (!suffix_embs || !prefix_k0 || !prefix_v0) { fprintf(stderr, "load input failed\n"); return 2; }

    // --- Load block-0 weights ------------------------------------------------
    __fp16* w_pre  = load_fp16(W, "block_00_pre_rms.bin", HIDDEN);
    __fp16* w_q    = load_fp16(W, "block_00_q.bin", N_HEADS * HEAD_DIM * HIDDEN);       // (2048, 1024)
    __fp16* w_k    = load_fp16(W, "block_00_k.bin", N_KV_HEADS * HEAD_DIM * HIDDEN);    // (256, 1024)
    __fp16* w_v    = load_fp16(W, "block_00_v.bin", N_KV_HEADS * HEAD_DIM * HIDDEN);    // (256, 1024)
    __fp16* w_o    = load_fp16(W, "block_00_o.bin", HIDDEN * N_HEADS * HEAD_DIM);       // (1024, 2048)
    __fp16* w_post = load_fp16(W, "block_00_post_rms.bin", HIDDEN);
    __fp16* w_gate = load_fp16(W, "block_00_gate.bin", INTER * HIDDEN);                 // (4096, 1024)
    __fp16* w_up   = load_fp16(W, "block_00_up.bin",   INTER * HIDDEN);                 // (4096, 1024)
    __fp16* w_down = load_fp16(W, "block_00_down.bin", HIDDEN * INTER);                 // (1024, 4096)
    if (!w_pre || !w_q || !w_k || !w_v || !w_o || !w_post || !w_gate || !w_up || !w_down) {
        fprintf(stderr, "load weights failed\n"); return 3;
    }

    // --- Allocate intermediate buffers ---------------------------------------
    __fp16* hidden = aalloc(SUFFIX_LEN * HIDDEN * sizeof(__fp16));
    __fp16* q      = aalloc(SUFFIX_LEN * N_HEADS * HEAD_DIM * sizeof(__fp16));
    __fp16* k_suf  = aalloc(SUFFIX_LEN * N_KV_HEADS * HEAD_DIM * sizeof(__fp16));
    __fp16* v_suf  = aalloc(SUFFIX_LEN * N_KV_HEADS * HEAD_DIM * sizeof(__fp16));
    __fp16* k_full = aalloc(K_FULL * N_KV_HEADS * HEAD_DIM * sizeof(__fp16));
    __fp16* v_full = aalloc(K_FULL * N_KV_HEADS * HEAD_DIM * sizeof(__fp16));
    __fp16* att    = aalloc(SUFFIX_LEN * N_HEADS * HEAD_DIM * sizeof(__fp16));
    __fp16* out    = aalloc(SUFFIX_LEN * HIDDEN * sizeof(__fp16));
    __fp16* x_mid  = aalloc(SUFFIX_LEN * HIDDEN * sizeof(__fp16));
    __fp16* gate_buf = aalloc(SUFFIX_LEN * INTER * sizeof(__fp16));
    __fp16* up_buf   = aalloc(SUFFIX_LEN * INTER * sizeof(__fp16));
    __fp16* mlp_buf  = aalloc(SUFFIX_LEN * INTER * sizeof(__fp16));
    __fp16* block_out = aalloc(SUFFIX_LEN * HIDDEN * sizeof(__fp16));

    // --- Build full mask (suffix_len, k_full) = [prefix_pad_2d | suffix_mask] ----
    uint8_t* full_mask = malloc((size_t)SUFFIX_LEN * K_FULL);
    for (int t = 0; t < SUFFIX_LEN; ++t) {
        memcpy(full_mask + t * K_FULL, prefix_pad_2d + t * PREFIX_LEN, PREFIX_LEN);
        memcpy(full_mask + t * K_FULL + PREFIX_LEN, suffix_mask + t * SUFFIX_LEN, SUFFIX_LEN);
    }

    // --- Warm BNNS -----------------------------------------------------------
    // Run the block once to warm workspaces / caches.
    int n_warmup = 10;
    int n_iters  = 200;

    // One-block forward lambda — inlined for simplicity.
    #define RUN_BLOCK() do { \
        rms_norm(suffix_embs, w_pre, hidden, SUFFIX_LEN, HIDDEN); \
        matmul_xW_T(hidden, SUFFIX_LEN, HIDDEN, w_q, N_HEADS * HEAD_DIM, q); \
        matmul_xW_T(hidden, SUFFIX_LEN, HIDDEN, w_k, N_KV_HEADS * HEAD_DIM, k_suf); \
        matmul_xW_T(hidden, SUFFIX_LEN, HIDDEN, w_v, N_KV_HEADS * HEAD_DIM, v_suf); \
        apply_rope(q,     suffix_pos, SUFFIX_LEN, N_HEADS,    HEAD_DIM); \
        apply_rope(k_suf, suffix_pos, SUFFIX_LEN, N_KV_HEADS, HEAD_DIM); \
        memcpy(k_full, prefix_k0, (size_t)PREFIX_LEN * N_KV_HEADS * HEAD_DIM * sizeof(__fp16)); \
        memcpy(k_full + PREFIX_LEN * N_KV_HEADS * HEAD_DIM, k_suf, \
               (size_t)SUFFIX_LEN * N_KV_HEADS * HEAD_DIM * sizeof(__fp16)); \
        memcpy(v_full, prefix_v0, (size_t)PREFIX_LEN * N_KV_HEADS * HEAD_DIM * sizeof(__fp16)); \
        memcpy(v_full + PREFIX_LEN * N_KV_HEADS * HEAD_DIM, v_suf, \
               (size_t)SUFFIX_LEN * N_KV_HEADS * HEAD_DIM * sizeof(__fp16)); \
        attention_mqa_bnns(q, k_full, v_full, full_mask, SUFFIX_LEN, K_FULL, \
                           N_HEADS, HEAD_DIM, att_scratch2, att); \
        matmul_xW_T(att, SUFFIX_LEN, N_HEADS * HEAD_DIM, w_o, HIDDEN, out); \
        residual_add(out, suffix_embs, out, SUFFIX_LEN * HIDDEN); \
        memcpy(x_mid, out, SUFFIX_LEN * HIDDEN * sizeof(__fp16)); \
        rms_norm(out, w_post, hidden, SUFFIX_LEN, HIDDEN); \
        matmul_xW_T(hidden, SUFFIX_LEN, HIDDEN, w_gate, INTER, gate_buf); \
        matmul_xW_T(hidden, SUFFIX_LEN, HIDDEN, w_up,   INTER, up_buf); \
        gelu_tanh_mul(gate_buf, up_buf, mlp_buf, SUFFIX_LEN, INTER); \
        matmul_xW_T(mlp_buf, SUFFIX_LEN, INTER, w_down, HIDDEN, out); \
        residual_add(out, x_mid, block_out, SUFFIX_LEN * HIDDEN); \
    } while (0)

    // Move att_scratch allocation out of the call loop (see bottom for original 1-shot path)
    __fp16* att_scratch2 = aalloc(SUFFIX_LEN * N_HEADS * K_FULL * sizeof(__fp16));
    for (int w = 0; w < n_warmup; ++w) RUN_BLOCK();

    double* ts = calloc(n_iters, sizeof(double));
    for (int i = 0; i < n_iters; ++i) {
        double s = ms_now();
        RUN_BLOCK();
        ts[i] = ms_now() - s;
    }
    // p50
    for (int i = 1; i < n_iters; ++i) {
        double x = ts[i]; int j = i - 1;
        while (j >= 0 && ts[j] > x) { ts[j+1] = ts[j]; --j; }
        ts[j+1] = x;
    }
    double p50 = ts[n_iters / 2];
    printf("[probe] single-block forward p50: %.3f ms  (over %d iters, warmup=%d)\n", p50, n_iters, n_warmup);
    printf("[probe] min: %.3f ms   max: %.3f ms\n", ts[0], ts[n_iters-1]);
    free(ts); free(att_scratch2);

    double t0 = ms_now();

    // 1. pre-RMSNorm
    rms_norm(suffix_embs, w_pre, hidden, SUFFIX_LEN, HIDDEN);

    // 2. q/k/v projections
    matmul_xW_T(hidden, SUFFIX_LEN, HIDDEN, w_q, N_HEADS * HEAD_DIM, q);
    matmul_xW_T(hidden, SUFFIX_LEN, HIDDEN, w_k, N_KV_HEADS * HEAD_DIM, k_suf);
    matmul_xW_T(hidden, SUFFIX_LEN, HIDDEN, w_v, N_KV_HEADS * HEAD_DIM, v_suf);

    // 3. RoPE on q and k_suf at suffix positions
    apply_rope(q, suffix_pos, SUFFIX_LEN, N_HEADS, HEAD_DIM);
    apply_rope(k_suf, suffix_pos, SUFFIX_LEN, N_KV_HEADS, HEAD_DIM);

    // 4. Concat prefix + suffix K and V
    memcpy(k_full, prefix_k0, (size_t)PREFIX_LEN * N_KV_HEADS * HEAD_DIM * sizeof(__fp16));
    memcpy(k_full + PREFIX_LEN * N_KV_HEADS * HEAD_DIM, k_suf,
           (size_t)SUFFIX_LEN * N_KV_HEADS * HEAD_DIM * sizeof(__fp16));
    memcpy(v_full, prefix_v0, (size_t)PREFIX_LEN * N_KV_HEADS * HEAD_DIM * sizeof(__fp16));
    memcpy(v_full + PREFIX_LEN * N_KV_HEADS * HEAD_DIM, v_suf,
           (size_t)SUFFIX_LEN * N_KV_HEADS * HEAD_DIM * sizeof(__fp16));

    // 5. Attention
    __fp16* att_scratch = aalloc(SUFFIX_LEN * N_HEADS * K_FULL * sizeof(__fp16));
    attention_mqa_bnns(q, k_full, v_full, full_mask, SUFFIX_LEN, K_FULL, N_HEADS, HEAD_DIM,
                       att_scratch, att);
    free(att_scratch);

    // 6. o_proj
    matmul_xW_T(att, SUFFIX_LEN, N_HEADS * HEAD_DIM, w_o, HIDDEN, out);

    // 7. Residual 1: out += suffix_embs
    residual_add(out, suffix_embs, out, SUFFIX_LEN * HIDDEN);

    // 8. Save x for 2nd residual
    memcpy(x_mid, out, SUFFIX_LEN * HIDDEN * sizeof(__fp16));

    // 9. post-RMSNorm
    rms_norm(out, w_post, hidden, SUFFIX_LEN, HIDDEN);

    // 10. gate/up, GELU*up, down
    matmul_xW_T(hidden, SUFFIX_LEN, HIDDEN, w_gate, INTER, gate_buf);
    matmul_xW_T(hidden, SUFFIX_LEN, HIDDEN, w_up,   INTER, up_buf);
    gelu_tanh_mul(gate_buf, up_buf, mlp_buf, SUFFIX_LEN, INTER);
    matmul_xW_T(mlp_buf, SUFFIX_LEN, INTER, w_down, HIDDEN, out);

    // 11. Residual 2
    residual_add(out, x_mid, block_out, SUFFIX_LEN * HIDDEN);

    double t1 = ms_now();
    printf("[probe] single-block forward: %.3f ms\n", t1 - t0);

    // --- Validate vs reference -----------------------------------------------
    float* ref = load_fp32(W, "ae_ref_single_block.bin", SUFFIX_LEN * HIDDEN);
    if (!ref) { fprintf(stderr, "load ref failed\n"); return 4; }
    double cos = cos_sim_fp16_fp32(block_out, ref, SUFFIX_LEN * HIDDEN);
    double mad = max_abs_diff_fp16_fp32(block_out, ref, SUFFIX_LEN * HIDDEN);
    printf("[probe] cos(C_block0, PyTorch fp32) = %.6f\n", cos);
    printf("[probe] max|diff|                    = %.4f\n", mad);

    if (cos >= 0.99) {
        printf("[probe] PASS — correctness gate cleared.\n");
    } else {
        printf("[probe] FAIL — correctness gate NOT cleared. Inspect the op order.\n");
    }

    // Per-op timing (warm, many iters) — comes next once correctness lands.
    return (cos >= 0.99) ? 0 : 5;
}
