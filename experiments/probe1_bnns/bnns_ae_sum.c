// Probe 0: sum-of-BNNSMatMul cost at AE's exact shapes.
//
// Question: of AE-CPU's 253 ms standalone p50, how much is pure BNNS
// GEMM compute vs. CoreML dispatch / marshalling / wrappers?
//
// Counts per AE call (18 layers x 10 Euler steps = 180 layer-steps):
//   up       (M=51, K=1024, N=4096)  x 180
//   gate     (M=51, K=1024, N=4096)  x 180
//   down     (M=51, K=4096, N=1024)  x 180
//   q_proj   (M=51, K=1024, N=1024)  x 180   (Gemma-300M hidden=1024, h_dim approx 1024)
//   o_proj   (M=51, K=1024, N=1024)  x 180
//
// Also measured: batched M=918 (= 51 x 18) variants as the BNNS/AMX
// subagent recipe — tells us how much of the per-call dispatch would
// amortize if we could stack M (we can't for real AE, but it bounds
// the fusion headroom).
//
// Build:
//   cc -O3 -arch arm64 -std=c11 -Wno-deprecated-declarations \
//      -o build/probe_bnns_ae_sum \
//      experiments/probe1_bnns/bnns_ae_sum.c \
//      -framework Accelerate
//
// All shapes fp16. All workspaces preallocated once. Warmed 5 iters.

#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double ms_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec / 1e6;
}

static int cmp_double(const void* a, const void* b) {
    double x = *(const double*)a, y = *(const double*)b;
    return (x > y) - (x < y);
}

static void fill_fp16(__fp16* buf, size_t n, float scale) {
    for (size_t i = 0; i < n; ++i) {
        float v = ((float)(i % 17) - 8.0f) * (scale / 16.0f);
        buf[i] = (__fp16)v;
    }
}

// Row-major descriptor for (rows, cols) via BNNS's (cols, rows) convention.
static BNNSNDArrayDescriptor desc_rm(__fp16* p, size_t rows, size_t cols) {
    BNNSNDArrayDescriptor d = {0};
    d.layout    = BNNSDataLayoutRowMajorMatrix;
    d.size[0]   = cols;
    d.size[1]   = rows;
    d.data      = p;
    d.data_type = BNNSDataTypeFloat16;
    return d;
}

typedef struct {
    const char* name;
    size_t M, K, N;
    int count;
    __fp16 *A, *B, *C;
    void* ws;
    BNNSNDArrayDescriptor dA, dB, dC;
} shape_t;

static void shape_init(shape_t* s) {
    size_t bytesA = s->M * s->K * sizeof(__fp16);
    size_t bytesB = s->K * s->N * sizeof(__fp16);
    size_t bytesC = s->M * s->N * sizeof(__fp16);
    s->A = (__fp16*)aligned_alloc(128, (bytesA + 127) & ~(size_t)127);
    s->B = (__fp16*)aligned_alloc(128, (bytesB + 127) & ~(size_t)127);
    s->C = (__fp16*)aligned_alloc(128, (bytesC + 127) & ~(size_t)127);
    fill_fp16(s->A, s->M * s->K, 0.5f);
    fill_fp16(s->B, s->K * s->N, 0.5f);
    memset(s->C, 0, bytesC);
    s->dA = desc_rm(s->A, s->M, s->K);
    s->dB = desc_rm(s->B, s->K, s->N);
    s->dC = desc_rm(s->C, s->M, s->N);
    ssize_t ws_bytes = BNNSMatMulWorkspaceSize(false, false, 1.0f, &s->dA, &s->dB, &s->dC, NULL);
    s->ws = (ws_bytes > 0) ? aligned_alloc(128, ((size_t)ws_bytes + 127) & ~(size_t)127) : NULL;
    // Warm up this shape.
    for (int w = 0; w < 5; ++w) {
        (void)BNNSMatMul(false, false, 1.0f, &s->dA, &s->dB, &s->dC, s->ws, NULL);
    }
}

static double shape_time_n(shape_t* s, int n) {
    double start = ms_now();
    for (int i = 0; i < n; ++i) {
        (void)BNNSMatMul(false, false, 1.0f, &s->dA, &s->dB, &s->dC, s->ws, NULL);
    }
    return ms_now() - start;
}

int main(int argc, char** argv) {
    int iters = (argc > 1) ? atoi(argv[1]) : 20;

    shape_t shapes[] = {
        {"up",     51, 1024, 4096, 180, 0,0,0, 0, {0},{0},{0}},
        {"gate",   51, 1024, 4096, 180, 0,0,0, 0, {0},{0},{0}},
        {"down",   51, 4096, 1024, 180, 0,0,0, 0, {0},{0},{0}},
        {"q_proj", 51, 1024, 1024, 180, 0,0,0, 0, {0},{0},{0}},
        {"o_proj", 51, 1024, 1024, 180, 0,0,0, 0, {0},{0},{0}},
    };
    int nshapes = sizeof(shapes)/sizeof(shapes[0]);

    // Fused variants (up+gate combined into one matmul per layer-step).
    shape_t upgate_fused = {"up_gate_fused_N8192", 51, 1024, 8192, 180, 0,0,0,0,{0},{0},{0}};
    shape_t qkvo_fused   = {"qkvo_fused_N4096",    51, 1024, 4096, 180, 0,0,0,0,{0},{0},{0}};

    // Batched M variants (M=918 = 51*18): bounds amortization headroom.
    shape_t up_M918   = {"up_M918",   918, 1024, 4096, 10, 0,0,0,0,{0},{0},{0}};
    shape_t down_M918 = {"down_M918", 918, 4096, 1024, 10, 0,0,0,0,{0},{0},{0}};

    // Init everything.
    for (int i = 0; i < nshapes; ++i) shape_init(&shapes[i]);
    shape_init(&upgate_fused);
    shape_init(&qkvo_fused);
    shape_init(&up_M918);
    shape_init(&down_M918);

    printf("# Probe 0 — sum of BNNSMatMul at AE shapes (fp16, row-major).\n");
    printf("# iters per shape: %d; p50 reported over iters; each iter = count calls.\n\n", iters);
    printf("# %-24s  %4s %5s %5s  count  p50(ms)   per-call(ms)  GFLOP/s\n",
           "shape", "M", "K", "N");

    double sum_p50_perAE = 0.0;  // sum of per-AE-call cost across all shapes

    // Per-shape timing.
    for (int i = 0; i < nshapes; ++i) {
        shape_t* s = &shapes[i];
        double* ts = calloc(iters, sizeof(double));
        for (int j = 0; j < iters; ++j) ts[j] = shape_time_n(s, s->count);
        qsort(ts, iters, sizeof(double), cmp_double);
        double p50 = ts[iters / 2];
        double percall = p50 / (double)s->count;
        double flops_per_call = 2.0 * s->M * s->N * s->K;
        double gflops = (flops_per_call / 1e9) / (percall / 1000.0);
        printf("# %-24s  %4zu %5zu %5zu  %5d  %7.3f   %8.4f   %7.1f\n",
               s->name, s->M, s->K, s->N, s->count, p50, percall, gflops);
        sum_p50_perAE += p50;
        free(ts);
    }
    printf("\n# SUM of per-AE cost across {up, gate, down, q, o}: %.2f ms\n", sum_p50_perAE);
    printf("# AE current standalone (CoreML .cpuOnly): 253 ms\n");
    printf("# Estimated CoreML overhead: %.2f ms\n", 253.0 - sum_p50_perAE);

    // Fused variants: up+gate (N=8192 instead of 2 x N=4096).
    printf("\n# Fused variants (same total FLOPs as unfused pair):\n");
    {
        shape_t* s = &upgate_fused;
        double* ts = calloc(iters, sizeof(double));
        for (int j = 0; j < iters; ++j) ts[j] = shape_time_n(s, s->count);
        qsort(ts, iters, sizeof(double), cmp_double);
        double p50 = ts[iters / 2];
        printf("# %-24s  %4zu %5zu %5zu  %5d  %7.3f  (vs unfused up+gate = %.2f ms)\n",
               s->name, s->M, s->K, s->N, s->count, p50,
               shapes[0].count * (shape_time_n(&shapes[0], shapes[0].count) / shapes[0].count) * 2);
        free(ts);
    }
    {
        shape_t* s = &qkvo_fused;
        double* ts = calloc(iters, sizeof(double));
        for (int j = 0; j < iters; ++j) ts[j] = shape_time_n(s, s->count);
        qsort(ts, iters, sizeof(double), cmp_double);
        double p50 = ts[iters / 2];
        printf("# %-24s  %4zu %5zu %5zu  %5d  %7.3f  (vs unfused q+o = 2x q_proj)\n",
               s->name, s->M, s->K, s->N, s->count, p50);
        free(ts);
    }

    // Batched M=918 variants.
    printf("\n# M=918 batched variants (bounds dispatch-amortization headroom):\n");
    {
        shape_t* s = &up_M918;
        double* ts = calloc(iters, sizeof(double));
        for (int j = 0; j < iters; ++j) ts[j] = shape_time_n(s, s->count);
        qsort(ts, iters, sizeof(double), cmp_double);
        double p50 = ts[iters / 2];
        // 10 M=918 calls cover same FLOPs as 180 M=51 calls.
        double unfused_ms_180 = -1;
        for (int k = 0; k < nshapes; ++k) {
            if (strcmp(shapes[k].name, "up") == 0) {
                unfused_ms_180 = shape_time_n(&shapes[k], shapes[k].count);
                break;
            }
        }
        printf("# %-24s  %4zu %5zu %5zu  %5d  %7.3f  (vs 180x M=51 up = %.2f ms)\n",
               s->name, s->M, s->K, s->N, s->count, p50, unfused_ms_180);
        free(ts);
    }
    {
        shape_t* s = &down_M918;
        double* ts = calloc(iters, sizeof(double));
        for (int j = 0; j < iters; ++j) ts[j] = shape_time_n(s, s->count);
        qsort(ts, iters, sizeof(double), cmp_double);
        double p50 = ts[iters / 2];
        double unfused_ms_180 = -1;
        for (int k = 0; k < nshapes; ++k) {
            if (strcmp(shapes[k].name, "down") == 0) {
                unfused_ms_180 = shape_time_n(&shapes[k], shapes[k].count);
                break;
            }
        }
        printf("# %-24s  %4zu %5zu %5zu  %5d  %7.3f  (vs 180x M=51 down = %.2f ms)\n",
               s->name, s->M, s->K, s->N, s->count, p50, unfused_ms_180);
        free(ts);
    }

    printf("\n# VERDICT:\n");
    double headroom = 253.0 - sum_p50_perAE;
    if (headroom >= 40.0) {
        printf("#   STRONG PASS — %.1f ms CoreML overhead, direct-BNNS AE runner should land 25+ ms win.\n", headroom);
    } else if (headroom >= 20.0) {
        printf("#   PASS — %.1f ms CoreML overhead, direct-BNNS AE runner could land 15-20 ms win.\n", headroom);
    } else if (headroom >= 10.0) {
        printf("#   MARGINAL — only %.1f ms CoreML overhead, port effort vs win is tight.\n", headroom);
    } else {
        printf("#   FAIL — %.1f ms CoreML overhead, direct-BNNS is not the lever. Look at SME or BNNSGraph fusion.\n", headroom);
    }

    return 0;
}
