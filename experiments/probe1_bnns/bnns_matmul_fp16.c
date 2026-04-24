// experiments/probe1_bnns/bnns_matmul_fp16.c — Probe 1 from apple-silicon-next-steps.md
//
// Measure BNNSMatMul fp16 throughput on (M, K) x (K, N) on this machine.
// Gates lever L2 (BNNSMatMul-based AE on CPU targeting ≤200 ms). The
// next-steps plan asks for (51, 1152) x (1152, 6912), which is the
// Gemma-300M MLP first-projection shape that dominates AE-CPU time.
//
// Target: ≥ 1.5 TFLOPS achieved. At or below 500 GFLOP/s — abandon L2.
//
// Build (stand-alone, no links to the rest of the project):
//   cc -O3 -arch arm64 -std=c11 -Wno-deprecated-declarations \
//       -o build/probe_bnns_matmul_fp16 experiments/probe1_bnns/bnns_matmul_fp16.c \
//       -framework Accelerate
//
// Run:
//   ./build/probe_bnns_matmul_fp16                     # default (51, 1152, 6912)
//   ./build/probe_bnns_matmul_fp16 51 1152 6912 20     # custom M K N iters
//
// BNNSMatMul is __API_DEPRECATED("Use BNNSGraph* APIs", macos 13-15) so
// -Wno-deprecated-declarations suppresses the noise; it remains callable.

#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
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

// Fill an fp16 buffer with small, numerically-clean values so we measure
// pure throughput rather than accidentally hit inf/nan during timing.
static void fill_fp16(__fp16* buf, size_t n, float scale) {
    for (size_t i = 0; i < n; ++i) {
        float v = ((float)(i % 17) - 8.0f) * (scale / 16.0f);
        buf[i] = (__fp16)v;
    }
}

int main(int argc, char** argv) {
    size_t M = (argc > 1) ? (size_t)atol(argv[1]) : 51;
    size_t K = (argc > 2) ? (size_t)atol(argv[2]) : 1152;
    size_t N = (argc > 3) ? (size_t)atol(argv[3]) : 6912;
    int    iters  = (argc > 4) ? atoi(argv[4]) : 20;
    int    warmup = (argc > 5) ? atoi(argv[5]) : 5;

    size_t bytesA = M * K * sizeof(__fp16);
    size_t bytesB = K * N * sizeof(__fp16);
    size_t bytesC = M * N * sizeof(__fp16);

    __fp16* A = (__fp16*)aligned_alloc(128, (bytesA + 127) & ~(size_t)127);
    __fp16* B = (__fp16*)aligned_alloc(128, (bytesB + 127) & ~(size_t)127);
    __fp16* C = (__fp16*)aligned_alloc(128, (bytesC + 127) & ~(size_t)127);
    if (!A || !B || !C) { fprintf(stderr, "alloc failed\n"); return 1; }
    fill_fp16(A, M * K, 0.5f);
    fill_fp16(B, K * N, 0.5f);
    memset(C, 0, bytesC);

    // Row-major 2D tensors via BNNSDataLayoutRowMajorMatrix:
    //   size[0] = cols, size[1] = rows,  (row, col) at col*stride[0] + row*stride[1]
    // Stride 0 → contiguous (stride[0]=1, stride[1]=cols).
    BNNSNDArrayDescriptor dA = {0};
    dA.layout    = BNNSDataLayoutRowMajorMatrix;
    dA.size[0]   = K;   // cols
    dA.size[1]   = M;   // rows
    dA.data      = A;
    dA.data_type = BNNSDataTypeFloat16;

    BNNSNDArrayDescriptor dB = {0};
    dB.layout    = BNNSDataLayoutRowMajorMatrix;
    dB.size[0]   = N;   // cols
    dB.size[1]   = K;   // rows
    dB.data      = B;
    dB.data_type = BNNSDataTypeFloat16;

    BNNSNDArrayDescriptor dC = {0};
    dC.layout    = BNNSDataLayoutRowMajorMatrix;
    dC.size[0]   = N;   // cols
    dC.size[1]   = M;   // rows
    dC.data      = C;
    dC.data_type = BNNSDataTypeFloat16;

    const bool transA = false, transB = false;
    const float alpha = 1.0f;

    ssize_t ws_bytes = BNNSMatMulWorkspaceSize(transA, transB, alpha, &dA, &dB, &dC, NULL);
    if (ws_bytes < 0) {
        fprintf(stderr, "BNNSMatMulWorkspaceSize -> %zd (invalid desc)\n", ws_bytes);
        return 2;
    }
    void* workspace = (ws_bytes > 0) ? aligned_alloc(128, ((size_t)ws_bytes + 127) & ~(size_t)127) : NULL;

    for (int w = 0; w < warmup; ++w) {
        int rc = BNNSMatMul(transA, transB, alpha, &dA, &dB, &dC, workspace, NULL);
        if (rc != 0) { fprintf(stderr, "warmup: BNNSMatMul -> %d\n", rc); return 3; }
    }

    double* ts = (double*)calloc((size_t)iters, sizeof(double));
    for (int i = 0; i < iters; ++i) {
        double s = ms_now();
        int rc = BNNSMatMul(transA, transB, alpha, &dA, &dB, &dC, workspace, NULL);
        ts[i] = ms_now() - s;
        if (rc != 0) { fprintf(stderr, "iter %d: BNNSMatMul -> %d\n", i, rc); return 4; }
    }
    qsort(ts, (size_t)iters, sizeof(double), cmp_double);
    double p50 = ts[iters / 2];
    double mn  = ts[0];
    double mx  = ts[iters - 1];
    double mean = 0.0;
    for (int i = 0; i < iters; ++i) mean += ts[i];
    mean /= (double)iters;

    // FLOPs per call: 2 * M * N * K (one multiply + one add per output element).
    double flops = 2.0 * (double)M * (double)N * (double)K;
    double gflops_p50 = (flops / 1e9) / (p50 / 1000.0);

    // Quick numeric sanity: make sure output has any non-zero and no NaN.
    double accum = 0.0;
    int nan_count = 0;
    for (size_t i = 0; i < M * N; ++i) {
        float v = (float)C[i];
        if (v != v) nan_count++;
        accum += (double)v;
    }

    printf("# BNNSMatMul fp16  M=%zu  K=%zu  N=%zu  (A=%.1fKB  B=%.1fMB  C=%.1fKB)\n",
           M, K, N, bytesA / 1024.0, bytesB / (1024.0 * 1024.0), bytesC / 1024.0);
    printf("# workspace = %zd bytes   warmup=%d  iters=%d\n", ws_bytes, warmup, iters);
    printf("# p50 = %.3f ms   min = %.3f ms   mean = %.3f ms   max = %.3f ms\n",
           p50, mn, mean, mx);
    printf("# throughput (p50) = %.2f GFLOP/s  (2*M*N*K = %.3f GFLOP per call)\n",
           gflops_p50, flops / 1e9);
    printf("# sanity: sum(C) = %.4g   NaN count = %d\n", accum, nan_count);

    double target_gflops = 1500.0;
    if (gflops_p50 >= target_gflops) {
        printf("# VERDICT: PASS — clears 1.5 TFLOPS gate (L2 plausible)\n");
    } else if (gflops_p50 >= 500.0) {
        printf("# VERDICT: MARGINAL — between 500 GFLOP/s and 1.5 TFLOPS (re-assess L2)\n");
    } else {
        printf("# VERDICT: FAIL — below 500 GFLOP/s gate (abandon L2)\n");
    }

    free(ts); free(A); free(B); free(C); free(workspace);
    return 0;
}
