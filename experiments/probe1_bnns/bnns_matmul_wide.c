// experiments/probe1_bnns/bnns_matmul_wide.c — Probe 8 (follow-on to Probe 1).
//
// Probe 1 showed BNNSMatMul fp16 on the AE MLP shape (51, 1152, 6912)
// clears only ~927 GFLOP/s because M=51 is too thin to saturate SME —
// AE-CPU's 254 ms sits within 5% of that ceiling and lever L2 was
// downgraded.
//
// Question for Probe 8: if we rebatch AE (e.g. 14 layers × 10 Euler
// steps fused into one taller GEMM, or AE's 51 tokens broadcast across
// the 10 Euler steps, or stride the layer blocks into a single call),
// does effective M go large enough to reach the ~1.5 TFLOPS gate? A
// yes here opens a direct-Accelerate AE-CPU path; a no commits the
// "shape-restructure doesn't save us" verdict and closes L2.
//
// Sweep: M ∈ {51, 102, 204, 510, 714, 1020, 1428, 2040}, K=1152, N=6912.
// We also report the corresponding effective batch dimensions given
// AE's 10 Euler × 14 layer × 51 suffix structure so the reader can
// match rows to fusion candidates.
//
// Build:
//   cc -O3 -arch arm64 -std=c11 -Wno-deprecated-declarations \
//       -o build/probe_bnns_wide experiments/probe1_bnns/bnns_matmul_wide.c \
//       -framework Accelerate
// Run:
//   ./build/probe_bnns_wide                  # full sweep
//   ./build/probe_bnns_wide 714 1152 6912    # single shape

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

static double run_one(size_t M, size_t K, size_t N, int iters, int warmup) {
    size_t bytesA = M * K * sizeof(__fp16);
    size_t bytesB = K * N * sizeof(__fp16);
    size_t bytesC = M * N * sizeof(__fp16);
    __fp16* A = (__fp16*)aligned_alloc(128, (bytesA + 127) & ~(size_t)127);
    __fp16* B = (__fp16*)aligned_alloc(128, (bytesB + 127) & ~(size_t)127);
    __fp16* C = (__fp16*)aligned_alloc(128, (bytesC + 127) & ~(size_t)127);
    if (!A || !B || !C) { fprintf(stderr, "alloc failed M=%zu\n", M); return -1.0; }
    fill_fp16(A, M * K, 0.5f);
    fill_fp16(B, K * N, 0.5f);
    memset(C, 0, bytesC);

    BNNSNDArrayDescriptor dA = {0};
    dA.layout = BNNSDataLayoutRowMajorMatrix;
    dA.size[0] = K; dA.size[1] = M; dA.data = A; dA.data_type = BNNSDataTypeFloat16;
    BNNSNDArrayDescriptor dB = {0};
    dB.layout = BNNSDataLayoutRowMajorMatrix;
    dB.size[0] = N; dB.size[1] = K; dB.data = B; dB.data_type = BNNSDataTypeFloat16;
    BNNSNDArrayDescriptor dC = {0};
    dC.layout = BNNSDataLayoutRowMajorMatrix;
    dC.size[0] = N; dC.size[1] = M; dC.data = C; dC.data_type = BNNSDataTypeFloat16;

    ssize_t ws_bytes = BNNSMatMulWorkspaceSize(false, false, 1.0f, &dA, &dB, &dC, NULL);
    void* workspace = (ws_bytes > 0) ? aligned_alloc(128, ((size_t)ws_bytes + 127) & ~(size_t)127) : NULL;

    for (int w = 0; w < warmup; ++w) {
        if (BNNSMatMul(false, false, 1.0f, &dA, &dB, &dC, workspace, NULL) != 0) {
            fprintf(stderr, "warmup fail M=%zu\n", M); free(A); free(B); free(C); free(workspace);
            return -1.0;
        }
    }
    double* ts = (double*)calloc((size_t)iters, sizeof(double));
    for (int i = 0; i < iters; ++i) {
        double s = ms_now();
        if (BNNSMatMul(false, false, 1.0f, &dA, &dB, &dC, workspace, NULL) != 0) {
            fprintf(stderr, "iter %d fail M=%zu\n", i, M);
            free(ts); free(A); free(B); free(C); free(workspace);
            return -1.0;
        }
        ts[i] = ms_now() - s;
    }
    qsort(ts, (size_t)iters, sizeof(double), cmp_double);
    double p50 = ts[iters / 2];
    free(ts); free(A); free(B); free(C); free(workspace);

    double flops = 2.0 * (double)M * (double)N * (double)K;
    double gflops_p50 = (flops / 1e9) / (p50 / 1000.0);
    return gflops_p50;
}

int main(int argc, char** argv) {
    if (argc == 4) {
        size_t M = (size_t)atol(argv[1]);
        size_t K = (size_t)atol(argv[2]);
        size_t N = (size_t)atol(argv[3]);
        double g = run_one(M, K, N, 20, 5);
        printf("M=%zu K=%zu N=%zu  %.1f GFLOP/s\n", M, K, N, g);
        return g > 0 ? 0 : 1;
    }

    size_t K = 1152, N = 6912;
    // M sweep. Annotations pick out the fusion candidate each row represents.
    struct { size_t M; const char* note; } rows[] = {
        {51,   "1 suffix pass (Probe 1 baseline)"},
        {102,  "2 suffix passes"},
        {204,  "4 suffix passes (1 Euler step, 4 of 14 layers)"},
        {510,  "10 Euler × 51 (fused across Euler steps, 1 layer)"},
        {714,  "14 layers × 51 (fused across layers, 1 Euler step)"},
        {1020, "20 suffix passes (2× Euler fuse)"},
        {1428, "14 layers × 102 (edge of SME L2 footprint)"},
        {2040, "40 suffix passes (full Euler × layers / 7)"},
    };
    const int nrows = (int)(sizeof(rows) / sizeof(rows[0]));

    printf("# BNNSMatMul fp16 wide-M sweep  K=%zu N=%zu (Gemma-300M MLP up-proj)\n", K, N);
    printf("# Each row reports p50 GFLOP/s over 20 iters (5 warmup).\n");
    printf("# Gate: ≥ 1500 GFLOP/s to open a direct-Accelerate AE-CPU path.\n");
    printf("# (Probe 1 verdict at M=51 was 927 GFLOP/s, below gate.)\n\n");
    printf("%-6s  %-50s  %12s\n", "M", "fusion candidate", "GFLOP/s (p50)");
    printf("%-6s  %-50s  %12s\n", "---", "----------------", "-------------");
    for (int i = 0; i < nrows; ++i) {
        double g = run_one(rows[i].M, K, N, 20, 5);
        printf("%-6zu  %-50s  %12.1f\n", rows[i].M, rows[i].note, g);
        fflush(stdout);
    }
    return 0;
}
