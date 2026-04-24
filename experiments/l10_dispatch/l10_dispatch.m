// experiments/l10_dispatch/l10_dispatch.m — Probe 7 Phase 2 (lever L10).
//
// Measure direct-ANE dispatch p50/p99 via maderix's _ANEInMemoryModel
// wrapper. A pass (p50 ≤ 120 µs) unblocks porting L-ANE off CoreML's
// Espresso/e5rt path, which currently pays ~200-400 µs per call.
//
// Shape: conv1x1 matmul (1, 2048, 1, 304) → (1, 2048, 1, 304) — matches
// the geometry of one L-block projection (q_proj or o_proj), so the
// measurement is directly relevant to lever L10's L-ANE cut.
//
// Build (no ARC — ane_runtime.h has `id` in a calloc'd struct):
//   clang -O3 -arch arm64 -fno-objc-arc -std=c11 \
//       -Wno-deprecated-declarations -Wno-incompatible-pointer-types \
//       -Ithird_party/ane_runtime \
//       -framework Foundation -framework IOSurface \
//       -o build/probe_l10_dispatch experiments/l10_dispatch/l10_dispatch.m
//
// Run from realtime-vla-mac-impl/:
//   ./build/probe_l10_dispatch | tee experiments/l10_dispatch/results/l10_dispatch.txt
//
// Flags (all optional, positional):
//   arg1 = in_ch   (default 2048)
//   arg2 = out_ch  (default 2048)
//   arg3 = spatial (default 304)
//   arg4 = iters   (default 1000)
//   arg5 = warmup  (default 50)

#import <Foundation/Foundation.h>
#include "ane_runtime.h"
#include "ane_mil_gen.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <sys/utsname.h>

static double us_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1e6 + (double)t.tv_nsec / 1e3;
}

static int cmp_d(const void* a, const void* b) {
    double x = *(const double*)a, y = *(const double*)b;
    return (x > y) - (x < y);
}

int main(int argc, char** argv) {
    int in_ch   = (argc >= 2) ? atoi(argv[1]) : 2048;
    int out_ch  = (argc >= 3) ? atoi(argv[2]) : 2048;
    int spatial = (argc >= 4) ? atoi(argv[3]) : 304;
    int iters   = (argc >= 5) ? atoi(argv[4]) : 1000;
    int warmup  = (argc >= 6) ? atoi(argv[5]) : 50;

    struct utsname u; uname(&u);
    printf("# L10 direct-ANE dispatch probe (maderix runtime)\n");
    printf("# host: %s %s  (expect Darwin 24.x on macOS 15)\n", u.sysname, u.release);
    printf("# shape: conv1x1  in=%d  out=%d  spatial=%d\n", in_ch, out_ch, spatial);
    printf("# weight bytes: %.2f MB  input bytes: %.2f MB  output bytes: %.2f MB\n",
           (double)(in_ch * out_ch * 2) / (1024.0 * 1024.0),
           (double)(in_ch * spatial * 2) / (1024.0 * 1024.0),
           (double)(out_ch * spatial * 2) / (1024.0 * 1024.0));
    printf("# warmup=%d  iters=%d  QoS=21 (UserInteractive)\n", warmup, iters);

    @autoreleasepool {
        ane_init();
        if (!g_ANEDesc || !g_ANEInMem || !g_ANEReq || !g_ANEIO) {
            fprintf(stderr, "\n[FAIL] ANE class resolution failed (private framework)\n");
            return 1;
        }

        // Build random fp32 weight matrix [out_ch, in_ch], fp16 input tensor.
        size_t nW = (size_t)out_ch * in_ch;
        float* Wf32 = (float*)malloc(nW * sizeof(float));
        srand(0);
        for (size_t i = 0; i < nW; ++i) {
            Wf32[i] = ((float)(rand() % 1024) / 512.0f - 1.0f) * 0.02f;  // ~N(0, 0.012)
        }
        size_t inBytes  = (size_t)in_ch  * spatial * sizeof(float);  // MIL declares fp32
        size_t outBytes = (size_t)out_ch * spatial * sizeof(float);
        float* xBuf = (float*)calloc(inBytes / sizeof(float), sizeof(float));
        for (size_t i = 0; i < inBytes / sizeof(float); ++i) {
            xBuf[i] = ((float)(rand() % 1024) / 512.0f - 1.0f);
        }
        float* yBuf = (float*)calloc(outBytes / sizeof(float), sizeof(float));

        NSString* milStr = mil_gen_conv(in_ch, out_ch, spatial);
        NSData*   milData = [milStr dataUsingEncoding:NSUTF8StringEncoding];
        NSData*   wData   = mil_build_weight_blob(Wf32, out_ch, in_ch);
        free(Wf32);

        size_t inputSizes[1]  = {inBytes};
        size_t outputSizes[1] = {outBytes};

        double cS = us_now();
        ANEKernel* k = ane_compile(milData, wData, 1, inputSizes, 1, outputSizes);
        double cE = us_now();
        if (!k) {
            fprintf(stderr, "\n[FAIL] ane_compile returned NULL — MIL/weights rejected\n");
            return 2;
        }
        printf("# compile+load: %.2f ms\n", (cE - cS) / 1000.0);

        // Prime the input IOSurface once (kept across iters; weights are baked).
        ane_write_input(k, 0, xBuf, inBytes);

        // Warmup.
        for (int w = 0; w < warmup; ++w) {
            if (!ane_eval(k)) {
                fprintf(stderr, "\n[FAIL] ane_eval warmup %d\n", w);
                ane_free(k); return 3;
            }
        }

        // Timed loop — each iter is one evaluateWithQoS: call.
        double* ts = (double*)calloc((size_t)iters, sizeof(double));
        for (int i = 0; i < iters; ++i) {
            double s = us_now();
            if (!ane_eval(k)) {
                fprintf(stderr, "\n[FAIL] ane_eval iter %d\n", i);
                ane_free(k); free(ts); return 4;
            }
            ts[i] = us_now() - s;
        }
        qsort(ts, (size_t)iters, sizeof(double), cmp_d);

        double p50 = ts[iters / 2];
        double p90 = ts[(int)((double)iters * 0.90)];
        double p99 = ts[(int)((double)iters * 0.99)];
        double mn = ts[0], mx = ts[iters - 1];
        double mean = 0;
        for (int i = 0; i < iters; ++i) mean += ts[i];
        mean /= iters;

        printf("\n## Results (1 evaluateWithQoS: call, microseconds)\n");
        printf("  p50   = %8.2f us\n", p50);
        printf("  p90   = %8.2f us\n", p90);
        printf("  p99   = %8.2f us\n", p99);
        printf("  min   = %8.2f us\n", mn);
        printf("  max   = %8.2f us\n", mx);
        printf("  mean  = %8.2f us\n", mean);

        // Sanity-check the output (non-NaN, non-all-zero).
        ane_read_output(k, 0, yBuf, outBytes);
        double ySum = 0; int nzCount = 0;
        for (size_t i = 0; i < outBytes / sizeof(float); ++i) {
            ySum += fabs((double)yBuf[i]);
            if (yBuf[i] != 0) nzCount++;
        }
        printf("\n## Sanity\n");
        printf("  sum|y| = %.3f   nonzero = %d / %zu\n",
               ySum, nzCount, outBytes / sizeof(float));

        printf("\n## Verdict\n");
        if (p50 <= 120.0) {
            printf("  PASS — p50 %.2f us ≤ 120 us gate. L10 port is feasible.\n", p50);
        } else if (p50 <= 300.0) {
            printf("  MARGINAL — p50 %.2f us; may still beat CoreML's 200-400 us tax.\n", p50);
        } else {
            printf("  FAIL — p50 %.2f us > 300 us. L10 is unlikely to beat CoreML here.\n", p50);
        }

        free(ts); free(xBuf); free(yBuf);
        ane_free(k);
    }
    return 0;
}
