// bench_stack.m — D-lite: time the single-dispatch 18-layer L mlpackage.
//
// Loads experiments/l_stack/outputs/l_kv_stack.mlpackage on ANE, feeds
// it the canned input from ref/l_stack_input.bin, and measures p50/p99
// over N iters. Optionally validates the y-output's cos against the
// fp16 PyTorch reference.
//
// Build:
//   clang -O3 -arch arm64 -fobjc-arc -Wno-deprecated-declarations \
//       -framework Foundation -framework CoreML \
//       -o build/bench_l_stack experiments/l_stack/bench_stack.m
//
// Run from realtime-vla-mac-impl/:
//   ./build/bench_l_stack experiments/l_stack/outputs/l_kv_stack.mlpackage
//   [warmup=3] [iters=15]

#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

static const size_t Y_COUNT = 1 * 304 * 2048;  // 622592

static double ms_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec / 1e6;
}

static int cmp_d(const void* a, const void* b) {
    double x = *(const double*)a, y = *(const double*)b;
    return (x > y) - (x < y);
}

static NSData* loadBin(NSString* path, size_t expected) {
    NSError* e = nil;
    NSData* d = [NSData dataWithContentsOfFile:path options:0 error:&e];
    if (!d) {
        fprintf(stderr, "load failed %s: %s\n", path.UTF8String, e.localizedDescription.UTF8String);
        return nil;
    }
    if (d.length != expected) {
        fprintf(stderr, "%s: wrong size %zu (expected %zu)\n",
                path.UTF8String, (size_t)d.length, expected);
        return nil;
    }
    return d;
}

static double cosSimFP16(const __fp16* a, const __fp16* b, size_t n) {
    double sab = 0, saa = 0, sbb = 0;
    for (size_t i = 0; i < n; ++i) {
        double av = (double)a[i], bv = (double)b[i];
        sab += av * bv; saa += av * av; sbb += bv * bv;
    }
    return sab / (sqrt(saa) * sqrt(sbb) + 1e-12);
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 2) {
            fprintf(stderr, "usage: %s <l_kv_stack.mlpackage> [warmup=3] [iters=15]\n", argv[0]);
            return 2;
        }
        NSString* pkgPath = [NSString stringWithUTF8String:argv[1]];
        int warmup = (argc >= 3) ? atoi(argv[2]) : 3;
        int iters  = (argc >= 4) ? atoi(argv[3]) : 15;

        NSURL* pkgURL = [NSURL fileURLWithPath:pkgPath];
        NSError* err = nil;
        printf("[bench] compiling mlpackage (≈3.7 GB) — may take up to 30 s cold …\n");
        double cS = ms_now();
        NSURL* compURL = [MLModel compileModelAtURL:pkgURL error:&err];
        if (!compURL) {
            fprintf(stderr, "compile failed: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }
        double cE = ms_now();
        printf("[bench] compile: %.2f s\n", (cE - cS) / 1000.0);

        MLModelConfiguration* cfg = [MLModelConfiguration new];
        cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        if ([cfg respondsToSelector:@selector(setSpecializationStrategy:)]) {
            [cfg setValue:@(2) forKey:@"specializationStrategy"];  // FastPrediction
        }
        double lS = ms_now();
        MLModel* model = [MLModel modelWithContentsOfURL:compURL configuration:cfg error:&err];
        double lE = ms_now();
        if (!model) {
            fprintf(stderr, "load failed: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }
        printf("[bench] load:    %.2f s\n", (lE - lS) / 1000.0);

        NSString* refDir = [[pkgPath stringByDeletingLastPathComponent] stringByAppendingPathComponent:@"ref"];
        NSData* inBytes = loadBin([refDir stringByAppendingPathComponent:@"l_stack_input.bin"], Y_COUNT * 2);
        NSData* yRef    = loadBin([refDir stringByAppendingPathComponent:@"l_stack_y.bin"],     Y_COUNT * 2);
        if (!inBytes || !yRef) return 1;

        NSArray<NSNumber*>* shape = @[@1, @304, @2048];
        NSArray<NSNumber*>* strides = @[@(304 * 2048), @2048, @1];
        MLMultiArray* xArr = [[MLMultiArray alloc] initWithDataPointer:(void*)inBytes.bytes
                                                                 shape:shape
                                                              dataType:MLMultiArrayDataTypeFloat16
                                                               strides:strides
                                                           deallocator:nil
                                                                 error:&err];
        if (!xArr) { fprintf(stderr, "xArr: %s\n", err.localizedDescription.UTF8String); return 1; }

        NSString* inName = nil;
        for (NSString* k in model.modelDescription.inputDescriptionsByName) { inName = k; break; }

        MLPredictionOptions* opts = [MLPredictionOptions new];
        MLDictionaryFeatureProvider* prov =
            [[MLDictionaryFeatureProvider alloc]
                initWithDictionary:@{inName: xArr} error:&err];
        if (!prov) { fprintf(stderr, "prov: %s\n", err.localizedDescription.UTF8String); return 1; }

        printf("[bench] running %d warmup + %d timed iters …\n", warmup, iters);
        id<MLFeatureProvider> r = nil;
        double firstWarmup = 0;
        for (int i = 0; i < warmup; ++i) {
            double s = ms_now();
            r = [model predictionFromFeatures:prov options:opts error:&err];
            double elapsed = ms_now() - s;
            if (i == 0) firstWarmup = elapsed;
            if (!r) { fprintf(stderr, "warmup %d: %s\n", i, err.localizedDescription.UTF8String); return 1; }
        }
        printf("[bench] warmup[0] = %.2f ms  (subsequent iters are steady-state)\n", firstWarmup);

        // Cos check on the y output from the final warmup pass.
        MLMultiArray* yArr = [r featureValueForName:@"y"].multiArrayValue;
        if (yArr && yArr.count == Y_COUNT && yArr.dataType == MLMultiArrayDataTypeFloat16) {
            NSArray<NSNumber*>* st = yArr.strides;
            size_t s0 = st[0].unsignedLongValue;
            size_t s1 = st[1].unsignedLongValue;
            size_t s2 = st[2].unsignedLongValue;
            const __fp16* yRaw = (const __fp16*)yArr.dataPointer;
            __fp16* yBuf = (__fp16*)malloc(Y_COUNT * sizeof(__fp16));
            size_t idx = 0;
            for (size_t b = 0; b < 1; ++b)
              for (size_t l = 0; l < 304; ++l)
                for (size_t c = 0; c < 2048; ++c)
                    yBuf[idx++] = yRaw[b*s0 + l*s1 + c*s2];
            double cosY = cosSimFP16(yBuf, (const __fp16*)yRef.bytes, Y_COUNT);
            printf("[bench] cos(ANE-y, fp16-PyTorch-y) = %.7f  (gate ≥ 0.9999)\n", cosY);
            free(yBuf);
        } else {
            printf("[bench] [warn] could not stride-read y output for cos check\n");
        }

        double* ts = (double*)calloc((size_t)iters, sizeof(double));
        for (int i = 0; i < iters; ++i) {
            double s = ms_now();
            id<MLFeatureProvider> rr = [model predictionFromFeatures:prov options:opts error:&err];
            ts[i] = ms_now() - s;
            if (!rr) { fprintf(stderr, "iter %d: %s\n", i, err.localizedDescription.UTF8String); free(ts); return 1; }
        }
        qsort(ts, (size_t)iters, sizeof(double), cmp_d);
        double p50  = ts[iters / 2];
        double p99  = ts[(int)((double)iters * 0.99)];
        double p10  = ts[(int)((double)iters * 0.10)];
        double mn = ts[0], mx = ts[iters - 1];
        printf("\n[bench] 1-dispatch latency over %d iters (single predict → 18 blocks):\n", iters);
        printf("  p10=%.2f  p50=%.2f  p99=%.2f  min=%.2f  max=%.2f  ms\n",
               p10, p50, p99, mn, mx);
        printf("  baseline (18-call CoreML, status.md): 304.7 ms standalone / 303 ms concurrent\n");
        printf("  delta vs baseline standalone: %+.2f ms\n", p50 - 304.7);
        free(ts);
    }
    return 0;
}
