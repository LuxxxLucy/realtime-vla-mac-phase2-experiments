// bench_variant.m — single-IO bench for G1 L-block ablation.
//
// Loads an mlpackage with one fp16 input "x" (1,304,2048) and one fp16
// output "y" (1,304,2048). Binds the canned input at outputs/x_in.bin,
// warms N_WARMUP iters, times N_ITERS iters, prints p50/p99.
//
// Build:
//   clang -O3 -arch arm64 -fobjc-arc \
//       -framework Foundation -framework CoreML \
//       -o realtime-vla-mac-impl/build/bench_l_ablation \
//       realtime-vla-mac-impl/experiments/l_ablation/bench_variant.m
// Run:
//   bench_l_ablation <pkg.mlpackage> <x_in.bin> [ane|gpu|cpu] [warmup] [iters]

#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdlib.h>

static const size_t SEQ    = 304;
static const size_t HIDDEN = 2048;
static const size_t N_ELEM = 1 * SEQ * HIDDEN;
static const size_t N_BYTES = N_ELEM * sizeof(__fp16);

static double ms_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec / 1e6;
}

static int cmp_d(const void* a, const void* b) {
    double x = *(const double*)a, y = *(const double*)b;
    return (x > y) - (x < y);
}

static MLComputeUnits parse_engine(const char* s) {
    if (strcmp(s, "ane") == 0) return MLComputeUnitsCPUAndNeuralEngine;
    if (strcmp(s, "gpu") == 0) return MLComputeUnitsCPUAndGPU;
    if (strcmp(s, "cpu") == 0) return MLComputeUnitsCPUOnly;
    if (strcmp(s, "all") == 0) return MLComputeUnitsAll;
    fprintf(stderr, "unknown engine %s\n", s);
    exit(2);
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 3) {
            fprintf(stderr,
                    "usage: %s <pkg.mlpackage> <x_in.bin> [ane|gpu|cpu] [warmup=5] [iters=30]\n",
                    argv[0]);
            return 2;
        }
        NSString* pkgPath = [NSString stringWithUTF8String:argv[1]];
        NSString* binPath = [NSString stringWithUTF8String:argv[2]];
        const char* engine = (argc >= 4) ? argv[3] : "ane";
        int warmup = (argc >= 5) ? atoi(argv[4]) : 5;
        int iters  = (argc >= 6) ? atoi(argv[5]) : 30;

        NSURL* pkgURL = [NSURL fileURLWithPath:pkgPath];
        NSError* err = nil;
        NSURL* compURL = [MLModel compileModelAtURL:pkgURL error:&err];
        if (!compURL) {
            fprintf(stderr, "compile failed: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }

        MLModelConfiguration* cfg = [MLModelConfiguration new];
        cfg.computeUnits = parse_engine(engine);
        // FastPrediction matches the shipped Pi0LPrefixKV config (L7) —
        // keeps the dispatch path identical so p50 deltas reflect per-op
        // work, not specialization strategy.
        if (@available(macOS 15.0, iOS 18.0, *)) {
            cfg.optimizationHints.specializationStrategy =
                MLSpecializationStrategyFastPrediction;
        }

        MLModel* model = [MLModel modelWithContentsOfURL:compURL configuration:cfg error:&err];
        if (!model) {
            fprintf(stderr, "load failed: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }

        // Load canned fp16 input bytes.
        NSData* inBytes = [NSData dataWithContentsOfFile:binPath options:0 error:&err];
        if (!inBytes || inBytes.length != N_BYTES) {
            fprintf(stderr, "bad input: %s (got %zu, need %zu)\n",
                    binPath.UTF8String, (size_t)(inBytes ? inBytes.length : 0), N_BYTES);
            return 1;
        }

        NSArray<NSNumber*>* shape   = @[@1, @(SEQ), @(HIDDEN)];
        NSArray<NSNumber*>* strides = @[@(SEQ * HIDDEN), @(HIDDEN), @1];
        MLMultiArray* xArr = [[MLMultiArray alloc] initWithDataPointer:(void*)inBytes.bytes
                                                                 shape:shape
                                                              dataType:MLMultiArrayDataTypeFloat16
                                                               strides:strides
                                                           deallocator:nil
                                                                 error:&err];
        if (!xArr) {
            fprintf(stderr, "xArr init: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }

        NSString* inName = nil, *outName = nil;
        for (NSString* k in model.modelDescription.inputDescriptionsByName)  { inName  = k; break; }
        for (NSString* k in model.modelDescription.outputDescriptionsByName) { outName = k; break; }
        if (!inName || !outName) {
            fprintf(stderr, "model has no input/output\n");
            return 1;
        }

        MLPredictionOptions* opts = [MLPredictionOptions new];
        MLDictionaryFeatureProvider* prov =
            [[MLDictionaryFeatureProvider alloc]
                initWithDictionary:@{inName: xArr} error:&err];
        if (!prov) {
            fprintf(stderr, "prov: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }

        // Warmup.
        id<MLFeatureProvider> r = nil;
        for (int i = 0; i < warmup; ++i) {
            r = [model predictionFromFeatures:prov options:opts error:&err];
            if (!r) {
                fprintf(stderr, "warmup %d: %s\n", i, err.localizedDescription.UTF8String);
                return 1;
            }
        }

        // Time N iters.
        double* ts = (double*)calloc((size_t)iters, sizeof(double));
        for (int i = 0; i < iters; ++i) {
            double s = ms_now();
            id<MLFeatureProvider> rr = [model predictionFromFeatures:prov options:opts error:&err];
            ts[i] = ms_now() - s;
            if (!rr) {
                fprintf(stderr, "iter %d: %s\n", i, err.localizedDescription.UTF8String);
                free(ts);
                return 1;
            }
        }
        qsort(ts, (size_t)iters, sizeof(double), cmp_d);
        double p50 = ts[iters / 2];
        double p99 = ts[(int)((double)iters * 0.99)];
        double mn  = ts[0], mx = ts[iters - 1];
        // Single line of machine-parseable output for run.sh to collect.
        printf("RESULT pkg=%s engine=%s warmup=%d iters=%d p50=%.3f p99=%.3f min=%.3f max=%.3f\n",
               pkgPath.lastPathComponent.UTF8String, engine, warmup, iters,
               p50, p99, mn, mx);
        free(ts);
        return 0;
    }
}
