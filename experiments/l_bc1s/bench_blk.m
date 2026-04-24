// bench_blk.m — load experiments/l_bc1s/outputs/l_ane_bc1s_blk00.mlpackage
// on ANE, feed it the canned fp16 input saved by export_blk.py, compare
// output cos vs the PyTorch reference, and time p50/p99 block latency
// over N iters after K warmups.
//
// Build:
//   clang -O3 -arch arm64 -fobjc-arc \
//       -framework Foundation -framework CoreML \
//       -o build/bench_l_bc1s experiments/l_bc1s/bench_blk.m
// Run from realtime-vla-mac-impl/:
//   ./build/bench_l_bc1s experiments/l_bc1s/outputs/l_ane_bc1s_blk00.mlpackage

#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <time.h>

static const size_t N_ELEM = 1 * 2048 * 1 * 304;  // 622592

static double ms_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec / 1e6;
}

static int cmp_d(const void* a, const void* b) {
    double x = *(const double*)a, y = *(const double*)b;
    return (x > y) - (x < y);
}

static NSData* loadBin(NSString* path) {
    NSError* e = nil;
    NSData* d = [NSData dataWithContentsOfFile:path options:0 error:&e];
    if (!d) { fprintf(stderr, "failed to load %s: %s\n", path.UTF8String, e.localizedDescription.UTF8String); return nil; }
    if (d.length != N_ELEM * 2) {
        fprintf(stderr, "%s: wrong size %zu (expected %zu)\n",
                path.UTF8String, (size_t)d.length, N_ELEM * 2);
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
            fprintf(stderr, "usage: %s <path/to/l_ane_bc1s_blk00.mlpackage> [warmup=5] [iters=30]\n", argv[0]);
            return 2;
        }
        NSString* pkgPath = [NSString stringWithUTF8String:argv[1]];
        int warmup = (argc >= 3) ? atoi(argv[2]) : 5;
        int iters  = (argc >= 4) ? atoi(argv[3]) : 30;

        NSURL* pkgURL = [NSURL fileURLWithPath:pkgPath];
        NSError* err = nil;
        NSURL* compURL = [MLModel compileModelAtURL:pkgURL error:&err];
        if (!compURL) { fprintf(stderr, "compile failed: %s\n", err.localizedDescription.UTF8String); return 1; }

        MLModelConfiguration* cfg = [MLModelConfiguration new];
        cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        MLModel* model = [MLModel modelWithContentsOfURL:compURL configuration:cfg error:&err];
        if (!model) { fprintf(stderr, "load failed: %s\n", err.localizedDescription.UTF8String); return 1; }

        // Reference tensors sit next to the mlpackage, under outputs/ref/.
        NSString* refDir = [[pkgPath stringByDeletingLastPathComponent]
                             stringByAppendingPathComponent:@"ref"];
        NSData* inBytes = loadBin([refDir stringByAppendingPathComponent:@"linear_in.bin"]);
        NSData* bcRef    = loadBin([refDir stringByAppendingPathComponent:@"bc1s_out.bin"]);
        NSData* bcRef16  = loadBin([refDir stringByAppendingPathComponent:@"bc1s_out_fp16.bin"]);
        NSData* linRef   = loadBin([refDir stringByAppendingPathComponent:@"linear_out.bin"]);
        if (!inBytes || !bcRef || !linRef) return 1;

        // Allocate input MLMultiArray once, wrap the canned fp16 bytes.
        NSArray<NSNumber*>* shape = @[@1, @2048, @1, @304];
        NSArray<NSNumber*>* strides = @[@622592, @304, @304, @1];
        MLMultiArray* xArr = [[MLMultiArray alloc] initWithDataPointer:(void*)inBytes.bytes
                                                                 shape:shape
                                                              dataType:MLMultiArrayDataTypeFloat16
                                                               strides:strides
                                                           deallocator:nil
                                                                 error:&err];
        if (!xArr) { fprintf(stderr, "xArr init: %s\n", err.localizedDescription.UTF8String); return 1; }

        // Find input name from model description (single input assumed).
        NSString* inName = nil;
        for (NSString* k in model.modelDescription.inputDescriptionsByName) { inName = k; break; }
        NSString* outName = nil;
        for (NSString* k in model.modelDescription.outputDescriptionsByName) { outName = k; break; }
        if (!inName || !outName) { fprintf(stderr, "model has no input/output\n"); return 1; }

        MLPredictionOptions* opts = [MLPredictionOptions new];
        MLDictionaryFeatureProvider* prov =
            [[MLDictionaryFeatureProvider alloc]
                initWithDictionary:@{inName: xArr} error:&err];
        if (!prov) { fprintf(stderr, "prov: %s\n", err.localizedDescription.UTF8String); return 1; }

        // Warmup.
        id<MLFeatureProvider> r = nil;
        for (int i = 0; i < warmup; ++i) {
            r = [model predictionFromFeatures:prov options:opts error:&err];
            if (!r) { fprintf(stderr, "warmup %d: %s\n", i, err.localizedDescription.UTF8String); return 1; }
        }

        // Correctness check on the last warmup output.
        MLMultiArray* yArr = [r featureValueForName:outName].multiArrayValue;
        if (!yArr || yArr.count != N_ELEM) {
            fprintf(stderr, "output shape unexpected: count=%ld\n", (long)yArr.count);
            return 1;
        }
        printf("[bench] output shape=%s  strides=%s  dtype=%ld\n",
               yArr.shape.description.UTF8String,
               yArr.strides.description.UTF8String,
               (long)yArr.dataType);

        // Read into a contiguous fp16 scratch using strided indexing so ANE's
        // internal layout (may differ from declared shape strides) is respected.
        __fp16* yBuf = (__fp16*)malloc(N_ELEM * sizeof(__fp16));
        const long* S = (const long*)malloc(0);  // placeholder, unused
        (void)S;
        NSArray<NSNumber*>* st = yArr.strides;
        size_t s0 = st[0].unsignedLongValue;
        size_t s1 = st[1].unsignedLongValue;
        size_t s2 = st[2].unsignedLongValue;
        size_t s3 = st[3].unsignedLongValue;
        const __fp16* yRaw = (const __fp16*)yArr.dataPointer;
        size_t idx = 0;
        for (size_t b = 0; b < 1; ++b)
          for (size_t c = 0; c < 2048; ++c)
            for (size_t h = 0; h < 1; ++h)
              for (size_t s = 0; s < 304; ++s)
                  yBuf[idx++] = yRaw[b*s0 + c*s1 + h*s2 + s*s3];

        double cosBC    = cosSimFP16(yBuf, (const __fp16*)bcRef.bytes,    N_ELEM);
        double cosBC16  = bcRef16 ? cosSimFP16(yBuf, (const __fp16*)bcRef16.bytes, N_ELEM) : -99;
        double cosLN    = cosSimFP16(yBuf, (const __fp16*)linRef.bytes,   N_ELEM);
        printf("[bench] cos(ANE, fp32-torch-BC1S) = %.7f\n", cosBC);
        printf("[bench] cos(ANE, fp16-torch-BC1S) = %.7f\n", cosBC16);
        printf("[bench] cos(ANE, fp32-torch-Linear) = %.7f\n", cosLN);

        // Raw-pointer cos for comparison (the original reading).
        const __fp16* yp = (const __fp16*)yArr.dataPointer;
        double cosBCraw = cosSimFP16(yp, (const __fp16*)bcRef.bytes,  N_ELEM);
        printf("[bench] cos(ANE,BC1S-torch,rawpointer)         = %.7f\n", cosBCraw);

        // Spot-check: first 8 elements.
        printf("[bench] ANE out  yBuf[0..7]  =");
        for (int i = 0; i < 8; ++i) printf(" %+7.4f", (float)yBuf[i]);
        printf("\n[bench] BC1S ref bc1s[0..7]  =");
        const __fp16* bp = (const __fp16*)bcRef.bytes;
        for (int i = 0; i < 8; ++i) printf(" %+7.4f", (float)bp[i]);
        printf("\n");
        free(yBuf);

        // Timing.
        double* ts = (double*)calloc((size_t)iters, sizeof(double));
        for (int i = 0; i < iters; ++i) {
            double s = ms_now();
            id<MLFeatureProvider> rr = [model predictionFromFeatures:prov options:opts error:&err];
            ts[i] = ms_now() - s;
            if (!rr) { fprintf(stderr, "iter %d: %s\n", i, err.localizedDescription.UTF8String); free(ts); return 1; }
        }
        qsort(ts, (size_t)iters, sizeof(double), cmp_d);
        double p50 = ts[iters / 2];
        double p99 = ts[(int)((double)iters * 0.99)];
        double mn  = ts[0], mx = ts[iters-1];
        printf("[bench] iters=%d warmup=%d  p50=%.3f ms  p99=%.3f ms  min=%.3f ms  max=%.3f ms\n",
               iters, warmup, p50, p99, mn, mx);
        free(ts);
        return 0;
    }
}
