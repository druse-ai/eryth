// Compare g_attn_pf from reference and candidate Metal sources on identical nonzero bf16 inputs.
// clang++ -std=c++17 -O2 -fobjc-arc -framework Metal -framework Foundation tools/glimmer_attn_check.mm -o build/check
// git show c4173b5:src/kernels_glimmer.metal > build/reference.metal
// build/check build/reference.metal src/kernels_glimmer.metal --long
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static void fail(NSString* message) {
  fprintf(stderr, "%s\n", message.UTF8String);
  exit(1);
}

int main(int argc, char** argv) {
  @autoreleasepool {
    const bool deep = argc == 4 && !strcmp(argv[3], "--long");
    if (!deep && argc != 3) fail(@"usage: check REFERENCE.metal CANDIDATE.metal [--long]");
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    MTLCompileOptions* opt = [MTLCompileOptions new];
    opt.languageVersion = MTLLanguageVersion3_2;
    opt.mathMode = MTLMathModeSafe;
    opt.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
    constexpr int n = 2;
    std::vector<id<MTLComputePipelineState>> kernels;
    id<MTLComputePipelineState> wide[n] = {};
    for (int i = 1; i <= n; ++i) {
      NSError* err = nil;
      NSString* src = [NSString stringWithContentsOfFile:@(argv[i]) encoding:NSUTF8StringEncoding error:&err];
      if (!src) fail(err.localizedDescription);
      id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opt error:&err];
      if (!lib) fail(err.localizedDescription);
      id<MTLFunction> f = [lib newFunctionWithName:@"g_attn_pf"];
      if (!f) fail(@"missing g_attn_pf");
      auto p = [dev newComputePipelineStateWithFunction:f error:&err];
      if (!p) fail(err.localizedDescription);
      kernels.push_back(p);
      if (i == 2 || deep) {
        NSString* name = i == 2 ? @"g_attn_pf64x2" : @"g_attn_pf64";
        auto fw = [lib newFunctionWithName:name];
        if (!fw) fail(name);
        wide[i - 1] = [dev newComputePipelineStateWithFunction:fw error:&err];
        if (!wide[i - 1]) fail(err.localizedDescription);
      }
    }
    // Default shader test shape. Exact-sized buffers exercise the last incomplete key and query tiles.
    constexpr unsigned heads = 32, qd = heads * 128, kvd = 2 * 128;
    std::mt19937 rng(7);
    auto buffer = [&](size_t count) {
      auto b = [dev newBufferWithLength:count * 2 options:MTLResourceStorageModeShared];
      if (!b) fail(@"allocation failed");
      return b;
    };
    auto input = [&](size_t count) {
      auto b = buffer(count);
      for (size_t i = 0; i < count; ++i) {
        uint32_t bits = rng();
        ((uint16_t*)b.contents)[i] = (bits & 0x8000) | (0x3e00 + (bits & 511));
      }
      return b;
    };
    struct Params { unsigned pos, nt, win, cap; };
    std::vector<Params> cases{{0, 2, 0, 2}, {31, 35, 0, 66}, {4093, 67, 2048, 4096},
                              {0, 1792, 0, 1792}, {2048, 2048, 0, 4096}, {32768, 1792, 0, 34560},
                              {65539, 1025, 0, 66564}, {131072, 1792, 0, 132864}};
    if (deep) {
      cases.push_back({524288, 1792, 0, 526080});
      cases.push_back({1000000, 1792, 0, 1001792});
    }
    for (Params p : cases) {
      @autoreleasepool {
        auto q = input(p.nt * qd), k = input(p.cap * kvd), v = input(p.cap * kvd);
        auto gate = input(p.nt * (2 * qd + 2 * kvd));
        auto ref = buffer(p.nt * qd), out = buffer(p.nt * qd);
        std::vector<std::vector<double>> times(n);
        for (int r = -1; r < 3; ++r) {
          for (int j = 0; j < n; ++j) {
            int i = (j + std::max(0, r)) % n;
            auto dst = i ? out : ref;
            memset(dst.contents, i ? 0xaa : 0x55, dst.length);
            auto cb = [queue commandBuffer];
            auto enc = [cb computeCommandEncoder];
            // Exercise the wide kernel even for short global tails.
            const bool useWide = wide[i] && !p.win;
            const unsigned rows = useWide ? 64 : 32;
            const unsigned threads = useWide && i == 0 ? 256 : 128;
            [enc setComputePipelineState:(useWide ? wide[i] : kernels[i])];
            [enc setBuffer:q offset:0 atIndex:0];
            [enc setBuffer:k offset:0 atIndex:1];
            [enc setBuffer:v offset:0 atIndex:2];
            [enc setBuffer:gate offset:0 atIndex:3];
            [enc setBuffer:dst offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((p.nt + rows - 1) / rows, heads, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) fail(cb.error.localizedDescription);
            if (r >= 0) times[i].push_back((cb.GPUEndTime - cb.GPUStartTime) * 1000);
          }
          if (memcmp(ref.contents, out.contents, ref.length))
            fail([NSString stringWithFormat:@"%@ differs at depth %u", @(argv[2]), p.pos]);
        }
        printf("depth %u, %u rows, window %u, bit-identical, ms median (min-max)\n", p.pos, p.nt, p.win);
        for (int i = 0; i < n; ++i) {
          auto& t = times[i];
          std::sort(t.begin(), t.end());
          printf("  %s %.3f (%.3f-%.3f)\n", argv[i + 1], t[1], t[0], t[2]);
        }
        fflush(stdout);
      }
    }
  }
}
