// fp32 and fp16 FMA peak per GPU: CH independent fma chains per thread (CH 4, 8, 16), no memory traffic in the loop.
// Build: clang++ -std=c++17 -O2 -fobjc-arc -framework Metal -framework Foundation tools/fma_peak.mm -o fma_peak
#import <Metal/Metal.h>
#include <cstdio>
#include <string>
static const char* src0 = R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void f(device float* out [[buffer(0)]], constant uint& iters [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  T a[CH], x = T(1.0001f) + T(gid & 7) * T(1e-6f), y = T(0.9999f);
  _Pragma("clang loop unroll(full)") for (int i = 0; i < CH; ++i) a[i] = T(i) * T(0.001f);
  for (uint it = 0; it < iters; ++it) {
    _Pragma("clang loop unroll(full)") for (int u = 0; u < 16; ++u)
      _Pragma("clang loop unroll(full)") for (int i = 0; i < CH; ++i) a[i] = fma(a[i], x, y);
  }
  float s = 0; _Pragma("clang loop unroll(full)") for (int i = 0; i < CH; ++i) s += float(a[i]);
  out[gid] = s;
}
)MSL";
int main() {
  id<MTLDevice> d = MTLCreateSystemDefaultDevice();
  id<MTLCommandQueue> q = [d newCommandQueue];
  for (const char* ty : {"float", "half"})
    for (int ch : {4, 8, 16}) {
      NSError* e = nil;
      const std::string src = std::string("#define T ") + ty + "\n#define CH " + std::to_string(ch) + "\n" + src0;
      id<MTLLibrary> lib = [d newLibraryWithSource:@(src.c_str()) options:nil error:&e];
      if (!lib) { printf("%s\n", e.description.UTF8String); return 1; }
      id<MTLComputePipelineState> p = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"f"] error:&e];
      const uint tg = 256, ntg = 40 * 64, iters = 1024;
      id<MTLBuffer> o = [d newBufferWithLength:tg * ntg * 4 options:MTLResourceStorageModeShared];
      double best = 0;
      for (int rep = 0; rep < 4; ++rep) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
        [en setComputePipelineState:p]; [en setBuffer:o offset:0 atIndex:0]; [en setBytes:&iters length:4 atIndex:1];
        [en dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
        const double s = cb.GPUEndTime - cb.GPUStartTime, fma = 16.0 * ch * iters * (double)tg * ntg;
        if (rep && fma / s > best) best = fma / s;
      }
      printf("%s, %2d chains: %.2f T fma/s (%.2f TFLOP/s)\n", ty, ch, best / 1e12, 2 * best / 1e12);
    }
}
