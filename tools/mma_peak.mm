// simdgroup MMA peak: 8x8 MMAs with fp32 accumulators on register operands, half and bfloat inputs.
// Build: clang++ -std=c++17 -O2 -fobjc-arc -framework Metal -framework Foundation tools/mma_peak.mm -o mma_peak
#import <Metal/Metal.h>
#include <cstdio>
#include <string>
static const char* src0 = R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void mma(device float* out [[buffer(0)]], constant uint& iters [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  simdgroup_matrix<MT, 8, 8> a[4], b[4];
  simdgroup_float8x8 c[4][4];
  for (int i = 0; i < 4; ++i) { a[i] = make_filled_simdgroup_matrix<MT, 8, 8>(MT(0.001f * i)); b[i] = make_filled_simdgroup_matrix<MT, 8, 8>(MT(0.002f)); }
  _Pragma("clang loop unroll(full)") for (int i = 0; i < 4; ++i) _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) c[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
  for (uint it = 0; it < iters; ++it) {
    _Pragma("clang loop unroll(full)") for (int i = 0; i < 4; ++i) _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j)
      simdgroup_multiply_accumulate(c[i][j], a[i], b[j], c[i][j]);
  }
  float s = 0; _Pragma("clang loop unroll(full)") for (int i = 0; i < 4; ++i) _Pragma("clang loop unroll(full)") for (int j = 0; j < 4; ++j) s += c[i][j].thread_elements()[0];
  out[gid] = s;
}
)MSL";
int main() {
  id<MTLDevice> d = MTLCreateSystemDefaultDevice();
  for (const char* ty : {"half", "bfloat"}) {
  NSError* e = nil;
  const std::string src = std::string("#define MT ") + ty + "\n" + src0;
  id<MTLLibrary> lib = [d newLibraryWithSource:@(src.c_str()) options:nil error:&e];
  if (!lib) { printf("%s\n", e.description.UTF8String); return 1; }
  id<MTLComputePipelineState> p = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mma"] error:&e];
  id<MTLCommandQueue> q = [d newCommandQueue];
  const uint tg = 256, ntg = 40 * 32, iters = 4096;
  id<MTLBuffer> o = [d newBufferWithLength:tg * ntg * 4 options:MTLResourceStorageModeShared];
  for (int rep = 0; rep < 4; ++rep) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
    [en setComputePipelineState:p]; [en setBuffer:o offset:0 atIndex:0]; [en setBytes:&iters length:4 atIndex:1];
    [en dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
    double s = cb.GPUEndTime - cb.GPUStartTime;
    double flops = 2.0 * 512 * 16 * iters * (double)(tg / 32) * ntg;
    printf("%s rep %d: %.3f ms, %.2f TFLOP/s (MMA, fp32 acc)\n", ty, rep, s * 1e3, flops / s / 1e12);
  }
  }
}
