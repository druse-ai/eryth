// Read bandwidth probe (tools/glimmer_thermal.sh): every thread sums uint4 loads over a 4 GiB buffer (grid-stride);
// best GPU time of 5 per launch shape. Build: clang++ -std=c++17 -O2 -fobjc-arc -framework Metal -framework Foundation
#import <Metal/Metal.h>
#include <cstdio>
#include <algorithm>
#include <initializer_list>
static const char* src = R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void rd(device const uint4* a [[buffer(0)]], device uint* out [[buffer(1)]], constant uint& n [[buffer(2)]],
               uint gid [[thread_position_in_grid]], uint gs [[threads_per_grid]]) {
  uint4 s = 0;
  for (uint i = gid; i < n; i += gs) s += a[i];
  if ((s.x ^ s.y ^ s.z ^ s.w) == 0x12345678u) out[0] = 1;
}
)MSL";
int main() {
  id<MTLDevice> d = MTLCreateSystemDefaultDevice();
  NSError* e = nil;
  id<MTLLibrary> lib = [d newLibraryWithSource:@(src) options:nil error:&e];
  id<MTLComputePipelineState> p = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"rd"] error:&e];
  id<MTLCommandQueue> q = [d newCommandQueue];
  const size_t bytes = (size_t)4 << 30;
  id<MTLBuffer> a = [d newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
  id<MTLBuffer> o = [d newBufferWithLength:64 options:MTLResourceStorageModeShared];
  { id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
    [b fillBuffer:a range:NSMakeRange(0, bytes) value:1]; [b endEncoding]; [cb commit]; [cb waitUntilCompleted]; }
  const uint n = (uint)(bytes / 16);
  for (uint tgs : {256u, 1024u}) for (uint ntg : {1024u, 4096u, 16384u}) {
    double best = 1e9;
    for (int rep = 0; rep < 5; ++rep) {
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
      [en setComputePipelineState:p]; [en setBuffer:a offset:0 atIndex:0]; [en setBuffer:o offset:0 atIndex:1];
      [en setBytes:&n length:4 atIndex:2];
      [en dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
      [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
      best = std::min(best, cb.GPUEndTime - cb.GPUStartTime);
    }
    printf("tg %u x %u: %.1f GB/s (best of 5, 4 GiB)\n", ntg, tgs, bytes / best / 1e9);
  }
}
