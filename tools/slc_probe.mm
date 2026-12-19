// System-level-cache probe: GPU read bandwidth of a buffer of S MB read cold (after streaming 1 GiB of other data)
// and then read again at once, for S from 4 to 256 MB. A second read much faster than the first means S stays in the
// cache between two dispatches. Build: clang++ -std=c++17 -O2 -fobjc-arc -framework Metal -framework Foundation
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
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
  const size_t big = (size_t)1 << 30;
  id<MTLBuffer> flush = [d newBufferWithLength:big options:MTLResourceStorageModePrivate];
  id<MTLBuffer> a = [d newBufferWithLength:(size_t)256 << 20 options:MTLResourceStorageModePrivate];
  id<MTLBuffer> o = [d newBufferWithLength:64 options:MTLResourceStorageModeShared];
  auto read = [&](id<MTLComputeCommandEncoder> en, id<MTLBuffer> b, size_t bytes) {
    const uint n = (uint)(bytes / 16);
    [en setComputePipelineState:p]; [en setBuffer:b offset:0 atIndex:0]; [en setBuffer:o offset:0 atIndex:1];
    [en setBytes:&n length:4 atIndex:2];
    [en dispatchThreadgroups:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
  };
  for (size_t mb : {4ul, 8ul, 16ul, 32ul, 48ul, 64ul, 96ul, 128ul, 256ul}) {
    double t[2] = {1e9, 1e9};
    for (int rep = 0; rep < 5; ++rep) {
      { id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
        read(en, flush, big); [en endEncoding]; [cb commit]; [cb waitUntilCompleted]; }
      for (int k = 0; k < 2; ++k) {
        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
        read(en, a, mb << 20); [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
        t[k] = std::min(t[k], cb.GPUEndTime - cb.GPUStartTime);
      }
    }
    printf("%4zu MB: cold %.0f GB/s, again %.0f GB/s (best of 5)\n", mb, (mb << 20) / t[0] / 1e9, (mb << 20) / t[1] / 1e9);
  }
}
