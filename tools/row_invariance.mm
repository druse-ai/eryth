// Row-invariance check for a fixed-M decode matmul (kernels.metal DX 0x800000): does a matrix-unit matmul give
// row r of the output bit for bit the same whatever the other rows of the tile hold and wherever in the tile the
// row sits?
// If yes, decode can run every dense projection as an M-row tile (rows = the pass's tokens, the rest zero) and a
// verify pass of nt tokens still reproduces sequential decode exactly.
//
// Tests, each on random bf16-representable activations X [M][K] and weights W [N][K] (K = 2048, N = 64):
//   sg8   simdgroup_float8x8 multiply-accumulate, M = 8, fp32 inputs
//   sgh8  simdgroup_half8x8, M = 8, half inputs, fp32 accumulate (via float8x8 destination)
//   naxM  Metal 4 tensor-op matmul2d (MetalPerformancePrimitives), half inputs, fp32 accumulate, M = 16 and 32
// For each: (a) reference Y; (b) rows 1..M-1 replaced by other random rows; (c) rows 1..M-1 zero; (d) row 0's
// activations moved to row M-1 (others random). Prints how many of the N outputs of the tracked row match bit for bit.
//
// build: clang++ -std=c++17 -O2 -fobjc-arc -framework Metal -framework Foundation tools/row_invariance.mm -o row_invariance
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static const char* SRC = R"MSL(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
constant uint K = 2048, N = 64;
// one simdgroup per 8 output columns; Y[8][N] = X[8][K] W[N][K]^T
kernel void sg8(device const float* X [[buffer(0)]], device const float* W [[buffer(1)]], device float* Y [[buffer(2)]],
                uint tg [[threadgroup_position_in_grid]]) {
  simdgroup_float8x8 acc = simdgroup_float8x8(0.f), a, b;
  for (uint k = 0; k < K; k += 8) {
    simdgroup_load(a, X + k, K);
    simdgroup_load(b, W + tg * 8 * K + k, K, ulong2(0, 0), true);  // transposed: b[k][n] = W[n][k]
    simdgroup_multiply_accumulate(acc, a, b, acc);
  }
  simdgroup_store(acc, Y + tg * 8, N);
}
kernel void sgh8(device const half* X [[buffer(0)]], device const half* W [[buffer(1)]], device float* Y [[buffer(2)]],
                 uint tg [[threadgroup_position_in_grid]]) {
  simdgroup_float8x8 acc = simdgroup_float8x8(0.f);
  simdgroup_half8x8 a, b;
  for (uint k = 0; k < K; k += 8) {
    simdgroup_load(a, X + k, K);
    simdgroup_load(b, W + tg * 8 * K + k, K, ulong2(0, 0), true);
    simdgroup_multiply_accumulate(acc, a, b, acc);
  }
  simdgroup_store(acc, Y + tg * 8, N);
}
// tensor-op matmul2d over the whole problem: M x N output, K reduction, from device tensors; one threadgroup
template <int M> kernel void nax(device half* X [[buffer(0)]], device half* W [[buffer(1)]], device float* Y [[buffer(2)]]) {
  using tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
  using tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>;
  tA a(X, dextents<int32_t, 2>(K, M));   // extents are (columns, rows): X is [M][K] row-major
  tA b(W, dextents<int32_t, 2>(K, N));   // W is [N][K]: used transposed
  tC c(Y, dextents<int32_t, 2>(N, M));
  constexpr auto desc = matmul2d_descriptor(M, N, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;
  op.run(a, b, c);
}
template [[host_name("nax16")]] kernel void nax<16>(device half*, device half*, device float*);
template [[host_name("nax32")]] kernel void nax<32>(device half*, device half*, device float*);
)MSL";

static float bfr(float f) {  // round to a bf16-representable value
  uint32_t u; memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); u &= 0xffff0000u; memcpy(&f, &u, 4); return f;
}

int main() {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    MTLCompileOptions* o = [MTLCompileOptions new];
    o.mathMode = MTLMathModeSafe;
    NSError* e = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(SRC) options:o error:&e];
    if (!lib) { printf("compile failed: %s\n", e.localizedDescription.UTF8String); return 1; }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    const int K = 2048, N = 64;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> W(N * K);
    for (auto& w : W) w = bfr(nd(rng) * 0.02f);
    printf("device %s\n", dev.name.UTF8String);
    struct T { const char* fn; int M; bool half_in; int grid; };
    for (T t : {T{"sg8", 8, false, N / 8}, T{"sgh8", 8, true, N / 8}, T{"nax16", 16, true, 1}, T{"nax32", 32, true, 1}}) {
      id<MTLFunction> f = [lib newFunctionWithName:@(t.fn)];
      id<MTLComputePipelineState> ps = f ? [dev newComputePipelineStateWithFunction:f error:&e] : nil;
      if (!ps) { printf("%-6s unavailable: %s\n", t.fn, e ? e.localizedDescription.UTF8String : "no function"); continue; }
      const int M = t.M;
      auto run = [&](const std::vector<float>& X) {
        const size_t es = t.half_in ? 2 : 4;
        id<MTLBuffer> bx = [dev newBufferWithLength:(size_t)M * K * es options:MTLResourceStorageModeShared];
        id<MTLBuffer> bw = [dev newBufferWithLength:(size_t)N * K * es options:MTLResourceStorageModeShared];
        id<MTLBuffer> by = [dev newBufferWithLength:(size_t)M * N * 4 options:MTLResourceStorageModeShared];
        if (t.half_in) {
          for (int i = 0; i < M * K; ++i) ((__fp16*)bx.contents)[i] = (__fp16)X[i];
          for (int i = 0; i < N * K; ++i) ((__fp16*)bw.contents)[i] = (__fp16)W[i];
        } else {
          memcpy(bx.contents, X.data(), (size_t)M * K * 4); memcpy(bw.contents, W.data(), (size_t)N * K * 4);
        }
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
        [en setComputePipelineState:ps];
        [en setBuffer:bx offset:0 atIndex:0]; [en setBuffer:bw offset:0 atIndex:1]; [en setBuffer:by offset:0 atIndex:2];
        [en dispatchThreadgroups:MTLSizeMake(t.grid, 1, 1) threadsPerThreadgroup:MTLSizeMake(t.grid == 1 ? 128 : 32, 1, 1)];
        [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.error) { printf("%s: %s\n", t.fn, cb.error.localizedDescription.UTF8String); exit(1); }
        return std::vector<float>((float*)by.contents, (float*)by.contents + M * N);
      };
      auto rnd = [&](std::vector<float>& X, int r) { for (int k = 0; k < K; ++k) X[r * K + k] = bfr(nd(rng)); };
      std::vector<float> X(M * K);
      for (int r = 0; r < M; ++r) rnd(X, r);
      const std::vector<float> ya = run(X);
      auto same = [&](const std::vector<float>& y, int r) {
        int s = 0;
        for (int n = 0; n < N; ++n) s += memcmp(&y[r * N + n], &ya[n], 4) == 0;
        return s;
      };
      std::vector<float> Xb = X; for (int r = 1; r < M; ++r) rnd(Xb, r);
      std::vector<float> Xc = X; for (int i = K; i < M * K; ++i) Xc[i] = 0.f;
      std::vector<float> Xd(M * K); for (int r = 0; r < M - 1; ++r) rnd(Xd, r);
      memcpy(&Xd[(M - 1) * K], &X[0], K * 4);
      double md = 0;  // max |difference| to an fp64 reference of row 0, for scale
      for (int n = 0; n < N; ++n) {
        double s = 0;
        for (int k = 0; k < K; ++k) s += (double)(t.half_in ? (float)(__fp16)X[k] : X[k]) * (t.half_in ? (float)(__fp16)W[n * K + k] : W[n * K + k]);
        md = std::max(md, std::abs(s - ya[n]));
      }
      printf("%-6s M=%-2d other rows changed %2d/%d  other rows zero %2d/%d  row moved to %d %2d/%d   (max |err| vs fp64 %.2e)\n",
             t.fn, M, same(run(Xb), 0), N, same(run(Xc), 0), N, M - 1, same(run(Xd), M - 1), N, md);
    }
  }
  return 0;
}
