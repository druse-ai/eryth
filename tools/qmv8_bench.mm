// Prototype benchmark for the row-invariant tile matvec (kernels.metal DX 0x800000): a quantized decode matvec
// (MLX affine, 8- or 4-bit, groups of 64) for nt = 1..8 tokens, scalar (the engine's style: 4 rows per simdgroup,
// lanes over 16-column chunks, one fp32 FMA per weight per token) against an M = 8 simdgroup-matrix tile (tokens
// padded to 8; per group of 64 columns C = X * Q^T on 8x8 MMAs, then
// y += s * C + b * sum(x)). The tile's row r does not depend on the other rows (tools/row_invariance.mm), so one
// kernel serves every nt and a verify pass would equal sequential decode.
// Prints GPU us per call (200 calls per command buffer, median of 5) and GB/s of weight bytes, plus the max relative
// difference between the two kernels' outputs and whether the tile's token-0 row is identical for nt = 1 and nt = 8.
//
// build: clang++ -std=c++17 -O2 -fobjc-arc -framework Metal -framework Foundation tools/qmv8_bench.mm -o qmv8_bench
// usage: qmv8_bench [rows K bits]   (default 8192 2048 8)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static const char* SRC = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct P { uint rows, K, nt; };
// unpack 16 consecutive BITS-bit values starting at word pointer w
template <int BITS> inline void unpack16(device const uint* w, thread float* q) {
  if (BITS == 8) {
    uint4 v = *(device const uint4*)w;
    for (int j = 0; j < 4; ++j) for (int i = 0; i < 4; ++i) q[4 * j + i] = float((v[j] >> (8 * i)) & 255u);
  } else {
    uint2 v = *(device const uint2*)w;
    for (int j = 0; j < 2; ++j) for (int i = 0; i < 8; ++i) q[8 * j + i] = float((v[j] >> (4 * i)) & 15u);
  }
}
// scalar: one simdgroup = 4 rows; lane handles 16-column chunks c = lane, lane+32, ...; NT tokens
template <int BITS, int NT> kernel void mvs(device const uint* W [[buffer(0)]], device const bfloat* S [[buffer(1)]],
    device const bfloat* B [[buffer(2)]], device const bfloat* X [[buffer(3)]], device float* Y [[buffer(4)]],
    constant P& p [[buffer(5)]], uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = (tg * 4 + sg) * 4;
  if (row >= p.rows) return;
  const uint wpr = p.K * BITS / 32, G = p.K / 64;
  float acc[4][NT];
  for (int r = 0; r < 4; ++r) for (int t = 0; t < NT; ++t) acc[r][t] = 0.f;
  for (uint c = lane; c < p.K / 16; c += 32) {
    float q[4][16], s[4], b[4];
    for (int r = 0; r < 4; ++r) {
      unpack16<BITS>(W + (row + r) * wpr + c * (16 * BITS / 32), q[r]);
      s[r] = float(S[(row + r) * G + c / 4]); b[r] = float(B[(row + r) * G + c / 4]);
    }
    for (int t = 0; t < NT; ++t) {
      float x[16], xs = 0.f;
      for (int i = 0; i < 16; ++i) { x[i] = float(X[t * p.K + c * 16 + i]); xs += x[i]; }
      for (int r = 0; r < 4; ++r) {
        float d = 0.f;
        for (int i = 0; i < 16; ++i) d = fma(q[r][i], x[i], d);
        acc[r][t] += fma(s[r], d, b[r] * xs);
      }
    }
  }
  for (int r = 0; r < 4; ++r) for (int t = 0; t < NT; ++t) {
    float v = simd_sum(acc[r][t]);
    if (lane == 0) Y[t * p.rows + row + r] = v;
  }
}
// M = 8 tile: one simdgroup = 8 rows x 8 tokens over all K. Within a group of 64 columns, tile t's k-index i is
// column 8 i + t, so a lane's elements come from contiguous runs: A (tokens x k) lane (sm, sn..sn+1) reads
// X[sm][8 sn .. 8 sn + 16); B (k x rows) lane (sm, sn..sn+1) reads rows sn, sn+1 at columns 8 sm .. 8 sm + 8.
template <int BITS> kernel void mvt(device const uint* W [[buffer(0)]], device const bfloat* S [[buffer(1)]],
    device const bfloat* B [[buffer(2)]], device const bfloat* X [[buffer(3)]], device float* Y [[buffer(4)]],
    constant P& p [[buffer(5)]], uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row0 = (tg * 4 + sg) * 8;
  if (row0 >= p.rows) return;
  const uint wpr = p.K * BITS / 32, G = p.K / 64;
  const ushort qid = lane / 4, sm = (qid & 4) + (lane / 2) % 4, sn = (qid & 2) * 2 + (lane % 2) * 2;
  const bool live = sm < p.nt;  // token rows past nt are zero
  // epilogue element of this lane: C(token sm, rows sn, sn+1)
  float y0 = 0.f, y1 = 0.f;
  for (uint g = 0; g < G; ++g) {
    float xa[16];
    float xsum = 0.f;
    if (live) {
      device const bfloat* xp = X + sm * p.K + g * 64 + 8 * sn;
      for (int i = 0; i < 16; ++i) { xa[i] = float(xp[i]); }
    } else {
      for (int i = 0; i < 16; ++i) xa[i] = 0.f;
    }
    float qb0[8], qb1[8];
    {
      device const uint* w0 = W + (row0 + sn) * wpr + (g * 64 + 8 * sm) * BITS / 32;
      device const uint* w1 = W + (row0 + sn + 1) * wpr + (g * 64 + 8 * sm) * BITS / 32;
      if (BITS == 8) {
        uint2 a = *(device const uint2*)w0, b = *(device const uint2*)w1;
        for (int j = 0; j < 2; ++j) for (int i = 0; i < 4; ++i) { qb0[4 * j + i] = float((a[j] >> (8 * i)) & 255u); qb1[4 * j + i] = float((b[j] >> (8 * i)) & 255u); }
      } else {
        uint a = *w0, b = *w1;
        for (int i = 0; i < 8; ++i) { qb0[i] = float((a >> (4 * i)) & 15u); qb1[i] = float((b >> (4 * i)) & 15u); }
      }
    }
    simdgroup_float8x8 c = simdgroup_float8x8(0.f), am, bm;
    for (int t = 0; t < 8; ++t) {
      // A(sm, sn) = X[sm][8 sn + t], A(sm, sn + 1) = X[sm][8 (sn + 1) + t]
      am.thread_elements()[0] = xa[t]; am.thread_elements()[1] = xa[8 + t];
      // B(sm, sn) = Q[row sn][8 sm + t], B(sm, sn + 1) = Q[row sn + 1][8 sm + t]
      bm.thread_elements()[0] = qb0[t]; bm.thread_elements()[1] = qb1[t];
      simdgroup_multiply_accumulate(c, am, bm, c);
    }
    // sum of this token's 64 activations: lanes with the same sm hold 8 sn-pairs... reduce over the 4 lanes of the row
    float xs = 0.f;
    for (int i = 0; i < 16; ++i) xs += xa[i];
    // lanes sharing sm: their sn = 0,2,4,6 -> partners differ in lane bits (1 and 4) -> use shuffles
    xs += simd_shuffle_xor(xs, 1);
    xs += simd_shuffle_xor(xs, 8);
    xsum = xs;
    const float s0 = float(S[(row0 + sn) * G + g]), b0 = float(B[(row0 + sn) * G + g]);
    const float s1 = float(S[(row0 + sn + 1) * G + g]), b1 = float(B[(row0 + sn + 1) * G + g]);
    y0 += fma(s0, c.thread_elements()[0], b0 * xsum);
    y1 += fma(s1, c.thread_elements()[1], b1 * xsum);
  }
  if (sm < p.nt) { Y[sm * p.rows + row0 + sn] = y0; Y[sm * p.rows + row0 + sn + 1] = y1; }
}
#define I(B, NT) template [[host_name("mvs" #B "_" #NT)]] kernel void mvs<B, NT>(device const uint*, device const bfloat*, \
  device const bfloat*, device const bfloat*, device float*, constant P&, uint, uint, uint);
I(8,1) I(8,2) I(8,3) I(8,4) I(8,8) I(4,1) I(4,2) I(4,3) I(4,4) I(4,8)
template [[host_name("mvt8")]] kernel void mvt<8>(device const uint*, device const bfloat*, device const bfloat*, device const bfloat*, device float*, constant P&, uint, uint, uint);
template [[host_name("mvt4")]] kernel void mvt<4>(device const uint*, device const bfloat*, device const bfloat*, device const bfloat*, device float*, constant P&, uint, uint, uint);
)MSL";

static uint16_t f2bf(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return (uint16_t)(u >> 16); }

int main(int argc, char** argv) {
  @autoreleasepool {
    const uint32_t rows = argc > 1 ? atoi(argv[1]) : 8192, K = argc > 2 ? atoi(argv[2]) : 2048;
    const int bits = argc > 3 ? atoi(argv[3]) : 8;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    MTLCompileOptions* o = [MTLCompileOptions new];
    o.mathMode = MTLMathModeSafe;
    NSError* e = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(SRC) options:o error:&e];
    if (!lib) { printf("compile failed: %s\n", e.localizedDescription.UTF8String); return 1; }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    std::mt19937 rng(3);
    const uint32_t wpr = K * bits / 32, G = K / 64;
    id<MTLBuffer> bw = [dev newBufferWithLength:(size_t)rows * wpr * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bs = [dev newBufferWithLength:(size_t)rows * G * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bb = [dev newBufferWithLength:(size_t)rows * G * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bx = [dev newBufferWithLength:(size_t)8 * K * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> by = [dev newBufferWithLength:(size_t)8 * rows * 4 options:MTLResourceStorageModeShared];
    for (size_t i = 0; i < (size_t)rows * wpr; ++i) ((uint32_t*)bw.contents)[i] = rng();
    std::normal_distribution<float> nd(0.f, 1.f);
    for (size_t i = 0; i < (size_t)rows * G; ++i) { ((uint16_t*)bs.contents)[i] = f2bf(0.001f * (1 + std::abs(nd(rng)))); ((uint16_t*)bb.contents)[i] = f2bf(-0.1f * std::abs(nd(rng))); }
    for (size_t i = 0; i < (size_t)8 * K; ++i) ((uint16_t*)bx.contents)[i] = f2bf(nd(rng));
    auto time = [&](const std::string& fn, uint32_t nt, int tgs, std::vector<float>* out) {
      id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(fn.c_str())] error:&e];
      if (!ps) { printf("%s: %s\n", fn.c_str(), e.localizedDescription.UTF8String); exit(1); }
      uint32_t pr[3] = {rows, K, nt};
      std::vector<double> ts;
      for (int rep = 0; rep < 5; ++rep) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
        [en setComputePipelineState:ps];
        [en setBuffer:bw offset:0 atIndex:0]; [en setBuffer:bs offset:0 atIndex:1]; [en setBuffer:bb offset:0 atIndex:2];
        [en setBuffer:bx offset:0 atIndex:3]; [en setBuffer:by offset:0 atIndex:4]; [en setBytes:pr length:12 atIndex:5];
        const int calls = rep == 0 ? 1 : 200;
        for (int c = 0; c < calls; ++c) [en dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (rep == 0) { if (out) out->assign((float*)by.contents, (float*)by.contents + nt * rows); continue; }
        ts.push_back((cb.GPUEndTime - cb.GPUStartTime) / calls * 1e6);
      }
      std::sort(ts.begin(), ts.end());
      return ts[ts.size() / 2];
    };
    const double mb = ((double)rows * wpr * 4 + 2.0 * rows * G * 2) / 1e6;
    printf("device %s, %u x %u, %d-bit, %.1f MB of weights\n", dev.name.UTF8String, rows, K, bits, mb);
    std::vector<float> ys1, yt1, yt8, ys8;
    for (uint32_t nt : {1u, 2u, 3u, 4u, 8u}) {
      std::vector<float> ys, yt;
      double us_s = time("mvs" + std::to_string(bits) + "_" + std::to_string(nt), nt, (rows + 15) / 16, &ys);
      double us_t = time("mvt" + std::to_string(bits), nt, (rows + 31) / 32, &yt);
      double md = 0, mx = 0;
      for (size_t i = 0; i < ys.size(); ++i) { md = std::max(md, (double)std::abs(ys[i] - yt[i])); mx = std::max(mx, (double)std::abs(ys[i])); }
      printf("nt %u: scalar %7.1f us (%5.0f GB/s)  tile %7.1f us (%5.0f GB/s)  tile/scalar %.2f  max|diff| %.2e of %.2e\n",
             nt, us_s, mb / us_s * 1e3, us_t, mb / us_t * 1e3, us_t / us_s, md, mx);
      if (nt == 1) yt1 = yt;
      if (nt == 8) yt8 = yt;
    }
    int same = 0;
    for (uint32_t r = 0; r < rows; ++r) same += memcmp(&yt1[r], &yt8[r], 4) == 0;
    printf("tile: token-0 outputs identical for nt=1 and nt=8: %d/%u\n", same, rows);
  }
  return 0;
}
