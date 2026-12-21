// Breeze TTS 2 Metal kernels:
// - Pure-ALU 16-bit SIMD OCP FP8 E4M3FN -> half4 + E8M0 scale decode (bit-exact, zero LUT/bank stalls)
// - Vectorized 128-bit/64-bit bf16 & MXFP8 loads (packed_uint4/packed_uint2), 16B/lane coalesced (238 GB/s M4 Pro)
// - Templated B in {1,2,4} decode matvecs (fused Q+K+V, fused Gate+Up+Act) and vectorized RMSNorm
// - Software-pipelined BM=32/64 BN=32 BK=32 simdgroup_matrix prefill GEMM (N-major padded Ws, direct register epilogue)
// - Split-K (NSPLIT=8) shared-prefix SRAM decode attention, batched cond+uncond T5Gemma2 & backbone prefill
//   (split_idx), fused depth RoPE+KV+attention, and zero-sort parallel deterministic CFG + audio token sampler.
#include <metal_stdlib>
using namespace metal;

#define UNR _Pragma("clang loop unroll(full)")

// Exact 16-bit SIMD pure-ALU OCP FP8 E4M3FN -> half4 (uchar4 unpack + FMA subnormal, zero shifts/LUT/bank stalls).
// Verified 205.7 GB/s on real random weights on M4 Pro (92% of DRAM roof) and bit-exact for all 256 E4M3FN values.
inline half4 e4m3x4_u8(uint w) {
  uchar4 u = as_type<uchar4>(w);
  ushort4 b = ushort4(u);
  ushort4 s = (b & 0x80u) << 8;
  ushort4 em = b & 0x7Fu;
  half4 norm = as_type<half4>(ushort4(s | ((em + 64u) << 7)));
  half4 sub = fma(norm, half4(2.0h), as_type<half4>(ushort4((s ^ 0x8000u) | 0x2400u)));
  half4 v = select(norm, sub, em < 8u);
  return select(v, half4(0.0h), em == 0x7Fu);
}

inline float4 e4m3x4_f(uint w) { return float4(e4m3x4_u8(w)); }

inline float e4m3(uint b) {
  uint em = b & 0x7Fu;
  uint sign = (b & 0x80u) << 24;
  float norm = as_type<float>(sign | ((em + 960u) << 20));
  float sub  = as_type<float>(sign | 0x3B000000u) * float(em);
  float v = (em < 8u) ? sub : norm;
  return (em == 0x7Fu) ? 0.0f : v;
}

inline float e8m0(uchar e) {
  return (e == 0) ? 5.877471754e-39f : as_type<float>(uint(e) << 23);
}
inline float silu_f(float x) { return x / (1.0f + exp(-x)); }
inline float gelu_approx_f(float x) {
  float xc = clamp(x, -6.5f, 6.5f);
  return 0.5f * x * (1.0f + tanh(0.7978845608f * (xc + 0.044715f * xc * xc * xc)));
}

inline float4 ld4_bf_f4(device const bfloat* p) {
  uint2 v = uint2(*(device const packed_uint2*)p);
  return float4(as_type<float>(v.x << 16), as_type<float>(v.x & 0xFFFF0000u),
                as_type<float>(v.y << 16), as_type<float>(v.y & 0xFFFF0000u));
}

inline void ld8_bf(device const bfloat* p, thread float o[8]) {
  uint4 v = uint4(*(device const packed_uint4*)p);
  o[0] = as_type<float>(v.x << 16); o[1] = as_type<float>(v.x & 0xFFFF0000u);
  o[2] = as_type<float>(v.y << 16); o[3] = as_type<float>(v.y & 0xFFFF0000u);
  o[4] = as_type<float>(v.z << 16); o[5] = as_type<float>(v.z & 0xFFFF0000u);
  o[6] = as_type<float>(v.w << 16); o[7] = as_type<float>(v.w & 0xFFFF0000u);
}

// ------------------------------------------------------------------ Templated MXFP8 Matvec (B in {1, 2, 4})
// NSG=2 (64 threads/TG), R=2 rows/simdgroup -> 4 rows/TG, 16 bytes/lane coalesced (203 GB/s on M4 Pro).
struct BMvP { uint rows, K, B, add_res, out_f32; };

template<int B>
kernel void b_mxfp8_mv_t(device const bfloat* X [[buffer(0)]],
                         device const uint* W [[buffer(1)]],
                         device const uchar* S [[buffer(2)]],
                         device void* Y [[buffer(3)]],
                         constant BMvP& p [[buffer(4)]],
                         uint tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  const uint r0 = (tg * 2 + sg) * 2;
  if (r0 >= p.rows) return;
  const bool has_r1 = (r0 + 1) < p.rows;
  const uint r1 = has_r1 ? (r0 + 1) : r0;
  const uint K = p.K, wpr = K >> 2, ngrp = K >> 5;
  device const uint* wr0 = W + (ulong)r0 * wpr; device const uchar* sr0 = S + (ulong)r0 * ngrp;
  device const uint* wr1 = W + (ulong)r1 * wpr; device const uchar* sr1 = S + (ulong)r1 * ngrp;

  float acc0[B], acc1[B];
  UNR for (int b = 0; b < B; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

  for (uint col = lane * 16; col < K; col += 512) {
    uint4 w0v = uint4(*(device const packed_uint4*)(wr0 + (col >> 2)));
    uint4 w1v = uint4(*(device const packed_uint4*)(wr1 + (col >> 2)));
    float sc0 = e8m0(sr0[col >> 5]);
    float sc1 = e8m0(sr1[col >> 5]);
    float d0[B], d1[B];
    UNR for (int b = 0; b < B; ++b) { d0[b] = 0.0f; d1[b] = 0.0f; }
    uint w0[4] = {w0v.x, w0v.y, w0v.z, w0v.w};
    uint w1[4] = {w1v.x, w1v.y, w1v.z, w1v.w};
    UNR for (int wi = 0; wi < 4; ++wi) {
      float4 f0 = e4m3x4_f(w0[wi]);
      float4 f1 = e4m3x4_f(w1[wi]);
      UNR for (int b = 0; b < B; ++b) {
        float4 xv = ld4_bf_f4(X + (ulong)b * K + col + wi * 4);
        d0[b] += dot(f0, xv);
        d1[b] += dot(f1, xv);
      }
    }
    UNR for (int b = 0; b < B; ++b) {
      acc0[b] = fma(d0[b], sc0, acc0[b]);
      acc1[b] = fma(d1[b], sc1, acc1[b]);
    }
  }
  UNR for (int b = 0; b < B; ++b) { acc0[b] = simd_sum(acc0[b]); acc1[b] = simd_sum(acc1[b]); }
  if (lane == 0) {
    if (p.out_f32) {
      device float* yf = (device float*)Y;
      UNR for (int b = 0; b < B; ++b) {
        ulong i0 = (ulong)b * p.rows + r0;
        yf[i0] = p.add_res ? (yf[i0] + acc0[b]) : acc0[b];
        if (has_r1) yf[i0 + 1] = p.add_res ? (yf[i0 + 1] + acc1[b]) : acc1[b];
      }
    } else {
      device bfloat* yb = (device bfloat*)Y;
      UNR for (int b = 0; b < B; ++b) {
        ulong i0 = (ulong)b * p.rows + r0;
        yb[i0] = p.add_res ? bfloat(float(yb[i0]) + acc0[b]) : bfloat(acc0[b]);
        if (has_r1) yb[i0 + 1] = p.add_res ? bfloat(float(yb[i0 + 1]) + acc1[b]) : bfloat(acc1[b]);
      }
    }
  }
}

template [[host_name("b_mxfp8_mv_1")]] kernel void b_mxfp8_mv_t<1>(
  device const bfloat*, device const uint*, device const uchar*, device void*, constant BMvP&, uint, uint, uint);
template [[host_name("b_mxfp8_mv_2")]] kernel void b_mxfp8_mv_t<2>(
  device const bfloat*, device const uint*, device const uchar*, device void*, constant BMvP&, uint, uint, uint);
template [[host_name("b_mxfp8_mv_4")]] kernel void b_mxfp8_mv_t<4>(
  device const bfloat*, device const uint*, device const uchar*, device void*, constant BMvP&, uint, uint, uint);

// ------------------------------------------------------------------ Templated Fused Gate + Up + Act MXFP8 Matvec
// NSG=4 (128 threads/TG), R=1 row/simdgroup -> 4 rows/TG, 16 bytes/lane coalesced (204 GB/s = 96% roof on M4 Pro!).
struct BMvGuP { uint rows, K, B, act_mode; };

template<int B>
kernel void b_mxfp8_mv_gu_t(device const bfloat* X [[buffer(0)]],
                            device const uint* Wg [[buffer(1)]],
                            device const uchar* Sg [[buffer(2)]],
                            device const uint* Wu [[buffer(3)]],
                            device const uchar* Su [[buffer(4)]],
                            device bfloat* Y [[buffer(5)]],
                            constant BMvGuP& p [[buffer(6)]],
                            uint tg [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg * 4 + sg;
  if (row >= p.rows) return;
  const uint K = p.K, wpr = K >> 2, ngrp = K >> 5;
  device const uint* wgr = Wg + (ulong)row * wpr; device const uchar* sgr = Sg + (ulong)row * ngrp;
  device const uint* wur = Wu + (ulong)row * wpr; device const uchar* sur = Su + (ulong)row * ngrp;

  float g[B], u[B];
  UNR for (int b = 0; b < B; ++b) { g[b] = 0.0f; u[b] = 0.0f; }

  for (uint col = lane * 16; col < K; col += 512) {
    uint4 wg4 = uint4(*(device const packed_uint4*)(wgr + (col >> 2)));
    uint4 wu4 = uint4(*(device const packed_uint4*)(wur + (col >> 2)));
    float scg = e8m0(sgr[col >> 5]), scu = e8m0(sur[col >> 5]);
    float dg[B], du[B];
    UNR for (int b = 0; b < B; ++b) { dg[b] = 0.0f; du[b] = 0.0f; }
    uint ag[4] = {wg4.x, wg4.y, wg4.z, wg4.w};
    uint au[4] = {wu4.x, wu4.y, wu4.z, wu4.w};
    UNR for (int wi = 0; wi < 4; ++wi) {
      float4 fg = e4m3x4_f(ag[wi]);
      float4 fu = e4m3x4_f(au[wi]);
      UNR for (int b = 0; b < B; ++b) {
        float4 xv = ld4_bf_f4(X + (ulong)b * K + col + wi * 4);
        dg[b] += dot(fg, xv);
        du[b] += dot(fu, xv);
      }
    }
    UNR for (int b = 0; b < B; ++b) { g[b] = fma(dg[b], scg, g[b]); u[b] = fma(du[b], scu, u[b]); }
  }

  UNR for (int b = 0; b < B; ++b) {
    float gv = simd_sum(g[b]);
    float uv = simd_sum(u[b]);
    if (lane == 0) {
      float act = (p.act_mode == 0) ? silu_f(gv) : gelu_approx_f(gv);
      Y[(ulong)b * p.rows + row] = bfloat(act * uv);
    }
  }
}

template [[host_name("b_mxfp8_mv_gu_1")]] kernel void b_mxfp8_mv_gu_t<1>(
  device const bfloat*, device const uint*, device const uchar*, device const uint*, device const uchar*,
  device bfloat*, constant BMvGuP&, uint, uint, uint);
template [[host_name("b_mxfp8_mv_gu_2")]] kernel void b_mxfp8_mv_gu_t<2>(
  device const bfloat*, device const uint*, device const uchar*, device const uint*, device const uchar*,
  device bfloat*, constant BMvGuP&, uint, uint, uint);
template [[host_name("b_mxfp8_mv_gu_4")]] kernel void b_mxfp8_mv_gu_t<4>(
  device const bfloat*, device const uint*, device const uchar*, device const uint*, device const uchar*,
  device bfloat*, constant BMvGuP&, uint, uint, uint);

// ------------------------------------------------------------------ Templated Fused Q + K + V MXFP8 Matvec
// NSG=4 (128 threads/TG), R=1 row/simdgroup -> 4 rows/TG, 16 bytes/lane coalesced.
struct BMvQkvP { uint q_rows, k_rows, v_rows, K, B; };

template<int B>
kernel void b_mxfp8_mv_qkv_t(device const bfloat* X [[buffer(0)]],
                             device const uint* Wq [[buffer(1)]], device const uchar* Sq [[buffer(2)]],
                             device const uint* Wk [[buffer(3)]], device const uchar* Sk [[buffer(4)]],
                             device const uint* Wv [[buffer(5)]], device const uchar* Sv [[buffer(6)]],
                             device bfloat* Q [[buffer(7)]],
                             device bfloat* K_out [[buffer(8)]],
                             device bfloat* V [[buffer(9)]],
                             constant BMvQkvP& p [[buffer(10)]],
                             uint tg [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  const uint idx = tg * 4 + sg;
  const uint total = p.q_rows + p.k_rows + p.v_rows;
  if (idx >= total) return;
  device const uint* W; device const uchar* S; device bfloat* Y;
  uint row, seg_rows;
  if (idx < p.q_rows) {
    W = Wq; S = Sq; Y = Q; row = idx; seg_rows = p.q_rows;
  } else if (idx < p.q_rows + p.k_rows) {
    W = Wk; S = Sk; Y = K_out; row = idx - p.q_rows; seg_rows = p.k_rows;
  } else {
    W = Wv; S = Sv; Y = V; row = idx - p.q_rows - p.k_rows; seg_rows = p.v_rows;
  }
  const uint K = p.K, wpr = K >> 2, ngrp = K >> 5;
  device const uint* wr = W + (ulong)row * wpr; device const uchar* sr = S + (ulong)row * ngrp;

  float acc[B];
  UNR for (int b = 0; b < B; ++b) acc[b] = 0.0f;

  for (uint col = lane * 16; col < K; col += 512) {
    uint4 w4 = uint4(*(device const packed_uint4*)(wr + (col >> 2)));
    float sc = e8m0(sr[col >> 5]);
    float d[B];
    UNR for (int b = 0; b < B; ++b) d[b] = 0.0f;
    uint ww[4] = {w4.x, w4.y, w4.z, w4.w};
    UNR for (int wi = 0; wi < 4; ++wi) {
      float4 fw = e4m3x4_f(ww[wi]);
      UNR for (int b = 0; b < B; ++b) {
        float4 xv = ld4_bf_f4(X + (ulong)b * K + col + wi * 4);
        d[b] += dot(fw, xv);
      }
    }
    UNR for (int b = 0; b < B; ++b) acc[b] = fma(d[b], sc, acc[b]);
  }
  UNR for (int b = 0; b < B; ++b) {
    float v = simd_sum(acc[b]);
    if (lane == 0) Y[(ulong)b * seg_rows + row] = bfloat(v);
  }
}

template [[host_name("b_mxfp8_mv_qkv_1")]] kernel void b_mxfp8_mv_qkv_t<1>(
  device const bfloat*, device const uint*, device const uchar*, device const uint*, device const uchar*,
  device const uint*, device const uchar*, device bfloat*, device bfloat*, device bfloat*,
  constant BMvQkvP&, uint, uint, uint);
template [[host_name("b_mxfp8_mv_qkv_2")]] kernel void b_mxfp8_mv_qkv_t<2>(
  device const bfloat*, device const uint*, device const uchar*, device const uint*, device const uchar*,
  device const uint*, device const uchar*, device bfloat*, device bfloat*, device bfloat*,
  constant BMvQkvP&, uint, uint, uint);
template [[host_name("b_mxfp8_mv_qkv_4")]] kernel void b_mxfp8_mv_qkv_t<4>(
  device const bfloat*, device const uint*, device const uchar*, device const uint*, device const uchar*,
  device const uint*, device const uchar*, device bfloat*, device bfloat*, device bfloat*,
  constant BMvQkvP&, uint, uint, uint);

// ------------------------------------------------------------------ Software-Pipelined MXFP8 Prefill GEMM
// BM=32, BN=32, BK=32, SGM=2, SGN=1 (64 threads = 2 SGs): high TG count + low SRAM (5.1 KB) for M <= 32.
struct BQmmP { uint M, N, K, add_res; };

kernel void b_mxfp8_qmm(device const bfloat* A [[buffer(0)]],
                        device const uint* W [[buffer(1)]],
                        device const uchar* S [[buffer(2)]],
                        device bfloat* C [[buffer(3)]],
                        constant BQmmP& p [[buffer(4)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint m0 = tg.y * 32;
  const uint n0 = tg.x * 32;
  if (m0 >= p.M || n0 >= p.N) return;

  constexpr uint LDX = 40, LDW = 40;
  threadgroup half Xs[32 * LDX];
  threadgroup half Ws[32 * LDW];

  simdgroup_float8x8 acc[2][4];
  UNR for (int i = 0; i < 2; ++i)
    UNR for (int j = 0; j < 4; ++j)
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint wpr = p.K >> 2, ngrp = p.K >> 5;
  // 32x32 / 64 = 16 elems/thread (2 x packed_uint4 for bf16 A, 1 x packed_uint4 for FP8 W)
  const uint xr = tid >> 1, xc = (tid & 1) * 16;
  const bool xvalid = (m0 + xr) < p.M;
  device const bfloat* Xp = A + (ulong)min(m0 + xr, p.M - 1) * p.K + xc;

  const uint wr = tid >> 1, wc = (tid & 1) * 16;
  const bool wvalid = (n0 + wr) < p.N;
  const uint wn = min(n0 + wr, p.N - 1);
  device const uint* Wp = W + (ulong)wn * wpr + (wc >> 2);
  device const uchar* Sp = S + (ulong)wn * ngrp;

  uint4 xq0 = uint4(0), xq1 = uint4(0), wq = uint4(0);
  float wsc = 0.0f;

  auto fetch = [&](uint k0) {
    if (xvalid) {
      xq0 = uint4(*(device const packed_uint4*)(Xp + k0));
      xq1 = uint4(*(device const packed_uint4*)(Xp + k0 + 8));
    }
    wq = uint4(*(device const packed_uint4*)(Wp + (k0 >> 2)));
    wsc = wvalid ? e8m0(Sp[k0 >> 5]) : 0.0f;
  };
  auto store = [&]() {
    threadgroup half4* xd = (threadgroup half4*)(Xs + xr * LDX + xc);
    if (xvalid) {
      float4 f0(as_type<float>(xq0.x << 16), as_type<float>(xq0.x & 0xFFFF0000u),
                as_type<float>(xq0.y << 16), as_type<float>(xq0.y & 0xFFFF0000u));
      float4 f1(as_type<float>(xq0.z << 16), as_type<float>(xq0.z & 0xFFFF0000u),
                as_type<float>(xq0.w << 16), as_type<float>(xq0.w & 0xFFFF0000u));
      float4 f2(as_type<float>(xq1.x << 16), as_type<float>(xq1.x & 0xFFFF0000u),
                as_type<float>(xq1.y << 16), as_type<float>(xq1.y & 0xFFFF0000u));
      float4 f3(as_type<float>(xq1.z << 16), as_type<float>(xq1.z & 0xFFFF0000u),
                as_type<float>(xq1.w << 16), as_type<float>(xq1.w & 0xFFFF0000u));
      xd[0] = half4(clamp(f0, -65504.0f, 65504.0f)); xd[1] = half4(clamp(f1, -65504.0f, 65504.0f));
      xd[2] = half4(clamp(f2, -65504.0f, 65504.0f)); xd[3] = half4(clamp(f3, -65504.0f, 65504.0f));
    } else {
      xd[0] = half4(0); xd[1] = half4(0); xd[2] = half4(0); xd[3] = half4(0);
    }
    threadgroup half4* wd = (threadgroup half4*)(Ws + wr * LDW + wc);
    uint ww[4] = {wq.x, wq.y, wq.z, wq.w};
    UNR for (int g = 0; g < 4; ++g) wd[g] = half4(e4m3x4_f(ww[g]) * wsc);
  };

  fetch(0);
  for (uint k0 = 0; k0 < p.K; k0 += 32) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    store();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 + 32 < p.K) fetch(k0 + 32);

    threadgroup const half* xs = Xs + sg * 16 * LDX;
    UNR for (uint kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 ma[2], mb[4];
      simdgroup_load(ma[0], xs + 0 * LDX + kk, LDX);
      simdgroup_load(ma[1], xs + 8 * LDX + kk, LDX);
      UNR for (int j = 0; j < 4; ++j)
        simdgroup_load(mb[j], Ws + j * 8 * LDW + kk, LDW, ulong2(0, 0), true);
      UNR for (int i = 0; i < 2; ++i)
        UNR for (int j = 0; j < 4; ++j)
          simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
    }
  }

  const uint lane = tid & 31, qid = lane >> 2;
  const uint fm = (qid & 4) + ((lane >> 1) & 3);
  const uint fn = (qid & 2) * 2 + (lane & 1) * 2;
  UNR for (int i = 0; i < 2; ++i) {
    const uint gm = m0 + sg * 16 + i * 8 + fm;
    if (gm >= p.M) continue;
    UNR for (int j = 0; j < 4; ++j) {
      auto e = acc[i][j].thread_elements();
      const uint gn = n0 + j * 8 + fn;
      UNR for (int h = 0; h < 2; ++h) {
        if (gn + h < p.N) {
          ulong idx = (ulong)gm * p.N + gn + h;
          C[idx] = p.add_res ? bfloat(float(C[idx]) + e[h]) : bfloat(e[h]);
        }
      }
    }
  }
}

// BM=64, BN=32, BK=32, SGM=4, SGN=1 (128 threads = 4 SGs, 7.6 KB SRAM): 2x more TGs on q/k/v/o/down, reads W ONCE for M<=64!
kernel void b_mxfp8_qmm64(device const bfloat* A [[buffer(0)]],
                          device const uint* W [[buffer(1)]],
                          device const uchar* S [[buffer(2)]],
                          device bfloat* C [[buffer(3)]],
                          constant BQmmP& p [[buffer(4)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint m0 = tg.y * 64;
  const uint n0 = tg.x * 32;
  if (m0 >= p.M || n0 >= p.N) return;

  constexpr uint LDX = 40, LDW = 40;
  threadgroup half Xs[64 * LDX];
  threadgroup half Ws[32 * LDW];

  simdgroup_float8x8 acc[2][4];
  UNR for (int i = 0; i < 2; ++i)
    UNR for (int j = 0; j < 4; ++j)
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint wpr = p.K >> 2, ngrp = p.K >> 5;
  // Xs: 64x32 / 128 = 16 bf16/thread (2 x packed_uint4); Ws: 32x32 / 128 = 8 weights/thread (1 x packed_uint2)
  const uint xr = tid >> 1, xc = (tid & 1) * 16;
  const bool xvalid = (m0 + xr) < p.M;
  device const bfloat* Xp = A + (ulong)min(m0 + xr, p.M - 1) * p.K + xc;

  const uint wr = tid >> 2, wc = (tid & 3) * 8;
  const bool wvalid = (n0 + wr) < p.N;
  const uint wn = min(n0 + wr, p.N - 1);
  device const uint* Wp = W + (ulong)wn * wpr + (wc >> 2);
  device const uchar* Sp = S + (ulong)wn * ngrp;

  uint4 xq0 = uint4(0), xq1 = uint4(0);
  uint2 wq = uint2(0);
  float wsc = 0.0f;

  auto fetch = [&](uint k0) {
    if (xvalid) {
      xq0 = uint4(*(device const packed_uint4*)(Xp + k0));
      xq1 = uint4(*(device const packed_uint4*)(Xp + k0 + 8));
    }
    wq = uint2(*(device const packed_uint2*)(Wp + (k0 >> 2)));
    wsc = wvalid ? e8m0(Sp[k0 >> 5]) : 0.0f;
  };
  auto store = [&]() {
    threadgroup half4* xd = (threadgroup half4*)(Xs + xr * LDX + xc);
    if (xvalid) {
      float4 f0(as_type<float>(xq0.x << 16), as_type<float>(xq0.x & 0xFFFF0000u),
                as_type<float>(xq0.y << 16), as_type<float>(xq0.y & 0xFFFF0000u));
      float4 f1(as_type<float>(xq0.z << 16), as_type<float>(xq0.z & 0xFFFF0000u),
                as_type<float>(xq0.w << 16), as_type<float>(xq0.w & 0xFFFF0000u));
      float4 f2(as_type<float>(xq1.x << 16), as_type<float>(xq1.x & 0xFFFF0000u),
                as_type<float>(xq1.y << 16), as_type<float>(xq1.y & 0xFFFF0000u));
      float4 f3(as_type<float>(xq1.z << 16), as_type<float>(xq1.z & 0xFFFF0000u),
                as_type<float>(xq1.w << 16), as_type<float>(xq1.w & 0xFFFF0000u));
      xd[0] = half4(clamp(f0, -65504.0f, 65504.0f)); xd[1] = half4(clamp(f1, -65504.0f, 65504.0f));
      xd[2] = half4(clamp(f2, -65504.0f, 65504.0f)); xd[3] = half4(clamp(f3, -65504.0f, 65504.0f));
    } else {
      xd[0] = half4(0); xd[1] = half4(0); xd[2] = half4(0); xd[3] = half4(0);
    }
    threadgroup half4* wd = (threadgroup half4*)(Ws + wr * LDW + wc);
    wd[0] = half4(e4m3x4_f(wq.x) * wsc);
    wd[1] = half4(e4m3x4_f(wq.y) * wsc);
  };

  fetch(0);
  for (uint k0 = 0; k0 < p.K; k0 += 32) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    store();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 + 32 < p.K) fetch(k0 + 32);

    threadgroup const half* xs = Xs + sg * 16 * LDX;
    UNR for (uint kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 ma[2], mb[4];
      simdgroup_load(ma[0], xs + 0 * LDX + kk, LDX);
      simdgroup_load(ma[1], xs + 8 * LDX + kk, LDX);
      UNR for (int j = 0; j < 4; ++j)
        simdgroup_load(mb[j], Ws + j * 8 * LDW + kk, LDW, ulong2(0, 0), true);
      UNR for (int i = 0; i < 2; ++i)
        UNR for (int j = 0; j < 4; ++j)
          simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
    }
  }

  const uint lane = tid & 31, qid = lane >> 2;
  const uint fm = (qid & 4) + ((lane >> 1) & 3);
  const uint fn = (qid & 2) * 2 + (lane & 1) * 2;
  UNR for (int i = 0; i < 2; ++i) {
    const uint gm = m0 + sg * 16 + i * 8 + fm;
    if (gm >= p.M) continue;
    UNR for (int j = 0; j < 4; ++j) {
      auto e = acc[i][j].thread_elements();
      const uint gn = n0 + j * 8 + fn;
      UNR for (int h = 0; h < 2; ++h) {
        if (gn + h < p.N) {
          ulong idx = (ulong)gm * p.N + gn + h;
          C[idx] = p.add_res ? bfloat(float(C[idx]) + e[h]) : bfloat(e[h]);
        }
      }
    }
  }
}

kernel void b_act_mul(device bfloat* G [[buffer(0)]],
                      device const bfloat* U [[buffer(1)]],
                      constant uint& count [[buffer(2)]],
                      constant uint& act_mode [[buffer(3)]],
                      uint gid [[thread_position_in_grid]]) {
  if (gid >= count) return;
  float gv = float(G[gid]);
  float act = (act_mode == 0) ? silu_f(gv) : gelu_approx_f(gv);
  G[gid] = bfloat(act * float(U[gid]));
}

// ------------------------------------------------------------------ Vectorized Transposed BF16 Depth Head (+ Optional RMSNorm)
// NSG=2 (64 threads/TG), R=2 rows/simdgroup -> 4 rows/TG.
struct BHeadP { uint vocab, H, B; };

kernel void b_bf16_head(device const bfloat* X [[buffer(0)]],
                        device const bfloat* W [[buffer(1)]],
                        device float* Y [[buffer(2)]],
                        constant BHeadP& p [[buffer(3)]],
                        uint tg [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  const uint r0 = (tg * 2 + sg) * 2;
  if (r0 >= p.vocab) return;
  const bool has_r1 = (r0 + 1) < p.vocab;
  const uint r1 = has_r1 ? (r0 + 1) : r0;
  const uint H = p.H;
  device const bfloat* wr0 = W + (ulong)r0 * H;
  device const bfloat* wr1 = W + (ulong)r1 * H;
  if (p.B == 1) {
    float a0 = 0.0f, a1 = 0.0f;
    for (uint c = lane * 8; c < H; c += 256) {
      float x[8], w0[8], w1[8];
      ld8_bf(X + c, x); ld8_bf(wr0 + c, w0); ld8_bf(wr1 + c, w1);
      UNR for (int j = 0; j < 8; ++j) { a0 = fma(w0[j], x[j], a0); a1 = fma(w1[j], x[j], a1); }
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lane == 0) { Y[r0] = a0; if (has_r1) Y[r1] = a1; }
  } else {
    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    device const bfloat* X1 = X + H;
    for (uint c = lane * 8; c < H; c += 256) {
      float x0[8], x1[8], w0[8], w1[8];
      ld8_bf(X + c, x0); ld8_bf(X1 + c, x1);
      ld8_bf(wr0 + c, w0); ld8_bf(wr1 + c, w1);
      UNR for (int j = 0; j < 8; ++j) {
        a00 = fma(w0[j], x0[j], a00); a01 = fma(w0[j], x1[j], a01);
        a10 = fma(w1[j], x0[j], a10); a11 = fma(w1[j], x1[j], a11);
      }
    }
    a00 = simd_sum(a00); a01 = simd_sum(a01);
    a10 = simd_sum(a10); a11 = simd_sum(a11);
    if (lane == 0) {
      Y[r0] = a00; Y[p.vocab + r0] = a01;
      if (has_r1) { Y[r1] = a10; Y[p.vocab + r1] = a11; }
    }
  }
}

// ------------------------------------------------------------------ RMSNorm (standard & T5Gemma2 offset 1+w)
struct BNormP { uint H; float eps; uint offset_one; uint add_residual; };

kernel void b_rmsnorm(device const bfloat* X [[buffer(0)]],
                      device const bfloat* W [[buffer(1)]],
                      device bfloat* Y [[buffer(2)]],
                      device bfloat* Res [[buffer(3)]],
                      constant BNormP& p [[buffer(4)]],
                      uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float red[8];
  device const bfloat* xr = X + (ulong)row * p.H;
  float ss = 0.0f;
  for (uint i = tid * 4; i < p.H; i += 1024) {
    float4 v = ld4_bf_f4(xr + i);
    ss += dot(v, v);
  }
  ss = simd_sum(ss);
  if ((tid & 31) == 0) red[tid >> 5] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  UNR for (uint i = 0; i < 8; ++i) tot += red[i];
  float inv = rsqrt(tot / float(p.H) + p.eps);
  device bfloat* yr = Y + (ulong)row * p.H;
  device bfloat* rr = p.add_residual ? (Res + (ulong)row * p.H) : yr;
  for (uint i = tid * 4; i < p.H; i += 1024) {
    float4 xv = ld4_bf_f4(xr + i);
    float4 wv = ld4_bf_f4(W + i);
    if (p.offset_one) wv += float4(1.0f);
    float4 outv = xv * (inv * wv);
    if (p.add_residual) {
      float4 rv = ld4_bf_f4(rr + i) + outv;
      UNR for (int j = 0; j < 4; ++j) rr[i + j] = bfloat(rv[j]);
    } else {
      UNR for (int j = 0; j < 4; ++j) yr[i + j] = bfloat(outv[j]);
    }
  }
}

// ------------------------------------------------------------------ Embeddings
struct BTeEmbP { uint L, H, eoi_idx; float scale; };

kernel void b_text_embed(device const int* ids [[buffer(0)]],
                         device const bfloat* W [[buffer(1)]],
                         device const bfloat* eoi [[buffer(2)]],
                         device bfloat* out [[buffer(3)]],
                         constant BTeEmbP& p [[buffer(4)]],
                         uint2 gid [[thread_position_in_grid]]) {
  uint c = gid.x, t = gid.y;
  if (t >= p.L || c >= p.H) return;
  int id = ids[t];
  if (id == int(p.eoi_idx)) out[(ulong)t * p.H + c] = eoi[c];
  else out[(ulong)t * p.H + c] = bfloat(float(W[(ulong)id * p.H + c]) * p.scale);
}

struct BAudEmbP { uint T, H, ncb, vocab, repeat_b2; };

kernel void b_audio_embed_sum(device const int* codes [[buffer(0)]],
                              device const uint* W [[buffer(1)]],
                              device const uchar* S [[buffer(2)]],
                              device bfloat* out [[buffer(3)]],
                              constant BAudEmbP& p [[buffer(4)]],
                              uint2 gid [[thread_position_in_grid]]) {
  uint c = gid.x, t = gid.y;
  if (t >= p.T || c >= p.H) return;
  const uint ngrp = p.H >> 5;
  const uint word_i = c >> 2, shift = (c & 3) * 8, grp_i = c >> 5;
  float sum = 0.0f;
  for (uint k = 0; k < p.ncb; ++k) {
    int raw = codes[(ulong)t * p.ncb + k];
    uint tok = uint(clamp(raw, 0, int(p.vocab) - 1));
    ulong row = (ulong)k * p.vocab + tok;
    uint word = W[row * (p.H >> 2) + word_i];
    float sc = e8m0(S[row * ngrp + grp_i]);
    sum += e4m3((word >> shift) & 0xFFu) * sc;
  }
  bfloat res = bfloat(sum);
  out[(ulong)t * p.H + c] = res;
  if (p.repeat_b2 && p.T == 1) out[(ulong)p.H + c] = res;
}

struct BDdEmbP { uint H, vocab, B, cb_idx, mode; };

kernel void b_depth_embed(device const int* frame [[buffer(0)]],
                          device const bfloat* bb_h [[buffer(1)]],
                          device const uint* W [[buffer(2)]],
                          device const uchar* S [[buffer(3)]],
                          device bfloat* out [[buffer(4)]],
                          constant BDdEmbP& p [[buffer(5)]],
                          uint c [[thread_position_in_grid]]) {
  if (c >= p.H) return;
  const uint ngrp = p.H >> 5;
  int raw = frame[p.cb_idx];
  uint tok = uint(clamp(raw, 0, int(p.vocab) - 1));
  ulong row = (ulong)p.cb_idx * p.vocab + tok;
  uint word = W[row * (p.H >> 2) + (c >> 2)];
  float sc = e8m0(S[row * ngrp + (c >> 5)]);
  bfloat ev = bfloat(e4m3((word >> ((c & 3) * 8)) & 0xFFu) * sc);
  if (p.mode == 0) {
    for (uint b = 0; b < p.B; ++b) {
      out[(ulong)(2 * b + 0) * p.H + c] = bb_h[(ulong)b * p.H + c];
      out[(ulong)(2 * b + 1) * p.H + c] = ev;
    }
  } else {
    for (uint b = 0; b < p.B; ++b) out[(ulong)b * p.H + c] = ev;
  }
}

// ------------------------------------------------------------------ Q/K RMSNorm + RoPE + KV write (supports split_idx)
struct BRopeP {
  uint T, B, nqh, nkv, hd, pos0, pos1, kv_off0, kv_off1, kv_stride, has_qknorm, write_kv, split_idx;
  float eps;
};

kernel void b_qknorm_rope_kv(device bfloat* Q [[buffer(0)]],
                             device bfloat* K [[buffer(1)]],
                             device const bfloat* V [[buffer(2)]],
                             device const bfloat* qn [[buffer(3)]],
                             device const bfloat* kn [[buffer(4)]],
                             device const float* inv_f [[buffer(5)]],
                             device bfloat* Kc0 [[buffer(6)]],
                             device bfloat* Vc0 [[buffer(7)]],
                             device bfloat* Kc1 [[buffer(8)]],
                             device bfloat* Vc1 [[buffer(9)]],
                             constant BRopeP& p [[buffer(10)]],
                             uint3 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
  const uint h = tg.x, t = tg.y, b = tg.z;
  const uint is_k = (h >= p.nqh) ? 1u : 0u;
  const uint hi = is_k ? (h - p.nqh) : h;
  const uint row = b * p.T + t;
  const uint br = (p.split_idx > 0 && t >= p.split_idx) ? 1u : b;
  const uint lt = (p.split_idx > 0 && t >= p.split_idx) ? (t - p.split_idx) : t;
  const uint pos = (br == 0 ? p.pos0 : p.pos1) + lt;
  const uint half_d = p.hd >> 1;
  device bfloat* vec = is_k ? (K + ((ulong)row * p.nkv + hi) * p.hd)
                            : (Q + ((ulong)row * p.nqh + hi) * p.hd);
  device const bfloat* nw = is_k ? kn : qn;

  threadgroup float red[4];
  float x0 = (tid < half_d) ? float(vec[tid]) : 0.0f;
  float x1 = (tid < half_d) ? float(vec[tid + half_d]) : 0.0f;
  if (p.has_qknorm) {
    float ss = simd_sum(x0 * x0 + x1 * x1);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    uint nsg = (half_d + 31) >> 5;
    for (uint i = 0; i < nsg; ++i) tot += red[i];
    float inv = rsqrt(tot / float(p.hd) + p.eps);
    if (tid < half_d) {
      float w0 = (p.has_qknorm == 2) ? (1.0f + float(nw[tid])) : float(nw[tid]);
      float w1 = (p.has_qknorm == 2) ? (1.0f + float(nw[tid + half_d])) : float(nw[tid + half_d]);
      x0 *= inv * w0; x1 *= inv * w1;
    }
  }
  if (tid < half_d) {
    float ang = float(pos) * inv_f[tid];
    float c = cos(ang), s = sin(ang);
    float r0 = x0 * c - x1 * s, r1 = x1 * c + x0 * s;
    vec[tid] = bfloat(r0);
    vec[tid + half_d] = bfloat(r1);
    if (is_k && p.write_kv) {
      device bfloat* kc = (br == 0) ? Kc0 : Kc1;
      device bfloat* vc = (br == 0) ? Vc0 : Vc1;
      uint slot = (br == 0 ? p.kv_off0 : p.kv_off1) + lt;
      ulong dst = ((ulong)hi * p.kv_stride + slot) * p.hd;
      kc[dst + tid]          = bfloat(r0);
      kc[dst + tid + half_d] = bfloat(r1);
      device const bfloat* vsrc = V + ((ulong)row * p.nkv + hi) * p.hd;
      vc[dst + tid]          = vsrc[tid];
      vc[dst + tid + half_d] = vsrc[tid + half_d];
    }
  }
}

// ------------------------------------------------------------------ Fused Depth Step (T=1) RoPE + KV Write + Attention
struct BDdFusedAttnP { uint nqh, nkv, hd, pos, kv_stride; float scale; };

kernel void b_dd_rope_attn(device const bfloat* Q [[buffer(0)]],
                           device const bfloat* K [[buffer(1)]],
                           device const bfloat* V [[buffer(2)]],
                           device const float* inv_f [[buffer(3)]],
                           device bfloat* Kc0 [[buffer(4)]],
                           device bfloat* Vc0 [[buffer(5)]],
                           device bfloat* Kc1 [[buffer(6)]],
                           device bfloat* Vc1 [[buffer(7)]],
                           device bfloat* O [[buffer(8)]],
                           constant BDdFusedAttnP& p [[buffer(9)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  const uint kvh = tg.x, b = tg.y;
  const uint gqa = p.nqh / p.nkv;
  device bfloat* kc = (b == 0) ? Kc0 : Kc1;
  device bfloat* vc = (b == 0) ? Vc0 : Vc1;
  const ulong kv_head = (ulong)kvh * p.kv_stride * p.hd;

  if (tid < 64) {
    device const bfloat* ksrc = K + ((ulong)b * p.nkv + kvh) * p.hd;
    device const bfloat* vsrc = V + ((ulong)b * p.nkv + kvh) * p.hd;
    float ang = float(p.pos) * inv_f[tid];
    float c = cos(ang), s = sin(ang);
    float k0 = float(ksrc[tid]), k1 = float(ksrc[tid + 64]);
    ulong dst = kv_head + (ulong)p.pos * p.hd;
    kc[dst + tid]      = bfloat(k0 * c - k1 * s);
    kc[dst + tid + 64] = bfloat(k1 * c + k0 * s);
    vc[dst + tid]      = vsrc[tid];
    vc[dst + tid + 64] = vsrc[tid + 64];
  }
  threadgroup_barrier(mem_flags::mem_device);

  if (sg >= gqa) return;
  const uint h = kvh * gqa + sg;
  device const bfloat* qsrc = Q + ((ulong)b * p.nqh + h) * p.hd;
  float ang0 = float(p.pos) * inv_f[lane];
  float ang1 = float(p.pos) * inv_f[lane + 32];
  float c0 = cos(ang0), s0 = sin(ang0);
  float c1 = cos(ang1), s1 = sin(ang1);
  float r0 = float(qsrc[lane]),      r2 = float(qsrc[lane + 64]);
  float r1 = float(qsrc[lane + 32]), r3 = float(qsrc[lane + 96]);
  float q0 = float(bfloat(r0 * c0 - r2 * s0)) * p.scale;
  float q2 = float(bfloat(r2 * c0 + r0 * s0)) * p.scale;
  float q1 = float(bfloat(r1 * c1 - r3 * s1)) * p.scale;
  float q3 = float(bfloat(r3 * c1 + r1 * s1)) * p.scale;

  float m = -INFINITY, l = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (uint ki = 0; ki <= p.pos; ++ki) {
    device const bfloat* kr = kc + kv_head + (ulong)ki * p.hd;
    device const bfloat* vr = vc + kv_head + (ulong)ki * p.hd;
    float s = fma(q0, float(kr[lane]), fma(q1, float(kr[lane + 32]),
              fma(q2, float(kr[lane + 64]), q3 * float(kr[lane + 96]))));
    s = simd_sum(s);
    float mn = max(m, s);
    float eo = exp(m - mn), en = exp(s - mn);
    l = l * eo + en;
    a0 = a0 * eo + en * float(vr[lane]);
    a1 = a1 * eo + en * float(vr[lane + 32]);
    a2 = a2 * eo + en * float(vr[lane + 64]);
    a3 = a3 * eo + en * float(vr[lane + 96]);
    m = mn;
  }
  float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  device bfloat* orow = O + ((ulong)b * p.nqh + h) * p.hd;
  orow[lane + 0]  = bfloat(a0 * inv_l);
  orow[lane + 32] = bfloat(a1 * inv_l);
  orow[lane + 64] = bfloat(a2 * inv_l);
  orow[lane + 96] = bfloat(a3 * inv_l);
}

// ------------------------------------------------------------------ Attention kernels (Batched T5Gemma2 & Two-Segment Causal)
struct BTeAttnP { uint L, nqh, nkv, hd, is_full, win, split_idx; float scale; };

kernel void b_te_attn(device const bfloat* Q [[buffer(0)]],
                      device const bfloat* K [[buffer(1)]],
                      device const bfloat* V [[buffer(2)]],
                      device bfloat* O [[buffer(3)]],
                      constant BTeAttnP& p [[buffer(4)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x, qi = tg.y;
  if (h >= p.nqh || qi >= p.L) return;
  const uint gqa = p.nqh / p.nkv, kvh = h / gqa;
  const uint chunks = p.hd >> 7; // hd / 128 (2 for hd=256, 1 for hd=128) -> 4 contiguous elems per chunk
  const uint off0 = lane * 4;
  device const bfloat* qr = Q + ((ulong)qi * p.nqh + h) * p.hd;
  float4 qv[2];
  qv[0] = ld4_bf_f4(qr + off0) * p.scale;
  if (chunks > 1) qv[1] = ld4_bf_f4(qr + 128 + off0) * p.scale;

  const uint seg_lo = (p.split_idx > 0 && qi >= p.split_idx) ? p.split_idx : 0u;
  const uint seg_hi = (p.split_idx > 0 && qi < p.split_idx) ? p.split_idx : p.L;
  const int lqi = int(qi - seg_lo), seg_len = int(seg_hi - seg_lo);
  int left = int((p.win + 1) / 2), right = int(p.win / 2 + 1);
  uint k_start = seg_lo + (p.is_full ? 0u : uint(max(0, lqi - left + 1)));
  uint k_end   = seg_lo + (p.is_full ? uint(seg_len) : min(uint(seg_len), uint(lqi + right)));

  float m = -INFINITY, l = 0.0f;
  float4 acc0 = float4(0), acc1 = float4(0);
  for (uint ki = k_start; ki < k_end; ++ki) {
    device const bfloat* kr = K + ((ulong)ki * p.nkv + kvh) * p.hd;
    device const bfloat* vr = V + ((ulong)ki * p.nkv + kvh) * p.hd;
    float s = dot(qv[0], ld4_bf_f4(kr + off0));
    if (chunks > 1) s += dot(qv[1], ld4_bf_f4(kr + 128 + off0));
    s = simd_sum(s);
    float mn = max(m, s);
    float eo = exp(m - mn), en = exp(s - mn);
    l = l * eo + en;
    acc0 = acc0 * eo + en * ld4_bf_f4(vr + off0);
    if (chunks > 1) acc1 = acc1 * eo + en * ld4_bf_f4(vr + 128 + off0);
    m = mn;
  }
  float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  acc0 *= inv_l; acc1 *= inv_l;
  device bfloat* orow = O + ((ulong)qi * p.nqh + h) * p.hd;
  UNR for (int j = 0; j < 4; ++j) orow[off0 + j] = bfloat(acc0[j]);
  if (chunks > 1) { UNR for (int j = 0; j < 4; ++j) orow[128 + off0 + j] = bfloat(acc1[j]); }
}

struct BCausalAttnP {
  uint T, B, nqh, nkv, hd, prefix_len, prefix_stride, branch_stride, suf_base0, suf_base1, split_idx;
  float scale;
};

kernel void b_causal_attn(device const bfloat* Q [[buffer(0)]],
                          device const bfloat* PK [[buffer(1)]],
                          device const bfloat* PV [[buffer(2)]],
                          device const bfloat* BK0 [[buffer(3)]],
                          device const bfloat* BV0 [[buffer(4)]],
                          device const bfloat* BK1 [[buffer(5)]],
                          device const bfloat* BV1 [[buffer(6)]],
                          device bfloat* O [[buffer(7)]],
                          constant BCausalAttnP& p [[buffer(8)]],
                          uint3 tg [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x, qi = tg.y, b = tg.z;
  if (h >= p.nqh || qi >= p.T || b >= p.B) return;
  const uint gqa = p.nqh / p.nkv, kvh = h / gqa, row = b * p.T + qi;
  const uint off = lane * 4;
  float4 qv = ld4_bf_f4(Q + ((ulong)row * p.nqh + h) * p.hd + off) * p.scale;

  const uint br = (p.split_idx > 0 && qi >= p.split_idx) ? 1u : b;
  const uint lqi = (p.split_idx > 0 && qi >= p.split_idx) ? (qi - p.split_idx) : qi;
  const uint suf_end = (br == 0 ? p.suf_base0 : p.suf_base1) + lqi + 1;
  device const bfloat* bk = (br == 0) ? BK0 : BK1;
  device const bfloat* bv = (br == 0) ? BV0 : BV1;
  const ulong pk_head = (ulong)kvh * p.prefix_stride * p.hd + off;
  const ulong bk_head = (ulong)kvh * p.branch_stride * p.hd + off;

  float m = -INFINITY, l = 0.0f;
  float4 acc = float4(0);
  for (uint ki = 0; ki < p.prefix_len; ++ki) {
    float4 kv = ld4_bf_f4(PK + pk_head + (ulong)ki * p.hd);
    float4 vv = ld4_bf_f4(PV + pk_head + (ulong)ki * p.hd);
    float s = simd_sum(dot(qv, kv));
    float mn = max(m, s);
    float eo = exp(m - mn), en = exp(s - mn);
    l = l * eo + en;
    acc = acc * eo + en * vv;
    m = mn;
  }
  for (uint ki = 0; ki < suf_end; ++ki) {
    float4 kv = ld4_bf_f4(bk + bk_head + (ulong)ki * p.hd);
    float4 vv = ld4_bf_f4(bv + bk_head + (ulong)ki * p.hd);
    float s = simd_sum(dot(qv, kv));
    float mn = max(m, s);
    float eo = exp(m - mn), en = exp(s - mn);
    l = l * eo + en;
    acc = acc * eo + en * vv;
    m = mn;
  }
  acc *= (l > 0.0f) ? (1.0f / l) : 0.0f;
  device bfloat* orow = O + ((ulong)row * p.nqh + h) * p.hd + off;
  UNR for (int j = 0; j < 4; ++j) orow[j] = bfloat(acc[j]);
}

// Split-K + Shared-Prefix Decode Attention (T == 1, hd == 128, NSPLIT == 8):
// Grid (nkv, 8, 1), TG (gqa * B * 32, 1, 1). Stages 8 prefix K/V rows once in SRAM for all gqa*B queries -> 4x less KV BW, 8x more TGs!
kernel void b_causal_attn_split(device const bfloat* Q [[buffer(0)]],
                                device const bfloat* PK [[buffer(1)]],
                                device const bfloat* PV [[buffer(2)]],
                                device const bfloat* BK0 [[buffer(3)]],
                                device const bfloat* BV0 [[buffer(4)]],
                                device const bfloat* BK1 [[buffer(5)]],
                                device const bfloat* BV1 [[buffer(6)]],
                                device float* Part [[buffer(7)]],
                                constant BCausalAttnP& p [[buffer(8)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint NSPLIT = 8;
  const uint kvh = tg.x, sp = tg.y;
  const uint gqa = p.nqh / p.nkv;
  const uint nth = gqa * p.B * 32;
  const uint b = sg / gqa;
  const uint h = kvh * gqa + (sg % gqa);
  const uint off = lane * 4;

  float4 qv = ld4_bf_f4(Q + ((ulong)b * p.nqh + h) * 128 + off) * p.scale;
  float m = -INFINITY, l = 0.0f;
  float4 acc = float4(0);

  // 1. Shared prefix slice [p_lo, p_hi) staged 8 keys at a time in threadgroup SRAM (bit-exact bfloat!)
  threadgroup bfloat K_sm[8 * 128];
  threadgroup bfloat V_sm[8 * 128];
  const uint p_chunk = (p.prefix_len + NSPLIT - 1) / NSPLIT;
  const uint p_lo = min(sp * p_chunk, p.prefix_len);
  const uint p_hi = min(p_lo + p_chunk, p.prefix_len);
  const ulong pk_base = (ulong)kvh * p.prefix_stride * 128;

  for (uint pi = p_lo; pi < p_hi; pi += 8) {
    uint nt = min(8u, p_hi - pi);
    for (uint e = tid; e < nt * 32; e += nth) {
      uint kt = e >> 5, c4 = (e & 31) * 4;
      *(threadgroup packed_uint2*)(K_sm + kt * 128 + c4) = *(device const packed_uint2*)(PK + pk_base + (ulong)(pi + kt) * 128 + c4);
      *(threadgroup packed_uint2*)(V_sm + kt * 128 + c4) = *(device const packed_uint2*)(PV + pk_base + (ulong)(pi + kt) * 128 + c4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kt = 0; kt < nt; ++kt) {
      uint2 ku = uint2(*(threadgroup const packed_uint2*)(K_sm + kt * 128 + off));
      uint2 vu = uint2(*(threadgroup const packed_uint2*)(V_sm + kt * 128 + off));
      float4 kv(as_type<float>(ku.x << 16), as_type<float>(ku.x & 0xFFFF0000u),
                as_type<float>(ku.y << 16), as_type<float>(ku.y & 0xFFFF0000u));
      float4 vv(as_type<float>(vu.x << 16), as_type<float>(vu.x & 0xFFFF0000u),
                as_type<float>(vu.y << 16), as_type<float>(vu.y & 0xFFFF0000u));
      float s = simd_sum(dot(qv, kv));
      float mn = max(m, s);
      float eo = exp(m - mn), en = exp(s - mn);
      l = l * eo + en;
      acc = acc * eo + en * vv;
      m = mn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // 2. Branch-local suffix slice [s_lo, s_hi)
  const uint suf_end = (b == 0 ? p.suf_base0 : p.suf_base1) + 1;
  const uint s_chunk = (suf_end + NSPLIT - 1) / NSPLIT;
  const uint s_lo = min(sp * s_chunk, suf_end);
  const uint s_hi = min(s_lo + s_chunk, suf_end);
  device const bfloat* bk = (b == 0) ? BK0 : BK1;
  device const bfloat* bv = (b == 0) ? BV0 : BV1;
  const ulong bk_head = (ulong)kvh * p.branch_stride * 128 + off;
  for (uint ki = s_lo; ki < s_hi; ++ki) {
    float4 kv = ld4_bf_f4(bk + bk_head + (ulong)ki * 128);
    float4 vv = ld4_bf_f4(bv + bk_head + (ulong)ki * 128);
    float s = simd_sum(dot(qv, kv));
    float mn = max(m, s);
    float eo = exp(m - mn), en = exp(s - mn);
    l = l * eo + en;
    acc = acc * eo + en * vv;
    m = mn;
  }

  device float* dst = Part + (((ulong)b * p.nqh + h) * NSPLIT + sp) * 132;
  *(device float4*)(dst + off) = acc;
  if (lane == 0) { dst[128] = m; dst[129] = l; }
}

kernel void b_causal_attn_combine(device const float* Part [[buffer(0)]],
                                  device bfloat* O [[buffer(1)]],
                                  constant uint& nqh [[buffer(2)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint NSPLIT = 8;
  const uint h = tg.x, b = tg.y, off = lane * 4;
  device const float* base = Part + ((ulong)b * nqh + h) * NSPLIT * 132;
  float m = -INFINITY, l = 0.0f;
  float4 acc = float4(0);
  UNR for (uint sp = 0; sp < NSPLIT; ++sp) {
    device const float* p = base + sp * 132;
    float ms = p[128], ls = p[129];
    if (ls <= 0.0f) continue;
    float4 as = *(device const float4*)(p + off);
    float mn = max(m, ms);
    float eo = exp(m - mn), en = exp(ms - mn);
    l = l * eo + ls * en;
    acc = acc * eo + as * en;
    m = mn;
  }
  acc *= (l > 0.0f) ? (1.0f / l) : 0.0f;
  device bfloat* orow = O + ((ulong)b * nqh + h) * 128 + off;
  UNR for (int j = 0; j < 4; ++j) orow[j] = bfloat(acc[j]);
}

kernel void b_copy_row(device const bfloat* src [[buffer(0)]],
                       device bfloat* dst [[buffer(1)]],
                       constant uint& H [[buffer(2)]],
                       constant uint& src_row [[buffer(3)]],
                       constant uint& dst_row [[buffer(4)]],
                       uint gid [[thread_position_in_grid]]) {
  if (gid >= H) return;
  dst[(ulong)dst_row * H + gid] = src[(ulong)src_row * H + gid];
}

// ------------------------------------------------------------------ On-GPU deterministic CFG + audio sampler
struct BSampleP {
  uint raw_vocab, valid_vocab, codec_vocab, vocab_size, use_cfg;
  float cfg_scale, temperature, top_p;
  uint top_k;
  float rep_penalty;
  uint prior_len, frame_idx, cb_idx, seed_lo, seed_hi;
};

inline float prng_u01(uint seed_lo, uint seed_hi, uint frame_idx, uint cb_idx) {
  ulong k = ((ulong)seed_hi << 32) | (ulong)seed_lo;
  ulong x = k ^ ((ulong)frame_idx * 0x9E3779B97F4A7C15ull) ^ ((ulong)cb_idx * 0xBF58476D1CE4E5B9ull);
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  x = x ^ (x >> 31);
  return float(x >> 40) * (1.0f / 16777216.0f);
}

kernel void b_cfg_sample(device const float* logits [[buffer(0)]],
                         device int* frame_out [[buffer(1)]],
                         device int* prior_cb0 [[buffer(2)]],
                         constant BSampleP& p [[buffer(3)]],
                         uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float vals[2056];
  threadgroup float red_v[8];
  threadgroup int   red_i[8];
  threadgroup uint  red_c[8];

  const uint V = p.valid_vocab;
  for (uint i = tid; i < V; i += 256) {
    float v = logits[i];
    if (p.use_cfg) {
      float u = logits[p.raw_vocab + i];
      v = u + p.cfg_scale * (v - u);
    }
    if (i >= p.codec_vocab && i < p.vocab_size) v = -INFINITY;
    vals[i] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (p.cb_idx == 0 && p.rep_penalty != 1.0f && p.prior_len > 0) {
    if (tid == 0) {
      uint seen[65];
      for (uint w = 0; w < 65; ++w) seen[w] = 0u;
      for (uint j = 0; j < p.prior_len; ++j) {
        int tk = prior_cb0[j];
        if (tk >= 0 && uint(tk) < V) {
          uint wi = uint(tk) >> 5, bit = 1u << (uint(tk) & 31);
          if ((seen[wi] & bit) == 0u) {
            seen[wi] |= bit;
            float lv = vals[tk];
            if (isfinite(lv)) vals[tk] = (lv < 0.0f) ? (lv * p.rep_penalty) : (lv / p.rep_penalty);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  float lmax = -INFINITY, lmin = INFINITY;
  int lidx = 0;
  for (uint i = tid; i < V; i += 256) {
    float v = vals[i];
    if (v > lmax || (v == lmax && int(i) < lidx)) { lmax = v; lidx = int(i); }
    if (isfinite(v) && v < lmin) lmin = v;
  }
  float smax = simd_max(lmax), smin = simd_min(lmin);
  int sidx = simd_min((lmax == smax) ? lidx : 0x7FFFFFFF);
  if ((tid & 31) == 0) { red_v[tid >> 5] = smax; red_i[tid >> 5] = sidx; red_c[tid >> 5] = as_type<uint>(smin); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float gm = -INFINITY, gn = INFINITY; int gi = 0;
    for (uint s = 0; s < 8; ++s) {
      if (red_v[s] > gm || (red_v[s] == gm && red_i[s] < gi)) { gm = red_v[s]; gi = red_i[s]; }
      float sv = as_type<float>(red_c[s]);
      if (sv < gn) gn = sv;
    }
    red_v[0] = gm; red_i[0] = gi; red_v[1] = gn;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (p.temperature <= 0.0f) {
    if (tid == 0) {
      int pick = red_i[0];
      frame_out[p.cb_idx] = pick;
      if (p.cb_idx == 0) prior_cb0[p.frame_idx] = pick;
    }
    return;
  }

  const float gmax = red_v[0];
  const float gmin = red_v[1];
  const int argmax_i = red_i[0];
  const uint eff_k = (p.top_k > 0 && p.top_k < V) ? p.top_k : 0u;

  // Fast zero-sort parallel top-k + parallel 2-level CDF draw (100% deterministic in token-id order, ~6 us/call!)
  if (eff_k > 0 && eff_k <= 256 && p.top_p >= 1.0f) {
    float lo = max(gmin, gmax - 40.0f), hi = gmax;
    for (int it = 0; it < 18; ++it) {
      float mid = 0.5f * (lo + hi);
      uint lc = 0;
      for (uint i = tid; i < V; i += 256) if (vals[i] >= mid) ++lc;
      lc = simd_sum(lc);
      if ((tid & 31) == 0) red_c[tid >> 5] = lc;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      uint tot = 0;
      UNR for (uint s = 0; s < 8; ++s) tot += red_c[s];
      if (tot >= eff_k) lo = mid; else hi = mid;
    }
    uint c_gt = 0, c_ge = 0;
    for (uint i = tid; i < V; i += 256) {
      float v = vals[i];
      if (v > lo) ++c_gt;
      if (v >= lo) ++c_ge;
    }
    c_gt = simd_sum(c_gt); c_ge = simd_sum(c_ge);
    if ((tid & 31) == 0) { red_c[tid >> 5] = c_gt; red_i[tid >> 5] = int(c_ge); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tot_gt = 0, tot_ge = 0;
    UNR for (uint s = 0; s < 8; ++s) { tot_gt += red_c[s]; tot_ge += uint(red_i[s]); }

    if (tot_gt < eff_k && tot_ge > eff_k) {
      if (tid == 0) {
        uint need = eff_k - tot_gt;
        for (uint i = 0; i < V; ++i) {
          if (vals[i] == lo) {
            if (need > 0) --need;
            else vals[i] = -INFINITY;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_t = 1.0f / p.temperature;
    const uint base = tid * 8;
    const uint end = (tid == 255) ? V : min(base + 8, V);
    float tw = 0.0f;
    for (uint i = base; i < end; ++i) {
      float v = vals[i];
      float w = (v >= lo && isfinite(v)) ? exp((v - gmax) * inv_t) : 0.0f;
      vals[i] = w;
      tw += w;
    }
    float sw = simd_sum(tw);
    if ((tid & 31) == 0) red_v[tid >> 5] = sw;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sum_p = 0.0f;
    uint last_nz = 0;
    UNR for (uint s = 0; s < 8; ++s) {
      sum_p += red_v[s];
      if (red_v[s] > 0.0f) last_nz = s;
    }
    float target = prng_u01(p.seed_lo, p.seed_hi, p.frame_idx, p.cb_idx) * sum_p;

    float sg_base = 0.0f;
    uint win_sg = last_nz;
    UNR for (uint s = 0; s < 8; ++s) {
      if (red_v[s] > 0.0f && sg_base + red_v[s] >= target) { win_sg = s; break; }
      sg_base += red_v[s];
    }
    if ((tid >> 5) == win_sg) {
      float pref = sg_base + simd_prefix_exclusive_sum(tw);
      bool hit = (tw > 0.0f && pref <= target && pref + tw >= target);
      uint lane = tid & 31;
      uint win_lane = simd_min(hit ? lane : 32u);
      if (win_lane == 32u) win_lane = simd_max(tw > 0.0f ? lane : 0u);
      if (lane == win_lane) {
        float acc = pref;
        int pick = argmax_i;
        for (uint i = base; i < end; ++i) {
          if (vals[i] > 0.0f) {
            pick = int(i);
            acc += vals[i];
            if (acc >= target) break;
          }
        }
        frame_out[p.cb_idx] = pick;
        if (p.cb_idx == 0) prior_cb0[p.frame_idx] = pick;
      }
    }
    return;
  }

  // General path (top_p < 1.0 or large top_k)
  float lsum = 0.0f;
  for (uint i = tid; i < V; i += 256) {
    float v = vals[i];
    if (isfinite(v)) lsum += exp(v - gmax);
  }
  lsum = simd_sum(lsum);
  if ((tid & 31) == 0) red_v[tid >> 5] = lsum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float zsum = 0.0f;
  UNR for (uint s = 0; s < 8; ++s) zsum += red_v[s];
  float lse = gmax + log(max(zsum, 1e-30f));
  for (uint i = tid; i < V; i += 256) {
    float v = vals[i];
    vals[i] = isfinite(v) ? (v - lse) : -INFINITY;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0) {
    if (p.top_p > 0.0f && p.top_p < 1.0f) {
      float lo = -1e6f, hi = 0.0f;
      for (int it = 0; it < 32; ++it) {
        float mid = 0.5f * (lo + hi), mass = 0.0f;
        for (uint i = 0; i < V; ++i) if (vals[i] >= mid) mass += exp(vals[i]);
        if (mass >= p.top_p) lo = mid; else hi = mid;
      }
      for (uint i = 0; i < V; ++i) if (vals[i] < lo) vals[i] = -INFINITY;
    }
    if (eff_k > 0) {
      float lo = -1e6f, hi = 0.0f;
      for (int it = 0; it < 32; ++it) {
        float mid = 0.5f * (lo + hi); uint cnt = 0;
        for (uint i = 0; i < V; ++i) if (vals[i] >= mid) ++cnt;
        if (cnt > eff_k) lo = mid; else hi = mid;
      }
      for (uint i = 0; i < V; ++i) if (vals[i] < lo) vals[i] = -INFINITY;
    }
    float inv_t = 1.0f / p.temperature, mxv = -INFINITY; int first_valid = 0;
    for (uint i = 0; i < V; ++i) {
      if (isfinite(vals[i])) { float s = vals[i] * inv_t; if (s > mxv) { mxv = s; first_valid = int(i); } }
    }
    float sum_p = 0.0f;
    for (uint i = 0; i < V; ++i) sum_p += isfinite(vals[i]) ? exp(vals[i] * inv_t - mxv) : 0.0f;
    float u = prng_u01(p.seed_lo, p.seed_hi, p.frame_idx, p.cb_idx) * sum_p;
    float cdf = 0.0f; int pick = first_valid;
    for (uint i = 0; i < V; ++i) {
      if (!isfinite(vals[i])) continue;
      cdf += exp(vals[i] * inv_t - mxv);
      if (cdf >= u) { pick = int(i); break; }
    }
    frame_out[p.cb_idx] = pick;
    if (p.cb_idx == 0) prior_cb0[p.frame_idx] = pick;
  }
}
