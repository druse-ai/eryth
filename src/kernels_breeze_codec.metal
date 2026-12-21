// Breeze TTS 2 audio codec Metal kernels:
// 1. Streaming Qwen3TTSTokenizerV2 decoder: SplitRVQ, software-pipelined BM=32 BN=64 BK=32 N-major padded
//    simdgroup_matrix CausalConv1d / CausalTransposeConv1d / Linear GEMMs, small-M FP16 matvec,
//    SnakeBeta fused into pad/conv1d (zero separate SnakeBeta passes), depthwise ConvNeXt, sliding-72 transformer.
// 2. Mimi reference audio encoder: FP32 SeanetEncoder, 8L causal RoPE transformer, edge-padded ConvDownsample1d,
//    SplitRVQ nearest-neighbor encoding.
#include <metal_stdlib>
using namespace metal;

#define UNR _Pragma("clang loop unroll(full)")

inline float silu_f(float x) { return x / (1.0f + exp(-x)); }
inline float gelu_tanh_f(float x) {
  float xc = clamp(x, -6.5f, 6.5f);
  return 0.5f * x * (1.0f + tanh(0.7978845608f * (xc + 0.044715f * xc * xc * xc)));
}
inline float erf_approx(float x) {
  float s = (x < 0.0f) ? -1.0f : 1.0f;
  float ax = fabs(x);
  float t = 1.0f / (1.0f + 0.3275911f * ax);
  float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-ax * ax);
  return s * y;
}
inline float gelu_erf_f(float x) { return 0.5f * x * (1.0f + erf_approx(x * 0.7071067811865475f)); }
inline float elu_f(float x) { return (x >= 0.0f) ? x : (exp(x) - 1.0f); }
inline float snake_f(float x, float a, float ib) { float s = sin(x * a); return fma(ib, s * s, x); }

// ------------------------------------------------------------------ Decoder SplitRVQ lookup + proj
struct CdRvqP { uint T, nq, nsem, cbsize, vqdim, cbdim; };

kernel void cd_rvq_decode(device const int* codes [[buffer(0)]],
                          device const float* emb_first [[buffer(1)]],
                          device const half* proj_first [[buffer(2)]],
                          device const float* emb_rest [[buffer(3)]],
                          device const half* proj_rest [[buffer(4)]],
                          device float* out [[buffer(5)]],
                          constant CdRvqP& p [[buffer(6)]],
                          uint2 gid [[thread_position_in_grid]]) {
  uint o = gid.x, t = gid.y;
  if (o >= p.cbdim || t >= p.T) return;
  device const half* pf = proj_first + (ulong)o * p.vqdim;
  device const half* pr = proj_rest + (ulong)o * p.vqdim;
  int c0 = clamp(codes[(ulong)t * p.nq + 0], 0, int(p.cbsize) - 1);
  device const float* e0 = emb_first + (ulong)c0 * p.vqdim;
  float acc = 0.0f;
  for (uint d = 0; d < p.vqdim; ++d) {
    float vf = e0[d];
    float vr = 0.0f;
    for (uint q = 1; q < p.nq; ++q) {
      int cq = clamp(codes[(ulong)t * p.nq + q], 0, int(p.cbsize) - 1);
      vr += emb_rest[((ulong)(q - 1) * p.cbsize + cq) * p.vqdim + d];
    }
    acc = fma(vf, float(pf[d]), fma(vr, float(pr[d]), acc));
  }
  out[(ulong)t * p.cbdim + o] = acc;
}

// ------------------------------------------------------------------ Streaming history pad (+ fused SnakeBeta) & update
struct CdPadP { uint L, C, left_pad, right_pad, use_hist, pad_mode, apply_snake; };

kernel void cd_pad_input(device const float* hist [[buffer(0)]],
                         device const float* x [[buffer(1)]],
                         device float* out [[buffer(2)]],
                         device const float* alpha [[buffer(3)]],
                         device const float* inv_beta [[buffer(4)]],
                         constant CdPadP& p [[buffer(5)]],
                         uint2 gid [[thread_position_in_grid]]) {
  uint c = gid.x, i = gid.y;
  uint tot = p.left_pad + p.L + p.right_pad;
  if (c >= p.C || i >= tot) return;
  float v = 0.0f;
  if (i < p.left_pad) {
    if (p.use_hist) v = hist[(ulong)i * p.C + c];
    else if (p.pad_mode == 1 && p.L > 0) v = x[c];
  } else if (i < p.left_pad + p.L) {
    v = x[(ulong)(i - p.left_pad) * p.C + c];
    if (p.apply_snake) v = snake_f(v, alpha[c], inv_beta[c]);
  } else {
    if (p.pad_mode == 1 && p.L > 0) v = x[(ulong)(p.L - 1) * p.C + c];
  }
  out[(ulong)i * p.C + c] = v;
}

kernel void cd_save_hist(device const float* pad_buf [[buffer(0)]],
                         device float* hist [[buffer(1)]],
                         constant uint& L [[buffer(2)]],
                         constant uint& C [[buffer(3)]],
                         constant uint& pad [[buffer(4)]],
                         uint2 gid [[thread_position_in_grid]]) {
  uint c = gid.x, i = gid.y;
  if (c >= C || i >= pad) return;
  hist[(ulong)i * C + c] = pad_buf[(ulong)(L + i) * C + c];
}

// ------------------------------------------------------------------ Pipelined BM=32 BN=64 BK=32 Conv1d GEMM (+ optional SnakeBeta)
struct CdConvP { uint L_out, in_c, out_c, k, stride, dilation, add_res, apply_snake; };

kernel void cd_conv1d_gemm(device const float* pad_buf [[buffer(0)]],
                           device const half* W [[buffer(1)]],
                           device const float* bias [[buffer(2)]],
                           device float* Y [[buffer(3)]],
                           constant CdConvP& p [[buffer(4)]],
                           device const float* alpha [[buffer(5)]],
                           device const float* inv_beta [[buffer(6)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint t0 = tg.y * 32;
  const uint o0 = tg.x * 64;
  if (t0 >= p.L_out || o0 >= p.out_c) return;

  constexpr uint LDX = 40, LDW = 40;
  threadgroup half Xs[32 * LDX];
  threadgroup half Ws[64 * LDW];

  const uint sm = sg >> 1, sn = sg & 1;
  simdgroup_float8x8 acc[2][4];
  UNR for (int i = 0; i < 2; ++i)
    UNR for (int j = 0; j < 4; ++j)
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint K_tot = p.k * p.in_c;
  const uint n_c = (p.in_c + 31) >> 5;
  const uint total_steps = p.k * n_c;
  const uint xr = tid >> 2, xc = (tid & 3) * 8;
  const uint gt = t0 + xr;
  const bool xvalid = gt < p.L_out;
  const uint wr = tid >> 1, wc = (tid & 1) * 16;
  const uint go = o0 + wr;
  const bool wvalid = go < p.out_c;
  const bool aligned_c = ((p.in_c & 31) == 0);

  float4 xf0 = float4(0), xf1 = float4(0);
  half4 wh[4] = {half4(0), half4(0), half4(0), half4(0)};

  auto fetch = [&](uint step) {
    uint tap = step / n_c, c0 = (step % n_c) * 32;
    uint gc = c0 + xc;
    if (xvalid) {
      device const float* xp = pad_buf + (ulong)(gt * p.stride + tap * p.dilation) * p.in_c + gc;
      if (aligned_c) {
        xf0 = *(device const float4*)xp;
        xf1 = *(device const float4*)(xp + 4);
      } else {
        UNR for (uint j = 0; j < 4; ++j) xf0[j] = (gc + j < p.in_c) ? xp[j] : 0.0f;
        UNR for (uint j = 0; j < 4; ++j) xf1[j] = (gc + 4 + j < p.in_c) ? xp[4 + j] : 0.0f;
      }
      if (p.apply_snake) {
        float4 a0 = *(device const float4*)(alpha + gc);
        float4 b0 = *(device const float4*)(inv_beta + gc);
        float4 a1 = *(device const float4*)(alpha + gc + 4);
        float4 b1 = *(device const float4*)(inv_beta + gc + 4);
        float4 s0 = sin(xf0 * a0), s1 = sin(xf1 * a1);
        xf0 = fma(b0, s0 * s0, xf0);
        xf1 = fma(b1, s1 * s1, xf1);
      }
    }
    uint gwc = c0 + wc;
    if (wvalid) {
      device const half* wp = W + (ulong)go * K_tot + tap * p.in_c + gwc;
      if (aligned_c) {
        UNR for (int g = 0; g < 4; ++g) wh[g] = *(device const half4*)(wp + g * 4);
      } else {
        UNR for (int g = 0; g < 4; ++g)
          UNR for (int j = 0; j < 4; ++j) wh[g][j] = (gwc + g * 4 + j < p.in_c) ? wp[g * 4 + j] : half(0);
      }
    } else {
      UNR for (int g = 0; g < 4; ++g) wh[g] = half4(0);
    }
  };

  auto store = [&]() {
    threadgroup half4* xd = (threadgroup half4*)(Xs + xr * LDX + xc);
    if (xvalid) {
      xd[0] = half4(clamp(xf0, -65504.0f, 65504.0f));
      xd[1] = half4(clamp(xf1, -65504.0f, 65504.0f));
    } else {
      xd[0] = half4(0); xd[1] = half4(0);
    }
    threadgroup half4* wd = (threadgroup half4*)(Ws + wr * LDW + wc);
    UNR for (int g = 0; g < 4; ++g) wd[g] = wh[g];
  };

  fetch(0);
  for (uint step = 0; step < total_steps; ++step) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    store();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (step + 1 < total_steps) fetch(step + 1);

    threadgroup const half* xs = Xs + sm * 16 * LDX;
    threadgroup const half* ws = Ws + sn * 32 * LDW;
    UNR for (uint kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 ma[2], mb[4];
      simdgroup_load(ma[0], xs + 0 * LDX + kk, LDX);
      simdgroup_load(ma[1], xs + 8 * LDX + kk, LDX);
      UNR for (int j = 0; j < 4; ++j)
        simdgroup_load(mb[j], ws + j * 8 * LDW + kk, LDW, ulong2(0, 0), true);
      UNR for (int i = 0; i < 2; ++i)
        UNR for (int j = 0; j < 4; ++j)
          simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
    }
  }

  const uint lane = tid & 31, qid = lane >> 2;
  const uint fm = (qid & 4) + ((lane >> 1) & 3);
  const uint fn = (qid & 2) * 2 + (lane & 1) * 2;
  UNR for (int i = 0; i < 2; ++i) {
    const uint y_t = t0 + sm * 16 + i * 8 + fm;
    if (y_t >= p.L_out) continue;
    UNR for (int j = 0; j < 4; ++j) {
      auto e = acc[i][j].thread_elements();
      const uint y_o = o0 + sn * 32 + j * 8 + fn;
      UNR for (int h = 0; h < 2; ++h) {
        if (y_o + h < p.out_c) {
          ulong idx = (ulong)y_t * p.out_c + y_o + h;
          float val = e[h] + bias[y_o + h];
          Y[idx] = p.add_res ? (Y[idx] + val) : val;
        }
      }
    }
  }
}

// Direct FP32 Conv1d (final output conv & exact Mimi encoder).
kernel void cd_conv1d_direct_f32(device const float* pad_buf [[buffer(0)]],
                                 device const float* W [[buffer(1)]],
                                 device const float* bias [[buffer(2)]],
                                 device float* Y [[buffer(3)]],
                                 constant CdConvP& p [[buffer(4)]],
                                 uint2 gid [[thread_position_in_grid]]) {
  uint o = gid.x, t = gid.y;
  if (o >= p.out_c || t >= p.L_out) return;
  const uint K_tot = p.k * p.in_c;
  device const float* wr = W + (ulong)o * K_tot;
  float acc = bias[o];
  for (uint tap = 0; tap < p.k; ++tap) {
    device const float* xr = pad_buf + (ulong)(t * p.stride + tap * p.dilation) * p.in_c;
    device const float* wt = wr + tap * p.in_c;
    for (uint ic = 0; ic < p.in_c; ++ic) acc = fma(xr[ic], wt[ic], acc);
  }
  Y[(ulong)t * p.out_c + o] = p.add_res ? (Y[(ulong)t * p.out_c + o] + acc) : acc;
}

// ------------------------------------------------------------------ Pipelined BM=32 BN=64 BK=32 ConvTranspose1d GEMM
struct CdConvTP { uint L_in, in_c, out_c, stride, taps; };

kernel void cd_convt1d_gemm(device const float* pad_buf [[buffer(0)]],
                            device const half* W [[buffer(1)]],
                            device const float* bias [[buffer(2)]],
                            device float* Y [[buffer(3)]],
                            constant CdConvTP& p [[buffer(4)]],
                            uint3 tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint t0 = tg.y * 32;
  const uint o0 = tg.x * 64;
  const uint ph = tg.z;
  if (t0 >= p.L_in || o0 >= p.out_c || ph >= p.stride) return;

  constexpr uint LDX = 40, LDW = 40;
  threadgroup half Xs[32 * LDX];
  threadgroup half Ws[64 * LDW];

  const uint sm = sg >> 1, sn = sg & 1;
  simdgroup_float8x8 acc[2][4];
  UNR for (int i = 0; i < 2; ++i)
    UNR for (int j = 0; j < 4; ++j)
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint K_tot = p.taps * p.in_c;
  device const half* Wp = W + (ulong)ph * p.out_c * K_tot;
  const uint n_c = (p.in_c + 31) >> 5;
  const uint total_steps = p.taps * n_c;
  const uint xr = tid >> 2, xc = (tid & 3) * 8;
  const uint gt = t0 + xr;
  const bool xvalid = gt < p.L_in;
  const uint wr = tid >> 1, wc = (tid & 1) * 16;
  const uint go = o0 + wr;
  const bool wvalid = go < p.out_c;

  float4 xf0 = float4(0), xf1 = float4(0);
  half4 wh[4] = {half4(0), half4(0), half4(0), half4(0)};

  auto fetch = [&](uint step) {
    uint tap = step / n_c, c0 = (step % n_c) * 32;
    if (xvalid) {
      device const float* xp = pad_buf + (ulong)(gt + tap) * p.in_c + c0 + xc;
      xf0 = *(device const float4*)xp;
      xf1 = *(device const float4*)(xp + 4);
    }
    if (wvalid) {
      device const half* wp = Wp + (ulong)go * K_tot + tap * p.in_c + c0 + wc;
      UNR for (int g = 0; g < 4; ++g) wh[g] = *(device const half4*)(wp + g * 4);
    } else {
      UNR for (int g = 0; g < 4; ++g) wh[g] = half4(0);
    }
  };

  auto store = [&]() {
    threadgroup half4* xd = (threadgroup half4*)(Xs + xr * LDX + xc);
    if (xvalid) {
      xd[0] = half4(clamp(xf0, -65504.0f, 65504.0f));
      xd[1] = half4(clamp(xf1, -65504.0f, 65504.0f));
    } else {
      xd[0] = half4(0); xd[1] = half4(0);
    }
    threadgroup half4* wd = (threadgroup half4*)(Ws + wr * LDW + wc);
    UNR for (int g = 0; g < 4; ++g) wd[g] = wh[g];
  };

  fetch(0);
  for (uint step = 0; step < total_steps; ++step) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    store();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (step + 1 < total_steps) fetch(step + 1);

    threadgroup const half* xs = Xs + sm * 16 * LDX;
    threadgroup const half* ws = Ws + sn * 32 * LDW;
    UNR for (uint kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 ma[2], mb[4];
      simdgroup_load(ma[0], xs + 0 * LDX + kk, LDX);
      simdgroup_load(ma[1], xs + 8 * LDX + kk, LDX);
      UNR for (int j = 0; j < 4; ++j)
        simdgroup_load(mb[j], ws + j * 8 * LDW + kk, LDW, ulong2(0, 0), true);
      UNR for (int i = 0; i < 2; ++i)
        UNR for (int j = 0; j < 4; ++j)
          simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
    }
  }

  const uint lane = tid & 31, qid = lane >> 2;
  const uint fm = (qid & 4) + ((lane >> 1) & 3);
  const uint fn = (qid & 2) * 2 + (lane & 1) * 2;
  UNR for (int i = 0; i < 2; ++i) {
    const uint y_t = t0 + sm * 16 + i * 8 + fm;
    if (y_t >= p.L_in) continue;
    UNR for (int j = 0; j < 4; ++j) {
      auto e = acc[i][j].thread_elements();
      const uint y_o = o0 + sn * 32 + j * 8 + fn;
      UNR for (int h = 0; h < 2; ++h) {
        if (y_o + h < p.out_c) {
          Y[(ulong)(y_t * p.stride + ph) * p.out_c + y_o + h] = e[h] + bias[y_o + h];
        }
      }
    }
  }
}

// ------------------------------------------------------------------ Depthwise CausalConv1d (ConvNeXt)
struct CdDwP { uint L, C, k; };

kernel void cd_dwconv1d(device const float* pad_buf [[buffer(0)]],
                        device const float* W [[buffer(1)]],
                        device const float* bias [[buffer(2)]],
                        device float* Y [[buffer(3)]],
                        constant CdDwP& p [[buffer(4)]],
                        uint2 gid [[thread_position_in_grid]]) {
  uint c = gid.x, t = gid.y;
  if (c >= p.C || t >= p.L) return;
  float acc = bias[c];
  device const float* wc = W + (ulong)c * p.k;
  for (uint tap = 0; tap < p.k; ++tap) acc = fma(pad_buf[(ulong)(t + tap) * p.C + c], wc[tap], acc);
  Y[(ulong)t * p.C + c] = acc;
}

// ------------------------------------------------------------------ FP16-weight Linear (fast small-M matvec + BM=32 BN=64 GEMM)
struct CdLinP { uint M, N, K, has_bias, act_mode; };

// Small-M (M <= 8) matvec: NSG=2 (64 threads/TG), R=2 rows/SG -> 4 rows/TG, 16 halfs/lane (2 x uint4)
kernel void cd_f16_mv(device const float* A [[buffer(0)]],
                      device const half* W [[buffer(1)]],
                      device const float* bias [[buffer(2)]],
                      device float* C [[buffer(3)]],
                      constant CdLinP& p [[buffer(4)]],
                      uint tg [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  const uint r0 = (tg * 2 + sg) * 2;
  if (r0 >= p.N) return;
  const bool has_r1 = (r0 + 1) < p.N;
  const uint r1 = has_r1 ? (r0 + 1) : r0;

  device const half* wr0 = W + (ulong)r0 * p.K;
  device const half* wr1 = W + (ulong)r1 * p.K;
  float a0[8] = {0,0,0,0,0,0,0,0};
  float a1[8] = {0,0,0,0,0,0,0,0};

  for (uint col = lane * 16; col < p.K; col += 512) {
    half4 w0[4], w1[4];
    UNR for (int g = 0; g < 4; ++g) {
      w0[g] = *(device const half4*)(wr0 + col + g * 4);
      w1[g] = *(device const half4*)(wr1 + col + g * 4);
    }
    for (uint m = 0; m < p.M; ++m) {
      device const float* am = A + (ulong)m * p.K + col;
      UNR for (int g = 0; g < 4; ++g) {
        float4 xf = *(device const float4*)(am + g * 4);
        float4 f0 = float4(w0[g]), f1 = float4(w1[g]);
        a0[m] = fma(f0.x, xf.x, fma(f0.y, xf.y, fma(f0.z, xf.z, fma(f0.w, xf.w, a0[m]))));
        a1[m] = fma(f1.x, xf.x, fma(f1.y, xf.y, fma(f1.z, xf.z, fma(f1.w, xf.w, a1[m]))));
      }
    }
  }
  float b0 = p.has_bias ? bias[r0] : 0.0f;
  float b1 = (p.has_bias && has_r1) ? bias[r1] : 0.0f;
  for (uint m = 0; m < p.M; ++m) {
    float v0 = simd_sum(a0[m]) + b0;
    float v1 = simd_sum(a1[m]) + b1;
    if (lane == 0) {
      if (p.act_mode == 1) { v0 = gelu_erf_f(v0); v1 = gelu_erf_f(v1); }
      else if (p.act_mode == 2) { v0 = gelu_tanh_f(v0); v1 = gelu_tanh_f(v1); }
      C[(ulong)m * p.N + r0] = v0;
      if (has_r1) C[(ulong)m * p.N + r1] = v1;
    }
  }
}

kernel void cd_f16_linear(device const float* A [[buffer(0)]],
                          device const half* W [[buffer(1)]],
                          device const float* bias [[buffer(2)]],
                          device float* C [[buffer(3)]],
                          constant CdLinP& p [[buffer(4)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint m0 = tg.y * 32;
  const uint n0 = tg.x * 64;
  if (m0 >= p.M || n0 >= p.N) return;

  constexpr uint LDX = 40, LDW = 40;
  threadgroup half Xs[32 * LDX];
  threadgroup half Ws[64 * LDW];

  const uint sm = sg >> 1, sn = sg & 1;
  simdgroup_float8x8 acc[2][4];
  UNR for (int i = 0; i < 2; ++i)
    UNR for (int j = 0; j < 4; ++j)
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint xr = tid >> 2, xc = (tid & 3) * 8;
  const uint gm = m0 + xr;
  const bool xvalid = gm < p.M;
  const uint wr = tid >> 1, wc = (tid & 1) * 16;
  const uint gn = n0 + wr;
  const bool wvalid = gn < p.N;

  float4 xf0 = float4(0), xf1 = float4(0);
  half4 wh[4] = {half4(0), half4(0), half4(0), half4(0)};

  auto fetch = [&](uint k0) {
    if (xvalid) {
      device const float* xp = A + (ulong)gm * p.K + k0 + xc;
      xf0 = *(device const float4*)xp;
      xf1 = *(device const float4*)(xp + 4);
    }
    if (wvalid) {
      device const half* wp = W + (ulong)gn * p.K + k0 + wc;
      UNR for (int g = 0; g < 4; ++g) wh[g] = *(device const half4*)(wp + g * 4);
    } else {
      UNR for (int g = 0; g < 4; ++g) wh[g] = half4(0);
    }
  };

  auto store = [&]() {
    threadgroup half4* xd = (threadgroup half4*)(Xs + xr * LDX + xc);
    if (xvalid) {
      xd[0] = half4(clamp(xf0, -65504.0f, 65504.0f));
      xd[1] = half4(clamp(xf1, -65504.0f, 65504.0f));
    } else {
      xd[0] = half4(0); xd[1] = half4(0);
    }
    threadgroup half4* wd = (threadgroup half4*)(Ws + wr * LDW + wc);
    UNR for (int g = 0; g < 4; ++g) wd[g] = wh[g];
  };

  fetch(0);
  for (uint k0 = 0; k0 < p.K; k0 += 32) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    store();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 + 32 < p.K) fetch(k0 + 32);

    threadgroup const half* xs = Xs + sm * 16 * LDX;
    threadgroup const half* ws = Ws + sn * 32 * LDW;
    UNR for (uint kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 ma[2], mb[4];
      simdgroup_load(ma[0], xs + 0 * LDX + kk, LDX);
      simdgroup_load(ma[1], xs + 8 * LDX + kk, LDX);
      UNR for (int j = 0; j < 4; ++j)
        simdgroup_load(mb[j], ws + j * 8 * LDW + kk, LDW, ulong2(0, 0), true);
      UNR for (int i = 0; i < 2; ++i)
        UNR for (int j = 0; j < 4; ++j)
          simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
    }
  }

  const uint lane = tid & 31, qid = lane >> 2;
  const uint fm = (qid & 4) + ((lane >> 1) & 3);
  const uint fn = (qid & 2) * 2 + (lane & 1) * 2;
  UNR for (int i = 0; i < 2; ++i) {
    const uint rm = m0 + sm * 16 + i * 8 + fm;
    if (rm >= p.M) continue;
    UNR for (int j = 0; j < 4; ++j) {
      auto e = acc[i][j].thread_elements();
      const uint rn = n0 + sn * 32 + j * 8 + fn;
      UNR for (int h = 0; h < 2; ++h) {
        if (rn + h < p.N) {
          float val = e[h] + (p.has_bias ? bias[rn + h] : 0.0f);
          if (p.act_mode == 1) val = gelu_erf_f(val);
          else if (p.act_mode == 2) val = gelu_tanh_f(val);
          C[(ulong)rm * p.N + rn + h] = val;
        }
      }
    }
  }
}

// FP32 linear GEMM for Mimi reference encoder (exact match to FP32 reference, runs once per voice).
kernel void ce_f32_linear(device const float* A [[buffer(0)]],
                          device const float* W [[buffer(1)]],
                          device float* C [[buffer(2)]],
                          constant CdLinP& p [[buffer(3)]],
                          uint2 gid [[thread_position_in_grid]]) {
  uint o = gid.x, m = gid.y;
  if (o >= p.N || m >= p.M) return;
  device const float* ar = A + (ulong)m * p.K;
  device const float* wr = W + (ulong)o * p.K;
  float acc = 0.0f;
  for (uint k = 0; k < p.K; ++k) acc = fma(ar[k], wr[k], acc);
  if (p.act_mode == 2) acc = gelu_tanh_f(acc);
  C[(ulong)m * p.N + o] = acc;
}

// ------------------------------------------------------------------ Elementwise & Norms (FP32)
kernel void cd_elu(device const float* X [[buffer(0)]],
                   device float* Y [[buffer(1)]],
                   constant uint& count [[buffer(2)]],
                   uint gid [[thread_position_in_grid]]) {
  if (gid >= count) return;
  Y[gid] = elu_f(X[gid]);
}

kernel void cd_silu_mul(device float* G [[buffer(0)]],
                        device const float* U [[buffer(1)]],
                        constant uint& count [[buffer(2)]],
                        uint gid [[thread_position_in_grid]]) {
  if (gid >= count) return;
  G[gid] = silu_f(G[gid]) * U[gid];
}

kernel void cd_layerscale_add(device float* H [[buffer(0)]],
                              device const float* X [[buffer(1)]],
                              device const float* scale [[buffer(2)]],
                              constant uint& L [[buffer(3)]],
                              constant uint& C [[buffer(4)]],
                              uint2 gid [[thread_position_in_grid]]) {
  uint c = gid.x, t = gid.y;
  if (c >= C || t >= L) return;
  ulong idx = (ulong)t * C + c;
  H[idx] = fma(X[idx], scale[c], H[idx]);
}

kernel void cd_clamp_wav(device const float* X [[buffer(0)]],
                         device float* Y [[buffer(1)]],
                         constant uint& count [[buffer(2)]],
                         uint gid [[thread_position_in_grid]]) {
  if (gid >= count) return;
  Y[gid] = clamp(X[gid], -1.0f, 1.0f);
}

struct CdNormP { uint C; float eps; uint is_layernorm; };

kernel void cd_norm(device const float* X [[buffer(0)]],
                    device const float* W [[buffer(1)]],
                    device const float* B [[buffer(2)]],
                    device float* Y [[buffer(3)]],
                    constant CdNormP& p [[buffer(4)]],
                    uint row [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float red[8];
  device const float* xr = X + (ulong)row * p.C;
  device float* yr = Y + (ulong)row * p.C;
  float mean = 0.0f;
  if (p.is_layernorm) {
    float s = 0.0f;
    for (uint i = tid; i < p.C; i += 256) s += xr[i];
    s = simd_sum(s);
    if ((tid & 31) == 0) red[tid >> 5] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f; for (uint k = 0; k < 8; ++k) tot += red[k];
    mean = tot / float(p.C);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float ss = 0.0f;
  for (uint i = tid; i < p.C; i += 256) {
    float d = xr[i] - mean;
    ss = fma(d, d, ss);
  }
  ss = simd_sum(ss);
  if ((tid & 31) == 0) red[tid >> 5] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f; for (uint k = 0; k < 8; ++k) tot += red[k];
  float inv = rsqrt(tot / float(p.C) + p.eps);
  for (uint i = tid; i < p.C; i += 256) {
    float v = (xr[i] - mean) * inv * W[i];
    if (p.is_layernorm) v += B[i];
    yr[i] = v;
  }
}

// ------------------------------------------------------------------ Codec & Mimi Transformer RoPE + Sliding Attention
struct CdRopeP { uint T, nh, nkv, hd, pos0, ring_size, use_ring, fused_qkv; };

kernel void cd_tf_rope_kv(device float* Q [[buffer(0)]],
                          device float* K [[buffer(1)]],
                          device const float* V [[buffer(2)]],
                          device const float* inv_f [[buffer(3)]],
                          device float* Kc [[buffer(4)]],
                          device float* Vc [[buffer(5)]],
                          constant CdRopeP& p [[buffer(6)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
  const uint h = tg.x, t = tg.y;
  const uint half_d = p.hd >> 1;
  if (tid >= half_d || t >= p.T) return;
  const uint is_k = (h >= p.nh) ? 1u : 0u;
  const uint hi = is_k ? (h - p.nh) : h;
  const uint pos = p.pos0 + t;
  const float ang = float(pos) * inv_f[tid];
  const float cs = cos(ang), sn = sin(ang);

  device float* vec;
  device const float* vvec = nullptr;
  if (p.fused_qkv) {
    ulong base = (ulong)t * 3 * p.nh * p.hd;
    vec = Q + base + (ulong)(is_k ? (p.nh + hi) : hi) * p.hd;
    if (is_k) vvec = Q + base + (ulong)(2 * p.nh + hi) * p.hd;
  } else {
    vec = is_k ? (K + ((ulong)t * p.nkv + hi) * p.hd)
               : (Q + ((ulong)t * p.nh + hi) * p.hd);
    if (is_k) vvec = V + ((ulong)t * p.nkv + hi) * p.hd;
  }
  float x0 = vec[tid], x1 = vec[tid + half_d];
  float r0 = x0 * cs - x1 * sn;
  float r1 = x1 * cs + x0 * sn;
  vec[tid] = r0;
  vec[tid + half_d] = r1;
  if (is_k) {
    uint slot = p.use_ring ? (pos % p.ring_size) : t;
    uint stride = p.use_ring ? p.ring_size : p.T;
    ulong dst = ((ulong)hi * stride + slot) * p.hd;
    Kc[dst + tid]          = r0;
    Kc[dst + tid + half_d] = r1;
    Vc[dst + tid]          = vvec[tid];
    Vc[dst + tid + half_d] = vvec[tid + half_d];
  }
}

struct CdAttnP { uint T, nh, nkv, hd, pos0, win, ring_size, use_ring, fused_qkv; float scale; };

kernel void cd_tf_attn(device const float* Q [[buffer(0)]],
                       device const float* Kc [[buffer(1)]],
                       device const float* Vc [[buffer(2)]],
                       device float* O [[buffer(3)]],
                       constant CdAttnP& p [[buffer(4)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x, qi = tg.y;
  if (h >= p.nh || qi >= p.T) return;
  const uint kvh = h / (p.nh / p.nkv);
  device const float* qr = p.fused_qkv
      ? (Q + ((ulong)qi * 3 * p.nh + h) * p.hd)
      : (Q + ((ulong)qi * p.nh + h) * p.hd);
  float q0 = qr[lane] * p.scale;
  float q1 = qr[lane + 32] * p.scale;

  const uint qpos = p.pos0 + qi;
  const uint k_start = (qpos + 1 > p.win) ? (qpos + 1 - p.win) : 0u;
  const uint stride = p.use_ring ? p.ring_size : p.T;
  const ulong k_head = (ulong)kvh * stride * p.hd;

  float m = -INFINITY, l = 0.0f, a0 = 0.0f, a1 = 0.0f;
  for (uint kp = k_start; kp <= qpos; ++kp) {
    uint slot = p.use_ring ? (kp % p.ring_size) : kp;
    device const float* kr = Kc + k_head + (ulong)slot * p.hd;
    device const float* vr = Vc + k_head + (ulong)slot * p.hd;
    float s = simd_sum(fma(q0, kr[lane], q1 * kr[lane + 32]));
    float mn = max(m, s);
    float eo = exp(m - mn), en = exp(s - mn);
    l = l * eo + en;
    a0 = a0 * eo + en * vr[lane];
    a1 = a1 * eo + en * vr[lane + 32];
    m = mn;
  }
  float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  device float* orow = O + ((ulong)qi * p.nh + h) * p.hd;
  orow[lane]      = a0 * inv_l;
  orow[lane + 32] = a1 * inv_l;
}

// ------------------------------------------------------------------ Mimi Encoder RVQ nearest-neighbor quantizer
struct CeRvqP { uint T, cbsize, vqdim, nq_out, out_cb, q_idx, subtract; };

kernel void ce_rvq_step(device float* res [[buffer(0)]],
                        device const float* emb [[buffer(1)]],
                        device const float* c2 [[buffer(2)]],
                        device int* codes [[buffer(3)]],
                        constant CeRvqP& p [[buffer(4)]],
                        uint t [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
  if (t >= p.T) return;
  threadgroup float rx[256];
  threadgroup float best_v[8];
  threadgroup int   best_i[8];

  device float* rt = res + (ulong)t * p.vqdim;
  if (tid < p.vqdim) rx[tid] = rt[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const float* eq = emb + (ulong)p.q_idx * p.cbsize * p.vqdim;
  device const float* c2q = c2 + (ulong)p.q_idx * p.cbsize;
  float bv = INFINITY;
  int bi = 0;
  for (uint c = tid; c < p.cbsize; c += 256) {
    device const float* ec = eq + (ulong)c * p.vqdim;
    float dot = 0.0f;
    for (uint d = 0; d < p.vqdim; ++d) dot = fma(rx[d], ec[d], dot);
    float dist = c2q[c] - dot;
    if (dist < bv || (dist == bv && int(c) < bi)) { bv = dist; bi = int(c); }
  }
  float sm = simd_min(bv);
  int si = simd_min((bv == sm) ? bi : 0x7FFFFFFF);
  if ((tid & 31) == 0) { best_v[tid >> 5] = sm; best_i[tid >> 5] = si; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float gm = INFINITY; int gi = 0;
    for (uint s = 0; s < 8; ++s) {
      if (best_v[s] < gm || (best_v[s] == gm && best_i[s] < gi)) { gm = best_v[s]; gi = best_i[s]; }
    }
    best_i[0] = gi;
    codes[(ulong)t * p.nq_out + p.out_cb] = gi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (p.subtract && tid < p.vqdim) {
    int pick = best_i[0];
    rt[tid] = rx[tid] - eq[(ulong)pick * p.vqdim + tid];
  }
}

kernel void ce_proj_f32(device const float* X [[buffer(0)]],
                        device const float* W [[buffer(1)]],
                        device float* Y [[buffer(2)]],
                        constant uint& T [[buffer(3)]],
                        constant uint& in_c [[buffer(4)]],
                        constant uint& out_c [[buffer(5)]],
                        uint2 gid [[thread_position_in_grid]]) {
  uint o = gid.x, t = gid.y;
  if (o >= out_c || t >= T) return;
  device const float* xr = X + (ulong)t * in_c;
  device const float* wr = W + (ulong)o * in_c;
  float acc = 0.0f;
  for (uint i = 0; i < in_c; ++i) acc = fma(xr[i], wr[i], acc);
  Y[(ulong)t * out_c + o] = acc;
}
