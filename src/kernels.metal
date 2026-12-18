// Qwen4-35B-A3B decode/verify kernels (MLX affine quant, group 64, 4- or 8-bit).
// Compiled at runtime by engine.mm with -D MODEL_BITS=<4|8> -D NSG=<simdgroups per matvec TG>.
// Every kernel takes NT (tokens in the pass, 1..8) as a template parameter; per-token arithmetic
// does not depend on NT, so a verify pass reproduces sequential decode.
// Rounding: the reference (mlx-vlm) keeps activations in bf16 between ops; rb() marks those points.
#include <metal_stdlib>
using namespace metal;
#ifndef ERYTH_TILE
#define ERYTH_TILE 0  // TILE mode (DX & 0x1000000 / 0x2000000) and the certified head: off in normal builds (-DERYTH_TILE=1)
#endif
#if NAX  // Metal 4 tensor ops (neural accelerators, M5 and later); compiled into a separate library by engine.mm
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

#ifndef NSG
#define NSG 2
#endif
#ifndef EXP
#define EXP 0
#endif
#ifndef MODEL_BITS
#define MODEL_BITS 4
#endif
#ifndef PUNIQ
#define PUNIQ 0
#endif
// fast mode, lossy (engine.mm ecap, --fast-ecap): in a pass of NT > 1 rows, an expert that only one row t >= 1
// picked, with renormalised weight below ECAP / 1000, is dropped from that row (its other weights renormalised), so
// its weights are not read for that pass. Row 0 (the token after the last accepted one) is never changed.
#ifndef ECAP
#define ECAP 0
#endif
#ifndef FHEAD
#define FHEAD 0
#endif

// The model's shapes. engine.mm passes every one of them from the model's config.json (struct Shape, under the same
// names); the defaults are Qwen4-35B-A3B's, for the offline compile (build.sh) and the model-free self-tests.
#ifndef HID
#define HID 2048      // hidden_size
#endif
#ifndef NHC
#define NHC 4         // hyper-connection streams (hc_count)
#endif
#ifndef LR
#define LR 256        // hc_lowrank
#endif
#ifndef NE
#define NE 256        // experts
#endif
#ifndef TOPK
#define TOPK 8        // experts per token
#endif
#ifndef FFN
#define FFN 512       // expert (and shared expert) intermediate size
#endif
#ifndef DK
#define DK 128        // gated delta net: key head dim
#endif
#ifndef DV
#define DV 128        // value head dim
#endif
#ifndef NKH
#define NKH 16        // key heads
#endif
#ifndef NVH
#define NVH 32        // value heads
#endif
#ifndef CONVK
#define CONVK 4       // causal conv kernel
#endif
#ifndef NQH
#define NQH 16        // attention: query heads
#endif
#ifndef NKV
#define NKV 2         // KV heads
#endif
#ifndef HD
#define HD 256        // head dim
#endif
#ifndef IH
#define IH 4          // indexer heads
#endif
#ifndef IHD
#define IHD 128       // indexer head dim
#endif
#ifndef CR
#define CR 4          // keys per indexer block
#endif
#ifndef BUDGET
#define BUDGET 2048   // keys attended (indexer budget)
#endif
#ifndef HCD
#define HCD (NHC * HID)
#endif
#ifndef PROJW
#define PROJW (LR + NHC)
#endif
#ifndef KEYD
#define KEYD (NKH * DK)
#endif
#ifndef VALD
#define VALD (NVH * DV)
#endif
#ifndef CONVD
#define CONVD (2 * KEYD + VALD)
#endif
#ifndef QPD
#define QPD (2 * NQH * HD)
#endif
#ifndef BTOPK
#define BTOPK (BUDGET / CR)
#endif
// Values the kernels' thread layouts and per-lane arrays were written for. engine.mm (shape_unsupported) refuses a
// config.json that breaks one with a clear message before it compiles this file; these catch a direct compile.
static_assert(HID == 2048 && NHC == 4, "ple_mix, ple_a_p, ple_b_p, mtp_in (8 columns per thread of 1024), sq[4] arrays");
static_assert(LR == 256, "hc_post: 16 lanes of 16 columns");
static_assert(NE == 256 && TOPK == 8, "route_tg, route1, route_p: 8 router logits per lane; struct Route");
static_assert(FFN == 512, "moe_down: one 16-column chunk per lane");
static_assert(DK == 128 && DV == 128 && NVH % NKH == 0, "delta_step, gnorm: 8 lanes x 16 keys, 4 values per lane");
static_assert(CONVK == 4, "delta_in, dconv_p: four conv taps");
static_assert(HD == 256 && NQH == 8 * NKV && NQH * HD == VALD, "attn_prep, attn_decode, attn_combine, out_inject");
static_assert(IH == 4 && IHD == 128 && CR == 4 && BUDGET == 2048, "attn_prep, idx_score, idx_topk");
#ifndef KS
#define KS 64
#endif
#define NSPLIT ((BUDGET + CR + KS - 1) / KS)
#define EPS 1e-6f      // rms_norm_eps
// simdgroups per moe_gate_up threadgroup: each threadgroup routes for itself, so fewer, larger groups
#ifndef GUSG
#define GUSG 4
#endif
#ifndef GUR
#define GUR 2    // rows (of gate and of up) per simdgroup in moe_gate_up (QW_GUR; a row's arithmetic does not depend on it)
#endif
#ifndef SSQS
#define SSQS 512  // stride of the per-threadgroup sum-of-squares partials of H, per (token, stream)
#endif
#ifndef MDSG
#define MDSG 8   // simdgroups per moe_down threadgroup (split the experts)
#endif
#define OSG 4    // simdgroups per out_inject threadgroup (split K)

struct StepP {
  int pos0;     // position of token 0 of this pass
  int nt;       // tokens in this pass
  int cur;      // delta-state slot to read
  int smode;    // 0: write state after every token, 1: only after the last token
  int nslot;    // number of delta-state slots
  int chain;    // embed reads its token from the previous argmax
  int maxctx;   // KV capacity (tokens)
  int write_logits;
  int commit_m; // tokens of the previous pass to fold into conv states
  int ntmax;    // pending-buffer stride (tokens)
};

inline float rb(float x) { return float(bfloat(x)); }
inline float sigm(float x) { return 1.0f / (1.0f + metal::precise::exp(-x)); }
inline float silu_b(float x) { return rb(x * rb(sigm(x))); }  // nn.silu on a bf16 array

// MLX-style quantized dot: x is prescaled by 16^-i (4-bit) / 256^-i (8-bit) so a masked, unshifted
// word multiplies directly; the group affine is applied once per 16 values: s * dot + b * sum(x).
template <int BITS> inline float prescale16(thread const float* x, thread float* xs) {
  float sum = 0.f;
  for (int i = 0; i < 16; ++i) {
    sum += x[i];
    if (BITS == 4) xs[i] = x[i] * (1.0f / float(1u << (4 * (i % 8))));
    else if (BITS == 2) xs[i] = x[i] * (1.0f / float(1u << (2 * i)));  // FHEAD pre-head only
    else xs[i] = x[i] * (1.0f / float(1u << (8 * (i % 4))));
  }
  return sum;
}
template <int BITS> inline float qdot16(thread const uint* w, thread const float* xs) {
  float a = 0.f;
  if (BITS == 4) {
    for (int j = 0; j < 2; ++j)
      for (int k = 0; k < 8; ++k) a = fma(xs[8 * j + k], float(w[j] & (15u << (4 * k))), a);
  } else if (BITS == 2) {
    for (int k = 0; k < 16; ++k) a = fma(xs[k], float(w[0] & (3u << (2 * k))), a);
  } else {
    for (int j = 0; j < 4; ++j)
      for (int k = 0; k < 4; ++k) a = fma(xs[4 * j + k], float(w[j] & (255u << (8 * k))), a);
  }
  return a;
}
// MVH (engine.mm mvh, --fast-mvh): for NT > 1 the integer-to-float conversion of the masked weight words is done
// once per weight chunk instead of once per token row; qdot16f then runs the same fma chain on the same values, so
// every output is bit-identical to qdot16's
#ifndef MVH
#define MVH 0
#endif
template <int BITS> inline void wexp(thread const uint* w, thread float* wf) {
  for (int i = 0; i < 16; ++i)
    wf[i] = BITS == 4 ? float(w[i / 8] & (15u << (4 * (i % 8)))) : BITS == 2 ? float(w[0] & (3u << (2 * i)))
                      : float(w[i / 4] & (255u << (8 * (i % 4))));
}
inline float qdot16f(thread const float* wf, thread const float* xs) {
  float a = 0.f;
  for (int i = 0; i < 16; ++i) a = fma(xs[i], wf[i], a);
  return a;
}
// Quantized weights are 4-byte aligned only (mlx-community files place many tensors at 4 mod 8/16; Store::q), and
// Metal specifies uint2/uint4 loads for 8/16-byte aligned addresses: the packed types need only the 4 of a uint.
template <int BITS> inline void ldw(device const uint* p, thread uint* w) {
  if (BITS == 4) { packed_uint2 v = *(device const packed_uint2*)p; w[0] = v.x; w[1] = v.y; }
  else if (BITS == 2) w[0] = *p;
  else { packed_uint4 v = *(device const packed_uint4*)p; w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w; }
}
// dequantised 16 values (for kernels that keep weights in registers across many inputs)
template <int BITS> inline void deq16(device const uint* p, float s, float b, thread float* w) {
  uint q[BITS / 2];
  ldw<BITS>(p, q);
  for (int i = 0; i < 16; ++i) {
    uint v = BITS == 4 ? (q[i / 8] >> (4 * (i % 8))) & 15u : (q[i / 4] >> (8 * (i % 4))) & 255u;
    w[i] = fma(s, float(v), b);
  }
}

// x loaders: load(t, k, out[16]) gives the 16 inputs starting at column k for token t
struct XPlain {
  device const bfloat* x; uint stride;
  inline void load(uint t, uint k, thread float* o) const {
    device const bfloat* p = x + t * stride + k;
    for (int i = 0; i < 16; ++i) o[i] = float(p[i]);
  }
};
// slot k reads token row (tmap >> 4k) & 15: the routed tokens of one expert, compacted (DX & 0x400000)
struct XIdx {
  device const bfloat* x; uint stride; uint tmap;
  inline void load(uint k, uint kk, thread float* o) const {
    device const bfloat* p = x + ((tmap >> (4 * k)) & 15u) * stride + kk;
    for (int i = 0; i < 16; ++i) o[i] = float(p[i]);
  }
};
#if ERYTH_TILE  // TILE MoE loader
// as XIdx, up to 16 tokens (TILE mode)
struct XIdxL {
  device const bfloat* x; uint stride; ulong tmap;
  inline void load(uint k, uint kk, thread float* o) const {
    device const bfloat* p = x + ((tmap >> (4 * k)) & 15u) * stride + kk;
    for (int i = 0; i < 16; ++i) o[i] = float(p[i]);
  }
};
#endif  // ERYTH_TILE
struct XF32 {
  threadgroup const float* x; uint stride;
  inline void load(uint t, uint k, thread float* o) const {
    threadgroup const float* p = x + t * stride + k;
    for (int i = 0; i < 16; ++i) o[i] = p[i];
  }
};

#ifndef DX
#define DX 0x721301
#endif
#ifndef MVTG
#define MVTG 0  // DX & 0x800000: also run the other kernels' mv/mv_gu as tiles in place (QW_MVTG=1; 2.2x slower, see below)
#endif
#ifndef MVTK
#define MVTK 4  // mm4 tile: simdgroups that split the columns of one 8-row block (QW_MVTK; divides NSG)
#endif
#ifndef MVTU
#define MVTU 4  // mv_tile: groups of 64 columns in flight per simdgroup (QW_MVTU)
#endif
// DX & 0x800000 (row-invariant tile matvec): R <= 8 rows x NT tokens as 8x8 simdgroup-matrix tiles. Per group of 64 columns, C = X Q^T
// over 8 MMAs (tile t's k-index i is column 8 i + t, so each lane reads contiguous runs: activations X[token sm]
// [8 sn, 8 sn + 16), quantized values of rows sn, sn + 1 at [8 sm, 8 sm + 8)), then y += s * C + b * sum(x). Tokens are
// taken 8 at a time; rows of absent tokens are zero. An output row of an MMA does not depend on the other rows
// (tools/row_invariance.mm, M5 Max and M4), so token t's result is the same for every NT: verify passes still equal
// sequential decode. The summation order differs from the scalar path, so outputs differ from DX without this bit.
// Tried 2026-12-17 and left off: with tiles in mm4 and lm_head only, plain 1-token decode at 2K was 2.1% slower on
// M5 Max 8-bit (123.0 -> 120.4 tok/s), 9.8% on M5 Max 4-bit (187.7 -> 169.4), 7.8% on M4 Max 4-bit (166.0 -> 153.1) and
// 8.0% on M4 Pro 4-bit (98.3 -> 90.4); per call at 1 token lm_head 923 vs 901 us and mm4 ~565 vs 473 us on M5 Max 8-bit,
// 1.5-1.7x slower on M4. At 8 tokens it saves ~4% of an M5 Max 8-bit pass (lm_head 1052 vs 1836 us, mm4 602 vs 989).
// DFlash still equals plain with it on (widths 3 and 7, 256/256).
// The result is left in acc so that the caller's ssum (a sum over lanes) yields it: one lane holds each (row, token),
// the others hold 0.
// out(r, t, y, y2) is called by the lane that owns row r of token t (twice per lane and 8-token block).
template <int BITS, int NT, int R, typename XL, bool GU, typename F>
inline void mv_tile(device const uint* W, device const bfloat* S, device const bfloat* B,
                    device const uint* W2, device const bfloat* S2, device const bfloat* B2, uint wpr, uint G, uint K,
                    uint nvalid, thread const XL& xl, uint c0, uint cstep, int n, F out) {
  static_assert(R <= 8, "mv_tile: at most 8 rows");
  const uint lane = c0 % 32, s0 = c0 / 32, ns = cstep / 32, ng = K / 64;
  const ushort qid = lane / 4, sm = (qid & 4) + (lane / 2) % 4, sn = (qid & 2) * 2 + (lane % 2) * 2;
  const bool ok0 = sn < (uint)R, ok1 = sn + 1 < (uint)R;
  const uint rr0 = min((uint)sn, nvalid - 1), rr1 = min((uint)sn + 1, nvalid - 1);
  constexpr int U = MVTU;  // groups in flight per simdgroup: their quantized words are loaded first, packed
  // quantized value i (0..7) of a lane's 8 consecutive columns from its packed words
  auto qv = [&](uint2 w, int i) -> float {
    return BITS == 8 ? float((w[i / 4] >> (8 * (i % 4))) & 255u) : float((w.x >> (4 * i)) & 15u);
  };
  auto ldq = [&](device const uint* w) -> uint2 { return BITS == 8 ? uint2(*(device const packed_uint2*)w) : uint2(*w, 0u); };
  for (int tb = 0; tb < NT; tb += 8) {
    const bool live = tb + sm < min(n, NT);
    float y0 = 0.f, y1 = 0.f, z0 = 0.f, z1 = 0.f;
    for (uint g0 = s0; g0 < ng; g0 += U * ns) {
      uint2 w0[U], w1[U], v0[U], v1[U];
      for (int u = 0; u < U; ++u) {  // the group index is the same in every lane: no divergence
        const uint g = min(g0 + u * ns, ng - 1), wo = (g * 64 + 8 * sm) * BITS / 32;
        w0[u] = ldq(W + rr0 * wpr + wo); w1[u] = ldq(W + rr1 * wpr + wo);
        if (GU) { v0[u] = ldq(W2 + rr0 * wpr + wo); v1[u] = ldq(W2 + rr1 * wpr + wo); }
      }
      for (int u = 0; u < U; ++u) {  // the groups' contributions in column order
        const uint g = g0 + u * ns;
        if (g >= ng) break;
        float xa[16];
        if (live) xl.load(tb + sm, g * 64 + 8 * sn, xa);
        else for (int i = 0; i < 16; ++i) xa[i] = 0.f;
        float xs = 0.f;
        for (int i = 0; i < 16; ++i) xs += xa[i];
        xs += simd_shuffle_xor(xs, 1);
        xs += simd_shuffle_xor(xs, 8);
        simdgroup_float8x8 c = simdgroup_float8x8(0.f), c2 = simdgroup_float8x8(0.f), am, bm, bm2;
        for (int t = 0; t < 8; ++t) {
          am.thread_elements()[0] = xa[t]; am.thread_elements()[1] = xa[8 + t];
          bm.thread_elements()[0] = ok0 ? qv(w0[u], t) : 0.f; bm.thread_elements()[1] = ok1 ? qv(w1[u], t) : 0.f;
          simdgroup_multiply_accumulate(c, am, bm, c);
          if (GU) {
            bm2.thread_elements()[0] = ok0 ? qv(v0[u], t) : 0.f; bm2.thread_elements()[1] = ok1 ? qv(v1[u], t) : 0.f;
            simdgroup_multiply_accumulate(c2, am, bm2, c2);
          }
        }
        y0 += fma(float(S[rr0 * G + g]), c.thread_elements()[0], float(B[rr0 * G + g]) * xs);
        y1 += fma(float(S[rr1 * G + g]), c.thread_elements()[1], float(B[rr1 * G + g]) * xs);
        if (GU) {
          z0 += fma(float(S2[rr0 * G + g]), c2.thread_elements()[0], float(B2[rr0 * G + g]) * xs);
          z1 += fma(float(S2[rr1 * G + g]), c2.thread_elements()[1], float(B2[rr1 * G + g]) * xs);
        }
      }
    }
    if (tb + sm < NT) {
      if (ok0) out(sn, tb + sm, y0, z0);
      if (ok1) out(sn + 1, tb + sm, y1, z1);
    }
  }
}
#if ERYTH_TILE
// TILE mode (DX & 0x1000000): NB blocks of 8 rows x NT tokens per simdgroup, sharing each group's activation loads
// and sums. Every block runs exactly mv_tile's MMA sequence (same tiles, same column order, same s/b epilogue), so a
// row's value does not depend on NB, on the other blocks or on the other tokens. Rows past nvalid are clamped reads
// whose outputs are not reported. out(r, t, y) is called by the lane that owns row r (0..8 NB) of token t.
#ifndef TLB
#define TLB 2  // TILE mode: 8-row blocks per simdgroup (QW_TLB; 1, 2 or 4)
#endif
#ifndef TLU
#define TLU 2  // TILE mode: groups of 64 columns in flight per simdgroup (QW_TLU)
#endif
#ifndef TLT
#define TLT 0  // TILE mode: MMA input type, 0 float, 2 bfloat (QW_TLT; activations are bf16-rounded and quantized
#endif         // values small integers, so bfloat inputs are exact and only the MMA's internal sums could differ)
#if TLT == 2
typedef simdgroup_bfloat8x8 tl_in8x8; typedef bfloat tl_in;
#elif TLT == 1
typedef simdgroup_half8x8 tl_in8x8; typedef half tl_in;
#else
typedef simdgroup_float8x8 tl_in8x8; typedef float tl_in;
#endif
template <int BITS, int NT, int NB, typename XL, typename F>
inline void mv_tilen(device const uint* W, device const bfloat* S, device const bfloat* B, uint wpr, uint G, uint K,
                     uint nvalid, thread const XL& xl, uint lane, int n, F out) {
  const uint ng = K / 64;
  const ushort qid = lane / 4, sm = (qid & 4) + (lane / 2) % 4, sn = (qid & 2) * 2 + (lane % 2) * 2;
  uint ra[NB], rb_[NB];
  for (int b = 0; b < NB; ++b) { ra[b] = min(8u * b + sn, nvalid - 1); rb_[b] = min(8u * b + sn + 1, nvalid - 1); }
  constexpr int U = TLU;
  auto qv = [&](uint2 w, int i) -> float {
    return BITS == 8 ? float((w[i / 4] >> (8 * (i % 4))) & 255u) : float((w.x >> (4 * i)) & 15u);
  };
  auto ldq = [&](device const uint* w) -> uint2 { return BITS == 8 ? uint2(*(device const packed_uint2*)w) : uint2(*w, 0u); };
  for (int tb = 0; tb < NT; tb += 8) {
    const bool live = tb + sm < min(n, NT);
    float y0[NB], y1[NB];
    for (int b = 0; b < NB; ++b) { y0[b] = 0.f; y1[b] = 0.f; }
    for (uint g0 = 0; g0 < ng; g0 += U) {
      uint2 w0[U][NB], w1[U][NB];
      for (int u = 0; u < U; ++u) {
        const uint g = min(g0 + u, ng - 1), wo = (g * 64 + 8 * sm) * BITS / 32;
        for (int b = 0; b < NB; ++b) { w0[u][b] = ldq(W + ra[b] * wpr + wo); w1[u][b] = ldq(W + rb_[b] * wpr + wo); }
      }
      for (int u = 0; u < U; ++u) {
        const uint g = g0 + u;
        if (g >= ng) break;
        float xa[16];
        if (live) xl.load(tb + sm, g * 64 + 8 * sn, xa);
        else for (int i = 0; i < 16; ++i) xa[i] = 0.f;
        float xs = 0.f;
        for (int i = 0; i < 16; ++i) xs += xa[i];
        xs += simd_shuffle_xor(xs, 1);
        xs += simd_shuffle_xor(xs, 8);
        simdgroup_float8x8 c[NB];
        tl_in8x8 am, bm;
        for (int b = 0; b < NB; ++b) c[b] = simdgroup_float8x8(0.f);
        for (int t = 0; t < 8; ++t) {
          am.thread_elements()[0] = tl_in(xa[t]); am.thread_elements()[1] = tl_in(xa[8 + t]);
          for (int b = 0; b < NB; ++b) {
            bm.thread_elements()[0] = tl_in(qv(w0[u][b], t)); bm.thread_elements()[1] = tl_in(qv(w1[u][b], t));
            simdgroup_multiply_accumulate(c[b], am, bm, c[b]);
          }
        }
        for (int b = 0; b < NB; ++b) {
          y0[b] += fma(float(S[ra[b] * G + g]), c[b].thread_elements()[0], float(B[ra[b] * G + g]) * xs);
          y1[b] += fma(float(S[rb_[b] * G + g]), c[b].thread_elements()[1], float(B[rb_[b] * G + g]) * xs);
        }
      }
    }
    if (tb + sm < NT)
      for (int b = 0; b < NB; ++b) { out(8 * b + sn, tb + sm, y0[b]); out(8 * b + sn + 1, tb + sm, y1[b]); }
  }
}
#endif  // ERYTH_TILE
// mv_tile into mv's accumulators (the lane that owns (r, t) adds its value, the others add nothing)
template <int R, int NT> struct TileAcc {
  thread float (&a)[R][NT]; thread float (&a2)[R][NT];
  inline void operator()(uint r, uint t, float y, float y2) const {
    for (int i = 0; i < R; ++i)
      for (int j = 0; j < NT; ++j)
        if ((uint)i == r && (uint)j == t) { a[i][j] += y; a2[i][j] += y2; }
  }
};
// R rows x NT tokens partial dot products over columns [0,K) of a row-major quantized matrix.
// W/S/B already point at row 0 of the block; wpr = uint32 per row, G = groups per row.
template <int BITS, int NT, int R, typename XL>
inline void mv(device const uint* W, device const bfloat* S, device const bfloat* B, uint wpr, uint G,
               uint K, uint nvalid, thread const XL& xl, thread float (&acc)[R][NT], uint c0, uint cstep) {
  if ((DX & 0x800000) && MVTG) {
    float dummy[R][NT];
    mv_tile<BITS, NT, R, XL, false>(W, S, B, W, S, B, wpr, G, K, nvalid, xl, c0, cstep, NT, TileAcc<R, NT>{acc, dummy});
    return;
  }
  const uint NC = K / 16;
  for (uint c = c0; c < NC; c += cstep) {
    uint w[R][BITS / 2];
    float sc[R], bs[R];
    for (int r = 0; r < R; ++r) {
      uint rr = min((uint)r, nvalid - 1);
      sc[r] = float(S[rr * G + (c >> 2)]); bs[r] = float(B[rr * G + (c >> 2)]);
      ldw<BITS>(W + rr * wpr + c * (BITS / 2), w[r]);
    }
    constexpr bool HV = MVH && NT > 1;
    float wf[HV ? R : 1][16];
    if (HV) for (int r = 0; r < R; ++r) wexp<BITS>(w[r], wf[r]);
    for (int t = 0; t < NT; ++t) {
      float x[16], xs[16];
      xl.load(t, c * 16, x);
      float xsum = prescale16<BITS>(x, xs);
      for (int r = 0; r < R; ++r) acc[r][t] += fma(sc[r], HV ? qdot16f(wf[r], xs) : qdot16<BITS>(w[r], xs), bs[r] * xsum);
    }
  }
}
// gate and up rows of one expert together: x is loaded once for both
template <int BITS, int NT, typename XL, int R = 4>
inline void mv_gu(device const uint* GW, device const bfloat* GS, device const bfloat* GB,
                  device const uint* UW, device const bfloat* US, device const bfloat* UB, uint wpr, uint G, uint K,
                  thread const XL& xl, thread float (&ag)[R][NT], thread float (&au)[R][NT], uint c0, uint cstep,
                  int n = NT) {
  if ((DX & 0x800000) && MVTG) {
    mv_tile<BITS, NT, R, XL, true>(GW, GS, GB, UW, US, UB, wpr, G, K, R, xl, c0, cstep, n, TileAcc<R, NT>{ag, au});
    return;
  }
  const uint NC = K / 16;
  for (uint c = c0; c < NC; c += cstep) {
    uint wg[R][BITS / 2], wu[R][BITS / 2];
    float sg_[R], bg[R], su[R], bu[R];
    for (int r = 0; r < R; ++r) {
      sg_[r] = float(GS[r * G + (c >> 2)]); bg[r] = float(GB[r * G + (c >> 2)]);
      su[r] = float(US[r * G + (c >> 2)]); bu[r] = float(UB[r * G + (c >> 2)]);
      ldw<BITS>(GW + r * wpr + c * (BITS / 2), wg[r]);
      ldw<BITS>(UW + r * wpr + c * (BITS / 2), wu[r]);
    }
    constexpr bool HV = MVH && NT > 1;
    float wfg[HV ? R : 1][16], wfu[HV ? R : 1][16];
    if (HV && n > 1) for (int r = 0; r < R; ++r) { wexp<BITS>(wg[r], wfg[r]); wexp<BITS>(wu[r], wfu[r]); }
    const bool h = HV && n > 1;
    for (int t = 0; t < NT; ++t) {
      if (t < n) {
        float x[16], xs[16];
        xl.load(t, c * 16, x);
        float xsum = prescale16<BITS>(x, xs);
        for (int r = 0; r < R; ++r) {
          ag[r][t] += fma(sg_[r], h ? qdot16f(wfg[r], xs) : qdot16<BITS>(wg[r], xs), bg[r] * xsum);
          au[r][t] += fma(su[r], h ? qdot16f(wfu[r], xs) : qdot16<BITS>(wu[r], xs), bu[r] * xsum);
        }
      }
    }
  }
}

// Decode kernel variants (bit mask, set by the host from QW_DX; default all on). Each keeps the per-token arithmetic
// of the original (outputs are bit-identical); QW_DX=0 gives the original kernels for A/B runs.
//   1: hc_pre reads its sum-of-squares partials unrolled (all loads in flight at once)
//   256: shared expert gate/up as extra threadgroups of the router dispatch (overlaps the routing tail)
//   512: idx_topk keeps keys in registers, skips the bits all keys share, parallel bin choice (same selection)
//   4096: gnorm folded into delta_step (delta_stepg): the last threadgroup of each head runs it
//   0x20000: one-token routing by rank in one simdgroup (route1) instead of route_tg's 8 sequential simd_max rounds
//   0x100000: hc_pre also writes the projection's SiLUs and injection gates (hcx), once per token, for hc_post,
//             out_inject and moe_down
//   0x200000: attn_decode (bf16 KV) stages each block of 8 K and V rows in threadgroup memory, loaded once for the 8
//             q-head simdgroups that share the KV head instead of once per simdgroup (2K: 33 -> 19 us per call)
//   0x800000 (default off; changes outputs): mv and mv_gu run as 8-token simdgroup-matrix tiles (mv_tile), see there
//   0x400000: moe_gate_up with NT > 1 computes each expert only for the tokens routed to it (compacted rows; the
//             other tokens' results were never stored), so a verify pass does not pay NT x the FMAs for every expert
// Tried on an M4 Max and dropped (no gain within +-0.3%): one router row per simdgroup with uint4 bf16 loads,
// routing as its own one-threadgroup dispatch (9-10 us per call, slower), moe_down by slots for one token, 1 or 2 rows
// per hc_pre threadgroup (1 is slower), 1 or 2 rows per out_inject simdgroup, 1 or 2 shared-expert rows per router
// simdgroup, 2 or 8 simdgroups per hc_post threadgroup, MDSG 9, GUSG 8, a new encoder at every stage change (-13%).
// Tried on an M4 Pro and dropped (slower or no gain): all loads of a matvec issued before computing (mv, mv_gu, dense
// router: more registers, fewer resident simdgroups), loads hoisted above the reductions in hc_pre/hc_post/out_inject/
// moe_down, 4 keys per step in attn_decode, attn_combine folded into attn_decode (one threadgroup combining 8 heads
// is slower than the separate kernel), a concurrent encoder with a barrier after every dispatch, hc_pre and hc_post as
// one dispatch whose hc_post threadgroups load their weights and spin on a counter (81 fewer dispatches, 2.5% slower).
// (the default DX is set above mv, which reads it)

template <int R, int NT> inline void zero(thread float (&a)[R][NT]) {
  for (int r = 0; r < R; ++r) for (int t = 0; t < NT; ++t) a[r][t] = 0.f;
}
template <int R, int NT> inline void ssum(thread float (&a)[R][NT]) {
  for (int r = 0; r < R; ++r) for (int t = 0; t < NT; ++t) a[r][t] = simd_sum(a[r][t]);
}

// ---------------------------------------------------------------- embedding (tile to 4 streams)
#define EMBED_ARGS device const uint* W [[buffer(0)]], device const bfloat* S [[buffer(1)]], \
  device const bfloat* B [[buffer(2)]], device const int* tok_in [[buffer(3)]], \
  device const int* chain_tok [[buffer(4)]], device int* hist [[buffer(5)]], device bfloat* H [[buffer(6)]], \
  constant StepP& P [[buffer(7)]], device float* ssq [[buffer(8)]], uint gid [[thread_position_in_grid]], \
  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
template <int BITS, int NT> kernel void embed(EMBED_ARGS) {
  uint t = gid / HID, d = gid % HID;
  threadgroup float part[8];
  if (t >= (uint)NT) return;
  int tok = P.chain ? chain_tok[t] : tok_in[t];
  if (d == 0) hist[P.pos0 + t] = tok;
  const uint wpr = HID * BITS / 32, G = HID / 64, per = 32 / BITS;
  uint word = W[(ulong)tok * wpr + d / per];
  uint q = (word >> ((d % per) * BITS)) & ((1u << BITS) - 1u);
  float v = fma(float(S[(ulong)tok * G + d / 64]), float(q), float(B[(ulong)tok * G + d / 64]));
  bfloat bv = bfloat(v);
  for (int s = 0; s < NHC; ++s) H[t * HCD + s * HID + d] = bv;
  // 256-thread groups never straddle tokens: partial sums of squares for the next hc_pre (8 per token)
  float sq2 = simd_sum(float(bv) * float(bv));
  if (lane == 0) part[sg] = sq2;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane == 0) {
    float a = 0.f;
    for (int i = 0; i < 8; ++i) a += part[i];
    for (int s = 0; s < NHC; ++s) ssq[(t * NHC + s) * SSQS + d / 256] = a;
  }
}

// ---------------------------------------------------------------- hyper-connection, part 1
// normed = grouped RMS norm of H (per 2048 stream); proj = W_down(normed) (256 rows) and the 4 injection
// rows. One TG = 4 simdgroups (one per stream / K-quarter) x 4 rows.
#define HCPRE_ARGS device const bfloat* H [[buffer(0)]], device const float* mult [[buffer(1)]], \
  device const uint* DW [[buffer(2)]], device const bfloat* DS [[buffer(3)]], device const bfloat* DB [[buffer(4)]], \
  device const uint* JW [[buffer(5)]], device const bfloat* JS [[buffer(6)]], device const bfloat* JB [[buffer(7)]], \
  device float* proj [[buffer(8)]], device float* rinv_out [[buffer(9)]], constant uint& nrows [[buffer(10)]], \
  device const float* ssq [[buffer(11)]], constant uint& npart [[buffer(12)]], device float* hcx [[buffer(13)]], \
  uint2 tg2 [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
  uint lane [[thread_index_in_simdgroup]]
struct XHC {
  device const bfloat* h; device const float* m; float r[8];
  inline void load(uint t, uint k, thread float* o) const {
    device const bfloat* p = h + t * HCD + k;
    for (int i = 0; i < 16; ++i) o[i] = rb(float(p[i]) * r[t] * m[k + i]);
  }
};
#ifndef HSPLIT
#define HSPLIT 4   // simdgroups per stream in hc_pre (each takes 1/HSPLIT of the stream's 2048 columns)
#endif
// Row split (grid y > 1, engine.mm rsplit): threadgroup row y takes token rows y*NT.., so an NT-row pass runs as
// nt/NT parallel groups of the NT-row kernel; every row's arithmetic is the same, only addresses move.
#if ERYTH_TILE
// TILE mode loader: x = rb(h * rinv[t] * mult) for 16 consecutive columns of one stream (as XHC, any NT)
template <int NT> struct XHCN {
  device const bfloat* h; device const float* m; float r[NT];
  inline void load(uint t, uint k, thread float* o) const {
    device const bfloat* p = h + t * HCD + k;
    float rt = 0.f;
    for (int j = 0; j < NT; ++j) if ((uint)j == t) rt = r[j];
    for (int i = 0; i < 16; ++i) o[i] = rb(float(p[i]) * rt * m[k + i]);
  }
};
// TILE mode hc_pre: one threadgroup = 8 rows; its 4 HSPLIT simdgroups (stream s, column part) each run mv_tilen
// over their 2048 / HSPLIT columns, and the partial sums are added in simdgroup order (fixed: same for every NT).
template <int BITS, int NT>
inline void hc_pre_tile(device const bfloat* H, device const float* mult, device const uint* DW, device const bfloat* DS,
                        device const bfloat* DB, device const uint* JW, device const bfloat* JS, device const bfloat* JB,
                        device float* proj, device float* rinv_out, uint nrows, device const float* ssq, uint npart,
                        device float* hcx, uint2 tg2, uint sg, uint lane, threadgroup float* red) {
  const uint tg = tg2.x;
  const uint s = sg / HSPLIT, part = sg % HSPLIT;
  const uint row0 = tg * 8;
  XHCN<NT> xl;
  for (int t = 0; t < NT; ++t) {
    float a = 0.f;
    if (npart && npart <= SSQS) {
      float pv[SSQS / 32];
      for (uint j = 0; j < SSQS / 32; ++j) pv[j] = lane + 32 * j < npart ? ssq[(t * NHC + s) * SSQS + lane + 32 * j] : 0.f;
      for (uint j = 0; j < SSQS / 32; ++j) if (lane + 32 * j < npart) a += pv[j];
    } else if (npart) for (uint k = lane; k < npart; k += 32) a += ssq[(t * NHC + s) * SSQS + k];
    else for (uint k = lane; k < HID; k += 32) { float v = float(H[t * HCD + s * HID + k]); a += v * v; }
    xl.r[t] = rsqrt(simd_sum(a) / float(HID) + EPS);
  }
  if (tg == 0 && part == 0 && lane == 0) for (int t = 0; t < NT; ++t) rinv_out[t * NHC + s] = xl.r[t];
  const uint nvalid = min(8u, nrows - row0);
  constexpr uint KP = HID / HSPLIT;
  const uint wpr = HCD * BITS / 32, G = HCD / 64;
  device const uint* W; device const bfloat* Sx; device const bfloat* Bx; uint rl;
  if (row0 < LR) { W = DW; Sx = DS; Bx = DB; rl = row0; } else { W = JW; Sx = JS; Bx = JB; rl = row0 - LR; }
  const uint c0 = s * HID + part * KP;
  W += rl * wpr + c0 * BITS / 32; Sx += rl * G + c0 / 64; Bx += rl * G + c0 / 64;
  xl.h = H + c0; xl.m = mult + c0;
  // red[sg][r][t] at (sg * 8 + r) * NT + t
  mv_tilen<BITS, NT, 1>(W, Sx, Bx, wpr, G, KP, nvalid, xl, lane, NT,
                        [&](uint r, uint t, float y) { red[(sg * 8 + r) * NT + t] = y; });
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = sg * 32 + lane; i < nvalid * NT; i += 4 * HSPLIT * 32) {
    const uint r = i / NT, t = i % NT;
    float v = 0.f;
    for (int j = 0; j < 4 * HSPLIT; ++j) v += red[(j * 8 + r) * NT + t];
    proj[t * PROJW + row0 + r] = rb(v);
#if DX & 0x100000
    const uint k = row0 + r;
    const float x = rb(rb(v) * 0.25f);
    hcx[t * PROJW + k] = k < LR ? silu_b(x) : 2.f * rb(sigm(x));
#endif
  }
}
#endif  // ERYTH_TILE
template <int BITS, int NT> kernel void hc_pre(HCPRE_ARGS) {
  const uint tg = tg2.x;
  if (tg2.y) {
    const uint t0 = tg2.y * NT;
    H += t0 * HCD; ssq += t0 * NHC * SSQS; rinv_out += t0 * NHC; proj += t0 * PROJW; hcx += t0 * PROJW;
  }
#if ERYTH_TILE && (DX & 0x1000000)
  {
    threadgroup float red[4 * HSPLIT * 8 * NT];
    hc_pre_tile<BITS, NT>(H, mult, DW, DS, DB, JW, JS, JB, proj, rinv_out, nrows, ssq, npart, hcx, tg2, sg, lane, red);
    return;
  }
#endif
  const uint s = sg / HSPLIT, part = sg % HSPLIT;
  const uint row0 = tg * 4;
  const bool active = row0 < nrows;
  // issue every weight load of this simdgroup first, so their latency overlaps the norm reduction
  constexpr int NCH = HID / 16 / 32 / HSPLIT;
  uint w[NCH][4][BITS / 2];
  float sc[NCH][4], bs[NCH][4];
  const uint nvalid = active ? min(4u, nrows - row0) : 1;
  const uint wpr = HCD * BITS / 32, G = HCD / 64;
  if (active) {
    device const uint* W; device const bfloat* Sx; device const bfloat* Bx; uint rl;
    if (row0 < LR) { W = DW; Sx = DS; Bx = DB; rl = row0; } else { W = JW; Sx = JS; Bx = JB; rl = row0 - LR; }
    W += rl * wpr + s * (HID * BITS / 32); Sx += rl * G + s * (HID / 64); Bx += rl * G + s * (HID / 64);
    for (int ci = 0; ci < NCH; ++ci) {
      uint c = (part * NCH + ci) * 32 + lane;
      for (int r = 0; r < 4; ++r) {
        uint rr = min((uint)r, nvalid - 1);
        ldw<BITS>(W + rr * wpr + c * (BITS / 2), w[ci][r]);
        sc[ci][r] = float(Sx[rr * G + (c >> 2)]); bs[ci][r] = float(Bx[rr * G + (c >> 2)]);
      }
    }
  }
  float rr_[NT];
  for (int t = 0; t < NT; ++t) {
    float a = 0.f;
#if DX & 1
    if (npart && npart <= SSQS) {
      // same terms in the same order as the loop below, but all 16 loads in flight at once
      float pv[SSQS / 32];
      for (uint j = 0; j < SSQS / 32; ++j) pv[j] = lane + 32 * j < npart ? ssq[(t * NHC + s) * SSQS + lane + 32 * j] : 0.f;
      for (uint j = 0; j < SSQS / 32; ++j) if (lane + 32 * j < npart) a += pv[j];
    } else
#endif
    if (npart) for (uint k = lane; k < npart; k += 32) a += ssq[(t * NHC + s) * SSQS + k];
    else for (uint k = lane; k < HID; k += 32) { float v = float(H[t * HCD + s * HID + k]); a += v * v; }
    rr_[t] = rsqrt(simd_sum(a) / float(HID) + EPS);
  }
  if (tg == 0 && part == 0 && lane == 0) for (int t = 0; t < NT; ++t) rinv_out[t * NHC + s] = rr_[t];
  if (!active) return;
  float acc[4][NT];
  zero(acc);
  device const bfloat* hs = H + s * HID;
  device const float* ms = mult + s * HID;
  for (int ci = 0; ci < NCH; ++ci) {
    uint k0 = ((part * NCH + ci) * 32 + lane) * 16;
    constexpr bool HV = MVH && NT > 1;
    float wf[HV ? 4 : 1][16];
    if (HV) for (int r = 0; r < 4; ++r) wexp<BITS>(w[ci][r], wf[r]);
    for (int t = 0; t < NT; ++t) {
      float x[16], xs[16];
      for (int i = 0; i < 16; ++i) x[i] = rb(float(hs[t * HCD + k0 + i]) * rr_[t] * ms[k0 + i]);
      float xsum = prescale16<BITS>(x, xs);
      for (int r = 0; r < 4; ++r) acc[r][t] += fma(sc[ci][r], HV ? qdot16f(wf[r], xs) : qdot16<BITS>(w[ci][r], xs), bs[ci][r] * xsum);
    }
  }
  ssum(acc);
  threadgroup float red[4 * HSPLIT][4][8];
  if (lane == 0) for (int r = 0; r < 4; ++r) for (int t = 0; t < NT; ++t) red[sg][r][t] = acc[r][t];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane < nvalid * NT) {
    uint r = lane / NT, t = lane % NT;
    float v = 0.f;
    for (int j = 0; j < 4 * HSPLIT; ++j) v += red[j][r][t];
    proj[t * PROJW + row0 + r] = rb(v);
#if DX & 0x100000
    // the projection's nonlinearities once per token instead of in every consumer threadgroup (hc_post's 256 SiLUs,
    // the injection's 4 gates), each computed exactly as its consumer did
    const uint k = row0 + r;
    const float x = rb(rb(v) * 0.25f);
    hcx[t * PROJW + k] = k < LR ? silu_b(x) : 2.f * rb(sigm(x));
#endif
  }
}

// ---------------------------------------------------------------- hyper-connection, part 2
// mix = silu(proj/4); up = W_up(mix) (8192 rows, K=256); mixed[d] = mean_s sigmoid(up[s,d]) * normed[s,d]
#define NSGP 4
#define HCPOST_ARGS device const float* proj [[buffer(0)]], device const bfloat* H [[buffer(1)]], \
  device const float* rinv [[buffer(2)]], device const float* mult [[buffer(3)]], \
  device const uint* UW [[buffer(4)]], device const bfloat* US [[buffer(5)]], device const bfloat* UB [[buffer(6)]], \
  device bfloat* mixed [[buffer(7)]], uint2 tg2 [[threadgroup_position_in_grid]], \
  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
  uint tid [[thread_index_in_threadgroup]]
// DX & 0x100000: proj is hc_pre's hcx (the SiLUs already applied), read directly without threadgroup staging
#if ERYTH_TILE
// float activations at p[t * stride + k] (TILE mode loader)
struct XF {
  device const float* p; uint stride;
  inline void load(uint t, uint k, thread float* o) const {
    device const float* q = p + t * stride + k;
    for (int i = 0; i < 16; ++i) o[i] = q[i];
  }
};
// TILE mode hc_post (needs DX & 0x100000: the SiLUs come from hc_pre's hcx): one threadgroup = 8 outputs d; simdgroup
// s runs the 8 rows s HID + d of W_up as one mv_tilen block, then each (d, token) mixes its 4 streams as hc_post does.
template <int BITS, int NT>
inline void hc_post_tile(device const float* proj, device const bfloat* H, device const float* rinv, device const float* mult,
                         device const uint* UW, device const bfloat* US, device const bfloat* UB, device bfloat* mixed,
                         uint tg, uint sg, uint lane, uint tid, threadgroup float* red) {
  const uint d0 = tg * 8, wpr = LR * BITS / 32, G = LR / 64, row = sg * HID + d0;
  XF xl{proj, PROJW};
  mv_tilen<BITS, NT, 1>(UW + row * wpr, US + row * G, UB + row * G, wpr, G, LR, 8, xl, lane, NT,
                        [&](uint r, uint t, float y) { red[(sg * 8 + r) * NT + t] = y; });
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < 8u * NT; i += NSGP * 32) {
    const uint r = i / NT, t = i % NT, d = d0 + r;
    float sum = 0.f;
    for (int s = 0; s < NHC; ++s) {
      float u = rb(red[(s * 8 + r) * NT + t]);
      float n = rb(float(H[t * HCD + s * HID + d]) * rinv[t * 4 + s] * mult[s * HID + d]);
      sum += rb(rb(sigm(u)) * n);
    }
    mixed[t * HID + d] = bfloat(sum * 0.25f);
  }
}
#endif  // ERYTH_TILE
template <int BITS, int NT> kernel void hc_post(HCPOST_ARGS) {  // row split as hc_pre
  const uint tg = tg2.x;
  if (tg2.y) {
    const uint t0 = tg2.y * NT;
    proj += t0 * PROJW; H += t0 * HCD; rinv += t0 * NHC; mixed += t0 * HID;
  }
#if ERYTH_TILE && (DX & 0x1000000) && (DX & 0x100000)
  {
    static_assert(NSGP == NHC, "TILE hc_post: one simdgroup per stream");
    threadgroup float red[NHC * 8 * NT];
    hc_post_tile<BITS, NT>(proj, H, rinv, mult, UW, US, UB, mixed, tg, sg, lane, tid, red);
    return;
  }
#endif
#if !(DX & 0x100000)
  threadgroup float mix[NT * LR];
  for (uint i = tid; i < NT * LR; i += NSGP * 32) {
    uint t = i / LR, k = i % LR;
    float x = rb(proj[t * PROJW + k] * 0.25f);
    mix[i] = silu_b(x);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
  const uint hf = lane >> 4, l16 = lane & 15;
  const uint d = (tg * NSGP + sg) * 2 + hf;
  const uint wpr = LR * BITS / 32, G = LR / 64;
  float acc[NHC][NT];
  uint wq[NHC][BITS / 2];
  float ws[NHC], wb[NHC];
  for (int s = 0; s < NHC; ++s) {
    uint row = s * HID + d;
    ldw<BITS>(UW + row * wpr + l16 * (BITS / 2), wq[s]);
    ws[s] = float(US[row * G + (l16 >> 2)]); wb[s] = float(UB[row * G + (l16 >> 2)]);
  }
  constexpr bool HV = MVH && NT > 1;
  float wf[HV ? NHC : 1][16];
  if (HV) for (int s = 0; s < NHC; ++s) wexp<BITS>(wq[s], wf[s]);
  for (int t = 0; t < NT; ++t) {
    float x[16], xs[16];
#if DX & 0x100000
    for (int i = 0; i < 16; ++i) x[i] = proj[t * PROJW + l16 * 16 + i];
#else
    for (int i = 0; i < 16; ++i) x[i] = mix[t * LR + l16 * 16 + i];
#endif
    float xsum = prescale16<BITS>(x, xs);
    for (int s = 0; s < NHC; ++s) acc[s][t] = fma(ws[s], HV ? qdot16f(wf[s], xs) : qdot16<BITS>(wq[s], xs), wb[s] * xsum);
  }
  for (int s = 0; s < NHC; ++s)
    for (int t = 0; t < NT; ++t) {
      float a = acc[s][t];
      a += simd_shuffle_xor(a, 8); a += simd_shuffle_xor(a, 4);
      a += simd_shuffle_xor(a, 2); a += simd_shuffle_xor(a, 1);
      acc[s][t] = a;
    }
  if (l16 == 0) {
    for (int t = 0; t < NT; ++t) {
      float sum = 0.f;
      for (int s = 0; s < NHC; ++s) {
        float u = rb(acc[s][t]);
        float n = rb(float(H[t * HCD + s * HID + d]) * rinv[t * NHC + s] * mult[s * HID + d]);
        sum += rb(rb(sigm(u)) * n);
      }
      mixed[t * HID + d] = bfloat(sum * (1.0f / NHC));
    }
  }
}

// ---------------------------------------------------------------- generic multi-matrix matvec (bf16 out)
struct MM4P { uint rows[4]; uint K; };
#define MM4_ARGS device const bfloat* X [[buffer(0)]], constant MM4P& P [[buffer(1)]], \
  device const uint* W0 [[buffer(2)]], device const bfloat* S0 [[buffer(3)]], device const bfloat* B0 [[buffer(4)]], device bfloat* O0 [[buffer(5)]], \
  device const uint* W1 [[buffer(6)]], device const bfloat* S1 [[buffer(7)]], device const bfloat* B1 [[buffer(8)]], device bfloat* O1 [[buffer(9)]], \
  device const uint* W2 [[buffer(10)]], device const bfloat* S2 [[buffer(11)]], device const bfloat* B2 [[buffer(12)]], device bfloat* O2 [[buffer(13)]], \
  device const uint* W3 [[buffer(14)]], device const bfloat* S3 [[buffer(15)]], device const bfloat* B3 [[buffer(16)]], device bfloat* O3 [[buffer(17)]], \
  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
template <int BITS, int NT> kernel void mm4(MM4_ARGS) {
  if (DX & 0x800000) {
    // tile: 8 rows per MVTK simdgroups, which split the columns (group g to simdgroup g % MVTK) and add their partial
    // sums in simdgroup order through threadgroup memory (fixed order: the same for every NT). The host checks that
    // no matrix has rows % 8 != 0.
    constexpr uint KP = MVTK < NSG ? MVTK : NSG, RB = NSG / KP;
    threadgroup float red[NSG][64];
    const uint rb = sg / KP, kp = sg % KP;
    uint row = (tg * RB + rb) * 8;
    device const uint* W = W0; device const bfloat* S = S0; device const bfloat* B = B0; device bfloat* O = O0;
    uint N = 0;
    if (row < P.rows[0]) { N = P.rows[0]; }
    else if ((row -= P.rows[0]) < P.rows[1]) { W = W1; S = S1; B = B1; O = O1; N = P.rows[1]; }
    else if ((row -= P.rows[1]) < P.rows[2]) { W = W2; S = S2; B = B2; O = O2; N = P.rows[2]; }
    else if ((row -= P.rows[2]) < P.rows[3]) { W = W3; S = S3; B = B3; O = O3; N = P.rows[3]; }
    const uint K = P.K, wpr = K * BITS / 32, G = K / 64;
    if (N) {
      XPlain xl{X, K};
      mv_tile<BITS, NT, 8, XPlain, false>(W + row * wpr, S + row * G, B + row * G, W, S, B, wpr, G, K, 8, xl,
                                          kp * 32 + lane, KP * 32, NT,
                                          [&](uint r, uint t, float y, float) { red[sg][r * 8 + t] = y; });
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (N && kp == 0)
      for (uint i = lane; i < 64; i += 32) {
        const uint r = i / 8, t = i % 8;
        if (t >= (uint)NT) continue;
        float v = red[sg][i];
        for (uint j = 1; j < KP; ++j) v += red[sg + j][i];
        O[t * N + row + r] = bfloat(v);
      }
    return;
  }
  constexpr uint RS = 4;  // rows per simdgroup
  uint row = (tg * NSG + sg) * RS;
  device const uint* W; device const bfloat* S; device const bfloat* B; device bfloat* O; uint N;
  if (row < P.rows[0]) { W = W0; S = S0; B = B0; O = O0; N = P.rows[0]; }
  else if ((row -= P.rows[0]) < P.rows[1]) { W = W1; S = S1; B = B1; O = O1; N = P.rows[1]; }
  else if ((row -= P.rows[1]) < P.rows[2]) { W = W2; S = S2; B = B2; O = O2; N = P.rows[2]; }
  else if ((row -= P.rows[2]) < P.rows[3]) { W = W3; S = S3; B = B3; O = O3; N = P.rows[3]; }
  else return;
  const uint K = P.K, wpr = K * BITS / 32, G = K / 64, nvalid = min(RS, N - row);
  XPlain xl{X, K};
  float acc[4][NT];
  zero(acc);
  mv<BITS, NT, 4>(W + row * wpr, S + row * G, B + row * G, wpr, G, K, nvalid, xl, acc, lane, 32);
  ssum(acc);
  if (lane == 0)
    for (uint r = 0; r < nvalid; ++r) for (int t = 0; t < NT; ++t) O[t * N + row + r] = bfloat(acc[r][t]);
}

// ---------------------------------------------------------------- gated delta net: input projections + conv
// rows: qkv 8192 | z 4096 | b 32 | a 32. qkv rows also run the causal depthwise conv (kernel 4) + silu.
#define DIN_ARGS device const bfloat* X [[buffer(0)]], \
  device const uint* QW [[buffer(1)]], device const bfloat* QS [[buffer(2)]], device const bfloat* QB [[buffer(3)]], \
  device const uint* ZW [[buffer(4)]], device const bfloat* ZS [[buffer(5)]], device const bfloat* ZB [[buffer(6)]], \
  device const uint* BW [[buffer(7)]], device const bfloat* BS [[buffer(8)]], device const bfloat* BB [[buffer(9)]], \
  device const uint* AW [[buffer(10)]], device const bfloat* AS [[buffer(11)]], device const bfloat* AB [[buffer(12)]], \
  device const float* convw [[buffer(13)]], device const bfloat* cstate [[buffer(14)]], \
  device bfloat* conv_out [[buffer(15)]], device bfloat* xpend [[buffer(16)]], device bfloat* zout [[buffer(17)]], \
  device bfloat* baout [[buffer(18)]], constant StepP& P [[buffer(19)]], \
  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
// DX & 0x1000000 (TILE mode): the dense decode kernels run 8-row simdgroup-matrix tiles (mv_tile) for every NT,
// 1 included, so plain decode and verify passes still compute each token row identically (row-invariant MMA), and
// a verify pass of NT <= 8 rows reads each weight once and costs about one tile's MMAs instead of NT scalar dots.
// Its numerics differ from the scalar path (summation order), so its tokens are its own plain greedy's, not the
// scalar path's. 8 TLB rows per simdgroup (mv_tilen). Off by default: a tile costs about what the scalar kernel costs at
// 3-4 token rows (M5 Max and M4 Pro), so with today's drafters (2-2.7 tokens per round) it loses end to end
// (docs/design.md, fast exact mode).
template <int BITS, int NT> kernel void delta_in(DIN_ARGS) {
#if ERYTH_TILE
  constexpr uint RS = (DX & 0x1000000) ? 8 * TLB : 4;
#else
  constexpr uint RS = 4;
#endif
  uint row = (tg * NSG + sg) * RS;
  int kind;
  device const uint* W; device const bfloat* S; device const bfloat* B;
  if (row < CONVD) { kind = 0; W = QW; S = QS; B = QB; }
  else if ((row -= CONVD) < VALD) { kind = 1; W = ZW; S = ZS; B = ZB; }
  else if ((row -= VALD) < NVH) { kind = 2; W = BW; S = BS; B = BB; }
  else if ((row -= NVH) < NVH) { kind = 3; W = AW; S = AS; B = AB; }
  else return;
  const uint wpr = HID * BITS / 32, G = HID / 64;
  XPlain xl{X, HID};
  float v[NT];
  uint r;
#if ERYTH_TILE
  if (DX & 0x1000000) {
    threadgroup float tv[NSG][8 * TLB][NT];
    mv_tilen<BITS, NT, TLB>(W + row * wpr, S + row * G, B + row * G, wpr, G, HID, 8 * TLB, xl, lane, NT,
                            [&](uint rr, uint t, float y) { tv[sg][rr][t] = rb(y); });
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane >= 8 * TLB) return;
    r = lane;
    for (int t = 0; t < NT; ++t) v[t] = tv[sg][r][t];
  } else
#endif
  {
    float acc[4][NT];
    zero(acc);
    mv<BITS, NT, 4>(W + row * wpr, S + row * G, B + row * G, wpr, G, HID, 4, xl, acc, lane, 32);
    ssum(acc);
    if (lane >= 4) return;
    r = lane;
    for (int t = 0; t < NT; ++t) v[t] = rb(acc[r][t]);
  }
  const uint c = row + r;
  if (kind == 0) {
    float seq[CONVK - 1 + NT];
    for (int i = 0; i < CONVK - 1; ++i) seq[i] = float(cstate[i * CONVD + c]);
    for (int t = 0; t < NT; ++t) { seq[CONVK - 1 + t] = v[t]; xpend[t * CONVD + c] = bfloat(v[t]); }
    float w0 = convw[c * CONVK + 0], w1 = convw[c * CONVK + 1], w2 = convw[c * CONVK + 2], w3 = convw[c * CONVK + 3];
    for (int t = 0; t < NT; ++t) {
      float o = seq[t] * w0 + seq[t + 1] * w1 + seq[t + 2] * w2 + seq[t + 3] * w3;
      conv_out[t * CONVD + c] = bfloat(silu_b(rb(o)));
    }
  } else if (kind == 1) {
    for (int t = 0; t < NT; ++t) zout[t * VALD + c] = bfloat(v[t]);
  } else {
    for (int t = 0; t < NT; ++t) baout[t * (2 * NVH) + (kind == 2 ? 0 : NVH) + c] = bfloat(v[t]);
  }
}

// ---------------------------------------------------------------- gated delta step
// TG = 256 threads = 32 value rows x 8 lanes (16 key dims each); 4 TGs per value head.
#define DSTEP_ARGS device const bfloat* conv_out [[buffer(0)]], device const bfloat* ba [[buffer(1)]], \
  device const float* Aexp [[buffer(2)]], device const float* dtb [[buffer(3)]], device float* state [[buffer(4)]], \
  device bfloat* y [[buffer(5)]], constant StepP& P [[buffer(6)]], \
  uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
inline float red8(float a) {
  a += simd_shuffle_xor(a, 1); a += simd_shuffle_xor(a, 2); a += simd_shuffle_xor(a, 4);
  return a;
}
template <int NT> inline void delta_step_b(device const bfloat* conv_out, device const bfloat* ba, device const float* Aexp,
                                          device const float* dtb, device float* state, device bfloat* y, constant StepP& P,
                                          uint tg, uint tid) {
  const uint h = tg / 4, r = tid / 8, sub = tid % 8;
  const uint dv = (tg % 4) * 32 + r, hk = h / (NVH / NKH);
  const ulong SL = (ulong)NVH * DV * DK;
  device float* st_in = state + (ulong)P.cur * SL + ((ulong)h * DV + dv) * DK + sub * 16;
  float s[16];
  for (int j = 0; j < 16; ++j) s[j] = st_in[j];
  const float qscale = rb(0.08838834764831845f);
  const int ntt = NT > 0 ? NT : P.nt;
  for (int t = 0; t < ntt; ++t) {
    device const bfloat* cq = conv_out + t * CONVD + hk * DK + sub * 16;
    device const bfloat* ck = conv_out + t * CONVD + KEYD + hk * DK + sub * 16;
    float q[16], k[16], sq = 0.f, sk = 0.f;
    for (int j = 0; j < 16; ++j) {
      q[j] = float(cq[j]); k[j] = float(ck[j]);
      sq += rb(q[j] * q[j]); sk += rb(k[j] * k[j]);
    }
    sq = rb(red8(sq)); sk = rb(red8(sk));
    float iq = rb(rsqrt(rb(sq + 1e-6f))), ik = rb(rsqrt(rb(sk + 1e-6f)));
    for (int j = 0; j < 16; ++j) { q[j] = rb(rb(q[j] * iq) * qscale); k[j] = rb(k[j] * ik); }
    float v = float(conv_out[t * CONVD + 2 * KEYD + h * DV + dv]);
    float bv = float(ba[t * (2 * NVH) + h]), av = float(ba[t * (2 * NVH) + NVH + h]);
    float xa = rb(av + dtb[h]);
    float sp = rb(max(xa, 0.f) + log(1.0f + exp(-fabs(xa))));
    float g = exp(-Aexp[h] * sp);
    float beta = rb(sigm(bv));
    float kv = 0.f;
    for (int j = 0; j < 16; ++j) { s[j] *= g; kv += s[j] * k[j]; }
    kv = red8(kv);
    float delta = (v - kv) * beta, o = 0.f;
    for (int j = 0; j < 16; ++j) { s[j] += k[j] * delta; o += s[j] * q[j]; }
    o = red8(o);
    if (sub == 0) y[t * VALD + h * DV + dv] = bfloat(o);
    if (P.smode == 0 || t == ntt - 1) {
      int slot = P.smode == 0 ? (P.cur + 1 + t) % P.nslot : (P.cur + 1) % P.nslot;
      device float* st_out = state + (ulong)slot * SL + ((ulong)h * DV + dv) * DK + sub * 16;
      for (int j = 0; j < 16; ++j) st_out[j] = s[j];
    }
  }
}
template <int NT> kernel void delta_step(DSTEP_ARGS) { delta_step_b<NT>(conv_out, ba, Aexp, dtb, state, y, P, tg, tid); }
// DX & 4096 (decode): delta_step, then the last of the head's 4 threadgroups runs the gated RMS norm of the head
// (gnorm's arithmetic, one simdgroup per token), so gnorm is not a separate dispatch
template <int NT> kernel void delta_stepg(DSTEP_ARGS, device const bfloat* Z [[buffer(7)]], device const float* NW [[buffer(8)]],
                                          device bfloat* X [[buffer(9)]], device atomic_uint* cnt [[buffer(10)]]) {
  delta_step_b<NT>(conv_out, ba, Aexp, dtb, state, y, P, tg, tid);
  const uint h = tg / 4;
  threadgroup uint lastf;
  // the barrier first: the fence of the thread that counts must come after the writes of the whole threadgroup
  threadgroup_barrier(mem_flags::mem_device);
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  if (tid == 0) lastf = atomic_fetch_add_explicit(&cnt[h], 1u, memory_order_relaxed) == 3;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!lastf) return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  const uint sg = tid / 32, lane = tid % 32;
  const int ntt = NT > 0 ? NT : P.nt;
  for (int t = sg; t < ntt; t += 8) {
    const uint base = (uint)t * VALD + h * DV + lane * 4;
    float v[4], a = 0.f;
    for (int j = 0; j < 4; ++j) { v[j] = float(y[base + j]); a += v[j] * v[j]; }
    float r = rsqrt(simd_sum(a) / float(DV) + EPS);
    for (int j = 0; j < 4; ++j)
      X[base + j] = bfloat(rb(rb(v[j] * r * NW[lane * 4 + j]) * sigm(float(Z[base + j]))));
  }
  if (tid == 0) atomic_store_explicit(&cnt[h], 0u, memory_order_relaxed);
}

// ---------------------------------------------------------------- gated RMS norm of the delta output
// one simdgroup per (token, value head): x = rb(rb(y * rsqrt(mean(y^2)+eps) * w) * sigmoid(z))
#define GNORM_ARGS device const bfloat* Y [[buffer(0)]], device const bfloat* Z [[buffer(1)]], \
  device const float* NW [[buffer(2)]], device bfloat* X [[buffer(3)]], \
  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
template <int NT> kernel void gnorm(GNORM_ARGS) {
  const uint i = tg * 8 + sg;
  if (i >= (uint)NT * NVH) return;
  const uint base = (i / NVH) * VALD + (i % NVH) * DV + lane * 4;
  float v[4], a = 0.f;
  for (int j = 0; j < 4; ++j) { v[j] = float(Y[base + j]); a += v[j] * v[j]; }
  float r = rsqrt(simd_sum(a) / float(DV) + EPS);
  for (int j = 0; j < 4; ++j)
    X[base + j] = bfloat(rb(rb(v[j] * r * NW[lane * 4 + j]) * sigm(float(Z[base + j]))));
}

// ---------------------------------------------------------------- output projection + HC injection
// XM 0: plain bf16 input (attention). XM 1: gated RMS norm of the delta output: rb(rb(norm(y)*w) * sigmoid(z)).
#define OUT_ARGS device const bfloat* X [[buffer(0)]], device const bfloat* Z [[buffer(1)]], \
  device const float* NW [[buffer(2)]], device const uint* W [[buffer(3)]], device const bfloat* S [[buffer(4)]], \
  device const bfloat* B [[buffer(5)]], device bfloat* H [[buffer(6)]], device const float* proj [[buffer(7)]], \
  device float* ssq [[buffer(8)]], uint2 tg2 [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
  uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]
struct XGN {
  device const bfloat* y; device const bfloat* z; device const float* w; threadgroup const float* ri;
  inline void load(uint t, uint k, thread float* o) const {
    device const bfloat* py = y + t * VALD + k;
    device const bfloat* pz = z + t * VALD + k;
    float r = ri[t * NVH + k / 128];
    for (int i = 0; i < 16; ++i) o[i] = rb(rb(float(py[i]) * r * w[(k + i) & 127]) * sigm(float(pz[i])));
  }
};
inline void inject(device bfloat* H, device const float* proj, uint t, uint d, float branch, thread float* sq) {
  float b = rb(branch);
  for (int s = 0; s < NHC; ++s) {
    float w = 2.f * rb(sigm(rb(proj[t * PROJW + LR + s] * 0.25f)));
    device bfloat* p = H + t * HCD + s * HID + d;
    float nv = rb(float(*p) + rb(b * w));
    *p = bfloat(nv);
    sq[s] = nv * nv;
  }
}
// decode kernels: with DX & 0x100000 the caller binds hc_pre's hcx as proj, which holds the gates themselves
inline void injectd(device bfloat* H, device const float* proj, uint t, uint d, float branch, thread float* sq) {
#if DX & 0x100000
  float b = rb(branch);
  for (int s = 0; s < NHC; ++s) {
    float w = proj[t * PROJW + LR + s];
    device bfloat* p = H + t * HCD + s * HID + d;
    float nv = rb(float(*p) + rb(b * w));
    *p = bfloat(nv);
    sq[s] = nv * nv;
  }
#else
  inject(H, proj, t, d, branch, sq);
#endif
}
// threadgroup partial sums of squares of the rows just injected (lanes 0..3 of every simdgroup hold one row each)
template <int NT> inline void ssq_publish(thread float (&sq)[NT][4], device float* ssq, threadgroup float (&red)[NSG][8][4],
                                         uint tg, uint sg, uint lane) {
  for (int t = 0; t < NT; ++t)
    for (int s = 0; s < 4; ++s) {
      float v = simd_sum(lane < 4 ? sq[t][s] : 0.f);
      if (lane == 0) red[sg][t][s] = v;
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane < (uint)NT * 4) {
    uint t = lane / 4, s = lane % 4;
    float a = 0.f;
    for (int j = 0; j < NSG; ++j) a += red[j][t][s];
    ssq[(t * 4 + s) * SSQS + tg] = a;
  }
}
// One threadgroup = 4 output rows; its OSG simdgroups split K and their partial sums are added in a fixed order.
template <int BITS, int NT, int XM> kernel void out_inject(OUT_ARGS) {  // row split as hc_pre
  const uint tg = tg2.x;
  if (tg2.y) {
    const uint t0 = tg2.y * NT;
    X += t0 * VALD; Z += t0 * VALD; H += t0 * HCD; proj += t0 * PROJW; ssq += t0 * NHC * SSQS;
  }
  const uint K = VALD, wpr = K * BITS / 32, G = K / 64, KP = K / OSG;
#if ERYTH_TILE && (DX & 0x1000000)
  {
    // TILE mode: 8 output rows per threadgroup; simdgroup k runs mv_tilen over columns [k KP, (k + 1) KP); partial sums
    // added in simdgroup order, then the 8 rows' sums of squares in row order (hc_pre reads HID / 8 partials)
    const uint row = tg * 8;
    threadgroup float red[OSG * 8 * NT];
    threadgroup float sqa[NT][8][4];
    XPlain xl{X + sg * KP, K};
    mv_tilen<BITS, NT, 1>(W + row * wpr + sg * (KP * BITS / 32), S + row * G + sg * (KP / 64), B + row * G + sg * (KP / 64),
                          wpr, G, KP, 8, xl, lane, NT, [&](uint r, uint t, float y) { red[(sg * 8 + r) * NT + t] = y; });
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 8u * NT; i += OSG * 32) {
      const uint t = i / 8, r = i % 8;
      float v = 0.f;
      for (int k = 0; k < OSG; ++k) v += red[(k * 8 + r) * NT + t];
      float sq[4];
      injectd(H, proj, t, row + r, v, sq);
      for (int s2 = 0; s2 < 4; ++s2) sqa[t][r][s2] = sq[s2];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 4u * NT; i += OSG * 32) {
      const uint t = i / 4, s2 = i % 4;
      float a = 0.f;
      for (int r = 0; r < 8; ++r) a += sqa[t][r][s2];
      ssq[(t * 4 + s2) * SSQS + tg] = a;
    }
    return;
  }
#endif
  const uint row = tg * 4;
  float acc[4][NT];
  zero(acc);
  XPlain xl{X + sg * KP, K};
  mv<BITS, NT, 4>(W + row * wpr + sg * (KP * BITS / 32), S + row * G + sg * (KP / 64), B + row * G + sg * (KP / 64),
                  wpr, G, KP, 4, xl, acc, lane, 32);
  ssum(acc);
  threadgroup float red[OSG][4][NT];
  threadgroup float sqa[NT][4][4];
  if (lane == 0) for (int r = 0; r < 4; ++r) for (int t = 0; t < NT; ++t) red[sg][r][t] = acc[r][t];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint tix = sg * 32 + lane;
  if (tix < (uint)NT * 4) {
    const uint t = tix / 4, r = tix % 4;
    float v = 0.f;
    for (int k = 0; k < OSG; ++k) v += red[k][r][t];
    float sq[4];
    injectd(H, proj, t, row + r, v, sq);
    for (int s2 = 0; s2 < 4; ++s2) sqa[t][r][s2] = sq[s2];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tix < (uint)NT * 4) {
    const uint t = tix / 4, s2 = tix % 4;
    ssq[(t * 4 + s2) * SSQS + tg] = sqa[t][0][s2] + sqa[t][1][s2] + sqa[t][2][s2] + sqa[t][3][s2];
  }
}

struct Route {
  int e[8][8];
  float sc[8][8];
  float sh[8];
  int nu;
  int uniq[65];
};

// ---------------------------------------------------------------- MoE router (256 experts + shared gate row)
// DENSE 1: bf16 gate weight [256,2048]; DENSE 0: quantized. Row 256 = shared_expert_gate (quantized).
#define ROUTER_ARGS device const bfloat* X [[buffer(0)]], device const bfloat* DWd [[buffer(1)]], \
  device const uint* RW [[buffer(2)]], device const bfloat* RS [[buffer(3)]], device const bfloat* RB [[buffer(4)]], \
  device const uint* GW [[buffer(5)]], device const bfloat* GS [[buffer(6)]], device const bfloat* GB [[buffer(7)]], \
  device float* logits [[buffer(8)]], device Route* route [[buffer(9)]], device atomic_uint* done [[buffer(10)]], \
  device const uint* SGW [[buffer(11)]], device const bfloat* SGS [[buffer(12)]], device const bfloat* SGB [[buffer(13)]], \
  device const uint* SUW [[buffer(14)]], device const bfloat* SUS [[buffer(15)]], device const bfloat* SUB [[buffer(16)]], \
  device bfloat* hout [[buffer(17)]], \
  uint tg [[threadgroup_position_in_grid]], uint ntg [[threadgroups_per_grid]], \
  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
template <int BITS, int NT, int DENSE>
inline void router_rows(device const bfloat* X, device const bfloat* DWd, device const uint* RW, device const bfloat* RS,
                        device const bfloat* RB, device const uint* GW, device const bfloat* GS, device const bfloat* GB,
                        device float* logits, uint row, uint lane) {
  if (row > NE) return;
  const uint wpr = HID * BITS / 32, G = HID / 64;
  XPlain xl{X, HID};
  float acc[4][NT];
  zero(acc);
  uint nvalid = 4;
  if (row == NE) {
    nvalid = 1;
    mv<BITS, NT, 4>(GW, GS, GB, wpr, G, HID, 1, xl, acc, lane, 32);
  } else if (DENSE) {
    for (uint c = lane; c < HID / 16; c += 32) {
      for (int t = 0; t < NT; ++t) {
        float x[16];
        xl.load(t, c * 16, x);
        for (int r = 0; r < 4; ++r) {
          device const bfloat* p = DWd + (row + r) * HID + c * 16;
          float a = acc[r][t];
          for (int i = 0; i < 16; ++i) a = fma(float(p[i]), x[i], a);
          acc[r][t] = a;
        }
      }
    }
  } else {
    mv<BITS, NT, 4>(RW + row * wpr, RS + row * G, RB + row * G, wpr, G, HID, 4, xl, acc, lane, 32);
  }
  ssum(acc);
  if (lane == 0)
    for (uint r = 0; r < nvalid; ++r) for (int t = 0; t < NT; ++t) logits[t * (NE + 1) + row + r] = rb(acc[r][t]);
}

// routing shared by gate_up (computes it) and down (reads it)

// ---------------------------------------------------------------- MoE gate+up+SwiGLU (expert-deduplicated)
#define GU_ARGS device const bfloat* X [[buffer(0)]], device const Route* route [[buffer(1)]], \
  device const uint* GW [[buffer(2)]], device const bfloat* GS [[buffer(3)]], device const bfloat* GB [[buffer(4)]], \
  device const uint* UW [[buffer(5)]], device const bfloat* US [[buffer(6)]], device const bfloat* UB [[buffer(7)]], \
  device const uint* SGW [[buffer(8)]], device const bfloat* SGS [[buffer(9)]], device const bfloat* SGB [[buffer(10)]], \
  device const uint* SUW [[buffer(11)]], device const bfloat* SUS [[buffer(12)]], device const bfloat* SUB [[buffer(13)]], \
  device bfloat* hout [[buffer(14)]], \
  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
  uint lane [[thread_index_in_simdgroup]]
// one simdgroup per token: softmax over 256 experts, top-8, renormalise; then sorted unique experts
#define ROUTE_ARGS device const float* logits [[buffer(0)]], device Route* route [[buffer(1)]], \
  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
// softmax over 256 experts, top-8 (ties to the higher id), renormalise; then the sorted unique experts.
// Run by a whole threadgroup of nsg simdgroups; the result lands in threadgroup memory.
#if PUNIQ
#define PUNIQ_SCR , threadgroup int* scr
#define PUNIQ_DECL threadgroup int scr[32];
#define PUNIQ_PASS , scr
#else
#define PUNIQ_SCR
#define PUNIQ_DECL
#define PUNIQ_PASS
#endif
template <int NT> inline void route_tg(device const float* logits, threadgroup Route& R, uint sg, uint nsg, uint lane, uint tid PUNIQ_SCR) {
  for (uint t = sg; t < (uint)NT; t += nsg) {
    float l[8];
    float m = -INFINITY;
    for (int i = 0; i < 8; ++i) { l[i] = logits[t * (NE + 1) + lane * 8 + i]; m = max(m, l[i]); }
    m = simd_max(m);
    float sum = 0.f;
    for (int i = 0; i < 8; ++i) { l[i] = exp(l[i] - m); sum += l[i]; }
    sum = simd_sum(sum);
    for (int i = 0; i < 8; ++i) l[i] = rb(l[i] / sum);
    uint taken = 0;
    float psel[TOPK];
    for (int j = 0; j < TOPK; ++j) {
      // ties go to the higher expert id: mlx argpartition is a stable ascending sort, top-k = last k
      float bv = -1.f; int bi = -1;
      for (int i = 0; i < 8; ++i)
        if (!(taken & (1u << i)) && l[i] >= bv) { bv = l[i]; bi = lane * 8 + i; }
      float gv = simd_max(bv);
      int gi = simd_max(bv == gv ? bi : -1);
      if (gi < 0) gi = j;  // router logits that are not numbers: no maximum, but the id indexes weights
      if ((uint)gi / 8 == lane) taken |= 1u << (gi % 8);
      psel[j] = gv;
      if (lane == 0) R.e[t][j] = gi;
    }
    float ps = 0.f;
    for (int j = 0; j < TOPK; ++j) ps += psel[j];
    ps = rb(ps);
    if (lane == 0) {
      for (int j = 0; j < TOPK; ++j) R.sc[t][j] = rb(psel[j] / ps);
      R.sh[t] = rb(sigm(logits[t * (NE + 1) + NE]));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#if ECAP
  if (NT > 1) {
    const uint t = tid / TOPK, j = tid % TOPK;
    bool drop = false;
    if (tid < (uint)NT * TOPK && t >= 1) {
      const int e = R.e[t][j];
      bool other = false;
      for (int k = 0; k < NT * TOPK; ++k) other |= (uint)(k / TOPK) != t && R.e[k / TOPK][k % TOPK] == e;
      drop = !other && R.sc[t][j] < ECAP * 0.001f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (drop) { R.e[t][j] = -2; R.sc[t][j] = 0.f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= 1 && tid < (uint)NT) {
      float sum = 0.f;
      for (int k = 0; k < TOPK; ++k) sum += R.sc[tid][k];
      if (sum < 1.f && sum > 0.f) for (int k = 0; k < TOPK; ++k) R.sc[tid][k] = rb(R.sc[tid][k] / sum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#endif
#if PUNIQ
  // PUNIQ (engine.mm puniq): the same sorted unique list built in parallel (expert flags, then a prefix sum over
  // the 256 ids) instead of one thread's insertion sort of NT * 8 ids
  if (NT > 1) {  // thread tid owns expert ids b0..b1-1 and looks each up among the NT * 8 picks
    const uint nth = nsg * 32, ch = (NE + nth - 1) / nth;
    const uint b0 = min(tid * ch, (uint)NE), b1 = min(b0 + ch, (uint)NE);
    uint fl = 0;
    for (uint i = b0; i < b1; ++i)
      for (int k = 0; k < NT * TOPK; ++k)
        if (R.e[k / TOPK][k % TOPK] == (int)i) { fl |= 1u << (i - b0); break; }
    const int c = popcount(fl);
    const int pre = simd_prefix_exclusive_sum(c);
    if (lane == 31) scr[sg] = pre + c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int off = pre;
    for (uint k = 0; k < sg; ++k) off += scr[k];
    for (uint i = b0; i < b1; ++i) if (fl & (1u << (i - b0))) R.uniq[off++] = (int)i;
    if (tid == nth - 1) R.nu = off;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return;
  }
#endif
  if (tid == 0) {
    int n = 0;
    for (int tt = 0; tt < NT; ++tt)
      for (int j = 0; j < TOPK; ++j) {
        int e = R.e[tt][j], p = 0;
#if ECAP
        if (e < 0) continue;  // dropped (ECAP)
#endif
        while (p < n && R.uniq[p] < e) ++p;
        if (p < n && R.uniq[p] == e) continue;
        for (int q = n; q > p; --q) R.uniq[q] = R.uniq[q - 1];
        R.uniq[p] = e; ++n;
      }
    R.nu = n;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
// DX & 0x20000, one token, one simdgroup: route_tg's softmax, then the top-8 by rank instead of 8 sequential
// simd_max rounds. T8, the 8th largest of the 32 per-lane maxima, bounds the 8th largest probability from below, so
// only probabilities >= T8 can be selected and only they can outrank one another. Those candidates (usually 8-12)
// are ranked against each other (higher value first, ties to the higher id: the order route_tg's rounds pick them
// in) and the 8 of rank < 8 land in their slots. The sorted expert list comes from each selected expert's rank among
// the 8 (top-8 ids of one token are distinct), so no serial insertion sort. Same values as route_tg; fields of
// tokens >= 1 are left unwritten (nothing reads them).
inline void route1(device const float* logits, device Route* route, threadgroup float* cv, threadgroup int* ci,
                   threadgroup float* pst, threadgroup int* ist, uint lane) {
  float l[8];
  float m = -INFINITY;
  for (int i = 0; i < 8; ++i) { l[i] = logits[lane * 8 + i]; m = max(m, l[i]); }
  m = simd_max(m);
  float sum = 0.f;
  for (int i = 0; i < 8; ++i) { l[i] = exp(l[i] - m); sum += l[i]; }
  sum = simd_sum(sum);
  float lm = 0.f;
  for (int i = 0; i < 8; ++i) { l[i] = rb(l[i] / sum); lm = max(lm, l[i]); }
  int gt = 0, ge = 0;
  for (ushort j = 0; j < 32; ++j) { const float o = simd_shuffle(lm, j); gt += o > lm; ge += o >= lm; }
  const float t8 = simd_max(gt < TOPK && ge >= TOPK ? lm : -1.f);
  int nc = 0;
  for (int i = 0; i < 8; ++i) nc += l[i] >= t8;
  int pos = simd_prefix_exclusive_sum(nc);
  const int n = simd_sum(nc);
  for (int i = 0; i < 8; ++i)
    if (l[i] >= t8) { cv[pos] = l[i]; ci[pos] = (int)lane * 8 + i; ++pos; }
  if (lane < (uint)TOPK) { pst[lane] = 0.f; ist[lane] = (int)lane; }  // kept only if the logits are not numbers (n = 0)
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (int c = (int)lane; c < n; c += 32) {
    const float v = cv[c]; const int k = ci[c];
    int rank = 0;
    for (int q = 0; q < n; ++q) rank += cv[q] > v || (cv[q] == v && ci[q] > k);
    if (rank < TOPK) { pst[rank] = v; ist[rank] = k; }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  float ps = 0.f;
  for (int j = 0; j < TOPK; ++j) ps += pst[j];
  ps = rb(ps);
  if (lane < (uint)TOPK) {
    const int e = ist[lane];
    int rank = 0;
    for (int j = 0; j < TOPK; ++j) rank += ist[j] < e;
    route->e[0][lane] = e;
    route->sc[0][lane] = rb(pst[lane] / ps);
    route->uniq[rank] = e;
  }
  if (lane == 0) { route->sh[0] = rb(sigm(logits[NE])); route->nu = TOPK; }
}
// DX & 256: the shared expert's gate/up+SwiGLU (which does not depend on the routing) runs as extra threadgroups of
// the router dispatch, after the RTG router threadgroups, so it overlaps the routing tail; moe_gate_up then reads
// only the routed experts. Same mv_gu per row, so the same values.
#define RTG ((NE / 4 + 1 + NSG - 1) / NSG)
template <int BITS, int NT, int DENSE> kernel void router(ROUTER_ARGS) {
  if ((DX & 256) && tg >= RTG) {
    const uint wpr = HID * BITS / 32, G = HID / 64;
    XPlain xl{X, HID};
#if ERYTH_TILE && (DX & 0x1000000)
    {
      // TILE mode: 8 shared-expert rows per simdgroup as one gate/up tile pair (mv_tile, GU), the same for every NT
      const uint row = ((tg - RTG) * NSG + sg) * 8;
      if (row >= FFN) return;
      threadgroup float tv[NSG][8][NT][2];
      mv_tile<BITS, NT, 8, XPlain, true>(SGW + row * wpr, SGS + row * G, SGB + row * G, SUW + row * wpr, SUS + row * G,
                                         SUB + row * G, wpr, G, HID, 8, xl, lane, 32, NT,
                                         [&](uint r, uint t, float y, float y2) { tv[sg][r][t][0] = y; tv[sg][r][t][1] = y2; });
      simdgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = lane; i < 8u * NT; i += 32) {
        const uint r = i / NT, t = i % NT;
        float g = rb(tv[sg][r][t][0]), uu = rb(tv[sg][r][t][1]);
        hout[(t * (TOPK + 1) + TOPK) * FFN + row + r] = bfloat(rb(silu_b(g) * uu));
      }
      return;
    }
#endif
    const uint row = ((tg - RTG) * NSG + sg) * 4;
    if (row >= FFN) return;
    float ag[4][NT], au[4][NT];
    zero(ag); zero(au);
    mv_gu<BITS, NT>(SGW + row * wpr, SGS + row * G, SGB + row * G, SUW + row * wpr, SUS + row * G, SUB + row * G,
                    wpr, G, HID, xl, ag, au, lane, 32);
    ssum(ag); ssum(au);
    if (lane >= 4) return;
    for (int t = 0; t < NT; ++t) {
      float g = rb(ag[lane][t]), uu = rb(au[lane][t]);
      hout[(t * (TOPK + 1) + TOPK) * FFN + row + lane] = bfloat(rb(silu_b(g) * uu));
    }
    return;
  }
  const uint nrt = (DX & 256) ? RTG : ntg;
  const uint row = (tg * NSG + sg) * 4;
  threadgroup Route R;
  threadgroup uint last;
  router_rows<BITS, NT, DENSE>(X, DWd, RW, RS, RB, GW, GS, GB, logits, row, lane);
  // the last threadgroup to finish computes the routing (softmax, top-8, unique experts) for moe_gate_up/down
  // (barrier, then fence: see delta_stepg)
  threadgroup_barrier(mem_flags::mem_device);
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  if (sg == 0 && lane == 0) last = atomic_fetch_add_explicit(done, 1u, memory_order_relaxed) == nrt - 1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!last) return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  if ((DX & 0x20000) && NT == 1) {
    threadgroup float cv[NE], pst[TOPK];
    threadgroup int ci[NE], ist[TOPK];
    if (sg == 0) route1(logits, route, cv, ci, pst, ist, lane);
    if (sg == 0 && lane == 0) atomic_store_explicit(done, 0u, memory_order_relaxed);
    return;
  }
  PUNIQ_DECL
  route_tg<NT>(logits, R, sg, NSG, lane, sg * 32 + lane PUNIQ_PASS);
  for (uint i = sg * 32 + lane; i < sizeof(Route) / 4; i += NSG * 32) ((device int*)route)[i] = ((threadgroup int*)&R)[i];
  if (sg == 0 && lane == 0) atomic_store_explicit(done, 0u, memory_order_relaxed);
}
template <int NT> kernel void moe_route(ROUTE_ARGS) {
  threadgroup Route R;
  PUNIQ_DECL
  route_tg<NT>(logits, R, sg, NT, lane, sg * 32 + lane PUNIQ_PASS);
  for (uint i = sg * 32 + lane; i < sizeof(Route) / 4; i += NT * 32) ((device int*)route)[i] = ((threadgroup int*)&R)[i];
}
template <int BITS, int NT> kernel void moe_gate_up(GU_ARGS) {
#if ERYTH_TILE && (DX & 0x2000000)
  {
    // TILE MoE (DX & 0x2000000): 8 rows of gate and of up per simdgroup as one mv_tile pair over the expert's routed tokens, compacted
    // (tile row k = the expert's k-th token). An MMA output row depends only on its own input row, so a token's values
    // do not depend on which other tokens share the expert, nor on NT.
    const uint RBT = FFN / (GUSG * 8);
    const uint u = tg / RBT, row = (tg % RBT) * GUSG * 8 + sg * 8;
    const int nu = route->nu;
    if ((int)u > nu || ((DX & 256) && (int)u == nu)) return;
    const bool shared = (int)u == nu;
    const int e = shared ? -1 : route->uniq[u];
    const uint wpr = HID * BITS / 32, G = HID / 64;
    const ulong eo = shared ? 0 : (ulong)e * FFN;
    device const uint* gw = shared ? SGW : GW + eo * wpr;
    device const bfloat* gs = shared ? SGS : GS + eo * G;
    device const bfloat* gb = shared ? SGB : GB + eo * G;
    device const uint* uw = shared ? SUW : UW + eo * wpr;
    device const bfloat* us = shared ? SUS : US + eo * G;
    device const bfloat* ub = shared ? SUB : UB + eo * G;
    ulong tmap = 0, slmap = 0;
    int n = 0;
    for (int t = 0; t < NT; ++t) {
      int slot = shared ? TOPK : -1;
      if (!shared) for (int j = 0; j < TOPK; ++j) if (route->e[t][j] == e) slot = j;
      if (slot >= 0) { tmap |= (ulong)t << (4 * n); slmap |= (ulong)slot << (4 * n); ++n; }
    }
    XIdxL xl{X, HID, tmap};
    mv_tile<BITS, NT, 8, XIdxL, true>(gw + row * wpr, gs + row * G, gb + row * G, uw + row * wpr, us + row * G, ub + row * G,
                                     wpr, G, HID, 8, xl, lane, 32, n, [&](uint r, uint k, float y, float y2) {
      if ((int)k >= n) return;
      const uint t = (tmap >> (4 * k)) & 15u, slot = (slmap >> (4 * k)) & 15u;
      hout[(t * (TOPK + 1) + slot) * FFN + row + r] = bfloat(rb(silu_b(rb(y)) * rb(y2)));
    });
    return;
  }
#endif
  const uint RB = FFN / (GUSG * GUR);
  const uint u = tg / RB, row = (tg % RB) * GUSG * GUR + sg * GUR;
  const int nu = route->nu;
  if ((int)u > nu || ((DX & 256) && (int)u == nu)) return;  // DX & 256: the router dispatch did the shared expert
  const bool shared = (int)u == nu;
  const int e = shared ? -1 : route->uniq[u];
  const uint wpr = HID * BITS / 32, G = HID / 64;
  const ulong eo = shared ? 0 : (ulong)e * FFN;
  device const uint* gw = shared ? SGW : GW + eo * wpr;
  device const bfloat* gs = shared ? SGS : GS + eo * G;
  device const bfloat* gb = shared ? SGB : GB + eo * G;
  device const uint* uw = shared ? SUW : UW + eo * wpr;
  device const bfloat* us = shared ? SUS : US + eo * G;
  device const bfloat* ub = shared ? SUB : UB + eo * G;
  uint tmap = 0;
  int n = 0;
  if ((DX & 0x400000) && NT > 1 && !shared) {
    for (int t = 0; t < NT; ++t)
      for (int j = 0; j < TOPK; ++j)
        if (route->e[t][j] == e) { tmap |= (uint)t << (4 * n); ++n; break; }
  } else {
    for (int t = 0; t < NT; ++t) tmap |= (uint)t << (4 * t);
    n = NT;
  }
  XIdx xl{X, HID, tmap};
  float ag[GUR][NT], au[GUR][NT];
  zero(ag); zero(au);
  mv_gu<BITS, NT, XIdx, GUR>(gw + row * wpr, gs + row * G, gb + row * G, uw + row * wpr, us + row * G, ub + row * G,
                             wpr, G, HID, xl, ag, au, lane, 32, n);
  ssum(ag); ssum(au);
  if (lane >= GUR) return;
  for (int k = 0; k < NT; ++k) {
    if (k >= n) break;
    const int t = (tmap >> (4 * k)) & 15;
    int slot = -1;
    if (shared) slot = TOPK;
    else for (int j = 0; j < TOPK; ++j) if (route->e[t][j] == e) slot = j;
    if (slot < 0) continue;
    float g = rb(ag[lane][k]), uu = rb(au[lane][k]);
    hout[(t * (TOPK + 1) + slot) * FFN + row + lane] = bfloat(rb(silu_b(g) * uu));
  }
}

// ---------------------------------------------------------------- MoE down + weighted sum + shared + injection
#define DOWN_ARGS device const bfloat* hin [[buffer(0)]], device const Route* route [[buffer(1)]], \
  device const uint* DW [[buffer(2)]], device const bfloat* DS [[buffer(3)]], device const bfloat* DB [[buffer(4)]], \
  device const uint* SDW [[buffer(5)]], device const bfloat* SDS [[buffer(6)]], device const bfloat* SDB [[buffer(7)]], \
  device bfloat* H [[buffer(8)]], device const float* proj [[buffer(9)]], device float* ssq [[buffer(10)]], \
  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
// One threadgroup = 4 output rows; its MDSG simdgroups split the unique experts. Contributions are summed per
// token in the reference order (ascending router probability = descending slot index), so any NT gives the same sum.
#if ERYTH_TILE
// TILE mode loader: compacted slot k reads hin row (token (tmap >> 4k) & 15, expert slot (slmap >> 4k) & 15)
struct XDn {
  device const bfloat* h; ulong tmap, slmap;
  inline void load(uint k, uint kk, thread float* o) const {
    device const bfloat* p = h + (((tmap >> (4 * k)) & 15u) * (TOPK + 1) + ((slmap >> (4 * k)) & 15u)) * FFN + kk;
    for (int i = 0; i < 16; ++i) o[i] = float(p[i]);
  }
};
#endif  // ERYTH_TILE
template <int BITS, int NT> kernel void moe_down(DOWN_ARGS) {
#if ERYTH_TILE && (DX & 0x2000000)
  {
    // TILE MoE (DX & 0x2000000): 8 output rows per threadgroup; simdgroup sg takes experts sg, sg + MDSG, ... (shared last) and runs
    // each as one mv_tile over that expert's compacted tokens; the per-slot contributions and the injection follow the
    // scalar kernel's order, with one sum-of-squares partial per 8 rows (hc_pre reads HID / 8)
    const uint row = tg * 8;
    const uint wpr = FFN * BITS / 32, G = FFN / 64;
    const int nu = route->nu;
    threadgroup float ctb[NT][TOPK + 1][8];
    threadgroup float sqa[NT][8][4];
    for (int u = sg; u <= nu; u += MDSG) {
      const bool shared = u == nu;
      const int e = shared ? -1 : route->uniq[u];
      const ulong eo = shared ? 0 : (ulong)e * HID;
      device const uint* w = (shared ? SDW : DW + eo * wpr) + row * wpr;
      device const bfloat* s = (shared ? SDS : DS + eo * G) + row * G;
      device const bfloat* b = (shared ? SDB : DB + eo * G) + row * G;
      ulong tmap = 0, slmap = 0;
      int n = 0;
      float scs[NT];
      for (int t = 0; t < NT; ++t) {
        int slot = shared ? TOPK : -1;
        float sc = shared ? route->sh[t] : 0.f;
        if (!shared) for (int j = 0; j < TOPK; ++j) if (route->e[t][j] == e) { slot = j; sc = route->sc[t][j]; }
        if (slot >= 0) { tmap |= (ulong)t << (4 * n); slmap |= (ulong)slot << (4 * n); scs[n] = sc; ++n; }
      }
      XDn xl{hin, tmap, slmap};
      mv_tile<BITS, NT, 8, XDn, false>(w, s, b, w, s, b, wpr, G, FFN, 8, xl, lane, 32, n, [&](uint r, uint k, float y, float) {
        if ((int)k >= n) return;
        const uint t = (tmap >> (4 * k)) & 15u, slot = (slmap >> (4 * k)) & 15u;
        float sc = 0.f;
        for (int i = 0; i < NT; ++i) if ((uint)i == k) sc = scs[i];
        const float a = rb(y);
        ctb[t][slot][r] = shared ? rb(sc * a) : rb(a * sc);
      });
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tid = sg * 32 + lane;
    if (tid < (uint)NT * 8) {
      const uint t = tid / 8, r = tid % 8;
      float y = 0.f;
      for (int j = TOPK - 1; j >= 0; --j) y += ctb[t][j][r];
      float sq[4];
      injectd(H, proj, t, row + r, rb(rb(y) + ctb[t][TOPK][r]), sq);
      for (int s2 = 0; s2 < 4; ++s2) sqa[t][r][s2] = sq[s2];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < (uint)NT * 4) {
      const uint t = tid / 4, s2 = tid % 4;
      float a = 0.f;
      for (int r = 0; r < 8; ++r) a += sqa[t][r][s2];
      ssq[(t * 4 + s2) * SSQS + tg] = a;
    }
    return;
  }
#endif
  const uint row = tg * 4;
  const uint wpr = FFN * BITS / 32, G = FFN / 64;
  const int nu = route->nu;
  threadgroup float ctb[NT][TOPK + 1][4];
  threadgroup float sqa[NT][4][4];
#if ECAP
  if (NT > 1) {  // slots dropped by ECAP contribute 0
    for (uint i = sg * 32 + lane; i < (uint)NT * (TOPK + 1) * 4; i += MDSG * 32) (&ctb[0][0][0])[i] = 0.f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#endif
  for (int u = sg; u <= nu; u += MDSG) {
    const bool shared = u == nu;
    const int e = shared ? -1 : route->uniq[u];
    const ulong eo = shared ? 0 : (ulong)e * HID;
    device const uint* w = (shared ? SDW : DW + eo * wpr) + row * wpr;
    device const bfloat* s = (shared ? SDS : DS + eo * G) + row * G;
    device const bfloat* b = (shared ? SDB : DB + eo * G) + row * G;
    uint wq[4][BITS / 2];
    float ws[4], wb[4];
    for (int r = 0; r < 4; ++r) {
      ldw<BITS>(w + r * wpr + lane * (BITS / 2), wq[r]);
      ws[r] = float(s[r * G + (lane >> 2)]); wb[r] = float(b[r * G + (lane >> 2)]);
    }
    constexpr bool HV = MVH && NT > 1;
    float wf[HV ? 4 : 1][16];
    if (HV) for (int r = 0; r < 4; ++r) wexp<BITS>(wq[r], wf[r]);
    for (int t = 0; t < NT; ++t) {
      int slot = -1;
      float sc = 0.f;
      if (shared) { slot = TOPK; sc = route->sh[t]; }
      else for (int j = 0; j < TOPK; ++j) if (route->e[t][j] == e) { slot = j; sc = route->sc[t][j]; }
      if (slot < 0) continue;
      device const bfloat* hp = hin + (t * (TOPK + 1) + slot) * FFN + lane * 16;
      float hx[16], xs[16];
      for (int i = 0; i < 16; ++i) hx[i] = float(hp[i]);
      float xsum = prescale16<BITS>(hx, xs);
      for (int r = 0; r < 4; ++r) {
        float a = fma(ws[r], HV ? qdot16f(wf[r], xs) : qdot16<BITS>(wq[r], xs), wb[r] * xsum);
        a = rb(simd_sum(a));
        if (lane == 0) ctb[t][slot][r] = shared ? rb(sc * a) : rb(a * sc);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint tid = sg * 32 + lane;
  if (tid < (uint)NT * 4) {
    const uint t = tid / 4, r = tid % 4;
    float y = 0.f;
    for (int j = TOPK - 1; j >= 0; --j) y += ctb[t][j][r];
    float sq[4];
    injectd(H, proj, t, row + r, rb(rb(y) + ctb[t][TOPK][r]), sq);
    for (int s2 = 0; s2 < 4; ++s2) sqa[t][r][s2] = sq[s2];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < (uint)NT * 4) {
    const uint t = tid / 4, s2 = tid % 4;
    ssq[(t * 4 + s2) * SSQS + tg] = sqa[t][0][s2] + sqa[t][1][s2] + sqa[t][2][s2] + sqa[t][3][s2];
  }
}

// ---------------------------------------------------------------- attention prep: norms, RoPE, cache appends, indexer
// KV cache element type. KV8: q8_0 like llama.cpp (blocks of 32 int8 with one fp16 scale d = amax/127). One cache
// row (one position of one KV head) is HD int8 then HD/32 halves: 272 bytes instead of 512. BK8 does the same for the
// indexer block keys (IHD int8 + IHD/32 halves = 136 bytes).
#ifndef KV8
#define KV8 0
#endif
#ifndef BK8
#define BK8 0
#endif
#if KV8
typedef uchar kvt;
#define KROW (HD + HD / 16)
#else
typedef bfloat kvt;
#define KROW HD
#endif
#if BK8
typedef uchar bkt;
#define BKROW (IHD + IHD / 16)
#else
typedef bfloat bkt;
#define BKROW IHD
#endif
// Store the NJ*32 values held as elements lane + 32*j (the layout of norm_rope) as one q8_0 row. They go through
// threadgroup memory so each lane then owns NJ consecutive values: the block max needs only log2(32/NJ) shuffles
// and each lane writes its bytes as one word. (Doing it in place costs ~13 us per call in decode: 8 simd_max plus
// byte gathers on a single simdgroup sit on the critical path.) Single-simdgroup threadgroups only.
template <int NJ> inline void q8_store(device uchar* row, thread const float* x, uint lane, threadgroup float* tmp) {
  for (int j = 0; j < NJ; ++j) tmp[lane + 32 * j] = x[j];
  simdgroup_barrier(mem_flags::mem_threadgroup);
  float y[NJ];
  float am = 0.f;
  for (int i = 0; i < NJ; ++i) { y[i] = tmp[lane * NJ + i]; am = max(am, fabs(y[i])); }
  simdgroup_barrier(mem_flags::mem_threadgroup);  // tmp may be reused right after
  for (uint o = 1; o < 32 / NJ; o <<= 1) am = max(am, simd_shuffle_xor(am, o));
  const float d = am / 127.f, id = d != 0.f ? 1.f / d : 0.f;
  uint w[NJ / 4];
  for (int k = 0; k < NJ / 4; ++k) {
    w[k] = 0;
    for (int i = 0; i < 4; ++i) w[k] |= (uint((int)round(y[4 * k + i] * id)) & 255u) << (8 * i);  // |y * id| <= 127
  }
  if (NJ == 8) *(device uint2*)(row + lane * 8) = uint2(w[0], w[NJ / 4 - 1]);
  else *(device uint*)(row + lane * 4) = w[0];
  if (lane % (32 / NJ) == 0) ((device half*)(row + NJ * 32))[lane / (32 / NJ)] = half(d);
}
#define PREP_ARGS device const bfloat* qraw [[buffer(0)]], device const bfloat* kraw [[buffer(1)]], \
  device const bfloat* vraw [[buffer(2)]], device const bfloat* iraw [[buffer(3)]], \
  device const float* qn [[buffer(4)]], device const float* kn [[buffer(5)]], device const float* iqn [[buffer(6)]], \
  device const float* ikn [[buffer(7)]], device const float* invf [[buffer(8)]], device bfloat* Q [[buffer(9)]], \
  device kvt* Kc [[buffer(10)]], device kvt* Vc [[buffer(11)]], device bfloat* IQ [[buffer(12)]], \
  device bfloat* IK [[buffer(13)]], device bkt* BK [[buffer(14)]], constant StepP& P [[buffer(15)]], \
  uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
// x holds elements lane + 32*j; norm then rotate pairs (lane, lane+32) (half-split, rotary dim 64)
template <int NJ> inline void norm_rope(thread float* x, device const float* m, int pos, device const float* invf, uint lane) {
  float a = 0.f;
  for (int j = 0; j < NJ; ++j) a += x[j] * x[j];
  float r = rsqrt(simd_sum(a) / float(NJ * 32) + EPS);
  for (int j = 0; j < NJ; ++j) x[j] = rb(x[j] * r * m[lane + 32 * j]);
  float ang = float(pos) * invf[lane];
  float c = cos(ang), s = sin(ang);
  float x0 = x[0], x1 = x[1];
  x[0] = rb(x0 * c - x1 * s);
  x[1] = rb(x1 * c + x0 * s);
}
template <int NT_> kernel void attn_prep(PREP_ARGS) {
  const int mc = P.maxctx;
#if KV8 || BK8
  threadgroup float q8tmp[256];
#endif
  const int NT = NT_ > 0 ? NT_ : P.nt;
  uint task = tg;
  if (task < (uint)NT * NQH) {
    uint t = task / NQH, h = task % NQH;
    float x[8];
    for (int j = 0; j < 8; ++j) x[j] = float(qraw[t * QPD + h * (2 * HD) + lane + 32 * j]);
    norm_rope<8>(x, qn, P.pos0 + t, invf, lane);
    for (int j = 0; j < 8; ++j) Q[(t * NQH + h) * HD + lane + 32 * j] = bfloat(x[j]);
    return;
  }
  task -= NT * NQH;
  if (task < (uint)NT * NKV) {
    uint t = task / NKV, h = task % NKV;
    int pos = P.pos0 + t;
    float x[8];
    for (int j = 0; j < 8; ++j) x[j] = float(kraw[t * (NKV * HD) + h * HD + lane + 32 * j]);
    norm_rope<8>(x, kn, pos, invf, lane);
#if KV8
    float v[8];
    _Pragma("unroll") for (int j = 0; j < 8; ++j) v[j] = float(vraw[t * (NKV * HD) + h * HD + lane + 32 * j]);
    q8_store<8>(Kc + ((ulong)h * mc + pos) * KROW, x, lane, q8tmp);
    q8_store<8>(Vc + ((ulong)h * mc + pos) * KROW, v, lane, q8tmp);
#else
    for (int j = 0; j < 8; ++j) {
      Kc[((ulong)h * mc + pos) * HD + lane + 32 * j] = bfloat(x[j]);
      Vc[((ulong)h * mc + pos) * HD + lane + 32 * j] = vraw[t * (NKV * HD) + h * HD + lane + 32 * j];
    }
#endif
    return;
  }
  task -= NT * NKV;
  if (task < (uint)NT * IH) {
    uint t = task / IH, h = task % IH;
    float x[4];
    for (int j = 0; j < 4; ++j) x[j] = float(iraw[t * ((IH + 1) * IHD) + h * IHD + lane + 32 * j]);
    norm_rope<4>(x, iqn, P.pos0 + t, invf, lane);
    for (int j = 0; j < 4; ++j) IQ[(t * IH + h) * IHD + lane + 32 * j] = bfloat(x[j]);
    return;
  }
  if (NT_ == 0) return;
  // indexer keys: append raw keys, summarize every completed block of 4
  for (int t = 0; t < NT; ++t) {
    int pos = P.pos0 + t;
    for (int j = 0; j < 4; ++j) IK[(ulong)pos * IHD + lane + 32 * j] = iraw[t * ((IH + 1) * IHD) + IH * IHD + lane + 32 * j];
    threadgroup_barrier(mem_flags::mem_device);
    if ((pos + 1) % CR == 0) {
      int b = pos / CR;
      float x[4];
      for (int j = 0; j < 4; ++j) {
        float a = 0.f;
        for (int i = 0; i < CR; ++i) a += float(IK[(ulong)(b * CR + i) * IHD + lane + 32 * j]);
        x[j] = rb(a / float(CR));
      }
      norm_rope<4>(x, ikn, b * CR, invf, lane);
#if BK8
      q8_store<4>(BK + (ulong)b * BKROW, x, lane, q8tmp);
#else
      for (int j = 0; j < 4; ++j) BK[(ulong)b * IHD + lane + 32 * j] = bfloat(x[j]);
#endif
    }
  }
}

// ---------------------------------------------------------------- QSA indexer block scores (sparse tokens only)
#define SCORE_ARGS device const bfloat* IQ [[buffer(0)]], device const bkt* BK [[buffer(1)]], \
  device float* scores [[buffer(2)]], constant StepP& P [[buffer(3)]], constant uint& tgs_per_tok [[buffer(4)]], \
  uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
template <int NT> kernel void idx_score(SCORE_ARGS) {
  const uint t = tg / tgs_per_tok, b = (tg % tgs_per_tok) * 256 + tid;
  const int nb = (P.pos0 + (int)t + 1) / CR;
  if (nb <= BTOPK) return;
  threadgroup float q[IH * IHD];
  for (uint i = tid; i < IH * IHD; i += 256) q[i] = float(IQ[t * IH * IHD + i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if ((int)b >= nb) return;
  float a[IH] = {0.f, 0.f, 0.f, 0.f};
#if BK8
  device const uchar* kp = BK + (ulong)b * BKROW;
  for (int g = 0; g < IHD / 32; ++g) {
    float ag[IH] = {0.f, 0.f, 0.f, 0.f};
    // rows are 136 bytes, so odd blocks are only 8-byte aligned: uint2 loads (uint4 needs 16)
    device const uint2* kq = (device const uint2*)(kp + g * 32);
    uint2 w0 = kq[0], w1 = kq[1], w2 = kq[2], w3 = kq[3];
    uint wv[8] = {w0.x, w0.y, w1.x, w1.y, w2.x, w2.y, w3.x, w3.y};
    for (int c = 0; c < 8; ++c) {
      char4 k4 = as_type<char4>(wv[c]);
      for (int i = 0; i < 4; ++i)
        for (int h = 0; h < IH; ++h) ag[h] = fma(q[h * IHD + g * 32 + 4 * c + i], float(k4[i]), ag[h]);
    }
    float sc = float(((device const half*)(kp + IHD))[g]);
    for (int h = 0; h < IH; ++h) a[h] = fma(ag[h], sc, a[h]);
  }
#else
  device const bfloat* kp = BK + (ulong)b * IHD;
  for (int d = 0; d < IHD; ++d) {
    float kd = float(kp[d]);
    for (int h = 0; h < IH; ++h) a[h] = fma(q[h * IHD + d], kd, a[h]);
  }
#endif
  float s = 0.f;
  for (int h = 0; h < IH; ++h) s += max(a[h], 0.f);
  scores[(ulong)t * (P.maxctx / CR) + b] = s / sqrt(float(IHD));
}

// ---------------------------------------------------------------- top-512 blocks (radix select), ascending ids
#define TOPK_ARGS device const float* scores [[buffer(0)]], device int* sel [[buffer(1)]], \
  constant StepP& P [[buffer(2)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
template <int NT> kernel void idx_topk(TOPK_ARGS) {
  const uint t = tg;
  const int n = (P.pos0 + (int)t + 1) / CR;
  if (n <= BTOPK) return;
  device const float* sc = scores + (ulong)t * (P.maxctx / CR);
  threadgroup atomic_uint hist[256];
  threadgroup uint shv[4];
  threadgroup uint sgt[32], seq[32];
  const uint per = (n + 1023) / 1024, i0 = tid * per, i1 = min((uint)n, i0 + per);
#if DX & 512
  // Up to 32 keys per thread (n <= 32K blocks, 128K tokens): the keys stay in registers, the radix passes start below
  // the bits that all keys share (the scores are non-negative floats, so the top byte is nearly constant and the
  // original first pass put every key on one or two contended bins), and the bin choice is a parallel suffix scan
  // instead of a serial walk by one thread. It finds the same threshold and writes the same ascending ids.
  if (per <= 32) {
    const uint cnt = i1 > i0 ? i1 - i0 : 0;
    uint key[32];
    uint kmax = 0, kmin = 0xffffffffu;
    for (uint j = 0; j < 32; ++j)
      if (j < cnt) { key[j] = as_type<uint>(sc[i0 + j]); kmax = max(kmax, key[j]); kmin = min(kmin, key[j]); }
    kmax = simd_max(kmax); kmin = simd_min(kmin);
    if (lane == 0) { sgt[sg] = kmax; seq[sg] = kmin; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < 32; ++j) { kmax = max(kmax, sgt[j]); kmin = min(kmin, seq[j]); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint lz = kmax == kmin ? 32u : clz(kmax ^ kmin);
    uint pmask = lz == 32 ? 0xffffffffu : (lz == 0 ? 0u : ~(0xffffffffu >> lz));
    uint prefix = kmax & pmask, need = BTOPK;
    int hi = 32 - (int)lz;
    while (hi > 0) {
      const int nb = min(8, hi), shift = hi - nb;
      const uint dm = (1u << nb) - 1u;
      if (tid < 256) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint j = 0; j < 32; ++j)
        if (j < cnt && (key[j] & pmask) == prefix)
          atomic_fetch_add_explicit(&hist[(key[j] >> shift) & dm], 1u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      // suffix sums over the bins, highest digit first: thread r < 256 takes digit 255 - r
      uint c = 0, incl = 0;
      if (tid < 256) {
        c = atomic_load_explicit(&hist[255 - tid], memory_order_relaxed);
        incl = simd_prefix_inclusive_sum(c);
        if (lane == 31) sgt[sg] = incl;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < 256) {
        uint off = 0;
        for (uint j = 0; j < sg; ++j) off += sgt[j];
        const uint S = off + incl;
        if (c > 0 && S >= need && S - c < need) { shv[0] = 255 - tid; shv[1] = need - (S - c); }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      prefix |= shv[0] << shift; pmask |= dm << shift; need = shv[1];
      hi = shift;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint tau = prefix, need_eq = need;
    uint gt = 0, eq = 0;
    for (uint j = 0; j < 32; ++j) if (j < cnt) { gt += key[j] > tau; eq += key[j] == tau; }
    uint gx = simd_prefix_exclusive_sum(gt), ex = simd_prefix_exclusive_sum(eq);
    if (lane == 31) { sgt[sg] = gx + gt; seq[sg] = ex + eq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint go = 0, eo = 0;
    for (uint j = 0; j < sg; ++j) { go += sgt[j]; eo += seq[j]; }
    uint gb = go + gx, eb = eo + ex;
    device int* out = sel + t * BTOPK;
    for (uint j = 0; j < 32; ++j) {
      if (j >= cnt) break;
      const uint i = i0 + j;
      if (key[j] > tau) { out[gb + min(eb, need_eq)] = (int)i; ++gb; }
      else if (key[j] == tau) { if (eb < need_eq) out[gb + eb] = (int)i; ++eb; }
    }
    return;
  }
#endif
  uint prefix = 0, pmask = 0, need = BTOPK;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (uint i = tid; i < 256; i += 1024) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = i0; i < i1; ++i) {
      uint key = as_type<uint>(sc[i]);
      if ((key & pmask) == prefix) atomic_fetch_add_explicit(&hist[(key >> shift) & 255u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      uint cum = 0, dsel = 0;
      for (int d = 255; d >= 0; --d) {
        uint hcount = atomic_load_explicit(&hist[d], memory_order_relaxed);
        if (cum + hcount >= need) { dsel = (uint)d; break; }
        cum += hcount;
      }
      shv[0] = dsel; shv[1] = need - cum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix |= shv[0] << shift; pmask |= 255u << shift; need = shv[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint tau = prefix, need_eq = need;
  uint gt = 0, eq = 0;
  for (uint i = i0; i < i1; ++i) {
    uint key = as_type<uint>(sc[i]);
    gt += key > tau; eq += key == tau;
  }
  uint gx = simd_prefix_exclusive_sum(gt), ex = simd_prefix_exclusive_sum(eq);
  if (lane == 31) { sgt[sg] = gx + gt; seq[sg] = ex + eq; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint go = 0, eo = 0;
  for (uint j = 0; j < sg; ++j) { go += sgt[j]; eo += seq[j]; }
  uint gb = go + gx, eb = eo + ex;
  device int* out = sel + t * BTOPK;
  for (uint i = i0; i < i1; ++i) {
    uint key = as_type<uint>(sc[i]);
    if (key > tau) { out[gb + min(eb, need_eq)] = (int)i; ++gb; }
    else if (key == tau) { if (eb < need_eq) out[gb + eb] = (int)i; ++eb; }
  }
}

// ---------------------------------------------------------------- attention: split-K partials (8 q heads per KV head)
#define ATT_ARGS device const bfloat* Q [[buffer(0)]], device const kvt* Kc [[buffer(1)]], \
  device const kvt* Vc [[buffer(2)]], device const int* sel [[buffer(3)]], device float* O [[buffer(4)]], \
  device float* ML [[buffer(5)]], constant StepP& P [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], \
  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
template <int NT> kernel void attn_decode(ATT_ARGS) {
  const uint t = tg / (NKV * NSPLIT), kvh = (tg / NSPLIT) % NKV, split = tg % NSPLIT;
  const uint h = kvh * (NQH / NKV) + sg;
  const int p = P.pos0 + (int)t, nb = (p + 1) / CR;
  const bool sparse = nb > BTOPK;
  const int count = sparse ? BUDGET + (p + 1 - nb * CR) : p + 1;
  const int k0 = split * KS, k1 = min(count, k0 + KS);
  const ulong base = (ulong)kvh * P.maxctx;
  device const int* sl = sel + t * BTOPK;
#if KV8
  // q8_0 rows, two per step: each half of the simdgroup takes every other row and each lane 16 consecutive dims
  // (one 16-byte load per row), then the two halves' softmax states are merged.
  const uint hl = lane % 16, hf = lane / 16;
  float4 q[4], o[4];
  for (int c = 0; c < 4; ++c) {
    for (int j = 0; j < 4; ++j) q[c][j] = float(Q[(t * NQH + h) * HD + hl * 16 + 4 * c + j]) * 0.0625f;
    o[c] = 0.f;
  }
  float m = -INFINITY, l = 0.f;
  for (int i = k0 + (int)hf; i < k1; i += 2) {
    int kp = sparse ? (i < BUDGET ? sl[i / CR] * CR + i % CR : nb * CR + (i - BUDGET)) : i;
    device const uchar* kr = Kc + (base + kp) * KROW;
    device const uchar* vr = Vc + (base + kp) * KROW;
    uint4 kw = *(device const uint4*)(kr + hl * 16), vw = *(device const uint4*)(vr + hl * 16);
    float ks = float(((device const half*)(kr + HD))[hl / 2]), vs = float(((device const half*)(vr + HD))[hl / 2]);
    float a = dot(q[0], float4(as_type<char4>(kw.x))) + dot(q[1], float4(as_type<char4>(kw.y))) +
              dot(q[2], float4(as_type<char4>(kw.z))) + dot(q[3], float4(as_type<char4>(kw.w)));
    a *= ks;
    a += simd_shuffle_xor(a, 1); a += simd_shuffle_xor(a, 2); a += simd_shuffle_xor(a, 4); a += simd_shuffle_xor(a, 8);
    float mn = max(m, a), f = exp(m - mn), e = exp(a - mn);
    l = l * f + e;
    float ed = e * vs;
    o[0] = o[0] * f + ed * float4(as_type<char4>(vw.x));
    o[1] = o[1] * f + ed * float4(as_type<char4>(vw.y));
    o[2] = o[2] * f + ed * float4(as_type<char4>(vw.z));
    o[3] = o[3] * f + ed * float4(as_type<char4>(vw.w));
    m = mn;
  }
  float m2 = simd_shuffle_xor(m, 16), l2 = simd_shuffle_xor(l, 16);
  float M = max(m, m2);
  float f1 = m == -INFINITY ? 0.f : exp(m - M), f2 = m2 == -INFINITY ? 0.f : exp(m2 - M);
  l = l * f1 + l2 * f2;
  for (int c = 0; c < 4; ++c) o[c] = o[c] * f1 + simd_shuffle_xor(o[c], 16) * f2;
  ulong ob = ((ulong)(t * NQH + h) * NSPLIT + split);
  if (hf == 0) for (int c = 0; c < 4; ++c) *(device float4*)(O + ob * HD + hl * 16 + 4 * c) = o[c];
  if (lane == 0) { ML[ob * 2] = M; ML[ob * 2 + 1] = l; }
#elif DX & 0x200000
  // DX & 0x200000: the 8 q-head simdgroups of a threadgroup share the KV head, so its K and V rows are staged in
  // threadgroup memory AB keys at a time (each row loaded once per threadgroup instead of once per simdgroup). The
  // per-key arithmetic (dot product order, simd_sum, online-softmax update) and the key order are unchanged.
  constexpr int AB = 8;
  threadgroup bfloat4 sK[AB][HD / 4], sV[AB][HD / 4];
  const uint tid = sg * 32 + lane;
  float q[8], o[8];
  for (int i = 0; i < 8; ++i) { q[i] = float(Q[(t * NQH + h) * HD + lane * 8 + i]) * 0.0625f; o[i] = 0.f; }
  float m = -INFINITY, l = 0.f;
  for (int i0 = k0; i0 < k1; i0 += AB) {
    const int nv = min(AB, k1 - i0);
    {  // 256 threads: thread tid loads 8 elements (16 bytes) of K and of V for key tid / 32
      const int b = (int)(tid / 32), c = (int)(tid % 32);
      if (b < nv) {
        const int i = i0 + b;
        int kp = sparse ? (i < BUDGET ? sl[i / CR] * CR + i % CR : nb * CR + (i - BUDGET)) : i;
        device const bfloat4* kr = (device const bfloat4*)(Kc + (base + kp) * HD + c * 8);
        device const bfloat4* vr = (device const bfloat4*)(Vc + (base + kp) * HD + c * 8);
        sK[b][c * 2] = kr[0]; sK[b][c * 2 + 1] = kr[1];
        sV[b][c * 2] = vr[0]; sV[b][c * 2 + 1] = vr[1];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int b = 0; b < nv; ++b) {
      const bfloat4 k0v = sK[b][lane * 2], k1v = sK[b][lane * 2 + 1];
      float a = 0.f;
      a = fma(q[0], float(k0v[0]), a); a = fma(q[1], float(k0v[1]), a);
      a = fma(q[2], float(k0v[2]), a); a = fma(q[3], float(k0v[3]), a);
      a = fma(q[4], float(k1v[0]), a); a = fma(q[5], float(k1v[1]), a);
      a = fma(q[6], float(k1v[2]), a); a = fma(q[7], float(k1v[3]), a);
      a = simd_sum(a);
      float mn = max(m, a), f = exp(m - mn), e = exp(a - mn);
      l = l * f + e;
      const bfloat4 v0 = sV[b][lane * 2], v1 = sV[b][lane * 2 + 1];
      for (int j = 0; j < 4; ++j) o[j] = o[j] * f + e * float(v0[j]);
      for (int j = 0; j < 4; ++j) o[4 + j] = o[4 + j] * f + e * float(v1[j]);
      m = mn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  ulong ob = ((ulong)(t * NQH + h) * NSPLIT + split);
  for (int j = 0; j < 8; ++j) O[ob * HD + lane * 8 + j] = o[j];
  if (lane == 0) { ML[ob * 2] = m; ML[ob * 2 + 1] = l; }
#else
  float q[8], o[8];
  for (int i = 0; i < 8; ++i) { q[i] = float(Q[(t * NQH + h) * HD + lane * 8 + i]) * 0.0625f; o[i] = 0.f; }
  float m = -INFINITY, l = 0.f;
  for (int i = k0; i < k1; ++i) {
    int kp = sparse ? (i < BUDGET ? sl[i / CR] * CR + i % CR : nb * CR + (i - BUDGET)) : i;
    device const bfloat* kr = Kc + (base + kp) * HD + lane * 8;
    float a = 0.f;
    for (int j = 0; j < 8; ++j) a = fma(q[j], float(kr[j]), a);
    a = simd_sum(a);
    float mn = max(m, a), f = exp(m - mn), e = exp(a - mn);
    l = l * f + e;
    device const bfloat* vr = Vc + (base + kp) * HD + lane * 8;
    for (int j = 0; j < 8; ++j) o[j] = o[j] * f + e * float(vr[j]);
    m = mn;
  }
  ulong ob = ((ulong)(t * NQH + h) * NSPLIT + split);
  for (int j = 0; j < 8; ++j) O[ob * HD + lane * 8 + j] = o[j];
  if (lane == 0) { ML[ob * 2] = m; ML[ob * 2 + 1] = l; }
#endif
}

#define COMB_ARGS device const float* O [[buffer(0)]], device const float* ML [[buffer(1)]], \
  device const bfloat* qraw [[buffer(2)]], device bfloat* X [[buffer(3)]], \
  uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
template <int NT> kernel void attn_combine(COMB_ARGS) {
  const uint t = tg / NQH, h = tg % NQH;
  const ulong b = (ulong)(t * NQH + h) * NSPLIT;
  float M = -INFINITY;
  for (int s = 0; s < NSPLIT; ++s) M = max(M, ML[(b + s) * 2]);
  float L = 0.f, o = 0.f;
  for (int s = 0; s < NSPLIT; ++s) {
    float m = ML[(b + s) * 2];
    if (m == -INFINITY) continue;
    float f = exp(m - M);
    L += ML[(b + s) * 2 + 1] * f;
    o += O[(b + s) * HD + tid] * f;
  }
  float g = float(qraw[t * QPD + h * (2 * HD) + HD + tid]);
  X[t * (NQH * HD) + h * HD + tid] = bfloat(rb(o / L) * rb(sigm(g)));
}

// ---------------------------------------------------------------- PLE n-gram embedding lookup (layer 1)
struct PleTab { device const uint* w; device const bfloat* s; device const bfloat* b; ulong rows; };
struct PleP {
  ulong mult[3];
  ulong sizes[16];
  ulong offs[16];
  ulong total;
  uint per_head;  // 1: one table per head (mlx-lm layout); 0: equal row shards (mlx-vlm layout)
  uint nshard;
  uint bits;
  int eos;
};
#define PLEE_ARGS device const int* hist [[buffer(0)]], device const PleTab* tabs [[buffer(1)]], \
  device bfloat* emb [[buffer(2)]], constant StepP& P [[buffer(3)]], constant PleP& Q [[buffer(4)]], \
  uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
template <int NT> kernel void ple_embed(PLEE_ARGS) {
  const uint t = tg / 16, h = tg % 16;
  const int p = P.pos0 + (int)t;
  const int eos = Q.eos;
  int t0 = hist[p];
  int t1 = p >= 1 ? hist[p - 1] : eos;
  int t2 = p >= 2 ? hist[p - 2] : eos;
  if (t1 == eos) t2 = eos;
  ulong x = ((ulong)t0 * Q.mult[0]) ^ ((ulong)t1 * Q.mult[1]);
  if (h >= 8) x ^= (ulong)t2 * Q.mult[2];
  ulong id = x % Q.sizes[h];
  uint tab;
  ulong row;
  if (Q.per_head) { tab = h; row = id; }
  else {
    ulong g = Q.offs[h] + id, base = Q.total / Q.nshard, rem = Q.total % Q.nshard;
    if (g < rem * (base + 1)) { tab = (uint)(g / (base + 1)); row = g % (base + 1); }
    else { ulong g2 = g - rem * (base + 1); tab = (uint)(rem + g2 / base); row = g2 % base; }
  }
  PleTab T = tabs[tab];
  const uint wpr = 128 * Q.bits / 32, per = 32 / Q.bits;
  for (int i = 0; i < 4; ++i) {
    uint d = lane * 4 + i;
    uint word = T.w[row * wpr + d / per];
    uint q = (word >> ((d % per) * Q.bits)) & ((1u << Q.bits) - 1u);
    float v = fma(float(T.s[row * 2 + d / 64]), float(q), float(T.b[row * 2 + d / 64]));
    emb[t * HID + h * 128 + d] = bfloat(v);
  }
}

// ---------------------------------------------------------------- PLE gate, norms, dilated short conv, residual add
#define PLEM_ARGS device const bfloat* kraw [[buffer(0)]], device const bfloat* vraw [[buffer(1)]], \
  device bfloat* H [[buffer(2)]], device const float* mk [[buffer(3)]], device const float* mq [[buffer(4)]], \
  device const float* mc [[buffer(5)]], device const float* cw [[buffer(6)]], device const bfloat* cstate [[buffer(7)]], \
  device bfloat* pend [[buffer(8)]], constant StepP& P [[buffer(9)]], device float* ssq [[buffer(10)]], \
  uint tid [[thread_index_in_threadgroup]], \
  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
// sum over each 2048-wide stream (256 threads = 8 simdgroups per stream), result broadcast to all threads
inline float stream_sum(float a, threadgroup float* buf, uint sg, uint lane) {
  a = simd_sum(a);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) buf[sg] = a;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint s0 = (sg / 8) * 8;
  float r = 0.f;
  for (uint i = 0; i < 8; ++i) r += buf[s0 + i];
  return r;
}
template <int NT> kernel void ple_mix(PLEM_ARGS) {
  threadgroup float buf[32];
  const uint c0 = tid * 8, s = c0 / HID;
  for (int t = 0; t < NT; ++t) {
    float k[8], hq[8];
    float ak = 0.f, aq = 0.f;
    for (int i = 0; i < 8; ++i) {
      k[i] = float(kraw[t * HCD + c0 + i]); hq[i] = float(H[t * HCD + c0 + i]);
      ak += k[i] * k[i]; aq += hq[i] * hq[i];
    }
    float rk = rsqrt(stream_sum(ak, buf, sg, lane) / float(HID) + EPS);
    float rq = rsqrt(stream_sum(aq, buf, sg, lane) / float(HID) + EPS);
    float gp = 0.f;
    for (int i = 0; i < 8; ++i) {
      float kn = rb(k[i] * rk * mk[c0 + i]), qn = rb(hq[i] * rq * mq[c0 + i]);
      gp += rb(kn * qn);
    }
    float g = rb(stream_sum(gp, buf, sg, lane));
    g = rb(g / 45.25f);
    float mag = rb(sqrt(rb(max(fabs(g), 9.98377799987793e-07f))));
    g = g > 0.f ? mag : (g < 0.f ? -mag : 0.f);
    float sgate = rb(sigm(g));
    float gv[8], an = 0.f;
    for (int i = 0; i < 8; ++i) {
      gv[i] = rb(sgate * float(vraw[t * HID + (c0 + i) % HID]));
      an += gv[i] * gv[i];
    }
    float rc = rsqrt(stream_sum(an, buf, sg, lane) / float(HID) + EPS);
    float a2 = 0.f;
    for (int i = 0; i < 8; ++i) {
      uint c = c0 + i;
      float nv = rb(gv[i] * rc * mc[c]);
      pend[t * HCD + c] = bfloat(nv);
      float acc = 0.f;
      for (int kk = 0; kk < 4; ++kk) {
        int idx = t + 3 * kk;  // window rows: state[0..8], then this pass's pending rows
        float xv = idx < 9 ? float(cstate[idx * HCD + c]) : (idx - 9 == t ? nv : float(pend[(idx - 9) * HCD + c]));
        acc += cw[c * 4 + kk] * xv;
      }
      float co = silu_b(rb(acc));
      device bfloat* hp = H + t * HCD + c;
      float nh = rb(float(*hp) + rb(gv[i] + co));
      *hp = bfloat(nh);
      a2 += nh * nh;
    }
    a2 = stream_sum(a2, buf, sg, lane);
    if (c0 % HID == 0) ssq[(t * NHC + s) * SSQS] = a2;
  }
}

// ---------------------------------------------------------------- fold accepted tokens into conv states
#define COMMIT_ARGS device bfloat* dconv [[buffer(0)]], device const bfloat* dpend [[buffer(1)]], \
  device bfloat* pconv [[buffer(2)]], device const bfloat* ppend [[buffer(3)]], constant StepP& P [[buffer(4)]], \
  constant uint& nlin [[buffer(5)]], uint gid [[thread_position_in_grid]]
kernel void commit(COMMIT_ARGS) {
  const uint l = gid / CONVD, c = gid % CONVD;
  const int m = P.commit_m;
  if (m <= 0) return;
  if (l < nlin) {
    device bfloat* st = dconv + (ulong)l * (CONVK - 1) * CONVD;
    device const bfloat* pd = dpend + (ulong)l * P.ntmax * CONVD;
    float seq[CONVK - 1 + 8];
    for (int i = 0; i < CONVK - 1; ++i) seq[i] = float(st[i * CONVD + c]);
    for (int i = 0; i < m; ++i) seq[CONVK - 1 + i] = float(pd[i * CONVD + c]);
    for (int i = 0; i < CONVK - 1; ++i) st[i * CONVD + c] = bfloat(seq[m + i]);
  } else if (l == nlin) {
    for (uint cc = c; cc < HCD; cc += CONVD) {
      float seq[9 + 8];
      for (int i = 0; i < 9; ++i) seq[i] = float(pconv[i * HCD + cc]);
      for (int i = 0; i < m; ++i) seq[9 + i] = float(ppend[i * HCD + cc]);
      for (int i = 0; i < 9; ++i) pconv[i * HCD + cc] = bfloat(seq[m + i]);
    }
  }
}

// ---------------------------------------------------------------- lm_head + per-threadgroup argmax
#define LMH_ARGS device const bfloat* X [[buffer(0)]], device const uint* W [[buffer(1)]], \
  device const bfloat* S [[buffer(2)]], device const bfloat* B [[buffer(3)]], device float2* part [[buffer(4)]], \
  device float* logits [[buffer(5)]], constant StepP& P [[buffer(6)]], constant uint& vocab [[buffer(7)]], \
  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
  uint lane [[thread_index_in_simdgroup]], uint ntg [[threadgroups_per_grid]]
template <int BITS, int NT> kernel void lm_head(LMH_ARGS) {
  constexpr uint RS = (DX & 0x800000) ? 8 : 4;  // rows per simdgroup (8: one tile)
  const uint row = (tg * NSG + sg) * RS;
  const uint wpr = HID * BITS / 32, G = HID / 64;
  const uint nvalid = row < vocab ? min(RS, vocab - row) : 1;
  XPlain xl{X, HID};
  if (DX & 0x800000) {
    // a lane owns rows sn, sn + 1 of token sm: its best of the two, then the best of the 4 lanes of that token
    // (lanes ^1, ^8), ties to the lower row as in the scalar path
    threadgroup float2 best[NSG][8];
    float2 mine[2] = {float2(-INFINITY, 0.f), float2(-INFINITY, 0.f)};
    const ushort qid = lane / 4, sm = (qid & 4) + (lane / 2) % 4;
    if (row < vocab)
      mv_tile<BITS, NT, 8, XPlain, false>(W + row * wpr, S + row * G, B + row * G, W, S, B, wpr, G, HID, nvalid, xl,
                                          lane, 32, NT, [&](uint r, uint t, float y, float) {
                                            if (r >= nvalid || row + r >= vocab) return;
                                            float v = rb(y);
                                            if (P.write_logits) logits[(ulong)t * vocab + row + r] = v;
                                            if (v > mine[r & 1].x) mine[r & 1] = float2(v, float(row + r));
                                          });
    float2 b = mine[1].x > mine[0].x ? mine[1] : mine[0];
    for (ushort m : {(ushort)1, (ushort)8}) {
      float2 o = float2(simd_shuffle_xor(b.x, m), simd_shuffle_xor(b.y, m));
      if (o.x > b.x || (o.x == b.x && o.y < b.y)) b = o;
    }
    if (sm < (uint)NT && (lane & 9) == 0) best[sg][sm] = b;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < (uint)NT) {
      float2 c = best[0][lane];
      for (int j = 1; j < NSG; ++j) if (best[j][lane].x > c.x) c = best[j][lane];
      part[lane * ntg + tg] = c;
    }
    return;
  }
  float acc[4][NT];
  zero(acc);
  if (row < vocab) mv<BITS, NT, 4>(W + row * wpr, S + row * G, B + row * G, wpr, G, HID, nvalid, xl, acc, lane, 32);
  ssum(acc);
  threadgroup float2 best[NSG][8];
  if (lane == 0) {
    for (int t = 0; t < NT; ++t) {
      float bv = -INFINITY, bi = 0.f;
      // the reference head emits bf16 logits and takes the first maximum
      for (uint r = 0; r < nvalid && row + r < vocab; ++r) {
        float v = rb(acc[r][t]);
        if (P.write_logits) logits[(ulong)t * vocab + row + r] = v;
        if (v > bv) { bv = v; bi = float(row + r); }
      }
      best[sg][t] = float2(bv, bi);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane < (uint)NT) {
    float2 b = best[0][lane];
    for (int j = 1; j < NSG; ++j) if (best[j][lane].x > b.x) b = best[j][lane];
    part[lane * ntg + tg] = b;
  }
}

#define ARGMAX_ARGS device const float2* part [[buffer(0)]], device int* out [[buffer(1)]], \
  constant uint& ntg [[buffer(2)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
kernel void argmax_final(ARGMAX_ARGS) {
  float bv = -INFINITY, bi = 3.0e38f;
  for (uint i = tid; i < ntg; i += 1024) {
    float2 v = part[tg * ntg + i];
    if (v.x > bv || (v.x == bv && v.y < bi)) { bv = v.x; bi = v.y; }
  }
  threadgroup float2 sb[32];
  float m = simd_max(bv);
  float mi = simd_min(bv == m ? bi : 3.0e38f);
  if (lane == 0) sb[sg] = float2(m, mi);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float2 v = sb[lane];
    float m2 = simd_max(v.x);
    float i2 = simd_min(v.x == m2 ? v.y : 3.0e38f);
    if (lane == 0) out[tg] = i2 < 2.0e9f ? (int)i2 : 0;  // no row has a maximum: logits that are not numbers
  }
}

#if FHEAD
// fast mode, approximate head (engine.mm fhead, --fast-head): lm_headq (lm_head on an FHB-bit copy of the head made
// at load) scores every vocab row; head_rescore then takes, per token row, the ids whose approximate logit is within
// delta of the approximate maximum (at most FHCAP; delta halves until they fit), computes their exact logits with
// the same mv arithmetic as lm_head (so the same values), and picks the first maximum among them. The result equals
// the exact argmax unless the exact winner's approximate logit falls more than delta below the approximate maximum.
// With write_logits the row gets the approximate logits, the candidates' exact ones on top.
#define FHCAP 1024
kernel void head_rescore(device const bfloat* X [[buffer(0)]], device const uint* W [[buffer(1)]],
                         device const bfloat* S [[buffer(2)]], device const bfloat* B [[buffer(3)]],
                         device const float2* part [[buffer(4)]], device const float* alog [[buffer(5)]],
                         device float* logits [[buffer(6)]], constant StepP& P [[buffer(7)]], constant uint& ntg [[buffer(8)]],
                         constant float& delta [[buffer(9)]], device int* out [[buffer(10)]], device atomic_uint* stats [[buffer(11)]], constant uint& vocab [[buffer(12)]],
                         uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint t = tg;
  threadgroup float red[32];
  threadgroup int cand[FHCAP];
  threadgroup float cval[FHCAP];
  threadgroup atomic_uint nc;
  threadgroup float thr_s, mx_s;
  float m = -INFINITY;
  for (uint i = tid; i < ntg; i += 1024) m = max(m, part[t * ntg + i].x);
  m = simd_max(m);
  if (lane == 0) red[sg] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float v = simd_max(red[lane]);
    if (lane == 0) { mx_s = v; thr_s = v - delta; }
  }
  device const float* r = alog + (ulong)t * vocab;
  uint n = 0;
  for (int tr = 0; tr < 6; ++tr) {
    if (tid == 0) atomic_store_explicit(&nc, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float thr = thr_s;
    for (uint i = tid; i < vocab; i += 1024)
      if (r[i] >= thr) {
        uint k = atomic_fetch_add_explicit(&nc, 1u, memory_order_relaxed);
        if (k < FHCAP) cand[k] = (int)i;
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    n = atomic_load_explicit(&nc, memory_order_relaxed);
    if (n <= FHCAP) break;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) thr_s = mx_s - (mx_s - thr_s) * 0.5f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) {
    atomic_fetch_add_explicit(&stats[0], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&stats[1], min(n, (uint)FHCAP), memory_order_relaxed);
    if (n > FHCAP) atomic_fetch_add_explicit(&stats[2], 1u, memory_order_relaxed);
  }
  n = min(n, (uint)FHCAP);
  const uint wpr = HID * MODEL_BITS / 32, G = HID / 64;
  XPlain xl{X + (ulong)t * HID, HID};
  for (uint c = sg; c < n; c += 32) {
    const uint id = (uint)cand[c];
    float acc[4][1];
    zero(acc);
    mv<MODEL_BITS, 1, 4>(W + id * wpr, S + id * G, B + id * G, wpr, G, HID, 1, xl, acc, lane, 32);
    ssum(acc);
    if (lane == 0) cval[c] = rb(acc[0][0]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float bv = -INFINITY; int bi = 0x7fffffff;
    for (uint c = lane; c < n; c += 32) {
      const float v = cval[c]; const int id = cand[c];
      if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    const float m2 = simd_max(bv);
    const int i2 = simd_min(bv == m2 ? bi : 0x7fffffff);
    if (lane == 0) out[t] = i2 == 0x7fffffff ? 0 : i2;  // no candidate: logits that are not numbers
  }
  if (P.write_logits) {
    device float* lo = logits + (ulong)t * vocab;
    for (uint i = tid; i < vocab; i += 1024) lo[i] = r[i];
    threadgroup_barrier(mem_flags::mem_device);
    for (uint c = tid; c < n; c += 1024) lo[cand[c]] = cval[c];
  }
}
#if ERYTH_TILE  // certified head (--fast-head 2): exact but every vocab row is a candidate in practice
// Certified head (engine.mm fhead 2, exact): the same pre-head, but the candidate set is derived from a bound
// instead of a delta. For vocab row i, the exact logit before rounding, e_i = x . W_i, and the pre-head's a_i = x . Wq_i
// differ by x . (W_i - Wq_i) plus both dot products' float rounding; cerr[i] (fhead_build, float64, rounded up)
// = ||W_i - Wq_i||_2 + 3e-4 * (||W_i||_abs + ||Wq_i||_abs), where ||.||_abs is the 2-norm of the per-element sums
// |s q| + |b| of the affine form the kernels evaluate, so |e_i - a_i| <= ||x||_2 cerr[i] (Cauchy-Schwarz; 3e-4 is
// 2.5x the float32 bound n u = 2048 * 2^-24 for a 2048-term sum). a_i itself is stored rounded to bfloat16
// (relative error <= 2^-9, allowed 2^-8). So e_i lies in [L_i, U_i] with L_i = a_i - nx cerr_i - |a_i|/256,
// U_i = a_i + nx cerr_i + |a_i|/256, nx = 1.001 ||x||_2. With T = max_i L_i, every id outside the candidate set
// {i : U_i >= T - (|T| + 1)/64} has e_i < e_j - (|e_j| + 1)/64 for some j, so after bfloat16 rounding of the final
// logits (relative 2^-9 each) its logit is strictly below row j's: it can be neither the maximum nor tied with it.
// The candidates' exact logits are computed with lm_head's own mv arithmetic and the first maximum is taken, as
// argmax_final does, so the token equals the exact head's token for every input. There is no candidate cap (device
// scratch of vocab entries per row): a wide set only costs time.
kernel void head_cert(device const bfloat* X [[buffer(0)]], device const uint* W [[buffer(1)]],
                      device const bfloat* S [[buffer(2)]], device const bfloat* B [[buffer(3)]],
                      device const float* alog [[buffer(4)]], device float* logits [[buffer(5)]],
                      constant StepP& P [[buffer(6)]], device int* out [[buffer(7)]], device atomic_uint* stats [[buffer(8)]],
                      constant uint& vocab [[buffer(9)]], device const float* cerr [[buffer(10)]],
                      device int* cand [[buffer(11)]], device float* cval [[buffer(12)]],
                      uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint t = tg;
  threadgroup float red[32];
  threadgroup float nx_s, T_s;
  threadgroup atomic_uint nc;
  float q = 0.f;
  for (uint k = tid; k < HID; k += 1024) { const float v = float(X[(ulong)t * HID + k]); q = fma(v, v, q); }
  q = simd_sum(q);
  if (lane == 0) red[sg] = q;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    const float v = simd_sum(red[lane]);
    if (lane == 0) { nx_s = sqrt(v) * 1.001f + 1e-6f; atomic_store_explicit(&nc, 0u, memory_order_relaxed); }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float nx = nx_s;
  device const float* r = alog + (ulong)t * vocab;
  float L = -INFINITY;
  for (uint i = tid; i < vocab; i += 1024) { const float a = r[i]; L = max(L, a - nx * cerr[i] - fabs(a) * 0.00390625f); }
  L = simd_max(L);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) red[sg] = L;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    const float v = simd_max(red[lane]);
    if (lane == 0) T_s = v - (fabs(v) + 1.f) * 0.015625f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float T = T_s;
  device int* cd = cand + (ulong)t * vocab;
  device float* cv = cval + (ulong)t * vocab;
  for (uint i = tid; i < vocab; i += 1024) {
    const float a = r[i];
    if (a + nx * cerr[i] + fabs(a) * 0.00390625f >= T) cd[atomic_fetch_add_explicit(&nc, 1u, memory_order_relaxed)] = (int)i;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  const uint n = atomic_load_explicit(&nc, memory_order_relaxed);
  if (tid == 0) {
    atomic_fetch_add_explicit(&stats[0], 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&stats[1], n, memory_order_relaxed);
    atomic_fetch_max_explicit(&stats[3], n, memory_order_relaxed);
  }
  const uint wpr = HID * MODEL_BITS / 32, G = HID / 64;
  XPlain xl{X + (ulong)t * HID, HID};
  for (uint c = sg; c < n; c += 32) {
    const uint id = (uint)cd[c];
    float acc[4][1];
    zero(acc);
    mv<MODEL_BITS, 1, 4>(W + id * wpr, S + id * G, B + id * G, wpr, G, HID, 1, xl, acc, lane, 32);
    ssum(acc);
    if (lane == 0) cv[c] = rb(acc[0][0]);
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  float bv = -INFINITY; int bi = 0x7fffffff;
  for (uint c = tid; c < n; c += 1024) {
    const float v = cv[c]; const int id = cd[c];
    if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
  }
  const float m1 = simd_max(bv);
  const int i1 = simd_min(bv == m1 ? bi : 0x7fffffff);
  threadgroup float rv[32];
  threadgroup int ri[32];
  if (lane == 0) { rv[sg] = m1; ri[sg] = i1; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    const float v = rv[lane]; const int id = ri[lane];
    const float m2 = simd_max(v);
    const int i2 = simd_min(v == m2 ? id : 0x7fffffff);
    if (lane == 0) out[t] = i2 == 0x7fffffff ? 0 : i2;
  }
  if (P.write_logits) {  // the candidates' logits are exact, the others the pre-head's (callers needing all exact
    device float* lo = logits + (ulong)t * vocab;  // logits do not use the certified head)
    for (uint i = tid; i < vocab; i += 1024) lo[i] = r[i];
    threadgroup_barrier(mem_flags::mem_device);
    for (uint c = tid; c < n; c += 1024) lo[cd[c]] = cv[c];
  }
}
#endif  // ERYTH_TILE (certified head)
#endif

// fast mode (engine.mm encode_verify_p, QW_FASTHEAD=1): argmax of each fp32 logits row written by the batched head
// (qmm_f), first maximum as argmax_final; one threadgroup of 1024 per row
kernel void argmax_rows(device const float* lg [[buffer(0)]], device int* out [[buffer(1)]], constant uint& vocab [[buffer(2)]],
                        uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  device const float* r = lg + (ulong)tg * vocab;
  float bv = -INFINITY, bi = 3.0e38f;
  for (uint i = tid; i < vocab; i += 1024) { float v = r[i]; if (v > bv) { bv = v; bi = float(i); } }
  threadgroup float2 sb[32];
  float m = simd_max(bv);
  float mi = simd_min(bv == m ? bi : 3.0e38f);
  if (lane == 0) sb[sg] = float2(m, mi);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float2 v = sb[lane];
    float m2 = simd_max(v.x);
    float i2 = simd_min(v.x == m2 ? v.y : 3.0e38f);
    if (lane == 0) out[tg] = i2 < 2.0e9f ? (int)i2 : 0;  // no row has a maximum: logits that are not numbers
  }
}

kernel void null_k() {}  // QW_NULLK timing experiments

// ---------------------------------------------------------------- bandwidth probe (sum of uint4)
kernel void bw_probe(device const uint4* a [[buffer(0)]], device uint* out [[buffer(1)]], constant uint& n [[buffer(2)]],
                     uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
  uint4 acc = 0;
  for (uint i = gid; i < n; i += gsz) acc ^= a[i];
  if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x9e3779b9u) out[0] = 1;
}

// ================================================================ batched prefill (many tokens per pass)
// Quantized matmul on simdgroup matrices: Y[m][n] = sum_k X[m][k] W[n][k]. Tiles BM tokens x 64 rows x 32 k,
// 4 simdgroups. Weights are dequantized to fp32 in threadgroup memory (w = s*q + b, the same affine as decode),
// activations are converted from bf16 exactly, products accumulate in fp32. Only the summation order differs from
// the decode matvec, so outputs agree to fp32 rounding before the bf16 rounding that both apply.
// XM (input): 0 bf16 rows; 1 hyper-connection norm of H, rb(H * rinv[t,stream] * mult[k]); 2 hc mix,
//   silu(rb(proj * 0.25)) from fp32 proj rows.
// EM (output): 0 bf16 rb(acc); 1 fp32 rb(acc); 2 SwiGLU: the tile's 64 rows are 32 gate + 32 up rows, out
//   rb(silu(rb(g)) * rb(u)).
// GR 1: grouped by expert; the tile table gives (expert, list start, count); x row = list[i] / xdiv, y row = list[i].
// DENSE 1: W is bf16 [N][K] (the router).
struct QP {
  ulong ew, es;          // per-expert stride: uint32 words of W, bf16 elements of S/B
  uint M, N, K, ldx, ldy;
  uint xmul, xadd, ymul, yadd, xdiv;
  uint ks;               // K slices (grid z); > 1: fp32 partials to Y[z][m][n], summed by ksum_p
};
#define QMM_ARGS device const bfloat* X [[buffer(0)]], device const uint* W [[buffer(1)]], \
  device const bfloat* S [[buffer(2)]], device const bfloat* B [[buffer(3)]], device const uint* W2 [[buffer(4)]], \
  device const bfloat* S2 [[buffer(5)]], device const bfloat* B2 [[buffer(6)]], device bfloat* Y [[buffer(7)]], \
  constant QP& Q [[buffer(8)]], device const float* rinv [[buffer(9)]], device const float* mult [[buffer(10)]], \
  device const int* list [[buffer(11)]], device const uint4* tiles [[buffer(12)]], device const uint* targs [[buffer(13)]], \
  uint3 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
  uint sg [[simdgroup_index_in_threadgroup]]
#ifndef QBK
#define QBK 32
#endif
template <int BITS, int XM, int EM, int GR, int DENSE, int BM>
kernel void qmm(QMM_ARGS) {
  // tiles in half (bf16 activations convert exactly within half's range; dequantized weights round to 11 bits),
  // fp32 accumulation. X tile row-major [BM][BK], W tile k-major [BK][BN] so neither fragment load transposes.
  constexpr int BN = 64, BK = QBK, LDX = BK + 8, LDW = BN + 8, WPT = BK / 2;
  constexpr int SM = (BM * LDX + BK * LDW) > (BM * 64) ? (BM * LDX + BK * LDW) : (BM * 64);
  threadgroup half smem[SM];
  threadgroup half* Xs = smem;
  threadgroup half* Ws = smem + BM * LDX;
  const uint n0 = tgp.x * (EM == 2 ? BN / 2 : BN);
  uint m0, mcount;
  ulong ew = 0, es = 0;
  if (GR) {
    if (tgp.y >= targs[1]) return;  // the grid covers the worst case; the tile count comes from moe_group_p
    uint4 tl = tiles[tgp.y];
    m0 = tl.y; mcount = tl.z; ew = (ulong)tl.x * Q.ew; es = (ulong)tl.x * Q.es;
  } else {
    m0 = tgp.y * BM;
    if (m0 >= Q.M) return;
    mcount = min((uint)BM, Q.M - m0);
  }
  const uint K = Q.K;
  constexpr int EPT = BM * BK / 128, TPR = BK / EPT;
  const uint xr = tid / TPR, xc = (tid % TPR) * EPT;
  const bool xvalid = xr < mcount;
  uint xrow = 0;
  if (xvalid) xrow = GR ? (uint)list[m0 + xr] / Q.xdiv : (m0 + xr) * Q.xmul + Q.xadd;
  const uint wr = tid / 2, wc = (tid % 2) * WPT;
  uint wn;
  device const uint* Wp; device const bfloat* Sp; device const bfloat* Bp;
  if (EM >= 2) {  // two matrices: tile rows 0..31 from W, 32..63 from W2 (same row indices)
    wn = min(n0 + (wr & 31), Q.N - 1);
    if (wr < 32) { Wp = W; Sp = S; Bp = B; } else { Wp = W2; Sp = S2; Bp = B2; }
  } else {
    wn = min(n0 + wr, Q.N - 1);
    Wp = W; Sp = S; Bp = B;
  }
  const uint wpr = K * BITS / 32, G = K / 64;
  Wp += ew + (ulong)wn * wpr; Sp += es + (ulong)wn * G; Bp += es + (ulong)wn * G;
  device const bfloat* Wd = (device const bfloat*)W + (ulong)wn * K;

  constexpr int SGM = BM / 32, SGN = 4 / SGM, CW = BN / SGN, FN = CW / 8;
  const uint sm = sg / SGN, sn = sg % SGN;
  simdgroup_float8x8 acc[4][FN];
  for (int i = 0; i < 4; ++i) for (int j = 0; j < FN; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);

  float xv[EPT], wv[WPT];
  auto load = [&](uint k0) {
    if (xvalid) {
      const uint kk = k0 + xc;
      if (XM == 2) {
        device const float4* p = (device const float4*)((device const float*)X + (ulong)xrow * Q.ldx + kk);
        for (int i = 0; i < EPT / 4; ++i) {
          float4 v = p[i];
          xv[4 * i] = silu_b(rb(v.x * 0.25f)); xv[4 * i + 1] = silu_b(rb(v.y * 0.25f));
          xv[4 * i + 2] = silu_b(rb(v.z * 0.25f)); xv[4 * i + 3] = silu_b(rb(v.w * 0.25f));
        }
      } else {
        device const uint4* p = (device const uint4*)(X + (ulong)xrow * Q.ldx + kk);
        for (int i = 0; i < EPT / 8; ++i) {
          uint4 v = p[i];
          uint w4[4] = {v.x, v.y, v.z, v.w};
          for (int j = 0; j < 4; ++j) {
            xv[8 * i + 2 * j] = as_type<float>(w4[j] << 16);
            xv[8 * i + 2 * j + 1] = as_type<float>(w4[j] & 0xffff0000u);
          }
        }
        if (XM == 1) {
          const float r = rinv[xrow * 4 + kk / HID];
          for (int i = 0; i < EPT; ++i) xv[i] = rb(xv[i] * r * mult[kk + i]);
        }
      }
    } else {
      for (int i = 0; i < EPT; ++i) xv[i] = 0.f;
    }
    const uint kk = k0 + wc;
    if (DENSE) {  // bf16 router rows may be only 2-byte aligned in the file
      for (int i = 0; i < WPT; ++i) wv[i] = float(Wd[kk + i]);
    } else {
      const float s = float(Sp[kk / 64]), b = float(Bp[kk / 64]);  // WPT <= 32 never crosses a group of 64
      for (int g = 0; g < WPT / 16; ++g) {
        uint q[BITS / 2];
        ldw<BITS>(Wp + (kk + 16 * g) * BITS / 32, q);
        for (int i = 0; i < 16; ++i) {
          uint v = BITS == 4 ? (q[i / 8] >> (4 * (i % 8))) & 15u : (q[i / 4] >> (8 * (i % 4))) & 255u;
          wv[16 * g + i] = fma(s, float(v), b);
        }
      }
    }
  };
  const uint kb = tgp.z * (K / Q.ks), ke = kb + K / Q.ks;
  load(kb);
  for (uint k0 = kb; k0 < ke; k0 += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < EPT; i += 4)
      *(threadgroup half4*)(Xs + xr * LDX + xc + i) =
          half4(clamp(float4(xv[i], xv[i + 1], xv[i + 2], xv[i + 3]), -65504.f, 65504.f));
    for (int i = 0; i < WPT; ++i) Ws[(wc + i) * LDW + wr] = half(wv[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 + BK < ke) load(k0 + BK);
    for (int ks = 0; ks < BK; ks += 8) {
      simdgroup_half8x8 a[4], b[FN];
      for (int i = 0; i < 4; ++i) simdgroup_load(a[i], Xs + (sm * 32 + i * 8) * LDX + ks, LDX);
      for (int j = 0; j < FN; ++j) simdgroup_load(b[j], Ws + ks * LDW + sn * CW + j * 8, LDW);
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < FN; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }
  }
  // epilogue straight from the fragments: lane holds (fm, fn) and (fm, fn + 1) of every 8x8 block
  const uint lane = tid % 32, qid = lane / 4;
  const uint fm = (qid & 4) + ((lane / 2) % 4), fn = (qid & 2) * 2 + (lane % 2) * 2;
  if (EM == 2) {
    // gate columns live in sn halves 0..SGN/2-1, up columns in SGN/2..SGN-1: exchange through threadgroup memory
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* Cs = (threadgroup float*)smem;  // BM x 32 floats of up values
    if (sn * CW >= 32)
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < FN; ++j) {
          auto e = acc[i][j].thread_elements();
          uint r = sm * 32 + i * 8 + fm, c = sn * CW + j * 8 + fn - 32;
          Cs[r * 32 + c] = e[0]; Cs[r * 32 + c + 1] = e[1];
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sn * CW < 32)
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < FN; ++j) {
          auto e = acc[i][j].thread_elements();
          uint r = sm * 32 + i * 8 + fm, c = sn * CW + j * 8 + fn;
          if (r >= mcount) continue;
          const uint yrow = GR ? (uint)list[m0 + r] : (m0 + r) * Q.ymul + Q.yadd;
          for (int h = 0; h < 2; ++h) {
            if (n0 + c + h >= Q.N) continue;
            float g = rb(e[h]), u = rb(Cs[r * 32 + c + h]);
            Y[(ulong)yrow * Q.ldy + n0 + c + h] = bfloat(rb(silu_b(g) * u));
          }
        }
  } else if (Q.ks > 1) {
    device float* Pz = (device float*)Y + (ulong)tgp.z * Q.M * Q.N;
    for (int i = 0; i < 4; ++i) {
      const uint r = sm * 32 + i * 8 + fm;
      if (r >= mcount) continue;
      for (int j = 0; j < FN; ++j) {
        auto e = acc[i][j].thread_elements();
        const uint c = sn * CW + j * 8 + fn;
        for (int h = 0; h < 2; ++h)
          if (n0 + c + h < Q.N) Pz[(ulong)(m0 + r) * Q.N + n0 + c + h] = e[h];
      }
    }
  } else {
    for (int i = 0; i < 4; ++i) {
      const uint r = sm * 32 + i * 8 + fm;
      if (r >= mcount) continue;
      const uint yrow = GR ? (uint)list[m0 + r] : (m0 + r) * Q.ymul + Q.yadd;
      for (int j = 0; j < FN; ++j) {
        auto e = acc[i][j].thread_elements();
        const uint c = sn * CW + j * 8 + fn;
        // EM 3 (two matrices, 32 rows each): output columns n0 + c for W, n0 + 32 + c' for W2 = same layout
        const uint ncap = EM == 3 ? 2 * Q.N : Q.N;
        for (int h = 0; h < 2; ++h) {
          if (n0 + c + h >= ncap) continue;
          if (EM == 1) ((device float*)Y)[(ulong)yrow * Q.ldy + n0 + c + h] = rb(e[h]);
          else Y[(ulong)yrow * Q.ldy + n0 + c + h] = bfloat(e[h]);
        }
      }
    }
  }
}

#if NAX
// qmm on the neural accelerators. Same tiles, loads (dequantized weights and converted activations in half) and
// epilogue math as qmm above; the K steps run as one matmul2d over the four simdgroups on threadgroup tensors
// (ping-pong tiles, one barrier per step), and the accumulators reach the epilogue through threadgroup memory at the
// coordinates the tensor op reports, so no fragment layout is assumed (a guessed layout is what broke other
// engines on M4). Structure after m4_matmul.metal in filliptm/qwen4-35b-a3b-metal-inference metal4_engine (MIT).
#ifndef NBK
#define NBK 32
#endif
#ifndef NAXRELAX
#define NAXRELAX false
#endif
template <int BITS, int XM, int EM, int GR, int DENSE, int BM>
kernel void qmmn(QMM_ARGS) {
  constexpr int BN = 64, BK = NBK, WPT = BK / 2;
  constexpr int TA = BM * BK, TB = BN * BK;  // halves per activation / weight tile
  constexpr int SM = 2 * (TA + TB) > 2 * BM * BN ? 2 * (TA + TB) : 2 * BM * BN;  // epilogue: BM x BN floats
  threadgroup half smem[SM];
  const uint n0 = tgp.x * (EM == 2 ? BN / 2 : BN);
  uint m0, mcount;
  ulong ew = 0, es = 0;
  if (GR) {
    if (tgp.y >= targs[1]) return;
    uint4 tl = tiles[tgp.y];
    m0 = tl.y; mcount = tl.z; ew = (ulong)tl.x * Q.ew; es = (ulong)tl.x * Q.es;
  } else {
    m0 = tgp.y * BM;
    if (m0 >= Q.M) return;
    mcount = min((uint)BM, Q.M - m0);
  }
  const uint K = Q.K;
  constexpr int EPT = BM * BK / 128, TPR = BK / EPT;
  const uint xr = tid / TPR, xc = (tid % TPR) * EPT;
  const bool xvalid = xr < mcount;
  uint xrow = 0;
  if (xvalid) xrow = GR ? (uint)list[m0 + xr] / Q.xdiv : (m0 + xr) * Q.xmul + Q.xadd;
  const uint wr = tid / 2, wc = (tid % 2) * WPT;
  uint wn;
  device const uint* Wp; device const bfloat* Sp; device const bfloat* Bp;
  if (EM >= 2) {
    wn = min(n0 + (wr & 31), Q.N - 1);
    if (wr < 32) { Wp = W; Sp = S; Bp = B; } else { Wp = W2; Sp = S2; Bp = B2; }
  } else {
    wn = min(n0 + wr, Q.N - 1);
    Wp = W; Sp = S; Bp = B;
  }
  const uint wpr = K * BITS / 32, G = K / 64;
  Wp += ew + (ulong)wn * wpr; Sp += es + (ulong)wn * G; Bp += es + (ulong)wn * G;
  device const bfloat* Wd = (device const bfloat*)W + (ulong)wn * K;

  float xv[EPT], wv[WPT];
  auto load = [&](uint k0) {
    if (xvalid) {
      const uint kk = k0 + xc;
      if (XM == 2) {
        device const float4* p = (device const float4*)((device const float*)X + (ulong)xrow * Q.ldx + kk);
        for (int i = 0; i < EPT / 4; ++i) {
          float4 v = p[i];
          xv[4 * i] = silu_b(rb(v.x * 0.25f)); xv[4 * i + 1] = silu_b(rb(v.y * 0.25f));
          xv[4 * i + 2] = silu_b(rb(v.z * 0.25f)); xv[4 * i + 3] = silu_b(rb(v.w * 0.25f));
        }
      } else {
        device const uint4* p = (device const uint4*)(X + (ulong)xrow * Q.ldx + kk);
        for (int i = 0; i < EPT / 8; ++i) {
          uint4 v = p[i];
          uint w4[4] = {v.x, v.y, v.z, v.w};
          for (int j = 0; j < 4; ++j) {
            xv[8 * i + 2 * j] = as_type<float>(w4[j] << 16);
            xv[8 * i + 2 * j + 1] = as_type<float>(w4[j] & 0xffff0000u);
          }
        }
        if (XM == 1) {
          const float r = rinv[xrow * 4 + kk / HID];
          for (int i = 0; i < EPT; ++i) xv[i] = rb(xv[i] * r * mult[kk + i]);
        }
      }
    } else {
      for (int i = 0; i < EPT; ++i) xv[i] = 0.f;
    }
    const uint kk = k0 + wc;
    if (DENSE) {
      for (int i = 0; i < WPT; ++i) wv[i] = float(Wd[kk + i]);
    } else {
      const float s = float(Sp[kk / 64]), b = float(Bp[kk / 64]);
      for (int g = 0; g < WPT / 16; ++g) {
        uint q[BITS / 2];
        ldw<BITS>(Wp + (kk + 16 * g) * BITS / 32, q);
        for (int i = 0; i < 16; ++i) {
          uint v = BITS == 4 ? (q[i / 8] >> (4 * (i % 8))) & 15u : (q[i / 4] >> (8 * (i % 4))) & 255u;
          wv[16 * g + i] = fma(s, float(v), b);
        }
      }
    }
  };
  // both tiles k-innermost: activations [BM][BK], weights [BN][BK] (the right operand transposed)
  auto stage = [&](threadgroup half* Xs, threadgroup half* Ws) {
    for (int i = 0; i < EPT; i += 4)
      *(threadgroup half4*)(Xs + xr * BK + xc + i) =
          half4(clamp(float4(xv[i], xv[i + 1], xv[i + 2], xv[i + 3]), -65504.f, 65504.f));
    for (int i = 0; i < WPT; i += 4)
      *(threadgroup half4*)(Ws + wr * BK + wc + i) = half4(wv[i], wv[i + 1], wv[i + 2], wv[i + 3]);
  };
  using tA_t = tensor<threadgroup half, extents<int32_t, BK, BM>, tensor_inline>;
  using tB_t = tensor<threadgroup half, extents<int32_t, BK, BN>, tensor_inline>;
  tA_t tA0(smem, extents<int32_t, BK, BM>()), tA1(smem + TA + TB, extents<int32_t, BK, BM>());
  tB_t tB0(smem + TA, extents<int32_t, BK, BN>()), tB1(smem + 2 * TA + TB, extents<int32_t, BK, BN>());
  constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, NAXRELAX, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto cT = op.template get_destination_cooperative_tensor<tA_t, tB_t, float>();
#pragma clang loop unroll(full)
  for (uint16_t i = 0; i < cT.get_capacity(); ++i)
    if (cT.is_valid_element(i)) cT[i] = 0.f;

  const uint kb = tgp.z * (K / Q.ks), ke = kb + K / Q.ks;
  load(kb);
  stage(smem, smem + TA);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint it = 0;
  for (uint k0 = kb; k0 < ke; k0 += BK, ++it) {
    const bool more = k0 + BK < ke;
    if (more) load(k0 + BK);  // device reads overlap the matmul
    if (it & 1) op.run(tA1, tB1, cT); else op.run(tA0, tB0, cT);
    // the other tile pair was last read by the previous step's run, which every thread finished before the barrier
    if (more) {
      threadgroup half* nb = smem + ((it + 1) & 1) * (TA + TB);
      stage(nb, nb + TA);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float* Cs = (threadgroup float*)smem;  // [BM][BN]
#pragma clang loop unroll(full)
  for (uint16_t i = 0; i < cT.get_capacity(); ++i)
    if (cT.is_valid_element(i)) {
      auto idx = cT.get_multidimensional_index(i);  // (column n, row m)
      Cs[idx[1] * BN + idx[0]] = cT[i];
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (EM == 2) {  // tile columns 0..31 gate, 32..63 up, both for output columns n0..n0+31
    for (uint e = tid; e < BM * 32; e += 128) {
      const uint r = e / 32, c = e % 32;
      if (r >= mcount || n0 + c >= Q.N) continue;
      const uint yrow = GR ? (uint)list[m0 + r] : (m0 + r) * Q.ymul + Q.yadd;
      float g = rb(Cs[r * BN + c]), u = rb(Cs[r * BN + 32 + c]);
      Y[(ulong)yrow * Q.ldy + n0 + c] = bfloat(rb(silu_b(g) * u));
    }
  } else if (Q.ks > 1) {
    device float* Pz = (device float*)Y + (ulong)tgp.z * Q.M * Q.N;
    for (uint e = tid; e < BM * BN; e += 128) {
      const uint r = e / BN, c = e % BN;
      if (r < mcount && n0 + c < Q.N) Pz[(ulong)(m0 + r) * Q.N + n0 + c] = Cs[e];
    }
  } else {
    const uint ncap = EM == 3 ? 2 * Q.N : Q.N;
    for (uint e = tid; e < BM * BN; e += 128) {
      const uint r = e / BN, c = e % BN;
      if (r >= mcount || n0 + c >= ncap) continue;
      const uint yrow = GR ? (uint)list[m0 + r] : (m0 + r) * Q.ymul + Q.yadd;
      if (EM == 1) ((device float*)Y)[(ulong)yrow * Q.ldy + n0 + c] = rb(Cs[e]);
      else Y[(ulong)yrow * Q.ldy + n0 + c] = bfloat(Cs[e]);
    }
  }
}

#if ERYTH_TILE
// TILE mode on the neural accelerators (DX & 0x1000000 with tensor ops, QW_TLNX=1): Y[t][n] = sum_k X[t][k] Wd[n][k]
// for one block of 64 weight rows and the pass's NT <= 16 tokens as one 16 x 64 matmul2d per K step. The weights are
// dequantized (s q + b, rounded to half) and the bf16 activations converted to half as in qmmn; rows past NT are
// zero. The tensor op's output row m depends only on activation row m (tools/row_invariance.mm), so a token's values
// do not depend on NT: verify passes equal the same mode's sequential decode. Weight row n's pointers come from
// wrow(n) -> (W, S, B) of that row; ld(t, k) is activation (t, k) as float. Results land in Cs[t * 64 + n].
template <int BITS, typename WR, typename LD>
inline void nx_tile(uint K, uint NTv, WR wrow, LD ld, threadgroup half* smem, threadgroup float* Cs, uint tid) {
  constexpr int BM = 16, BN = 64, BK = NBK, WPT = BK / 2;
  constexpr int TA = BM * BK, TB = BN * BK;
  constexpr int EPT = BM * BK / 128, TPR = BK / EPT;
  const uint xr = tid / TPR, xc = (tid % TPR) * EPT;
  const bool xvalid = xr < NTv;
  const uint wr = tid / 2, wc = (tid % 2) * WPT;
  device const uint* Wp; device const bfloat* Sp; device const bfloat* Bp;
  wrow(wr, Wp, Sp, Bp);
  float xv[EPT], wv[WPT];
  auto load = [&](uint k0) {
    for (int i = 0; i < EPT; ++i) xv[i] = xvalid ? ld(xr, k0 + xc + i) : 0.f;
    const uint kk = k0 + wc;
    const float sc = float(Sp[kk / 64]), bs = float(Bp[kk / 64]);
    for (int g = 0; g < WPT / 16; ++g) {
      uint q[BITS / 2];
      ldw<BITS>(Wp + (kk + 16 * g) * BITS / 32, q);
      for (int i = 0; i < 16; ++i) {
        uint v = BITS == 4 ? (q[i / 8] >> (4 * (i % 8))) & 15u : (q[i / 4] >> (8 * (i % 4))) & 255u;
        wv[16 * g + i] = fma(sc, float(v), bs);
      }
    }
  };
  auto stage = [&](threadgroup half* Xs, threadgroup half* Ws) {
    for (int i = 0; i < EPT; ++i) Xs[xr * BK + xc + i] = half(clamp(xv[i], -65504.f, 65504.f));
    for (int i = 0; i < WPT; i += 4)
      *(threadgroup half4*)(Ws + wr * BK + wc + i) = half4(wv[i], wv[i + 1], wv[i + 2], wv[i + 3]);
  };
  using tA_t = tensor<threadgroup half, extents<int32_t, BK, BM>, tensor_inline>;
  using tB_t = tensor<threadgroup half, extents<int32_t, BK, BN>, tensor_inline>;
  tA_t tA0(smem, extents<int32_t, BK, BM>()), tA1(smem + TA + TB, extents<int32_t, BK, BM>());
  tB_t tB0(smem + TA, extents<int32_t, BK, BN>()), tB1(smem + 2 * TA + TB, extents<int32_t, BK, BN>());
  constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto cT = op.template get_destination_cooperative_tensor<tA_t, tB_t, float>();
#pragma clang loop unroll(full)
  for (uint16_t i = 0; i < cT.get_capacity(); ++i)
    if (cT.is_valid_element(i)) cT[i] = 0.f;
  load(0);
  stage(smem, smem + TA);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint it = 0;
  for (uint k0 = 0; k0 < K; k0 += BK, ++it) {
    const bool more = k0 + BK < K;
    if (more) load(k0 + BK);
    if (it & 1) op.run(tA1, tB1, cT); else op.run(tA0, tB0, cT);
    if (more) {
      threadgroup half* nb = smem + ((it + 1) & 1) * (TA + TB);
      stage(nb, nb + TA);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#pragma clang loop unroll(full)
  for (uint16_t i = 0; i < cT.get_capacity(); ++i)
    if (cT.is_valid_element(i)) {
      auto idx = cT.get_multidimensional_index(i);  // (column n, row m)
      Cs[idx[1] * BN + idx[0]] = cT[i];
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
#define NX_SMEM (2 * (16 * NBK + 64 * NBK))
// delta_in on the neural accelerators: one threadgroup (4 simdgroups) = 64 rows; epilogue as delta_in
template <int BITS, int NT> kernel void delta_in_nx(DIN_ARGS) {
  threadgroup half smem[NX_SMEM];
  threadgroup float Cs[16 * 64];
  const uint tid = sg * 32 + lane, r0 = tg * 64;
  const uint wpr = HID * BITS / 32, G = HID / 64;
  auto wrow = [&](uint n, thread device const uint*& W, thread device const bfloat*& S, thread device const bfloat*& B) {
    uint c = min(r0 + n, (uint)(CONVD + VALD + 2 * NVH - 1));
    if (c < CONVD) { W = QW; S = QS; B = QB; }
    else if ((c -= CONVD) < VALD) { W = ZW; S = ZS; B = ZB; }
    else if ((c -= VALD) < NVH) { W = BW; S = BS; B = BB; }
    else { c -= NVH; W = AW; S = AS; B = AB; }
    W += c * wpr; S += c * G; B += c * G;
  };
  auto ld = [&](uint t, uint k) -> float { return float(X[t * HID + k]); };
  nx_tile<BITS>(HID, NT, wrow, ld, smem, Cs, tid);
  if (tid >= 64) return;
  uint c = r0 + tid;
  int kind;
  if (c < CONVD) kind = 0;
  else if ((c -= CONVD) < VALD) kind = 1;
  else if ((c -= VALD) < NVH) kind = 2;
  else if ((c -= NVH) < NVH) kind = 3;
  else return;
  float v[NT];
  for (int t = 0; t < NT; ++t) v[t] = rb(Cs[t * 64 + tid]);
  if (kind == 0) {
    float seq[CONVK - 1 + NT];
    for (int i = 0; i < CONVK - 1; ++i) seq[i] = float(cstate[i * CONVD + c]);
    for (int t = 0; t < NT; ++t) { seq[CONVK - 1 + t] = v[t]; xpend[t * CONVD + c] = bfloat(v[t]); }
    float w0 = convw[c * CONVK + 0], w1 = convw[c * CONVK + 1], w2 = convw[c * CONVK + 2], w3 = convw[c * CONVK + 3];
    for (int t = 0; t < NT; ++t) {
      float o = seq[t] * w0 + seq[t + 1] * w1 + seq[t + 2] * w2 + seq[t + 3] * w3;
      conv_out[t * CONVD + c] = bfloat(silu_b(rb(o)));
    }
  } else if (kind == 1) {
    for (int t = 0; t < NT; ++t) zout[t * VALD + c] = bfloat(v[t]);
  } else {
    for (int t = 0; t < NT; ++t) baout[t * (2 * NVH) + (kind == 2 ? 0 : NVH) + c] = bfloat(v[t]);
  }
}
#endif  // ERYTH_TILE
#endif

// sum the K-slice partials in slice order, then the qmm epilogue (EM 0: bf16, 1: fp32 rb)
kernel void ksum_p(device const float* P [[buffer(0)]], device bfloat* Y [[buffer(1)]], constant QP& Q [[buffer(2)]],
                   constant uint& em [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
  const uint m = gid / Q.N, n = gid % Q.N;
  if (m >= Q.M) return;
  float v = 0.f;
  for (uint z = 0; z < Q.ks; ++z) v += P[((ulong)z * Q.M + m) * Q.N + n];
  const ulong o = (ulong)(m * Q.ymul + Q.yadd) * Q.ldy + n;
  if (em == 1) ((device float*)Y)[o] = rb(v);
  else Y[o] = bfloat(v);
}

// fast verify (engine.mm encode_verify_p): SwiGLU of the shared expert from fp32 gate and up rows written by two
// split-K matmuls (G row m: gate in columns 0..N-1, up in N..2N-1), as qmm EM 2's epilogue
kernel void swiglu_p(device const float* G [[buffer(0)]], device bfloat* Y [[buffer(1)]], constant QP& Q [[buffer(2)]],
                     uint gid [[thread_position_in_grid]]) {
  const uint m = gid / Q.N, n = gid % Q.N;
  if (m >= Q.M) return;
  const float g = G[(ulong)m * 2 * Q.N + n], u = G[(ulong)m * 2 * Q.N + Q.N + n];
  Y[(ulong)(m * Q.ymul + Q.yadd) * Q.ldy + n] = bfloat(rb(silu_b(g) * u));
}

// 1/rms of every (token, stream) of H, from the sum-of-squares partials its last writer published (as hc_pre)
kernel void hc_rinv_p(device const bfloat* H [[buffer(0)]], device const float* ssq [[buffer(1)]],
                      device float* rinv [[buffer(2)]], constant uint& npart [[buffer(3)]],
                      uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  const uint t = tg, s = sg;
  float a = 0.f;
  if (npart) for (uint k = lane; k < npart; k += 32) a += ssq[(t * NHC + s) * SSQS + k];
  else for (uint k = lane; k < HID; k += 32) { float v = float(H[t * HCD + s * HID + k]); a += v * v; }
  float r = rsqrt(simd_sum(a) / float(HID) + EPS);
  if (lane == 0) rinv[t * NHC + s] = r;
}

// mixed[t][d] = mean_s sigmoid(up[t][s*2048+d]) * normed H (hc_post's tail)
kernel void hc_comb_p(device const bfloat* up [[buffer(0)]], device const bfloat* H [[buffer(1)]],
                      device const float* rinv [[buffer(2)]], device const float* mult [[buffer(3)]],
                      device bfloat* mixed [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
  const uint t = gid / HID, d = gid % HID;
  float sum = 0.f;
  for (int s = 0; s < NHC; ++s) {
    float u = float(up[t * HCD + s * HID + d]);
    float n = rb(float(H[t * HCD + s * HID + d]) * rinv[t * NHC + s] * mult[s * HID + d]);
    sum += rb(rb(sigm(u)) * n);
  }
  mixed[t * HID + d] = bfloat(sum * (1.0f / NHC));
}

// H += branch (output projection), with the same sum-of-squares partials as out_inject (4 rows per partial)
kernel void inj_p(device const bfloat* br [[buffer(0)]], device bfloat* H [[buffer(1)]], device const float* proj [[buffer(2)]],
                  device float* ssq [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
  const uint t = gid / (HID / 4), q = gid % (HID / 4);
  float sqa[4][4];
  for (int r = 0; r < 4; ++r) inject(H, proj, t, q * 4 + r, float(br[t * HID + q * 4 + r]), sqa[r]);
  for (int s = 0; s < 4; ++s) ssq[(t * 4 + s) * SSQS + q] = sqa[0][s] + sqa[1][s] + sqa[2][s] + sqa[3][s];
}

// routing per token (one simdgroup each): softmax, top-8 (ties to the higher id), renormalise; shared gate
kernel void route_p(device const float* logits [[buffer(0)]], device int* re [[buffer(1)]], device float* rsc [[buffer(2)]],
                    device float* rsh [[buffer(3)]], constant uint& nt [[buffer(4)]],
                    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
  const uint t = tg * 8 + sg;
  if (t >= nt) return;
  float l[8];
  float m = -INFINITY;
  for (int i = 0; i < 8; ++i) { l[i] = logits[t * (NE + 1) + lane * 8 + i]; m = max(m, l[i]); }
  m = simd_max(m);
  float sum = 0.f;
  for (int i = 0; i < 8; ++i) { l[i] = exp(l[i] - m); sum += l[i]; }
  sum = simd_sum(sum);
  for (int i = 0; i < 8; ++i) l[i] = rb(l[i] / sum);
  uint taken = 0;
  float psel[TOPK];
  int ids[TOPK];
  for (int j = 0; j < TOPK; ++j) {
    float bv = -1.f; int bi = -1;
    for (int i = 0; i < 8; ++i)
      if (!(taken & (1u << i)) && l[i] >= bv) { bv = l[i]; bi = lane * 8 + i; }
    float gv = simd_max(bv);
    int gi = simd_max(bv == gv ? bi : -1);
    if (gi < 0) gi = j;  // as route_tg
    if ((uint)gi / 8 == lane) taken |= 1u << (gi % 8);
    psel[j] = gv; ids[j] = gi;
  }
  float ps = 0.f;
  for (int j = 0; j < TOPK; ++j) ps += psel[j];
  ps = rb(ps);
  if (lane == 0) {
    for (int j = 0; j < TOPK; ++j) { re[t * TOPK + j] = ids[j]; rsc[t * TOPK + j] = rb(psel[j] / ps); }
    rsh[t] = rb(sigm(logits[t * (NE + 1) + NE]));
  }
}

// group the (token, slot) pairs by expert: per-expert lists, a tile table of BMG pairs, and the indirect
// dispatch arguments of the grouped gate/up and down matmuls. One threadgroup of 1024.
kernel void moe_group_p(device const int* re [[buffer(0)]], device int* list [[buffer(1)]], device uint4* tiles [[buffer(2)]],
                        device uint* args [[buffer(3)]], constant uint& nt [[buffer(4)]], constant uint& bmg [[buffer(5)]],
                        uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint cnt[NE];
  threadgroup uint off[NE];
  for (uint e = tid; e < NE; e += 1024) atomic_store_explicit(&cnt[e], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint np = nt * TOPK;
  for (uint p = tid; p < np; p += 1024) atomic_fetch_add_explicit(&cnt[re[p]], 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint o = 0, ntl = 0;
    for (uint e = 0; e < NE; ++e) {
      uint c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
      off[e] = o;
      for (uint s = 0; s < c; s += bmg) tiles[ntl++] = uint4(e, o + s, min(bmg, c - s), 0);
      o += c;
      atomic_store_explicit(&cnt[e], 0u, memory_order_relaxed);
    }
    args[0] = FFN / 32; args[1] = ntl; args[2] = 1;   // gate/up: 32 outputs per tile
    args[4] = HID / 64; args[5] = ntl; args[6] = 1;   // down: 64 outputs per tile
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = tid; p < np; p += 1024) {
    uint e = re[p];
    uint k = atomic_fetch_add_explicit(&cnt[e], 1u, memory_order_relaxed);
    list[off[e] + k] = (int)((p / TOPK) * (TOPK + 1) + p % TOPK);
  }
}

// weighted sum of the expert outputs in the reference order + shared expert, injected into H (as moe_down)
kernel void moe_comb_p(device const bfloat* yd [[buffer(0)]], device const float* rsc [[buffer(1)]],
                       device const float* rsh [[buffer(2)]], device bfloat* H [[buffer(3)]],
                       device const float* proj [[buffer(4)]], device float* ssq [[buffer(5)]],
                       uint gid [[thread_position_in_grid]]) {
  const uint t = gid / (HID / 4), q = gid % (HID / 4);
  float sqa[4][4];
  for (int r = 0; r < 4; ++r) {
    const uint d = q * 4 + r;
    float y = 0.f;
    for (int j = TOPK - 1; j >= 0; --j) y += rb(float(yd[(ulong)(t * (TOPK + 1) + j) * HID + d]) * rsc[t * TOPK + j]);
    float c8 = rb(rsh[t] * float(yd[(ulong)(t * (TOPK + 1) + TOPK) * HID + d]));
    inject(H, proj, t, d, rb(rb(y) + c8), sqa[r]);
  }
  for (int s = 0; s < 4; ++s) ssq[(t * 4 + s) * SSQS + q] = sqa[0][s] + sqa[1][s] + sqa[2][s] + sqa[3][s];
}

// gated delta causal conv over the chunk (state rows, then the chunk's own rows) + silu
kernel void dconv_p(device const bfloat* qkv [[buffer(0)]], device const bfloat* cstate [[buffer(1)]],
                    device const float* convw [[buffer(2)]], device bfloat* conv_out [[buffer(3)]],
                    uint gid [[thread_position_in_grid]]) {
  const uint t = gid / CONVD, c = gid % CONVD;
  float seq[4];
  for (int i = 0; i < 4; ++i) {
    int j = (int)t + i;
    seq[i] = j < CONVK - 1 ? float(cstate[j * CONVD + c]) : float(qkv[(ulong)(j - (CONVK - 1)) * CONVD + c]);
  }
  float w0 = convw[c * CONVK + 0], w1 = convw[c * CONVK + 1], w2 = convw[c * CONVK + 2], w3 = convw[c * CONVK + 3];
  float o = seq[0] * w0 + seq[1] * w1 + seq[2] * w2 + seq[3] * w3;
  conv_out[(ulong)t * CONVD + c] = bfloat(silu_b(rb(o)));
}
// conv state <- the last W rows of [state; chunk rows] (in place, ascending)
kernel void cstate_p(device bfloat* cstate [[buffer(0)]], device const bfloat* rows [[buffer(1)]],
                     constant uint& nt [[buffer(2)]], constant uint& W [[buffer(3)]], constant uint& width [[buffer(4)]],
                     uint c [[thread_position_in_grid]]) {
  for (uint i = 0; i < W; ++i) {
    uint j = nt + i;
    cstate[i * width + c] = j < W ? cstate[j * width + c] : rows[(ulong)(j - W) * width + c];
  }
}

// PLE gate/norms per token (as ple_mix): pend = normed gated value, sgate per (token, stream)
kernel void ple_a_p(device const bfloat* kraw [[buffer(0)]], device const bfloat* vraw [[buffer(1)]],
                    device const bfloat* H [[buffer(2)]], device const float* mk [[buffer(3)]], device const float* mq [[buffer(4)]],
                    device const float* mc [[buffer(5)]], device bfloat* pend [[buffer(6)]], device float* sgo [[buffer(7)]],
                    uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float buf[32];
  const uint c0 = tid * 8, s = c0 / HID;
  float k[8], hq[8];
  float ak = 0.f, aq = 0.f;
  for (int i = 0; i < 8; ++i) {
    k[i] = float(kraw[(ulong)t * HCD + c0 + i]); hq[i] = float(H[(ulong)t * HCD + c0 + i]);
    ak += k[i] * k[i]; aq += hq[i] * hq[i];
  }
  float rk = rsqrt(stream_sum(ak, buf, sg, lane) / float(HID) + EPS);
  float rq = rsqrt(stream_sum(aq, buf, sg, lane) / float(HID) + EPS);
  float gp = 0.f;
  for (int i = 0; i < 8; ++i) {
    float kn = rb(k[i] * rk * mk[c0 + i]), qn = rb(hq[i] * rq * mq[c0 + i]);
    gp += rb(kn * qn);
  }
  float g = rb(stream_sum(gp, buf, sg, lane));
  g = rb(g / 45.25f);
  float mag = rb(sqrt(rb(max(fabs(g), 9.98377799987793e-07f))));
  g = g > 0.f ? mag : (g < 0.f ? -mag : 0.f);
  float sgate = rb(sigm(g));
  float gv[8], an = 0.f;
  for (int i = 0; i < 8; ++i) {
    gv[i] = rb(sgate * float(vraw[t * HID + (c0 + i) % HID]));
    an += gv[i] * gv[i];
  }
  float rc = rsqrt(stream_sum(an, buf, sg, lane) / float(HID) + EPS);
  for (int i = 0; i < 8; ++i) pend[(ulong)t * HCD + c0 + i] = bfloat(rb(gv[i] * rc * mc[c0 + i]));
  if (c0 % HID == 0) sgo[t * NHC + s] = sgate;
}
// PLE dilated short conv over [state(9); pend rows] + residual add, sum-of-squares per stream (as ple_mix)
kernel void ple_b_p(device const bfloat* vraw [[buffer(0)]], device bfloat* H [[buffer(1)]], device const float* cw [[buffer(2)]],
                    device const bfloat* cstate [[buffer(3)]], device const bfloat* pend [[buffer(4)]],
                    device const float* sgo [[buffer(5)]], device float* ssq [[buffer(6)]],
                    uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float buf[32];
  const uint c0 = tid * 8, s = c0 / HID;
  const float sgate = sgo[t * NHC + s];
  float a2 = 0.f;
  for (int i = 0; i < 8; ++i) {
    uint c = c0 + i;
    float gv = rb(sgate * float(vraw[t * HID + c % HID]));
    float acc = 0.f;
    for (int kk = 0; kk < 4; ++kk) {
      int idx = (int)t + 3 * kk;
      float xv = idx < 9 ? float(cstate[idx * HCD + c]) : float(pend[(ulong)(idx - 9) * HCD + c]);
      acc += cw[c * 4 + kk] * xv;
    }
    float co = silu_b(rb(acc));
    device bfloat* hp = H + (ulong)t * HCD + c;
    float nh = rb(float(*hp) + rb(gv + co));
    *hp = bfloat(nh);
    a2 += nh * nh;
  }
  a2 = stream_sum(a2, buf, sg, lane);
  if (c0 % HID == 0) ssq[(t * NHC + s) * SSQS] = a2;
}

// indexer keys of the chunk: raw keys, then the block summaries completed in it
kernel void idx_keys_p(device const bfloat* iraw [[buffer(0)]], device bfloat* IK [[buffer(1)]], constant StepP& P [[buffer(2)]],
                       uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const int pos = P.pos0 + (int)t;
  for (int j = 0; j < 4; ++j) IK[(ulong)pos * IHD + lane + 32 * j] = iraw[t * ((IH + 1) * IHD) + IH * IHD + lane + 32 * j];
}
kernel void idx_bk_p(device const bfloat* IK [[buffer(0)]], device bkt* BK [[buffer(1)]], device const float* ikn [[buffer(2)]],
                     device const float* invf [[buffer(3)]], constant StepP& P [[buffer(4)]],
                     uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const int b = P.pos0 / CR + (int)tg;
#if BK8
  threadgroup float q8tmp[128];
#endif
  float x[4];
  for (int j = 0; j < 4; ++j) {
    float a = 0.f;
    for (int i = 0; i < CR; ++i) a += float(IK[(ulong)(b * CR + i) * IHD + lane + 32 * j]);
    x[j] = rb(a / float(CR));
  }
  norm_rope<4>(x, ikn, b * CR, invf, lane);
#if BK8
  q8_store<4>(BK + (ulong)b * BKROW, x, lane, q8tmp);
#else
  for (int j = 0; j < 4; ++j) BK[(ulong)b * IHD + lane + 32 * j] = bfloat(x[j]);
#endif
}

// ---------------------------------------------------------------- MTP head input (Qwen4 multi-token prediction)
// The MTP block at position p takes the target's final hyper-connection state at p (before the output mixer) and
// the embedding of token p+1. Per token t (one threadgroup of 1024 threads):
//   E[t]  = rmsnorm(embed(tok[t])) * me                  (pre_fc_norm_embedding, 2048)
//   Hn[t] = rmsnorm(Hs[t] over all 8192) * mh            (pre_fc_norm_hidden: one RMS over the 4 streams)
// me/mh are the multipliers (1 + w). Hn is written as 4 rows of 2048 (stream s at Hn + (t*4+s)*2048).
#define MTPIN_ARGS device const uint* W [[buffer(0)]], device const bfloat* S [[buffer(1)]], \
  device const bfloat* B [[buffer(2)]], device const int* tok [[buffer(3)]], device const bfloat* Hs [[buffer(4)]], \
  device const float* me [[buffer(5)]], device const float* mh [[buffer(6)]], device bfloat* E [[buffer(7)]], \
  device bfloat* Hn [[buffer(8)]], uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
kernel void mtp_in(MTPIN_ARGS) {
  const int tk = tok[t];
  const uint wpr = HID * MODEL_BITS / 32, G = HID / 64, per = 32 / MODEL_BITS;
  float e[2], h[8], se = 0.f, sh = 0.f;
  for (int i = 0; i < 2; ++i) {
    uint d = tid + i * 1024;
    uint word = W[(ulong)tk * wpr + d / per];
    uint q = (word >> ((d % per) * MODEL_BITS)) & ((1u << MODEL_BITS) - 1u);
    e[i] = rb(fma(float(S[(ulong)tk * G + d / 64]), float(q), float(B[(ulong)tk * G + d / 64])));
    se += e[i] * e[i];
  }
  for (int i = 0; i < 8; ++i) { h[i] = float(Hs[(ulong)t * HCD + tid + i * 1024]); sh += h[i] * h[i]; }
  threadgroup float red[2][32];
  se = simd_sum(se); sh = simd_sum(sh);
  if (lane == 0) { red[0][sg] = se; red[1][sg] = sh; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float re = rsqrt(simd_sum(red[0][lane]) / float(HID) + EPS);
  const float rh = rsqrt(simd_sum(red[1][lane]) / float(HCD) + EPS);
  for (int i = 0; i < 2; ++i) { uint d = tid + i * 1024; E[t * HID + d] = bfloat(e[i] * re * me[d]); }
  for (int i = 0; i < 8; ++i) { uint d = tid + i * 1024; Hn[(ulong)t * HCD + d] = bfloat(h[i] * rh * mh[d]); }
}

// H[t][s] = fc_embedding(E[t]) + fc_hidden(Hn[t][s]) for the 4 streams (both projections bf16, then their bf16 sum).
// One simdgroup per 4 output rows, NSG per threadgroup.
#define MTPFUSE_ARGS device const bfloat* E [[buffer(0)]], device const bfloat* Hn [[buffer(1)]], \
  device const uint* EW [[buffer(2)]], device const bfloat* ES [[buffer(3)]], device const bfloat* EB [[buffer(4)]], \
  device const uint* HW [[buffer(5)]], device const bfloat* HS [[buffer(6)]], device const bfloat* HB [[buffer(7)]], \
  device bfloat* H [[buffer(8)]], uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
  uint lane [[thread_index_in_simdgroup]]
template <int BITS, int NT> kernel void mtp_fuse(MTPFUSE_ARGS) {
  const uint row = (tg * NSG + sg) * 4;
  const uint wpr = HID * BITS / 32, G = HID / 64;
  XPlain xe{E, HID}, xh{Hn, HID};
  float ae[4][NT], ah[4][NT * NHC];
  zero(ae); zero(ah);
  mv<BITS, NT, 4>(EW + row * wpr, ES + row * G, EB + row * G, wpr, G, HID, 4, xe, ae, lane, 32);
  mv<BITS, NT * NHC, 4>(HW + row * wpr, HS + row * G, HB + row * G, wpr, G, HID, 4, xh, ah, lane, 32);
  ssum(ae); ssum(ah);
  if (lane == 0)
    for (int r = 0; r < 4; ++r)
      for (int t = 0; t < NT; ++t)
        for (int s = 0; s < NHC; ++s) H[t * HCD + s * HID + row + r] = bfloat(rb(ae[r][t]) + rb(ah[r][t * NHC + s]));
}

// batched prefill: H[t][s][d] = fc_embedding(E)[t][d] + fc_hidden(Hn)[t*4+s][d] (both already bf16 from qmm)
kernel void mtp_comb_p(device const bfloat* pe [[buffer(0)]], device const bfloat* ph [[buffer(1)]],
                       device bfloat* H [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
  const uint t = gid / HCD, d = gid % HID;
  H[gid] = bfloat(float(pe[t * HID + d]) + float(ph[gid]));
}

// plain copy (n uint4), used to keep target states across passes
kernel void copy_u4(device const uint4* src [[buffer(0)]], device uint4* dst [[buffer(1)]],
                    uint gid [[thread_position_in_grid]]) {
  dst[gid] = src[gid];
}

// ---------------------------------------------------------------- instantiations
#define QBITS MODEL_BITS
#if !NAXONLY
// ---------------------------------------------------------------- DFlash 2 block drafter (RadixArk/Qwen4-35B-A3B-Dflash2)
// 5 GQA layers (16 q heads, 2 kv heads, head 128) with dynamic 2-tap convolutions around attention and MLP, over a
// sliding-window KV ring of target features (fc + hidden_norm of 5 tapped target layers). Its arithmetic only
// decides which tokens get proposed: the target's verify pass decides what is emitted, so none of this needs to
// match any reference bit for bit. Layout after the MLX port in filliptm/qwen4-35b-a3b-metal-inference (MIT).
#define DFH 2048
#define DFQH 16
#define DFKH 2
#define DFHD 128
#define DFI 6144
#define DFG 128     // conv groups (2048 / 16)
#define DFSPLIT 8   // key splits per (row, kv head) in df_attn
struct DFP { uint rows; uint pos0; uint nctx; uint W; float eps; uint side; uint src_ld; uint dst_ld; uint cols; int mask_tok; };

// rows of the target embedding (quantized, MODEL_BITS): row 0 = tok[0] (the anchor), the others = the mask token
kernel void df_embed(device const uint* EW [[buffer(0)]], device const bfloat* ES [[buffer(1)]], device const bfloat* EB [[buffer(2)]],
                     device const int* tok [[buffer(3)]], device float* h [[buffer(4)]], constant DFP& P [[buffer(5)]],
                     uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const int t = tg == 0 ? tok[0] : P.mask_tok;
  const uint wpr = DFH * MODEL_BITS / 32, per = 32 / MODEL_BITS, mask = (1u << MODEL_BITS) - 1;
  for (uint j = tid; j < DFH; j += 256) {
    uint w = EW[(ulong)t * wpr + j / per];
    float q = float((w >> ((j % per) * MODEL_BITS)) & mask);
    ulong g = (ulong)t * (DFH / 64) + j / 64;
    h[tg * DFH + j] = rb(q * float(ES[g]) + float(EB[g]));
  }
}

// y = x * rsqrt(mean(x^2) + eps) * w, one threadgroup (256) per row of DFH
#define DFNORM_ARGS(T) device const T* X [[buffer(0)]], device const float* w [[buffer(1)]], device bfloat* Y [[buffer(2)]], \
  constant DFP& P [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
template <typename T> kernel void df_norm(DFNORM_ARGS(T)) {
  device const T* x = X + (ulong)tg * P.src_ld;
  float v[8], ss = 0.f;
  for (int i = 0; i < 8; ++i) { v[i] = float(x[tid + 256 * i]); ss += v[i] * v[i]; }
  threadgroup float red[8];
  ss = simd_sum(ss);
  if (lane == 0) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.f;
  for (int i = 0; i < 8; ++i) tot += red[i];
  const float r = rsqrt(tot / DFH + P.eps);
  for (int i = 0; i < 8; ++i) Y[(ulong)tg * P.dst_ld + tid + 256 * i] = bfloat(v[i] * r * w[tid + 256 * i]);
}
template [[host_name("df_norm_f")]] kernel void df_norm<float>(DFNORM_ARGS(float));
template [[host_name("df_norm_b")]] kernel void df_norm<bfloat>(DFNORM_ARGS(bfloat));

// dynamic causal conv along the block rows, kernel 2: y[r] = k0[r] * x[r] + k1[r] * x[r-1] (x[-1] = 0), with
// k_tap[r][d] = base[side][tap][d] + dyn[r][side][tap][d / 16]. side 0 writes bf16 Y; side 1 adds into the residual H.
kernel void df_conv(device const bfloat* X [[buffer(0)]], device const bfloat* dyn [[buffer(1)]], device const float* base [[buffer(2)]],
                    device bfloat* Y [[buffer(3)]], device float* H [[buffer(4)]], constant DFP& P [[buffer(5)]],
                    uint gid [[thread_position_in_grid]]) {
  const uint r = gid / DFH, d = gid % DFH;
  if (r >= P.rows) return;
  const uint g = d / 16;
  device const bfloat* dr = dyn + r * (4 * DFG) + P.side * (2 * DFG);
  const float k0 = base[(P.side * 2 + 0) * DFH + d] + float(dr[g]);
  const float k1 = base[(P.side * 2 + 1) * DFH + d] + float(dr[DFG + g]);
  float y = k0 * float(X[r * DFH + d]);
  if (r > 0) y += k1 * float(X[(r - 1) * DFH + d]);
  if (P.side == 0) Y[r * DFH + d] = bfloat(y);
  else H[r * DFH + d] += y;
}

kernel void df_swiglu(device const bfloat* G [[buffer(0)]], device const bfloat* U [[buffer(1)]], device bfloat* A [[buffer(2)]],
                      constant DFP& P [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
  if (gid >= P.rows * DFI) return;
  const float g = float(G[gid]);
  A[gid] = bfloat(g / (1.f + exp(-g)) * float(U[gid]));
}

// per-head RMSNorm (q_norm / k_norm) + neox RoPE at position pos0 + row. One simdgroup per (row, head); lane holds
// dims lane + 32 i. side 0 (draft block): heads 0..15 are q (fp32 out), 16..17 k, 18..19 v (bf16 block K/V);
// side 1 (context): heads 0..1 k, 2..3 v, written into the KV ring at slot pos % W.
kernel void df_qkv(device const bfloat* Q [[buffer(0)]], device const bfloat* K [[buffer(1)]], device const bfloat* V [[buffer(2)]],
                   device const float* qn [[buffer(3)]], device const float* kn [[buffer(4)]], device const float* invf [[buffer(5)]],
                   device float* Qo [[buffer(6)]], device bfloat* Ko [[buffer(7)]], device bfloat* Vo [[buffer(8)]],
                   constant DFP& P [[buffer(9)]], uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint nh = P.side == 0 ? DFQH + 2 * DFKH : 2 * DFKH;
  const uint r = tg / nh, hh = tg % nh;
  if (r >= P.rows) return;
  const uint pos = P.pos0 + r;
  int kind;  // 0 q, 1 k, 2 v
  uint head;
  if (P.side == 0) { kind = hh < DFQH ? 0 : hh < DFQH + DFKH ? 1 : 2; head = kind == 0 ? hh : kind == 1 ? hh - DFQH : hh - DFQH - DFKH; }
  else { kind = hh < DFKH ? 1 : 2; head = kind == 1 ? hh : hh - DFKH; }
  device const bfloat* src = kind == 0 ? Q + r * (DFQH * DFHD) + head * DFHD : (kind == 1 ? K : V) + r * (DFKH * DFHD) + head * DFHD;
  float x[4];
  for (int i = 0; i < 4; ++i) x[i] = float(src[lane + 32 * i]);
  const ulong slot = P.side == 0 ? (ulong)r : (ulong)(pos % P.W);
  if (kind == 2) {
    for (int i = 0; i < 4; ++i) Vo[(slot * DFKH + head) * DFHD + lane + 32 * i] = bfloat(x[i]);
    return;
  }
  float ss = simd_sum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
  const float rr = rsqrt(ss / DFHD + P.eps);
  device const float* nw = kind == 0 ? qn : kn;
  for (int i = 0; i < 4; ++i) x[i] = x[i] * rr * nw[lane + 32 * i];
  // neox: pairs (j, j + 64): lane's dims lane (i 0) / lane + 64 (i 2) and lane + 32 (i 1) / lane + 96 (i 3)
  for (int i = 0; i < 2; ++i) {
    const float a = float(pos) * invf[lane + 32 * i];
    const float c = cos(a), s = sin(a);
    const float x0 = x[i], x1 = x[i + 2];
    x[i] = x0 * c - x1 * s; x[i + 2] = x1 * c + x0 * s;
  }
  if (kind == 0) for (int i = 0; i < 4; ++i) Qo[(r * DFQH + head) * DFHD + lane + 32 * i] = x[i];
  else for (int i = 0; i < 4; ++i) Ko[(slot * DFKH + head) * DFHD + lane + 32 * i] = bfloat(x[i]);
}

// attention of the block rows over the context ring (positions with qpos - kpos < W) and the block rows 0..r
// (causal). Threadgroup per (row, kv head, split): its 8 simdgroups are the 8 q heads of that kv head.
kernel void df_attn(device const float* Qo [[buffer(0)]], device const bfloat* RK [[buffer(1)]], device const bfloat* RV [[buffer(2)]],
                    device const bfloat* BKb [[buffer(3)]], device const bfloat* BVb [[buffer(4)]],
                    device float* Op [[buffer(5)]], device float* ML [[buffer(6)]], constant DFP& P [[buffer(7)]],
                    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint sp = tg % DFSPLIT, kh = (tg / DFSPLIT) % DFKH, r = tg / (DFSPLIT * DFKH);
  if (r >= P.rows) return;
  const uint qh = kh * (DFQH / DFKH) + sg;
  const uint qpos = P.pos0 + r;
  const uint lo = qpos + 1 > P.W ? qpos + 1 - P.W : 0;          // oldest key position in the window
  const uint nc = P.nctx > lo ? P.nctx - lo : 0;                 // context keys in the window
  const uint T = nc + r + 1, per = (T + DFSPLIT - 1) / DFSPLIT;
  const uint j0 = sp * per, j1 = min(T, j0 + per);
  float q[4];
  for (int i = 0; i < 4; ++i) q[i] = Qo[(r * DFQH + qh) * DFHD + lane + 32 * i] * rsqrt(float(DFHD));
  float m = -INFINITY, l = 0.f, o[4] = {0.f, 0.f, 0.f, 0.f};
  for (uint j = j0; j < j1; ++j) {
    device const bfloat* kr; device const bfloat* vr;
    if (j < nc) { const ulong s = (ulong)((P.nctx - nc + j) % P.W); kr = RK + (s * DFKH + kh) * DFHD; vr = RV + (s * DFKH + kh) * DFHD; }
    else { const ulong b = j - nc; kr = BKb + (b * DFKH + kh) * DFHD; vr = BVb + (b * DFKH + kh) * DFHD; }
    float sc = 0.f;
    for (int i = 0; i < 4; ++i) sc += q[i] * float(kr[lane + 32 * i]);
    sc = simd_sum(sc);
    const float mn = max(m, sc), f = exp(m - mn), p = exp(sc - mn);
    l = l * f + p;
    for (int i = 0; i < 4; ++i) o[i] = o[i] * f + p * float(vr[lane + 32 * i]);
    m = mn;
  }
  const ulong pi = ((ulong)r * DFQH + qh) * DFSPLIT + sp;
  for (int i = 0; i < 4; ++i) Op[pi * DFHD + lane + 32 * i] = o[i];
  if (lane == 0) { ML[pi * 2] = m; ML[pi * 2 + 1] = l; }
}
kernel void df_attn_combine(device const float* Op [[buffer(0)]], device const float* ML [[buffer(1)]], device bfloat* out [[buffer(2)]],
                            constant DFP& P [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint r = tg / DFQH, qh = tg % DFQH;
  if (r >= P.rows) return;
  const ulong b = ((ulong)r * DFQH + qh) * DFSPLIT;
  float M = -INFINITY;
  for (uint s = 0; s < DFSPLIT; ++s) M = max(M, ML[(b + s) * 2]);
  float L = 0.f, acc = 0.f;
  for (uint s = 0; s < DFSPLIT; ++s) {
    const float m = ML[(b + s) * 2];
    if (m == -INFINITY) continue;
    const float f = exp(m - M);
    L += ML[(b + s) * 2 + 1] * f;
    acc += Op[(b + s) * DFHD + tid] * f;
  }
  out[(r * DFQH + qh) * DFHD + tid] = bfloat(acc / L);
}

// strided row copy (bf16): rows x cols from src (row stride src_ld) to dst (row stride dst_ld)
kernel void df_copy2d(device const bfloat* src [[buffer(0)]], device bfloat* dst [[buffer(1)]], constant DFP& P [[buffer(2)]],
                      uint gid [[thread_position_in_grid]]) {
  const uint r = gid / P.cols, c = gid % P.cols;
  if (r >= P.rows) return;
  dst[(ulong)r * P.dst_ld + c] = src[(ulong)r * P.src_ld + c];
}
// mean of the 4 hyper-connection streams of rows of H (row stride src_ld) into dst (row stride dst_ld)
kernel void df_hcmean(device const bfloat* src [[buffer(0)]], device bfloat* dst [[buffer(1)]], constant DFP& P [[buffer(2)]],
                      uint gid [[thread_position_in_grid]]) {
  const uint r = gid / DFH, c = gid % DFH;
  if (r >= P.rows) return;
  device const bfloat* s = src + (ulong)r * P.src_ld;
  dst[(ulong)r * P.dst_ld + c] = bfloat((float(s[c]) + float(s[DFH + c]) + float(s[2 * DFH + c]) + float(s[3 * DFH + c])) * 0.25f);
}

// ---- DFlash 2 candidate selector (SGLang dflash.py CandidateSelector, greedy walk)
// df_topk: one threadgroup (1024 threads) per draft row: the 16 largest logits of the row's first `voc` entries,
// descending (ties to the lower id). Each thread keeps a sorted top-16 of its own entries, then 16 rounds take the
// largest head across the threadgroup.
#define DFSK 16
kernel void df_topk(device const float* logits [[buffer(0)]], device int* cand [[buffer(1)]], device float* unary [[buffer(2)]],
                    constant uint& voc [[buffer(3)]], uint e [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  device const float* l = logits + (ulong)e * voc;
  float tv[DFSK]; int ti[DFSK];
  for (int j = 0; j < DFSK; ++j) { tv[j] = -INFINITY; ti[j] = 0x7fffffff; }
  for (uint i = tid; i < voc; i += 1024) {
    const float v = l[i];
    if (!(v > tv[DFSK - 1])) continue;
    int j = DFSK - 1;
    while (j > 0 && v > tv[j - 1]) { tv[j] = tv[j - 1]; ti[j] = ti[j - 1]; --j; }
    tv[j] = v; ti[j] = (int)i;
  }
  threadgroup float sv[32]; threadgroup int si[32];
  threadgroup int win;
  int head = 0;
  for (int k = 0; k < DFSK; ++k) {
    const float v = head < DFSK ? tv[head] : -INFINITY;
    const int id = head < DFSK ? ti[head] : 0x7fffffff;
    const float m = simd_max(v);
    const int mi = simd_min(v == m ? id : 0x7fffffff);
    if (lane == 0) { sv[sg] = m; si[sg] = mi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      const float v2 = sv[lane]; const int i2 = si[lane];
      const float m2 = simd_max(v2);
      const int w = simd_min(v2 == m2 ? i2 : 0x7fffffff);
      // no entry left (logits that are not numbers): id 0, which df_walk can index with
      if (lane == 0) { win = w; cand[e * DFSK + k] = w == 0x7fffffff ? 0 : w; unary[e * DFSK + k] = m2; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (head < DFSK && ti[head] == win) ++head;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
// df_walk: one threadgroup of 256 threads (one per rank dim). Slot e picks, among its 16 candidates c, the largest
// unary[e][c] + sum_r A[pred][r] * hp[e][r] * B[cand[e][c]][r], where pred is the token picked at slot e-1 (the
// anchor tok[0] for slot 0) and hp = hidden_projection(draft hidden of slot e); the pick goes to tok[1 + e].
kernel void df_walk(device const bfloat* A [[buffer(0)]], device const bfloat* Bt [[buffer(1)]], device const bfloat* hp [[buffer(2)]],
                    device const int* cand [[buffer(3)]], device const float* unary [[buffer(4)]], device int* tok [[buffer(5)]],
                    constant uint& nd [[buffer(6)]], uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8][DFSK];
  threadgroup int pick;
  int pred = tok[0];
  for (uint e = 0; e < nd; ++e) {
    const float w = float(A[(ulong)pred * 256 + tid]) * float(hp[e * 256 + tid]);
    for (int c = 0; c < DFSK; ++c) {
      const float v = simd_sum(w * float(Bt[(ulong)cand[e * DFSK + c] * 256 + tid]));
      if (lane == 0) part[sg][c] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      float bv = -INFINITY; int bc = 0;
      for (int c = 0; c < DFSK; ++c) {
        float sc = unary[e * DFSK + c];
        for (int g = 0; g < 8; ++g) sc += part[g][c];
        if (sc > bv) { bv = sc; bc = c; }
      }
      pick = cand[e * DFSK + bc];
      tok[1 + e] = pick;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    pred = pick;
  }
}
#endif

#if NAXONLY  // the Metal 4 library: tensor-op matmuls only
#define IQN(NAME, XM, EM, GR, DENSE, BM) template [[host_name(#NAME "_n")]] kernel void qmmn<QBITS, XM, EM, GR, DENSE, BM>(QMM_ARGS);
IQN(qmm_x, 0, 0, 0, 0, 64)
IQN(qmm_x32, 0, 0, 0, 0, 32)
IQN(qmm_hc, 1, 1, 0, 0, 64)
IQN(qmm_mix, 2, 0, 0, 0, 64)
IQN(qmm_f, 0, 1, 0, 0, 64)
IQN(qmm_fd, 0, 1, 0, 1, 64)
IQN(qmm_gu, 0, 2, 0, 0, 64)
IQN(qmm_gug, 0, 2, 1, 0, 32)
IQN(qmm_dng, 0, 0, 1, 0, 32)
IQN(qmm_pair, 0, 3, 0, 0, 64)
IQN(qmm_gug64, 0, 2, 1, 0, 64)
IQN(qmm_dng64, 0, 0, 1, 0, 64)
#if ERYTH_TILE
#define INX(NAME, NT, ...) template [[host_name(#NAME "_" #NT)]] kernel void NAME<QBITS, NT>(__VA_ARGS__);
INX(delta_in_nx, 1, DIN_ARGS) INX(delta_in_nx, 2, DIN_ARGS) INX(delta_in_nx, 3, DIN_ARGS) INX(delta_in_nx, 4, DIN_ARGS)
INX(delta_in_nx, 5, DIN_ARGS) INX(delta_in_nx, 6, DIN_ARGS) INX(delta_in_nx, 7, DIN_ARGS) INX(delta_in_nx, 8, DIN_ARGS)
#endif
#else
#define I2(NAME, NT, ...) template [[host_name(#NAME "_" #NT)]] kernel void NAME<QBITS, NT>(__VA_ARGS__);
#define I1(NAME, NT, ...) template [[host_name(#NAME "_" #NT)]] kernel void NAME<NT>(__VA_ARGS__);
#define I3(NAME, X, NT, ...) template [[host_name(#NAME "_" #X "_" #NT)]] kernel void NAME<QBITS, NT, X>(__VA_ARGS__);
#define ALLNT2(NAME, ...) I2(NAME, 1, __VA_ARGS__) I2(NAME, 2, __VA_ARGS__) I2(NAME, 3, __VA_ARGS__) I2(NAME, 4, __VA_ARGS__) I2(NAME, 5, __VA_ARGS__) I2(NAME, 6, __VA_ARGS__) I2(NAME, 7, __VA_ARGS__) I2(NAME, 8, __VA_ARGS__)
#define ALLNT1(NAME, ...) I1(NAME, 1, __VA_ARGS__) I1(NAME, 2, __VA_ARGS__) I1(NAME, 3, __VA_ARGS__) I1(NAME, 4, __VA_ARGS__) I1(NAME, 5, __VA_ARGS__) I1(NAME, 6, __VA_ARGS__) I1(NAME, 7, __VA_ARGS__) I1(NAME, 8, __VA_ARGS__)
#define ALLNT3(NAME, X, ...) I3(NAME, X, 1, __VA_ARGS__) I3(NAME, X, 2, __VA_ARGS__) I3(NAME, X, 3, __VA_ARGS__) I3(NAME, X, 4, __VA_ARGS__) I3(NAME, X, 5, __VA_ARGS__) I3(NAME, X, 6, __VA_ARGS__) I3(NAME, X, 7, __VA_ARGS__) I3(NAME, X, 8, __VA_ARGS__)
ALLNT2(embed, EMBED_ARGS)
ALLNT2(hc_pre, HCPRE_ARGS)
ALLNT2(hc_post, HCPOST_ARGS)
ALLNT2(mm4, MM4_ARGS)
#if QBITS != 4  // 4-bit matvecs for a 4-bit DFlash drafter next to a wider model (QW_DFBITS=4)
#define I2B4(NAME, NT, ...) template [[host_name(#NAME "b4_" #NT)]] kernel void NAME<4, NT>(__VA_ARGS__);
I2B4(mm4, 1, MM4_ARGS) I2B4(mm4, 2, MM4_ARGS) I2B4(mm4, 3, MM4_ARGS) I2B4(mm4, 4, MM4_ARGS)
I2B4(mm4, 5, MM4_ARGS) I2B4(mm4, 6, MM4_ARGS) I2B4(mm4, 7, MM4_ARGS) I2B4(mm4, 8, MM4_ARGS)
#endif
ALLNT2(delta_in, DIN_ARGS)
ALLNT1(delta_step, DSTEP_ARGS)
ALLNT1(delta_stepg, DSTEP_ARGS, device const bfloat* Z [[buffer(7)]], device const float* NW [[buffer(8)]], device bfloat* X [[buffer(9)]], device atomic_uint* cnt [[buffer(10)]])
ALLNT2(moe_gate_up, GU_ARGS)
ALLNT1(moe_route, ROUTE_ARGS)
ALLNT1(gnorm, GNORM_ARGS)
ALLNT2(moe_down, DOWN_ARGS)
ALLNT1(attn_prep, PREP_ARGS)
ALLNT1(idx_score, SCORE_ARGS)
ALLNT1(idx_topk, TOPK_ARGS)
ALLNT1(attn_decode, ATT_ARGS)
ALLNT1(attn_combine, COMB_ARGS)
ALLNT1(ple_embed, PLEE_ARGS)
ALLNT1(ple_mix, PLEM_ARGS)
ALLNT2(lm_head, LMH_ARGS)
#if FHEAD  // the approximate pre-head on the FHB-bit copy
#define IQH(NT) template [[host_name("lm_headq_" #NT)]] kernel void lm_head<FHB, NT>(LMH_ARGS);
IQH(1) IQH(2) IQH(3) IQH(4) IQH(5) IQH(6) IQH(7) IQH(8)
#endif
ALLNT2(mtp_fuse, MTPFUSE_ARGS)
ALLNT3(out_inject, 0, OUT_ARGS)
ALLNT3(out_inject, 1, OUT_ARGS)
ALLNT3(router, 0, ROUTER_ARGS)
ALLNT3(router, 1, ROUTER_ARGS)
// prefill: NT 0 = runtime token count (P.nt); a large NT where NT only bounds the token index
I1(delta_step, 0, DSTEP_ARGS)
I1(attn_prep, 0, PREP_ARGS)
I2(embed, 4096, EMBED_ARGS)
I1(gnorm, 4096, GNORM_ARGS)
I1(ple_embed, 4096, PLEE_ARGS)
#define IQ(NAME, XM, EM, GR, DENSE, BM) template [[host_name(#NAME)]] kernel void qmm<QBITS, XM, EM, GR, DENSE, BM>(QMM_ARGS);
IQ(qmm_x, 0, 0, 0, 0, 64)
IQ(qmm_x32, 0, 0, 0, 0, 32)
IQ(qmm_hc, 1, 1, 0, 0, 64)
IQ(qmm_mix, 2, 0, 0, 0, 64)
IQ(qmm_f, 0, 1, 0, 0, 64)
IQ(qmm_fd, 0, 1, 0, 1, 64)
IQ(qmm_gu, 0, 2, 0, 0, 64)
IQ(qmm_gug, 0, 2, 1, 0, 32)
IQ(qmm_dng, 0, 0, 1, 0, 32)
IQ(qmm_pair, 0, 3, 0, 0, 64)
IQ(qmm_gug64, 0, 2, 1, 0, 64)
IQ(qmm_dng64, 0, 0, 1, 0, 64)
#endif
