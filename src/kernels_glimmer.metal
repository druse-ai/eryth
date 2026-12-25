// Muse Glimmer 1.5 kernels (dense transformer: [local x3, global] attention, gated attention, SwiGLU, sandwich norms).
// Weights: the official INT4 checkpoint (meta-models/Muse-Glimmer-1.5-30B-INT4), asymmetric 4-bit in groups of 256
// along K: uint8 [N, K/2] (low nibble = even column), fp16 scale and fp16 fractional offset per group; the trained
// weight is bf16((q + offset) * scale) (packed_quant_config.json). Activations are bf16 at the points where the
// Hugging Face modeling code (transformers MuseGlimmer, bf16) rounds them. src/glimmer*.mm compiles this file with
// the model's shapes as macros (glimmer_shape.mm).
#include <metal_stdlib>
using namespace metal;
#ifndef NAX
#define NAX 0
#endif
#if NAX  // Metal 4 tensor ops (neural accelerators, M5 and later): this file compiled a second time, at Metal 4.0
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

#ifndef HID
#define HID 6656
#endif
#ifndef FF
#define FF 19968
#endif
#ifndef NQH
#define NQH 32
#endif
#ifndef NKV
#define NKV 2
#endif
#ifndef HD
#define HD 128
#endif
#ifndef GS
#define GS 256
#endif
#ifndef EPS
#define EPS 1e-5f
#endif
#ifndef PEPS
#define PEPS 1e-8f
#endif
#ifndef QKS
#define QKS 3.87f
#endif
#define UNR _Pragma("clang loop unroll(full)")  // constant-bound loops over register arrays: unrolled, never on the stack
#ifndef MVNSG
#define MVNSG 2   // simdgroups per threadgroup of the multi-row verify matvecs (g_mvn)
#endif
#ifndef GEXACT
#define GEXACT 0  // 1: decode matvecs round every dequantized weight to bf16 as the checkpoint defines it
#endif
#define QD (NQH * HD)
#define KVD (NKV * HD)
#define QKVGD (2 * QD + 2 * KVD)  // q, k, v, gate rows of the fused attention input projection
#define GQA (NQH / NKV)
#define ROWT (HID / 8)            // threads of the per-token row kernels: 8 values each
static_assert(HID % 512 == 0 || HID % 16 == 0, "HID");
static_assert(ROWT % 32 == 0 && ROWT <= 1024, "row kernels: HID / 8 threads in whole simdgroups");
static_assert(HD == 128, "attention kernels: 4 dims per lane");
static_assert(GS % 16 == 0, "group size");

inline float rb(float x) { return float(bfloat(x)); }
inline float sigm(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float silu(float x) { return x / (1.0f + exp(-x)); }
inline float bf_lo(uint w) { return as_type<float>(w << 16); }
inline float bf_hi(uint w) { return as_type<float>(w & 0xffff0000u); }
inline void ld8(device const bfloat* p, thread float* o) {
  uint4 v = *(device const uint4*)p;
  o[0] = bf_lo(v.x); o[1] = bf_hi(v.x); o[2] = bf_lo(v.y); o[3] = bf_hi(v.y);
  o[4] = bf_lo(v.z); o[5] = bf_hi(v.z); o[6] = bf_lo(v.w); o[7] = bf_hi(v.w);
}
inline void st8(device bfloat* p, thread const float* f) {
  UNR for (int i = 0; i < 8; ++i) p[i] = bfloat(f[i]);
}
// sum over the ROWT threads, the same order in every thread
inline float block_sum(float v, threadgroup float* red, uint tid) {
  v = simd_sum(v);
  if (tid % 32 == 0) red[tid / 32] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float s = 0.f;
  for (uint i = 0; i < ROWT / 32; ++i) s += red[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return s;
}

// ---------------------------------------------------------------- embedding
// H = embed_norm(bf16 embedding row) (weightless RMSNorm), X = layer 0's input_layernorm(H)
kernel void g_embed(device const int* ids [[buffer(0)]], device const uchar* W [[buffer(1)]],
                    device const half* S [[buffer(2)]], device const half* O [[buffer(3)]],
                    device bfloat* H [[buffer(4)]], device bfloat* X [[buffer(5)]],
                    device const float* nw [[buffer(6)]], uint t [[threadgroup_position_in_grid]],
                    uint tid [[thread_position_in_threadgroup]]) {
  threadgroup float red[32];
  const int id = ids[t];
  const uint k0 = tid * 8;
  const uint w = *(device const uint*)(W + (ulong)id * (HID / 2) + k0 / 2);
  const float s = float(S[(ulong)id * (HID / GS) + k0 / GS]), o = float(O[(ulong)id * (HID / GS) + k0 / GS]);
  float e[8], ss = 0.f;
  UNR for (int j = 0; j < 8; ++j) { e[j] = rb((float((w >> (4 * j)) & 15u) + o) * s); ss += e[j] * e[j]; }
  const float r = rsqrt(block_sum(ss, red, tid) / HID + EPS);
  float h[8], ss2 = 0.f;
  UNR for (int j = 0; j < 8; ++j) { h[j] = rb(e[j] * r); ss2 += h[j] * h[j]; }
  st8(H + (ulong)t * HID + k0, h);
  const float r2 = rsqrt(block_sum(ss2, red, tid) / HID + EPS);
  UNR for (int j = 0; j < 8; ++j) h[j] = rb(h[j] * r2 * nw[k0 + j]);
  st8(X + (ulong)t * HID + k0, h);
}

// ---------------------------------------------------------------- post-norm + residual + next norm
// Y: a sublayer's output (bf16). H += post_norm(Y); X = next_norm(H). Weights are the multipliers: (1 + w) for the
// centered norms, w for the final norm (the host passes the right one).
kernel void g_post(device const bfloat* Y [[buffer(0)]], device bfloat* H [[buffer(1)]], device bfloat* X [[buffer(2)]],
                   device const float* wpost [[buffer(3)]], device const float* wnext [[buffer(4)]],
                   uint t [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
  threadgroup float red[32];
  const uint k0 = tid * 8;
  const ulong base = (ulong)t * HID + k0;
  float y[8], h[8], ss = 0.f;
  ld8(Y + base, y);
  ld8(H + base, h);
  UNR for (int j = 0; j < 8; ++j) ss += y[j] * y[j];
  const float r = rsqrt(block_sum(ss, red, tid) / HID + PEPS);
  float ss2 = 0.f;
  UNR for (int j = 0; j < 8; ++j) { h[j] = rb(h[j] + rb(y[j] * r * wpost[k0 + j])); ss2 += h[j] * h[j]; }
  st8(H + base, h);
  const float r2 = rsqrt(block_sum(ss2, red, tid) / HID + EPS);
  UNR for (int j = 0; j < 8; ++j) h[j] = rb(h[j] * r2 * wnext[k0 + j]);
  st8(X + base, h);
}

// ---------------------------------------------------------------- decode matvecs (W4A16, groups of 256)
// MLX-style quantized dot: x is prescaled by 16^-i so the masked, unshifted nibble multiplies directly; per group of
// 16 values: s * (sum(x q) + offset * sum(x)) = sum(x (q + offset) s).
struct MVP { uint K; uint ldx; uint ldy; uint nt; uint ends[4]; float omul; float cap; };
#define MV_ARGS device const bfloat* X [[buffer(0)]], device void* Yv [[buffer(1)]], constant MVP& P [[buffer(2)]], \
  device const uchar* W0 [[buffer(3)]], device const half* S0 [[buffer(4)]], device const half* O0 [[buffer(5)]], \
  device const uchar* W1 [[buffer(6)]], device const half* S1 [[buffer(7)]], device const half* O1 [[buffer(8)]], \
  device const uchar* W2 [[buffer(9)]], device const half* S2 [[buffer(10)]], device const half* O2 [[buffer(11)]], \
  device const uchar* W3 [[buffer(12)]], device const half* S3 [[buffer(13)]], device const half* O3 [[buffer(14)]], \
  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
  uint lane [[thread_index_in_simdgroup]]

inline float prescale16(thread const float* x, thread float* xs) {
  float sum = 0.f;
  UNR for (int i = 0; i < 16; ++i) { sum += x[i]; xs[i] = x[i] * (1.0f / float(1u << (4 * (i % 8)))); }
  return sum;
}
inline float qdot16(uint2 w, thread const float* xs) {
  float a = 0.f;
  UNR for (int k = 0; k < 8; ++k) a = fma(xs[k], float(w.x & (15u << (4 * k))), a);
  UNR for (int k = 0; k < 8; ++k) a = fma(xs[8 + k], float(w.y & (15u << (4 * k))), a);
  return a;
}
inline float qdot16x(uint2 w, float s, float o, thread const float* x) {  // GEXACT: bf16 weights
  float a = 0.f;
  UNR for (int k = 0; k < 8; ++k) a = fma(x[k], rb((float((w.x >> (4 * k)) & 15u) + o) * s), a);
  UNR for (int k = 0; k < 8; ++k) a = fma(x[8 + k], rb((float((w.y >> (4 * k)) & 15u) + o) * s), a);
  return a;
}
inline void load16(device const bfloat* p, thread float* x) { ld8(p, x); ld8(p + 8, x + 8); }

template <int NT, int R, int MVW>
inline void mv_rows(device const bfloat* X, uint ldx, device const uchar* W, device const half* S,
                    device const half* O, uint K, uint lr, uint lane, thread float (&acc)[R][NT]) {
  const uint G = K / GS, wpr = K / 2;
  UNR for (int r = 0; r < R; ++r) UNR for (int t = 0; t < NT; ++t) acc[r][t] = 0.f;
  // MVW weights per lane and step (16: one uint2 load, 32: one uint4 load and one scale/offset load for both
  // halves, which share a group); a step covers 32 * MVW of K, the last one may cover less (K a multiple of 512)
  for (uint c = lane * MVW; c < K; c += 32 * MVW) {
    float x[NT][MVW], xs[NT][MVW], xsum[NT][MVW / 16];
    UNR for (int t = 0; t < NT; ++t) UNR for (int hw = 0; hw < MVW / 16; ++hw) {
      load16(X + (ulong)t * ldx + c + 16 * hw, x[t] + 16 * hw);
      xsum[t][hw] = prescale16(x[t] + 16 * hw, xs[t] + 16 * hw);
    }
    UNR for (int r = 0; r < R; ++r) {
      device const uchar* wp = W + (ulong)(lr + r) * wpr + c / 2;
      uint2 w[MVW / 16];
      if (MVW == 32) { const uint4 v = *(device const uint4*)wp; w[0] = v.xy; w[MVW / 16 - 1] = v.zw; }
      else w[0] = *(device const uint2*)wp;
      const float s = float(S[(ulong)(lr + r) * G + c / GS]), o = float(O[(ulong)(lr + r) * G + c / GS]);
      UNR for (int t = 0; t < NT; ++t) UNR for (int hw = 0; hw < MVW / 16; ++hw)
        acc[r][t] += GEXACT ? qdot16x(w[hw], s, o, x[t] + 16 * hw)
                            : s * (qdot16(w[hw], xs[t] + 16 * hw) + o * xsum[t][hw]);
    }
  }
  UNR for (int r = 0; r < R; ++r) UNR for (int t = 0; t < NT; ++t) acc[r][t] = simd_sum(acc[r][t]);
}

// rows of up to 4 matrices stacked (ends: cumulative row counts); bf16 out, or (P.cap > 0) fp32 soft-capped logits
template <int NT, int SNSG, int SR, int MVW> kernel void g_mv(MV_ARGS) {
  const uint row0 = (tg * SNSG + sg) * SR;
  if (row0 >= P.ends[3]) return;
  const uint m = row0 < P.ends[0] ? 0 : row0 < P.ends[1] ? 1 : row0 < P.ends[2] ? 2 : 3;
  const uint lr = row0 - (m ? P.ends[m - 1] : 0);
  device const uchar* W = m == 0 ? W0 : m == 1 ? W1 : m == 2 ? W2 : W3;
  device const half* S = m == 0 ? S0 : m == 1 ? S1 : m == 2 ? S2 : S3;
  device const half* O = m == 0 ? O0 : m == 1 ? O1 : m == 2 ? O2 : O3;
  float acc[SR][NT];
  mv_rows<NT, SR, MVW>(X, P.ldx, W, S, O, P.K, lr, lane, acc);
  if (lane < (uint)SR * NT) {
    const uint r = lane / NT, t = lane % NT;
    float v = 0.f;
    UNR for (int i = 0; i < SR; ++i) UNR for (int j = 0; j < NT; ++j) if ((uint)i == r && (uint)j == t) v = acc[i][j];
    if (t < P.nt) {
      if (P.cap > 0.f) ((device float*)Yv)[(ulong)t * P.ldy + row0 + r] = P.cap * precise::tanh(v * P.omul / P.cap);
      else ((device bfloat*)Yv)[(ulong)t * P.ldy + row0 + r] = bfloat(v);
    }
  }
}
// gate (W0) and up (W1) rows together: act = bf16(silu(gate)) * bf16(up), each rounded as the bf16 model does
template <int NT, int SNSG, int SR, int MVW> kernel void g_mvgu(MV_ARGS) {
  const uint row0 = (tg * SNSG + sg) * SR;
  if (row0 >= P.ends[0]) return;
  float ag[SR][NT], au[SR][NT];
  mv_rows<NT, SR, MVW>(X, P.ldx, W0, S0, O0, P.K, row0, lane, ag);
  mv_rows<NT, SR, MVW>(X, P.ldx, W1, S1, O1, P.K, row0, lane, au);
  if (lane < (uint)SR * NT) {
    const uint r = lane / NT, t = lane % NT;
    float g = 0.f, u = 0.f;
    UNR for (int i = 0; i < SR; ++i) UNR for (int j = 0; j < NT; ++j) if ((uint)i == r && (uint)j == t) { g = ag[i][j]; u = au[i][j]; }
    if (t < P.nt) ((device bfloat*)Yv)[(ulong)t * P.ldy + row0 + r] = bfloat(rb(rb(silu(rb(g))) * rb(u)));
  }
}
// g_mv_1_<simdgroups>_<rows>_<weights per lane> (Glimmer::mv picks the shape per matrix)
template [[host_name("g_mv_1_1_1_16")]] kernel void g_mv<1, 1, 1, 16>(MV_ARGS);
template [[host_name("g_mvgu_1_1_1_16")]] kernel void g_mvgu<1, 1, 1, 16>(MV_ARGS);
template [[host_name("g_mv_1_1_1_32")]] kernel void g_mv<1, 1, 1, 32>(MV_ARGS);
template [[host_name("g_mvgu_1_1_1_32")]] kernel void g_mvgu<1, 1, 1, 32>(MV_ARGS);
template [[host_name("g_mv_1_1_2_16")]] kernel void g_mv<1, 1, 2, 16>(MV_ARGS);
template [[host_name("g_mvgu_1_1_2_16")]] kernel void g_mvgu<1, 1, 2, 16>(MV_ARGS);
template [[host_name("g_mv_1_1_2_32")]] kernel void g_mv<1, 1, 2, 32>(MV_ARGS);
template [[host_name("g_mvgu_1_1_2_32")]] kernel void g_mvgu<1, 1, 2, 32>(MV_ARGS);
template [[host_name("g_mv_1_1_4_16")]] kernel void g_mv<1, 1, 4, 16>(MV_ARGS);
template [[host_name("g_mvgu_1_1_4_16")]] kernel void g_mvgu<1, 1, 4, 16>(MV_ARGS);
template [[host_name("g_mv_1_1_4_32")]] kernel void g_mv<1, 1, 4, 32>(MV_ARGS);
template [[host_name("g_mvgu_1_1_4_32")]] kernel void g_mvgu<1, 1, 4, 32>(MV_ARGS);
template [[host_name("g_mv_1_2_1_16")]] kernel void g_mv<1, 2, 1, 16>(MV_ARGS);
template [[host_name("g_mvgu_1_2_1_16")]] kernel void g_mvgu<1, 2, 1, 16>(MV_ARGS);
template [[host_name("g_mv_1_2_1_32")]] kernel void g_mv<1, 2, 1, 32>(MV_ARGS);
template [[host_name("g_mvgu_1_2_1_32")]] kernel void g_mvgu<1, 2, 1, 32>(MV_ARGS);
template [[host_name("g_mv_1_2_2_16")]] kernel void g_mv<1, 2, 2, 16>(MV_ARGS);
template [[host_name("g_mvgu_1_2_2_16")]] kernel void g_mvgu<1, 2, 2, 16>(MV_ARGS);
template [[host_name("g_mv_1_2_2_32")]] kernel void g_mv<1, 2, 2, 32>(MV_ARGS);
template [[host_name("g_mvgu_1_2_2_32")]] kernel void g_mvgu<1, 2, 2, 32>(MV_ARGS);
template [[host_name("g_mv_1_2_4_16")]] kernel void g_mv<1, 2, 4, 16>(MV_ARGS);
template [[host_name("g_mvgu_1_2_4_16")]] kernel void g_mvgu<1, 2, 4, 16>(MV_ARGS);
template [[host_name("g_mv_1_2_4_32")]] kernel void g_mv<1, 2, 4, 32>(MV_ARGS);
template [[host_name("g_mvgu_1_2_4_32")]] kernel void g_mvgu<1, 2, 4, 32>(MV_ARGS);
template [[host_name("g_mv_1_4_1_16")]] kernel void g_mv<1, 4, 1, 16>(MV_ARGS);
template [[host_name("g_mvgu_1_4_1_16")]] kernel void g_mvgu<1, 4, 1, 16>(MV_ARGS);
template [[host_name("g_mv_1_4_1_32")]] kernel void g_mv<1, 4, 1, 32>(MV_ARGS);
template [[host_name("g_mvgu_1_4_1_32")]] kernel void g_mvgu<1, 4, 1, 32>(MV_ARGS);
template [[host_name("g_mv_1_4_2_16")]] kernel void g_mv<1, 4, 2, 16>(MV_ARGS);
template [[host_name("g_mvgu_1_4_2_16")]] kernel void g_mvgu<1, 4, 2, 16>(MV_ARGS);
template [[host_name("g_mv_1_4_2_32")]] kernel void g_mv<1, 4, 2, 32>(MV_ARGS);
template [[host_name("g_mvgu_1_4_2_32")]] kernel void g_mvgu<1, 4, 2, 32>(MV_ARGS);
template [[host_name("g_mv_1_4_4_16")]] kernel void g_mv<1, 4, 4, 16>(MV_ARGS);
template [[host_name("g_mvgu_1_4_4_16")]] kernel void g_mvgu<1, 4, 4, 16>(MV_ARGS);
template [[host_name("g_mv_1_4_4_32")]] kernel void g_mv<1, 4, 4, 32>(MV_ARGS);
template [[host_name("g_mvgu_1_4_4_32")]] kernel void g_mvgu<1, 4, 4, 32>(MV_ARGS);

// ---------------------------------------------------------------- multi-row matvecs (verify passes, the drafter)
// NT rows of x at once, weights read once. Row t of x gets exactly the sums g_mv<1> gives it alone: the same fma chain
// over each 16 values, group sum, K order per lane (MVW below) and simd_sum. The chain multiplies x (bf16, read as is) by the codes
// q in 0..15 where g_mv<1> multiplies xs = x * 16^-k by the masked word q << 4k: both products are exact in fp32 (8 by
// 4 significant bits) and equal, so every fma rounds the same (for |x| >= 2^-98, where xs is still a normal float). A
// verify row therefore equals the decode pass at its position bit for bit. g_xs writes each 16 values' sum (XSUM, in
// g_mv<1>'s order); each lane keeps its 2 weight rows' codes of a 16-value chunk in registers and runs over the rows.
struct XSP { uint K; uint ldx; uint nt; };
kernel void g_xs(device const bfloat* X [[buffer(0)]], device float* XSUM [[buffer(2)]], constant XSP& P [[buffer(3)]],
                 uint gid [[thread_position_in_grid]]) {
  const uint per = P.K / 16, t = gid / per, c = (gid % per) * 16;
  if (t >= P.nt) return;
  float x[16], xs[16];
  load16(X + (ulong)t * P.ldx + c, x);
  XSUM[(ulong)t * per + c / 16] = prescale16(x, xs);
}
#define MVN_ARGS device const bfloat* X [[buffer(0)]], device void* Yv [[buffer(1)]], constant MVP& P [[buffer(2)]], \
  device const uchar* W0 [[buffer(3)]], device const half* S0 [[buffer(4)]], device const half* O0 [[buffer(5)]], \
  device const uchar* W1 [[buffer(6)]], device const half* S1 [[buffer(7)]], device const half* O1 [[buffer(8)]], \
  device const uchar* W2 [[buffer(9)]], device const half* S2 [[buffer(10)]], device const half* O2 [[buffer(11)]], \
  device const uchar* W3 [[buffer(12)]], device const half* S3 [[buffer(13)]], device const half* O3 [[buffer(14)]], \
  device const float* XSUM [[buffer(15)]], uint tg [[threadgroup_position_in_grid]], \
  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]

// MVW: the weights per lane of the g_mv<1> shape this matrix decodes with (16 or 32), so each lane sums the same 16-value
// chunks of K in the same order as there (chunks lane * MVW + 16 * hw, steps of 32 * MVW), and simd_sum adds the same
// per-lane partials
template <int NT, int MVW>
inline void mvn_rows(device const bfloat* X, uint ldx, device const float* XSUM, device const uchar* W, device const half* S,
                     device const half* O, uint K, uint lr, uint lane, thread float (&acc)[2][NT]) {
  const uint G = K / GS, wpr = K / 2, per = K / 16;
  UNR for (int r = 0; r < 2; ++r) UNR for (int t = 0; t < NT; ++t) acc[r][t] = 0.f;
  for (uint c0 = lane * MVW; c0 < K; c0 += 32 * MVW) UNR for (int hw = 0; hw < MVW / 16; ++hw) {
    const uint c = c0 + 16 * hw;
    float q[2][16], s[2], o[2];
    uint2 wr[2];
    UNR for (int r = 0; r < 2; ++r) {
      const uint2 w = *(device const uint2*)(W + (ulong)(lr + r) * wpr + c / 2);
      wr[r] = w;
      s[r] = float(S[(ulong)(lr + r) * G + c / GS]); o[r] = float(O[(ulong)(lr + r) * G + c / GS]);
      UNR for (int h = 0; h < 2; ++h) {  // byte b: low nibble value 2b, high nibble 2b + 1
        const uint u = h ? w.y : w.x;
        const float4 lo = float4(as_type<uchar4>(u & 0x0F0F0F0Fu)), hi = float4(as_type<uchar4>((u >> 4) & 0x0F0F0F0Fu));
        UNR for (int b = 0; b < 4; ++b) { q[r][8 * h + 2 * b] = lo[b]; q[r][8 * h + 2 * b + 1] = hi[b]; }
      }
    }
    UNR for (int t = 0; t < NT; ++t) {
      float x[16];
      device const uint4* xp = (device const uint4*)(X + (ulong)t * ldx + c);
      UNR for (int i = 0; i < 2; ++i) {
        const uint4 v = xp[i];
        UNR for (int j = 0; j < 4; ++j) { x[8 * i + 2 * j] = as_type<float>(v[j] << 16); x[8 * i + 2 * j + 1] = as_type<float>(v[j] & 0xFFFF0000u); }
      }
      const float xsum = XSUM[(ulong)t * per + c / 16];
      UNR for (int r = 0; r < 2; ++r) {
        if (GEXACT) { acc[r][t] += qdot16x(wr[r], s[r], o[r], x); continue; }  // g_mv<1>'s GEXACT sum
        float a = 0.f;
        UNR for (int k = 0; k < 16; ++k) a = fma(x[k], q[r][k], a);
        acc[r][t] += s[r] * (a + o[r] * xsum);
      }
    }
  }
  UNR for (int r = 0; r < 2; ++r) UNR for (int t = 0; t < NT; ++t) acc[r][t] = simd_sum(acc[r][t]);
}
// as g_mv: bf16 out, P.cap > 0: soft-capped fp32 logits, else P.omul > 0: fp32 logits times omul
template <int NT, int MVW> kernel void g_mvn(MVN_ARGS) {
  const uint row0 = (tg * MVNSG + sg) * 2;
  if (row0 >= P.ends[3]) return;
  const uint m = row0 < P.ends[0] ? 0 : row0 < P.ends[1] ? 1 : row0 < P.ends[2] ? 2 : 3;
  const uint lr = row0 - (m ? P.ends[m - 1] : 0);
  device const uchar* W = m == 0 ? W0 : m == 1 ? W1 : m == 2 ? W2 : W3;
  device const half* S = m == 0 ? S0 : m == 1 ? S1 : m == 2 ? S2 : S3;
  device const half* O = m == 0 ? O0 : m == 1 ? O1 : m == 2 ? O2 : O3;
  float acc[2][NT];
  mvn_rows<NT, MVW>(X, P.ldx, XSUM, W, S, O, P.K, lr, lane, acc);
  UNR for (int r = 0; r < 2; ++r) UNR for (int t = 0; t < NT; ++t) {
    if ((uint)((r * NT + t) % 32) != lane || (uint)t >= P.nt) continue;
    const float v = acc[r][t];
    const ulong i = (ulong)t * P.ldy + row0 + r;
    if (P.cap > 0.f) ((device float*)Yv)[i] = P.cap * precise::tanh(v * P.omul / P.cap);
    else if (P.omul > 0.f) ((device float*)Yv)[i] = v * P.omul;
    else ((device bfloat*)Yv)[i] = bfloat(v);
  }
}
template <int NT, int MVW> kernel void g_mvgun(MVN_ARGS) {
  const uint row0 = (tg * MVNSG + sg) * 2;
  if (row0 >= P.ends[0]) return;
  float ag[2][NT], au[2][NT];
  mvn_rows<NT, MVW>(X, P.ldx, XSUM, W0, S0, O0, P.K, row0, lane, ag);
  mvn_rows<NT, MVW>(X, P.ldx, XSUM, W1, S1, O1, P.K, row0, lane, au);
  UNR for (int r = 0; r < 2; ++r) UNR for (int t = 0; t < NT; ++t) {
    if ((uint)((r * NT + t) % 32) != lane || (uint)t >= P.nt) continue;
    ((device bfloat*)Yv)[(ulong)t * P.ldy + row0 + r] = bfloat(rb(rb(silu(rb(ag[r][t]))) * rb(au[r][t])));
  }
}
#define IMVN(NT) template [[host_name("g_mvn_" #NT)]] kernel void g_mvn<NT, 16>(MVN_ARGS); \
  template [[host_name("g_mvgun_" #NT)]] kernel void g_mvgun<NT, 16>(MVN_ARGS); \
  template [[host_name("g_mvn_" #NT "_32")]] kernel void g_mvn<NT, 32>(MVN_ARGS); \
  template [[host_name("g_mvgun_" #NT "_32")]] kernel void g_mvgun<NT, 32>(MVN_ARGS);
IMVN(2) IMVN(3) IMVN(4) IMVN(5) IMVN(6) IMVN(7) IMVN(8) IMVN(9) IMVN(10) IMVN(11) IMVN(12) IMVN(13) IMVN(14) IMVN(15) IMVN(16)

// rows of bf16 (rows x cols, row strides src_ld, dst_ld) copied: the tapped hidden states for the drafter
struct CPP { uint rows; uint cols; uint src_ld; uint dst_ld; };
kernel void g_copy(device const bfloat* src [[buffer(0)]], device bfloat* dst [[buffer(1)]], constant CPP& P [[buffer(2)]],
                   uint gid [[thread_position_in_grid]]) {
  const uint per = P.cols / 8, r = gid / per, c = (gid % per) * 8;
  if (r >= P.rows) return;
  *(device uint4*)(dst + (ulong)r * P.dst_ld + c) = *(device const uint4*)(src + (ulong)r * P.src_ld + c);
}

// ---------------------------------------------------------------- argmax (first maximum)
// one threadgroup per row of n logits: out[row] is its argmax (a decode pass's: the next pass's input token);
// hist[row]: the same, kept for the host
kernel void g_argmax(device const float* L0 [[buffer(0)]], device int* out [[buffer(1)]], constant uint& n [[buffer(2)]],
                     device int* hist [[buffer(3)]], uint row [[threadgroup_position_in_grid]],
                     uint tid [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float bv[32]; threadgroup int bi[32];
  device const float* L = L0 + (ulong)row * n;  // one row of logits per threadgroup
  float v = -INFINITY; int idx = 0x7fffffff;
  for (uint i = tid; i < n; i += 1024) { float x = L[i]; if (x > v) { v = x; idx = (int)i; } }
  for (uint o = 16; o > 0; o /= 2) {
    float v2 = simd_shuffle_xor(v, o); int i2 = simd_shuffle_xor(idx, o);
    if (v2 > v || (v2 == v && i2 < idx)) { v = v2; idx = i2; }
  }
  if (lane == 0) { bv[sg] = v; bi[sg] = idx; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    UNR for (int s = 1; s < 32; ++s) if (bv[s] > v || (bv[s] == v && bi[s] < idx)) { v = bv[s]; idx = bi[s]; }
    out[row] = idx;
    hist[row] = idx;
  }
}

// ---------------------------------------------------------------- q/k norm, RoPE, KV write
// One simdgroup per (head, token). q heads: qk_norm (weightless RMSNorm) * qk_scale_factor, k heads: qk_norm; both
// rotated (rotate_half, bf16 cos/sin) on local layers; K and V go to the cache at slot pos % cap.
struct QKP { uint pos0; uint nt; uint rope; uint cap; };
kernel void g_qk(device const bfloat* QKVG [[buffer(0)]], device bfloat* Q [[buffer(1)]], device bfloat* Kc [[buffer(2)]],
                 device bfloat* Vc [[buffer(3)]], device const float* invf [[buffer(4)]], constant QKP& P [[buffer(5)]],
                 uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint j = g.x, t = g.y;
  if (t >= P.nt) return;
  const uint pos = P.pos0 + t, slot = pos % P.cap;
  const bool isq = j < NQH;
  const uint kh = isq ? 0 : j - NQH;
  device const bfloat* src = QKVG + (ulong)t * QKVGD + (isq ? j * HD : QD + kh * HD);
  float x[4], ss = 0.f;
  UNR for (int i = 0; i < 4; ++i) { x[i] = float(src[lane + 32 * i]); ss += x[i] * x[i]; }
  const float r = rsqrt(simd_sum(ss) / HD + EPS);
  UNR for (int i = 0; i < 4; ++i) { x[i] = rb(x[i] * r); if (isq) x[i] = rb(x[i] * QKS); }
  if (P.rope) {  // dims d < 64 pair with d + 64: lane holds (lane, lane + 64) and (lane + 32, lane + 96)
    float y[4];
    UNR for (int i = 0; i < 2; ++i) {
      const float f = float(pos) * invf[lane + 32 * i];
      const float c = rb(precise::cos(f)), s = rb(precise::sin(f));
      y[i] = rb(rb(x[i] * c) + rb(-x[i + 2] * s));
      y[i + 2] = rb(rb(x[i + 2] * c) + rb(x[i] * s));
    }
    UNR for (int i = 0; i < 4; ++i) x[i] = y[i];
  }
  if (isq) {
    UNR for (int i = 0; i < 4; ++i) Q[(ulong)t * QD + j * HD + lane + 32 * i] = bfloat(x[i]);
  } else {
    device const bfloat* vs = QKVG + (ulong)t * QKVGD + QD + KVD + kh * HD;
    const ulong o = ((ulong)kh * P.cap + slot) * HD;
    UNR for (int i = 0; i < 4; ++i) { Kc[o + lane + 32 * i] = bfloat(x[i]); Vc[o + lane + 32 * i] = vs[lane + 32 * i]; }
  }
}

// ---------------------------------------------------------------- decode attention (one query row)
// The GQA heads that share a KV head are the rows of a small matrix product: S[heads, 8 keys] = Q K^T and
// O[heads, HD] += P V run as bf16 simdgroup MMAs with fp32 accumulation, straight from the bf16 cache. Threadgroup:
// (key block, KV head), 4 simdgroups taking every 4th group of 8 keys, each with its own online softmax; every
// simdgroup's (m, l, o) is one partial for g_attn_comb. Keys are visited in 8-aligned absolute positions (slots of 8
// are contiguous: the cache capacities are multiples of 8); keys outside [klo, khi] are masked.
#define RF (GQA / 8)
static_assert(GQA % 8 == 0, "decode attention: heads per KV head in whole 8-row fragments");
// A pass of several rows (a verify pass) gives each row its own parameters (grid z = row): the row computes exactly
// what a one-row pass at its position computes. poff: the row's partials in `part`.
struct ADP { uint klo; uint khi; uint cap; uint kb; uint nblk; uint kbase; uint poff; uint pad; };
kernel void g_attn_dec(device const bfloat* Q0 [[buffer(0)]], device const bfloat* Kc [[buffer(1)]],
                       device const bfloat* Vc [[buffer(2)]], device float* part0 [[buffer(3)]], constant ADP* PA [[buffer(4)]],
                       uint3 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  constant ADP& P = PA[g.z];
  const uint b = g.x, kh = g.y;
  if (b >= P.nblk) return;
  device const bfloat* Q = Q0 + (ulong)g.z * QD;
  device float* part = part0 + P.poff;
  simdgroup_bfloat8x8 qf[RF][HD / 8];
  UNR for (int r = 0; r < RF; ++r)
    UNR for (int d = 0; d < HD / 8; ++d) simdgroup_load(qf[r][d], Q + (kh * GQA + 8 * r) * HD + 8 * d, HD);
  const uint qid = lane / 4;
  const uint fn = (qid & 2) * 2 + (lane % 2) * 2;
  const float scale = rsqrt(float(HD));
  float m[RF], l[RF];
  simdgroup_float8x8 of[RF][HD / 8];
  UNR for (int r = 0; r < RF; ++r) {
    m[r] = -INFINITY; l[r] = 0.f;
    UNR for (int d = 0; d < HD / 8; ++d) of[r][d] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
  }
  device const bfloat* Kh = Kc + (ulong)kh * P.cap * HD;
  device const bfloat* Vh = Vc + (ulong)kh * P.cap * HD;
  const uint s0 = P.kbase + b * P.kb, s1 = min(s0 + P.kb, P.khi + 1);
  // K and V of 8 keys as 16 + 16 fragments, both loaded at the top of a step (one memory latency per step; loading
  // the next step's as well, double-buffered in registers, measured slower at long depth)
  simdgroup_bfloat8x8 kt[HD / 8], vt[HD / 8];
  auto ld = [&](thread simdgroup_bfloat8x8* k, thread simdgroup_bfloat8x8* v, uint p) {
    const ulong slot = p % P.cap;
    UNR for (int d = 0; d < HD / 8; ++d) {
      simdgroup_load(k[d], Kh + slot * HD + 8 * d, HD, ulong2(0, 0), true);
      simdgroup_load(v[d], Vh + slot * HD + 8 * d, HD);
    }
  };
  uint p0 = s0 + 8 * sg;
  if (p0 < s1) ld(kt, vt, p0);
  for (; p0 < s1; p0 += 32) {
    simdgroup_float8x8 sf[RF];
    UNR for (int r = 0; r < RF; ++r) sf[r] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    UNR for (int d = 0; d < HD / 8; ++d)
      UNR for (int r = 0; r < RF; ++r) simdgroup_multiply_accumulate(sf[r], qf[r][d], kt[d], sf[r]);
    simdgroup_bfloat8x8 pf[RF];
    UNR for (int r = 0; r < RF; ++r) {
      float x[2], mx = -INFINITY;
      UNR for (int c = 0; c < 2; ++c) {
        const uint key = p0 + fn + c;
        x[c] = (key < P.klo || key > P.khi) ? -INFINITY : sf[r].thread_elements()[c] * scale;
        mx = max(mx, x[c]);
      }
      mx = max(mx, simd_shuffle_xor(mx, 1));
      mx = max(mx, simd_shuffle_xor(mx, 8));
      const float mn = max(m[r], mx);
      const float alpha = m[r] == -INFINITY ? 0.f : exp(m[r] - mn);
      const float p0_ = x[0] == -INFINITY ? 0.f : exp(x[0] - mn), p1_ = x[1] == -INFINITY ? 0.f : exp(x[1] - mn);
      float rs = p0_ + p1_;
      rs += simd_shuffle_xor(rs, 1);
      rs += simd_shuffle_xor(rs, 8);
      l[r] = l[r] * alpha + rs;
      m[r] = mn;
      UNR for (int d = 0; d < HD / 8; ++d) { of[r][d].thread_elements()[0] *= alpha; of[r][d].thread_elements()[1] *= alpha; }
      pf[r] = make_filled_simdgroup_matrix<bfloat, 8, 8>(bfloat(0.f));
      pf[r].thread_elements()[0] = bfloat(p0_); pf[r].thread_elements()[1] = bfloat(p1_);
    }
    UNR for (int d = 0; d < HD / 8; ++d)
      UNR for (int r = 0; r < RF; ++r) simdgroup_multiply_accumulate(of[r][d], pf[r], vt[d], of[r][d]);
    if (p0 + 32 < s1) ld(kt, vt, p0 + 32);
  }
  // merge the 4 simdgroups' (m, l, o) in threadgroup memory: one partial per key block
  threadgroup float tm[4][GQA], tl[4][GQA], to[GQA * HD];
  const uint fm = (qid & 4) + ((lane / 2) % 4), tid = sg * 32 + lane;
  UNR for (int r = 0; r < RF; ++r)
    if ((lane & 9) == 0) { tm[sg][8 * r + fm] = m[r]; tl[sg][8 * r + fm] = l[r]; }
  for (uint i = tid; i < GQA * HD; i += 128) to[i] = 0.f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float f[RF];
  UNR for (int r = 0; r < RF; ++r) {
    const uint row = 8 * r + fm;
    const float M = max(max(tm[0][row], tm[1][row]), max(tm[2][row], tm[3][row]));
    f[r] = m[r] == -INFINITY ? 0.f : exp(m[r] - M);
  }
  for (uint s = 0; s < 4; ++s) {
    if (sg == s)
      UNR for (int r = 0; r < RF; ++r)
        UNR for (int d = 0; d < HD / 8; ++d) {
          threadgroup float* t = to + (8 * r + fm) * HD + 8 * d + fn;
          t[0] += of[r][d].thread_elements()[0] * f[r];
          t[1] += of[r][d].thread_elements()[1] * f[r];
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint i = tid; i < GQA * (HD + 2); i += 128) {
    const uint row = i / (HD + 2), c = i % (HD + 2);
    const float M = max(max(tm[0][row], tm[1][row]), max(tm[2][row], tm[3][row]));
    float v;
    if (c == 0) v = M;
    else if (c == 1) {
      v = 0.f;
      for (uint s = 0; s < 4; ++s) v += tm[s][row] == -INFINITY ? 0.f : tl[s][row] * exp(tm[s][row] - M);
    } else v = to[row * HD + c - 2];
    part[((ulong)(kh * GQA + row) * P.nblk + b) * (HD + 2) + c] = v;
  }
}
// merge the key blocks of one q head; out = bf16(attn) * bf16(sigmoid(gate)), rounded as the bf16 model does
kernel void g_attn_comb(device const float* part0 [[buffer(0)]], device const bfloat* QKVG0 [[buffer(1)]],
                        device bfloat* Oin0 [[buffer(2)]], constant ADP* PA [[buffer(3)]],
                        uint2 hg [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
  const uint h = hg.x;
  constant ADP& P = PA[hg.y];
  device const float* part = part0 + P.poff;
  device const bfloat* QKVG = QKVG0 + (ulong)hg.y * QKVGD;
  device bfloat* Oin = Oin0 + (ulong)hg.y * QD;
  const uint np = P.nblk;
  device const float* pp = part + (ulong)h * np * (HD + 2);
  float M = -INFINITY;
  for (uint b = 0; b < np; ++b) M = max(M, pp[b * (HD + 2)]);
  float L = 0.f, o = 0.f;
  for (uint b = 0; b < np; ++b) {
    const float mb = pp[b * (HD + 2)];
    if (mb == -INFINITY) continue;
    const float f = exp(mb - M);
    L += pp[b * (HD + 2) + 1] * f;
    o += pp[b * (HD + 2) + 2 + d] * f;
  }
  const float gte = float(QKVG[QD + 2 * KVD + h * HD + d]);
  Oin[h * HD + d] = bfloat(rb(rb(o / L) * rb(sigm(gte))));
}

// ---------------------------------------------------------------- prefill matmul (simdgroup matrix)
// Y[M, N] = X[M, K] W^T: BM x BN tiles, K steps of BK, weights dequantized exactly (bf16((q + offset) * scale), then
// half) into threadgroup memory, bf16 activations as half (clamped), fp32 accumulation. EM 0: up to 4 stacked
// matrices (ends), bf16 out. EM 2: SwiGLU, W0 gate and W1 up rows in one tile (BN/2 each).
struct MMP { uint M; uint K; uint ldx; uint ldy; uint ends[4]; float omul; float cap; };
#define MM_ARGS device const bfloat* X [[buffer(0)]], device bfloat* Y [[buffer(1)]], constant MMP& P [[buffer(2)]], \
  device const uchar* W0 [[buffer(3)]], device const half* S0 [[buffer(4)]], device const half* O0 [[buffer(5)]], \
  device const uchar* W1 [[buffer(6)]], device const half* S1 [[buffer(7)]], device const half* O1 [[buffer(8)]], \
  device const uchar* W2 [[buffer(9)]], device const half* S2 [[buffer(10)]], device const half* O2 [[buffer(11)]], \
  device const uchar* W3 [[buffer(12)]], device const half* S3 [[buffer(13)]], device const half* O3 [[buffer(14)]], \
  uint3 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
  uint sg [[simdgroup_index_in_threadgroup]]

template <int TM, int TN, int BK, int LDX, int LDW>
inline void mm_step(thread simdgroup_float8x8 (&acc)[TM][TN], threadgroup const half* xs, threadgroup const half* ws) {
  UNR for (int kk = 0; kk < BK; kk += 8) {
    simdgroup_half8x8 a[TM], b[TN];
    UNR for (int i = 0; i < TM; ++i) simdgroup_load(a[i], xs + i * 8 * LDX + kk, LDX);
    UNR for (int j = 0; j < TN; ++j) simdgroup_load(b[j], ws + j * 8 * LDW + kk, LDW, ulong2(0, 0), true);
    UNR for (int i = 0; i < TM; ++i)
      UNR for (int j = 0; j < TN; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
  }
}

template <int EM, int BM, int BN, int BK, int SGM, int SGN>
kernel void g_mm(MM_ARGS) {
  constexpr int NTH = SGM * SGN * 32;
  constexpr int LDX = BK + 8, LDW = BK + 8;
  constexpr int OC = EM == 2 ? BN / 2 : BN;
  constexpr int XS = BM * LDX, WS = BN * LDW;
  constexpr int EPI = EM == 2 ? BM * OC * 2 : 0;
  constexpr int SM = (XS + WS) > EPI ? (XS + WS) : EPI;
  threadgroup half smem[SM];
  threadgroup half* Xs = smem;
  threadgroup half* Ws = smem + XS;
  const uint m0 = tgp.x * BM;
  const uint n0 = tgp.y * OC;  // first output column (row of the stacked weights, or gate/up row for EM 2)
  if (m0 >= P.M) return;
  const uint mcount = min((uint)BM, P.M - m0);
  // which matrix (EM 0): tiles do not straddle the stacked matrices (the host checks ends % BN)
  uint mi = 0, nloc = n0, Nall = EM == 2 ? P.ends[0] : P.ends[3];
  if (EM == 0) { mi = n0 < P.ends[0] ? 0 : n0 < P.ends[1] ? 1 : n0 < P.ends[2] ? 2 : 3; nloc = n0 - (mi ? P.ends[mi - 1] : 0); }
  if (n0 >= Nall) return;
  constexpr int XPT = BM * BK / NTH, XTR = BK / XPT;
  static_assert(XPT % 8 == 0, "XPT");
  const uint xr = tid / XTR, xc = (tid % XTR) * XPT;
  const bool xvalid = xr < mcount;
  device const bfloat* Xp = X + (ulong)(m0 + (xvalid ? xr : 0)) * P.ldx + xc;
  constexpr int WPT = BN * BK / NTH, WTR = BK / WPT;
  static_assert(WPT == 8 || WPT == 16 || WPT == 32, "WPT");
  const uint wr = tid / WTR, wc = (tid % WTR) * WPT;
  device const uchar* Wp; device const half* Sp; device const half* Op;
  uint wrow;
  if (EM == 2) {
    const bool up = wr >= (uint)OC;
    wrow = n0 + (up ? wr - OC : wr);
    Wp = up ? W1 : W0; Sp = up ? S1 : S0; Op = up ? O1 : O0;
  } else {
    wrow = nloc + wr;
    Wp = mi == 0 ? W0 : mi == 1 ? W1 : mi == 2 ? W2 : W3;
    Sp = mi == 0 ? S0 : mi == 1 ? S1 : mi == 2 ? S2 : S3;
    Op = mi == 0 ? O0 : mi == 1 ? O1 : mi == 2 ? O2 : O3;
  }
  const uint G = P.K / GS;
  Wp += (ulong)wrow * (P.K / 2) + wc / 2;
  Sp += (ulong)wrow * G; Op += (ulong)wrow * G;

  constexpr int RM = BM / SGM, CN = BN / SGN, TM = RM / 8, TN = CN / 8;
  const uint sm = sg / SGN, sn = sg % SGN;
  simdgroup_float8x8 acc[TM][TN];
  UNR for (int i = 0; i < TM; ++i) UNR for (int j = 0; j < TN; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);

  uint4 xq[XPT / 8];
  uint wq[WPT / 8];
  float s = 0.f, o = 0.f;
  auto fetch = [&](uint k0) {
    if (xvalid) UNR for (int i = 0; i < XPT / 8; ++i) xq[i] = *(device const uint4*)(Xp + k0 + 8 * i);
    if (WPT == 8) wq[0] = *(device const uint*)(Wp + k0 / 2);
    else if (WPT == 16) { uint2 v = *(device const uint2*)(Wp + k0 / 2); wq[0] = v.x; wq[WPT / 8 - 1] = v.y; }
    else {
      uint4 v = *(device const uint4*)(Wp + k0 / 2);
      wq[0] = v.x; wq[min(1, WPT / 8 - 1)] = v.y; wq[min(2, WPT / 8 - 1)] = v.z; wq[WPT / 8 - 1] = v.w;
    }
    s = float(Sp[(k0 + wc) / GS]); o = float(Op[(k0 + wc) / GS]);
  };
  auto store = [&]() {
    UNR for (int i = 0; i < XPT / 8; ++i) {
      float f[8];
      if (!xvalid) UNR for (int j = 0; j < 8; ++j) f[j] = 0.f;
      else {
        uint w4[4] = {xq[i].x, xq[i].y, xq[i].z, xq[i].w};
        UNR for (int j = 0; j < 4; ++j) { f[2 * j] = bf_lo(w4[j]); f[2 * j + 1] = bf_hi(w4[j]); }
      }
      threadgroup half4* d = (threadgroup half4*)(Xs + xr * LDX + xc + 8 * i);
      d[0] = half4(clamp(float4(f[0], f[1], f[2], f[3]), -65504.f, 65504.f));
      d[1] = half4(clamp(float4(f[4], f[5], f[6], f[7]), -65504.f, 65504.f));
    }
    UNR for (int g4 = 0; g4 < WPT / 4; ++g4) {
      half4 hv;
      UNR for (int i = 0; i < 4; ++i) {
        const int j = 4 * g4 + i;
        const uint q = (wq[j / 8] >> (4 * (j % 8))) & 15u;
        hv[i] = half(rb((float(q) + o) * s));
      }
      *(threadgroup half4*)(Ws + wr * LDW + wc + 4 * g4) = hv;
    }
  };
  fetch(0);
  for (uint k0 = 0; k0 < P.K; k0 += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    store();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 + BK < P.K) fetch(k0 + BK);
    mm_step<TM, TN, BK, LDX, LDW>(acc, Xs + sm * RM * LDX, Ws + sn * CN * LDW);
  }
  const uint lane = tid % 32, qid = lane / 4;
  const uint fm = (qid & 4) + ((lane / 2) % 4), fn = (qid & 2) * 2 + (lane % 2) * 2;
  if (EM == 2) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* Cs = (threadgroup float*)smem;  // BM x OC up values
    UNR for (int i = 0; i < TM; ++i)
      UNR for (int j = 0; j < TN; ++j) {
        const uint c = sn * CN + j * 8 + fn;
        if (c < (uint)OC) continue;
        auto e = acc[i][j].thread_elements();
        const uint r = sm * RM + i * 8 + fm;
        Cs[r * OC + c - OC] = e[0]; Cs[r * OC + c - OC + 1] = e[1];
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    UNR for (int i = 0; i < TM; ++i)
      UNR for (int j = 0; j < TN; ++j) {
        const uint c = sn * CN + j * 8 + fn;
        if (c >= (uint)OC) continue;
        auto e = acc[i][j].thread_elements();
        const uint r = sm * RM + i * 8 + fm;
        if (r >= mcount) continue;
        UNR for (int h = 0; h < 2; ++h) {
          const float g = rb(e[h]), u = rb(Cs[r * OC + c + h]);
          Y[(ulong)(m0 + r) * P.ldy + n0 + c + h] = bfloat(rb(rb(silu(g)) * u));
        }
      }
  } else {
    UNR for (int i = 0; i < TM; ++i) {
      const uint r = sm * RM + i * 8 + fm;
      if (r >= mcount) continue;
      UNR for (int j = 0; j < TN; ++j) {
        auto e = acc[i][j].thread_elements();
        const uint c = sn * CN + j * 8 + fn;
        Y[(ulong)(m0 + r) * P.ldy + n0 + c] = bfloat(e[0]);
        Y[(ulong)(m0 + r) * P.ldy + n0 + c + 1] = bfloat(e[1]);
      }
    }
  }
}
template [[host_name("g_mm_x")]] kernel void g_mm<0, 64, 64, 32, 2, 2>(MM_ARGS);
template [[host_name("g_mm_gu")]] kernel void g_mm<2, 64, 64, 32, 2, 2>(MM_ARGS);

#if NAX
// g_mm on the neural accelerators: bf16 tiles (the activations copied as they are, the weights dequantized exactly
// to bf16) and g_mm's epilogue arithmetic, the K steps as one matmul2d over four simdgroups on threadgroup tensors
// (ping-pong tiles, one barrier per step), fp32 accumulation. Accumulators reach the epilogue through threadgroup
// memory at the coordinates the tensor op reports (no fragment layout assumed). Structure after qmmn in kernels.metal.
// BM tokens x BN weight rows (EM 2: BN/2 gate + BN/2 up rows), K steps of 32. The weight codes for the next step are
// read before the step's matmul and dequantized after it, so the reads and the dequantization overlap the tensor op.
// M5 Max, 2K prefill, gate/up matmul: 32 x 128 bf16 tiles 54 TFLOP/s (dequantizing before the matmul: 44); 64 x 128
// tiles over 8 simdgroups, 32 x 128 over 8, K steps of 64 and 64 x 64 tiles are all slower; matmul2d alone peaks at 65.
template <int EM, int BM, int BN>
kernel void g_mmn(MM_ARGS) {
  constexpr int BK = 32, NTH = 128;
  constexpr int OC = EM == 2 ? BN / 2 : BN;
  constexpr int TA = BM * BK, TB = BN * BK;
  // ping-pong A and B tiles; the epilogue's BM x BN tile (fp32 for EM 1) reuses them
  constexpr int CT = EM == 1 ? 2 * BM * BN : BM * BN;
  constexpr int SM = 2 * (TA + TB) > CT ? 2 * (TA + TB) : CT;
  threadgroup bfloat smem[SM];
  const uint m0 = tgp.x * BM, n0 = tgp.y * OC;
  if (m0 >= P.M) return;
  const uint mcount = min((uint)BM, P.M - m0);
  uint mi = 0, nloc = n0, Nall = EM == 2 ? P.ends[0] : P.ends[3];
  if (EM == 0) { mi = n0 < P.ends[0] ? 0 : n0 < P.ends[1] ? 1 : n0 < P.ends[2] ? 2 : 3; nloc = n0 - (mi ? P.ends[mi - 1] : 0); }
  if (n0 >= Nall) return;
  constexpr int XPT = BM * BK / NTH, XTR = BK / XPT;
  const uint xr = tid / XTR, xc = (tid % XTR) * XPT;
  const bool xvalid = xr < mcount;
  device const bfloat* Xp = X + (ulong)(m0 + (xvalid ? xr : 0)) * P.ldx + xc;
  constexpr int WPT = BN * BK / NTH, WTR = BK / WPT;  // 16 or 32 weights per thread
  const uint wr = tid / WTR, wc = (tid % WTR) * WPT;
  device const uchar* Wp; device const half* Sp; device const half* Op;
  uint wrow;
  if (EM == 2) {
    const bool up = wr >= (uint)OC;
    wrow = n0 + (up ? wr - OC : wr);
    Wp = up ? W1 : W0; Sp = up ? S1 : S0; Op = up ? O1 : O0;
  } else {
    wrow = nloc + wr;
    Wp = mi == 0 ? W0 : mi == 1 ? W1 : mi == 2 ? W2 : W3;
    Sp = mi == 0 ? S0 : mi == 1 ? S1 : mi == 2 ? S2 : S3;
    Op = mi == 0 ? O0 : mi == 1 ? O1 : mi == 2 ? O2 : O3;
  }
  const uint G = P.K / GS;
  Wp += (ulong)wrow * (P.K / 2) + wc / 2;
  Sp += (ulong)wrow * G; Op += (ulong)wrow * G;
  // the next K step's tiles in registers: activations as raw bf16 pairs, weight codes with their scale and offset;
  // load() issues the device reads before the step's matmul, dequant() runs after it, so neither waits on the other
  uint xr4[XPT / 2];
  uint2 wq[WPT / 16];
  half ws, wo;
  uint wp[WPT / 2];  // weight pairs, packed bf16
  auto load = [&](uint k0) {
    if (xvalid) {
      UNR for (int i = 0; i < XPT / 8; ++i) {
        const uint4 v = *(device const uint4*)(Xp + k0 + 8 * i);
        xr4[4 * i] = v.x; xr4[4 * i + 1] = v.y; xr4[4 * i + 2] = v.z; xr4[4 * i + 3] = v.w;
      }
    } else {
      UNR for (int i = 0; i < XPT / 2; ++i) xr4[i] = 0u;
    }
    ws = Sp[(k0 + wc) / GS]; wo = Op[(k0 + wc) / GS];
    UNR for (int h = 0; h < WPT / 16; ++h) wq[h] = *(device const uint2*)(Wp + k0 / 2 + 8 * h);
  };
  auto dequant = [&]() {
    const float s = float(ws), o = float(wo);
    UNR for (int h = 0; h < WPT / 16; ++h) {
      // codes as exact halves two at a time (1024 + q from the exponent bits, minus 1024), then (q + o) * s in fp32,
      // each pair rounded to bf16 by one packed conversion (round to nearest even, as rb)
      float f[16];
      UNR for (int c = 0; c < 2; ++c) {
        const uint w = c ? wq[h].y : wq[h].x;
        UNR for (int k = 0; k < 4; ++k) {  // nibbles k and k + 4 of w
          const half2 qh = as_type<half2>(((w >> (4 * k)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
          f[8 * c + k] = (float(qh.x) + o) * s;
          f[8 * c + k + 4] = (float(qh.y) + o) * s;
        }
      }
      UNR for (int i = 0; i < 16; i += 2) wp[8 * h + i / 2] = as_type<uint>(bfloat2(float2(f[i], f[i + 1])));
    }
  };
  auto stage = [&](threadgroup bfloat* Xs, threadgroup bfloat* Ws) {  // both k-innermost: [BM][BK], [BN][BK]
    UNR for (int i = 0; i < XPT / 8; ++i)
      *(threadgroup uint4*)(Xs + xr * BK + xc + 8 * i) = uint4(xr4[4 * i], xr4[4 * i + 1], xr4[4 * i + 2], xr4[4 * i + 3]);
    UNR for (int i = 0; i < WPT / 8; ++i)
      *(threadgroup uint4*)(Ws + wr * BK + wc + 8 * i) = uint4(wp[4 * i], wp[4 * i + 1], wp[4 * i + 2], wp[4 * i + 3]);
  };
  using tA_t = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>;
  using tB_t = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>;
  tA_t tA0(smem, extents<int32_t, BK, BM>()), tA1(smem + TA + TB, extents<int32_t, BK, BM>());
  tB_t tB0(smem + TA, extents<int32_t, BK, BN>()), tB1(smem + 2 * TA + TB, extents<int32_t, BK, BN>());
  constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto cT = op.template get_destination_cooperative_tensor<tA_t, tB_t, float>();
  UNR for (uint16_t i = 0; i < cT.get_capacity(); ++i)
    if (cT.is_valid_element(i)) cT[i] = 0.f;
  load(0);
  dequant();
  stage(smem, smem + TA);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint it = 0;
  for (uint k0 = 0; k0 < P.K; k0 += BK, ++it) {
    const bool more = k0 + BK < P.K;
    if (more) load(k0 + BK);  // device reads overlap the matmul
    if (it & 1) op.run(tA1, tB1, cT); else op.run(tA0, tB0, cT);
    if (more) {  // the other tile pair was last read by the previous step's run, finished before the last barrier
      threadgroup bfloat* nb = smem + ((it + 1) & 1) * (TA + TB);
      dequant();
      stage(nb, nb + TA);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (EM == 1) {  // fp32 logits: cap * tanh(v * omul / cap), as g_mv's lm_head
    threadgroup float* Cf = (threadgroup float*)smem;  // [BM][BN]
    UNR for (uint16_t i = 0; i < cT.get_capacity(); ++i)
      if (cT.is_valid_element(i)) {
        auto idx = cT.get_multidimensional_index(i);
        Cf[idx[1] * BN + idx[0]] = cT[i];
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < (uint)(BM * BN); e += NTH) {
      const uint r = e / BN, c = e % BN;
      if (r < mcount)
        ((device float*)Y)[(ulong)(m0 + r) * P.ldy + n0 + c] = P.cap * precise::tanh(Cf[e] * P.omul / P.cap);
    }
    return;
  }
  // every output is rounded to bf16 (EM 2 rounds gate and up before SwiGLU), so the tile goes through as bf16
  threadgroup bfloat* Cs = (threadgroup bfloat*)smem;  // [BM][BN]
  UNR for (uint16_t i = 0; i < cT.get_capacity(); ++i)
    if (cT.is_valid_element(i)) {
      auto idx = cT.get_multidimensional_index(i);  // (column n, row m)
      Cs[idx[1] * BN + idx[0]] = bfloat(cT[i]);
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (EM == 2) {  // columns 0..OC-1 gate, OC..BN-1 up, for output columns n0..n0+OC-1
    for (uint e = tid; e < (uint)(BM * OC); e += NTH) {
      const uint r = e / OC, c = e % OC;
      if (r >= mcount) continue;
      const float g = float(Cs[r * BN + c]), u = float(Cs[r * BN + OC + c]);
      Y[(ulong)(m0 + r) * P.ldy + n0 + c] = bfloat(rb(rb(silu(g)) * u));
    }
  } else {
    for (uint e = tid; e < (uint)(BM * BN); e += NTH) {
      const uint r = e / BN, c = e % BN;
      if (r < mcount) Y[(ulong)(m0 + r) * P.ldy + n0 + c] = Cs[e];
    }
  }
}
template [[host_name("g_mmn_x")]] kernel void g_mmn<0, 32, 128>(MM_ARGS);
template [[host_name("g_mmn_gu")]] kernel void g_mmn<2, 32, 128>(MM_ARGS);
template [[host_name("g_mmn_h")]] kernel void g_mmn<1, 32, 64>(MM_ARGS);  // lm_head of a tile pass (202,048 rows)
template [[host_name("g_mmn_x_n64")]] kernel void g_mmn<0, 32, 64>(MM_ARGS);  // tile mode, rows a multiple of 64 only

// g_nx (GL_NX): decode and verify passes of 1..16 rows on the neural accelerators, one kernel for every width. A
// threadgroup multiplies the pass's x rows (zero-padded to 16) by 64 weight rows (EM 2: 32 gate + 32 up) over its
// slice of K (split-K: tgp.y of P.sk slices, K steps of 64), weights dequantized to bf16 as g_mmn does, fp32
// accumulation, and writes fp32 partials PT[slice][row][column] for the pass's rows; g_nxsum adds the slices in slice
// order and applies the epilogue. The tensor op's output row depends only on its own x row, and the slices and their
// order are fixed per matrix, so a token's values do not depend on how many rows the pass has: a verify pass equals
// the same mode's one-row decode bit for bit.
struct NXP { uint nt; uint K; uint ldx; uint ldy; uint ends[4]; float omul; float cap; uint sk; uint ncol; };
#define NX_ARGS device const bfloat* X [[buffer(0)]], device float* PT [[buffer(1)]], constant NXP& P [[buffer(2)]], \
  device const uchar* W0 [[buffer(3)]], device const half* S0 [[buffer(4)]], device const half* O0 [[buffer(5)]], \
  device const uchar* W1 [[buffer(6)]], device const half* S1 [[buffer(7)]], device const half* O1 [[buffer(8)]], \
  device const uchar* W2 [[buffer(9)]], device const half* S2 [[buffer(10)]], device const half* O2 [[buffer(11)]], \
  device const uchar* W3 [[buffer(12)]], device const half* S3 [[buffer(13)]], device const half* O3 [[buffer(14)]], \
  uint3 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
template <int EM, int BM, int BN, int BK>
kernel void g_nx(NX_ARGS) {
  constexpr int NTH = 128, OC = EM == 2 ? BN / 2 : BN;
  constexpr int TA = BM * BK, TB = BN * BK;
  threadgroup bfloat smem[2 * (TA + TB)];
  const uint n0 = tgp.x * OC, sp = tgp.y;
  const uint steps = P.K / BK, s0 = sp * steps / P.sk, s1 = (sp + 1) * steps / P.sk;
  uint mi = 0, nloc = n0;
  if (EM != 2) { mi = n0 < P.ends[0] ? 0 : n0 < P.ends[1] ? 1 : n0 < P.ends[2] ? 2 : 3; nloc = n0 - (mi ? P.ends[mi - 1] : 0); }
  constexpr int XPT = BM * BK / NTH, XTR = BK / XPT;  // 4, 8 or 16 x values per thread
  static_assert(XPT == 4 || XPT % 8 == 0, "x per thread");
  const uint xr = tid / XTR, xc = (tid % XTR) * XPT;
  const bool xvalid = xr < P.nt;
  device const bfloat* Xp = X + (ulong)(xvalid ? xr : 0) * P.ldx + xc;
  constexpr int WPT = BN * BK / NTH, WTR = BK / WPT;  // 16 or 32 weights per thread
  static_assert(WPT == 16 || WPT == 32, "weights per thread");
  const uint wr = tid / WTR, wc = (tid % WTR) * WPT;
  device const uchar* Wp; device const half* Sp; device const half* Op;
  uint wrow;
  if (EM == 2) {
    const bool up = wr >= (uint)OC;
    wrow = n0 + (up ? wr - OC : wr);
    Wp = up ? W1 : W0; Sp = up ? S1 : S0; Op = up ? O1 : O0;
  } else {
    wrow = nloc + wr;
    Wp = mi == 0 ? W0 : mi == 1 ? W1 : mi == 2 ? W2 : W3;
    Sp = mi == 0 ? S0 : mi == 1 ? S1 : mi == 2 ? S2 : S3;
    Op = mi == 0 ? O0 : mi == 1 ? O1 : mi == 2 ? O2 : O3;
  }
  const uint G = P.K / GS;
  Wp += (ulong)wrow * (P.K / 2) + wc / 2;
  Sp += (ulong)wrow * G; Op += (ulong)wrow * G;
  uint xr4[XPT / 2];
  uint2 wq[WPT / 16];
  half ws, wo;
  uint wp[WPT / 2];
  auto load = [&](uint k0) {
    if (xvalid) {
      if (XPT == 4) { const uint2 v = *(device const uint2*)(Xp + k0); xr4[0] = v.x; xr4[XPT / 2 - 1] = v.y; }
      else UNR for (int i = 0; i < XPT / 8; ++i) {
        const uint4 v = *(device const uint4*)(Xp + k0 + 8 * i);
        xr4[4 * i] = v.x; xr4[4 * i + 1] = v.y; xr4[4 * i + 2] = v.z; xr4[4 * i + 3] = v.w;
      }
    } else {
      UNR for (int i = 0; i < XPT / 2; ++i) xr4[i] = 0u;
    }
    ws = Sp[(k0 + wc) / GS]; wo = Op[(k0 + wc) / GS];
    UNR for (int h = 0; h < WPT / 16; ++h) wq[h] = *(device const uint2*)(Wp + k0 / 2 + 8 * h);
  };
  auto dequant = [&]() {  // as g_mmn
    const float s = float(ws), o = float(wo);
    UNR for (int h = 0; h < WPT / 16; ++h) {
      float f[16];
      UNR for (int c = 0; c < 2; ++c) {
        const uint w = c ? wq[h].y : wq[h].x;
        UNR for (int k = 0; k < 4; ++k) {
          const half2 qh = as_type<half2>(((w >> (4 * k)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
          f[8 * c + k] = (float(qh.x) + o) * s;
          f[8 * c + k + 4] = (float(qh.y) + o) * s;
        }
      }
      UNR for (int i = 0; i < 16; i += 2) wp[8 * h + i / 2] = as_type<uint>(bfloat2(float2(f[i], f[i + 1])));
    }
  };
  auto stage = [&](threadgroup bfloat* Xs, threadgroup bfloat* Ws) {
    if (XPT == 4) *(threadgroup uint2*)(Xs + xr * BK + xc) = uint2(xr4[0], xr4[XPT / 2 - 1]);
    else UNR for (int i = 0; i < XPT / 8; ++i)
      *(threadgroup uint4*)(Xs + xr * BK + xc + 8 * i) = uint4(xr4[4 * i], xr4[4 * i + 1], xr4[4 * i + 2], xr4[4 * i + 3]);
    UNR for (int i = 0; i < WPT / 8; ++i)
      *(threadgroup uint4*)(Ws + wr * BK + wc + 8 * i) = uint4(wp[4 * i], wp[4 * i + 1], wp[4 * i + 2], wp[4 * i + 3]);
  };
  using tA_t = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>;
  using tB_t = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>;
  tA_t tA0(smem, extents<int32_t, BK, BM>()), tA1(smem + TA + TB, extents<int32_t, BK, BM>());
  tB_t tB0(smem + TA, extents<int32_t, BK, BN>()), tB1(smem + 2 * TA + TB, extents<int32_t, BK, BN>());
  constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto cT = op.template get_destination_cooperative_tensor<tA_t, tB_t, float>();
  UNR for (uint16_t i = 0; i < cT.get_capacity(); ++i)
    if (cT.is_valid_element(i)) cT[i] = 0.f;
  load(s0 * BK);
  dequant();
  stage(smem, smem + TA);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint it = 0;
  for (uint st = s0; st < s1; ++st, ++it) {
    const bool more = st + 1 < s1;
    if (more) load((st + 1) * BK);
    if (it & 1) op.run(tA1, tB1, cT); else op.run(tA0, tB0, cT);
    if (more) {
      threadgroup bfloat* nb = smem + ((it + 1) & 1) * (TA + TB);
      dequant();
      stage(nb, nb + TA);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  UNR for (uint16_t i = 0; i < cT.get_capacity(); ++i)
    if (cT.is_valid_element(i)) {
      auto idx = cT.get_multidimensional_index(i);  // (column n, row m)
      const uint m = idx[1], c = idx[0];
      if (m >= P.nt) continue;
      const uint col = EM == 2 ? (c < (uint)OC ? n0 + c : P.ends[0] + n0 + c - OC) : n0 + c;
      PT[((ulong)sp * 16 + m) * P.ncol + col] = cT[i];
    }
}
#define INX(BM, BN, BK) \
  template [[host_name("g_nx_x_" #BM "_" #BN "_" #BK)]] kernel void g_nx<0, BM, BN, BK>(NX_ARGS); \
  template [[host_name("g_nx_gu_" #BM "_" #BN "_" #BK)]] kernel void g_nx<2, BM, BN, BK>(NX_ARGS);
INX(16, 64, 64) INX(16, 32, 128) INX(16, 128, 32) INX(16, 32, 64) INX(8, 64, 64) INX(8, 32, 128)
// the slices of g_nx in order, then the epilogue: EM 0 bf16 (P.cap > 0: soft-capped fp32 logits; else P.omul > 0:
// fp32 times omul), EM 2 bf16(silu(gate) * up) rounded as g_mvgu
#define NXS_ARGS device void* Yv [[buffer(0)]], device const float* PT [[buffer(1)]], constant NXP& P [[buffer(2)]], \
  uint gid [[thread_position_in_grid]]
template <int EM>
kernel void g_nxsum(NXS_ARGS) {
  const uint nout = EM == 2 ? P.ends[0] : P.ncol, m = gid / nout, n = gid % nout;
  if (m >= P.nt) return;
  float v = 0.f, u = 0.f;
  for (uint s = 0; s < P.sk; ++s) {
    v += PT[((ulong)s * 16 + m) * P.ncol + n];
    if (EM == 2) u += PT[((ulong)s * 16 + m) * P.ncol + P.ends[0] + n];
  }
  const ulong i = (ulong)m * P.ldy + n;
  if (EM == 2) ((device bfloat*)Yv)[i] = bfloat(rb(rb(silu(rb(v))) * rb(u)));
  else if (P.cap > 0.f) ((device float*)Yv)[i] = P.cap * precise::tanh(v * P.omul / P.cap);
  else if (P.omul > 0.f) ((device float*)Yv)[i] = v * P.omul;
  else ((device bfloat*)Yv)[i] = bfloat(v);
}
template [[host_name("g_nxsum_x")]] kernel void g_nxsum<0>(NXS_ARGS);
template [[host_name("g_nxsum_gu")]] kernel void g_nxsum<2>(NXS_ARGS);
#endif

// ---------------------------------------------------------------- prefill attention (flash, simdgroup matrix)
// Four simdgroups of one query head share each 32-key tile. M4 global prefill handles 16 query
// rows per simdgroup and the other paths handle 8. Both use the same MMA and online softmax order.
// Scores and the output accumulate in fp32; q, k, v and the probabilities enter the MMAs as half.
struct APP { uint pos0; uint nt; uint win; uint cap; };
#define PF_ATTN_ARGS device const bfloat* Q [[buffer(0)]], device const bfloat* Kc [[buffer(1)]], \
    device const bfloat* Vc [[buffer(2)]], device const bfloat* QKVG [[buffer(3)]], \
    device bfloat* Oin [[buffer(4)]], constant APP& P [[buffer(5)]], \
    uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
template <uint Rows> kernel void g_attn_pf(PF_ATTN_ARGS) {
  constexpr int LD = HD + 8;
  alignas(16) threadgroup half Ks[32 * LD];  // also stages Q for the 32-row variant
  alignas(16) threadgroup half Vs[32 * LD];
  const uint qb = g.x, h = g.y, kh = h / GQA;
  const uint tq0 = qb * Rows;
  if (tq0 >= P.nt) return;
  const uint qid = lane / 4;
  const uint fm = (qid & 4) + ((lane / 2) % 4), fn = (qid & 2) * 2 + (lane % 2) * 2;
  constexpr uint F = Rows / 32;  // 8-row query fragments per simdgroup
  const uint q0 = tq0 + sg * F * 8;
  simdgroup_half8x8 qf[F][HD / 8];
  if (Rows == 32) {
    // Q rows of this block (rows past nt repeat the last row; their outputs are dropped)
    for (uint e = tid; e < 32 * HD / 8; e += 128) {
      const uint r = e / (HD / 8), c = (e % (HD / 8)) * 8;
      const uint t = min(tq0 + r, P.nt - 1);
      float f[8];
      ld8(Q + (ulong)t * QD + h * HD + c, f);
      UNR for (int i = 0; i < 8; ++i) Ks[r * LD + c + i] = half(f[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    UNR for (int k = 0; k < HD / 8; ++k) simdgroup_load(qf[0][k], Ks + sg * 8 * LD + k * 8, LD);
  } else {
    // The two query fragments share K and V but keep independent accumulators.
    UNR for (uint a = 0; a < F; ++a) {
      const uint tq = min(q0 + 8 * a + fm, P.nt - 1);
      UNR for (int k = 0; k < HD / 8; ++k) {
        qf[a][k] = make_filled_simdgroup_matrix<half, 8, 8>(0.h);
        UNR for (int d = 0; d < 2; ++d)
          qf[a][k].thread_elements()[d] = half(float(Q[(ulong)tq * QD + h * HD + k * 8 + fn + d]));
      }
    }
  }
  const uint hi = P.pos0 + min(tq0 + Rows - 1, P.nt - 1);  // last key any row of the block sees
  uint lo = 0;
  if (Rows == 32 && P.win) lo = (P.pos0 + tq0 >= P.win - 1 ? P.pos0 + tq0 - (P.win - 1) : 0) & ~31u;
  const float scale = rsqrt(float(HD));
  float m[F], l[F];
  simdgroup_float8x8 of[F][HD / 8];
  UNR for (uint a = 0; a < F; ++a) {
    m[a] = -INFINITY;
    l[a] = 0.f;
    UNR for (int k = 0; k < HD / 8; ++k) of[a][k] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
  }
  device const bfloat* Kh = Kc + (ulong)kh * P.cap * HD;
  device const bfloat* Vh = Vc + (ulong)kh * P.cap * HD;
  for (uint kp = lo; kp <= hi; kp += 32) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < 32 * HD / 8; e += 128) {
      const uint r = e / (HD / 8), c = (e % (HD / 8)) * 8;
      const uint p = kp + r;
      float fk[8], fv[8];
      if (p <= hi) {
        const ulong off = (ulong)(Rows == 32 ? p % P.cap : p) * HD + c;
        ld8(Kh + off, fk); ld8(Vh + off, fv);
      } else {
        UNR for (int i = 0; i < 8; ++i) { fk[i] = 0.f; fv[i] = 0.f; }
      }
      // LD and c are multiples of eight halves, so both four-wide stores are aligned.
      UNR for (int i = 0; i < 8; i += 4) {
        *(threadgroup half4*)(Ks + r * LD + c + i) = half4(fk[i], fk[i + 1], fk[i + 2], fk[i + 3]);
        *(threadgroup half4*)(Vs + r * LD + c + i) = half4(fv[i], fv[i + 1], fv[i + 2], fv[i + 3]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Each half of a wide tile visits exactly the same keys as its original 32-row block.
    // Both barriers still run for the entire threadgroup.
    if (Rows > 32 && kp > P.pos0 + (q0 | 31u)) continue;
    simdgroup_float8x8 sf[F][4];
    UNR for (uint a = 0; a < F; ++a)
      UNR for (int j = 0; j < 4; ++j) sf[a][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    UNR for (int j = 0; j < 4; ++j)
      UNR for (int k = 0; k < HD / 8; ++k) {
        simdgroup_half8x8 kt;
        simdgroup_load(kt, Ks + j * 8 * LD + k * 8, LD, ulong2(0, 0), true);
        UNR for (uint a = 0; a < F; ++a) simdgroup_multiply_accumulate(sf[a][j], qf[a][k], kt, sf[a][j]);
      }
    simdgroup_half8x8 pf[F][4];
    UNR for (uint a = 0; a < F; ++a) {
      const uint myq = P.pos0 + q0 + 8 * a + fm;
      float v[4][2], rmax = -INFINITY;
      UNR for (int j = 0; j < 4; ++j) {
        auto e = sf[a][j].thread_elements();
        UNR for (int c = 0; c < 2; ++c) {
          const uint key = kp + j * 8 + fn + c;
          float x = e[c] * scale;
          if (key > myq || key > hi || (Rows == 32 && P.win && key + P.win <= myq)) x = -INFINITY;
          v[j][c] = x;
          rmax = max(rmax, x);
        }
      }
      rmax = max(rmax, simd_shuffle_xor(rmax, 1));
      rmax = max(rmax, simd_shuffle_xor(rmax, 8));
      const float mn = max(m[a], rmax);
      const float alpha = m[a] == -INFINITY ? 0.f : exp(m[a] - mn);
      float rs = 0.f;
      UNR for (int j = 0; j < 4; ++j) {
        float p0 = v[j][0] == -INFINITY ? 0.f : exp(v[j][0] - mn);
        float p1 = v[j][1] == -INFINITY ? 0.f : exp(v[j][1] - mn);
        rs += p0 + p1;
        pf[a][j] = make_filled_simdgroup_matrix<half, 8, 8>(0.h);
        pf[a][j].thread_elements()[0] = half(p0); pf[a][j].thread_elements()[1] = half(p1);
      }
      rs += simd_shuffle_xor(rs, 1);
      rs += simd_shuffle_xor(rs, 8);
      l[a] = l[a] * alpha + rs;
      m[a] = mn;
      // A late key tile rarely changes the running maximum.
      if (F == 1 || simd_any(alpha != 1.f)) UNR for (int k = 0; k < HD / 8; ++k) {
        of[a][k].thread_elements()[0] *= alpha; of[a][k].thread_elements()[1] *= alpha;
      }
    }
    UNR for (int k = 0; k < HD / 8; ++k)
      UNR for (int j = 0; j < 4; ++j) {
        simdgroup_half8x8 vf;
        simdgroup_load(vf, Vs + j * 8 * LD + k * 8, LD);
        UNR for (uint a = 0; a < F; ++a) simdgroup_multiply_accumulate(of[a][k], pf[a][j], vf, of[a][k]);
      }
  }
  UNR for (uint a = 0; a < F; ++a) {
    const uint t = q0 + 8 * a + fm;
    if (t >= P.nt) return;
    UNR for (int k = 0; k < HD / 8; ++k) {
      auto oe = of[a][k].thread_elements();
      UNR for (int c = 0; c < 2; ++c) {
        const uint d = k * 8 + fn + c;
        const float gte = float(QKVG[(ulong)t * QKVGD + QD + 2 * KVD + h * HD + d]);
        Oin[(ulong)t * QD + h * HD + d] = bfloat(rb(rb(oe[c] / l[a]) * rb(sigm(gte))));
      }
    }
  }
}
template [[host_name("g_attn_pf")]] kernel void g_attn_pf<32>(PF_ATTN_ARGS);
template [[host_name("g_attn_pf64x2")]] kernel void g_attn_pf<64>(PF_ATTN_ARGS);
#undef PF_ATTN_ARGS
