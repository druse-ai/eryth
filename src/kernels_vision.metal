// The vision tower (docs/vision.md): patches of one image -> one feature row per image token. Compiled by the engine
// when the first image arrives, into a library of its own (src/vision.mm), so text requests never pay for it.
// Activations are fp32 between ops and the weights bf16 as stored; the reference (transformers, fp32) is matched to
// the tolerances in docs/vision.md, not bit for bit.
// Macros: VH hidden size, VHEADS heads, VD head dim, VEPS the LayerNorms' epsilon, and HID, NHC, SSQS of the text model.
// Muse Glimmer's tower (kernels_glimmer_vision.metal) uses these kernels too.
#include <metal_stdlib>
using namespace metal;
#ifndef VEPS
#define VEPS 1e-6f
#endif

static_assert(VH == VHEADS * VD && VD % 8 == 0 && VH % 32 == 0, "vis_ln, vis_rope, vis_attn");

// Y[M, N] = X[M, K] W[N, K]^T + b[N], one simdgroup per tile of 16 x 16. Rows past M up to the next multiple of 16 are
// computed from padding and ignored. K is a multiple of 8, N of 16.
struct MmP { uint M, N, K; };
kernel void vis_mm(device const float* X [[buffer(0)]], device const bfloat* W [[buffer(1)]], device const bfloat* B [[buffer(2)]],
                   device float* Y [[buffer(3)]], constant MmP& P [[buffer(4)]], threadgroup float* tmp [[threadgroup(0)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint K = P.K, N = P.N;
  device const float* x = X + (ulong)tg.y * 16 * K;
  device const bfloat* w = W + (ulong)tg.x * 16 * K;
  simdgroup_float8x8 a[2][2];
  for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) a[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
  for (uint k = 0; k < K; k += 8) {
    simdgroup_float8x8 xm[2];
    simdgroup_bfloat8x8 wm[2];
    for (int i = 0; i < 2; ++i) simdgroup_load(xm[i], x + i * 8 * K + k, K);
    for (int j = 0; j < 2; ++j) simdgroup_load(wm[j], w + j * 8 * K + k, K, ulong2(0, 0), true);
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) simdgroup_multiply_accumulate(a[i][j], xm[i], wm[j], a[i][j]);
  }
  for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) simdgroup_store(a[i][j], tmp + i * 8 * 16 + j * 8, 16);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  device float* y = Y + (ulong)tg.y * 16 * N + tg.x * 16;
  for (uint i = lane; i < 256; i += 32) y[i / 16 * N + i % 16] = tmp[i] + float(B[tg.x * 16 + i % 16]);
}

// a[i] += b[i]
kernel void vis_add(device float* A [[buffer(0)]], device const float* B [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  A[i] += B[i];
}

// LayerNorm over VH; one simdgroup per row
kernel void vis_ln(device const float* X [[buffer(0)]], device const bfloat* W [[buffer(1)]], device const bfloat* B [[buffer(2)]],
                   device float* Y [[buffer(3)]], uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  device const float* x = X + (ulong)t * VH;
  float s = 0.f, v = 0.f;
  for (uint d = lane; d < VH; d += 32) s += x[d];
  const float mean = simd_sum(s) / float(VH);
  for (uint d = lane; d < VH; d += 32) { const float e = x[d] - mean; v += e * e; }
  const float r = precise::rsqrt(simd_sum(v) / float(VH) + VEPS);
  for (uint d = lane; d < VH; d += 32) Y[(ulong)t * VH + d] = (x[d] - mean) * r * float(W[d]) + float(B[d]);
}

// One chunk of qkv rows [C, 3 * VH] at patch P.x -> rotated queries [patch][head][VD], rotated keys and values
// [head][patch][VD]. cs: cos and sin of the VD/2 angles of each patch. Rows at P.y (the patch count) and later are
// padding for vis_attn: zeros (garbage in one row would reach the others through D there). P.z: the stride in patches of K and V.
kernel void vis_rope(device const float* QKV [[buffer(0)]], device const float2* cs [[buffer(1)]], device float* Q [[buffer(2)]],
                     device float* K [[buffer(3)]], device float* V [[buffer(4)]], constant uint4& P [[buffer(5)]],
                     uint2 g [[thread_position_in_grid]]) {
  const uint r = g.y, p = P.x + r, h = g.x / (VD / 2), j = g.x % (VD / 2), o = h * VD + j, H = VD / 2;
  device const float* x = QKV + (ulong)r * 3 * VH;
  device float* k = K + ((ulong)h * P.z + p) * VD + j;
  device float* v = V + ((ulong)h * P.z + p) * VD + j;
  device float* q = Q + (ulong)p * VH + o;
  if (p >= P.y) {
    k[0] = k[H] = v[0] = v[H] = 0.f;
    if (p < (P.y + 15) / 16 * 16) q[0] = q[H] = 0.f;  // vis_attn's last 8 queries
    return;
  }
  const float2 a = cs[(ulong)p * H + j];
  const float q0 = x[o], q1 = x[o + H], k0 = x[VH + o], k1 = x[VH + o + H];
  q[0] = q0 * a.x - q1 * a.y;
  q[H] = q1 * a.x + q0 * a.y;
  k[0] = k0 * a.x - k1 * a.y;
  k[H] = k1 * a.x + k0 * a.y;
  v[0] = x[2 * VH + o];
  v[H] = x[2 * VH + o + H];
}

// Full attention of 8 query rows of one head over all patches of the image, 32 keys at a time. The softmax runs along:
// each row keeps the largest score so far and scales its sums down when a larger one comes, so no score is stored.
// P.x: patches, P.y: the stride in patches of K and V. Rows that are read past P.x must be finite. For attention in a
// window of P.x patches, bind the buffers at its first patch.
kernel void vis_attn(device const float* Q [[buffer(0)]], device const float* K [[buffer(1)]], device const float* V [[buffer(2)]],
                     device float* O [[buffer(3)]], constant uint2& P [[buffer(4)]], threadgroup float* S [[threadgroup(0)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const int NV = VD / 8;
  const uint h = tg.x, n = P.x;
  threadgroup float* D = S + 8 * 32;  // 8 x 8: the rows' scale factors on the diagonal
  threadgroup float* R = D + 64;      // 8: the largest score of each row in these 32 keys
  simdgroup_float8x8 q[NV], o[NV];
  for (int i = 0; i < NV; ++i) {
    simdgroup_load(q[i], Q + (ulong)tg.y * 8 * VH + h * VD + i * 8, VH);
    o[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
  }
  const float scale = 1.f / precise::sqrt(float(VD));
  const uint row = lane / 4, col = (lane % 4) * 8;  // this lane's 8 scores
  float top = -INFINITY, sum = 0.f;                 // of row `row`, the same in its four lanes
  for (uint k = 0; k < n; k += 32) {
    device const float* ks = K + ((ulong)h * P.y + k) * VD;
    device const float* vs = V + ((ulong)h * P.y + k) * VD;
    for (int b = 0; b < 4; ++b) {
      simdgroup_float8x8 s = make_filled_simdgroup_matrix<float, 8, 8>(0.f), km;
      for (int i = 0; i < NV; ++i) {
        simdgroup_load(km, ks + b * 8 * VD + i * 8, VD, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s, q[i], km, s);
      }
      simdgroup_store(s, S + b * 8, 32);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float x[8], m = -INFINITY;
    for (uint i = 0; i < 8; ++i) {
      x[i] = k + col + i < n ? S[row * 32 + col + i] * scale : -INFINITY;
      m = max(m, x[i]);
    }
    m = max(m, simd_shuffle_xor(m, 1u));
    m = max(m, simd_shuffle_xor(m, 2u));
    const float t = max(top, m), f = top == -INFINITY ? 0.f : precise::exp(top - t);
    float w = 0.f;
    for (uint i = 0; i < 8; ++i) {
      const float e = x[i] == -INFINITY ? 0.f : precise::exp(x[i] - t);
      S[row * 32 + col + i] = e;
      w += e;
    }
    w += simd_shuffle_xor(w, 1u);
    w += simd_shuffle_xor(w, 2u);
    sum = sum * f + w;
    top = t;
    if (simd_any(f != 1.f)) {  // some row met a larger score
      for (uint i = lane; i < 64; i += 32) D[i] = 0.f;
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (lane % 4 == 0) D[row * 9] = f;
      simdgroup_barrier(mem_flags::mem_threadgroup);
      simdgroup_float8x8 d;
      simdgroup_load(d, D, 8);
      for (int i = 0; i < NV; ++i) o[i] = d * o[i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int b = 0; b < 4; ++b) {
      simdgroup_float8x8 wm, vm;
      simdgroup_load(wm, S + b * 8, 32);
      for (int i = 0; i < NV; ++i) {
        simdgroup_load(vm, vs + b * 8 * VD + i * 8, VD);
        simdgroup_multiply_accumulate(o[i], wm, vm, o[i]);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (lane % 4 == 0) R[row] = 1.f / sum;
  for (int i = 0; i < NV; ++i) {
    simdgroup_store(o[i], S, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane; e < 64; e += 32)
      if (tg.y * 8 + e / 8 < n) O[((ulong)tg.y * 8 + e / 8) * VH + h * VD + i * 8 + e % 8] = S[e] * R[e / 8];
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// GELU, tanh form (the blocks' MLP)
kernel void vis_gelu_tanh(device float* X [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  const float x = X[i];
  X[i] = 0.5f * x * (1.f + precise::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}
// GELU, exact form (the merger); erf to within 1.2e-7 (`eryth selftest-vision` checks the same expression on the CPU)
inline float erf_f(float a) {
  const float t = fabs(a), s = a * a;
  if (t > 0.927734375f) {
    float r = fma(-1.72853470e-5f, t, 3.83197126e-4f);
    const float u = fma(-3.88396438e-3f, t, 2.42546219e-2f);
    r = fma(r, s, u);
    r = fma(r, t, -1.06777877e-1f);
    r = fma(r, t, -6.34846687e-1f);
    r = fma(r, t, -1.28717512e-1f);
    r = fma(r, t, -t);
    return copysign(1.f - precise::exp(r), a);
  }
  float r = fma(-5.96761703e-4f, s, 4.99119423e-3f);
  r = fma(r, s, -2.67681349e-2f);
  r = fma(r, s, 1.12819925e-1f);
  r = fma(r, s, -3.76125336e-1f);
  r = fma(r, s, 1.28379166e-1f);
  return fma(r, a, a);
}
kernel void vis_gelu_erf(device float* X [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  const float x = X[i];
  X[i] = 0.5f * x * (1.f + erf_f(x * 0.7071067811865476f));
}
// feature rows as the text model's embeddings are: bf16
kernel void vis_out(device const float* X [[buffer(0)]], device bfloat* Y [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  Y[i] = bfloat(X[i]);
}

// After embed_4096 of a prefill chunk: rows whose token stands for a piece of an image (row[t] >= 0) take feature row
// row[t] as their embedding, in all NHC streams, with the sums of squares embed would have left for it.
kernel void vis_merge(device const bfloat* F [[buffer(0)]], device const int* rows [[buffer(1)]], device bfloat* H [[buffer(2)]],
                      device float* ssq [[buffer(3)]], uint gid [[thread_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint t = gid / HID, d = gid % HID;  // threadgroups of 256 threads: 8 per token, never across two
  threadgroup float part[8];
  const int r = rows[t];
  if (r < 0) return;
  const bfloat v = F[(ulong)r * HID + d];
  for (int s = 0; s < NHC; ++s) H[(ulong)t * NHC * HID + s * HID + d] = v;
  const float q = simd_sum(float(v) * float(v));
  if (lane == 0) part[sg] = q;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane == 0) {
    float a = 0.f;
    for (int i = 0; i < 8; ++i) a += part[i];
    for (int s = 0; s < NHC; ++s) ssq[(t * NHC + s) * SSQS + d / 256] = a;
  }
}
