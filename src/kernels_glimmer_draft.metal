// ---------------------------------------------------------------- DFlash 2 drafter (Muse-Glimmer-1.5-30B-INT4-assistant)
// Appended to kernels_glimmer.metal by build.sh. 5 GQA layers (DQH q heads, DKH kv heads, head 128) with dynamic
// 2-tap convolutions around attention and MLP, attending non-causally over the block and over a sliding window of
// injected context (fc + hidden_norm of 5 tapped target layers). Its arithmetic only decides which tokens get proposed:
// the verify pass decides what is emitted, so none of it has to match a reference bit for bit. The forward follows
// llama.cpp's dflash.cpp / dflash2.cpp (build_layers, build_inject, build_dflash2_conv, the selector).
#ifndef DQH
#define DQH 32
#endif
#ifndef DKH
#define DKH 8
#endif
#ifndef DCG
#define DCG (HID / 16)   // conv groups
#endif
#ifndef DRANK
#define DRANK 256
#endif
#ifndef DEPS
#define DEPS 1e-5f
#endif
#define DHD 128
#define DQD (DQH * DHD)
#define DKVD (DKH * DHD)
#define DGQA (DQH / DKH)
#define DSPLIT 32  // key splits per (row, kv head) in d_attn (the host sizes its buffers for this)
#define DTOPK 16
static_assert(DRANK == 256, "d_walk: one thread per selector rank dim");
// mode (d_topk): the selector's unary score of a logit: 0 the logit, 1 times omul, 2 also soft-capped at cap
struct DP { uint rows; uint pos0; uint nctx; uint W; uint side; uint src_ld; uint dst_ld; int mask; uint voc; uint mode; float omul; float cap; };

// rows of the target embedding (INT4, as g_embed dequantizes it, no norm): row 0 = tok[0] (the anchor), the
// others the mask token; H (fp32 residual)
kernel void d_embed(device const int* tok [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
                    device const half* O [[buffer(3)]], device float* H [[buffer(4)]], constant DP& P [[buffer(5)]],
                    uint t [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
  const int id = t == 0 ? tok[0] : P.mask;
  const uint k0 = tid * 8;
  const uint w = *(device const uint*)(W + (ulong)id * (HID / 2) + k0 / 2);
  const float s = float(S[(ulong)id * (HID / GS) + k0 / GS]), o = float(O[(ulong)id * (HID / GS) + k0 / GS]);
  UNR for (int j = 0; j < 8; ++j) H[(ulong)t * HID + k0 + j] = rb((float((w >> (4 * j)) & 15u) + o) * s);
}

// Y = bf16(x * rsqrt(mean(x^2) + DEPS) * w), one threadgroup (ROWT threads) per row; X rows src_ld apart
template <typename T>
kernel void d_norm(device const T* X [[buffer(0)]], device const float* w [[buffer(1)]], device bfloat* Y [[buffer(2)]],
                   constant DP& P [[buffer(3)]], uint t [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
  threadgroup float red[32];
  const uint k0 = tid * 8;
  float v[8], ss = 0.f;
  UNR for (int j = 0; j < 8; ++j) { v[j] = float(X[(ulong)t * P.src_ld + k0 + j]); ss += v[j] * v[j]; }
  const float r = rsqrt(block_sum(ss, red, tid) / HID + DEPS);
  UNR for (int j = 0; j < 8; ++j) Y[(ulong)t * P.dst_ld + k0 + j] = bfloat(v[j] * r * w[k0 + j]);
}
template [[host_name("d_norm_f")]] kernel void d_norm<float>(device const float*, device const float*, device bfloat*, constant DP&, uint, uint);
template [[host_name("d_norm_b")]] kernel void d_norm<bfloat>(device const bfloat*, device const float*, device bfloat*, constant DP&, uint, uint);

// dynamic conv along the block rows, kernel 2: y[r] = k0[r] * x[r] + k1[r] * x[r-1] (x[-1] = 0), with
// k_tap[r][d] = base[side][tap][d] + dyn[r][side][tap][d / 16]. side 0 writes bf16 Y; side 1 adds into the residual H.
kernel void d_conv(device const bfloat* X [[buffer(0)]], device const bfloat* dyn [[buffer(1)]], device const float* base [[buffer(2)]],
                   device bfloat* Y [[buffer(3)]], device float* H [[buffer(4)]], constant DP& P [[buffer(5)]],
                   uint gid [[thread_position_in_grid]]) {
  const uint r = gid / HID, d = gid % HID;
  if (r >= P.rows) return;
  const uint g = d / (HID / DCG);
  device const bfloat* dr = dyn + r * (4 * DCG) + P.side * (2 * DCG);
  const float k0 = base[(P.side * 2 + 0) * HID + d] + float(dr[g]);
  const float k1 = base[(P.side * 2 + 1) * HID + d] + float(dr[DCG + g]);
  float y = k0 * float(X[r * HID + d]);
  if (r > 0) y += k1 * float(X[(r - 1) * HID + d]);
  if (P.side == 0) Y[r * HID + d] = bfloat(y);
  else H[r * HID + d] += y;
}

// per-head RMSNorm (q_norm / k_norm weights) + neox RoPE at position pos0 + row. One simdgroup per (row, head); lane
// holds dims lane + 32 i. side 0 (block): src rows [q | k | v], q heads to Qo (fp32), k/v heads to the block K/V
// (row-major [row][kv head]); side 1 (context): src rows [k | v], into the KV ring at slot pos % W.
kernel void d_qk(device const bfloat* src0 [[buffer(0)]], device const float* qn [[buffer(1)]], device const float* kn [[buffer(2)]],
                 device const float* invf [[buffer(3)]], device float* Qo [[buffer(4)]], device bfloat* Ko [[buffer(5)]],
                 device bfloat* Vo [[buffer(6)]], constant DP& P [[buffer(7)]], uint tg [[threadgroup_position_in_grid]],
                 uint lane [[thread_index_in_simdgroup]]) {
  const uint nh = P.side == 0 ? DQH + 2 * DKH : 2 * DKH;
  const uint r = tg / nh, hh = tg % nh;
  if (r >= P.rows) return;
  const uint pos = P.pos0 + r;
  const uint qh = P.side == 0 ? DQH : 0;  // heads before k
  const int kind = hh < qh ? 0 : hh < qh + DKH ? 1 : 2;  // q, k, v
  const uint head = kind == 0 ? hh : kind == 1 ? hh - qh : hh - qh - DKH;
  device const bfloat* src = src0 + (ulong)r * P.src_ld + (kind == 0 ? head * DHD : (P.side == 0 ? DQD : 0) + (kind == 2 ? DKVD : 0) + head * DHD);
  float x[4];
  UNR for (int i = 0; i < 4; ++i) x[i] = float(src[lane + 32 * i]);
  const ulong slot = P.side == 0 ? (ulong)r : (ulong)(pos % P.W);
  if (kind == 2) {
    UNR for (int i = 0; i < 4; ++i) Vo[(slot * DKH + head) * DHD + lane + 32 * i] = bfloat(x[i]);
    return;
  }
  const float ss = simd_sum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
  const float rr = rsqrt(ss / DHD + DEPS);
  device const float* nw = kind == 0 ? qn : kn;
  UNR for (int i = 0; i < 4; ++i) x[i] = x[i] * rr * nw[lane + 32 * i];
  UNR for (int i = 0; i < 2; ++i) {  // neox: (d, d + 64)
    const float a = float(pos) * invf[lane + 32 * i];
    const float c = precise::cos(a), s = precise::sin(a);
    const float x0 = x[i], x1 = x[i + 2];
    x[i] = x0 * c - x1 * s; x[i + 2] = x1 * c + x0 * s;
  }
  if (kind == 0) UNR for (int i = 0; i < 4; ++i) Qo[((ulong)r * DQH + head) * DHD + lane + 32 * i] = x[i];
  else UNR for (int i = 0; i < 4; ++i) Ko[(slot * DKH + head) * DHD + lane + 32 * i] = bfloat(x[i]);
}

// attention of the block rows over the context in their window (positions qpos - W < kpos < nctx) and over every
// block row (non-causal). Threadgroup per (row, kv head, split); its DGQA simdgroups are that kv head's q heads.
kernel void d_attn(device const float* Qo [[buffer(0)]], device const bfloat* RK [[buffer(1)]], device const bfloat* RV [[buffer(2)]],
                   device const bfloat* BK [[buffer(3)]], device const bfloat* BV [[buffer(4)]],
                   device float* Op [[buffer(5)]], device float* ML [[buffer(6)]], constant DP& P [[buffer(7)]],
                   uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint sp = tg % DSPLIT, kh = (tg / DSPLIT) % DKH, r = tg / (DSPLIT * DKH);
  if (r >= P.rows) return;
  const uint qh = kh * DGQA + sg;
  const uint qpos = P.pos0 + r;
  const uint lo = qpos + 1 > P.W ? qpos + 1 - P.W : 0;
  const uint nc = P.nctx > lo ? P.nctx - lo : 0;
  const uint T = nc + P.rows, per = (T + DSPLIT - 1) / DSPLIT;
  const uint j0 = sp * per, j1 = min(T, j0 + per);
  float q[4];
  UNR for (int i = 0; i < 4; ++i) q[i] = Qo[((ulong)r * DQH + qh) * DHD + lane + 32 * i] * rsqrt(float(DHD));
  float m = -INFINITY, l = 0.f, o[4] = {0.f, 0.f, 0.f, 0.f};
  for (uint j = j0; j < j1; ++j) {
    device const bfloat* kr; device const bfloat* vr;
    if (j < nc) { const ulong s = (ulong)((lo + j) % P.W); kr = RK + (s * DKH + kh) * DHD; vr = RV + (s * DKH + kh) * DHD; }
    else { const ulong b = j - nc; kr = BK + (b * DKH + kh) * DHD; vr = BV + (b * DKH + kh) * DHD; }
    float sc = 0.f;
    UNR for (int i = 0; i < 4; ++i) sc += q[i] * float(kr[lane + 32 * i]);
    sc = simd_sum(sc);
    const float mn = max(m, sc), f = exp(m - mn), p = exp(sc - mn);
    l = l * f + p;
    UNR for (int i = 0; i < 4; ++i) o[i] = o[i] * f + p * float(vr[lane + 32 * i]);
    m = mn;
  }
  const ulong pi = ((ulong)r * DQH + qh) * DSPLIT + sp;
  UNR for (int i = 0; i < 4; ++i) Op[pi * DHD + lane + 32 * i] = o[i];
  if (lane == 0) { ML[pi * 2] = m; ML[pi * 2 + 1] = l; }
}
kernel void d_attn_comb(device const float* Op [[buffer(0)]], device const float* ML [[buffer(1)]], device bfloat* out [[buffer(2)]],
                        constant DP& P [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint r = tg / DQH, qh = tg % DQH;
  if (r >= P.rows) return;
  const ulong b = ((ulong)r * DQH + qh) * DSPLIT;
  float M = -INFINITY;
  for (uint s = 0; s < DSPLIT; ++s) M = max(M, ML[(b + s) * 2]);
  float L = 0.f, acc = 0.f;
  for (uint s = 0; s < DSPLIT; ++s) {
    const float m = ML[(b + s) * 2];
    if (m == -INFINITY) continue;
    const float f = exp(m - M);
    L += ML[(b + s) * 2 + 1] * f;
    acc += Op[(b + s) * DHD + tid] * f;
  }
  out[((ulong)r * DQH + qh) * DHD + tid] = bfloat(acc / L);
}

// bf16 weights [N][K] times rows of bf16 x (P.rows <= 16, row stride src_ld) -> bf16 [rows][dst_ld]: the convs'
// kernel projections and the selector's hidden projection. A simdgroup per 2 weight rows, lanes over K by 8.
kernel void d_mvb(device const bfloat* Wt [[buffer(0)]], device const bfloat* X [[buffer(1)]], device bfloat* Y [[buffer(2)]],
                  constant DP& P [[buffer(3)]], constant uint& N [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint n0 = (tg * 4 + sg) * 2;
  if (n0 >= N) return;
  float acc[2][16];
  UNR for (int i = 0; i < 2; ++i) UNR for (int t = 0; t < 16; ++t) acc[i][t] = 0.f;
  for (uint c = lane * 8; c < HID; c += 256) {
    float w[2][8];
    UNR for (int i = 0; i < 2; ++i) ld8(Wt + (ulong)(n0 + i) * HID + c, w[i]);
    UNR for (int t = 0; t < 16; ++t) {
      if ((uint)t >= P.rows) break;
      float x[8];
      ld8(X + (ulong)t * P.src_ld + c, x);
      UNR for (int i = 0; i < 2; ++i) UNR for (int k = 0; k < 8; ++k) acc[i][t] = fma(w[i][k], x[k], acc[i][t]);
    }
  }
  UNR for (int i = 0; i < 2; ++i) UNR for (int t = 0; t < 16; ++t) {
    if ((uint)t >= P.rows) break;
    const float v = simd_sum(acc[i][t]);
    if (lane == 0) Y[(ulong)t * P.dst_ld + n0 + i] = bfloat(v);
  }
}

// ---- the candidate selector (DFlash 2): each draft slot's top 16 logits, then a greedy walk
// d_topk: one threadgroup (1024 threads) per slot: the 16 largest of the row's first voc logits (bf16, row stride
// src_ld), descending, ties to the lower id
kernel void d_topk(device const bfloat* logits [[buffer(0)]], device int* cand [[buffer(1)]], device float* unary [[buffer(2)]],
                   constant DP& P [[buffer(3)]], uint e [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  device const bfloat* l = logits + (ulong)e * P.src_ld;
  float tv[DTOPK]; int ti[DTOPK];
  for (int j = 0; j < DTOPK; ++j) { tv[j] = -INFINITY; ti[j] = 0x7fffffff; }
  for (uint i = tid; i < P.voc; i += 1024) {
    const float v = float(l[i]);
    if (!(v > tv[DTOPK - 1])) continue;
    int j = DTOPK - 1;
    while (j > 0 && v > tv[j - 1]) { tv[j] = tv[j - 1]; ti[j] = ti[j - 1]; --j; }
    tv[j] = v; ti[j] = (int)i;
  }
  threadgroup float sv[32]; threadgroup int si[32];
  threadgroup int win;
  int head = 0;
  for (int k = 0; k < DTOPK; ++k) {
    const float v = head < DTOPK ? tv[head] : -INFINITY;
    const int id = head < DTOPK ? ti[head] : 0x7fffffff;
    const float m = simd_max(v);
    const int mi = simd_min(v == m ? id : 0x7fffffff);
    if (lane == 0) { sv[sg] = m; si[sg] = mi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      const float v2 = sv[lane]; const int i2 = si[lane];
      const float m2 = simd_max(v2);
      const int w = simd_min(v2 == m2 ? i2 : 0x7fffffff);
      const float u = P.mode == 0 ? m2 : P.mode == 1 ? m2 * P.omul : P.cap * precise::tanh(m2 * P.omul / P.cap);
      if (lane == 0) { win = w; cand[e * DTOPK + k] = w == 0x7fffffff ? 0 : w; unary[e * DTOPK + k] = u; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (head < DTOPK && ti[head] == win) ++head;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
// d_walk: one threadgroup of DRANK threads. Slot e picks, among its 16 candidates c, the largest
// unary[e][c] + sum_r A[pred][r] * hp[e][r] * B[cand[e][c]][r], pred being the token picked at slot e-1 (the anchor
// tok[0] for slot 0); the pick goes to tok[1 + e]. A: predecessor codebook, B: successor codebook, hp: the
// selector's hidden projection of the slot's final hidden state.
kernel void d_walk(device const bfloat* A [[buffer(0)]], device const bfloat* Bt [[buffer(1)]], device const bfloat* hp [[buffer(2)]],
                   device const int* cand [[buffer(3)]], device const float* unary [[buffer(4)]], device int* tok [[buffer(5)]],
                   constant uint2& ns [[buffer(6)]], uint tid [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[DRANK / 32][DTOPK];
  threadgroup int pick;
  int pred = tok[0];
  const uint nd = ns.x;
  if (ns.y == 0) {  // no selector: each slot's top candidate
    if (tid < nd) tok[1 + tid] = cand[tid * DTOPK];
    return;
  }
  for (uint e = 0; e < nd; ++e) {
    const float w = float(A[(ulong)pred * DRANK + tid]) * float(hp[e * DRANK + tid]);
    for (int c = 0; c < DTOPK; ++c) {
      const float v = simd_sum(w * float(Bt[(ulong)cand[e * DTOPK + c] * DRANK + tid]));
      if (lane == 0) part[sg][c] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      float bv = -INFINITY; int bc = 0;
      for (int c = 0; c < DTOPK; ++c) {
        float sc = unary[e * DTOPK + c];
        for (int g = 0; g < DRANK / 32; ++g) sc += part[g][c];
        if (sc > bv) { bv = sc; bc = c; }
      }
      pick = cand[e * DTOPK + bc];
      tok[1 + e] = pick;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    pred = pick;
  }
}

// d_walk_s: the walk for sampled requests. Slot e draws its candidate from q_e = softmax(scale * score) over its 16
// candidates (score as in d_walk, scale = the selector-to-logit factor over the temperature), with the uniform u[e];
// the draw goes to tok[1 + e] and the slot's candidates and q_e to qc / qp, for the rejection step on the CPU.
kernel void d_walk_s(device const bfloat* A [[buffer(0)]], device const bfloat* Bt [[buffer(1)]], device const bfloat* hp [[buffer(2)]],
                     device const int* cand [[buffer(3)]], device const float* unary [[buffer(4)]], device int* tok [[buffer(5)]],
                     constant uint2& ns [[buffer(6)]], device const float* u [[buffer(7)]], device int* qc [[buffer(8)]],
                     device float* qp [[buffer(9)]], constant float& scale [[buffer(10)]], uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[DRANK / 32][DTOPK];
  threadgroup int pick;
  int pred = tok[0];
  const uint nd = ns.x;
  for (uint e = 0; e < nd; ++e) {
    if (ns.y) {
      const float w = float(A[(ulong)pred * DRANK + tid]) * float(hp[e * DRANK + tid]);
      for (int c = 0; c < DTOPK; ++c) {
        const float v = simd_sum(w * float(Bt[(ulong)cand[e * DTOPK + c] * DRANK + tid]));
        if (lane == 0) part[sg][c] = v;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      float sc[DTOPK], mx = -INFINITY;
      for (int c = 0; c < DTOPK; ++c) {
        float v = unary[e * DTOPK + c];
        if (ns.y) for (int g = 0; g < DRANK / 32; ++g) v += part[g][c];
        sc[c] = scale * v;
        mx = max(mx, sc[c]);
      }
      float tot = 0.f;
      for (int c = 0; c < DTOPK; ++c) { sc[c] = exp(sc[c] - mx); tot += sc[c]; }
      float x = u[e] * tot;
      int bc = DTOPK - 1;
      for (int c = 0; c < DTOPK; ++c) { x -= sc[c]; if (x < 0.f) { bc = c; break; } }
      for (int c = 0; c < DTOPK; ++c) { qc[e * DTOPK + c] = cand[e * DTOPK + c]; qp[e * DTOPK + c] = sc[c] / tot; }
      pick = cand[e * DTOPK + bc];
      tok[1 + e] = pick;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    pred = pick;
  }
}
