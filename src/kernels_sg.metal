// Batched-prefill kernels for GPUs without tensor ops (M4 and earlier): docs/prefill-no-tensor-ops.md.
// build.sh appends this file to kernels.metal (one source, compiled at startup), so it uses kernels.metal's
// definitions; it is part of the Metal 3.2 library only.
#if !NAXONLY
// qmm2: qmm (XM 0: bf16 activations) with other tile shapes and loads, for GPUs without tensor ops. Every output's
// arithmetic is qmm's: the same half operands (bf16 activations clamped to half's range; weights fma(s, q, b) in fp32,
// then rounded to half), the same 8x8 simdgroup MMAs in the same K order into one fp32 accumulator, the same
// epilogue. An output row of a simdgroup MMA does not depend on the other rows or columns of the tile
// (tools/row_invariance.mm), so the tile shape does not change any output bit (tools/qmm_bench.mm checks it).
// What changes: BN weight rows x BM activation rows per threadgroup in SGM x SGN simdgroups, K steps of BK, the
// weight tile stored n-major (k contiguous, vector stores) and read with transposed fragment loads, and the next
// K step's raw words (not converted floats) held in registers during the MMAs.
// one K step of qmm2 for the first TV of a simdgroup's TM row fragments
template <int TM, int TN, int TV, int BK, int LDX, int LDW>
inline void q2_mma(thread simdgroup_float8x8 (&acc)[TM][TN], threadgroup const half* xs, threadgroup const half* ws) {
  for (int kk = 0; kk < BK; kk += 8) {
    simdgroup_half8x8 a[TV], b[TN];
    for (int i = 0; i < TV; ++i) simdgroup_load(a[i], xs + i * 8 * LDX + kk, LDX);
    for (int j = 0; j < TN; ++j) simdgroup_load(b[j], ws + j * 8 * LDW + kk, LDW, ulong2(0, 0), true);
    for (int i = 0; i < TV; ++i)
      for (int j = 0; j < TN; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
  }
}
template <int BITS, int XM, int EM, int GR, int BM, int BN, int BK, int SGM, int SGN>
kernel void qmm2(QMM_ARGS) {
  constexpr int NTH = SGM * SGN * 32;
  constexpr int LDX = BK + 8, LDW = BK + 8;
  constexpr int XS = BM * LDX, WS = BN * LDW;
  constexpr int OC = EM == 2 ? BN / 2 : BN;                // output columns per threadgroup
  constexpr int EPI = EM == 2 ? BM * OC * 2 : 0;           // SwiGLU exchange: BM x OC floats (in halves)
  constexpr int SM = (XS + WS) > EPI ? (XS + WS) : EPI;
  threadgroup half smem[SM];
  threadgroup half* Xs = smem;
  threadgroup half* Ws = smem + XS;
  const uint n0 = tgp.x * OC;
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
  // activation loader: XPT consecutive values of one row per thread (whole 16-byte words)
  constexpr int XPT = BM * BK / NTH, XTR = BK / XPT;
  static_assert(XPT % 8 == 0 && (XM != 1 || HID % XPT == 0), "XPT");
  const uint xr = tid / XTR, xc = (tid % XTR) * XPT;
  const bool xvalid = xr < mcount;
  uint xrow = 0;
  if (xvalid) xrow = GR ? (uint)list[m0 + xr] / Q.xdiv : (m0 + xr) * Q.xmul + Q.xadd;
  device const bfloat* Xp = X + (ulong)xrow * Q.ldx + xc;
  device const float* Xf = (device const float*)X + (ulong)xrow * Q.ldx + xc;  // XM 2: fp32 rows
  // weight loader: WPT consecutive weights of one row per thread, within one group of 64
  constexpr int WPT = BN * BK / NTH, WTR = BK / WPT, WW = WPT * BITS / 32;
  static_assert(WPT % 8 == 0 && 64 % WPT == 0, "WPT");
  const uint wr = tid / WTR, wc = (tid % WTR) * WPT;
  uint wn;
  device const uint* Wp; device const bfloat* Sp; device const bfloat* Bp;
  if (EM >= 2) {
    wn = min(n0 + (wr % OC), Q.N - 1);
    if (wr < (uint)OC) { Wp = W; Sp = S; Bp = B; } else { Wp = W2; Sp = S2; Bp = B2; }
  } else {
    wn = min(n0 + wr, Q.N - 1);
    Wp = W; Sp = S; Bp = B;
  }
  const uint wpr = Q.K * BITS / 32, G = Q.K / 64;
  Wp += ew + (ulong)wn * wpr + wc * BITS / 32; Sp += es + (ulong)wn * G; Bp += es + (ulong)wn * G;

  constexpr int RM = BM / SGM, CN = BN / SGN, TM = RM / 8, TN = CN / 8;
  const uint sm = sg / SGN, sn = sg % SGN;
  simdgroup_float8x8 acc[TM][TN];
  for (int i = 0; i < TM; ++i) for (int j = 0; j < TN; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);

  uint4 xq[XPT / 8];
  float4 xf[XPT / 4];
  float xm[XPT], xr_ = 0.f;
  uint wq[WW];
  float s = 0.f, b = 0.f;
  auto fetch = [&](uint k0) {
    if (XM == 2) {
      if (xvalid) for (int i = 0; i < XPT / 4; ++i) xf[i] = *(device const float4*)(Xf + k0 + 4 * i);
    } else if (xvalid) {
      for (int i = 0; i < XPT / 8; ++i) xq[i] = *(device const uint4*)(Xp + k0 + 8 * i);
      if (XM == 1) {
        const uint kk = k0 + xc;
        xr_ = rinv[xrow * 4 + kk / HID];
        for (int i = 0; i < XPT; ++i) xm[i] = mult[kk + i];
      }
    }
    device const uint* wp = Wp + k0 * BITS / 32;
    // weights are 4-byte aligned only (see ldw): packed loads
    if (WW % 4 == 0) for (int i = 0; i < WW; i += 4) { packed_uint4 v = *(device const packed_uint4*)(wp + i); wq[i] = v.x; wq[i + 1] = v.y; wq[i + 2] = v.z; wq[i + 3] = v.w; }
    else if (WW % 2 == 0) for (int i = 0; i < WW; i += 2) { packed_uint2 v = *(device const packed_uint2*)(wp + i); wq[i] = v.x; wq[i + 1] = v.y; }
    else for (int i = 0; i < WW; ++i) wq[i] = wp[i];
    s = float(Sp[(k0 + wc) / 64]); b = float(Bp[(k0 + wc) / 64]);
  };
  auto store = [&]() {
    for (int i = 0; i < XPT / 8; ++i) {
      float f[8];
      if (!xvalid) {
        for (int j = 0; j < 8; ++j) f[j] = 0.f;
      } else if (XM == 2) {
        for (int j = 0; j < 8; ++j) f[j] = silu_b(rb(xf[2 * i + j / 4][j % 4] * 0.25f));
      } else {
        uint w4[4] = {xq[i].x, xq[i].y, xq[i].z, xq[i].w};
        for (int j = 0; j < 4; ++j) { f[2 * j] = as_type<float>(w4[j] << 16); f[2 * j + 1] = as_type<float>(w4[j] & 0xffff0000u); }
        if (XM == 1) for (int j = 0; j < 8; ++j) f[j] = rb(f[j] * xr_ * xm[8 * i + j]);
      }
      threadgroup half4* d = (threadgroup half4*)(Xs + xr * LDX + xc + 8 * i);
      d[0] = half4(clamp(float4(f[0], f[1], f[2], f[3]), -65504.f, 65504.f));
      d[1] = half4(clamp(float4(f[4], f[5], f[6], f[7]), -65504.f, 65504.f));
    }
    for (int g = 0; g < WPT / 4; ++g) {
      half4 h;
      for (int i = 0; i < 4; ++i) {
        const int j = 4 * g + i;
        uint v = BITS == 4 ? (wq[j / 8] >> (4 * (j % 8))) & 15u : (wq[j / 4] >> (8 * (j % 4))) & 255u;
        h[i] = half(fma(s, float(v), b));
      }
      *(threadgroup half4*)(Ws + wr * LDW + wc + 4 * g) = h;
    }
  };
  // 8-row fragments of this simdgroup that hold valid rows (a partial expert tile skips the others; rows do not
  // depend on each other, so this changes no valid output)
  const int tmv = clamp(((int)mcount - (int)(sm * RM) + 7) / 8, 0, TM);
  const uint kb = tgp.z * (Q.K / Q.ks), ke = kb + Q.K / Q.ks;
  fetch(kb);
  for (uint k0 = kb; k0 < ke; k0 += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    store();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 + BK < ke) fetch(k0 + BK);
    threadgroup const half* xs = Xs + sm * RM * LDX;
    threadgroup const half* wsp = Ws + sn * CN * LDW;
    if (GR) {  // a partial expert tile: only the fragments with valid rows (TM is at most 4)
      switch (tmv) {
        case 4: if (TM >= 4) q2_mma<TM, TN, 4, BK, LDX, LDW>(acc, xs, wsp); break;
        case 3: if (TM >= 3) q2_mma<TM, TN, 3, BK, LDX, LDW>(acc, xs, wsp); break;
        case 2: if (TM >= 2) q2_mma<TM, TN, 2, BK, LDX, LDW>(acc, xs, wsp); break;
        case 1: q2_mma<TM, TN, 1, BK, LDX, LDW>(acc, xs, wsp); break;
        default: break;
      }
    } else {
      q2_mma<TM, TN, TM, BK, LDX, LDW>(acc, xs, wsp);
    }
  }
  const uint lane = tid % 32, qid = lane / 4;
  const uint fm = (qid & 4) + ((lane / 2) % 4), fn = (qid & 2) * 2 + (lane % 2) * 2;
  if (EM == 2) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* Cs = (threadgroup float*)smem;  // BM x OC up values
    for (int i = 0; i < TM; ++i)
      for (int j = 0; j < TN; ++j) {
        const uint c = sn * CN + j * 8 + fn;
        if (c < (uint)OC) continue;
        auto e = acc[i][j].thread_elements();
        const uint r = sm * RM + i * 8 + fm;
        Cs[r * OC + c - OC] = e[0]; Cs[r * OC + c - OC + 1] = e[1];
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < TM; ++i)
      for (int j = 0; j < TN; ++j) {
        const uint c = sn * CN + j * 8 + fn;
        if (c >= (uint)OC) continue;
        auto e = acc[i][j].thread_elements();
        const uint r = sm * RM + i * 8 + fm;
        if (r >= mcount) continue;
        const uint yrow = GR ? (uint)list[m0 + r] : (m0 + r) * Q.ymul + Q.yadd;
        for (int h = 0; h < 2; ++h) {
          if (n0 + c + h >= Q.N) continue;
          float g = rb(e[h]), u = rb(Cs[r * OC + c + h]);
          Y[(ulong)yrow * Q.ldy + n0 + c + h] = bfloat(rb(silu_b(g) * u));
        }
      }
  } else if (Q.ks > 1) {
    device float* Pz = (device float*)Y + (ulong)tgp.z * Q.M * Q.N;
    for (int i = 0; i < TM; ++i) {
      const uint r = sm * RM + i * 8 + fm;
      if (r >= mcount) continue;
      for (int j = 0; j < TN; ++j) {
        auto e = acc[i][j].thread_elements();
        const uint c = sn * CN + j * 8 + fn;
        for (int h = 0; h < 2; ++h)
          if (n0 + c + h < Q.N) Pz[(ulong)(m0 + r) * Q.N + n0 + c + h] = e[h];
      }
    }
  } else {
    for (int i = 0; i < TM; ++i) {
      const uint r = sm * RM + i * 8 + fm;
      if (r >= mcount) continue;
      const uint yrow = GR ? (uint)list[m0 + r] : (m0 + r) * Q.ymul + Q.yadd;
      for (int j = 0; j < TN; ++j) {
        auto e = acc[i][j].thread_elements();
        const uint c = sn * CN + j * 8 + fn;
        for (int h = 0; h < 2; ++h) {
          if (n0 + c + h >= Q.N) continue;
          if (EM == 1) ((device float*)Y)[(ulong)yrow * Q.ldy + n0 + c + h] = rb(e[h]);
          else Y[(ulong)yrow * Q.ldy + n0 + c + h] = bfloat(e[h]);
        }
      }
    }
  }
}
// Batched prefill: delta_step with the per-token q/k norms and gates computed once per token and head (delta_qk_p)
// instead of by each of the 128 threads that use them, and the next token's inputs loaded during the current
// token's update (delta_step2). The values are delta_step's: delta_qk_p runs the same expressions with the same
// 8-lane reduction (16 values per lane, then red8), and the normalized q and k are bf16-rounded there, so storing
// them as bf16 is exact; delta_step2 runs delta_step's state update on them unchanged.
kernel void delta_qk_p(device const bfloat* conv_out [[buffer(0)]], device const bfloat* ba [[buffer(1)]],
                       device const float* Aexp [[buffer(2)]], device const float* dtb [[buffer(3)]],
                       device bfloat* qk [[buffer(4)]], device float2* gb [[buffer(5)]],
                       uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  // one threadgroup per token: 32 vectors (16 q heads, then 16 k heads) x 8 lanes of 16 values
  const uint t = tg, vec = tid / 8, sub = tid % 8, hk = vec % 16;
  const bool isk = vec >= 16;
  device const bfloat* c = conv_out + (ulong)t * CONVD + (isk ? KEYD : 0) + hk * DK + sub * 16;
  float x[16], sx = 0.f;
  for (int j = 0; j < 16; ++j) { x[j] = float(c[j]); sx += rb(x[j] * x[j]); }
  sx = rb(red8(sx));
  const float ix = rb(rsqrt(rb(sx + 1e-6f)));
  const float qscale = rb(0.08838834764831845f);
  device bfloat* o = qk + (ulong)t * (2 * KEYD) + (isk ? KEYD : 0) + hk * DK + sub * 16;
  if (isk) for (int j = 0; j < 16; ++j) o[j] = bfloat(rb(x[j] * ix));
  else for (int j = 0; j < 16; ++j) o[j] = bfloat(rb(rb(x[j] * ix) * qscale));
  if (tid < NVH) {
    const uint h = tid;
    float bv = float(ba[t * 64 + h]), av = float(ba[t * 64 + 32 + h]);
    float xa = rb(av + dtb[h]);
    float sp = rb(max(xa, 0.f) + log(1.0f + exp(-fabs(xa))));
    float g = exp(-Aexp[h] * sp);
    float beta = rb(sigm(bv));
    gb[t * NVH + h] = float2(g, beta);
  }
}
#define DSTEP2_ARGS device const bfloat* conv_out [[buffer(0)]], device const bfloat* qk [[buffer(1)]], \
  device const float2* gb [[buffer(2)]], device float* state [[buffer(4)]], \
  device bfloat* y [[buffer(5)]], constant StepP& P [[buffer(6)]], \
  uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
kernel void delta_step2(DSTEP2_ARGS) {
  const uint h = tg / 4, r = tid / 8, sub = tid % 8;
  const uint dv = (tg % 4) * 32 + r, hk = h / 2;
  const ulong SL = (ulong)NVH * 128 * 128;
  device float* st_in = state + (ulong)P.cur * SL + ((ulong)h * 128 + dv) * 128 + sub * 16;
  float s[16];
  for (int j = 0; j < 16; ++j) s[j] = st_in[j];
  const int ntt = P.nt;
  device const bfloat* qp = qk + hk * DK + sub * 16;
  device const bfloat* kp = qk + KEYD + hk * DK + sub * 16;
  device const bfloat* vp = conv_out + 2 * KEYD + h * 128 + dv;
  uint4 nq0 = *(device const uint4*)qp, nq1 = *(device const uint4*)(qp + 8);
  uint4 nk0 = *(device const uint4*)kp, nk1 = *(device const uint4*)(kp + 8);
  float nv = float(vp[0]);
  float2 ngb = gb[h];
  for (int t = 0; t < ntt; ++t) {
    const uint4 q0 = nq0, q1 = nq1, k0 = nk0, k1 = nk1;
    const float v = nv;
    const float2 cgb = ngb;
    if (t + 1 < ntt) {
      const ulong o = (ulong)(t + 1) * (2 * KEYD);
      nq0 = *(device const uint4*)(qp + o); nq1 = *(device const uint4*)(qp + o + 8);
      nk0 = *(device const uint4*)(kp + o); nk1 = *(device const uint4*)(kp + o + 8);
      nv = float(vp[(ulong)(t + 1) * CONVD]);
      ngb = gb[(t + 1) * NVH + h];
    }
    float q[16], k[16];
    const uint qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    const uint kw[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
    for (int j = 0; j < 8; ++j) {
      q[2 * j] = as_type<float>(qw[j] << 16); q[2 * j + 1] = as_type<float>(qw[j] & 0xffff0000u);
      k[2 * j] = as_type<float>(kw[j] << 16); k[2 * j + 1] = as_type<float>(kw[j] & 0xffff0000u);
    }
    const float g = cgb.x, beta = cgb.y;
    float kv = 0.f;
    for (int j = 0; j < 16; ++j) { s[j] *= g; kv += s[j] * k[j]; }
    kv = red8(kv);
    float delta = (v - kv) * beta, o = 0.f;
    for (int j = 0; j < 16; ++j) { s[j] += k[j] * delta; o += s[j] * q[j]; }
    o = red8(o);
    if (sub == 0) y[t * VALD + h * 128 + dv] = bfloat(o);
    if (P.smode == 0 || t == ntt - 1) {
      int slot = P.smode == 0 ? (P.cur + 1 + t) % P.nslot : (P.cur + 1) % P.nslot;
      device float* st_out = state + (ulong)slot * SL + ((ulong)h * 128 + dv) * 128 + sub * 16;
      for (int j = 0; j < 16; ++j) st_out[j] = s[j];
    }
  }
}
// dconv_p for 4 channels and DCT tokens per thread: the window rows are loaded once (bfloat4) instead of four times
// (scalar), and each output is dconv_p's expression (same products, same order of the sums)
#define DCT 8
kernel void dconv_p4(device const bfloat* qkv [[buffer(0)]], device const bfloat* cstate [[buffer(1)]],
                     device const float* convw [[buffer(2)]], device bfloat* conv_out [[buffer(3)]],
                     constant uint& nt [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
  const uint c = (gid % (CONVD / 4)) * 4, t0 = (gid / (CONVD / 4)) * DCT;
  if (t0 >= nt) return;
  const uint n = min((uint)DCT, nt - t0);
  float4 wv[4];
  for (int j = 0; j < 4; ++j) wv[j] = ((device const float4*)convw)[c + j];
  const float4 w0 = float4(wv[0][0], wv[1][0], wv[2][0], wv[3][0]), w1 = float4(wv[0][1], wv[1][1], wv[2][1], wv[3][1]);
  const float4 w2 = float4(wv[0][2], wv[1][2], wv[2][2], wv[3][2]), w3 = float4(wv[0][3], wv[1][3], wv[2][3], wv[3][3]);
  float4 r[DCT + 3];
  for (uint i = 0; i < n + 3; ++i) {
    const uint j = t0 + i;
    r[i] = j < 3 ? float4(*(device const bfloat4*)(cstate + j * CONVD + c)) : float4(*(device const bfloat4*)(qkv + (ulong)(j - 3) * CONVD + c));
  }
  for (uint i = 0; i < n; ++i) {
    float4 o;
    for (int k = 0; k < 4; ++k) o[k] = r[i][k] * w0[k] + r[i + 1][k] * w1[k] + r[i + 2][k] * w2[k] + r[i + 3][k] * w3[k];
    bfloat4 y;
    for (int k = 0; k < 4; ++k) y[k] = bfloat(silu_b(rb(o[k])));
    *(device bfloat4*)(conv_out + (ulong)(t0 + i) * CONVD + c) = y;
  }
}
// Batched prefill: idx_score for IXT tokens per threadgroup. Each thread scores one block for all IXT tokens, so a
// block's key row is read once per IXT tokens instead of once per token; each (token, block, head) sum runs over the
// 128 dims in the same order as idx_score (bf16 block keys only; kv8's q8_0 block keys use idx_score).
#define IXT 8
kernel void idx_score_p(device const bfloat* IQ [[buffer(0)]], device const bfloat* BK [[buffer(1)]],
                        device float* scores [[buffer(2)]], constant StepP& P [[buffer(3)]], constant uint& tgs_per_tok [[buffer(4)]],
                        uint2 tgp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint t0 = tgp.y * IXT, b = tgp.x * 256 + tid;
  threadgroup float4 q[IXT][IH * IHD / 4];
  for (uint i = tid; i < IXT * IH * IHD; i += 256) {
    const uint tt = i / (IH * IHD), e = i % (IH * IHD);
    ((threadgroup float*)q[tt])[e] = t0 + tt < (uint)P.nt ? float(IQ[(t0 + tt) * IH * IHD + e]) : 0.f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int nbmax = (P.pos0 + (int)min(t0 + IXT, (uint)P.nt)) / CR;  // blocks of the last token of the group
  if ((int)b >= nbmax) return;
  float a[IXT][IH];
  for (int tt = 0; tt < IXT; ++tt) for (int hh = 0; hh < IH; ++hh) a[tt][hh] = 0.f;
#if !BK8
  device const uint4* kp = (device const uint4*)(BK + (ulong)b * IHD);
  for (int d8 = 0; d8 < IHD / 8; ++d8) {
    const uint4 w = kp[d8];
    const float kd[8] = {as_type<float>(w.x << 16), as_type<float>(w.x & 0xffff0000u), as_type<float>(w.y << 16), as_type<float>(w.y & 0xffff0000u),
                         as_type<float>(w.z << 16), as_type<float>(w.z & 0xffff0000u), as_type<float>(w.w << 16), as_type<float>(w.w & 0xffff0000u)};
    for (int tt = 0; tt < IXT; ++tt)
      for (int hh = 0; hh < IH; ++hh) {
        const float4 qa = q[tt][(hh * IHD + d8 * 8) / 4], qb = q[tt][(hh * IHD + d8 * 8) / 4 + 1];
        float x = a[tt][hh];
        x = fma(qa[0], kd[0], x); x = fma(qa[1], kd[1], x); x = fma(qa[2], kd[2], x); x = fma(qa[3], kd[3], x);
        x = fma(qb[0], kd[4], x); x = fma(qb[1], kd[5], x); x = fma(qb[2], kd[6], x); x = fma(qb[3], kd[7], x);
        a[tt][hh] = x;
      }
  }
#endif
  for (int tt = 0; tt < IXT; ++tt) {
    const uint t = t0 + tt;
    if (t >= (uint)P.nt) break;
    const int nb = (P.pos0 + (int)t + 1) / CR;
    if (nb <= BTOPK || (int)b >= nb) continue;
    float s = 0.f;
    for (int hh = 0; hh < IH; ++hh) s += max(a[tt][hh], 0.f);
    scores[(ulong)t * (P.maxctx / CR) + b] = s / sqrt(float(IHD));
  }
}
// ---------------------------------------------------------------- batched prefill attention on simdgroup matrices
// attn_mma_p (QW_ATTMMA, bf16 KV): one threadgroup per (token, KV head, split of KSP keys), its 8 q heads as the
// rows of the matrices. Keys come in steps of 16 (K and V rows staged in threadgroup memory); S = q.K^T from bf16
// operands (exact products, fp32 sums: 4 partial sums of 64 dims, then added), the online softmax per step of 16
// keys, and O += P.V with P carried as three bf16 terms (hi + mid + lo == P exactly), so every product is the fp32
// one and only the order of the sums differs from attn_decode (an E2 change, docs/correctness.md). The splits are
// KSP keys long (NSP partials per head instead of NSPLIT), merged by attn_combine_p as attn_combine does.
#ifndef KSP
#define KSP 512
#endif
#define NSP ((BUDGET + CR + KSP - 1) / KSP)
#ifndef ACH
#define ACH 16   // keys per step (8 or 16)
#endif
#define ALD (HD + 8)
#define ANKT (ACH / 8)   // key tiles per step
#define ANDQ (8 / ANKT)  // simdgroups sharing a key tile (each takes HD / ANDQ dims of the q.k sums)
#if !KV8
kernel void attn_mma_p(device const bfloat* Q [[buffer(0)]], device const bfloat* Kc [[buffer(1)]],
                       device const bfloat* Vc [[buffer(2)]], device const int* sel [[buffer(3)]],
                       device float* O [[buffer(4)]], device float* ML [[buffer(5)]], constant StepP& P [[buffer(6)]],
                       uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  // split-major order: the threadgroups running at once are many tokens at the same split
  const uint t = tg % P.nt, kvh = (tg / P.nt) % NKV, split = tg / (P.nt * NKV);
  const int p = P.pos0 + (int)t, nb = (p + 1) / CR;
  const bool sparse = nb > BTOPK;
  const int count = sparse ? BUDGET + (p + 1 - nb * CR) : p + 1;
  const int k0 = split * KSP, k1 = min(count, k0 + KSP);
  const ulong ob0 = (ulong)(t * NQH + kvh * 8) * NSP + split;  // partial of the threadgroup's first head
  if (k0 >= k1) {
    for (uint i = tid; i < 8 * HD; i += 256) O[(ob0 + (i / HD) * NSP) * HD + i % HD] = 0.f;
    if (tid < 8) { ML[(ob0 + tid * NSP) * 2] = -INFINITY; ML[(ob0 + tid * NSP) * 2 + 1] = 0.f; }
    return;
  }
  const ulong base = (ulong)kvh * P.maxctx;
  device const int* sl = sel + t * BTOPK;
  threadgroup bfloat Ks[ACH][ALD], Vs[ACH][ALD];
  threadgroup float Sp[ANDQ][8][ACH];
  threadgroup bfloat Pt[3][8][ACH];
  threadgroup float alpha[8];
  // S: simdgroup sg takes key tile sg % ANKT and the dims [HD / ANDQ * (sg / ANKT), +HD / ANDQ): its q fragments
  // stay in registers
  constexpr int NQF = HD / ANDQ / 8;
  const uint kt = sg % ANKT, dq = sg / ANKT;
  simdgroup_bfloat8x8 qa[NQF];
  device const bfloat* qrow = Q + (ulong)(t * NQH + kvh * 8) * HD;
  for (int i = 0; i < NQF; ++i) simdgroup_load(qa[i], qrow + dq * (HD / ANDQ) + i * 8, HD);
  // O: simdgroup sg owns dims [32 * sg, +32), four 8x8 fp32 accumulators
  simdgroup_float8x8 acc[4];
  for (int j = 0; j < 4; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
  // softmax threads (tid < 8 * ACH): head sr, key sk of the step; every thread of a head keeps that head's m and l
  const uint sr = tid / ACH, sk = tid % ACH;
  float m = -INFINITY, l = 0.f;
  // staging: thread tid loads 4 * ACH bytes (2 * ACH dims) of one key's K row (tid < 128) or V row (tid >= 128)
  constexpr int TPK = 128 / ACH, NW = ACH / 4;  // threads per key row, uint4 words per thread
  const uint lk = (tid % 128) / TPK, lc = tid % TPK;
  const bool isv = tid >= 128;
  device const bfloat* src = isv ? Vc : Kc;
  threadgroup bfloat* dst = isv ? &Vs[lk][lc * 2 * ACH] : &Ks[lk][lc * 2 * ACH];
  uint4 w[NW];
#define AMMA_FETCH(I0) { \
    const int i = (I0) + (int)lk; \
    if (i < k1) { \
      const int kp = sparse ? (i < BUDGET ? sl[i / CR] * CR + i % CR : nb * CR + (i - BUDGET)) : i; \
      device const uint4* r = (device const uint4*)(src + (base + kp) * HD + lc * 2 * ACH); \
      for (int j = 0; j < NW; ++j) w[j] = r[j]; \
    } else { \
      for (int j = 0; j < NW; ++j) w[j] = uint4(0); \
    } }
  AMMA_FETCH(k0)
  for (int i0 = k0; i0 < k1; i0 += ACH) {
    for (int j = 0; j < NW; ++j) ((threadgroup uint4*)dst)[j] = w[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i0 + ACH < k1) AMMA_FETCH(i0 + ACH)
    {
      simdgroup_float8x8 s = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
      for (int i = 0; i < NQF; ++i) {
        simdgroup_bfloat8x8 kb;
        simdgroup_load(kb, &Ks[kt * 8][dq * (HD / ANDQ) + i * 8], ALD, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s, qa[i], kb, s);
      }
      simdgroup_store(s, &Sp[dq][0][kt * 8], ACH);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8 * ACH) {
      const bool ok = i0 + (int)sk < k1;
#if ANDQ == 4
      const float sc = ok ? ((Sp[0][sr][sk] + Sp[1][sr][sk]) + (Sp[2][sr][sk] + Sp[3][sr][sk])) * 0.0625f : -INFINITY;
#else
      const float sc = ok ? (((Sp[0][sr][sk] + Sp[1][sr][sk]) + (Sp[2][sr][sk] + Sp[3][sr][sk])) +
                             ((Sp[4][sr][sk] + Sp[5][sr][sk]) + (Sp[6][sr][sk] + Sp[7][sr][sk]))) * 0.0625f : -INFINITY;
#endif
      float rm = sc;
      for (uint x = 1; x < ACH; x *= 2) rm = max(rm, simd_shuffle_xor(rm, x));
      const float mn = max(m, rm);
      const float al = m == -INFINITY ? (mn == -INFINITY ? 1.f : 0.f) : exp(m - mn);
      const float e = ok ? exp(sc - mn) : 0.f;
      float rs = e;
      for (uint x = 1; x < ACH; x *= 2) rs += simd_shuffle_xor(rs, x);
      l = l * al + rs;
      m = mn;
      const bfloat h = bfloat(e);
      const float r1 = e - float(h);
      const bfloat md = bfloat(r1);
      Pt[0][sr][sk] = h; Pt[1][sr][sk] = md; Pt[2][sr][sk] = bfloat(r1 - float(md));
      if (sk == 0) alpha[sr] = al;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      bool one = true;
      for (int r = 0; r < 8; ++r) one = one && alpha[r] == 1.f;
      if (!one) {  // rows times alpha: diag(alpha) . acc, exact (one nonzero product per element)
        simdgroup_float8x8 dg = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        threadgroup float* dd = &Sp[0][0][0];  // reuse: 8x8 diagonal, written by every simdgroup alike
        if (lane < 8) { for (int c = 0; c < 8; ++c) dd[sg * 64 + lane * 8 + c] = 0.f; dd[sg * 64 + lane * 9] = alpha[lane]; }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_load(dg, dd + sg * 64, 8);
        for (int j = 0; j < 4; ++j) simdgroup_multiply(acc[j], dg, acc[j]);
      }
      for (int kk = 0; kk < ACH / 8; ++kk) {
        simdgroup_bfloat8x8 pa[3];
        for (int z = 0; z < 3; ++z) simdgroup_load(pa[z], &Pt[z][0][kk * 8], ACH);
        for (int j = 0; j < 4; ++j) {
          simdgroup_bfloat8x8 vb;
          simdgroup_load(vb, &Vs[kk * 8][sg * 32 + j * 8], ALD);
          simdgroup_multiply_accumulate(acc[j], pa[2], vb, acc[j]);
          simdgroup_multiply_accumulate(acc[j], pa[1], vb, acc[j]);
          simdgroup_multiply_accumulate(acc[j], pa[0], vb, acc[j]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (int j = 0; j < 4; ++j) simdgroup_store(acc[j], O + ob0 * HD + sg * 32 + j * 8, (ulong)NSP * HD);
  if (tid < 8 * ACH && sk == 0) { ML[(ob0 + sr * NSP) * 2] = m; ML[(ob0 + sr * NSP) * 2 + 1] = l; }
}
// attn_combine over attn_mma_p's NSP partials (attn_combine's arithmetic)
kernel void attn_combine_p(COMB_ARGS) {
  const uint t = tg / NQH, h = tg % NQH;
  const ulong b = (ulong)(t * NQH + h) * NSP;
  float M = -INFINITY;
  for (int s = 0; s < NSP; ++s) M = max(M, ML[(b + s) * 2]);
  float L = 0.f, o = 0.f;
  for (int s = 0; s < NSP; ++s) {
    float m = ML[(b + s) * 2];
    if (m == -INFINITY) continue;
    float f = exp(m - M);
    L += ML[(b + s) * 2 + 1] * f;
    o += O[(b + s) * HD + tid] * f;
  }
  float g = float(qraw[t * QPD + h * 512 + HD + tid]);
  X[t * 4096 + h * HD + tid] = bfloat(rb(o / L) * rb(sigm(g)));
}
#endif  // !KV8
#define IQ2(NAME, EM, GR, BM, BN, BK, SGM, SGN) template [[host_name(#NAME)]] kernel void qmm2<QBITS, 0, EM, GR, BM, BN, BK, SGM, SGN>(QMM_ARGS);
#define IQ2X(NAME, XM, EM, BM, BN, BK, SGM, SGN) template [[host_name(#NAME)]] kernel void qmm2<QBITS, XM, EM, 0, BM, BN, BK, SGM, SGN>(QMM_ARGS);
// the shapes the engine uses (engine_prefill.mm qmm(); others: tools/qmm_bench.mm, docs/prefill-no-tensor-ops.md)
IQ2(q2x_a, 0, 0, 64, 64, 32, 2, 2)      // dense
IQ2(q2gu_a, 2, 0, 64, 64, 32, 2, 2)     // shared expert gate/up + SwiGLU
IQ2(q2gug_a, 2, 1, 32, 64, 32, 1, 4)    // routed experts gate/up + SwiGLU
IQ2(q2dng_b, 0, 1, 32, 128, 32, 1, 4)   // routed experts down
IQ2X(q2mix_c, 2, 0, 64, 128, 32, 2, 4)  // HC mix (fp32 activations)
IQ2X(q2hc_u, 1, 1, 16, 8, 128, 2, 1)    // HC projection: the 4 inject columns after the 256 (hc_p)
#endif  // !NAXONLY
