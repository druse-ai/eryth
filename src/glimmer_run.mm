// Muse Glimmer: the passes. One command buffer per decode token and per prefill chunk; nothing syncs on the CPU
// inside a pass. A decode pass reads its input token from the previous pass's GPU argmax.
#include "glimmer.h"

struct MVP { uint32_t K, ldx, ldy, nt, ends[4]; float omul, cap; };
struct MMP { uint32_t M, K, ldx, ldy, ends[4]; float omul, cap; };
struct NXP { uint32_t nt, K, ldx, ldy, ends[4]; float omul, cap; uint32_t sk, ncol; };
struct QKP { uint32_t pos0, nt, rope, cap; };
struct ADP { uint32_t klo, khi, cap, kb, nblk, kbase, poff, pad; };
struct XSP { uint32_t K, ldx, nt; };
struct CPP { uint32_t rows, cols, src_ld, dst_ld; };
struct APP { uint32_t pos0, nt, win, cap; };

static void ends_of(const GMat* m, int nm, uint32_t* e) {
  uint32_t r = 0;
  for (int i = 0; i < 4; ++i) { if (i < nm) r += m[i].rows; e[i] = r; }
}

void Glimmer::prof_cut(const char* k) {
  [enc endEncoding];
  [cb commit];
  wait_ok(cb, "profile");
  PStat& p = pstat[plabel.empty() ? std::string(k) : plabel];
  p.s += cb.GPUEndTime - cb.GPUStartTime; p.bytes += pbytes; p.flops += pflops; ++p.n;
  plabel.clear(); pbytes = pflops = 0;
  cb = [queue commandBuffer];
  enc = [cb computeCommandEncoder];
}

void Glimmer::mv(const char* k0, const char* which, const GMat* m, int nm, id<MTLBuffer> x, size_t xo, int ldx,
                 id<MTLBuffer> y, size_t yo, int ldy, float omul, float cap, int nt) {
  if (nt < 1 || nt > NTMAX) die("matvec over %d rows (1 to %d)", nt, NTMAX);
  if (nax && (nxmode || (fast_verify && nt >= fv_min)) && nx(m, nm, !strncmp(k0, "g_mvgu", 6), x, xo, ldx, y, yo, ldy, omul, cap, nt))
    return;
  if (nax && fast_verify && nt >= fv_min) {  // --fast-verify, shapes g_nx does not take: the prefill tile, rows past nt zero
    const bool gu = !strncmp(k0, "g_mvgu", 6);
    mm(cap > 0 ? "g_mm_h" : gu ? "g_mm_gu" : "g_mm_x", m, nm, x, ldx, y, ldy, nt, xo, yo, omul, cap);
    return;
  }
  MVP p{};
  p.K = m[0].K; p.ldx = ldx; p.ldy = ldy; p.nt = nt; p.omul = omul; p.cap = cap;
  const bool gu = !strncmp(k0, "g_mvgu", 6);
  ends_of(m, gu ? 1 : nm, p.ends);
  // one row: the shape picked for this matrix (g_mv_1_<simdgroups>_<rows>_<weights per lane>); several rows: g_mvn
  auto sh = mvs.find(which);
  const std::array<int, 3> shp = sh != mvs.end() ? sh->second : std::array<int, 3>{mvnsg, mvr, 16};
  int nsg = shp[0], R = shp[1];
  std::string kn = std::string(k0) + "_" + std::to_string(nsg) + "_" + std::to_string(R) + "_" + std::to_string(shp[2]);
  if (nt > 1) {  // the nt rows' 16-value sums, then the multi-row kernel
    if ((size_t)nt * p.K > xs_cap) die("g_xs: %d rows of %u", nt, p.K);
    XSP xp{p.K, (uint32_t)ldx, (uint32_t)nt};
    bind(x, xo, 0); bind(XSUM, 0, 2); bytes(&xp, sizeof xp, 3);
    go("g_xs", MTLSizeMake((nt * p.K / 16 + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
    R = 2; nsg = mvnsg;
    // g_mvn chunks K per lane as this matrix's one-row shape does (16 or 32 weights per lane), so a verify row's sums
    // are the decode pass's bit for bit
    kn = std::string(gu ? "g_mvgun_" : "g_mvn_") + std::to_string(nt) + (shp[2] == 32 ? "_32" : "");
    bind(XSUM, 0, 15);
  }
  bind(x, xo, 0);
  bind(y, yo, 1); bytes(&p, sizeof p, 2);
  for (int i = 0; i < 4; ++i) bmat(m[i < nm ? i : 0], 3 + 3 * i);
  const uint32_t rows = gu ? p.ends[0] : p.ends[3], per = nsg * R;
  if (prof) {
    pbytes = 0;
    for (int i = 0; i < nm; ++i) pbytes += (double)m[i].rows * m[i].K * (0.5 + 4.0 / S.GS);
    plabel = kn + " " + std::to_string(rows) + "x" + std::to_string(p.K);
  }
  go(kn.c_str(), MTLSizeMake((rows + per - 1) / per, 1, 1), MTLSizeMake(32 * nsg, 1, 1));
}

// g_nx + g_nxsum; false (nothing encoded) for shapes it does not take
bool Glimmer::nx(const GMat* m, int nm, bool gu, id<MTLBuffer> x, size_t xo, int ldx, id<MTLBuffer> y, size_t yo, int ldy,
                 float omul, float cap, int nt) {
  if (nt > 16) return false;
  NXP p{};
  p.nt = nt; p.K = m[0].K; p.ldx = ldx; p.ldy = ldy; p.omul = omul; p.cap = cap;
  ends_of(m, gu ? 1 : nm, p.ends);
  // tile shapes (BM tokens, BN weight rows, BK): the first in GL_NXS ("16,64,64;16,32,128") whose rows fit the matrix
  static const std::vector<std::array<int, 3>> shapes = [] {
    std::vector<std::array<int, 3>> v;
    const char* e = getenv("GL_NXS");
    for (const char* c = e ? e : "16,64,64"; *c;) {
      int a, b, k, n = 0;
      if (sscanf(c, "%d,%d,%d%n", &a, &b, &k, &n) != 3) die("GL_NXS: BM,BN,BK;...");
      v.push_back({a, b, k});
      c += n; if (*c == ';') ++c;
    }
    return v;
  }();
  const uint32_t nrow = gu ? p.ends[0] : p.ends[3];
  int bm = 0, bn = 0, bk = 0;
  uint32_t oc = 0;
  for (auto& sh : shapes) {
    const uint32_t o = gu ? sh[1] / 2 : sh[1];
    bool fit = nt <= sh[0] && p.K % sh[2] == 0;
    for (int i = 0; i < 4; ++i) fit = fit && p.ends[i] % o == 0;
    if (fit) { bm = sh[0]; bn = sh[1]; bk = sh[2]; oc = o; break; }
  }
  if (!oc) return false;
  p.ncol = gu ? 2 * nrow : nrow;
  const uint32_t tiles = nrow / oc, steps = p.K / bk;
  static const uint32_t target = getenv("GL_NXTG") ? atoi(getenv("GL_NXTG")) : 1280;  // threadgroups per matrix (split-K): 42.3 ms per 1-row pass at 1,280, 47.8 at 320 (M5 Max)
  uint32_t sk = std::max(1u, std::min(steps, (target + tiles - 1) / tiles));
  while (sk > 1 && (size_t)sk * 16 * p.ncol * 4 > NXB.length) --sk;
  if ((size_t)sk * 16 * p.ncol * 4 > NXB.length) die("g_nx: partials of %u columns", p.ncol);
  p.sk = sk;
  bind(x, xo, 0); bind(NXB, 0, 1); bytes(&p, sizeof p, 2);
  for (int i = 0; i < 4; ++i) bmat(m[i < nm ? i : 0], 3 + 3 * i);
  if (prof) {
    pbytes = 0;
    for (int i = 0; i < nm; ++i) pbytes += (double)m[i].rows * m[i].K * (0.5 + 4.0 / S.GS);
  }
  const std::string kn = std::string(gu ? "g_nx_gu_" : "g_nx_x_") + std::to_string(bm) + "_" + std::to_string(bn) + "_" + std::to_string(bk);
  if (prof) plabel = kn + " " + std::to_string(nrow) + "x" + std::to_string(p.K) + " sk" + std::to_string(sk);
  go(kn.c_str(), MTLSizeMake(tiles, sk, 1), MTLSizeMake(128, 1, 1));
  bind(y, yo, 0); bind(NXB, 0, 1); bytes(&p, sizeof p, 2);
  if (prof) plabel = "g_nxsum";
  go(gu ? "g_nxsum_gu" : "g_nxsum_x", MTLSizeMake((nt * nrow + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
  return true;
}

void Glimmer::copy_rows(id<MTLBuffer> src, size_t so, int src_ld, id<MTLBuffer> dst, size_t dof, int dst_ld, int rows, int cols) {
  if (rows <= 0) return;
  CPP p{(uint32_t)rows, (uint32_t)cols, (uint32_t)src_ld, (uint32_t)dst_ld};
  bind(src, so, 0); bind(dst, dof, 1); bytes(&p, sizeof p, 2);
  go("g_copy", MTLSizeMake((rows * cols / 8 + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
}

void Glimmer::mm(const char* k0, const GMat* m, int nm, id<MTLBuffer> x, int ldx, id<MTLBuffer> y, int ldy, int M,
                 size_t xo, size_t yo, float omul, float cap) {
  // g_mm: 64 tokens x 64 weight rows, 128 threads; g_mmn (tensor ops): 32 tokens x 128 weight rows, 128 threads
  const bool hd = !strcmp(k0, "g_mm_h");  // logits (--fast-verify only): 64-row tiles, 202,048 = 3,157 x 64
  if (hd && !nax) die("g_mm_h: tensor ops only");
  // tensor ops, matrices whose rows are not a multiple of 128 (--fast-verify: the drafter's lm_head): 64-row tiles
  bool n64 = false;
  if (nax && !strcmp(k0, "g_mm_x"))
    for (int i = 0; i < nm; ++i) n64 |= m[i].rows % 128 != 0;
  const int T[3] = {nax ? 32 : 64, hd || n64 ? 64 : nax ? 128 : 64, 128};
  const std::string kn = nax ? std::string("g_mmn") + (k0 + 4) + (n64 ? "_n64" : "") : std::string(k0);
  const char* k = kn.c_str();
  MMP p{};
  p.M = M; p.K = m[0].K; p.ldx = ldx; p.ldy = ldy; p.omul = omul; p.cap = cap;
  const bool gu = !strcmp(k0, "g_mm_gu");
  ends_of(m, gu ? 1 : nm, p.ends);
  for (int i = 0; i < 4; ++i) if (p.ends[i] % T[1]) die("g_mm: stacked matrices must have multiples of %d rows", T[1]);
  bind(x, xo, 0); bind(y, yo, 1); bytes(&p, sizeof p, 2);
  for (int i = 0; i < 4; ++i) bmat(m[i < nm ? i : 0], 3 + 3 * i);
  const uint32_t oc = gu ? T[1] / 2 : T[1], n = gu ? p.ends[0] : p.ends[3];
  if (prof) {
    plabel = std::string(k) + " " + std::to_string(n) + "x" + std::to_string(p.K);
    pflops = 2.0 * n * p.K * M * (gu ? 2 : 1);
  }
  go(k, MTLSizeMake((M + T[0] - 1) / T[0], n / oc, 1), MTLSizeMake(T[2], 1, 1));
}

void Glimmer::dump(int li, int which, int pos0, int nt) {
  auto it = std::find(dump_at.begin(), dump_at.end(), li);
  if (it == dump_at.end()) return;
  const size_t row = (size_t)S.HID * 2, slot = (size_t)(it - dump_at.begin()) * 2 + which;
  [enc endEncoding];
  id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
  [bl copyFromBuffer:H sourceOffset:0 toBuffer:dumpb[slot] destinationOffset:(size_t)pos0 * row size:(size_t)nt * row];
  [bl endEncoding];
  enc = [cb computeCommandEncoder];
}

void Glimmer::layer(int li, int pos0, int nt) {
  Lay& l = L[li];
  const bool dec = nt == 1 || vpass;  // decode kernels: one row, or the rows of a verify pass
  const int D = S.HID, QKV = S.QKVG();
  const GMat qkvg[4] = {l.q, l.k, l.v, l.g};
  if (dec) mv("g_mv_1", "qkvg", qkvg, 4, X, 0, D, QKVG, 0, QKV, 0, 0, nt);
  else mm("g_mm_x", qkvg, 4, X, D, QKVG, QKV, nt);
  const uint32_t cap = l.global ? maxctx : ring;
  QKP qp{(uint32_t)pos0, (uint32_t)nt, l.global ? 0u : 1u, cap};
  bind(QKVG, 0, 0); bind(Qb, 0, 1); bind(Kc[li], 0, 2); bind(Vc[li], 0, 3); bind(small, invf * 4, 4); bytes(&qp, sizeof qp, 5);
  go("g_qk", MTLSizeMake(S.NQH + S.NKV, nt, 1), MTLSizeMake(32, 1, 1));
  if (dec) {
    // row t (position pos0 + t) reads keys [klo, pos]: every position (global) or the window; blocks of kb keys from
    // the 32-aligned klo, at most about dnb blocks. Each row's blocks are those a one-row pass at its position uses.
    ADP ap[NTMAX];
    uint32_t nbm = 0;
    double keys = 0;
    for (int t = 0; t < nt; ++t) {
      const int pos = pos0 + t;
      const int nk = l.global ? pos + 1 : std::min(pos + 1, S.WIN);
      const uint32_t klo = pos + 1 - nk, kbase = klo & ~31u, span = pos + 1 - kbase;
      const uint32_t kb = std::max<uint32_t>(dkb, ((span + std::min(dnb, nblk_max - 1) - 1) / std::min(dnb, nblk_max - 1) + 31) / 32 * 32);
      ap[t] = ADP{klo, (uint32_t)pos, cap, kb, (span + kb - 1) / kb, kbase, (uint32_t)(t * part_row), 0};
      nbm = std::max(nbm, ap[t].nblk);
      keys += nk;
    }
    bind(Qb, 0, 0); bind(Kc[li], 0, 1); bind(Vc[li], 0, 2); bind(part, 0, 3); bytes(ap, sizeof(ADP) * nt, 4);
    if (prof) {
      plabel = std::string("g_attn_dec ") + (l.global ? "global" : "local");
      pbytes = 2.0 * S.NKV * keys * S.HD * 2;
    }
    go("g_attn_dec", MTLSizeMake(nbm, S.NKV, nt), MTLSizeMake(128, 1, 1));
    bind(part, 0, 0); bind(QKVG, 0, 1); bind(Oin, 0, 2); bytes(ap, sizeof(ADP) * nt, 3);
    go("g_attn_comb", MTLSizeMake(S.NQH, nt, 1), MTLSizeMake(S.HD, 1, 1));
  } else {
    APP ap{(uint32_t)pos0, (uint32_t)nt, l.global ? 0u : (uint32_t)S.WIN, cap};
    bind(Qb, 0, 0); bind(Kc[li], 0, 1); bind(Vc[li], 0, 2); bind(QKVG, 0, 3); bind(Oin, 0, 4); bytes(&ap, sizeof ap, 5);
    if (prof) {  // useful work: QK^T and PV over the visible keys
      plabel = std::string("g_attn_pf ") + (l.global ? "global" : "local");
      double keys = 0;
      for (int i = 0; i < nt; ++i) keys += l.global ? pos0 + i + 1 : std::min(pos0 + i + 1, S.WIN);
      pflops = 4.0 * S.NQH * S.HD * keys;
    }
    // Keep more independent threadgroups for short chunks. Only global KV is contiguous.
    const bool wide = wide_global && l.global && nt >= 1024;
    const int rows = wide ? 64 : 32;
    go(wide ? "g_attn_pf64" : "g_attn_pf", MTLSizeMake((nt + rows - 1) / rows, S.NQH, 1),
       MTLSizeMake(rows * 4, 1, 1));
  }
  if (dec) mv("g_mv_1", "o", &l.o, 1, Oin, 0, S.QD(), Y, 0, D, 0, 0, nt);
  else mm("g_mm_x", &l.o, 1, Oin, S.QD(), Y, D, nt);
  bind(Y, 0, 0); bind(H, 0, 1); bind(X, 0, 2); bind(small, l.n_pa * 4, 3); bind(small, l.n_pf * 4, 4);
  go("g_post", MTLSizeMake(nt, 1, 1), MTLSizeMake(D / 8, 1, 1));
  if (!dec) dump(li, 0, pos0, nt);
  const GMat gu[2] = {l.gate, l.up};
  if (dec) mv("g_mvgu_1", "gu", gu, 2, X, 0, D, ACT, 0, S.FF, 0, 0, nt);
  else mm("g_mm_gu", gu, 2, X, D, ACT, S.FF, nt);
  if (dec) mv("g_mv_1", "down", &l.down, 1, ACT, 0, S.FF, Y, 0, D, 0, 0, nt);
  else mm("g_mm_x", &l.down, 1, ACT, S.FF, Y, D, nt);
  const size_t nxt = li + 1 < S.NLAYER ? L[li + 1].n_in : n_final;
  bind(Y, 0, 0); bind(H, 0, 1); bind(X, 0, 2); bind(small, l.n_pff * 4, 3); bind(small, nxt * 4, 4);
  go("g_post", MTLSizeMake(nt, 1, 1), MTLSizeMake(D / 8, 1, 1));
  if (!dec) dump(li, 1, pos0, nt);
  // the drafter's tapped hidden states: H after this layer, for rows at positions >= cap_from, into row
  // (position - cap_base) of cap_buf ([row][taps][HID])
  if (cap_buf && tap_slot[li] >= 0 && pos0 + nt > cap_from) {
    const int r0 = std::max(0, cap_from - pos0);
    copy_rows(H, (size_t)r0 * D * 2, D, cap_buf, ((size_t)(pos0 + r0 - cap_base) * ntap + tap_slot[li]) * D * 2,
              ntap * D, nt - r0, D);
  }
}

void Glimmer::head(int row, int slot) {
  mv("g_mv_1", "head", &lmhead, 1, X, (size_t)row * S.HID * 2, S.HID, logits, 0, S.VOCAB, (float)S.OMUL, (float)S.CAP);
  const uint32_t n = S.VOCAB;
  bind(logits, 0, 0); bind(tok, 0, 1); bytes(&n, 4, 2); bind(tok, (size_t)(1 + slot % 4095) * 4, 3);
  go("g_argmax", MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
}

int Glimmer::prefill(const std::vector<int>& toks, int pos0) {
  const int n = (int)toks.size();
  if (n == 0) die("empty prompt");
  if (pos0 + n > maxctx) die("prompt of %d tokens at position %d does not fit the context (%d)", n, pos0, maxctx);
  for (int c0 = 0; c0 < n; c0 += CMAX) {
    const int nt = std::min(CMAX, n - c0);
    memcpy(ids.contents, toks.data() + c0, nt * 4);
    const double te = now_s();
    cb = [queue commandBuffer];
    enc = [cb computeCommandEncoder];
    bind(ids, 0, 0); bmat(embed, 1); bind(H, 0, 4); bind(X, 0, 5); bind(small, L[0].n_in * 4, 6);
    go("g_embed", MTLSizeMake(nt, 1, 1), MTLSizeMake(S.HID / 8, 1, 1));
    merge_images(nt, pos0 + c0);
    if (!dump_at.empty()) {  // the embedding output is the input of layer 0: dump slot "layer -1"
      [enc endEncoding];
      id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
      [bl copyFromBuffer:H sourceOffset:0 toBuffer:dumpb.back() destinationOffset:(size_t)(pos0 + c0) * S.HID * 2 size:(size_t)nt * S.HID * 2];
      [bl endEncoding];
      enc = [cb computeCommandEncoder];
    }
    for (int li = 0; li < S.NLAYER; ++li) layer(li, pos0 + c0, nt);
    if (c0 + nt == n) head(nt - 1, 0);
    [enc endEncoding];
    enc_s += now_s() - te;
    [cb commit];
    wait_ok(cb, "prefill");
  }
  return read_tok();
}

id<MTLCommandBuffer> Glimmer::decode_pass(int pos, int slot) {
  if (pos + 1 > maxctx) die("context full (%d positions)", maxctx);
  const double te = now_s();
  cb = [queue commandBuffer];
  enc = [cb computeCommandEncoder];
  bind(tok, 0, 0); bmat(embed, 1); bind(H, 0, 4); bind(X, 0, 5); bind(small, L[0].n_in * 4, 6);
  go("g_embed", MTLSizeMake(1, 1, 1), MTLSizeMake(S.HID / 8, 1, 1));
  for (int li = 0; li < S.NLAYER; ++li) layer(li, pos, 1);
  head(0, slot);
  [enc endEncoding];
  enc_s += now_s() - te;
  [cb commit];
  return cb;
}

id<MTLCommandBuffer> Glimmer::verify_pass(int pos, int nt, bool commit) {
  if (nt < 1 || nt > NTMAX) die("verify pass of %d rows", nt);
  if (pos + nt > maxctx) die("context full (%d positions)", maxctx);
  const double te = now_s();
  open_cb();
  bind(vtok, 0, 0); bmat(embed, 1); bind(H, 0, 4); bind(X, 0, 5); bind(small, L[0].n_in * 4, 6);
  go("g_embed", MTLSizeMake(nt, 1, 1), MTLSizeMake(S.HID / 8, 1, 1));
  vpass = true;
  for (int li = 0; li < S.NLAYER; ++li) layer(li, pos, nt);
  vpass = false;
  mv("g_mv_1", "head", &lmhead, 1, X, 0, S.HID, logits, 0, S.VOCAB, (float)S.OMUL, (float)S.CAP, nt);
  const uint32_t n = S.VOCAB;
  bind(logits, 0, 0); bind(vout, 0, 1); bytes(&n, 4, 2); bind(vout, 0, 3);
  go("g_argmax", MTLSizeMake(nt, 1, 1), MTLSizeMake(1024, 1, 1));
  enc_s += now_s() - te;
  id<MTLCommandBuffer> c = cb;
  if (commit) commit_cb();
  return c;
}

void Glimmer::open_cb() {
  if (cb_open) return;
  cb = [queue commandBuffer];
  enc = [cb computeCommandEncoder];
  cb_open = true;
}

id<MTLCommandBuffer> Glimmer::commit_cb() {
  if (!cb_open) die("commit without an open command buffer");
  [enc endEncoding];
  [cb commit];
  cb_open = false;
  return cb;
}

void Glimmer::wait_ok(id<MTLCommandBuffer> c, const char* what) {
  gpu_wait(c);
  if (c.status != MTLCommandBufferStatusCompleted || c.error)
    die("%s: GPU command buffer failed (status %d): %s", what, (int)c.status,
        c.error ? c.error.localizedDescription.UTF8String : "no error object");
}
