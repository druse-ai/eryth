// Muse Glimmer: the DFlash 2 drafter (meta-models/Muse-Glimmer-1.5-30B-INT4-assistant): config, weights, and the
// encoding of its two passes, context injection (target features into its KV ring) and block drafting.
#include "glimmer.h"
#include "cli.h"

static constexpr int DSPLIT = 32;  // d_attn's key splits (kernels_glimmer_draft.metal)
struct DP { uint32_t rows, pos0, nctx, W, side, src_ld, dst_ld; int32_t mask; uint32_t voc, mode; float omul, cap; };

static bool load_json(const std::string& p, JV& v) {
  std::string s = read_file(p, 16u << 20);
  if (s.empty()) return false;
  JP jp{s.data(), s.data() + s.size()};
  v = jp.doc();
  return !jp.bad && v.t == JV::OBJ;
}

void Glimmer::df_config() {
  const std::string p = df_dir + "/config.json";
  JV c;
  if (!load_json(p, c)) die("dflash: %s: missing or not a JSON object", p.c_str());
  auto num = [&](const JV* o, const char* k, long long lo, long long hi) -> int {
    const JV* v = o ? o->get(k) : nullptr;
    long long x = 0;
    if (!v || !v->is_int(lo, hi, &x)) die("dflash: %s: %s missing or outside [%lld, %lld]", p.c_str(), k, lo, hi);
    return (int)x;
  };
  auto real = [&](const JV* o, const char* k) -> double {
    const JV* v = o ? o->get(k) : nullptr;
    if (!v || v->t != JV::NUM) die("dflash: %s: %s missing or not a number", p.c_str(), k);
    return v->n;
  };
  const JV* arch = c.get("architectures");
  if (!arch || arch->t != JV::ARR || arch->a.empty() || arch->a[0].t != JV::STR || arch->a[0].s != "DFlash2DraftModel")
    die("dflash: %s: architectures must be [DFlash2DraftModel]", p.c_str());
  const JV* dc = c.get("dflash_config");
  if (!dc || dc->t != JV::OBJ) die("dflash: %s: no dflash_config", p.c_str());
  if (num(&c, "hidden_size", 1, 1 << 20) != S.HID) die("dflash: hidden_size differs from the target's %d", S.HID);
  if (num(&c, "vocab_size", 1, 1 << 24) != S.VOCAB) die("dflash: vocab_size differs from the target's %d", S.VOCAB);
  D.L = num(&c, "num_hidden_layers", 1, 64);
  D.QH = num(&c, "num_attention_heads", 1, 256);
  D.KH = num(&c, "num_key_value_heads", 1, 256);
  D.FF = num(&c, "intermediate_size", 512, 1 << 20);
  if (num(&c, "head_dim", 1, 1024) != 128) die("dflash: head_dim must be 128");
  if (D.QH % D.KH || D.QH / D.KH > 32) die("dflash: q heads per kv head must divide and be at most 32");
  if (D.FF % 512 || D.QH * 128 % 512) die("dflash: intermediate_size and the attention width must be multiples of 512");
  D.eps = real(&c, "rms_norm_eps");
  const JV* rp = c.get("rope_parameters");
  D.theta = real(rp && rp->t == JV::OBJ ? rp : nullptr, "rope_theta");
  D.W = num(&c, "sliding_window", 64, 1 << 20);
  const JV* causal = c.get("is_causal");
  if (!causal || causal->t != JV::BOOL || causal->n != 0) die("dflash: %s: is_causal must be false (block attention is non-causal)", p.c_str());
  D.B = num(dc, "block_size", 2, NTMAX);
  D.mask = num(dc, "mask_token_id", 0, S.VOCAB - 1);
  if (num(dc, "conv_kernel_size", 2, 2) != 2) die("dflash: conv_kernel_size 2 expected");
  const int cgs = (int)num(dc, "conv_group_size", 1, 4096);
  if (cgs > S.HID || S.HID % cgs) die("dflash: conv_group_size %d must divide hidden_size %d", cgs, S.HID);
  D.CG = S.HID / cgs;
  D.RANK = num(dc, "selector_rank", 256, 256);
  D.TOPK = num(dc, "selector_top_k", 16, 16);
  const JV* tl = dc->get("target_layer_ids");
  if (!tl || tl->t != JV::ARR || tl->a.empty() || tl->a.size() > 8) die("dflash: target_layer_ids: 1 to 8 layers");
  D.taps.clear();
  for (auto& x : tl->a) {
    long long v;
    if (!x.is_int(0, S.NLAYER - 1, &v)) die("dflash: target_layer_ids must be layers of the target");
    if (std::find(D.taps.begin(), D.taps.end(), (int)v) != D.taps.end()) die("dflash: target layer %lld appears twice", v);
    D.taps.push_back((int)v);
  }
  const JV* qc = c.get("quantization_config");
  const JV* qm = qc && qc->t == JV::OBJ ? qc->get("quant_method") : nullptr;
  if (!qm || qm->t != JV::STR || qm->s != "fractional_q4" || num(qc, "group_size", 1, 4096) != S.GS)
    die("dflash: needs the fractional_q4 drafter with groups of %d", S.GS);
  xs_kmax = std::max({xs_kmax, (int)D.taps.size() * S.HID, D.FF});  // the widest x of its matvecs
  ntap = (int)D.taps.size();
}

GMat Glimmer::dmat(const std::string& n, int rows, int K) {
  const Tensor& w = dst.get(n + ".weight_packed");
  const Tensor& s = dst.get(n + ".weight_scale");
  const Tensor& o = dst.get(n + ".weight_offset");
  if (w.dtype != "U8" || s.dtype != "F16" || o.dtype != "F16") die("dflash: %s: expected U8 codes and F16 scale/offset", n.c_str());
  const std::vector<int64_t> ws{rows, K / 2}, ss{rows, K / S.GS};
  if (w.shape != ws || s.shape != ss || o.shape != ss) die("dflash: %s: shapes do not match [%d, %d]", n.c_str(), rows, K);
  GMat m;
  m.wb = dst.bufs[w.file]; m.sb = dst.bufs[s.file]; m.ob = dst.bufs[o.file];
  m.w = w.off + dst.bdelta[w.file]; m.s = s.off + dst.bdelta[s.file]; m.o = o.off + dst.bdelta[o.file];
  if (m.w % 8 || m.s % 2 || m.o % 2) die("dflash: %s: misaligned tensor", n.c_str());
  m.rows = rows; m.K = K;
  return m;
}

// a BF16 matrix [rows][K] for d_mvb (16-byte loads): bound in place when aligned, else copied
Glimmer::BMat Glimmer::dbf(const std::string& n, int rows, int K) {
  const Tensor& t = dst.get(n);
  if (t.dtype != "BF16" || t.shape != std::vector<int64_t>{rows, K}) die("dflash: %s: expected BF16 [%d, %d]", n.c_str(), rows, K);
  BMat b;
  b.off = t.off + dst.bdelta[t.file];
  b.buf = dst.bufs[t.file];
  if (b.off % 16) { b.buf = [dev newBufferWithBytes:dst.ptr(t) length:t.nbytes options:MTLResourceStorageModeShared]; b.off = 0; }
  if (!b.buf) die("dflash: alloc failed for %s", n.c_str());
  return b;
}

size_t Glimmer::dput(const std::vector<float>& v) {
  size_t o = dsmallv.size();
  dsmallv.insert(dsmallv.end(), v.begin(), v.end());
  while (dsmallv.size() % 4) dsmallv.push_back(0);
  return o;
}

void Glimmer::df_load() {
  const double t0 = now_s();
  dst.add_file(df_dir + "/model.safetensors", dev);
  const int H = S.HID, QD = D.QH * 128, KVD = D.KH * 128, NC = 4 * D.CG;
  dfc = dmat("fc", H, ntap * H);
  d_hnorm = dput(dst.f32("hidden_norm.weight", H));
  d_fnorm = dput(dst.f32("norm.weight", H));
  std::vector<float> inv(64);
  for (int i = 0; i < 64; ++i) inv[i] = (float)std::pow(D.theta, -2.0 * i / 128.0);
  d_invf = dput(inv);
  DL.resize(D.L);
  for (int i = 0; i < D.L; ++i) {
    const std::string p = "layers." + std::to_string(i) + ".";
    DLay& l = DL[i];
    l.q = dmat(p + "self_attn.q_proj", QD, H); l.k = dmat(p + "self_attn.k_proj", KVD, H);
    l.v = dmat(p + "self_attn.v_proj", KVD, H); l.o = dmat(p + "self_attn.o_proj", H, QD);
    l.gate = dmat(p + "mlp.gate_proj", D.FF, H); l.up = dmat(p + "mlp.up_proj", D.FF, H);
    l.down = dmat(p + "mlp.down_proj", H, D.FF);
    l.akp = dbf(p + "attention_conv.kernel_projection.weight", NC, H);
    l.mkp = dbf(p + "mlp_conv.kernel_projection.weight", NC, H);
    l.abase = dput(dst.f32(p + "attention_conv.base_kernel", 4 * (size_t)H));
    l.mbase = dput(dst.f32(p + "mlp_conv.base_kernel", 4 * (size_t)H));
    l.in_norm = dput(dst.f32(p + "input_layernorm.weight", H));
    l.post_norm = dput(dst.f32(p + "post_attention_layernorm.weight", H));
    l.qn = dput(dst.f32(p + "self_attn.q_norm.weight", 128));
    l.kn = dput(dst.f32(p + "self_attn.k_norm.weight", 128));
  }
  selP = dbf("candidate_selector.hidden_projection.weight", D.RANK, H);
  auto book = [&](const char* n) {
    const Tensor& t = dst.get(n);
    if (t.dtype != "BF16" || t.shape != std::vector<int64_t>{S.VOCAB, D.RANK}) die("dflash: %s: expected BF16 [%d, %d]", n, S.VOCAB, D.RANK);
    BMat b; b.buf = dst.bufs[t.file]; b.off = t.off + dst.bdelta[t.file];
    return b;
  };
  selA = book("candidate_selector.predecessor_codebook");
  selB = book("candidate_selector.successor_codebook");
  dsmall = [dev newBufferWithBytes:dsmallv.data() length:dsmallv.size() * 4 options:MTLResourceStorageModeShared];
  // buffers: the ring (layers x W slots x kv heads x 128, K and V), the block's activations (NTMAX rows), the
  // captured target features (prompt: up to W rows; a verify pass: NTMAX rows)
  const size_t bf = 2, R = NTMAX;
  dRK = mk((size_t)D.L * D.W * KVD * bf); dRV = mk((size_t)D.L * D.W * KVD * bf);
  dH = mk(R * H * 4); dXn = mk(R * H * bf); dXc = mk(R * H * bf); dDyn = mk(R * NC * bf);
  dQKV = mk(R * (QD + 2 * KVD) * bf); dQo = mk(R * QD * 4); dKb = mk(R * KVD * bf); dVb = mk(R * KVD * bf);
  dOp = mk(R * QD * DSPLIT * 4); dML = mk(R * D.QH * DSPLIT * 2 * 4); dAo = mk(R * QD * bf); dO = mk(R * H * bf);
  dAct = mk(R * D.FF * bf); dLog = mk(R * (size_t)S.VOCAB * bf); dCand = mk(R * 16 * 4); dUn = mk(R * 16 * 4);
  dU = mk(R * 4, true); dQc = mk(R * 16 * 4, true); dQp = mk(R * 16 * 4, true);
  dHp = mk(R * D.RANK * bf);
  capP = mk((size_t)D.W * ntap * H * bf);
  capV = mk(R * ntap * H * bf);
  for (int s = 0; s < ntap; ++s) tap_slot[D.taps[s]] = s;
  has_df = true;
  size_t wb = 0;
  for (size_t f = 0; f < dst.sizes.size(); ++f) wb += dst.sizes[f];
  fprintf(stderr, "[eryth] dflash drafter: %d layers, block %d, window %d, taps", D.L, D.B, D.W);
  for (int t : D.taps) fprintf(stderr, " %d", t);
  fprintf(stderr, ", %.2f GB, %.2fs\n", wb / 1e9, now_s() - t0);
}

void Glimmer::dsm(size_t off, int i) { bind(dsmall, off * 4, i); }

void Glimmer::df_inject(id<MTLBuffer> cap, int r0, int n, int pos0) {
  const int H = S.HID, KVD = D.KH * 128, F = ntap * H;
  for (int i = 0; i < n;) {
    const int c = n - i > NTMAX ? std::min(n - i, CMAX) : n - i;
    const size_t co = (size_t)(r0 + i) * F * 2;
    DP p{(uint32_t)c, (uint32_t)(pos0 + i), 0, (uint32_t)D.W, 1, 0, 0, D.mask, 0, 0, 0, 0};
    // fc -> hidden_norm -> per layer k, v -> k_norm, RoPE -> ring
    id<MTLBuffer> G = c > NTMAX ? Y : dO, GN = c > NTMAX ? X : dXn, KV = c > NTMAX ? QKVG : dQKV;
    if (c > NTMAX) mm("g_mm_x", &dfc, 1, cap, F, G, H, c, co);
    else mv("g_mv_1", "d_fc", &dfc, 1, cap, co, F, G, 0, H, 0, 0, c);
    p.src_ld = H; p.dst_ld = H;
    bind(G, 0, 0); dsm(d_hnorm, 1); bind(GN, 0, 2); bytes(&p, sizeof p, 3);
    go("d_norm_b", MTLSizeMake(c, 1, 1), MTLSizeMake(H / 8, 1, 1));
    for (int li = 0; li < D.L; ++li) {
      DLay& l = DL[li];
      const GMat kv[2] = {l.k, l.v};
      if (c > NTMAX) mm("g_mm_x", kv, 2, GN, H, KV, 2 * KVD, c);
      else mv("g_mv_1", "d_kv", kv, 2, GN, 0, H, KV, 0, 2 * KVD, 0, 0, c);
      p.src_ld = 2 * KVD;
      const size_t ro = (size_t)li * D.W * KVD * 2;
      bind(KV, 0, 0); dsm(l.qn, 1); dsm(l.kn, 2); dsm(d_invf, 3); bind(dQo, 0, 4); bind(dRK, ro, 5); bind(dRV, ro, 6);
      bytes(&p, sizeof p, 7);
      go("d_qk", MTLSizeMake(c * 2 * D.KH, 1, 1), MTLSizeMake(32, 1, 1));
    }
    i += c;
  }
  df_n = pos0 + n;
}

void Glimmer::df_draft(int nd, int rows) {
  const int H = S.HID, QD = D.QH * 128, KVD = D.KH * 128, NC = 4 * D.CG, P = df_n;
  DP p{(uint32_t)rows, (uint32_t)P, (uint32_t)P, (uint32_t)D.W, 0, (uint32_t)H, (uint32_t)H, D.mask, 0, 0, 0, 0};
  const uint32_t ncv = NC, nsel = D.RANK;
  bind(vtok, 0, 0); bmat(embed, 1); bind(dH, 0, 4); bytes(&p, sizeof p, 5);
  go("d_embed", MTLSizeMake(rows, 1, 1), MTLSizeMake(H / 8, 1, 1));
  auto conv = [&](id<MTLBuffer> x, size_t base, int side) {
    DP c = p; c.side = side;
    bind(x, 0, 0); bind(dDyn, 0, 1); dsm(base, 2); bind(dXc, 0, 3); bind(dH, 0, 4); bytes(&c, sizeof c, 5);
    go("d_conv", MTLSizeMake((rows * H + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
  };
  auto norm = [&](size_t w) {
    bind(dH, 0, 0); dsm(w, 1); bind(dXn, 0, 2); bytes(&p, sizeof p, 3);
    go("d_norm_f", MTLSizeMake(rows, 1, 1), MTLSizeMake(H / 8, 1, 1));
  };
  auto mvb = [&](const BMat& w, uint32_t n, id<MTLBuffer> x, size_t xo, int nr, id<MTLBuffer> y, int ldy) {
    DP q = p; q.rows = nr; q.src_ld = H; q.dst_ld = ldy;
    bind(w.buf, w.off, 0); bind(x, xo, 1); bind(y, 0, 2); bytes(&q, sizeof q, 3); bytes(&n, 4, 4);
    go("d_mvb", MTLSizeMake((n + 7) / 8, 1, 1), MTLSizeMake(128, 1, 1));
  };
  for (int li = 0; li < D.L; ++li) {
    DLay& l = DL[li];
    const size_t ro = (size_t)li * D.W * KVD * 2;
    norm(l.in_norm);
    mvb(l.akp, ncv, dXn, 0, rows, dDyn, NC);
    conv(dXn, l.abase, 0);
    const GMat qkv[3] = {l.q, l.k, l.v};
    mv("g_mv_1", "d_qkv", qkv, 3, dXc, 0, H, dQKV, 0, QD + 2 * KVD, 0, 0, rows);
    DP q = p; q.src_ld = QD + 2 * KVD;
    bind(dQKV, 0, 0); dsm(l.qn, 1); dsm(l.kn, 2); dsm(d_invf, 3); bind(dQo, 0, 4); bind(dKb, 0, 5); bind(dVb, 0, 6);
    bytes(&q, sizeof q, 7);
    go("d_qk", MTLSizeMake(rows * (D.QH + 2 * D.KH), 1, 1), MTLSizeMake(32, 1, 1));
    bind(dQo, 0, 0); bind(dRK, ro, 1); bind(dRV, ro, 2); bind(dKb, 0, 3); bind(dVb, 0, 4); bind(dOp, 0, 5); bind(dML, 0, 6);
    bytes(&p, sizeof p, 7);
    go("d_attn", MTLSizeMake(rows * D.KH * DSPLIT, 1, 1), MTLSizeMake(32 * (D.QH / D.KH), 1, 1));
    bind(dOp, 0, 0); bind(dML, 0, 1); bind(dAo, 0, 2); bytes(&p, sizeof p, 3);
    go("d_attn_comb", MTLSizeMake(rows * D.QH, 1, 1), MTLSizeMake(128, 1, 1));
    mv("g_mv_1", "d_o", &l.o, 1, dAo, 0, QD, dO, 0, H, 0, 0, rows);
    conv(dO, l.abase, 1);
    norm(l.post_norm);
    mvb(l.mkp, ncv, dXn, 0, rows, dDyn, NC);
    conv(dXn, l.mbase, 0);
    const GMat gu[2] = {l.gate, l.up};
    mv("g_mvgu_1", "d_gu", gu, 2, dXc, 0, H, dAct, 0, D.FF, 0, 0, rows);
    mv("g_mv_1", "d_down", &l.down, 1, dAct, 0, D.FF, dO, 0, H, 0, 0, rows);
    conv(dO, l.mbase, 1);
  }
  norm(d_fnorm);
  // the target's lm_head on draft rows 1..nd (bf16 logits; the first df_vocab ids), each row's top 16, the walk
  const uint32_t voc = std::min(df_vocab, S.VOCAB);
  GMat lh = lmhead; lh.rows = (int)voc;
  mv("g_mv_1", "head", &lh, 1, dXn, (size_t)H * 2, H, dLog, 0, S.VOCAB, 0, 0, nd);
  DP t = p; t.src_ld = S.VOCAB; t.voc = voc; t.mode = df_logit; t.omul = (float)S.OMUL; t.cap = (float)S.CAP;
  bind(dLog, 0, 0); bind(dCand, 0, 1); bind(dUn, 0, 2); bytes(&t, sizeof t, 3);
  go("d_topk", MTLSizeMake(nd, 1, 1), MTLSizeMake(1024, 1, 1));
  if (df_sel) mvb(selP, nsel, dXn, (size_t)H * 2, nd, dHp, D.RANK);
  const uint32_t ns[2] = {(uint32_t)nd, df_sel ? 1u : 0u};
  bind(selA.buf, selA.off, 0); bind(selB.buf, selB.off, 1); bind(dHp, 0, 2); bind(dCand, 0, 3); bind(dUn, 0, 4);
  bind(vtok, 0, 5); bytes(ns, sizeof ns, 6);
  if (df_sample) {  // sampled requests: slot e draws from q_e with the uniform dU[e]; candidates and q_e to dQc / dQp
    bind(dU, 0, 7); bind(dQc, 0, 8); bind(dQp, 0, 9); bytes(&df_scale, sizeof df_scale, 10);
    go("d_walk_s", MTLSizeMake(1, 1, 1), MTLSizeMake(D.RANK, 1, 1));
  } else {
    go("d_walk", MTLSizeMake(1, 1, 1), MTLSizeMake(D.RANK, 1, 1));
  }
}
