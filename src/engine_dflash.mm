// The DFlash 2 block drafter: its weights and its passes.
#include "engine.h"

QMat Engine::df_quant(const Store& s, const std::string& name, int rows_, int K_) {
  const Tensor& x = s.get(name);
  if (x.dtype != "BF16" || x.shape != std::vector<int64_t>{rows_, K_}) die("dflash: %s: expected a %dx%d BF16 tensor", name.c_str(), rows_, K_);
  const int rows = (int)x.shape[0], K = (int)x.shape[1], b = df_bits, G = K / 64, wpr = K * b / 32;
  if (K % 64 || rows % 4) die("dflash: %s shape %dx%d", name.c_str(), rows, K);
  const size_t wb = (size_t)rows * wpr * 4, sb = ((size_t)rows * G * 2 + 15) / 16 * 16;
  id<MTLBuffer> buf = [dev newBufferWithLength:wb + 2 * sb options:MTLResourceStorageModeShared];
  if (!buf) die("dflash: alloc failed for %s", name.c_str());
  uint32_t* W = (uint32_t*)buf.contents;
  uint16_t* S = (uint16_t*)((uint8_t*)buf.contents + wb);
  uint16_t* B = (uint16_t*)((uint8_t*)buf.contents + wb + sb);
  const uint8_t* src = s.ptr(x);  // any alignment
  auto bf2f = [](uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; };
  auto f2bf = [](float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return (uint16_t)(u >> 16); };
  const int qmax = (1 << b) - 1, per = 32 / b;
  auto work = [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r)
      for (int g = 0; g < G; ++g) {
        float v[64], mn = INFINITY, mx = -INFINITY;
        for (int j = 0; j < 64; ++j) { uint16_t h; memcpy(&h, src + ((size_t)r * K + g * 64 + j) * 2, 2); v[j] = bf2f(h); mn = std::min(mn, v[j]); mx = std::max(mx, v[j]); }
        uint16_t sh = f2bf(mx > mn ? (mx - mn) / qmax : 1.f), bh = f2bf(mn);
        if (!(bf2f(sh) > 0)) sh = f2bf(1.f);  // a range so small that its step rounds to 0 (or not a number)
        float sc = bf2f(sh), bi = bf2f(bh);
        S[(size_t)r * G + g] = sh; B[(size_t)r * G + g] = bh;
        for (int j = 0; j < 64; j += per) {
          uint32_t w = 0;
          for (int i = 0; i < per; ++i) {
            const float fq = (v[j + i] - bi) / sc;  // clamped before the conversion: fq may be anything in a bad file
            const int q = !(fq > 0) ? 0 : fq >= (float)qmax ? qmax : (int)lrintf(fq);
            w |= (uint32_t)q << (i * b);
          }
          W[(size_t)r * wpr + (g * 64 + j) / per] = w;
        }
      }
  };
  std::vector<std::thread> th;
  const int NTH = 8, chunk = (rows + NTH - 1) / NTH;
  for (int k = 0; k < NTH; ++k) th.emplace_back(work, k * chunk, std::min(rows, (k + 1) * chunk));
  for (auto& t : th) t.join();
  df_wbufs.push_back(buf);
  QMat m; m.buf = m.sbuf = m.bbuf = buf; m.w = 0; m.s = wb; m.b = wb + sb; m.rows = rows; m.K = K; m.bits = b;
  return m;
}

void Engine::df_config() {
  std::string cp = df_path + "/config.json";
  FILE* f = fopen(cp.c_str(), "rb");
  if (!f) die("dflash: cannot open %s", cp.c_str());
  std::string txt; char buf[65536]; size_t n;
  while ((n = fread(buf, 1, sizeof(buf), f)) > 0) { txt.append(buf, n); if (txt.size() > (4u << 20)) die("dflash: %s is too large", cp.c_str()); }
  fclose(f);
  JP jp{txt.data(), txt.data() + txt.size()};
  JV c = jp.doc();
  if (jp.bad || c.t != JV::OBJ) die("dflash: malformed %s", cp.c_str());
  const JV* dc = c.get("dflash_config");
  if (!dc || dc->t != JV::OBJ) die("dflash: %s has no dflash_config", cp.c_str());
  // a number in [lo, hi], or dflt where the key is absent
  auto real = [&](const JV* o, const char* k, double dflt, double lo, double hi) {
    const JV* v = o->get(k);
    const double x = !v || v->t == JV::NUL ? dflt : v->t == JV::NUM ? v->n : NAN;
    if (!(x >= lo && x <= hi)) die("dflash: %s: %s must be a number in [%g, %g]", cp.c_str(), k, lo, hi);
    return x;
  };
  auto whole = [&](const JV* o, const char* k, double dflt, double lo, double hi) {
    const double x = real(o, k, dflt, lo, hi);
    if (x != std::floor(x)) die("dflash: %s: %s must be an integer", cp.c_str(), k);
    return (int)x;
  };
  auto is = [&](const JV* o, const char* k, int want, double dflt) { return whole(o, k, dflt, 0, INT32_MAX) == want; };
  if (!is(&c, "hidden_size", S.HID, 0) || !is(&c, "num_attention_heads", 16, 0) || !is(&c, "num_key_value_heads", 2, 0) ||
      !is(&c, "head_dim", 128, 0) || !is(&c, "intermediate_size", 6144, 0) || !is(&c, "num_hidden_layers", 5, 0))
    die("dflash: unsupported drafter shape in %s (expected the Qwen4-35B-A3B Dflash2 drafter)", cp.c_str());
  df_B = whole(dc, "block_size", 8, 2, NTMAX); df_mask = whole(dc, "mask_token_id", 248077, 0, S.VOCAB - 1);
  // the window is the drafter's KV ring and its capture buffer, which also holds up to 64 rows waiting for entry
  df_W = whole(&c, "sliding_window", 2048, 64, 65536);
  df_eps = (float)real(&c, "rms_norm_eps", 1e-6, 0, 1); df_theta = (float)real(&c, "rope_theta", 1e7, 1, 1e12);
  if (!is(dc, "conv_kernel_size", 2, 2) || !is(dc, "conv_group_size", 16, 16)) die("dflash: conv kernel 2 / group 16 expected");
  df_sel_cfg = is(dc, "selector_rank", 256, 0) && is(dc, "selector_top_k", 16, 0);
  const JV* tl = dc->get("target_layer_ids");
  if (!tl || tl->t != JV::ARR || tl->a.size() != 5) die("dflash: 5 target_layer_ids expected");
  // where the tapped feature of target layer L is read (QW_DFTAP): 0 = the attention-side hyper-connection mix of
  // layer L+1, i.e. layer L's output as the next layer sees it (mometal, filliptm); 2 = that mix at layer L
  // (layer L's input); 1 = the mean of the 4 streams entering layer L (the MLX port)
  df_tapmode = getenv("QW_DFTAP") ? atoi(getenv("QW_DFTAP")) : 0;
  if (df_tapmode < 0 || df_tapmode > 2) die("QW_DFTAP must be 0, 1 or 2");
  df_taps.clear();
  df_slot_of.assign(S.NLAYER + 1, -1);
  for (int s = 0; s < 5; ++s) {
    long long v;
    if (!tl->a[s].is_int(0, S.NLAYER - 1, &v)) die("dflash: target_layer_ids must be integers in [0, %d]", S.NLAYER - 1);
    const int at = (int)v + (df_tapmode == 0 ? 1 : 0);
    if (at >= S.NLAYER) die("dflash: target layer %d out of range", (int)v);
    if (df_slot_of[at] >= 0) die("dflash: target layer %d appears twice", (int)v);
    df_taps.push_back((int)v);
    df_slot_of[at] = s;
  }
}

void Engine::build_df() {
  double t0 = now_s();
  df_config();
  df_bits = getenv("QW_DFBITS") ? atoi(getenv("QW_DFBITS")) : bits;
  if (df_bits != bits && df_bits != 4) die("dflash: QW_DFBITS must be 4 or the model's %d", bits);
  @autoreleasepool {  // the file's buffer and mapping go with the pool: everything kept from it is copied
  Store ds;
  ds.add_file(df_path + "/model.safetensors", dev);
  df_fc = df_quant(ds, "fc.weight", S.HID, 5 * S.HID);
  df_hnorm = put(ds.f32("hidden_norm.weight", S.HID)); df_fnorm = put(ds.f32("norm.weight", S.HID));
  std::vector<float> inv(64);
  for (int i = 0; i < 64; ++i) inv[i] = (float)std::pow((double)df_theta, -2.0 * i / 128.0);
  df_invf = put(inv);
  DL.resize(5);
  for (int i = 0; i < 5; ++i) {
    std::string p = "layers." + std::to_string(i) + ".";
    DFLayer& l = DL[i];
    l.q = df_quant(ds, p + "self_attn.q_proj.weight", S.HID, S.HID); l.k = df_quant(ds, p + "self_attn.k_proj.weight", 256, S.HID);
    l.v = df_quant(ds, p + "self_attn.v_proj.weight", 256, S.HID); l.o = df_quant(ds, p + "self_attn.o_proj.weight", S.HID, S.HID);
    l.gate = df_quant(ds, p + "mlp.gate_proj.weight", 6144, S.HID); l.up = df_quant(ds, p + "mlp.up_proj.weight", 6144, S.HID);
    l.down = df_quant(ds, p + "mlp.down_proj.weight", S.HID, 6144);
    l.akp = df_quant(ds, p + "attention_conv.kernel_projection.weight", 512, S.HID);
    l.mkp = df_quant(ds, p + "mlp_conv.kernel_projection.weight", 512, S.HID);
    l.in_norm = put(ds.f32(p + "input_layernorm.weight", S.HID)); l.post_norm = put(ds.f32(p + "post_attention_layernorm.weight", S.HID));
    l.qn = put(ds.f32(p + "self_attn.q_norm.weight", 128)); l.kn = put(ds.f32(p + "self_attn.k_norm.weight", 128));
    l.abase = put(ds.f32(p + "attention_conv.base_kernel", 4 * S.HID)); l.mbase = put(ds.f32(p + "mlp_conv.base_kernel", 4 * S.HID));
  }
  // candidate selector (dflash_config.selector_rank 256, selector_top_k 16): the drafts take a greedy walk over
  // each slot's top-16 candidates instead of the plain argmax (QW_DFSEL=1; default off)
  if (ds.has("candidate_selector.hidden_projection.weight") && df_sel_cfg) {
    df_selp = df_quant(ds, "candidate_selector.hidden_projection.weight", 256, S.HID);
    auto table = [&](const char* name) {
      const Tensor& x = ds.get(name);
      if (x.dtype != "BF16" || x.shape.size() != 2 || x.shape[0] != S.VOCAB || x.shape[1] != 256)
        die("dflash: %s shape", name);
      id<MTLBuffer> b = [dev newBufferWithBytes:ds.ptr(x) length:(size_t)S.VOCAB * 256 * 2 options:MTLResourceStorageModeShared];
      if (!b) die("dflash: alloc failed for %s", name);
      df_wbufs.push_back(b);
      return b;
    };
    df_selA = table("candidate_selector.predecessor_codebook");
    df_selB = table("candidate_selector.successor_codebook");
    df_has_sel = true;
  }
  }
  has_df = true;
  size_t wbytes = 0;
  for (auto& b : df_wbufs) wbytes += b.length;
  fprintf(stderr, "[eryth] dflash drafter %s: block %d, taps %d %d %d %d %d (mode %d), window %d, %d-bit linears %.0f MB, %.2fs\n",
          df_path.c_str(), df_B, df_taps[0], df_taps[1], df_taps[2], df_taps[3], df_taps[4], df_tapmode, df_W, df_bits,
          wbytes / 1e6, now_s() - t0);
}

void Engine::alloc_df() {
  const size_t bf = 2, R = NTMAX;
  dfRK = mk((size_t)DF_LAYERS * df_W * DF_SLOT_BYTES); dfRV = mk((size_t)DF_LAYERS * df_W * DF_SLOT_BYTES);
  dfCapP = mk((size_t)df_W * 5 * S.HID * bf);  // captured target rows: prefill chunks, and generation rows pending entry
  dfH = mk(R * S.HID * 4); dfXn = mk(R * S.HID * bf); dfXc = mk(R * S.HID * bf); dfDyn = mk(R * 512 * bf);
  dfQ = mk(R * S.HID * bf); dfK = mk(R * 256 * bf); dfV = mk(R * 256 * bf); dfQo = mk(R * S.HID * 4);
  dfKb = mk(R * 256 * bf); dfVb = mk(R * 256 * bf);
  dfOp = mk(R * 16 * 8 * 128 * 4); dfML = mk(R * 16 * 8 * 2 * 4);
  dfAo = mk(R * S.HID * bf); dfO = mk(R * S.HID * bf); dfGt = mk(R * 6144 * bf); dfUp = mk(R * 6144 * bf);
  dfAct = mk(R * 6144 * bf); dfT = mk(R * S.HID * bf);
  dfCand = mk(R * 16 * 4); dfUn = mk(R * 16 * 4); dfHp = mk(R * 256 * bf);
}

void Engine::df_capture(id<MTLBuffer> src, int pos0, int rows, size_t src_ld, int slot, bool mean) {
  int s = std::max(pos0, df_from) - pos0;
  if (s >= rows) return;
  DFP p = dfp(rows - s); p.src_ld = (uint32_t)src_ld; p.dst_ld = 5 * S.HID; p.cols = S.HID;
  bind(src, (size_t)s * src_ld * 2, 0); bind(df_dst, ((size_t)(pos0 + s - df_from) * 5 * S.HID + (size_t)slot * S.HID) * 2, 1); df_bytes(p, 2);
  go_threads(mean ? "df_hcmean" : "df_copy2d", (rows - s) * S.HID, 256);
}

void Engine::encode_df_inject(int n, int pos0, id<MTLBuffer> cap, int r0) {
  for (int i = 0; i < n;) {
    int c = std::min(NTMAX, n - i);
    nt = c;
    mm4o(cap, (size_t)(r0 + i) * 5 * S.HID * 2, {{df_fc, dfT}});
    DFP p = dfp(c);
    bind(dfT, 0, 0); setsm(df_hnorm, 1); bind(dfXn, 0, 2); df_bytes(p, 3);
    go("df_norm_b", c, 256);
    for (int li = 0; li < 5; ++li) {
      DFLayer& l = DL[li];
      mm4o(dfXn, 0, {{l.k, dfK}, {l.v, dfV}});
      DFP q = dfp(c); q.side = 1; q.pos0 = pos0 + i;
      const size_t ro = (size_t)li * df_W * 2 * 128 * 2;
      bind(dfQ, 0, 0); bind(dfK, 0, 1); bind(dfV, 0, 2); setsm(l.qn, 3); setsm(l.kn, 4); setsm(df_invf, 5);
      bind(dfQo, 0, 6); bind(dfRK, ro, 7); bind(dfRV, ro, 8); df_bytes(q, 9);
      go("df_qkv", c * 4, 32);
    }
    i += c;
  }
  df_n = pos0 + n;
}

void Engine::df_gen_pass(id<MTLCommandBuffer> cb, int p, int rows) {
  if (df_from == INT_MAX || p + rows - df_from <= DF_PEND) return;
  begin(cb); encode_df_inject(p - df_from, df_from, dfCapP, 0); end();
  df_from = p;
}

void Engine::df_gen_end(int end_pos) {
  const int from = df_from;
  df_from = INT_MAX;
  if (end_pos <= from) return;
  id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
  begin(cb); encode_df_inject(end_pos - from, from, dfCapP, 0); end();
  [cb commit];
  wait_ok(cb, "dflash context");
}

void Engine::encode_df_draft(int nd) {
  const int rows = nd + 1;
  nt = rows;
  const int P = df_n;
  DFP p = dfp(rows); p.pos0 = P; p.nctx = P;
  setq(embed, 0); bind(tok_in, 0, 3); bind(dfH, 0, 4); df_bytes(p, 5);
  go("df_embed", rows, 256);
  for (int li = 0; li < 5; ++li) {
    DFLayer& l = DL[li];
    const size_t ro = (size_t)li * df_W * 2 * 128 * 2;
    // attention half
    bind(dfH, 0, 0); setsm(l.in_norm, 1); bind(dfXn, 0, 2); df_bytes(p, 3);
    go("df_norm_f", rows, 256);
    mm4o(dfXn, 0, {{l.akp, dfDyn}});
    DFP c0 = p; c0.side = 0;
    bind(dfXn, 0, 0); bind(dfDyn, 0, 1); setsm(l.abase, 2); bind(dfXc, 0, 3); bind(dfH, 0, 4); df_bytes(c0, 5);
    go_threads("df_conv", rows * S.HID, 256);
    mm4o(dfXc, 0, {{l.q, dfQ}, {l.k, dfK}, {l.v, dfV}});
    bind(dfQ, 0, 0); bind(dfK, 0, 1); bind(dfV, 0, 2); setsm(l.qn, 3); setsm(l.kn, 4); setsm(df_invf, 5);
    bind(dfQo, 0, 6); bind(dfKb, 0, 7); bind(dfVb, 0, 8); df_bytes(c0, 9);
    go("df_qkv", rows * 20, 32);
    bind(dfQo, 0, 0); bind(dfRK, ro, 1); bind(dfRV, ro, 2); bind(dfKb, 0, 3); bind(dfVb, 0, 4);
    bind(dfOp, 0, 5); bind(dfML, 0, 6); df_bytes(p, 7);
    go("df_attn", rows * 2 * 8, 256);
    bind(dfOp, 0, 0); bind(dfML, 0, 1); bind(dfAo, 0, 2); df_bytes(p, 3);
    go("df_attn_combine", rows * 16, 128);
    mm4o(dfAo, 0, {{l.o, dfO}});
    DFP c1 = p; c1.side = 1;
    bind(dfO, 0, 0); bind(dfDyn, 0, 1); setsm(l.abase, 2); bind(dfXc, 0, 3); bind(dfH, 0, 4); df_bytes(c1, 5);
    go_threads("df_conv", rows * S.HID, 256);
    // MLP half
    bind(dfH, 0, 0); setsm(l.post_norm, 1); bind(dfXn, 0, 2); df_bytes(p, 3);
    go("df_norm_f", rows, 256);
    mm4o(dfXn, 0, {{l.mkp, dfDyn}});
    bind(dfXn, 0, 0); bind(dfDyn, 0, 1); setsm(l.mbase, 2); bind(dfXc, 0, 3); bind(dfH, 0, 4); df_bytes(c0, 5);
    go_threads("df_conv", rows * S.HID, 256);
    mm4o(dfXc, 0, {{l.gate, dfGt}, {l.up, dfUp}});
    bind(dfGt, 0, 0); bind(dfUp, 0, 1); bind(dfAct, 0, 2); df_bytes(p, 3);
    go_threads("df_swiglu", rows * 6144, 256);
    mm4o(dfAct, 0, {{l.down, dfO}});
    bind(dfO, 0, 0); bind(dfDyn, 0, 1); setsm(l.mbase, 2); bind(dfXc, 0, 3); bind(dfH, 0, 4); df_bytes(c1, 5);
    go_threads("df_conv", rows * S.HID, 256);
  }
  bind(dfH, 0, 0); setsm(df_fnorm, 1); bind(dfXn, 0, 2); df_bytes(p, 3);
  go("df_norm_f", rows, 256);
  // the target's lm_head on rows 1..nd, argmax into tok_in[1..nd]. Drafts only need to be likely, not exact, so
  // only the first df_vocab token ids are scored (QW_DFVOCAB, default 65536: BPE ids are roughly in merge order, and
  // ids below 65536 are 98.8% of the tokens the 8-bit model generated on the canonical, code and prose prompts),
  // a quarter of the head's bytes. A draft outside them is simply wrong; the verify pass decides every token.
  nt = nd;
  sp = StepP{P + 1, nd, cur, 0, NSLOT, 0, maxctx, 0, 0, NTMAX};
  uint32_t voc = (uint32_t)std::min(std::max(df_vocab, rps() * nsg), S.VOCAB);
  const int dntg = ((int)voc / rps() + nsg - 1) / nsg;
  const bool sel = df_has_sel && df_sel;
  if (sel) sp.write_logits = 1;  // the selector takes each slot's top 16
  bind(dfXn, (size_t)S.HID * 2, 0); setq(lmhead, 1); bind(part, 0, 4);
  bind(logits, 0, 5); step_bytes(6); bytes(&voc, 4, 7);
  go("lm_head" + sfx(), dntg, 32 * nsg);
  if (sel) {
    bind(logits, 0, 0); bind(dfCand, 0, 1); bind(dfUn, 0, 2); bytes(&voc, 4, 3);
    go("df_topk", nd, 1024);
    mm4o(dfXn, (size_t)S.HID * 2, {{df_selp, dfHp}});
    uint32_t ndu = nd;
    bind(df_selA, 0, 0); bind(df_selB, 0, 1); bind(dfHp, 0, 2); bind(dfCand, 0, 3); bind(dfUn, 0, 4);
    bind(tok_in, 0, 5); bytes(&ndu, 4, 6);
    go("df_walk", 1, 256);
    return;
  }
  uint32_t ntg = dntg;
  bind(part, 0, 0); bind(tok_in, 4, 1); bytes(&ntg, 4, 2);
  go("argmax_final", nd, 1024);
}
