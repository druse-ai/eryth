// Decode and verify passes (NT = 1..8 tokens), the MTP head's pass, and kernel dispatch.
#include "engine.h"

void Engine::fhead_build() {
  const double t0 = now_s();
  const int PB = bits >= 8 ? 4 : 2, SB = lmhead.bits ? lmhead.bits : bits;
  const size_t G = S.HID / 64, wps = (size_t)S.HID * SB / 32, wpd = (size_t)S.HID * PB / 32;
  if (fh_delta < 0) fh_delta = PB == 4 ? 4.0 : 12.0;
  fhW = raw((size_t)S.VOCAB * wpd * 4, true); fhS = raw((size_t)S.VOCAB * G * 2, true); fhB = raw((size_t)S.VOCAB * G * 2, true);
  fhAlog = mk((size_t)NTMAX * S.VOCAB * 4); fhStats = mk(64, true);
  float* cerr = nullptr;
  if (fhead == 2) {
    fhCerr = raw((size_t)S.VOCAB * 4, true); fhCand = mk((size_t)NTMAX * S.VOCAB * 4); fhCval = mk((size_t)NTMAX * S.VOCAB * 4);
    cerr = (float*)fhCerr.contents;
  }
  memset(fhStats.contents, 0, 64);
  if (!lmhead.buf.contents || !lmhead.sbuf.contents || !lmhead.bbuf.contents) die("--fast-head: lm_head is not CPU-visible");
  if (lmhead.bits && lmhead.bits != bits) die("--fast-head: lm_head is %d-bit, the model %d-bit", lmhead.bits, bits);
  const uint32_t* sw = (const uint32_t*)((const uint8_t*)lmhead.buf.contents + lmhead.w);
  const uint16_t* ss = (const uint16_t*)((const uint8_t*)lmhead.sbuf.contents + lmhead.s);
  const uint16_t* sb = (const uint16_t*)((const uint8_t*)lmhead.bbuf.contents + lmhead.b);
  uint32_t* dw = (uint32_t*)fhW.contents; uint16_t* ds = (uint16_t*)fhS.contents; uint16_t* db = (uint16_t*)fhB.contents;
  auto bf2f = [](uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; };
  auto f2bf = [](float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return (uint16_t)(u >> 16); };
  const uint32_t smask = (1u << SB) - 1, qmax = (1u << PB) - 1;
  const int NTH = 16;
  std::vector<std::thread> th;
  for (int k = 0; k < NTH; ++k)
    th.emplace_back([&, k]() {
      for (size_t r = k; r < (size_t)S.VOCAB; r += NTH) {
        memset(dw + r * wpd, 0, wpd * 4);
        double e2 = 0, a2 = 0, q2 = 0;
        for (size_t g = 0; g < G; ++g) {
          float v[64], mn = INFINITY, mx = -INFINITY;
          const float sc = bf2f(ss[r * G + g]), bi = bf2f(sb[r * G + g]);
          for (int d = 0; d < 64; ++d) {
            const size_t i = g * 64 + d;
            const uint32_t q = (sw[r * wps + i * SB / 32] >> ((i % (32 / SB)) * SB)) & smask;
            v[d] = fmaf(sc, (float)q, bi);
            mn = std::min(mn, v[d]); mx = std::max(mx, v[d]);
          }
          uint16_t s16 = f2bf(mx > mn ? (mx - mn) / qmax : 1e-6f);
          const uint16_t b16 = f2bf(mn);
          if (!(bf2f(s16) > 0)) s16 = f2bf(1e-6f);  // a step that rounds to 0
          ds[r * G + g] = s16; db[r * G + g] = b16;
          const float s2 = bf2f(s16), b2 = bf2f(b16);
          for (int d = 0; d < 64; ++d) {
            const size_t i = g * 64 + d;
            const long q = std::lround((v[d] - b2) / s2);
            const uint32_t qc = (uint32_t)std::min<long>(std::max<long>(q, 0), qmax);
            dw[r * wpd + i * PB / 32] |= qc << ((i % (32 / PB)) * PB);
            if (cerr) {  // head_cert bound terms, float64: the exact affine value and the copy's
              const uint32_t q0 = (sw[r * wps + i * SB / 32] >> ((i % (32 / SB)) * SB)) & smask;
              const double we = (double)sc * q0 + bi, wq = (double)s2 * qc + b2;
              e2 += (we - wq) * (we - wq);
              const double ae = std::fabs((double)sc * q0) + std::fabs((double)bi), aq = std::fabs((double)s2 * qc) + std::fabs((double)b2);
              a2 += ae * ae; q2 += aq * aq;
            }
          }
        }
        if (cerr) cerr[r] = std::nextafter((float)((std::sqrt(e2) + 3e-4 * (std::sqrt(a2) + std::sqrt(q2))) * (1 + 1e-6)), INFINITY);
      }
    });
  for (auto& t : th) t.join();
  fh_build_s = now_s() - t0;
  fprintf(stderr, "[eryth] fast head: %d-bit copy of lm_head (%.0f MB) built in %.2fs, delta %.2f\n", PB,
          (double)S.VOCAB * (wpd * 4 + G * 4) / 1e6, fh_build_s, fh_delta);
}

void Engine::go_rows(const std::string& k, int tgs, int threads, bool tiled) {
  if (rsplit > 0 && nt > rsplit && nt % rsplit == 0 && !(tiled && (dx & 0x1000000)))
    dispatch(k + "_" + std::to_string(rsplit), MTLSizeMake(tgs, nt / rsplit, 1), MTLSizeMake(threads, 1, 1), false);
  else
    go(k + sfx(), tgs, threads);
}

void Engine::open_enc() {
  if (!profile) return;
  MTLComputePassDescriptor* d = [MTLComputePassDescriptor computePassDescriptor];
  int i = (int)pnames.size();
  if (2 * i + 1 >= PROF_SAMPLES) die("profile: more than %d dispatches in one pass", PROF_SAMPLES / 2);
  d.sampleBufferAttachments[0].sampleBuffer = csb;
  d.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2 * i;
  d.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2 * i + 1;
  enc = [pcb computeCommandEncoderWithDescriptor:d];
  [enc useResources:st.bufs.data() count:st.bufs.size() usage:MTLResourceUsageRead];
}

void Engine::apply() {
  for (auto& x : pend) {
    if (x.nbytes < 0) [enc setBuffer:x.b offset:x.off atIndex:x.idx];
    else [enc setBytes:arena.data() + x.off length:x.nbytes atIndex:x.idx];
  }
  pend.clear();
  arena.clear();
}

void Engine::dispatch(const std::string& k, MTLSize grid, MTLSize tgsz, bool threads, id<MTLBuffer> ind,
                      size_t ind_off) {
  for (auto& x : skips) if (k.compare(0, x.size(), x) == 0) { pend.clear(); arena.clear(); return; }
  ++ndisp;
  if (profile) {
    if (pstage) pstage_cut(k);
    else open_enc();
  }
  id<MTLComputePipelineState> ps = pso(nullk ? std::string("null_k") : k);
  if (tgsz.width * tgsz.height * tgsz.depth > ps.maxTotalThreadsPerThreadgroup)
    die("%s: %zu threads per threadgroup, the pipeline allows %zu", k.c_str(), (size_t)(tgsz.width * tgsz.height * tgsz.depth),
        (size_t)ps.maxTotalThreadsPerThreadgroup);
  [enc setComputePipelineState:ps];
  apply();
  if (ind) [enc dispatchThreadgroupsWithIndirectBuffer:ind indirectBufferOffset:ind_off threadsPerThreadgroup:tgsz];
  else if (threads) [enc dispatchThreads:grid threadsPerThreadgroup:tgsz];
  else [enc dispatchThreadgroups:grid threadsPerThreadgroup:tgsz];
  after_dispatch();  // concurrent prefill encoder: the barrier (prefill_sg.inc)
  if (profile && !pstage) { [enc endEncoding]; pnames.push_back(pname_override.empty() ? k : pname_override); pname_override.clear(); }
}

std::string Engine::stage_of(const std::string& k) {
  auto has = [&](const char* p) { return k.compare(0, strlen(p), p) == 0; };
  if (has("hc_")) return "hc mix";
  if (has("router") || has("moe_")) return "moe";
  if (has("delta_") || has("gnorm")) return "gdn";
  if (has("out_inject")) return "out_inject";
  if (has("attn_") || has("idx_") || has("mm4")) return "attn";
  if (has("lm_head") || has("argmax")) return "head";
  return "other";
}

void Engine::pstage_flush() {
  if (!pst_open) return;
  [enc endEncoding]; [pcb commit]; wait_ok(pcb, "profile");
  pst_us[pst_cur] += (pcb.GPUEndTime - pcb.GPUStartTime) * 1e6;
  pst_open = false;
}

void Engine::pstage_cut(const std::string& k) {
  std::string sn = stage_of(k);
  if (pst_open && sn == pst_cur) return;
  pstage_flush();
  pcb = [queue commandBuffer];
  enc = [pcb computeCommandEncoder];
  [enc useResources:st.bufs.data() count:st.bufs.size() usage:MTLResourceUsageRead];
  pst_open = true; pst_cur = sn;
}

void Engine::hc(const QMat& down, const QMat& inj, const QMat& up, size_t norm, id<MTLBuffer> out, int h0) {
  uint32_t nrows = S.LR + inj.rows;
  const size_t hoff = (size_t)h0 * S.HCD * 2;
  bind(H, hoff, 0); setsm(norm, 1); setq(down, 2);
  if (inj.rows) setq(inj, 5); else setq(down, 5);
  bind(proj, 0, 8); bind(rinv, 0, 9);
  bytes(&nrows, 4, 10); bind(ssq, 0, 11); uint32_t np = nossq ? 0 : ssq_np; bytes(&np, 4, 12); bind(hcx, 0, 13);
  go_rows("hc_pre", (dx & 0x1000000) ? (nrows + 7) / 8 : (nrows + 3) / 4, 128 * hsplit, true);  // TILE: 8 rows per TG
  bind((dx & 0x100000) ? hcx : proj, 0, 0); bind(H, hoff, 1); bind(rinv, 0, 2);
  setsm(norm, 3); setq(up, 4); bind(out, 0, 7);
  go_rows("hc_post", S.HID / 2 / 4, 128, (dx & 0x100000) != 0);  // TILE mode: 8 outputs per TG, the same grid
}

int Engine::mm4_rps() const {  // rows per simdgroup of mm4: the tile spreads 8 rows over MVTK simdgroups
  if (!(dx & 0x800000)) return 4;
  const int k = std::min(getenv("QW_MVTK") ? atoi(getenv("QW_MVTK")) : 4, nsg);
  return std::max(1, 8 / k);
}

void Engine::mm4_check(const MM4P& p) const {
  for (int i = 0; i < 4; ++i)
    if (p.rows[i] % rps()) die("mm4: %u rows, not a multiple of %d (DX 0x800000)", p.rows[i], rps());
}

void Engine::mm4(id<MTLBuffer> x, std::vector<std::pair<QMat, id<MTLBuffer>>> mats) {
  MM4P p{}; p.K = mats[0].first.K;
  int total = 0;
  for (size_t i = 0; i < 4; ++i) {
    const auto& m = mats[std::min(i, mats.size() - 1)];
    p.rows[i] = i < mats.size() ? m.first.rows : 0;
    total += p.rows[i];
    setq(m.first, 2 + 4 * i); bind(m.second, 0, 5 + 4 * i);
  }
  bind(x, 0, 0); bytes(&p, sizeof(p), 1);
  mm4_check(p);
  go("mm4" + sfx(), (total / mm4_rps() + nsg - 1) / nsg, 32 * nsg);
}

void Engine::out_inject(int xm, id<MTLBuffer> x, size_t normw, const QMat& w) {
  bind(x, 0, 0); bind(zb, 0, 1); setsm(xm ? normw : 0, 2);
  setq(w, 3); bind(H, 0, 6); bind((dx & 0x100000) ? hcx : proj, 0, 7); bind(ssq, 0, 8);
  const bool tl = (dx & 0x1000000) && xm == 0;  // TILE mode: 8 rows (and sum-of-squares partial) per threadgroup
  if (xm == 0) go_rows("out_inject_0", tl ? S.HID / 8 : S.HID / 4, 32 * 4, true);
  else go("out_inject_" + std::to_string(xm) + sfx(), S.HID / 4, 32 * 4);
  ssq_np = tl ? S.HID / 8 : S.HID / 4;
}

void Engine::block(Layer& l, int li) {
  if (li == probe_layer) snap(0);
  if (li == S.PLE_LAYER) {
    bind(hist, 0, 0); bind(pleTabs, 0, 1); bind(emb, 0, 2);
    step_bytes(3); bytes(&pleP, sizeof(pleP), 4);
    go("ple_embed" + sfx(), nt * S.PLE_HEADS, 32);
    mm4(emb, {{ple_key, pk}, {ple_val, pv}});
    bind(pk, 0, 0); bind(pv, 0, 1); bind(H, 0, 2);
    setsm(ple_mk, 3); setsm(ple_mq, 4); setsm(ple_mc, 5); setsm(ple_cw, 6);
    bind(pconv, 0, 7); bind(ppend, 0, 8); step_bytes(9); bind(ssq, 0, 10);
    go("ple_mix" + sfx(), 1, 1024);
    ssq_np = 1;
  }
  if (has_df && li >= 0 && df_from != INT_MAX && df_slot_of[li] >= 0 && df_tapmode == 1)
    df_capture(H, sp.pos0, nt, S.HCD, df_slot_of[li], true);
  hc(l.hcA_down, l.hcA_inj, l.hcA_up, l.hcA_norm, mixed);
  if (has_df && li >= 0 && df_from != INT_MAX && df_slot_of[li] >= 0 && df_tapmode != 1)
    df_capture(mixed, sp.pos0, nt, S.HID, df_slot_of[li], false);
  if (l.linear) {
    size_t bf = 2;
    bind(mixed, 0, 0);
    setq(l.qkv, 1); setq(l.z, 4); setq(l.b, 7); setq(l.a, 10); setsm(l.d_convw, 13);
    bind(dconv, (size_t)l.lin_idx * (S.CONVK - 1) * S.CONVD * bf, 14);
    bind(conv_out, 0, 15);
    bind(dpend, (size_t)l.lin_idx * NTMAX * S.CONVD * bf, 16);
    bind(zb, 0, 17); bind(ba, 0, 18); step_bytes(19);
    if ((dx & 0x1000000) && nax && tlnx) go("delta_in_nx" + sfx(), (S.CONVD + S.VALD + 2 * S.NVH) / 64, 128);  // tensor ops, 64 rows/TG
    else {
      const int rs = (dx & 0x1000000) ? 8 * tlb : 4;  // TILE mode: 8 tlb rows per simdgroup
      const int rows = S.CONVD + S.VALD + 2 * S.NVH;  // qkv, z, b and a
      go("delta_in" + sfx(), rows / rs / nsg + (rows / rs % nsg ? 1 : 0), 32 * nsg);
    }
    bind(conv_out, 0, 0); bind(ba, 0, 1); setsm(l.d_A, 2); setsm(l.d_dt, 3);
    size_t SL = state_bytes();
    bind(dstate, (size_t)l.lin_idx * NSLOT * SL, 4);
    bind(yb, 0, 5); step_bytes(6);
    if (dx & 4096) {  // gated norm done by the last threadgroup of each head
      bind(zb, 0, 7); setsm(l.d_normw, 8); bind(gx, 0, 9); bind(fcnt, 0, 10);
      go("delta_stepg" + sfx(), S.NVH * 4, 256);
    } else {
      go("delta_step" + sfx(), S.NVH * 4, 256);
      bind(yb, 0, 0); bind(zb, 0, 1); setsm(l.d_normw, 2); bind(gx, 0, 3);
      go("gnorm" + sfx(), (nt * S.NVH + 7) / 8, 256);
    }
    out_inject(0, gx, 0, l.out);
  } else {
    int ai = l.att_idx;
    mm4(mixed, {{l.q, qraw}, {l.k, kraw}, {l.v, vraw}, {l.idx, iraw}});
    bind(qraw, 0, 0); bind(kraw, 0, 1); bind(vraw, 0, 2);
    bind(iraw, 0, 3); setsm(l.qn, 4); setsm(l.kn, 5); setsm(l.iqn, 6); setsm(l.ikn, 7);
    bind(invf, 0, 8); bind(Qb, 0, 9);
    bind(Kc[ai], 0, 10); bind(Vc[ai], 0, 11); bind(IQ, 0, 12);
    bind(IK[ai], 0, 13); bind(BK[ai], 0, 14); step_bytes(15);
    go(rope_kernel("attn_prep" + sfx(), 16), nt * (S.NQH + S.NKV + S.IH) + 1, 32);
    int nb_last = (sp.pos0 + nt) / S.CR;
    if (nb_last > S.BTOPK) {
      uint32_t tpt = (nb_last + 255) / 256;
      bind(IQ, 0, 0); bind(BK[ai], 0, 1); bind(scores, 0, 2);
      step_bytes(3); bytes(&tpt, 4, 4);
      go("idx_score" + sfx(), nt * tpt, 256);
      bind(scores, 0, 0); bind(sel, 0, 1); step_bytes(2);
      go("idx_topk" + sfx(), nt, 1024);
    }
    bind(Qb, 0, 0); bind(Kc[ai], 0, 1); bind(Vc[ai], 0, 2);
    bind(sel, 0, 3); bind(Ob, 0, 4); bind(ML, 0, 5); step_bytes(6);
    go("attn_decode" + sfx(), nt * S.NKV * NSPLIT, 256);
    bind(Ob, 0, 0); bind(ML, 0, 1); bind(qraw, 0, 2);
    bind(attn_x, 0, 3);
    go("attn_combine" + sfx(), nt * S.NQH, 256);
    out_inject(0, attn_x, 0, l.o);
  }
  if (li == probe_layer) snap(1);
  if (li >= 0) dump_h(H, (size_t)(nt - 1) * S.HCD * 2, 2 * li);
  hc(l.hcM_down, l.hcM_inj, l.hcM_up, l.hcM_norm, mixed);
  // router (each layer keeps its own routing record, so the host can read u(NT) after a pass)
  const size_t ro = (size_t)(li >= 0 ? li : S.NLAYER) * ROUTE_STRIDE;
  bind(mixed, 0, 0);
  if (l.router_dense) { bind(l.rd_buf, l.rd_off, 1); setq(l.sgate, 2); }
  else { bind(small, 0, 1); setq(l.router_q, 2); }
  setq(l.sgate, 5); bind(logits_r, 0, 8); bind(route, ro, 9); bind(rdone, 0, 10);
  // dx & 256: the shared expert's gate/up runs as FFN/4/nsg extra threadgroups of the router dispatch
  setq(l.sg_, 11); setq(l.su, 14); bind(hout, 0, 17);
  go(std::string("router_") + (l.router_dense ? "1" : "0") + (l.gate_alt ? "g" : "") + sfx(),
     (S.NE / 4 + 1 + nsg - 1) / nsg + ((dx & 256) ? S.FFN / ((dx & 0x1000000) ? 8 : 4) / nsg : 0), 32 * nsg);
  // gate/up (routing was computed by the router's last threadgroup)
  bind(mixed, 0, 0); bind(route, ro, 1);
  setq(l.eg, 2); setq(l.eu, 5); setq(l.sg_, 8); setq(l.su, 11);
  bind(hout, 0, 14);
  int rbk = S.FFN / (gusg * ((dx & 0x2000000) ? 8 : gur));  // TILE MoE (DX & 0x2000000): 8 gate/up rows per simdgroup
  go("moe_gate_up" + sfx(), (S.TOPK * nt + ((dx & 256) ? 0 : 1)) * rbk, 32 * gusg);
  bind(hout, 0, 0); bind(route, ro, 1); setq(l.ed, 2); setq(l.sd, 5);
  bind(H, 0, 8); bind((dx & 0x100000) ? hcx : proj, 0, 9); bind(ssq, 0, 10);
  go("moe_down" + sfx(), (dx & 0x2000000) ? S.HID / 8 : S.HID / 4, 32 * mdsg);  // TILE MoE: 8 rows per threadgroup
  ssq_np = (dx & 0x2000000) ? S.HID / 8 : S.HID / 4;
  if (li == probe_layer) snap(2);
  if (li >= 0) dump_h(H, (size_t)(nt - 1) * S.HCD * 2, 2 * li + 1);
}

void Engine::encode_pass(id<MTLCommandBuffer> cb, int nt_, int pos0, int smode, bool chain, int chain_slot,
                         int out_slot, bool want_head, bool write_logits) {
  double t0 = now_s();
  encode_pass_(cb, nt_, pos0, smode, chain, chain_slot, out_slot, want_head, write_logits);
  enc_s += now_s() - t0;
}

void Engine::encode_pass_(id<MTLCommandBuffer> cb, int nt_, int pos0, int smode, bool chain, int chain_slot,
                          int out_slot, bool want_head, bool write_logits) {
  nt = nt_;
  sp = StepP{pos0, nt, cur, smode, NSLOT, chain ? 1 : 0, maxctx, write_logits ? 1 : 0, pending_commit, NTMAX};
  pcb = cb;
  if (!profile) {
    enc = [cb computeCommandEncoder];
    [enc useResources:st.bufs.data() count:st.bufs.size() usage:MTLResourceUsageRead];
  }
  if (pending_commit > 0) {
    uint32_t nl = nlin;
    bind(dconv, 0, 0); bind(dpend, 0, 1);
    bind(pconv, 0, 2); bind(ppend, 0, 3); step_bytes(4);
    bytes(&nl, 4, 5);
    go_threads("commit", (nlin + 1) * S.CONVD, 256);
  }
  setq(embed, 0); bind(tok_in, tok_off, 3); bind(amax, chain_slot * 32, 4);
  bind(hist, 0, 5); bind(H, 0, 6); step_bytes(7); bind(ssq, 0, 8);
  go_threads("embed" + sfx(), nt * S.HID, 256);
  ssq_np = S.HID / 256;
  for (int li = 0; li < S.NLAYER; ++li) {
    layer(li);
    if (dump_layers && !profile) {
      [enc endEncoding];
      id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
      [bl copyFromBuffer:H sourceOffset:(size_t)(nt - 1) * S.HCD * 2 toBuffer:dumpbuf destinationOffset:(size_t)li * S.HCD * 2 size:S.HCD * 2];
      [bl endEncoding];
      enc = [cb computeCommandEncoder];
      [enc useResources:st.bufs.data() count:st.bufs.size() usage:MTLResourceUsageRead];
    }
  }
  if (want_head) {
    QMat jd; jd.rows = 0;
    hc(mix_down, jd, mix_up, mix_norm, fx);
    uint32_t voc = S.VOCAB;
    if (fhead && fhW) {  // approximate pre-head, then exact logits for the candidates (lossy, --fast-head)
      StepP s2 = sp; s2.write_logits = 1;
      bind(fx, 0, 0); bind(fhW, 0, 1); bind(fhS, 0, 2); bind(fhB, 0, 3); bind(part, 0, 4);
      bind(fhAlog, 0, 5); bytes(&s2, sizeof(s2), 6); bytes(&voc, 4, 7);
      go("lm_headq" + sfx(), lm_ntg, 32 * nsg);
      if (fhead == 2) {  // certified candidates (exact; ERYTH_TILE builds)
        bind(fx, 0, 0); setq(lmhead, 1); bind(fhAlog, 0, 4); bind(logits, 0, 5); step_bytes(6);
        bind(amax, out_slot * 32, 7); bind(fhStats, 0, 8); bytes(&voc, 4, 9); bind(fhCerr, 0, 10);
        bind(fhCand, 0, 11); bind(fhCval, 0, 12);
        go("head_cert", nt, 1024);
      } else {  // candidates within fh_delta of the approximate maximum
        uint32_t ntg = lm_ntg; float dl = (float)fh_delta;
        bind(fx, 0, 0); setq(lmhead, 1); bind(part, 0, 4); bind(fhAlog, 0, 5); bind(logits, 0, 6); step_bytes(7);
        bytes(&ntg, 4, 8); bytes(&dl, 4, 9); bind(amax, out_slot * 32, 10); bind(fhStats, 0, 11); bytes(&voc, 4, 12);
        go("head_rescore", nt, 1024);
      }
    } else {
    bind(fx, 0, 0); setq(lmhead, 1); bind(part, 0, 4);
    bind(logits, 0, 5); step_bytes(6); bytes(&voc, 4, 7);
    go("lm_head" + sfx(), lm_ntg, 32 * nsg);
    uint32_t ntg = lm_ntg;
    bind(part, 0, 0); bind(amax, out_slot * 32, 1); bytes(&ntg, 4, 2);
    go("argmax_final", nt, 1024);
    }
  }
  if (!profile) [enc endEncoding];
  // host-side bookkeeping for the next pass (caller fixes cur/pending for verify passes)
  pending_commit = nt;
  if (smode == 1) cur = (cur + 1) % NSLOT;
}

void Engine::begin(id<MTLCommandBuffer> cb) {
  pcb = cb;
  enc = [cb computeCommandEncoder];
  [enc useResources:st.bufs.data() count:st.bufs.size() usage:MTLResourceUsageRead];
}

void Engine::copy_buf(id<MTLBuffer> src, size_t so, id<MTLBuffer> dst, size_t dof, size_t nbytes) {
  bind(src, so, 0); bind(dst, dof, 1);
  go_threads("copy_u4", (int)(nbytes / 16), 256);
}

void Engine::encode_mtp(int nr, int pos0, id<MTLBuffer> hs, size_t hs_off, id<MTLBuffer> tk, size_t tk_off, bool head,
                        id<MTLBuffer> out, size_t out_off, bool write_logits, int lrow) {
  for (int r0 = 0; r0 < nr;) {  // passes of 8, 4 or 1-3 rows (the NT instantiations)
    int c = nr - r0 >= 8 ? 8 : nr - r0 >= 4 ? 4 : nr - r0;
    nt = c;
    sp = StepP{pos0 + r0, c, cur, 0, NSLOT, 0, maxctx, write_logits ? 1 : 0, 0, NTMAX};
    setq(embed, 0); bind(tk, tk_off + (size_t)r0 * 4, 3); bind(hs, hs_off + (size_t)r0 * S.HCD * 2, 4);
    setsm(mtp_me, 5); setsm(mtp_mh, 6); bind(mtpE, 0, 7); bind(mtpHn, 0, 8);
    go("mtp_in", c, 1024);
    bind(mtpE, 0, 0); bind(mtpHn, 0, 1); setq(mtp_fce, 2); setq(mtp_fch, 5); bind(H, 0, 8);
    go("mtp_fuse" + sfx(), S.HID / 4 / nsg, 32 * nsg);
    ssq_np = 0;  // the fused state has no published sum-of-squares partials: hc_pre reads H
    block(mtpL, -1);
    r0 += c;
  }
  if (!head) return;
  const int last = nt - 1;
  nt = 1;
  sp.nt = 1;
  ssq_np = 0;
  QMat jd; jd.rows = 0;
  hc(mtp_mixd, jd, mtp_mixu, mtp_mixn, fx, last);
  uint32_t voc = S.VOCAB;
  bind(fx, 0, 0); setq(lmhead, 1); bind(part, 0, 4);
  bind(mtp_logits, (size_t)lrow * S.VOCAB * 4, 5); step_bytes(6); bytes(&voc, 4, 7);
  go("lm_head_1", lm_ntg, 32 * nsg);
  uint32_t ntg = lm_ntg;
  bind(part, 0, 0); bind(out, out_off, 1); bytes(&ntg, 4, 2);
  go("argmax_final", 1, 1024);
}

void Engine::mtp_flush_pending(int tok, int pos) {
  if (!has_mtp || mtp_pend == 0) return;
  ((int*)mtp_tok.contents)[0] = tok;
  id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
  begin(cb);
  encode_mtp(1, pos, hkeep, 0, mtp_tok, 0);
  end();
  [cb commit];
  wait_ok(cb, "mtp");
  mtp_pend = 0;
}

int Engine::mtp_settle(int pend, const std::vector<int>& toks, int pos_end) {
  if (pend <= 1) return pend;
  if (pend > NTMAX || (int)toks.size() < pend - 1) die("mtp: %d pending rows, %zu tokens", pend, toks.size());
  for (int r = 0; r < pend - 1; ++r) ((int*)mtp_tok.contents)[r] = toks[r];
  id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
  begin(cb);
  encode_mtp(pend - 1, pos_end - pend, hkeep, 0, mtp_tok, 0);
  copy_buf(hkeep, (size_t)(pend - 1) * S.HCD * 2, hkeep, 0, S.HCD * 2);
  end();
  [cb commit];
  wait_ok(cb, "mtp");
  return 1;
}

void Engine::mm4o(id<MTLBuffer> x, size_t xoff, std::vector<std::pair<QMat, id<MTLBuffer>>> mats) {
  MM4P p{}; p.K = mats[0].first.K;
  int total = 0;
  for (size_t i = 0; i < 4; ++i) {
    const auto& m = mats[std::min(i, mats.size() - 1)];
    p.rows[i] = i < mats.size() ? m.first.rows : 0;
    total += p.rows[i];
    setq(m.first, 2 + 4 * i); bind(m.second, 0, 5 + 4 * i);
  }
  bind(x, xoff, 0); bytes(&p, sizeof(p), 1);
  mm4_check(p);
  const int mb = mats[0].first.bits;  // a 4-bit drafter next to a wider model has its own 4-bit matvecs
  go((mb != bits ? "mm4b" + std::to_string(mb) : std::string("mm4")) + sfx(), (total / mm4_rps() + nsg - 1) / nsg, 32 * nsg);
}

void Engine::profile_pass(int nt_, int pos0) {
  int cur0 = cur, pc0 = pending_commit;
  pending_commit = 0;
  profile_run([&](id<MTLCommandBuffer> cb) { encode_pass(cb, nt_, pos0, 0, false, 0, 1, true, false); }, "pass", nt_, pos0);
  cur = cur0; pending_commit = pc0;
}
