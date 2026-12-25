// Batched prefill (chunks of up to CMAX tokens) and the fast verify pass.
#include "engine.h"

void Engine::ensure_pbuf() {
  if (pb_ready) return;
  const size_t C = CMAX, bf = 2;
  pTok = mk((C + 1) * 4, true); pH = mk(C * S.HCD * bf); pSsq = mk(C * S.NHC * SSQS * 4); pRinv = mk(C * S.NHC * 4);
  pProj = mk(C * S.PROJW * 4); pUp = mk(C * S.HCD * bf); pMixed = mk(C * S.HID * bf); pQkv = mk(C * S.CONVD * bf);
  pConv = mk(C * S.CONVD * bf); pZ = mk(C * S.VALD * bf); pBa = mk(C * 2 * S.NVH * bf); pY = mk(C * S.VALD * bf); pGx = mk(C * S.VALD * bf);
  pBr = mk(C * S.HID * bf); pK = mk(C * S.NKV * S.HD * bf); pV = mk(C * S.NKV * S.HD * bf); pIr = mk(C * (S.IH + 1) * S.IHD * bf);
  pQ = mk(C * S.NQH * S.HD * bf); pIQ = mk(C * S.IH * S.IHD * bf); pAx = mk(C * S.NQH * S.HD * bf);
  pO = mk((size_t)ATT_SUB * S.NQH * NSPLIT * S.HD * 4); pML = mk((size_t)ATT_SUB * S.NQH * NSPLIT * 2 * 4);
  pSel = mk((size_t)ATT_SUB * S.BTOPK * 4); pScores = mk((size_t)ATT_SUB * (maxctx / S.CR) * 4);
  pEmb = mk(C * S.HID * bf); pPk = mk(C * S.HCD * bf); pPv = mk(C * S.HID * bf); pPend = mk(C * S.HCD * bf); pSg = mk(C * S.NHC * 4);
  pLog = mk(C * (S.NE + 1) * 4); pRe = mk(C * S.TOPK * 4); pRsc = mk(C * S.TOPK * 4); pRsh = mk(C * 4);
  pList = mk(C * S.TOPK * 4); pTiles = mk((C * S.TOPK / BMG + S.NE + 1) * 16); pArgs = mk(64);
  pHout = mk(C * (S.TOPK + 1) * S.FFN * bf); pYd = mk(C * (S.TOPK + 1) * S.HID * bf); pPart = mk(PART_BYTES);
  pQKn = mk(C * 2 * S.KEYD * bf); pGB = mk(C * S.NVH * 8);  // prefill_sg.inc delta_p
  pb_ready = true;
}

void Engine::qmm(const char* k, int bm, id<MTLBuffer> X, size_t xo, const QMat& w, const QMat* w2, id<MTLBuffer> Y,
                 size_t yo, const QPh& q, size_t mult, long args_off) {
  if (!strcmp(k, "qmm_x") && getenv("QW_BM32")) { k = "qmm_x32"; bm = 32; }
  // split K when the output has too few tiles to fill the GPU (EM 0/1, non-grouped)
  QPh q2 = q;
  bool em2 = !strcmp(k, "qmm_gu") || !strncmp(k, "qmm_gug", 7);
  bool em01 = !em2 && strcmp(k, "qmm_pair") && args_off < 0;

  if (em01 && !getenv("QW_NOSPLITK")) {
    // depends on N and K only, so a row's arithmetic is the same whatever the chunk size (prefill A+B in one
    // call gives the same bits as A then B)
    int ntile = ((ks_n ? ks_n : q.N) + 63) / 64, ks = 1;  // ks_n: hc_proj_p's split keeps the combined split
    const int kstep = nax ? nbk : 32;  // each K slice a whole number of K steps
    // fast verify (pverify, 1..8 rows): one row tile, so split K much further to fill the GPU (fvk_tg threadgroups,
    // K slices down to fvk_min); the partials then hold only C rows
    const int tg_goal = pverify ? fvk_tg : 16, kmin = pverify ? fvk_min : 256;
    const size_t prow = pverify ? (size_t)q.M : (size_t)CMAX;
    while (ntile * ks < tg_goal && q.K / (ks * 2) >= (uint32_t)kmin && (q.K / (ks * 2)) % kstep == 0 &&
           (size_t)ks * 2 * prow * (ks_n ? ks_n : q.N) * 4 <= PART_BYTES) ks *= 2;
    if (ks > 1 && (size_t)ks * prow * q.N * 4 > PART_BYTES) die("split-K partials exceed %zu bytes", PART_BYTES);
    q2.ks = ks;
  }
  bind(X, xo, 0); setq(w, 1); ks_n = 0;
  if (w2) setq(*w2, 4); else setq(w, 4);
  if (q2.ks > 1) bind(pPart, 0, 7); else bind(Y, yo, 7);
  bytes(&q2, sizeof(q2), 8); bind(pRinv, 0, 9); setsm(mult, 10); bind(pList, 0, 11); bind(pTiles, 0, 12);
  bind(pArgs, 0, 13);
  // grouped: worst-case tile count (every expert one partial tile plus full tiles); idle tiles exit at once
  int ty = args_off >= 0 ? nt * S.TOPK / bm + S.NE : (q.M + bm - 1) / bm;
  int cols = em2 ? 32 : 64, thr = 128;  // output columns and threads per threadgroup
  std::string name = qmm_kernel(k, cols, thr);  // tensor-op, qmm2 (prefill_sg.inc) or qmm kernel
  // profile names: kernel + output width, so the per-family table separates the projections
  if (profile) pname_override = name + "." + std::to_string(q.N) + "x" + std::to_string(q.K) + "_";
  dispatch(name, MTLSizeMake((q.N + cols - 1) / cols, ty, q2.ks), MTLSizeMake(thr, 1, 1), false);
  if (q2.ks > 1) {
    uint32_t em = !strncmp(k, "qmm_hc", 6) || !strcmp(k, "qmm_f") || !strcmp(k, "qmm_fd") || !strcmp(k, "qmm_fg") ? 1 : 0;
    bind(pPart, 0, 0); bind(Y, yo, 1); bytes(&q2, sizeof(q2), 2); bytes(&em, 4, 3);
    go_threads("ksum_p", q.M * q.N, 256);
  }
}

void Engine::hc_p(int C, uint32_t npart, const QMat& down, const QMat& inj, const QMat& up, size_t norm,
                  id<MTLBuffer> out) {
  bind(pH, 0, 0); bind(pSsq, 0, 1); bind(pRinv, 0, 2); bytes(&npart, 4, 3);
  go("hc_rinv_p", C, 128);
  size_t rowb = (size_t)S.HCD * bits / 8;
  if (inj.rows && inj.buf == down.buf && inj.sbuf == down.sbuf && inj.bbuf == down.bbuf && inj.w == down.w + S.LR * rowb && inj.s == down.s + S.LR * (S.HCD / 64) * 2 &&
      inj.b == down.b + S.LR * (S.HCD / 64) * 2) {
    hc_proj_p(C, down, inj, norm);
  } else {
    qmm("qmm_hc", 64, pH, 0, down, nullptr, pProj, 0, qp(C, S.LR, S.HCD, S.HCD, S.PROJW), norm);
    if (inj.rows) qmm("qmm_hc", 64, pH, 0, inj, nullptr, pProj, S.LR * 4, qp(C, inj.rows, S.HCD, S.HCD, S.PROJW), norm);
  }
  qmm("qmm_mix", 64, pProj, 0, up, nullptr, pUp, 0, qp(C, S.HCD, S.LR, S.PROJW, S.HCD));
  bind(pUp, 0, 0); bind(pH, 0, 1); bind(pRinv, 0, 2); setsm(norm, 3); bind(out, 0, 4);
  go_threads("hc_comb_p", C * S.HID, 256);
}

void Engine::block_p(Layer& l, int li, int C, int pos0, uint32_t& npart) {
  // li = -1: the MTP layer (encode_prefill_mtp); it has no DFlash tap (df_slot_of[-1] would read outside the array)
  const size_t bf = 2;
  if (li == S.PLE_LAYER) {
    bind(hist, 0, 0); bind(pleTabs, 0, 1); bind(pEmb, 0, 2); step_bytes(3); bytes(&pleP, sizeof(pleP), 4);
    go("ple_embed_4096", C * S.PLE_HEADS, 32);
    qmm("qmm_x", 64, pEmb, 0, ple_key, nullptr, pPk, 0, qp(C, ple_key.rows, S.HID, S.HID, ple_key.rows));
    qmm("qmm_x", 64, pEmb, 0, ple_val, nullptr, pPv, 0, qp(C, ple_val.rows, S.HID, S.HID, ple_val.rows));
    // fast verify (pverify): the PLE conv rows stay pending in ppend (the next pass's commit folds the kept ones)
    id<MTLBuffer> pend_b = pverify ? ppend : pPend;
    bind(pPk, 0, 0); bind(pPv, 0, 1); bind(pH, 0, 2); setsm(ple_mk, 3); setsm(ple_mq, 4); setsm(ple_mc, 5);
    bind(pend_b, 0, 6); bind(pSg, 0, 7);
    go("ple_a_p", C, 1024);
    bind(pPv, 0, 0); bind(pH, 0, 1); setsm(ple_cw, 2); bind(pconv, 0, 3); bind(pend_b, 0, 4); bind(pSg, 0, 5); bind(pSsq, 0, 6);
    go("ple_b_p", C, 1024);
    if (!pverify) {
      uint32_t c = C, w = (S.PLE_CONVK - 1) * S.NGRAM, width = S.HCD;
      bind(pconv, 0, 0); bind(pPend, 0, 1); bytes(&c, 4, 2); bytes(&w, 4, 3); bytes(&width, 4, 4);
      go_threads("cstate_p", S.HCD, 256);
    }
    npart = 1;
  }
  if (has_df && li >= 0 && df_from != INT_MAX && df_slot_of[li] >= 0 && df_tapmode == 1) df_capture(pH, pos0, C, S.HCD, df_slot_of[li], true);
  hc_p(C, npart, l.hcA_down, l.hcA_inj, l.hcA_up, l.hcA_norm, pMixed);
  if (has_df && li >= 0 && df_from != INT_MAX && df_slot_of[li] >= 0 && df_tapmode != 1) df_capture(pMixed, pos0, C, S.HID, df_slot_of[li], false);
  if (l.linear) {
    // fast verify (pverify): the qkv rows go straight to the decode path's pending conv rows (dpend), and the conv
    // state is not advanced here (the next pass's commit folds the kept rows, as after a decode verify pass)
    id<MTLBuffer> qkv_b = pverify ? dpend : pQkv;
    const size_t qkv_o = pverify ? (size_t)l.lin_idx * NTMAX * S.CONVD * bf : 0;
    qmm("qmm_x", 64, pMixed, 0, l.qkv, nullptr, qkv_b, qkv_o, qp(C, S.CONVD, S.HID, S.HID, S.CONVD));
    if (!z_late()) qmm("qmm_x", 64, pMixed, 0, l.z, nullptr, pZ, 0, qp(C, S.VALD, S.HID, S.HID, S.VALD));
    if (pverify) {  // fast verify: two split-K matmuls fill the GPU better than one 64-column pair tile
      qmm("qmm_x", 64, pMixed, 0, l.b, nullptr, pBa, 0, qp(C, S.NVH, S.HID, S.HID, 2 * S.NVH));
      qmm("qmm_x", 64, pMixed, 0, l.a, nullptr, pBa, S.NVH * bf, qp(C, S.NVH, S.HID, S.HID, 2 * S.NVH));
    } else {
      qmm("qmm_pair", 64, pMixed, 0, l.b, &l.a, pBa, 0, qp(C, S.NVH, S.HID, S.HID, 2 * S.NVH));  // b -> cols 0..NVH-1, a -> NVH..2NVH-1
    }
    size_t co = (size_t)l.lin_idx * (S.CONVK - 1) * S.CONVD * bf;
    bind(qkv_b, qkv_o, 0); bind(dconv, co, 1); setsm(l.d_convw, 2); bind(pConv, 0, 3);
    dconv_go(C);
    if (!pverify) {
      uint32_t c = C, w = S.CONVK - 1, width = S.CONVD;
      bind(dconv, co, 0); bind(pQkv, 0, 1); bytes(&c, 4, 2); bytes(&w, 4, 3); bytes(&width, 4, 4);
      go_threads("cstate_p", S.CONVD, 256);
    }
    size_t SL = state_bytes();
    delta_p(l, C, SL);
    bind(pY, 0, 0); bind(pZ, 0, 1); setsm(l.d_normw, 2); bind(pGx, 0, 3);
    go("gnorm_4096", (C * S.NVH + 7) / 8, 256);
    qmm("qmm_x", 64, pGx, 0, l.out, nullptr, pBr, 0, qp(C, S.HID, S.VALD, S.VALD, S.HID));
  } else {
    int ai = l.att_idx;
    qmm("qmm_x", 64, pMixed, 0, l.q, nullptr, pQkv, 0, qp(C, S.QPD, S.HID, S.HID, S.QPD));
    const int kvw = S.NKV * S.HD, iw = (S.IH + 1) * S.IHD;  // k and v rows; indexer q and k rows
    qmm("qmm_x", 64, pMixed, 0, l.k, nullptr, pK, 0, qp(C, kvw, S.HID, S.HID, kvw));
    qmm("qmm_x", 64, pMixed, 0, l.v, nullptr, pV, 0, qp(C, kvw, S.HID, S.HID, kvw));
    qmm("qmm_x", 64, pMixed, 0, l.idx, nullptr, pIr, 0, qp(C, iw, S.HID, S.HID, iw));
    bind(pQkv, 0, 0); bind(pK, 0, 1); bind(pV, 0, 2); bind(pIr, 0, 3);
    setsm(l.qn, 4); setsm(l.kn, 5); setsm(l.iqn, 6); setsm(l.ikn, 7); bind(invf, 0, 8); bind(pQ, 0, 9);
    bind(Kc[ai], 0, 10); bind(Vc[ai], 0, 11); bind(pIQ, 0, 12); bind(IK[ai], 0, 13); bind(BK[ai], 0, 14); step_bytes(15);
    go(rope_kernel("attn_prep_0", 16), C * (S.NQH + S.NKV + S.IH), 32);
    bind(pIr, 0, 0); bind(IK[ai], 0, 1); step_bytes(2);
    go("idx_keys_p", C, 32);
    int nblk = (pos0 + C) / S.CR - pos0 / S.CR;
    if (nblk > 0) {
      bind(IK[ai], 0, 0); bind(BK[ai], 0, 1); setsm(l.ikn, 2); bind(invf, 0, 3); step_bytes(4);
      go(rope_kernel("idx_bk_p", 5), nblk, 32);
    }
    for (int s0 = 0; s0 < C; s0 += ATT_SUB) {
      int ns = std::min(ATT_SUB, C - s0);
      StepP s2 = sp; s2.pos0 = pos0 + s0; s2.nt = ns;
      int nb_last = (s2.pos0 + ns) / S.CR;
      if (nb_last > S.BTOPK) {
        uint32_t tpt = (nb_last + 255) / 256;
        bind(pIQ, (size_t)s0 * S.IH * S.IHD * bf, 0); bind(BK[ai], 0, 1); bind(pScores, 0, 2); bytes(&s2, sizeof(s2), 3); bytes(&tpt, 4, 4);
        idx_score_go(ns, tpt);
        bind(pScores, 0, 0); bind(pSel, 0, 1); bytes(&s2, sizeof(s2), 2);
        go("idx_topk_8", ns, 1024);
      }
      bind(pQ, (size_t)s0 * S.NQH * S.HD * bf, 0); bind(Kc[ai], 0, 1); bind(Vc[ai], 0, 2);
      bind(pSel, 0, 3); bind(pO, 0, 4); bind(pML, 0, 5); bytes(&s2, sizeof(s2), 6);
      attn_go(ns);
      bind(pO, 0, 0); bind(pML, 0, 1); bind(pQkv, (size_t)s0 * S.QPD * bf, 2); bind(pAx, (size_t)s0 * S.NQH * S.HD * bf, 3);
      attn_combine_go(ns);
    }
    qmm("qmm_x", 64, pAx, 0, l.o, nullptr, pBr, 0, qp(C, S.HID, S.NQH * S.HD, S.NQH * S.HD, S.HID));
  }
  bind(pBr, 0, 0); bind(pH, 0, 1); bind(pProj, 0, 2); bind(pSsq, 0, 3);
  go_threads("inj_p", C * S.HID / 4, 256);
  npart = S.HID / 4;
  if (li >= 0) dump_h(pH, (size_t)(C - 1) * S.HCD * 2, 2 * li);
  hc_p(C, npart, l.hcM_down, l.hcM_inj, l.hcM_up, l.hcM_norm, pMixed);
  // router logits (+ shared-expert gate in column 256), routing, grouping by expert
  if (l.router_dense) {
    QMat rd; rd.buf = rd.sbuf = rd.bbuf = l.rd_buf; rd.w = rd.s = rd.b = l.rd_off; rd.rows = S.NE; rd.K = S.HID; rd.bits = 16;
    qmm("qmm_fd", 64, pMixed, 0, rd, nullptr, pLog, 0, qp(C, S.NE, S.HID, S.HID, S.NE + 1));
  } else {
    qmm(l.gate_alt ? "qmm_fg" : "qmm_f", 64, pMixed, 0, l.router_q, nullptr, pLog, 0, qp(C, S.NE, S.HID, S.HID, S.NE + 1));
  }
  qmm(l.gate_alt ? "qmm_fg" : "qmm_f", 64, pMixed, 0, l.sgate, nullptr, pLog, S.NE * 4, qp(C, 1, S.HID, S.HID, S.NE + 1));
  // expert tiles of 64 pairs once the chunk averages enough pairs per expert (fewer weight re-reads)
  int bm_e = C * S.TOPK / S.NE >= (getenv("QW_BMG64") ? atoi(getenv("QW_BMG64")) : 1 << 30) ? 64 : 32;
  uint32_t c = C, bmg = bm_e;
  bind(pLog, 0, 0); bind(pRe, 0, 1); bind(pRsc, 0, 2); bind(pRsh, 0, 3); bytes(&c, 4, 4);
  go("route_p", (C + 7) / 8, 256);
  bind(pRe, 0, 0); bind(pList, 0, 1); bind(pTiles, 0, 2); bind(pArgs, 0, 3); bytes(&c, 4, 4); bytes(&bmg, 4, 5);
  go("moe_group_p", 1, 1024);
  // gate/up + SwiGLU: shared expert into slot 8, routed experts grouped
  QPh q = qp(C, S.FFN, S.HID, S.HID, S.FFN); q.ymul = S.TOPK + 1; q.yadd = S.TOPK;
  if (pverify) {  // fast verify: gate and up as split-K matmuls (16 pair tiles alone leave the GPU idle)
    if (!pFvGU) pFvGU = mk((size_t)NTMAX * 2 * S.FFN * 4);
    qmm("qmm_f", 64, pMixed, 0, l.sg_, nullptr, pFvGU, 0, qp(C, S.FFN, S.HID, S.HID, 2 * S.FFN));
    qmm("qmm_f", 64, pMixed, 0, l.su, nullptr, pFvGU, S.FFN * 4, qp(C, S.FFN, S.HID, S.HID, 2 * S.FFN));
    bind(pFvGU, 0, 0); bind(pHout, 0, 1); bytes(&q, sizeof(q), 2);
    go_threads("swiglu_p", C * S.FFN, 256);
  }
  moe_mm_p(l, C, q, bm_e);  // shared and routed experts' matmuls (prefill_sg.inc)
  bind(pYd, 0, 0); bind(pRsc, 0, 1); bind(pRsh, 0, 2); bind(pH, 0, 3); bind(pProj, 0, 4); bind(pSsq, 0, 5);
  go_threads("moe_comb_p", C * S.HID / 4, 256);
  npart = S.HID / 4;
  if (li >= 0) dump_h(pH, (size_t)(C - 1) * S.HCD * 2, 2 * li + 1);
}

void Engine::encode_prefill_chunk(id<MTLCommandBuffer> cb, int C, int pos0, bool want_head, int next_tok) {
  double t0 = now_s();
  nt = C;
  sp = StepP{pos0, C, cur, 1, NSLOT, 0, maxctx, 0, pending_commit, NTMAX};
  pcb = cb;
  if (!profile) {
    enc = prefill_enc(cb, true);  // concurrent without tensor ops (prefill_sg.inc)
    [enc useResources:st.bufs.data() count:st.bufs.size() usage:MTLResourceUsageRead];
  }
  if (pending_commit > 0) {
    uint32_t nl = nlin;
    bind(dconv, 0, 0); bind(dpend, 0, 1); bind(pconv, 0, 2); bind(ppend, 0, 3); step_bytes(4); bytes(&nl, 4, 5);
    go_threads("commit", (nlin + 1) * S.CONVD, 256);
  }
  pending_commit = 0;
  sp.commit_m = 0;
  setq(embed, 0); bind(pTok, 0, 3); bind(pTok, 0, 4); bind(hist, 0, 5); bind(pH, 0, 6); step_bytes(7); bind(pSsq, 0, 8);
  go_threads("embed_4096", C * S.HID, 256);
  merge_images(C, pos0);
  uint32_t npart = S.HID / 256;
  for (int li = 0; li < S.NLAYER; ++li) layer_p(li, C, pos0, npart);
  if (want_head) {
    if (!profile) [enc endEncoding];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:pH sourceOffset:(size_t)(C - 1) * S.HCD * 2 toBuffer:H destinationOffset:0 size:S.HCD * 2];
    [bl copyFromBuffer:pSsq sourceOffset:(size_t)(C - 1) * S.NHC * SSQS * 4 toBuffer:ssq destinationOffset:0 size:S.NHC * SSQS * 4];
    [bl endEncoding];
    if (!profile) {
      enc = prefill_enc(cb, false);
      [enc useResources:st.bufs.data() count:st.bufs.size() usage:MTLResourceUsageRead];
    }
    nt = 1;
    sp = StepP{pos0 + C - 1, 1, cur, 1, NSLOT, 0, maxctx, 1, 0, NTMAX};
    ssq_np = npart;
    QMat jd; jd.rows = 0;
    hc(mix_down, jd, mix_up, mix_norm, fx);
    uint32_t voc = S.VOCAB;
    bind(fx, 0, 0); setq(lmhead, 1); bind(part, 0, 4); bind(logits, 0, 5); step_bytes(6); bytes(&voc, 4, 7);
    go("lm_head_1", lm_ntg, 32 * nsg);
    uint32_t ntg = lm_ntg;
    bind(part, 0, 0); bind(amax, 0, 1); bytes(&ntg, 4, 2);
    go("argmax_final", 1, 1024);
  }
  if (has_mtp) encode_prefill_mtp(C, pos0, next_tok);
  if (!profile) [enc endEncoding];
  cenc = false;
  cur = (cur + 1) % NSLOT;
  enc_s += now_s() - t0;
}

void Engine::encode_verify_p(id<MTLCommandBuffer> cb, int C, int pos0, int out_slot) {
  if (C < 1 || C > NTMAX) die("fast verify: %d rows", C);
  double t0 = now_s();
  ensure_pbuf();
  nt = C;
  sp = StepP{pos0, C, cur, 0, NSLOT, 0, maxctx, 0, pending_commit, NTMAX};
  pcb = cb;
  if (!profile) {  // --profile (QW_PROFVP): one encoder per dispatch, opened by dispatch()
    enc = [cb computeCommandEncoder];
    [enc useResources:st.bufs.data() count:st.bufs.size() usage:MTLResourceUsageRead];
  }
  if (pending_commit > 0) {
    uint32_t nl = nlin;
    bind(dconv, 0, 0); bind(dpend, 0, 1); bind(pconv, 0, 2); bind(ppend, 0, 3); step_bytes(4); bytes(&nl, 4, 5);
    go_threads("commit", (nlin + 1) * S.CONVD, 256);
  }
  pending_commit = 0;
  sp.commit_m = 0;
  setq(embed, 0); bind(tok_in, tok_off, 3); bind(tok_in, tok_off, 4); bind(hist, 0, 5); bind(pH, 0, 6); step_bytes(7);
  bind(pSsq, 0, 8);
  go_threads("embed_4096", C * S.HID, 256);
  uint32_t npart = S.HID / 256;
  pverify = true;
  for (int li = 0; li < S.NLAYER; ++li) layer_p(li, C, pos0, npart);
  pverify = false;
  if (!profile) [enc endEncoding];
  id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
  [bl copyFromBuffer:pH sourceOffset:0 toBuffer:H destinationOffset:0 size:(size_t)C * S.HCD * 2];
  [bl copyFromBuffer:pSsq sourceOffset:0 toBuffer:ssq destinationOffset:0 size:(size_t)C * S.NHC * SSQS * 4];
  [bl endEncoding];
  if (!profile) {
    enc = [cb computeCommandEncoder];
    [enc useResources:st.bufs.data() count:st.bufs.size() usage:MTLResourceUsageRead];
  }
  sp = StepP{pos0, C, cur, 0, NSLOT, 0, maxctx, 1, 0, NTMAX};
  ssq_np = npart;
  QMat jd; jd.rows = 0;
  hc(mix_down, jd, mix_up, mix_norm, fx);
  uint32_t voc = S.VOCAB;
  if (fast_head) {  // the head as one batched matmul (fp32 logits rows), then an argmax per row
    qmm("qmm_f", 64, fx, 0, lmhead, nullptr, logits, 0, qp(C, S.VOCAB, S.HID, S.HID, S.VOCAB));
    bind(logits, 0, 0); bind(amax, out_slot * 32, 1); bytes(&voc, 4, 2);
    go("argmax_rows", C, 1024);
  } else {
    bind(fx, 0, 0); setq(lmhead, 1); bind(part, 0, 4); bind(logits, 0, 5); step_bytes(6); bytes(&voc, 4, 7);
    go("lm_head" + sfx(), lm_ntg, 32 * nsg);
    uint32_t ntg = lm_ntg;
    bind(part, 0, 0); bind(amax, out_slot * 32, 1); bytes(&ntg, 4, 2);
    go("argmax_final", C, 1024);
  }
  if (!profile) [enc endEncoding];
  pending_commit = C;  // the caller sets the kept count and the delta-state slot, as for encode_pass smode 0
  enc_s += now_s() - t0;
}

void Engine::encode_prefill_mtp(int C, int pos0, int next_tok) {
  const int rows = next_tok >= 0 ? C : C - 1;
  if (next_tok < 0) copy_buf(pH, (size_t)(C - 1) * S.HCD * 2, hkeep, 0, S.HCD * 2);
  if (rows <= 0) return;
  ((int*)pTok.contents)[C] = next_tok;
  nt = rows;
  sp = StepP{pos0, rows, cur, 1, NSLOT, 0, maxctx, 0, 0, NTMAX};
  setq(embed, 0); bind(pTok, 4, 3); bind(pH, 0, 4); setsm(mtp_me, 5); setsm(mtp_mh, 6);
  bind(pEmb, 0, 7); bind(pUp, 0, 8);
  go("mtp_in", rows, 1024);
  qmm("qmm_x", 64, pEmb, 0, mtp_fce, nullptr, pBr, 0, qp(rows, S.HID, S.HID, S.HID, S.HID));
  qmm("qmm_x", 64, pUp, 0, mtp_fch, nullptr, pQkv, 0, qp(rows * S.NHC, S.HID, S.HID, S.HID, S.HID));
  bind(pBr, 0, 0); bind(pQkv, 0, 1); bind(pH, 0, 2);
  go_threads("mtp_comb_p", rows * S.HCD, 256);
  uint32_t np0 = 0;
  block_p(mtpL, -1, rows, pos0, np0);
}

void Engine::mtp_flush_batched(int tok, int pos) {
  if (mtp_pend == 0) return;
  ensure_pbuf();
  id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
  pcb = cb;
  enc = prefill_enc(cb, true);
  [enc useResources:st.bufs.data() count:st.bufs.size() usage:MTLResourceUsageRead];
  copy_buf(hkeep, 0, pH, 0, S.HCD * 2);
  encode_prefill_mtp(1, pos, tok);
  [enc endEncoding];
  cenc = false;
  [cb commit];
  wait_ok(cb, "mtp");
  mtp_pend = 0;
}

int Engine::prefill_batched(const std::vector<int>& toks, int pos0) {
  ensure_pbuf();
  int n = (int)toks.size();
  for (int i = 0; i < n; i += CMAX) {
    int C = std::min(CMAX, n - i);
    memcpy(pTok.contents, toks.data() + i, C * 4);
    if (getenv("QW_PPROF") && i / CMAX + 1 == atoi(getenv("QW_PPROF")) &&  // QW_PPROF=k profiles chunk k
        profile_run([&](id<MTLCommandBuffer> cb) { encode_prefill_chunk(cb, C, pos0 + i, i + C == n, i + C < n ? toks[i + C] : -1); },
                    "prefill chunk", C, pos0))
      continue;  // (without timestamp counters the chunk runs normally below)
    id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
    encode_prefill_chunk(cb, C, pos0 + i, i + C == n, i + C < n ? toks[i + C] : -1);
    [cb commit]; gpu_wait(cb);
    if (cb.error) die("prefill failed: %s", cb.error.localizedDescription.UTF8String);
  }
  last_c = 1;
  return ((int*)amax.contents)[0];
}

int Engine::prefill(const std::vector<int>& toks, int pos0, bool write_logits) {
  if (!has_df || toks.empty()) return prefill_(toks, pos0, write_logits);
  const int n = (int)toks.size();
  df_from = std::max(pos0, pos0 + n - df_W); df_dst = dfCapP;
  int r = prefill_(toks, pos0, write_logits);
  df_from = INT_MAX;
  const int from = std::max(pos0, pos0 + n - df_W);
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  begin(cb);
  encode_df_inject(pos0 + n - from, from, dfCapP, 0);
  end();
  [cb commit];
  wait_ok(cb, "dflash context");
  return r;
}

int Engine::prefill_(const std::vector<int>& toks, int pos0, bool write_logits) {
  bool batched = prefill_mode == 2 || (prefill_mode == 0 && (int)toks.size() >= PMIN);
  if (getenv("QW_DUMP2") && !dump2) dump2 = mk((size_t)2 * S.NLAYER * S.HCD * 2, true);
  struct DumpOut {
    Engine* e; ~DumpOut() {
      if (!e->dump2) return;
      FILE* f = fopen(getenv("QW_DUMP2"), "wb");
      if (f) { fwrite(e->dump2.contents, 2, (size_t)2 * e->S.NLAYER * e->S.HCD, f); fclose(f); }
    }
  } dump_out{this};
  if (toks.empty()) return 0;
  if (dump_layers || probe_layer >= 0) batched = false;
  if (has_mtp && batched && margin_mtp) mtp_flush_batched(toks[0], pos0 - 1);
  else if (has_mtp) mtp_flush_pending(toks[0], pos0 - 1);
  if (batched) {
    int r = prefill_batched(toks, pos0);
    if (has_mtp) mtp_pend = 1;
    return r;
  }
  int n = (int)toks.size(), i = 0, ring = 0;
  id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
  int passes = 0;
  while (i < n) {
    int c = n - i >= 8 ? 8 : n - i >= 4 ? 4 : n - i >= 2 ? 2 : 1;
    bool last = i + c == n;
    if (last) last_c = c;
    // tok_in is read when the pass executes: give each pass its own slice
    int slot = passes % 64;
    memcpy((int*)tok_in.contents + slot * 8, toks.data() + i, c * 4);
    // (embed reads tok_in at offset 0; bind per-pass offset)
    encode_pass_tok(cb, c, pos0 + i, slot, last, last && write_logits);
    if (has_mtp) {  // MTP entries of this pass; the prompt's last row waits in hkeep for the token after it
      const int rows = last ? c - 1 : c;
      int* mt = (int*)mtp_tok.contents + slot * 8;
      for (int r = 0; r < rows; ++r) mt[r] = toks[i + r + 1];
      begin(cb);
      if (last) copy_buf(H, (size_t)(c - 1) * S.HCD * 2, hkeep, 0, S.HCD * 2);
      if (rows > 0) encode_mtp(rows, pos0 + i, H, 0, mtp_tok, (size_t)slot * 32);
      end();
    }
    i += c; ++passes;
    if (passes % 64 == 0 && i < n) { [cb commit]; wait_ok(cb, "prefill"); cb = [queue commandBufferWithUnretainedReferences]; }
  }
  [cb commit]; gpu_wait(cb);
  if (cb.error) die("prefill failed: %s", cb.error.localizedDescription.UTF8String);
  (void)ring;
  int* am = (int*)amax.contents;
  am[0] = am[last_c - 1];  // decode chains from slot 0, token 0
  if (has_mtp) mtp_pend = 1;
  return am[0];
}

void Engine::encode_pass_tok(id<MTLCommandBuffer> cb, int c, int pos0, int tok_slot, bool head, bool write_logits) {
  tok_off = tok_slot * 32;
  encode_pass(cb, c, pos0, 1, false, 0, 0, head, write_logits);
  tok_off = 0;
}
