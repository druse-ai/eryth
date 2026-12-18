// Batched prefill on GPUs without tensor ops (M4 and earlier): the host side of src/kernels_sg.metal, included in
// struct Engine in engine.h (docs/prefill-no-tensor-ops.md). Each switch falls back to the kernels the
// tensor-op path uses; none of them applies with tensor ops (nax), so that path is unchanged.
  // matmuls in the qmm2 tiles (the same arithmetic as qmm, so the same bits: tools/qmm_bench.mm); QW_Q2=0: qmm
  int use_q2 = getenv("QW_Q2") ? atoi(getenv("QW_Q2")) : 1;
  // QW_CONC=0: a serial encoder. Otherwise the chunk encodes into a concurrent encoder with a barrier after every
  // dispatch, except after one marked nobar, which may overlap the next (they touch different buffers)
  int conc = getenv("QW_CONC") ? atoi(getenv("QW_CONC")) : 1;
  bool cenc = false, nobar = false;
  // QW_DELTA2=0: the delta recurrence as delta_step instead of delta_qk_p + delta_step2 (same values)
  int delta2 = getenv("QW_DELTA2") ? atoi(getenv("QW_DELTA2")) : 1;
  // QW_IDXP=0: the indexer scores with idx_score instead of idx_score_p (same arithmetic; bf16 block keys only)
  int idxp = getenv("QW_IDXP") ? atoi(getenv("QW_IDXP")) : 1;
  // QW_ATTMMA=0: attention with attn_decode instead of attn_mma_p (the same products, summed in another order: E2,
  // docs/correctness.md); bf16 KV only
  int attmma = getenv("QW_ATTMMA") ? atoi(getenv("QW_ATTMMA")) : 1;
  // QW_DCONV4=0: the causal conv with dconv_p instead of dconv_p4 (same values)
  int dconv4 = getenv("QW_DCONV4") ? atoi(getenv("QW_DCONV4")) : 1;
  int ks_n = 0;  // qmm(): split K as for this many columns (0: the matrix's own)
  static constexpr int KSP_ = 512;  // kernels_sg.metal KSP
  int nsp() const { return (S.BUDGET + S.CR + KSP_ - 1) / KSP_; }  // kernels_sg.metal NSP
  id<MTLBuffer> pQKn, pGB;  // delta_qk_p: normalized q/k rows and (g, beta) per token and head

  bool sg() const { return !nax && !pverify; }
  // start: a prefill chunk's first encoder (decides cenc); otherwise one reopened after a blit in the same chunk
  id<MTLComputeCommandEncoder> prefill_enc(id<MTLCommandBuffer> cb, bool start) {
    if (start) cenc = conc != 0 && !nax;
    return cenc ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : [cb computeCommandEncoder];
  }
  void after_dispatch() {
    if (cenc && !profile && !nobar) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    nobar = false;
  }
  std::string sg_knobs() const {
    if (nax) return "";
    return "q2 " + std::to_string(use_q2) + " conc " + std::to_string(conc) + " delta2 " + std::to_string(delta2) +
           " idxp " + std::to_string(idxp) + " dconv4 " + std::to_string(dconv4) + " attmma " + std::to_string(attmma);
  }
  // qmm(): kernel name, output columns and threads per threadgroup (the qmm2 tiles keep qmm's rows per threadgroup)
  std::string qmm_kernel(const char* k, int& cols, int& thr) {
    if (nax) return std::string(k) + "_n";
    if (!use_q2) return k;
    if (!strcmp(k, "qmm_x")) return "q2x_a";
    if (!strcmp(k, "qmm_gu")) return "q2gu_a";
    if (!strcmp(k, "qmm_gug")) return "q2gug_a";
    if (!strcmp(k, "qmm_dng")) { cols = 128; return "q2dng_b"; }
    if (!strcmp(k, "qmm_mix")) { cols = 128; thr = 256; return "q2mix_c"; }
    if (!strcmp(k, "qmm_hct")) { cols = 8; thr = 64; return "q2hc_u"; }
    return k;
  }
  // HC projection, down and inject rows adjacent in memory (one matrix of LR + inj.rows rows)
  void hc_proj_p(int C, const QMat& down, const QMat& inj, size_t norm) {
    QMat both = down; both.rows = S.LR + inj.rows;
    if (!sg() || !use_q2 || inj.rows > 8) {
      qmm("qmm_hc", 64, pH, 0, both, nullptr, pProj, 0, qp(C, S.LR + inj.rows, S.HCD, S.HCD, S.PROJW), norm);
      return;
    }
    // the LR down columns in 64-column tiles, then the inject columns in an 8-column tile (not a 64-column tile for
    // 4 columns); K split as for the LR + inj.rows columns together, so the same bits
    ks_n = S.LR + inj.rows;
    qmm("qmm_hc", 64, pH, 0, down, nullptr, pProj, 0, qp(C, S.LR, S.HCD, S.HCD, S.PROJW), norm);
    ks_n = S.LR + inj.rows;
    qmm("qmm_hct", 16, pH, 0, inj, nullptr, pProj, S.LR * 4, qp(C, inj.rows, S.HCD, S.HCD, S.PROJW), norm);
  }
  // the gated-delta z projection waits for the recurrence and runs next to it (delta_p)
  bool z_late() const { return cenc && delta2 && sg(); }
  // gated-delta recurrence over the chunk (inputs in pConv and pBa, output pY)
  void delta_p(Layer& l, int C, size_t SL) {
    if (!delta2 || !sg()) {
      bind(pConv, 0, 0); bind(pBa, 0, 1); setsm(l.d_A, 2); setsm(l.d_dt, 3);
      bind(dstate, (size_t)l.lin_idx * NSLOT * SL, 4); bind(pY, 0, 5); step_bytes(6);
      go("delta_step_0", S.NVH * 4, 256);
      return;
    }
    bind(pConv, 0, 0); bind(pBa, 0, 1); setsm(l.d_A, 2); setsm(l.d_dt, 3); bind(pQKn, 0, 4); bind(pGB, 0, 5);
    go("delta_qk_p", C, 256);
    bind(pConv, 0, 0); bind(pQKn, 0, 1); bind(pGB, 0, 2);
    bind(dstate, (size_t)l.lin_idx * NSLOT * SL, 4); bind(pY, 0, 5); step_bytes(6);
    const bool zl = z_late();
    nobar = zl;  // the recurrence (128 long-running threadgroups) and the z matmul share the GPU
    go("delta_step2", S.NVH * 4, 256);
    if (zl) qmm("qmm_x", 64, pMixed, 0, l.z, nullptr, pZ, 0, qp(C, S.VALD, S.HID, S.HID, S.VALD));
  }
  void dconv_go(int C) {
    if (!dconv4 || nax) { go_threads("dconv_p", C * S.CONVD, 256); return; }
    uint32_t ntc = C;
    bytes(&ntc, 4, 4);
    go_threads("dconv_p4", (C + 7) / 8 * (S.CONVD / 4), 256);
  }
  void idx_score_go(int ns, uint32_t tpt) {
    if (idxp && sg() && !bk8) dispatch("idx_score_p", MTLSizeMake(tpt, (ns + 7) / 8, 1), MTLSizeMake(256, 1, 1), false);
    else go("idx_score_8", ns * tpt, 256);
  }
  bool amma() const { return attmma && kvbits == 16 && sg(); }
  void attn_go(int ns) {
    if (amma()) dispatch("attn_mma_p", MTLSizeMake(ns * S.NKV * nsp(), 1, 1), MTLSizeMake(256, 1, 1), false);
    else go("attn_decode_8", ns * S.NKV * NSPLIT, 256);
  }
  void attn_combine_go(int ns) {
    if (amma()) dispatch("attn_combine_p", MTLSizeMake(ns * S.NQH, 1, 1), MTLSizeMake(256, 1, 1), false);
    else go("attn_combine_8", ns * S.NQH, 256);
  }
  // MoE matmuls (q: the shared expert's gate/up, its fast-verify form already done when pverify). The shared expert
  // (slot 8 rows of pHout and pYd) and the routed experts (slots 0-7) touch different rows: with the concurrent
  // encoder each shared matmul runs next to the routed one and fills its tail
  void moe_mm_p(Layer& l, int C, const QPh& q, int bm_e) {
    const bool sov = cenc && !pverify;
    if (!pverify && !sov) qmm("qmm_gu", 64, pMixed, 0, l.sg_, &l.su, pHout, 0, q);
    QPh g = qp(0, S.FFN, S.HID, S.HID, S.FFN); g.xdiv = S.TOPK + 1;
    g.ew = (uint64_t)S.FFN * (S.HID * bits / 32); g.es = (uint64_t)S.FFN * (S.HID / 64);
    nobar = sov;
    qmm(bm_e == 64 ? "qmm_gug64" : "qmm_gug", bm_e, pMixed, 0, l.eg, &l.eu, pHout, 0, g, 0, 0);
    if (sov) qmm("qmm_gu", 64, pMixed, 0, l.sg_, &l.su, pHout, 0, q);
    // down
    QPh d = qp(C, S.HID, S.FFN, S.FFN, S.HID); d.xmul = d.ymul = S.TOPK + 1; d.xadd = d.yadd = S.TOPK;
    if (!sov) qmm("qmm_x", 64, pHout, 0, l.sd, nullptr, pYd, 0, d);
    QPh dg = qp(0, S.HID, S.FFN, S.FFN, S.HID);
    dg.ew = (uint64_t)S.HID * (S.FFN * bits / 32); dg.es = (uint64_t)S.HID * (S.FFN / 64);
    nobar = sov;
    qmm(bm_e == 64 ? "qmm_dng64" : "qmm_dng", bm_e, pHout, 0, l.ed, nullptr, pYd, 0, dg, 0, 16);
    if (sov) qmm("qmm_x", 64, pHout, 0, l.sd, nullptr, pYd, 0, d);
  }
