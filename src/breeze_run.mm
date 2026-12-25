// Breeze TTS 2 Metal runner: batched cond+uncond T5Gemma2 text encoder & backbone suffix prefill,
// per-voice immutable backbone KV prefix cache, single-CB overlapped frame loop (split-K shared-prefix
// backbone attention, fused depth step 0+1, fused QKV/Gate+Up matvecs, on-GPU deterministic sampling),
// and teacher-forced exactness dumps.
#include "breeze.h"

namespace {

struct BMvP          { uint32_t rows, K, B, add_res, out_f32; };
struct BMvGuP        { uint32_t rows, K, B, act_mode; };
struct BMvQkvP       { uint32_t q_rows, k_rows, v_rows, K, B; };
struct BQmmP         { uint32_t M, N, K, add_res; };
struct BHeadP        { uint32_t vocab, H, B; };
struct BNormP        { uint32_t H; float eps; uint32_t offset_one, add_residual; };
struct BTeEmbP       { uint32_t L, H, eoi_idx; float scale; };
struct BAudEmbP      { uint32_t T, H, ncb, vocab, repeat_b2; };
struct BDdEmbP       { uint32_t H, vocab, B, cb_idx, mode; };
struct BRopeP        { uint32_t T, B, nqh, nkv, hd, pos0, pos1, kv_off0, kv_off1, kv_stride, has_qknorm, write_kv, split_idx; float eps; };
struct BDdFusedAttnP { uint32_t nqh, nkv, hd, pos, kv_stride; float scale; };
struct BTeAttnP      { uint32_t L, nqh, nkv, hd, is_full, win, split_idx; float scale; };
struct BCausalAttnP  { uint32_t T, B, nqh, nkv, hd, prefix_len, prefix_stride, branch_stride, suf_base0, suf_base1, split_idx; float scale; };
struct BSampleP      {
  uint32_t raw_vocab, valid_vocab, codec_vocab, vocab_size, use_cfg;
  float cfg_scale, temperature, top_p;
  uint32_t top_k;
  float rep_penalty;
  uint32_t prior_len, frame_idx, cb_idx, seed_lo, seed_hi;
};

void bf16_to_f32(const uint16_t* src, float* dst, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    uint32_t u = (uint32_t)src[i] << 16;
    memcpy(&dst[i], &u, 4);
  }
}

void write_f32_bin(const std::string& path, const float* p, size_t n) {
  FILE* f = fopen(path.c_str(), "wb");
  if (!f) die("breeze: cannot open %s for dump", path.c_str());
  if (n && fwrite(p, 4, n, f) != n) die("breeze: short write to %s", path.c_str());
  fclose(f);
}

} // namespace

// ------------------------------------------------------------------ Low-level dispatch helpers
static inline int mv_bidx(int B) {
  if (B == 1) return 0;
  if (B == 2) return 1;
  if (B == 4) return 2;
  die("breeze: unsupported matvec B=%d", B);
  return 0;
}

static void enc_qmm(Breeze& b, id<MTLComputeCommandEncoder> en,
                    id<MTLBuffer> A, size_t aoff, const BMat& W,
                    id<MTLBuffer> C, size_t coff, int M, bool add_res) {
  BQmmP p{(uint32_t)M, (uint32_t)W.rows, (uint32_t)W.K, add_res ? 1u : 0u};
  const bool use64 = (M > 32);
  [en setComputePipelineState:(use64 ? b.K.qmm64 : b.K.qmm)];
  [en setBuffer:A offset:aoff atIndex:0];
  [en setBuffer:W.wb offset:W.w atIndex:1];
  [en setBuffer:W.sb offset:W.s atIndex:2];
  [en setBuffer:C offset:coff atIndex:3];
  [en setBytes:&p length:sizeof(p) atIndex:4];
  if (use64) {
    [en dispatchThreadgroups:MTLSizeMake((W.rows + 31) / 32, (M + 63) / 64, 1)
       threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  } else {
    [en dispatchThreadgroups:MTLSizeMake((W.rows + 31) / 32, (M + 31) / 32, 1)
       threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  }
}

static void enc_mv(Breeze& b, id<MTLComputeCommandEncoder> en,
                   id<MTLBuffer> X, size_t xoff, const BMat& W,
                   id<MTLBuffer> Y, size_t yoff, int B, bool add_res, bool out_f32 = false) {
  BMvP p{(uint32_t)W.rows, (uint32_t)W.K, (uint32_t)B, add_res ? 1u : 0u, out_f32 ? 1u : 0u};
  [en setComputePipelineState:b.K.mv[mv_bidx(B)]];
  [en setBuffer:X offset:xoff atIndex:0];
  [en setBuffer:W.wb offset:W.w atIndex:1];
  [en setBuffer:W.sb offset:W.s atIndex:2];
  [en setBuffer:Y offset:yoff atIndex:3];
  [en setBytes:&p length:sizeof(p) atIndex:4];
  [en dispatchThreadgroups:MTLSizeMake((W.rows + 3) / 4, 1, 1)
     threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

static void enc_mv_qkv(Breeze& b, id<MTLComputeCommandEncoder> en,
                       id<MTLBuffer> X, const BMat& Wq, const BMat& Wk, const BMat& Wv,
                       id<MTLBuffer> Q, id<MTLBuffer> K, id<MTLBuffer> V, int B) {
  BMvQkvP p{(uint32_t)Wq.rows, (uint32_t)Wk.rows, (uint32_t)Wv.rows, (uint32_t)Wq.K, (uint32_t)B};
  [en setComputePipelineState:b.K.mv_qkv[mv_bidx(B)]];
  [en setBuffer:X offset:0 atIndex:0];
  [en setBuffer:Wq.wb offset:Wq.w atIndex:1]; [en setBuffer:Wq.sb offset:Wq.s atIndex:2];
  [en setBuffer:Wk.wb offset:Wk.w atIndex:3]; [en setBuffer:Wk.sb offset:Wk.s atIndex:4];
  [en setBuffer:Wv.wb offset:Wv.w atIndex:5]; [en setBuffer:Wv.sb offset:Wv.s atIndex:6];
  [en setBuffer:Q offset:0 atIndex:7];
  [en setBuffer:K offset:0 atIndex:8];
  [en setBuffer:V offset:0 atIndex:9];
  [en setBytes:&p length:sizeof(p) atIndex:10];
  uint32_t tot = p.q_rows + p.k_rows + p.v_rows;
  [en dispatchThreadgroups:MTLSizeMake((tot + 3) / 4, 1, 1)
     threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void enc_mv_gu(Breeze& b, id<MTLComputeCommandEncoder> en,
                      id<MTLBuffer> X, const BMat& Wg, const BMat& Wu,
                      id<MTLBuffer> Y, int B, uint32_t act_mode) {
  BMvGuP p{(uint32_t)Wg.rows, (uint32_t)Wg.K, (uint32_t)B, act_mode};
  [en setComputePipelineState:b.K.mv_gu[mv_bidx(B)]];
  [en setBuffer:X offset:0 atIndex:0];
  [en setBuffer:Wg.wb offset:Wg.w atIndex:1]; [en setBuffer:Wg.sb offset:Wg.s atIndex:2];
  [en setBuffer:Wu.wb offset:Wu.w atIndex:3]; [en setBuffer:Wu.sb offset:Wu.s atIndex:4];
  [en setBuffer:Y offset:0 atIndex:5];
  [en setBytes:&p length:sizeof(p) atIndex:6];
  [en dispatchThreadgroups:MTLSizeMake((Wg.rows + 3) / 4, 1, 1)
     threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void enc_norm(Breeze& b, id<MTLComputeCommandEncoder> en,
                     id<MTLBuffer> X, size_t xoff, const BBuf& W,
                     id<MTLBuffer> Y, size_t yoff, id<MTLBuffer> Res, size_t roff,
                     int rows, int H, float eps, bool offset_one, bool add_res) {
  BNormP p{(uint32_t)H, eps, offset_one ? 1u : 0u, add_res ? 1u : 0u};
  [en setComputePipelineState:b.K.norm];
  [en setBuffer:X offset:xoff atIndex:0];
  [en setBuffer:W.b offset:W.off atIndex:1];
  [en setBuffer:Y offset:yoff atIndex:2];
  [en setBuffer:(Res ? Res : Y) offset:(Res ? roff : yoff) atIndex:3];
  [en setBytes:&p length:sizeof(p) atIndex:4];
  [en dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
     threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// ------------------------------------------------------------------ Text Encoder (T5Gemma2, optional batched split_idx)
void Breeze::encode_text_to_buf(id<MTLComputeCommandEncoder> en, const std::vector<int>& ids,
                                id<MTLBuffer> out_bf16, size_t out_off_rows, int split_idx) {
  const int L = (int)ids.size();
  if (L <= 0 || L > max_te_len) die("breeze: text length %d out of range [1, %d]", L, max_te_len);
  memcpy(buf_te_ids.contents, ids.data(), (size_t)L * 4);

  BTeEmbP ep{(uint32_t)L, (uint32_t)S.te_h, (uint32_t)S.te_eoi, sqrtf((float)S.te_h)};
  [en setComputePipelineState:pso("b_text_embed")];
  [en setBuffer:buf_te_ids offset:0 atIndex:0];
  [en setBuffer:te_embed.b offset:te_embed.off atIndex:1];
  [en setBuffer:te_eoi.b offset:te_eoi.off atIndex:2];
  [en setBuffer:buf_te_H offset:0 atIndex:3];
  [en setBytes:&ep length:sizeof(ep) atIndex:4];
  [en dispatchThreads:MTLSizeMake(S.te_h, L, 1) threadsPerThreadgroup:MTLSizeMake(64, std::min(L, 4), 1)];

  const size_t up_off = (size_t)L * S.te_ff * 2;
  const float attn_scale = 1.0f / sqrtf((float)S.te_qscalar);

  for (int i = 0; i < S.te_nl; ++i) {
    const auto& l = te_L[i];
    enc_norm(*this, en, buf_te_H, 0, l.pre_attn, buf_te_X, 0, nil, 0, L, S.te_h, (float)S.te_eps, true, false);
    enc_qmm(*this, en, buf_te_X, 0, l.q, buf_te_Q, 0, L, false);
    enc_qmm(*this, en, buf_te_X, 0, l.k, buf_te_K, 0, L, false);
    enc_qmm(*this, en, buf_te_X, 0, l.v, buf_te_V, 0, L, false);

    BRopeP rp{(uint32_t)L, 1u, (uint32_t)S.te_nqh, (uint32_t)S.te_nkv, (uint32_t)S.te_hd,
              0u, 0u, 0u, 0u, (uint32_t)L, 2u /* offset qk norm */, 0u /* no kv write */,
              (uint32_t)split_idx, (float)S.te_eps};
    [en setComputePipelineState:pso("b_qknorm_rope_kv")];
    [en setBuffer:buf_te_Q offset:0 atIndex:0];
    [en setBuffer:buf_te_K offset:0 atIndex:1];
    [en setBuffer:buf_te_V offset:0 atIndex:2];
    [en setBuffer:l.q_norm.b offset:l.q_norm.off atIndex:3];
    [en setBuffer:l.k_norm.b offset:l.k_norm.off atIndex:4];
    [en setBuffer:(l.full ? rope_te_full : rope_te_slide) offset:0 atIndex:5];
    [en setBuffer:buf_te_K offset:0 atIndex:6];
    [en setBuffer:buf_te_V offset:0 atIndex:7];
    [en setBuffer:buf_te_K offset:0 atIndex:8];
    [en setBuffer:buf_te_V offset:0 atIndex:9];
    [en setBytes:&rp length:sizeof(rp) atIndex:10];
    [en dispatchThreadgroups:MTLSizeMake(S.te_nqh + S.te_nkv, L, 1)
       threadsPerThreadgroup:MTLSizeMake(S.te_hd / 2, 1, 1)];

    BTeAttnP ap{(uint32_t)L, (uint32_t)S.te_nqh, (uint32_t)S.te_nkv, (uint32_t)S.te_hd,
                l.full ? 1u : 0u, (uint32_t)S.te_win, (uint32_t)split_idx, attn_scale};
    [en setComputePipelineState:pso("b_te_attn")];
    [en setBuffer:buf_te_Q offset:0 atIndex:0];
    [en setBuffer:buf_te_K offset:0 atIndex:1];
    [en setBuffer:buf_te_V offset:0 atIndex:2];
    [en setBuffer:buf_te_O offset:0 atIndex:3];
    [en setBytes:&ap length:sizeof(ap) atIndex:4];
    [en dispatchThreadgroups:MTLSizeMake(S.te_nqh, L, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    enc_qmm(*this, en, buf_te_O, 0, l.o, buf_te_X, 0, L, false);
    enc_norm(*this, en, buf_te_X, 0, l.post_attn, buf_te_X, 0, buf_te_H, 0, L, S.te_h, (float)S.te_eps, true, true);

    enc_norm(*this, en, buf_te_H, 0, l.pre_ff, buf_te_X, 0, nil, 0, L, S.te_h, (float)S.te_eps, true, false);
    enc_qmm(*this, en, buf_te_X, 0, l.gate, buf_te_MLP, 0, L, false);
    enc_qmm(*this, en, buf_te_X, 0, l.up, buf_te_MLP, up_off, L, false);
    {
      uint32_t cnt = (uint32_t)(L * S.te_ff), act = 1u; // gelu_approx
      [en setComputePipelineState:pso("b_act_mul")];
      [en setBuffer:buf_te_MLP offset:0 atIndex:0];
      [en setBuffer:buf_te_MLP offset:up_off atIndex:1];
      [en setBytes:&cnt length:4 atIndex:2];
      [en setBytes:&act length:4 atIndex:3];
      [en dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(cnt, 256), 1, 1)];
    }
    enc_qmm(*this, en, buf_te_MLP, 0, l.down, buf_te_X, 0, L, false);
    enc_norm(*this, en, buf_te_X, 0, l.post_ff, buf_te_X, 0, buf_te_H, 0, L, S.te_h, (float)S.te_eps, true, true);
  }
  enc_norm(*this, en, buf_te_H, 0, te_norm, buf_te_X, 0, nil, 0, L, S.te_h, (float)S.te_eps, true, false);
  enc_qmm(*this, en, buf_te_X, 0, te_proj, out_bf16, out_off_rows * S.bb_h * 2, L, false);
}

std::vector<float> Breeze::run_text_encoder_f32(const std::vector<int>& ids) {
  const int L = (int)ids.size();
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
  encode_text_to_buf(en, ids, buf_te_out, 0, 0);
  [en endEncoding];
  [cb commit];
  wait_ok(cb, "text_encoder");
  std::vector<float> out((size_t)L * S.bb_h);
  bf16_to_f32((const uint16_t*)buf_te_out.contents, out.data(), out.size());
  return out;
}

// ------------------------------------------------------------------ Backbone Prefill Helper (supports batched split_idx)
static void enc_bb_prefill(Breeze& b, id<MTLComputeCommandEncoder> en, int L,
                           const VoicePrefix* prefix,
                           const std::vector<id<MTLBuffer>>& dst_K0,
                           const std::vector<id<MTLBuffer>>& dst_V0,
                           const std::vector<id<MTLBuffer>>& dst_K1,
                           const std::vector<id<MTLBuffer>>& dst_V1,
                           int dst_stride, id<MTLBuffer> out_last, int out_row0, int split_idx) {
  const auto& S = b.S;
  const int plen = prefix ? prefix->prefix_len : 0;
  const int pstride = prefix ? prefix->prefix_len : 1;
  const size_t up_off = (size_t)L * S.bb_ff * 2;
  const float scale = 1.0f / sqrtf((float)S.bb_hd);

  for (int i = 0; i < S.bb_nl; ++i) {
    const auto& l = b.bb_L[i];
    enc_norm(b, en, b.buf_H, 0, l.in_norm, b.buf_X, 0, nil, 0, L, S.bb_h, (float)S.bb_eps, false, false);
    enc_qmm(b, en, b.buf_X, 0, l.q, b.buf_Q, 0, L, false);
    enc_qmm(b, en, b.buf_X, 0, l.k, b.buf_K, 0, L, false);
    enc_qmm(b, en, b.buf_X, 0, l.v, b.buf_V, 0, L, false);

    BRopeP rp{(uint32_t)L, 1u, (uint32_t)S.bb_nqh, (uint32_t)S.bb_nkv, (uint32_t)S.bb_hd,
              (uint32_t)plen, (uint32_t)plen, 0u, 0u, (uint32_t)dst_stride, 1u, 1u,
              (uint32_t)split_idx, (float)S.bb_eps};
    [en setComputePipelineState:b.K.rope_kv];
    [en setBuffer:b.buf_Q offset:0 atIndex:0];
    [en setBuffer:b.buf_K offset:0 atIndex:1];
    [en setBuffer:b.buf_V offset:0 atIndex:2];
    [en setBuffer:l.q_norm.b offset:l.q_norm.off atIndex:3];
    [en setBuffer:l.k_norm.b offset:l.k_norm.off atIndex:4];
    [en setBuffer:b.rope_bb offset:0 atIndex:5];
    [en setBuffer:dst_K0[i] offset:0 atIndex:6];
    [en setBuffer:dst_V0[i] offset:0 atIndex:7];
    [en setBuffer:dst_K1[i] offset:0 atIndex:8];
    [en setBuffer:dst_V1[i] offset:0 atIndex:9];
    [en setBytes:&rp length:sizeof(rp) atIndex:10];
    [en dispatchThreadgroups:MTLSizeMake(S.bb_nqh + S.bb_nkv, L, 1)
       threadsPerThreadgroup:MTLSizeMake(S.bb_hd / 2, 1, 1)];

    BCausalAttnP ap{(uint32_t)L, 1u, (uint32_t)S.bb_nqh, (uint32_t)S.bb_nkv, (uint32_t)S.bb_hd,
                    (uint32_t)plen, (uint32_t)pstride, (uint32_t)dst_stride, 0u, 0u,
                    (uint32_t)split_idx, scale};
    [en setComputePipelineState:b.K.causal_attn];
    [en setBuffer:b.buf_Q offset:0 atIndex:0];
    [en setBuffer:(prefix ? prefix->K[i] : dst_K0[i]) offset:0 atIndex:1];
    [en setBuffer:(prefix ? prefix->V[i] : dst_V0[i]) offset:0 atIndex:2];
    [en setBuffer:dst_K0[i] offset:0 atIndex:3];
    [en setBuffer:dst_V0[i] offset:0 atIndex:4];
    [en setBuffer:dst_K1[i] offset:0 atIndex:5];
    [en setBuffer:dst_V1[i] offset:0 atIndex:6];
    [en setBuffer:b.buf_O offset:0 atIndex:7];
    [en setBytes:&ap length:sizeof(ap) atIndex:8];
    [en dispatchThreadgroups:MTLSizeMake(S.bb_nqh, L, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    enc_qmm(b, en, b.buf_O, 0, l.o, b.buf_H, 0, L, true);
    enc_norm(b, en, b.buf_H, 0, l.post_norm, b.buf_X, 0, nil, 0, L, S.bb_h, (float)S.bb_eps, false, false);
    enc_qmm(b, en, b.buf_X, 0, l.gate, b.buf_MLP, 0, L, false);
    enc_qmm(b, en, b.buf_X, 0, l.up, b.buf_MLP, up_off, L, false);
    {
      uint32_t cnt = (uint32_t)(L * S.bb_ff), act = 0u; // SiLU
      [en setComputePipelineState:b.pso("b_act_mul")];
      [en setBuffer:b.buf_MLP offset:0 atIndex:0];
      [en setBuffer:b.buf_MLP offset:up_off atIndex:1];
      [en setBytes:&cnt length:4 atIndex:2];
      [en setBytes:&act length:4 atIndex:3];
      [en dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(cnt, 256), 1, 1)];
    }
    enc_qmm(b, en, b.buf_MLP, 0, l.down, b.buf_H, 0, L, true);
  }
  if (out_last) {
    if (split_idx > 0) {
      enc_norm(b, en, b.buf_H, (size_t)(split_idx - 1) * S.bb_h * 2, b.bb_norm,
               out_last, 0, nil, 0, 1, S.bb_h, (float)S.bb_eps, false, false);
      enc_norm(b, en, b.buf_H, (size_t)(L - 1) * S.bb_h * 2, b.bb_norm,
               out_last, (size_t)S.bb_h * 2, nil, 0, 1, S.bb_h, (float)S.bb_eps, false, false);
    } else {
      enc_norm(b, en, b.buf_H, (size_t)(L - 1) * S.bb_h * 2, b.bb_norm,
               out_last, (size_t)out_row0 * S.bb_h * 2, nil, 0, 1, S.bb_h, (float)S.bb_eps, false, false);
    }
  }
}

static void run_prompt_prefill(Breeze& b, const BreezeReq& req, const VoicePrefix* prefix, bool use_cfg) {
  const int cond_len = (int)req.cond_ids.size();
  const int uncond_len = use_cfg ? (int)req.uncond_ids.size() : 0;
  if (use_cfg && cond_len + uncond_len <= std::min(b.max_te_len, b.max_ctx)) {  // both in one pass's scratch
    // Batched single-CB prompt: reads text encoder (1.33 GB) and backbone (1.46 GB) ONCE for both branches!
    std::vector<int> both;
    both.reserve((size_t)(cond_len + uncond_len));
    both.insert(both.end(), req.cond_ids.begin(), req.cond_ids.end());
    both.insert(both.end(), req.uncond_ids.begin(), req.uncond_ids.end());
    id<MTLCommandBuffer> cb = [b.queue commandBuffer];
    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
    b.encode_text_to_buf(en, both, b.buf_H, 0, cond_len);
    enc_bb_prefill(b, en, cond_len + uncond_len, prefix,
                   b.bb_K[0], b.bb_V[0], b.bb_K[1], b.bb_V[1],
                   b.max_ctx, b.buf_bb_hidden, 0, cond_len);
    [en endEncoding];
    [cb commit];
    Breeze::wait_ok(cb, "prefill_cfg_batched");
    return;
  }
  {
    id<MTLCommandBuffer> cb = [b.queue commandBuffer];
    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
    b.encode_text_to_buf(en, req.cond_ids, b.buf_H, 0, 0);
    enc_bb_prefill(b, en, cond_len, prefix, b.bb_K[0], b.bb_V[0], b.bb_K[0], b.bb_V[0],
                   b.max_ctx, b.buf_bb_hidden, 0, 0);
    [en endEncoding];
    [cb commit];
    Breeze::wait_ok(cb, "prefill_cond");
  }
  if (use_cfg) {
    id<MTLCommandBuffer> cb = [b.queue commandBuffer];
    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
    b.encode_text_to_buf(en, req.uncond_ids, b.buf_H, 0, 0);
    enc_bb_prefill(b, en, uncond_len, prefix, b.bb_K[1], b.bb_V[1], b.bb_K[1], b.bb_V[1],
                   b.max_ctx, b.buf_bb_hidden, 1, 0);
    [en endEncoding];
    [cb commit];
    Breeze::wait_ok(cb, "prefill_uncond");
  }
}

// ------------------------------------------------------------------ Immutable Per-Voice Prefix Cache
const VoicePrefix* Breeze::get_or_build_prefix(const std::string& key, const std::vector<int>& ref_text_ids,
                                               const std::vector<float>& ref_pcm, bool* cache_hit) {
  if (ref_text_ids.empty() || ref_pcm.empty()) {
    if (cache_hit) *cache_hit = false;
    return nullptr;
  }
  auto it = prefix_map.find(key);
  if (it != prefix_map.end()) {
    prefix_lru.splice(prefix_lru.begin(), prefix_lru, it->second);
    if (cache_hit) *cache_hit = true;
    return it->second->get();
  }
  if (cache_hit) *cache_hit = false;

  std::vector<int32_t> ref_codes = encode_mimi_ref(ref_pcm);
  const int ref_frames = (int)(ref_codes.size() / S.num_codebooks);
  const int ref_tlen = (int)ref_text_ids.size();
  const int plen = ref_tlen + ref_frames + 1;
  if (plen >= max_ctx) die("breeze: reference prefix too long (%d >= %d)", plen, max_ctx);

  std::vector<int32_t> codes_plus_eos = ref_codes;
  for (int k = 0; k < S.num_codebooks; ++k) codes_plus_eos.push_back(S.codebook_eos_id);
  memcpy(buf_ref_codes.contents, codes_plus_eos.data(), codes_plus_eos.size() * 4);

  auto vp = std::make_unique<VoicePrefix>();
  vp->key = key;
  vp->prefix_len = plen;
  vp->ref_codes = std::move(ref_codes);
  size_t layer_bytes = (size_t)S.bb_nkv * plen * S.bb_hd * 2;
  vp->bytes = (size_t)S.bb_nl * 2 * layer_bytes;
  vp->K.resize(S.bb_nl);
  vp->V.resize(S.bb_nl);
  for (int l = 0; l < S.bb_nl; ++l) {
    vp->K[l] = mk(layer_bytes);
    vp->V[l] = mk(layer_bytes);
  }

  id<MTLCommandBuffer> cb = [queue commandBuffer];
  id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
  encode_text_to_buf(en, ref_text_ids, buf_H, 0, 0);
  {
    BAudEmbP ep{(uint32_t)(ref_frames + 1), (uint32_t)S.bb_h, (uint32_t)S.num_codebooks, (uint32_t)S.vocab_size, 0u};
    [en setComputePipelineState:pso("b_audio_embed_sum")];
    [en setBuffer:buf_ref_codes offset:0 atIndex:0];
    [en setBuffer:audio_embed.wb offset:audio_embed.w atIndex:1];
    [en setBuffer:audio_embed.sb offset:audio_embed.s atIndex:2];
    [en setBuffer:buf_H offset:(size_t)ref_tlen * S.bb_h * 2 atIndex:3];
    [en setBytes:&ep length:sizeof(ep) atIndex:4];
    [en dispatchThreads:MTLSizeMake(S.bb_h, ref_frames + 1, 1)
       threadsPerThreadgroup:MTLSizeMake(64, std::min(ref_frames + 1, 4), 1)];
  }
  enc_bb_prefill(*this, en, plen, nullptr, vp->K, vp->V, vp->K, vp->V, plen, nil, 0, 0);
  [en endEncoding];
  [cb commit];
  wait_ok(cb, "build_voice_prefix");

  while (prefix_bytes + vp->bytes > max_prefix_bytes && !prefix_lru.empty()) {
    auto& back = prefix_lru.back();
    prefix_bytes -= back->bytes;
    prefix_map.erase(back->key);
    prefix_lru.pop_back();
  }
  const VoicePrefix* ptr = vp.get();
  prefix_bytes += vp->bytes;
  prefix_lru.push_front(std::move(vp));
  prefix_map[key] = prefix_lru.begin();
  return ptr;
}

// ------------------------------------------------------------------ Single-CB Frame Step
static void encode_frame_cb(Breeze& b, id<MTLComputeCommandEncoder> en,
                            const BreezeReq& req, const VoicePrefix* prefix,
                            int B, int frame_idx, int cond_suf_pos, int uncond_suf_pos,
                            bool run_bb_after) {
  const auto& S = b.S;
  const bool use_cfg = (B == 2);
  const float bb_scale = 1.0f / sqrtf((float)S.bb_hd);
  const float dd_scale = 1.0f / sqrtf((float)S.dd_hd);
  const size_t dd_kv_half = (size_t)S.dd_nkv * 20 * S.dd_hd * 2;
  const int plen = prefix ? prefix->prefix_len : 0;
  const int pstride = prefix ? prefix->prefix_len : 1;

  auto enc_sample = [&](id<MTLBuffer> logits, uint32_t raw_v, uint32_t valid_v, uint32_t cb_idx) {
    BSampleP sp{};
    sp.raw_vocab = raw_v; sp.valid_vocab = valid_v;
    sp.codec_vocab = (uint32_t)S.codec_vocab_size; sp.vocab_size = (uint32_t)S.vocab_size;
    sp.use_cfg = use_cfg ? 1u : 0u;
    sp.cfg_scale = req.cfg_scale;
    sp.temperature = req.temperature;
    sp.top_p = req.top_p;
    sp.top_k = (uint32_t)req.top_k;
    sp.rep_penalty = (cb_idx == 0) ? req.repetition_penalty : 1.0f;
    sp.prior_len = (uint32_t)frame_idx;
    sp.frame_idx = (uint32_t)frame_idx;
    sp.cb_idx = cb_idx;
    sp.seed_lo = (uint32_t)(req.seed & 0xFFFFFFFFull);
    sp.seed_hi = (uint32_t)(req.seed >> 32);
    [en setComputePipelineState:b.K.sample];
    [en setBuffer:logits offset:0 atIndex:0];
    [en setBuffer:b.buf_frame offset:0 atIndex:1];
    [en setBuffer:b.buf_prior_cb0 offset:0 atIndex:2];
    [en setBytes:&sp length:sizeof(sp) atIndex:3];
    [en dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  };

  // 1. Backbone lm_head -> sample codebook 0
  enc_mv(b, en, b.buf_bb_hidden, 0, b.lm_head, b.buf_logits, 0, B, false, true);
  enc_sample(b.buf_logits, (uint32_t)(S.vocab_size + 1), (uint32_t)(S.vocab_size + 1), 0);

  // 2. Depth decoder
  auto run_dd_stack = [&](int T_step, int pos_base, int kv_off, int suf_base) {
    const int mvB = B * T_step;
    enc_mv(b, en, b.buf_dd_X, 0, b.dd_in_proj, b.buf_dd_H, 0, mvB, false);
    for (int l = 0; l < S.dd_nl; ++l) {
      const auto& dl = b.dd_L[l];
      enc_norm(b, en, b.buf_dd_H, 0, dl.in_norm, b.buf_dd_X, 0, nil, 0, mvB, S.dd_h, (float)S.dd_eps, false, false);
      enc_mv_qkv(b, en, b.buf_dd_X, dl.q, dl.k, dl.v, b.buf_dd_Q, b.buf_dd_K, b.buf_dd_V, mvB);

      if (T_step == 1) {
        BDdFusedAttnP fp{(uint32_t)S.dd_nqh, (uint32_t)S.dd_nkv, (uint32_t)S.dd_hd, (uint32_t)pos_base, 20u, dd_scale};
        uint32_t tg_th = std::max<uint32_t>(64u, (uint32_t)(S.dd_nqh / S.dd_nkv) * 32u);
        [en setComputePipelineState:b.K.dd_attn];
        [en setBuffer:b.buf_dd_Q offset:0 atIndex:0];
        [en setBuffer:b.buf_dd_K offset:0 atIndex:1];
        [en setBuffer:b.buf_dd_V offset:0 atIndex:2];
        [en setBuffer:b.rope_dd offset:0 atIndex:3];
        [en setBuffer:b.dd_K[l] offset:0 atIndex:4];
        [en setBuffer:b.dd_V[l] offset:0 atIndex:5];
        [en setBuffer:b.dd_K[l] offset:dd_kv_half atIndex:6];
        [en setBuffer:b.dd_V[l] offset:dd_kv_half atIndex:7];
        [en setBuffer:b.buf_dd_O offset:0 atIndex:8];
        [en setBytes:&fp length:sizeof(fp) atIndex:9];
        [en dispatchThreadgroups:MTLSizeMake(S.dd_nkv, B, 1) threadsPerThreadgroup:MTLSizeMake(tg_th, 1, 1)];
      } else {
        BRopeP rp{(uint32_t)T_step, (uint32_t)B, (uint32_t)S.dd_nqh, (uint32_t)S.dd_nkv, (uint32_t)S.dd_hd,
                  (uint32_t)pos_base, (uint32_t)pos_base, (uint32_t)kv_off, (uint32_t)kv_off, 20u,
                  0u, 1u, 0u, (float)S.dd_eps};
        [en setComputePipelineState:b.K.rope_kv];
        [en setBuffer:b.buf_dd_Q offset:0 atIndex:0];
        [en setBuffer:b.buf_dd_K offset:0 atIndex:1];
        [en setBuffer:b.buf_dd_V offset:0 atIndex:2];
        [en setBuffer:b.buf_dd_Q offset:0 atIndex:3];
        [en setBuffer:b.buf_dd_K offset:0 atIndex:4];
        [en setBuffer:b.rope_dd offset:0 atIndex:5];
        [en setBuffer:b.dd_K[l] offset:0 atIndex:6];
        [en setBuffer:b.dd_V[l] offset:0 atIndex:7];
        [en setBuffer:b.dd_K[l] offset:dd_kv_half atIndex:8];
        [en setBuffer:b.dd_V[l] offset:dd_kv_half atIndex:9];
        [en setBytes:&rp length:sizeof(rp) atIndex:10];
        [en dispatchThreadgroups:MTLSizeMake(S.dd_nqh + S.dd_nkv, T_step, B)
           threadsPerThreadgroup:MTLSizeMake(S.dd_hd / 2, 1, 1)];

        BCausalAttnP ap{(uint32_t)T_step, (uint32_t)B, (uint32_t)S.dd_nqh, (uint32_t)S.dd_nkv, (uint32_t)S.dd_hd,
                        0u, 1u, 20u, (uint32_t)suf_base, (uint32_t)suf_base, 0u, dd_scale};
        [en setComputePipelineState:b.K.causal_attn];
        [en setBuffer:b.buf_dd_Q offset:0 atIndex:0];
        [en setBuffer:b.dd_K[l] offset:0 atIndex:1];
        [en setBuffer:b.dd_V[l] offset:0 atIndex:2];
        [en setBuffer:b.dd_K[l] offset:0 atIndex:3];
        [en setBuffer:b.dd_V[l] offset:0 atIndex:4];
        [en setBuffer:b.dd_K[l] offset:dd_kv_half atIndex:5];
        [en setBuffer:b.dd_V[l] offset:dd_kv_half atIndex:6];
        [en setBuffer:b.buf_dd_O offset:0 atIndex:7];
        [en setBytes:&ap length:sizeof(ap) atIndex:8];
        [en dispatchThreadgroups:MTLSizeMake(S.dd_nqh, T_step, B) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      }

      enc_mv(b, en, b.buf_dd_O, 0, dl.o, b.buf_dd_H, 0, mvB, true);
      enc_norm(b, en, b.buf_dd_H, 0, dl.post_norm, b.buf_dd_X, 0, nil, 0, mvB, S.dd_h, (float)S.dd_eps, false, false);
      enc_mv_gu(b, en, b.buf_dd_X, dl.gate, dl.up, b.buf_dd_MLP, mvB, 0);
      enc_mv(b, en, b.buf_dd_MLP, 0, dl.down, b.buf_dd_H, 0, mvB, true);
    }
  };

  auto enc_dd_head = [&](int head_idx, id<MTLBuffer> unnormed_x) {
    enc_norm(b, en, unnormed_x, 0, b.dd_norm, b.buf_dd_X, 0, nil, 0, B, S.dd_h, (float)S.dd_eps, false, false);
    BHeadP hp{(uint32_t)S.dd_vocab, (uint32_t)S.dd_h, (uint32_t)B};
    size_t hoff = (size_t)head_idx * S.dd_vocab * S.dd_h * 2;
    [en setComputePipelineState:b.K.head];
    [en setBuffer:b.buf_dd_X offset:0 atIndex:0];
    [en setBuffer:b.dd_heads_f16 offset:hoff atIndex:1];
    [en setBuffer:b.buf_dd_logits offset:0 atIndex:2];
    [en setBytes:&hp length:sizeof(hp) atIndex:3];
    [en dispatchThreadgroups:MTLSizeMake((S.dd_vocab + 3) / 4, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  };

  // Fused depth step 0+1 -> predicts codebook 1
  {
    BDdEmbP ep{(uint32_t)S.dd_aemb, (uint32_t)S.dd_vocab, (uint32_t)B, 0u, 0u};
    [en setComputePipelineState:b.K.dd_emb];
    [en setBuffer:b.buf_frame offset:0 atIndex:0];
    [en setBuffer:b.buf_bb_hidden offset:0 atIndex:1];
    [en setBuffer:b.audio_embed.wb offset:b.audio_embed.w atIndex:2];
    [en setBuffer:b.audio_embed.sb offset:b.audio_embed.s atIndex:3];
    [en setBuffer:b.buf_dd_X offset:0 atIndex:4];
    [en setBytes:&ep length:sizeof(ep) atIndex:5];
    [en dispatchThreads:MTLSizeMake(S.dd_aemb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
  run_dd_stack(2, 0, 0, 0);
  for (int br = 0; br < B; ++br) {
    uint32_t hu = (uint32_t)S.dd_h, sr = (uint32_t)(2 * br + 1), dr = (uint32_t)br;
    [en setComputePipelineState:b.K.copy_row];
    [en setBuffer:b.buf_dd_H offset:0 atIndex:0];
    [en setBuffer:b.buf_dd_O offset:0 atIndex:1];
    [en setBytes:&hu length:4 atIndex:2];
    [en setBytes:&sr length:4 atIndex:3];
    [en setBytes:&dr length:4 atIndex:4];
    [en dispatchThreads:MTLSizeMake(hu, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
  enc_dd_head(0, b.buf_dd_O);
  enc_sample(b.buf_dd_logits, (uint32_t)S.dd_vocab, (uint32_t)S.dd_vocab, 1);

  // Depth steps 1..14 -> predict codebooks 2..15
  for (int h_idx = 1; h_idx < S.dd_ncb - 1; ++h_idx) {
    BDdEmbP ep{(uint32_t)S.dd_aemb, (uint32_t)S.dd_vocab, (uint32_t)B, (uint32_t)h_idx, 1u};
    [en setComputePipelineState:b.K.dd_emb];
    [en setBuffer:b.buf_frame offset:0 atIndex:0];
    [en setBuffer:b.buf_bb_hidden offset:0 atIndex:1];
    [en setBuffer:b.audio_embed.wb offset:b.audio_embed.w atIndex:2];
    [en setBuffer:b.audio_embed.sb offset:b.audio_embed.s atIndex:3];
    [en setBuffer:b.buf_dd_X offset:0 atIndex:4];
    [en setBytes:&ep length:sizeof(ep) atIndex:5];
    [en dispatchThreads:MTLSizeMake(S.dd_aemb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    run_dd_stack(1, h_idx + 1, h_idx + 1, h_idx + 1);
    enc_dd_head(h_idx, b.buf_dd_H);
    enc_sample(b.buf_dd_logits, (uint32_t)S.dd_vocab, (uint32_t)S.dd_vocab, (uint32_t)(h_idx + 1));
  }

  // 3. Backbone decode step (RMSNorm fused into QKV and Gate+Up!)
  if (!run_bb_after) return;
  {
    BAudEmbP ep{1u, (uint32_t)S.bb_h, (uint32_t)S.num_codebooks, (uint32_t)S.vocab_size, use_cfg ? 1u : 0u};
    [en setComputePipelineState:b.K.aud_emb];
    [en setBuffer:b.buf_frame offset:0 atIndex:0];
    [en setBuffer:b.audio_embed.wb offset:b.audio_embed.w atIndex:1];
    [en setBuffer:b.audio_embed.sb offset:b.audio_embed.s atIndex:2];
    [en setBuffer:b.buf_H offset:0 atIndex:3];
    [en setBytes:&ep length:sizeof(ep) atIndex:4];
    [en dispatchThreads:MTLSizeMake(S.bb_h, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
  for (int l = 0; l < S.bb_nl; ++l) {
    const auto& bl = b.bb_L[l];
    enc_norm(b, en, b.buf_H, 0, bl.in_norm, b.buf_X, 0, nil, 0, B, S.bb_h, (float)S.bb_eps, false, false);
    enc_mv_qkv(b, en, b.buf_X, bl.q, bl.k, bl.v, b.buf_Q, b.buf_K, b.buf_V, B);

    BRopeP rp{1u, (uint32_t)B, (uint32_t)S.bb_nqh, (uint32_t)S.bb_nkv, (uint32_t)S.bb_hd,
              (uint32_t)(plen + cond_suf_pos), (uint32_t)(plen + uncond_suf_pos),
              (uint32_t)cond_suf_pos, (uint32_t)uncond_suf_pos, (uint32_t)b.max_ctx,
              1u, 1u, 0u, (float)S.bb_eps};
    [en setComputePipelineState:b.K.rope_kv];
    [en setBuffer:b.buf_Q offset:0 atIndex:0];
    [en setBuffer:b.buf_K offset:0 atIndex:1];
    [en setBuffer:b.buf_V offset:0 atIndex:2];
    [en setBuffer:bl.q_norm.b offset:bl.q_norm.off atIndex:3];
    [en setBuffer:bl.k_norm.b offset:bl.k_norm.off atIndex:4];
    [en setBuffer:b.rope_bb offset:0 atIndex:5];
    [en setBuffer:b.bb_K[0][l] offset:0 atIndex:6];
    [en setBuffer:b.bb_V[0][l] offset:0 atIndex:7];
    [en setBuffer:b.bb_K[1][l] offset:0 atIndex:8];
    [en setBuffer:b.bb_V[1][l] offset:0 atIndex:9];
    [en setBytes:&rp length:sizeof(rp) atIndex:10];
    [en dispatchThreadgroups:MTLSizeMake(S.bb_nqh + S.bb_nkv, 1, B)
       threadsPerThreadgroup:MTLSizeMake(S.bb_hd / 2, 1, 1)];

    BCausalAttnP ap{1u, (uint32_t)B, (uint32_t)S.bb_nqh, (uint32_t)S.bb_nkv, (uint32_t)S.bb_hd,
                    (uint32_t)plen, (uint32_t)pstride, (uint32_t)b.max_ctx,
                    (uint32_t)cond_suf_pos, (uint32_t)uncond_suf_pos, 0u, bb_scale};
    const uint32_t gqa = (uint32_t)(S.bb_nqh / S.bb_nkv);
    if (S.bb_hd == 128 && gqa * (uint32_t)B * 32u <= 256u) {
      [en setComputePipelineState:b.K.causal_split];
      [en setBuffer:b.buf_Q offset:0 atIndex:0];
      [en setBuffer:(prefix ? prefix->K[l] : b.bb_K[0][l]) offset:0 atIndex:1];
      [en setBuffer:(prefix ? prefix->V[l] : b.bb_V[0][l]) offset:0 atIndex:2];
      [en setBuffer:b.bb_K[0][l] offset:0 atIndex:3];
      [en setBuffer:b.bb_V[0][l] offset:0 atIndex:4];
      [en setBuffer:b.bb_K[1][l] offset:0 atIndex:5];
      [en setBuffer:b.bb_V[1][l] offset:0 atIndex:6];
      [en setBuffer:b.buf_attn_part offset:0 atIndex:7];
      [en setBytes:&ap length:sizeof(ap) atIndex:8];
      [en dispatchThreadgroups:MTLSizeMake(S.bb_nkv, 8, 1)
         threadsPerThreadgroup:MTLSizeMake(gqa * B * 32, 1, 1)];

      uint32_t nqh_u = (uint32_t)S.bb_nqh;
      [en setComputePipelineState:b.K.causal_combine];
      [en setBuffer:b.buf_attn_part offset:0 atIndex:0];
      [en setBuffer:b.buf_O offset:0 atIndex:1];
      [en setBytes:&nqh_u length:4 atIndex:2];
      [en dispatchThreadgroups:MTLSizeMake(S.bb_nqh, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else {
      [en setComputePipelineState:b.K.causal_attn];
      [en setBuffer:b.buf_Q offset:0 atIndex:0];
      [en setBuffer:(prefix ? prefix->K[l] : b.bb_K[0][l]) offset:0 atIndex:1];
      [en setBuffer:(prefix ? prefix->V[l] : b.bb_V[0][l]) offset:0 atIndex:2];
      [en setBuffer:b.bb_K[0][l] offset:0 atIndex:3];
      [en setBuffer:b.bb_V[0][l] offset:0 atIndex:4];
      [en setBuffer:b.bb_K[1][l] offset:0 atIndex:5];
      [en setBuffer:b.bb_V[1][l] offset:0 atIndex:6];
      [en setBuffer:b.buf_O offset:0 atIndex:7];
      [en setBytes:&ap length:sizeof(ap) atIndex:8];
      [en dispatchThreadgroups:MTLSizeMake(S.bb_nqh, 1, B) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    enc_mv(b, en, b.buf_O, 0, bl.o, b.buf_H, 0, B, true);
    enc_norm(b, en, b.buf_H, 0, bl.post_norm, b.buf_X, 0, nil, 0, B, S.bb_h, (float)S.bb_eps, false, false);
    enc_mv_gu(b, en, b.buf_X, bl.gate, bl.up, b.buf_MLP, B, 0);
    enc_mv(b, en, b.buf_MLP, 0, bl.down, b.buf_H, 0, B, true);
  }
  enc_norm(b, en, b.buf_H, 0, b.bb_norm, b.buf_bb_hidden, 0, nil, 0, B, S.bb_h, (float)S.bb_eps, false, false);
}

// ------------------------------------------------------------------ Request Length Limits
std::string breeze_fit(int cond, int uncond, int ref_text, int prefix, int max_tokens, int max_te, int max_ctx) {
  auto text = [&](const char* what, int n) {
    return std::string(what) + " is " + std::to_string(n) + " tokens long, at most " + std::to_string(max_te) + " fit";
  };
  if (std::max(cond, uncond) > max_te) return text("a segment of the text (with its instruct)", std::max(cond, uncond));
  if (ref_text > max_te) return text("the reference transcript", ref_text);
  const long long need = (long long)prefix + std::max(cond, uncond) + max_tokens;
  if (need >= max_ctx)
    return "the reference voice (" + std::to_string(prefix) + " positions), the text (" +
           std::to_string(std::max(cond, uncond)) + ") and max_tokens (" + std::to_string(max_tokens) +
           ") do not fit the context of " + std::to_string(max_ctx);
  return "";
}

std::string Breeze::prefix_key(const BreezeReq& r) const {
  if (!r.voice_key.empty() || r.ref_audio_path.empty()) return r.voice_key;
  return r.ref_audio_path + "|" + std::to_string(r.ref_text_ids.size());
}

std::string Breeze::too_long(const BreezeReq& r, size_t ref_samples) const {
  const bool use_cfg = !r.uncond_ids.empty() && fabsf(r.cfg_scale - 1.0f) > 1e-6f;
  int ref_text = 0;
  long long prefix = 0;
  if (!r.ref_text_ids.empty() && ref_samples > 0) {
    ref_text = (int)std::min<size_t>(r.ref_text_ids.size(), INT_MAX);
    const auto it = prefix_map.find(prefix_key(r));
    prefix = it != prefix_map.end() ? (*it->second)->prefix_len : (long long)ref_text + ref_frames(ref_samples) + 1;
  }
  return breeze_fit((int)r.cond_ids.size(), use_cfg ? (int)r.uncond_ids.size() : 0, ref_text,
                    (int)std::min<long long>(prefix, INT_MAX), r.max_tokens, max_te_len, max_ctx);
}

// ------------------------------------------------------------------ Full Segment Generation
BreezeStats Breeze::generate(const BreezeReq& req,
                             const std::function<bool(const float*, int, int)>& on_chunk,
                             const std::function<bool()>& is_cancelled) {
  BreezeStats st_out{};
  const double t_start = now_s();
  const bool use_cfg = !req.uncond_ids.empty() && fabsf(req.cfg_scale - 1.0f) > 1e-6f;
  const int B = use_cfg ? 2 : 1;

  std::vector<float> ref_pcm = req.ref_pcm;
  if (ref_pcm.empty() && !req.ref_audio_path.empty()) {
    std::string err;
    if (!read_wav_mono_24k(req.ref_audio_path, ref_pcm, err)) die("breeze: %s", err.c_str());
  }
  if (req.cond_ids.empty()) die("breeze: empty cond_ids");
  if (const std::string why = too_long(req, ref_pcm.size()); !why.empty()) die("breeze: %s", why.c_str());
  const VoicePrefix* prefix = get_or_build_prefix(prefix_key(req), req.ref_text_ids, ref_pcm, &st_out.cache_hit);

  const int cond_len = (int)req.cond_ids.size();
  const int uncond_len = use_cfg ? (int)req.uncond_ids.size() : 0;

  run_prompt_prefill(*this, req, prefix, use_cfg);
  st_out.prompt_ms = (now_s() - t_start) * 1e3;

  reset_codec_state();
  std::vector<int32_t> pending;
  std::vector<float> chunk_pcm;
  int cond_pos = cond_len;
  int uncond_pos = uncond_len;
  bool first_sent = false;
  int target_chunk = req.stream ? std::max(1, req.first_chunk_frames) : max_chunk;

  BreezeGate gate(S.sample_rate, req.max_pause_s, req.stop_silence_s);
  long generated = 0;  // samples the codec produced, before the gate
  const long max_samples = req.max_audio_s > 0 ? (long)((double)req.max_audio_s * S.sample_rate) : 0;
  auto flush_chunk = [&]() -> bool {
    int nf = (int)(pending.size() / S.num_codebooks);
    if (nf <= 0) return true;
    chunk_pcm.clear();
    double tc0 = now_s();
    codec_streaming_step(pending.data(), nf, chunk_pcm);
    st_out.codec_ms += (now_s() - tc0) * 1e3;
    pending.clear();
    generated += (long)chunk_pcm.size();
    size_t keep = gate.process(chunk_pcm.data(), chunk_pcm.size());
    if (keep == 0) return true;
    if (!first_sent) {
      st_out.ttfa_ms = (now_s() - t_start) * 1e3;
      first_sent = true;
    }
    st_out.samples += (int)keep;
    return on_chunk ? on_chunk(chunk_pcm.data(), (int)keep, nf) : true;
  };

  // Pre-encode frame f+1 on CPU while the GPU executes frame f (zero inter-frame CPU encoding bubble!).
  auto build_frame_cb = [&](int fi, int cpos, int upos) -> id<MTLCommandBuffer> {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
    encode_frame_cb(*this, en, req, prefix, B, fi, cpos, upos, fi + 1 < req.max_tokens);
    [en endEncoding];
    return cb;
  };
  id<MTLCommandBuffer> cur_cb = nil;

  for (int f = 0; f < req.max_tokens; ++f) {
    if (is_cancelled && is_cancelled()) { st_out.cancelled = true; break; }
    double td0 = now_s();
    if (!cur_cb) cur_cb = build_frame_cb(f, cond_pos, uncond_pos);
    [cur_cb commit];
    id<MTLCommandBuffer> next_cb = nil;
    if (f + 1 < req.max_tokens) {
      next_cb = build_frame_cb(f + 1, cond_pos + 1, use_cfg ? (uncond_pos + 1) : uncond_pos);
    }
    wait_ok(cur_cb, "decode_frame");
    st_out.decode_ms += (now_s() - td0) * 1e3;
    cur_cb = nil;

    const int32_t* fr = (const int32_t*)buf_frame.contents;
    if (fr[0] == S.vocab_size) break;  // EOS
    pending.insert(pending.end(), fr, fr + S.num_codebooks);
    ++st_out.frames;
    ++cond_pos;
    if (use_cfg) ++uncond_pos;

    int nf = (int)(pending.size() / S.num_codebooks);
    if (nf >= target_chunk) {
      if (!flush_chunk()) { st_out.cancelled = true; break; }
      if (req.stream) target_chunk = std::max(1, req.chunk_frames);
      if (gate.stopped) { st_out.stop = "silence"; break; }
      if (max_samples > 0 && generated >= max_samples) { st_out.stop = "length"; break; }
    }
    if (f + 1 == req.max_tokens) st_out.stop = "max_tokens";
    cur_cb = next_cb;
  }
  if (!st_out.cancelled && !pending.empty()) {
    flush_chunk();
  }
  if (!st_out.cancelled && st_out.frames == 0) {
    std::vector<int32_t> dummy(S.num_codebooks, 1);
    pending = dummy;
    flush_chunk();
  }
  if (st_out.cancelled) st_out.stop = "cancelled";
  st_out.trimmed_samples = (int)gate.trimmed;
  st_out.total_ms = (now_s() - t_start) * 1e3;
  double audio_s = (double)generated / (double)S.sample_rate;  // RTF counts the audio generated, trimmed or not
  st_out.rtf = audio_s > 1e-6 ? (st_out.total_ms / 1e3) / audio_s : 0.0;
  return st_out;
}

// ------------------------------------------------------------------ Teacher-Forced Exactness Dump
void Breeze::dump_teacher_forced(const BreezeReq& req, const std::vector<int32_t>& codes_t16, int n_frames,
                                 const std::string& bb_out_path, const std::string& dd_out_path) {
  const bool use_cfg = !req.uncond_ids.empty() && fabsf(req.cfg_scale - 1.0f) > 1e-6f;
  const int B = use_cfg ? 2 : 1;
  std::vector<float> ref_pcm = req.ref_pcm;
  if (ref_pcm.empty() && !req.ref_audio_path.empty()) {
    std::string err;
    if (!read_wav_mono_24k(req.ref_audio_path, ref_pcm, err)) die("breeze: %s", err.c_str());
  }
  bool hit = false;
  const VoicePrefix* prefix = get_or_build_prefix(req.voice_key, req.ref_text_ids, ref_pcm, &hit);

  const int cond_len = (int)req.cond_ids.size();
  const int uncond_len = use_cfg ? (int)req.uncond_ids.size() : 0;
  run_prompt_prefill(*this, req, prefix, use_cfg);

  const int bb_v = S.vocab_size + 1;
  const int dd_v = S.dd_vocab;
  const int n_dd_heads = S.dd_ncb - 1;
  std::vector<float> bb_all((size_t)n_frames * bb_v);
  std::vector<float> dd_all((size_t)n_frames * n_dd_heads * dd_v);

  const float bb_scale = 1.0f / sqrtf((float)S.bb_hd);
  const float dd_scale = 1.0f / sqrtf((float)S.dd_hd);
  const size_t dd_kv_half = (size_t)S.dd_nkv * 20 * S.dd_hd * 2;
  const int plen = prefix ? prefix->prefix_len : 0;
  const int pstride = prefix ? prefix->prefix_len : 1;

  for (int f = 0; f < n_frames; ++f) {
    const int32_t* gt = codes_t16.data() + (size_t)f * S.num_codebooks;
    memcpy(buf_frame.contents, gt, (size_t)S.num_codebooks * 4);

    // 1. Backbone lm_head logits
    {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
      enc_mv(*this, en, buf_bb_hidden, 0, lm_head, buf_logits, 0, B, false, true);
      [en endEncoding]; [cb commit]; wait_ok(cb, "tf_lm_head");
      const float* lg = (const float*)buf_logits.contents;
      float* dst = bb_all.data() + (size_t)f * bb_v;
      for (int i = 0; i < bb_v; ++i)
        dst[i] = use_cfg ? (lg[bb_v + i] + req.cfg_scale * (lg[i] - lg[bb_v + i])) : lg[i];
    }

    // 2. Depth decoder logits across all 15 heads using ground-truth frame tokens
    for (int h_idx = 0; h_idx < n_dd_heads; ++h_idx) {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
      const int T_step = (h_idx == 0) ? 2 : 1;
      const int mvB = B * T_step;
      BDdEmbP ep{(uint32_t)S.dd_aemb, (uint32_t)S.dd_vocab, (uint32_t)B, (uint32_t)h_idx, (h_idx == 0) ? 0u : 1u};
      [en setComputePipelineState:pso("b_depth_embed")];
      [en setBuffer:buf_frame offset:0 atIndex:0];
      [en setBuffer:buf_bb_hidden offset:0 atIndex:1];
      [en setBuffer:audio_embed.wb offset:audio_embed.w atIndex:2];
      [en setBuffer:audio_embed.sb offset:audio_embed.s atIndex:3];
      [en setBuffer:buf_dd_X offset:0 atIndex:4];
      [en setBytes:&ep length:sizeof(ep) atIndex:5];
      [en dispatchThreads:MTLSizeMake(S.dd_aemb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      enc_mv(*this, en, buf_dd_X, 0, dd_in_proj, buf_dd_H, 0, mvB, false);
      int pos_base = (h_idx == 0) ? 0 : (h_idx + 1);
      for (int l = 0; l < S.dd_nl; ++l) {
        const auto& dl = dd_L[l];
        enc_norm(*this, en, buf_dd_H, 0, dl.in_norm, buf_dd_X, 0, nil, 0, mvB, S.dd_h, (float)S.dd_eps, false, false);
        enc_mv_qkv(*this, en, buf_dd_X, dl.q, dl.k, dl.v, buf_dd_Q, buf_dd_K, buf_dd_V, mvB);
        BRopeP rp{(uint32_t)T_step, (uint32_t)B, (uint32_t)S.dd_nqh, (uint32_t)S.dd_nkv, (uint32_t)S.dd_hd,
                  (uint32_t)pos_base, (uint32_t)pos_base, (uint32_t)pos_base, (uint32_t)pos_base, 20u,
                  0u, 1u, 0u, (float)S.dd_eps};
        [en setComputePipelineState:pso("b_qknorm_rope_kv")];
        [en setBuffer:buf_dd_Q offset:0 atIndex:0]; [en setBuffer:buf_dd_K offset:0 atIndex:1];
        [en setBuffer:buf_dd_V offset:0 atIndex:2]; [en setBuffer:buf_dd_Q offset:0 atIndex:3];
        [en setBuffer:buf_dd_K offset:0 atIndex:4]; [en setBuffer:rope_dd offset:0 atIndex:5];
        [en setBuffer:dd_K[l] offset:0 atIndex:6]; [en setBuffer:dd_V[l] offset:0 atIndex:7];
        [en setBuffer:dd_K[l] offset:dd_kv_half atIndex:8]; [en setBuffer:dd_V[l] offset:dd_kv_half atIndex:9];
        [en setBytes:&rp length:sizeof(rp) atIndex:10];
        [en dispatchThreadgroups:MTLSizeMake(S.dd_nqh + S.dd_nkv, T_step, B)
           threadsPerThreadgroup:MTLSizeMake(S.dd_hd / 2, 1, 1)];
        BCausalAttnP ap{(uint32_t)T_step, (uint32_t)B, (uint32_t)S.dd_nqh, (uint32_t)S.dd_nkv, (uint32_t)S.dd_hd,
                        0u, 1u, 20u, (uint32_t)pos_base, (uint32_t)pos_base, 0u, dd_scale};
        [en setComputePipelineState:pso("b_causal_attn")];
        [en setBuffer:buf_dd_Q offset:0 atIndex:0]; [en setBuffer:dd_K[l] offset:0 atIndex:1];
        [en setBuffer:dd_V[l] offset:0 atIndex:2]; [en setBuffer:dd_K[l] offset:0 atIndex:3];
        [en setBuffer:dd_V[l] offset:0 atIndex:4]; [en setBuffer:dd_K[l] offset:dd_kv_half atIndex:5];
        [en setBuffer:dd_V[l] offset:dd_kv_half atIndex:6]; [en setBuffer:buf_dd_O offset:0 atIndex:7];
        [en setBytes:&ap length:sizeof(ap) atIndex:8];
        [en dispatchThreadgroups:MTLSizeMake(S.dd_nqh, T_step, B) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        enc_mv(*this, en, buf_dd_O, 0, dl.o, buf_dd_H, 0, mvB, true);
        enc_norm(*this, en, buf_dd_H, 0, dl.post_norm, buf_dd_X, 0, nil, 0, mvB, S.dd_h, (float)S.dd_eps, false, false);
        enc_mv_gu(*this, en, buf_dd_X, dl.gate, dl.up, buf_dd_MLP, mvB, 0);
        enc_mv(*this, en, buf_dd_MLP, 0, dl.down, buf_dd_H, 0, mvB, true);
      }
      id<MTLBuffer> head_in = buf_dd_H;
      if (h_idx == 0) {
        for (int br = 0; br < B; ++br) {
          uint32_t hu = (uint32_t)S.dd_h, sr = (uint32_t)(2 * br + 1), dr = (uint32_t)br;
          [en setComputePipelineState:pso("b_copy_row")];
          [en setBuffer:buf_dd_H offset:0 atIndex:0]; [en setBuffer:buf_dd_O offset:0 atIndex:1];
          [en setBytes:&hu length:4 atIndex:2]; [en setBytes:&sr length:4 atIndex:3]; [en setBytes:&dr length:4 atIndex:4];
          [en dispatchThreads:MTLSizeMake(hu, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        head_in = buf_dd_O;
      }
      enc_norm(*this, en, head_in, 0, dd_norm, buf_dd_X, 0, nil, 0, B, S.dd_h, (float)S.dd_eps, false, false);
      BHeadP hp{(uint32_t)S.dd_vocab, (uint32_t)S.dd_h, (uint32_t)B};
      [en setComputePipelineState:pso("b_bf16_head")];
      [en setBuffer:buf_dd_X offset:0 atIndex:0];
      [en setBuffer:dd_heads_f16 offset:(size_t)h_idx * S.dd_vocab * S.dd_h * 2 atIndex:1];
      [en setBuffer:buf_dd_logits offset:0 atIndex:2];
      [en setBytes:&hp length:sizeof(hp) atIndex:3];
      [en dispatchThreadgroups:MTLSizeMake((S.dd_vocab + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
      [en endEncoding]; [cb commit]; wait_ok(cb, "tf_depth");
      const float* lg = (const float*)buf_dd_logits.contents;
      float* dst = dd_all.data() + ((size_t)f * n_dd_heads + h_idx) * dd_v;
      for (int i = 0; i < dd_v; ++i)
        dst[i] = use_cfg ? (lg[dd_v + i] + req.cfg_scale * (lg[i] - lg[dd_v + i])) : lg[i];
    }

    // 3. Advance backbone with ground-truth frame codes
    if (f + 1 < n_frames) {
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
      BAudEmbP ep{1u, (uint32_t)S.bb_h, (uint32_t)S.num_codebooks, (uint32_t)S.vocab_size, use_cfg ? 1u : 0u};
      [en setComputePipelineState:pso("b_audio_embed_sum")];
      [en setBuffer:buf_frame offset:0 atIndex:0];
      [en setBuffer:audio_embed.wb offset:audio_embed.w atIndex:1];
      [en setBuffer:audio_embed.sb offset:audio_embed.s atIndex:2];
      [en setBuffer:buf_H offset:0 atIndex:3];
      [en setBytes:&ep length:sizeof(ep) atIndex:4];
      [en dispatchThreads:MTLSizeMake(S.bb_h, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      int cpos = cond_len + f, upos = uncond_len + f;
      for (int l = 0; l < S.bb_nl; ++l) {
        const auto& bl = bb_L[l];
        enc_norm(*this, en, buf_H, 0, bl.in_norm, buf_X, 0, nil, 0, B, S.bb_h, (float)S.bb_eps, false, false);
        enc_mv_qkv(*this, en, buf_X, bl.q, bl.k, bl.v, buf_Q, buf_K, buf_V, B);
        BRopeP rp{1u, (uint32_t)B, (uint32_t)S.bb_nqh, (uint32_t)S.bb_nkv, (uint32_t)S.bb_hd,
                  (uint32_t)(plen + cpos), (uint32_t)(plen + upos), (uint32_t)cpos, (uint32_t)upos,
                  (uint32_t)max_ctx, 1u, 1u, 0u, (float)S.bb_eps};
        [en setComputePipelineState:pso("b_qknorm_rope_kv")];
        [en setBuffer:buf_Q offset:0 atIndex:0]; [en setBuffer:buf_K offset:0 atIndex:1];
        [en setBuffer:buf_V offset:0 atIndex:2]; [en setBuffer:bl.q_norm.b offset:bl.q_norm.off atIndex:3];
        [en setBuffer:bl.k_norm.b offset:bl.k_norm.off atIndex:4]; [en setBuffer:rope_bb offset:0 atIndex:5];
        [en setBuffer:bb_K[0][l] offset:0 atIndex:6]; [en setBuffer:bb_V[0][l] offset:0 atIndex:7];
        [en setBuffer:bb_K[1][l] offset:0 atIndex:8]; [en setBuffer:bb_V[1][l] offset:0 atIndex:9];
        [en setBytes:&rp length:sizeof(rp) atIndex:10];
        [en dispatchThreadgroups:MTLSizeMake(S.bb_nqh + S.bb_nkv, 1, B) threadsPerThreadgroup:MTLSizeMake(S.bb_hd / 2, 1, 1)];
        BCausalAttnP ap{1u, (uint32_t)B, (uint32_t)S.bb_nqh, (uint32_t)S.bb_nkv, (uint32_t)S.bb_hd,
                        (uint32_t)plen, (uint32_t)pstride, (uint32_t)max_ctx, (uint32_t)cpos, (uint32_t)upos,
                        0u, bb_scale};
        const uint32_t gqa = (uint32_t)(S.bb_nqh / S.bb_nkv);
        if (S.bb_hd == 128 && gqa * (uint32_t)B * 32u <= 256u) {
          [en setComputePipelineState:K.causal_split];
          [en setBuffer:buf_Q offset:0 atIndex:0];
          [en setBuffer:(prefix ? prefix->K[l] : bb_K[0][l]) offset:0 atIndex:1];
          [en setBuffer:(prefix ? prefix->V[l] : bb_V[0][l]) offset:0 atIndex:2];
          [en setBuffer:bb_K[0][l] offset:0 atIndex:3]; [en setBuffer:bb_V[0][l] offset:0 atIndex:4];
          [en setBuffer:bb_K[1][l] offset:0 atIndex:5]; [en setBuffer:bb_V[1][l] offset:0 atIndex:6];
          [en setBuffer:buf_attn_part offset:0 atIndex:7]; [en setBytes:&ap length:sizeof(ap) atIndex:8];
          [en dispatchThreadgroups:MTLSizeMake(S.bb_nkv, 8, 1)
             threadsPerThreadgroup:MTLSizeMake(gqa * B * 32, 1, 1)];
          uint32_t nqh_u = (uint32_t)S.bb_nqh;
          [en setComputePipelineState:K.causal_combine];
          [en setBuffer:buf_attn_part offset:0 atIndex:0];
          [en setBuffer:buf_O offset:0 atIndex:1];
          [en setBytes:&nqh_u length:4 atIndex:2];
          [en dispatchThreadgroups:MTLSizeMake(S.bb_nqh, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
          [en setComputePipelineState:K.causal_attn];
          [en setBuffer:buf_Q offset:0 atIndex:0];
          [en setBuffer:(prefix ? prefix->K[l] : bb_K[0][l]) offset:0 atIndex:1];
          [en setBuffer:(prefix ? prefix->V[l] : bb_V[0][l]) offset:0 atIndex:2];
          [en setBuffer:bb_K[0][l] offset:0 atIndex:3]; [en setBuffer:bb_V[0][l] offset:0 atIndex:4];
          [en setBuffer:bb_K[1][l] offset:0 atIndex:5]; [en setBuffer:bb_V[1][l] offset:0 atIndex:6];
          [en setBuffer:buf_O offset:0 atIndex:7]; [en setBytes:&ap length:sizeof(ap) atIndex:8];
          [en dispatchThreadgroups:MTLSizeMake(S.bb_nqh, 1, B) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        enc_mv(*this, en, buf_O, 0, bl.o, buf_H, 0, B, true);
        enc_norm(*this, en, buf_H, 0, bl.post_norm, buf_X, 0, nil, 0, B, S.bb_h, (float)S.bb_eps, false, false);
        enc_mv_gu(*this, en, buf_X, bl.gate, bl.up, buf_MLP, B, 0);
        enc_mv(*this, en, buf_MLP, 0, bl.down, buf_H, 0, B, true);
      }
      enc_norm(*this, en, buf_H, 0, bb_norm, buf_bb_hidden, 0, nil, 0, B, S.bb_h, (float)S.bb_eps, false, false);
      [en endEncoding]; [cb commit]; wait_ok(cb, "tf_bb_step");
    }
  }
  if (!bb_out_path.empty()) write_f32_bin(bb_out_path, bb_all.data(), bb_all.size());
  if (!dd_out_path.empty()) write_f32_bin(dd_out_path, dd_all.data(), dd_all.size());
}
