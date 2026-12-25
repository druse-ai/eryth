// Breeze TTS 2 Metal codec driver:
// - Streaming Qwen3TTSTokenizerV2 decoder (1 command buffer per audio chunk, SnakeBeta fused into pad/conv1d)
// - Mimi reference audio encoder (1 command buffer per unseen reference clip, exact FP32)
#include "breeze.h"

namespace {

struct CdRvqP   { uint32_t T, nq, nsem, cbsize, vqdim, cbdim; };
struct CdPadP   { uint32_t L, C, left_pad, right_pad, use_hist, pad_mode, apply_snake; };
struct CdConvP  { uint32_t L_out, in_c, out_c, k, stride, dilation, add_res, apply_snake; };
struct CdConvTP { uint32_t L_in, in_c, out_c, stride, taps; };
struct CdDwP    { uint32_t L, C, k; };
struct CdLinP   { uint32_t M, N, K, has_bias, act_mode; };
struct CdNormP  { uint32_t C; float eps; uint32_t is_layernorm; };
struct CdRopeP  { uint32_t T, nh, nkv, hd, pos0, ring_size, use_ring, fused_qkv; };
struct CdAttnP  { uint32_t T, nh, nkv, hd, pos0, win, ring_size, use_ring, fused_qkv; float scale; };
struct CeRvqP   { uint32_t T, cbsize, vqdim, nq_out, out_cb, q_idx, subtract; };

int mimi_extra_pad(int len, int ksize, int stride, int pad_total) {
  double nframes = std::max(len + pad_total - ksize, 0) / (double)stride + 1.0;
  int ideal = ((int)ceil(nframes) - 1) * stride + ksize - pad_total;
  return std::max(0, ideal - len);
}

} // namespace

// ------------------------------------------------------------------ Streaming Qwen3-TTS Codec Decoder
void Breeze::codec_streaming_step(const int32_t* codes_t16, int n_frames, std::vector<float>& out_pcm) {
  if (n_frames <= 0) return;
  if (n_frames > max_chunk) {
    for (int i = 0; i < n_frames; i += max_chunk) {
      int n = std::min(max_chunk, n_frames - i);
      codec_streaming_step(codes_t16 + (size_t)i * S.num_codebooks, n, out_pcm);
    }
    return;
  }

  memcpy(cd_codes.contents, codes_t16, (size_t)n_frames * S.num_codebooks * 4);
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];

  auto go2d = [&](const char* k, uint32_t gx, uint32_t gy, uint32_t tx, uint32_t ty) {
    uint32_t bx = std::max<uint32_t>(1, std::min<uint32_t>(gx, tx));
    uint32_t by = std::max<uint32_t>(1, std::min<uint32_t>(gy, std::max<uint32_t>(ty, 256 / bx)));
    [en setComputePipelineState:pso(k, true)];
    [en dispatchThreads:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(bx, by, 1)];
  };
  auto gotg = [&](const char* k, MTLSize grid, MTLSize tg) {
    [en setComputePipelineState:pso(k, true)];
    [en dispatchThreadgroups:grid threadsPerThreadgroup:tg];
  };

  auto run_lin_off = [&](id<MTLBuffer> A, id<MTLBuffer> W, id<MTLBuffer> bias, id<MTLBuffer> C, size_t coff,
                         int M, int N, int K, bool has_bias, uint32_t act = 0) {
    CdLinP lp{(uint32_t)M, (uint32_t)N, (uint32_t)K, has_bias ? 1u : 0u, act};
    [en setBuffer:A offset:0 atIndex:0];
    [en setBuffer:W offset:0 atIndex:1];
    [en setBuffer:(bias ? bias : A) offset:0 atIndex:2];
    [en setBuffer:C offset:coff atIndex:3];
    [en setBytes:&lp length:sizeof(lp) atIndex:4];
    if (M <= 8 && (K % 16) == 0) {
      gotg("cd_f16_mv", MTLSizeMake((N + 3) / 4, 1, 1), MTLSizeMake(64, 1, 1));
    } else {
      gotg("cd_f16_linear", MTLSizeMake((N + 63) / 64, (M + 31) / 32, 1), MTLSizeMake(128, 1, 1));
    }
  };
  auto run_lin = [&](id<MTLBuffer> A, id<MTLBuffer> W, id<MTLBuffer> bias, id<MTLBuffer> C,
                     int M, int N, int K, bool has_bias, uint32_t act = 0) {
    run_lin_off(A, W, bias, C, 0, M, N, K, has_bias, act);
  };

  auto run_norm = [&](id<MTLBuffer> X, id<MTLBuffer> W, id<MTLBuffer> B, id<MTLBuffer> Y,
                      int rows, int C, float eps, bool is_ln) {
    CdNormP np{(uint32_t)C, eps, is_ln ? 1u : 0u};
    [en setBuffer:X offset:0 atIndex:0];
    [en setBuffer:W offset:0 atIndex:1];
    [en setBuffer:(B ? B : W) offset:0 atIndex:2];
    [en setBuffer:Y offset:0 atIndex:3];
    [en setBytes:&np length:sizeof(np) atIndex:4];
    gotg("cd_norm", MTLSizeMake(rows, 1, 1), MTLSizeMake(256, 1, 1));
  };

  // Streaming CausalConv1d with optional fused SnakeBeta (into pad_input when pad>0, or conv1d_gemm when k==1).
  auto run_sconv = [&](id<MTLBuffer> X, id<MTLBuffer> hist, id<MTLBuffer> pad_tmp,
                       const CdConv& cv, id<MTLBuffer> Y, int L, bool add_res,
                       const CdSnake* snake = nullptr, bool direct_f32 = false) {
    const int pad = (cv.k - 1) * cv.dilation;
    id<MTLBuffer> src = X;
    bool snake_in_conv = false;
    if (pad > 0) {
      CdPadP pp{(uint32_t)L, (uint32_t)cv.in_c, (uint32_t)pad, 0u, 1u, 0u, snake ? 1u : 0u};
      [en setBuffer:hist offset:0 atIndex:0];
      [en setBuffer:X offset:0 atIndex:1];
      [en setBuffer:pad_tmp offset:0 atIndex:2];
      [en setBuffer:(snake ? snake->alpha_f32 : X) offset:0 atIndex:3];
      [en setBuffer:(snake ? snake->inv_beta_f32 : X) offset:0 atIndex:4];
      [en setBytes:&pp length:sizeof(pp) atIndex:5];
      go2d("cd_pad_input", cv.in_c, pad + L, std::min(cv.in_c, 64), 1);

      uint32_t lu = (uint32_t)L, cu = (uint32_t)cv.in_c, pu = (uint32_t)pad;
      [en setBuffer:pad_tmp offset:0 atIndex:0];
      [en setBuffer:hist offset:0 atIndex:1];
      [en setBytes:&lu length:4 atIndex:2];
      [en setBytes:&cu length:4 atIndex:3];
      [en setBytes:&pu length:4 atIndex:4];
      go2d("cd_save_hist", cu, pu, std::min<uint32_t>(cu, 64), 1);
      src = pad_tmp;
    } else if (snake) {
      snake_in_conv = true;
    }
    CdConvP cp{(uint32_t)L, (uint32_t)cv.in_c, (uint32_t)cv.out_c, (uint32_t)cv.k,
               (uint32_t)cv.stride, (uint32_t)cv.dilation, add_res ? 1u : 0u, snake_in_conv ? 1u : 0u};
    [en setBuffer:src offset:0 atIndex:0];
    [en setBuffer:cv.w_f16 offset:0 atIndex:1];
    [en setBuffer:cv.b_f32 offset:0 atIndex:2];
    [en setBuffer:Y offset:0 atIndex:3];
    [en setBytes:&cp length:sizeof(cp) atIndex:4];
    if (direct_f32) {
      go2d("cd_conv1d_direct_f32", cv.out_c, L, std::min(cv.out_c, 64), std::min(L, 4));
    } else {
      [en setBuffer:(snake_in_conv ? snake->alpha_f32 : src) offset:0 atIndex:5];
      [en setBuffer:(snake_in_conv ? snake->inv_beta_f32 : src) offset:0 atIndex:6];
      gotg("cd_conv1d_gemm", MTLSizeMake((cv.out_c + 63) / 64, (L + 31) / 32, 1), MTLSizeMake(128, 1, 1));
    }
  };

  auto run_sconvt = [&](id<MTLBuffer> X, id<MTLBuffer> prev1, id<MTLBuffer> pad_tmp,
                        const CdConvT& cv, id<MTLBuffer> Y, int L_in, const CdSnake* snake = nullptr) {
    id<MTLBuffer> src = X;
    if (cv.taps > 1) {
      int pad = cv.taps - 1;
      CdPadP pp{(uint32_t)L_in, (uint32_t)cv.in_c, (uint32_t)pad, 0u, 1u, 0u, snake ? 1u : 0u};
      [en setBuffer:prev1 offset:0 atIndex:0];
      [en setBuffer:X offset:0 atIndex:1];
      [en setBuffer:pad_tmp offset:0 atIndex:2];
      [en setBuffer:(snake ? snake->alpha_f32 : X) offset:0 atIndex:3];
      [en setBuffer:(snake ? snake->inv_beta_f32 : X) offset:0 atIndex:4];
      [en setBytes:&pp length:sizeof(pp) atIndex:5];
      go2d("cd_pad_input", cv.in_c, pad + L_in, std::min(cv.in_c, 64), 1);

      uint32_t lu = (uint32_t)L_in, cu = (uint32_t)cv.in_c, pu = (uint32_t)pad;
      [en setBuffer:pad_tmp offset:0 atIndex:0];
      [en setBuffer:prev1 offset:0 atIndex:1];
      [en setBytes:&lu length:4 atIndex:2];
      [en setBytes:&cu length:4 atIndex:3];
      [en setBytes:&pu length:4 atIndex:4];
      go2d("cd_save_hist", cu, pu, std::min<uint32_t>(cu, 64), 1);
      src = pad_tmp;
    }
    CdConvTP cp{(uint32_t)L_in, (uint32_t)cv.in_c, (uint32_t)cv.out_c, (uint32_t)cv.stride, (uint32_t)cv.taps};
    [en setBuffer:src offset:0 atIndex:0];
    [en setBuffer:cv.w_f16 offset:0 atIndex:1];
    [en setBuffer:cv.b_f32 offset:0 atIndex:2];
    [en setBuffer:Y offset:0 atIndex:3];
    [en setBytes:&cp length:sizeof(cp) atIndex:4];
    gotg("cd_convt1d_gemm", MTLSizeMake((cv.out_c + 63) / 64, (L_in + 31) / 32, cv.stride), MTLSizeMake(128, 1, 1));
  };

  // 1. SplitRVQ decode -> cd_a [T, 512]
  int T = n_frames;
  {
    CdRvqP rp{(uint32_t)T, (uint32_t)S.cd_nq, (uint32_t)S.cd_nsem,
              (uint32_t)S.cd_cbsize, (uint32_t)S.cd_vqdim, (uint32_t)S.cd_cbdim};
    [en setBuffer:cd_codes offset:0 atIndex:0];
    [en setBuffer:cd_rvq_first.emb_f32 offset:0 atIndex:1];
    [en setBuffer:cd_rvq_first.proj_f16 offset:0 atIndex:2];
    [en setBuffer:cd_rvq_rest.emb_f32 offset:0 atIndex:3];
    [en setBuffer:cd_rvq_rest.proj_f16 offset:0 atIndex:4];
    [en setBuffer:cd_a offset:0 atIndex:5];
    [en setBytes:&rp length:sizeof(rp) atIndex:6];
    go2d("cd_rvq_decode", S.cd_cbdim, T, 64, 1);
  }

  // 2. pre_conv (512 -> 1024, k=3): cd_a -> cd_b
  run_sconv(cd_a, cstate.pre_conv_hist, cd_c, cd_pre_conv, cd_b, T, false);

  // 3. pre_transformer: input_proj -> 8 layers (sliding 72) -> norm -> output_proj
  run_lin(cd_b, cd_tf_in_w, cd_tf_in_b, cd_a, T, S.cd_tf_h, S.cd_latent, true);
  {
    const int qd = S.cd_tf_nqh * S.cd_tf_hd, kvd = S.cd_tf_nkv * S.cd_tf_hd;
    const size_t q_off = 0, k_off = (size_t)T * qd * 4, v_off = k_off + (size_t)T * kvd * 4;
    for (int i = 0; i < S.cd_tf_nl; ++i) {
      const auto& l = cd_tf_L[i];
      run_norm(cd_a, l.in_norm, nil, cd_b, T, S.cd_tf_h, (float)S.cd_tf_eps, false);
      run_lin_off(cd_b, l.q_f16, nil, cd_c, q_off, T, qd, S.cd_tf_h, false);
      run_lin_off(cd_b, l.k_f16, nil, cd_c, k_off, T, kvd, S.cd_tf_h, false);
      run_lin_off(cd_b, l.v_f16, nil, cd_c, v_off, T, kvd, S.cd_tf_h, false);

      CdRopeP rp{(uint32_t)T, (uint32_t)S.cd_tf_nqh, (uint32_t)S.cd_tf_nkv, (uint32_t)S.cd_tf_hd,
                 (uint32_t)cstate.tf_pos, (uint32_t)S.cd_tf_win, 1u, 0u};
      [en setBuffer:cd_c offset:q_off atIndex:0];
      [en setBuffer:cd_c offset:k_off atIndex:1];
      [en setBuffer:cd_c offset:v_off atIndex:2];
      [en setBuffer:rope_cd offset:0 atIndex:3];
      [en setBuffer:cstate.tf_K[i] offset:0 atIndex:4];
      [en setBuffer:cstate.tf_V[i] offset:0 atIndex:5];
      [en setBytes:&rp length:sizeof(rp) atIndex:6];
      gotg("cd_tf_rope_kv", MTLSizeMake(S.cd_tf_nqh + S.cd_tf_nkv, T, 1), MTLSizeMake(S.cd_tf_hd / 2, 1, 1));

      CdAttnP ap{(uint32_t)T, (uint32_t)S.cd_tf_nqh, (uint32_t)S.cd_tf_nkv, (uint32_t)S.cd_tf_hd,
                 (uint32_t)cstate.tf_pos, (uint32_t)S.cd_tf_win, (uint32_t)S.cd_tf_win, 1u, 0u,
                 1.0f / sqrtf((float)S.cd_tf_hd)};
      [en setBuffer:cd_c offset:q_off atIndex:0];
      [en setBuffer:cstate.tf_K[i] offset:0 atIndex:1];
      [en setBuffer:cstate.tf_V[i] offset:0 atIndex:2];
      [en setBuffer:cd_d offset:0 atIndex:3];
      [en setBytes:&ap length:sizeof(ap) atIndex:4];
      gotg("cd_tf_attn", MTLSizeMake(S.cd_tf_nqh, T, 1), MTLSizeMake(32, 1, 1));

      run_lin(cd_d, l.o_f16, nil, cd_b, T, S.cd_tf_h, qd, false);
      uint32_t lu = (uint32_t)T, cu = (uint32_t)S.cd_tf_h;
      [en setBuffer:cd_a offset:0 atIndex:0];
      [en setBuffer:cd_b offset:0 atIndex:1];
      [en setBuffer:l.ls_attn offset:0 atIndex:2];
      [en setBytes:&lu length:4 atIndex:3];
      [en setBytes:&cu length:4 atIndex:4];
      go2d("cd_layerscale_add", cu, lu, 64, 1);

      run_norm(cd_a, l.post_norm, nil, cd_b, T, S.cd_tf_h, (float)S.cd_tf_eps, false);
      size_t u_off = (size_t)T * S.cd_tf_ff * 4;
      run_lin_off(cd_b, l.gate_f16, nil, cd_c, 0, T, S.cd_tf_ff, S.cd_tf_h, false);
      run_lin_off(cd_b, l.up_f16, nil, cd_c, u_off, T, S.cd_tf_ff, S.cd_tf_h, false);
      uint32_t cnt = (uint32_t)(T * S.cd_tf_ff);
      [en setBuffer:cd_c offset:0 atIndex:0];
      [en setBuffer:cd_c offset:u_off atIndex:1];
      [en setBytes:&cnt length:4 atIndex:2];
      [en setComputePipelineState:pso("cd_silu_mul", true)];
      [en dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(cnt, 256), 1, 1)];
      run_lin(cd_c, l.down_f16, nil, cd_b, T, S.cd_tf_h, S.cd_tf_ff, false);
      [en setBuffer:cd_a offset:0 atIndex:0];
      [en setBuffer:cd_b offset:0 atIndex:1];
      [en setBuffer:l.ls_mlp offset:0 atIndex:2];
      [en setBytes:&lu length:4 atIndex:3];
      [en setBytes:&cu length:4 atIndex:4];
      go2d("cd_layerscale_add", cu, lu, 64, 1);
    }
    cstate.tf_pos += T;
  }
  run_norm(cd_a, cd_tf_norm, nil, cd_b, T, S.cd_tf_h, (float)S.cd_tf_eps, false);
  run_lin(cd_b, cd_tf_out_w, cd_tf_out_b, cd_a, T, S.cd_latent, S.cd_tf_h, true);

  // 4. Upsampling blocks (2x ConvTranspose + ConvNeXt): T -> 2T -> 4T
  int L = T;
  for (size_t i = 0; i < cd_up_convt.size(); ++i) {
    run_sconvt(cd_a, nil, cd_c, cd_up_convt[i], cd_b, L);
    L *= cd_up_convt[i].stride;
    const auto& cn = cd_up_cnext[i];
    CdPadP pp{(uint32_t)L, (uint32_t)cn.dim, 6u, 0u, 1u, 0u, 0u};
    [en setBuffer:cstate.up_dw_hist[i] offset:0 atIndex:0];
    [en setBuffer:cd_b offset:0 atIndex:1];
    [en setBuffer:cd_c offset:0 atIndex:2];
    [en setBuffer:cd_b offset:0 atIndex:3];
    [en setBuffer:cd_b offset:0 atIndex:4];
    [en setBytes:&pp length:sizeof(pp) atIndex:5];
    go2d("cd_pad_input", cn.dim, 6 + L, 64, 1);
    uint32_t lu = (uint32_t)L, cu = (uint32_t)cn.dim, pu = 6u;
    [en setBuffer:cd_c offset:0 atIndex:0];
    [en setBuffer:cstate.up_dw_hist[i] offset:0 atIndex:1];
    [en setBytes:&lu length:4 atIndex:2];
    [en setBytes:&cu length:4 atIndex:3];
    [en setBytes:&pu length:4 atIndex:4];
    go2d("cd_save_hist", cu, pu, 64, 1);

    CdDwP dwp{(uint32_t)L, (uint32_t)cn.dim, 7u};
    [en setBuffer:cd_c offset:0 atIndex:0];
    [en setBuffer:cn.dw.w_f16 offset:0 atIndex:1];
    [en setBuffer:cn.dw.b_f32 offset:0 atIndex:2];
    [en setBuffer:cd_d offset:0 atIndex:3];
    [en setBytes:&dwp length:sizeof(dwp) atIndex:4];
    go2d("cd_dwconv1d", cn.dim, L, 64, 1);

    run_norm(cd_d, cn.ln_w, cn.ln_b, cd_a, L, cn.dim, 1e-6f, true);
    run_lin(cd_a, cn.pw1_w, cn.pw1_b, cd_c, L, 4 * cn.dim, cn.dim, true, 1);
    run_lin(cd_c, cn.pw2_w, cn.pw2_b, cd_d, L, cn.dim, 4 * cn.dim, true, 0);
    [en setBuffer:cd_b offset:0 atIndex:0];
    [en setBuffer:cd_d offset:0 atIndex:1];
    [en setBuffer:cn.gamma offset:0 atIndex:2];
    [en setBytes:&lu length:4 atIndex:3];
    [en setBytes:&cu length:4 atIndex:4];
    go2d("cd_layerscale_add", cu, lu, 64, 1);
    std::swap(cd_a, cd_b);
  }

  // 5. SEANet decoder (SnakeBeta 100% fused into pad_input & k=1 conv1d_gemm -> 0 separate SnakeBeta dispatches!)
  run_sconv(cd_a, cstate.init_conv_hist, cd_c, cd_init_conv, cd_b, L, false);
  std::swap(cd_a, cd_b);

  for (size_t i = 0; i < cd_blocks.size(); ++i) {
    const auto& blk = cd_blocks[i];
    // Fused SnakeBeta(blk.act) + pad + ConvTranspose1d: cd_a -> cd_b, then swap to cd_a
    run_sconvt(cd_a, cstate.dec_up_prev[i], cd_c, blk.up, cd_b, L, &blk.act);
    std::swap(cd_a, cd_b);
    L *= blk.up.stride;
    // 3 ResidualUnits: cd_a += conv2(act2(conv1(act1(cd_a))))
    for (int u = 0; u < 3; ++u) {
      const auto& ru = blk.res[u];
      run_sconv(cd_a, cstate.res_hist[i][u], cd_c, ru.conv1, cd_d, L, false, &ru.act1);
      run_sconv(cd_d, nil, cd_c, ru.conv2, cd_a, L, true, &ru.act2);
    }
  }

  // Output SnakeBeta fused into out_conv pad_input -> final conv (96 -> 1, k=7, direct f32) -> clamp [-1, 1]
  run_sconv(cd_a, cstate.out_conv_hist, cd_c, cd_out_conv, cd_d, L, false, &cd_out_snake, true);
  {
    uint32_t cnt = (uint32_t)L;
    [en setBuffer:cd_d offset:0 atIndex:0];
    [en setBuffer:cd_wav offset:0 atIndex:1];
    [en setBytes:&cnt length:4 atIndex:2];
    [en setComputePipelineState:pso("cd_clamp_wav", true)];
    [en dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  [en endEncoding];
  [cb commit];
  wait_ok(cb, "codec_streaming_step");

  size_t old_n = out_pcm.size();
  out_pcm.resize(old_n + (size_t)L);
  memcpy(out_pcm.data() + old_n, cd_wav.contents, (size_t)L * 4);
}

// ------------------------------------------------------------------ Mimi Reference Audio Encoder
// frames encode_mimi_ref makes of n samples: every strided convolution rounds up
long long Breeze::ref_frames(size_t n) const {
  long long hop = S.ce_downsample_stride;
  for (int r : S.ce_ratios) hop *= r;
  return ((long long)n + hop - 1) / hop;
}

std::vector<int32_t> Breeze::encode_mimi_ref(const std::vector<float>& pcm_24k) {
  if (pcm_24k.empty()) return {};
  const int L0 = (int)pcm_24k.size();

  id<MTLBuffer> cur = mk((size_t)L0 * 4, true);
  memcpy(cur.contents, pcm_24k.data(), (size_t)L0 * 4);

  id<MTLCommandBuffer> cb = [queue commandBuffer];
  id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];

  auto go2d = [&](const char* k, uint32_t gx, uint32_t gy, uint32_t tx, uint32_t ty) {
    uint32_t bx = std::max<uint32_t>(1, std::min<uint32_t>(gx, tx));
    uint32_t by = std::max<uint32_t>(1, std::min<uint32_t>(gy, std::max<uint32_t>(ty, 256 / bx)));
    [en setComputePipelineState:pso(k, true)];
    [en dispatchThreads:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(bx, by, 1)];
  };
  auto gotg = [&](const char* k, MTLSize grid, MTLSize tg) {
    [en setComputePipelineState:pso(k, true)];
    [en dispatchThreadgroups:grid threadsPerThreadgroup:tg];
  };
  auto run_elu = [&](id<MTLBuffer> X, id<MTLBuffer> Y, uint32_t cnt) {
    [en setBuffer:X offset:0 atIndex:0];
    [en setBuffer:Y offset:0 atIndex:1];
    [en setBytes:&cnt length:4 atIndex:2];
    [en setComputePipelineState:pso("cd_elu", true)];
    [en dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  };

  std::vector<id<MTLBuffer>> keep;
  keep.push_back(cur);
  auto alloc_tmp = [&](size_t bytes, bool shared = false) {
    id<MTLBuffer> b = mk(bytes, shared);
    keep.push_back(b);
    return b;
  };

  auto run_bconv = [&](id<MTLBuffer> X, int L, const CdConv& cv, int pad_mode,
                       id<MTLBuffer> Y_out, bool add_res, bool direct_f32 = false) -> int {
    int eff_k = (cv.k - 1) * cv.dilation + 1;
    int pad_tot = eff_k - cv.stride;
    int extra = mimi_extra_pad(L, eff_k, cv.stride, pad_tot);
    int L_out = (L + pad_tot + extra - eff_k) / cv.stride + 1;
    id<MTLBuffer> src = X;
    if (pad_tot > 0 || extra > 0) {
      id<MTLBuffer> pb = alloc_tmp((size_t)(L + pad_tot + extra) * cv.in_c * 4);
      CdPadP pp{(uint32_t)L, (uint32_t)cv.in_c, (uint32_t)pad_tot, (uint32_t)extra, 0u, (uint32_t)pad_mode, 0u};
      [en setBuffer:X offset:0 atIndex:0];
      [en setBuffer:X offset:0 atIndex:1];
      [en setBuffer:pb offset:0 atIndex:2];
      [en setBuffer:X offset:0 atIndex:3];
      [en setBuffer:X offset:0 atIndex:4];
      [en setBytes:&pp length:sizeof(pp) atIndex:5];
      go2d("cd_pad_input", cv.in_c, L + pad_tot + extra, std::min(cv.in_c, 64), 1);
      src = pb;
    }
    CdConvP cp{(uint32_t)L_out, (uint32_t)cv.in_c, (uint32_t)cv.out_c, (uint32_t)cv.k,
               (uint32_t)cv.stride, (uint32_t)cv.dilation, add_res ? 1u : 0u, 0u};
    [en setBuffer:src offset:0 atIndex:0];
    [en setBuffer:cv.w_f16 offset:0 atIndex:1];
    [en setBuffer:cv.b_f32 offset:0 atIndex:2];
    [en setBuffer:Y_out offset:0 atIndex:3];
    [en setBytes:&cp length:sizeof(cp) atIndex:4];
    if (direct_f32) {
      go2d("cd_conv1d_direct_f32", cv.out_c, L_out, std::min(cv.out_c, 64), std::min(L_out, 4));
    } else {
      [en setBuffer:src offset:0 atIndex:5];
      [en setBuffer:src offset:0 atIndex:6];
      gotg("cd_conv1d_gemm", MTLSizeMake((cv.out_c + 63) / 64, (L_out + 31) / 32, 1), MTLSizeMake(128, 1, 1));
    }
    return L_out;
  };

  int L = L0;
  {
    id<MTLBuffer> nxt = alloc_tmp((size_t)L * ce_init_conv.out_c * 4);
    L = run_bconv(cur, L, ce_init_conv, 0, nxt, false, true);
    cur = nxt;
  }

  for (size_t i = 0; i < ce_stages.size(); ++i) {
    const auto& stg = ce_stages[i];
    int dim = stg.res.c1.in_c, hid = stg.res.c1.out_c;
    id<MTLBuffer> t1 = alloc_tmp((size_t)L * dim * 4);
    id<MTLBuffer> t2 = alloc_tmp((size_t)L * hid * 4);
    run_elu(cur, t1, (uint32_t)(L * dim));
    run_bconv(t1, L, stg.res.c1, 0, t2, false, true);
    run_elu(t2, t2, (uint32_t)(L * hid));
    run_bconv(t2, L, stg.res.c2, 0, cur, true, true);

    run_elu(cur, t1, (uint32_t)(L * dim));
    int eff_k = stg.down.k, pad_tot = eff_k - stg.down.stride;
    int extra = mimi_extra_pad(L, eff_k, stg.down.stride, pad_tot);
    int L_next = (L + pad_tot + extra - eff_k) / stg.down.stride + 1;
    id<MTLBuffer> nxt = alloc_tmp((size_t)L_next * stg.down.out_c * 4);
    L = run_bconv(t1, L, stg.down, 0, nxt, false, true);
    cur = nxt;
  }

  {
    int in_c = ce_final_conv.in_c;
    id<MTLBuffer> t1 = alloc_tmp((size_t)L * in_c * 4);
    id<MTLBuffer> nxt = alloc_tmp((size_t)L * ce_final_conv.out_c * 4);
    run_elu(cur, t1, (uint32_t)(L * in_c));
    L = run_bconv(t1, L, ce_final_conv, 0, nxt, false, true);
    cur = nxt;
  }

  {
    id<MTLBuffer> tb = alloc_tmp((size_t)L * S.ce_h * 4);
    id<MTLBuffer> tqkv = alloc_tmp((size_t)L * 3 * S.ce_h * 4);
    id<MTLBuffer> tkc = alloc_tmp((size_t)S.ce_nh * L * S.ce_hd * 4);
    id<MTLBuffer> tvc = alloc_tmp((size_t)S.ce_nh * L * S.ce_hd * 4);
    id<MTLBuffer> to = alloc_tmp((size_t)L * S.ce_h * 4);
    id<MTLBuffer> tmlp = alloc_tmp((size_t)L * S.ce_ff * 4);

    auto run_lin = [&](id<MTLBuffer> A, id<MTLBuffer> W, id<MTLBuffer> C, int M, int N, int K, uint32_t act = 0) {
      CdLinP lp{(uint32_t)M, (uint32_t)N, (uint32_t)K, 0u, act};
      [en setBuffer:A offset:0 atIndex:0];
      [en setBuffer:W offset:0 atIndex:1];
      [en setBuffer:C offset:0 atIndex:2];
      [en setBytes:&lp length:sizeof(lp) atIndex:3];
      go2d("ce_f32_linear", N, M, 64, 4);
    };
    auto run_ln = [&](id<MTLBuffer> X, id<MTLBuffer> W, id<MTLBuffer> B, id<MTLBuffer> Y) {
      CdNormP np{(uint32_t)S.ce_h, (float)S.ce_eps, 1u};
      [en setBuffer:X offset:0 atIndex:0];
      [en setBuffer:W offset:0 atIndex:1];
      [en setBuffer:B offset:0 atIndex:2];
      [en setBuffer:Y offset:0 atIndex:3];
      [en setBytes:&np length:sizeof(np) atIndex:4];
      gotg("cd_norm", MTLSizeMake(L, 1, 1), MTLSizeMake(256, 1, 1));
    };

    for (int i = 0; i < S.ce_nl; ++i) {
      const auto& l = ce_tf_L[i];
      run_ln(cur, l.ln1_w, l.ln1_b, tb);
      run_lin(tb, l.qkv_w, tqkv, L, 3 * S.ce_h, S.ce_h);

      CdRopeP rp{(uint32_t)L, (uint32_t)S.ce_nh, (uint32_t)S.ce_nh, (uint32_t)S.ce_hd, 0u, (uint32_t)L, 0u, 1u};
      [en setBuffer:tqkv offset:0 atIndex:0];
      [en setBuffer:tqkv offset:0 atIndex:1];
      [en setBuffer:tqkv offset:0 atIndex:2];
      [en setBuffer:rope_ce offset:0 atIndex:3];
      [en setBuffer:tkc offset:0 atIndex:4];
      [en setBuffer:tvc offset:0 atIndex:5];
      [en setBytes:&rp length:sizeof(rp) atIndex:6];
      gotg("cd_tf_rope_kv", MTLSizeMake(2 * S.ce_nh, L, 1), MTLSizeMake(S.ce_hd / 2, 1, 1));

      CdAttnP ap{(uint32_t)L, (uint32_t)S.ce_nh, (uint32_t)S.ce_nh, (uint32_t)S.ce_hd, 0u,
                 (uint32_t)L, (uint32_t)L, 0u, 1u, 1.0f / sqrtf((float)S.ce_hd)};
      [en setBuffer:tqkv offset:0 atIndex:0];
      [en setBuffer:tkc offset:0 atIndex:1];
      [en setBuffer:tvc offset:0 atIndex:2];
      [en setBuffer:to offset:0 atIndex:3];
      [en setBytes:&ap length:sizeof(ap) atIndex:4];
      gotg("cd_tf_attn", MTLSizeMake(S.ce_nh, L, 1), MTLSizeMake(32, 1, 1));

      run_lin(to, l.o_w, tb, L, S.ce_h, S.ce_h);
      uint32_t lu = (uint32_t)L, cu = (uint32_t)S.ce_h;
      [en setBuffer:cur offset:0 atIndex:0];
      [en setBuffer:tb offset:0 atIndex:1];
      [en setBuffer:l.ls1 offset:0 atIndex:2];
      [en setBytes:&lu length:4 atIndex:3];
      [en setBytes:&cu length:4 atIndex:4];
      go2d("cd_layerscale_add", cu, lu, 64, 1);

      run_ln(cur, l.ln2_w, l.ln2_b, tb);
      run_lin(tb, l.fc1_w, tmlp, L, S.ce_ff, S.ce_h, 2);
      run_lin(tmlp, l.fc2_w, tb, L, S.ce_h, S.ce_ff);
      [en setBuffer:cur offset:0 atIndex:0];
      [en setBuffer:tb offset:0 atIndex:1];
      [en setBuffer:l.ls2 offset:0 atIndex:2];
      [en setBytes:&lu length:4 atIndex:3];
      [en setBytes:&cu length:4 atIndex:4];
      go2d("cd_layerscale_add", cu, lu, 64, 1);
    }
  }

  {
    int eff_k = ce_downsample.k, pad_tot = eff_k - ce_downsample.stride;
    int extra = mimi_extra_pad(L, eff_k, ce_downsample.stride, pad_tot);
    int L_out = (L + pad_tot + extra - eff_k) / ce_downsample.stride + 1;
    id<MTLBuffer> nxt = alloc_tmp((size_t)L_out * S.ce_h * 4);
    L = run_bconv(cur, L, ce_downsample, 1 /* edge */, nxt, false, true);
    cur = nxt;
  }

  id<MTLBuffer> res_sem = alloc_tmp((size_t)L * S.ce_cbdim * 4);
  id<MTLBuffer> res_aco = alloc_tmp((size_t)L * S.ce_cbdim * 4);
  id<MTLBuffer> out_codes = alloc_tmp((size_t)L * S.ce_nq * 4, true);
  {
    uint32_t tu = (uint32_t)L, inc = (uint32_t)S.ce_h, outc = (uint32_t)S.ce_cbdim;
    [en setBuffer:cur offset:0 atIndex:0];
    [en setBuffer:ce_rvq_first_in offset:0 atIndex:1];
    [en setBuffer:res_sem offset:0 atIndex:2];
    [en setBytes:&tu length:4 atIndex:3];
    [en setBytes:&inc length:4 atIndex:4];
    [en setBytes:&outc length:4 atIndex:5];
    go2d("ce_proj_f32", outc, tu, 64, 1);

    [en setBuffer:cur offset:0 atIndex:0];
    [en setBuffer:ce_rvq_rest_in offset:0 atIndex:1];
    [en setBuffer:res_aco offset:0 atIndex:2];
    [en setBytes:&tu length:4 atIndex:3];
    [en setBytes:&inc length:4 atIndex:4];
    [en setBytes:&outc length:4 atIndex:5];
    go2d("ce_proj_f32", outc, tu, 64, 1);

    CeRvqP rp0{(uint32_t)L, (uint32_t)S.ce_cbsize, (uint32_t)S.ce_cbdim, (uint32_t)S.ce_nq, 0u, 0u, 0u};
    [en setBuffer:res_sem offset:0 atIndex:0];
    [en setBuffer:ce_rvq_emb offset:0 atIndex:1];
    [en setBuffer:ce_rvq_c2 offset:0 atIndex:2];
    [en setBuffer:out_codes offset:0 atIndex:3];
    [en setBytes:&rp0 length:sizeof(rp0) atIndex:4];
    gotg("ce_rvq_step", MTLSizeMake(L, 1, 1), MTLSizeMake(256, 1, 1));

    for (int q = 1; q < S.ce_nq; ++q) {
      CeRvqP rpq{(uint32_t)L, (uint32_t)S.ce_cbsize, (uint32_t)S.ce_cbdim, (uint32_t)S.ce_nq,
                 (uint32_t)q, (uint32_t)q, (q + 1 < S.ce_nq) ? 1u : 0u};
      [en setBuffer:res_aco offset:0 atIndex:0];
      [en setBuffer:ce_rvq_emb offset:0 atIndex:1];
      [en setBuffer:ce_rvq_c2 offset:0 atIndex:2];
      [en setBuffer:out_codes offset:0 atIndex:3];
      [en setBytes:&rpq length:sizeof(rpq) atIndex:4];
      gotg("ce_rvq_step", MTLSizeMake(L, 1, 1), MTLSizeMake(256, 1, 1));
    }
  }

  [en endEncoding];
  [cb commit];
  wait_ok(cb, "encode_mimi_ref");

  std::vector<int32_t> codes((size_t)L * S.ce_nq);
  memcpy(codes.data(), out_codes.contents, codes.size() * 4);
  return codes;
}
