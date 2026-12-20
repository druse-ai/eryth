// Appended to kernels.metal (build.sh): the prefill's indexer keys, and the instantiations of the kernels that use
// rotary positions for contexts with images (MROPE: ROPE_POS in kernels.metal, docs/vision.md).
// indexer keys of the chunk: raw keys, then the block summaries completed in it
kernel void idx_keys_p(device const bfloat* iraw [[buffer(0)]], device bfloat* IK [[buffer(1)]], constant StepP& P [[buffer(2)]],
                       uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const int pos = P.pos0 + (int)t;
  for (int j = 0; j < 4; ++j) IK[(ulong)pos * IHD + lane + 32 * j] = iraw[t * ((IH + 1) * IHD) + IH * IHD + lane + 32 * j];
}
kernel void idx_bk_p(device const bfloat* IK [[buffer(0)]], device bkt* BK [[buffer(1)]], device const float* ikn [[buffer(2)]],
                     device const float* invf [[buffer(3)]], constant StepP& P [[buffer(4)]] ROPE_ARGS(5, 6),
                     uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const int b = P.pos0 / CR + (int)tg;
#if BK8
  threadgroup float q8tmp[128];
#endif
  float x[4];
  for (int j = 0; j < 4; ++j) {
    float a = 0.f;
    for (int i = 0; i < CR; ++i) a += float(IK[(ulong)(b * CR + i) * IHD + lane + 32 * j]);
    x[j] = rb(a / float(CR));
  }
  norm_rope<4>(x, ikn, ROPE_POS(b * CR), invf, lane);
#if BK8
  q8_store<4>(BK + (ulong)b * BKROW, x, lane, q8tmp);
#else
  for (int j = 0; j < 4; ++j) BK[(ulong)b * IHD + lane + 32 * j] = bfloat(x[j]);
#endif
}
#if MROPE  // compiled with NAXONLY, so into a library with nothing else of the engine's kernels
#define IPM(NT) template [[host_name("attn_prep_m_" #NT)]] kernel void attn_prep<NT>(PREP_ARGS);
IPM(0) IPM(1) IPM(2) IPM(3) IPM(4) IPM(5) IPM(6) IPM(7) IPM(8)
#endif
