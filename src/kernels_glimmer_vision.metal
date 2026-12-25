// Muse Glimmer's vision tower (docs/glimmer-vision.md): what differs from the tower in kernels_vision.metal, which
// build.sh puts in front of this file. Compiled when the first image arrives (src/glimmer_vision.mm).
// Macros besides that file's: EPS, the text model's rms_norm_eps.
#pragma METAL fp contract(off)

// Quantized weights -> the bf16 matrix they stand for, one group of 32 per thread (packed_quant_config.json).
// int4: q * scale + min, the low nibble first
kernel void gv_dq4(device const uchar* W [[buffer(0)]], device const half* S [[buffer(1)]], device const half* M [[buffer(2)]],
                   device bfloat* O [[buffer(3)]], uint g [[thread_position_in_grid]]) {
  const float s = float(S[g]), m = float(M[g]);
  for (uint j = 0; j < 16; ++j) {
    const uint c = W[g * 16 + j];
    O[g * 32 + 2 * j] = bfloat(float(c & 15u) * s + m);
    O[g * 32 + 2 * j + 1] = bfloat(float(c >> 4) * s + m);
  }
}
// int8: q * scale
kernel void gv_dq8(device const char* W [[buffer(0)]], device const half* S [[buffer(1)]], device bfloat* O [[buffer(3)]],
                   uint g [[thread_position_in_grid]]) {
  const float s = float(S[g]);
  for (uint j = 0; j < 32; ++j) O[g * 32 + j] = bfloat(float(W[g * 32 + j]) * s);
}

// Queries [patch][head][VD], rotated in place. Rows from P.x (the patch count) on are padding for vis_attn: zeros.
kernel void gv_rope_q(device float* Q [[buffer(0)]], device const float2* cs [[buffer(1)]], constant uint2& P [[buffer(2)]],
                      uint2 g [[thread_position_in_grid]]) {
  const uint p = g.y, H = VD / 2, j = g.x % H;
  device float* q = Q + (ulong)p * VH + g.x / H * VD + j;
  if (p >= P.x) { q[0] = q[H] = 0.f; return; }
  const float2 a = cs[(ulong)p * H + j];
  const float q0 = q[0], q1 = q[H];
  q[0] = q0 * a.x - q1 * a.y;
  q[H] = q1 * a.x + q0 * a.y;
}
// Keys (P.z 1: rotated) or values (P.z 0) [patch][head][VD] -> [head][patch][VD], P.y patches per head; the rows from
// P.x on are zeros.
kernel void gv_split(device const float* X [[buffer(0)]], device const float2* cs [[buffer(1)]], constant uint3& P [[buffer(2)]],
                     device float* O [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
  const uint p = g.y, H = VD / 2, h = g.x / H, j = g.x % H;
  device float* o = O + ((ulong)h * P.y + p) * VD + j;
  if (p >= P.x) { o[0] = o[H] = 0.f; return; }
  device const float* x = X + (ulong)p * VH + h * VD + j;
  const float2 a = P.z ? cs[(ulong)p * H + j] : float2(1.f, 0.f);
  o[0] = x[0] * a.x - x[H] * a.y;
  o[H] = x[H] * a.x + x[0] * a.y;
}

// Pixel shuffle: the 4 patches of a token (idx: their rows in X) interleaved, [token][channel][patch]
kernel void gv_shuffle(device const float* X [[buffer(0)]], device const uint* idx [[buffer(1)]], device float* O [[buffer(2)]],
                       uint2 g [[thread_position_in_grid]]) {
  O[(ulong)g.y * 4 * VH + g.x] = X[(ulong)idx[g.y * 4 + g.x % 4] * VH + g.x / 4];
}

// perception_emb_norm: a weightless RMSNorm over HID, and the features as the text model's embeddings are, bf16
kernel void gv_out(device const float* X [[buffer(0)]], device bfloat* O [[buffer(1)]], uint t [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]]) {
  device const float* x = X + (ulong)t * HID;
  float s = 0.f;
  for (uint d = lane; d < HID; d += 32) s += x[d] * x[d];
  const float r = precise::rsqrt(simd_sum(s) / float(HID) + EPS);
  for (uint d = lane; d < HID; d += 32) O[(ulong)t * HID + d] = bfloat(x[d] * r);
}

// After g_embed of a prefill chunk: rows whose token stands for a piece of an image (rows[t] >= 0) take feature row
// rows[t] as H, and X = layer 0's input norm of it, as g_embed leaves them for a text token.
kernel void gv_merge(device const bfloat* F [[buffer(0)]], device const int* rows [[buffer(1)]], device bfloat* Hs [[buffer(2)]],
                     device bfloat* X [[buffer(3)]], device const float* nw [[buffer(4)]], uint t [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
  if (rows[t] < 0) return;
  device const bfloat* f = F + (ulong)rows[t] * HID;
  float s = 0.f;
  for (uint d = lane; d < HID; d += 32) { const float v = float(f[d]); s += v * v; }
  const float r = precise::rsqrt(simd_sum(s) / float(HID) + EPS);
  for (uint d = lane; d < HID; d += 32) {
    Hs[(ulong)t * HID + d] = f[d];
    X[(ulong)t * HID + d] = bfloat(float(f[d]) * r * nw[d]);
  }
}
