// The model's shapes, read from its config.json.
#pragma once
#include "common.h"

// ------------------------------------------------------------------ the model's shapes
// Read from the model's config.json at load (load_shape). The upper-case fields are also macros of the kernels
// (kernels.metal) and go to the Metal compile under the same names, so every kernel loop bound and array size stays a
// compile-time constant, set by the model's config rather than by an edit.
struct Shape {
  // from config.json (the text model's fields: text_config in the mlx-vlm layout, the top level in mlx-lm's)
  int NLAYER = 0;         // num_hidden_layers
  int HID = 0;            // hidden_size
  int VOCAB = 0;          // vocab_size
  int NHC = 0, LR = 0;    // hc_count (hyper-connection streams of HID each), hc_lowrank (rank of their mixer)
  int NE = 0, TOPK = 0;   // num_experts, num_experts_per_tok
  int FFN = 0;            // moe_intermediate_size (the shared expert's is the same)
  int NKH = 0, NVH = 0;   // gated delta net: linear_num_key_heads, linear_num_value_heads
  int DK = 0, DV = 0;     // linear_key_head_dim, linear_value_head_dim
  int CONVK = 0;          // linear_conv_kernel_dim
  int NQH = 0, NKV = 0;   // attention: num_attention_heads, num_key_value_heads
  int HD = 0, ROT = 0;    // head_dim; rotary dimensions (head_dim * partial_rotary_factor)
  double THETA = 0;       // rope_theta
  double EPS = 0;         // rms_norm_eps
  int IH = 0, IHD = 0;    // sparse-attention indexer: indexer_n_heads, indexer_head_dim
  int CR = 0, BUDGET = 0; // indexer_compress_ratio (keys per block), indexer_budget (keys attended)
  int PLE_LAYER = 0;      // the n-gram embedding's layer (ple_layer_ids, 1-based there)
  int NGRAM = 0;          // ngram_size
  int PLE_HEADS = 0;      // n-gram heads: (ngram_size - 1) * heads_per_ngram
  int PLE_CONVK = 0;      // ple_conv_kernel_size
  uint64_t PLE_BASE = 0;  // ngram_vocab_size_base
  uint64_t PLE_SEED = 0;  // seed (the n-gram hash multipliers)
  int TEXT_EOS = 0;       // text_config.eos_token_id: also pads the n-gram hash
  std::vector<int> stop_ids;      // every eos_token_id listed: the CLI stops at them
  std::vector<bool> linear;       // layer_types: true for a gated-delta layer (checked against the tensors)
  // derived
  int HCD = 0;    // NHC * HID: the hyper-connection state of one token
  int PROJW = 0;  // LR + NHC: rows of a hyper-connection's down projection and its injection gates
  int KEYD = 0;   // NKH * DK
  int VALD = 0;   // NVH * DV
  int CONVD = 0;  // 2 * KEYD + VALD: the delta net's q, k and v rows
  int QPD = 0;    // 2 * NQH * HD: query and output gate
  int BTOPK = 0;  // BUDGET / CR: the blocks the indexer keeps
};

Shape builtin_shape();
std::string load_shape(const std::string& dir, Shape& s);
std::string shape_unsupported(const Shape& s);
void shape_macros(const Shape& s, NSMutableDictionary* m);
