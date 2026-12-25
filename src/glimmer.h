// Muse Glimmer 1.5 (model_type muse_glimmer): a dense transformer with [local, local, local, global] attention,
// gated attention, SwiGLU and sandwich norms, run from the official INT4 checkpoint (W4A16). Its own engine, kernels
// (kernels_glimmer.metal) and CLI; main.mm hands a model dir whose config.json names muse_glimmer to glimmer_main.
#pragma once
#include "common.h"
#include "json.h"
#include "store.h"
#include "vision.h"
#include "wipe.h"
#include <array>
#include <functional>
#include <map>
#include <memory>

// The text model's shapes, read from config.json (text_config). The upper-case fields go to the kernel compile as
// macros of the same name.
struct GShape {
  int NLAYER = 0, HID = 0, FF = 0, NQH = 0, NKV = 0, HD = 0, VOCAB = 0, WIN = 0, GS = 256;
  double THETA = 0, EPS = 0, PEPS = 0, QKS = 0, OMUL = 0, CAP = 0;
  std::vector<bool> global;   // layer_types: full_attention (no RoPE, keys grow with the context)
  std::vector<int> stop_ids;  // generation_config.json eos_token_id (else text_config's)
  int bos = -1;
  int QD() const { return NQH * HD; }
  int KVD() const { return NKV * HD; }
  int QKVG() const { return 2 * QD() + 2 * KVD(); }
};
std::string glimmer_shape(const std::string& dir, GShape& s);  // "" or the reason the config is not supported
bool is_glimmer(const std::string& dir);                        // config.json model_type is muse_glimmer

// one INT4 linear: packed codes [rows, K/2], fp16 scale and offset [rows, K/256]
struct GMat { id<MTLBuffer> wb, sb, ob; size_t w = 0, s = 0, o = 0; int rows = 0, K = 0; };

struct GVision;  // the vision tower (glimmer_vision.mm)

struct Glimmer {
  std::string model_dir;
  static constexpr int NTMAX = 16;  // rows of a verify pass, at most (the drafter's block)
  GShape S;
  id<MTLDevice> dev; id<MTLCommandQueue> queue; id<MTLLibrary> lib;
  Store st;
  std::map<std::string, id<MTLComputePipelineState>> P;
  struct Lay { GMat q, k, v, g, o, gate, up, down; size_t n_in = 0, n_pa = 0, n_pf = 0, n_pff = 0; bool global = false; };
  std::vector<Lay> L;
  GMat embed, lmhead;
  size_t n_final = 0, invf = 0;
  std::vector<float> smallv;
  id<MTLBuffer> small;
  int maxctx = 32768;   // positions the global layers' KV holds
  int ring = 4096;      // positions the local layers' KV ring holds (window + one prefill chunk)
  int CMAX = 2048;      // prefill chunk (tokens per command buffer)
  int gexact = 0;       // GL_EXACT=1: decode matvecs on bf16-rounded weights
  std::vector<id<MTLBuffer>> Kc, Vc;  // per layer, [NKV][cap][HD] bf16
  // activations: decode (1 row) and prefill (CMAX rows) share the buffers
  id<MTLBuffer> H, X, QKVG, Qb, Oin, Y, ACT, part, logits, tok, ids;
  int nblk_max = 256;  // decode attention partials per head (key blocks), at most
  size_t part_row = 0;  // floats of decode attention partials per row
  // verify passes: input tokens (anchor + drafts) and per-row argmax; prescaled x of the multi-row matvecs
  id<MTLBuffer> vtok, vout, XSUM;
  size_t xs_cap = 0;  // rows x K values XSUM covers (one sum per 16)
  int xs_kmax = 0;    // the widest K a multi-row matvec reads (the drafter's fc), besides FF
  bool vpass = false;
  // the drafter's tapped hidden states: layers with tap_slot >= 0 copy H rows at positions >= cap_from to cap_buf
  std::vector<int> tap_slot;
  int ntap = 0, cap_from = 1 << 30, cap_base = 0;
  id<MTLBuffer> cap_buf = nil;
  int dnb = getenv("GL_DNB") ? atoi(getenv("GL_DNB")) : 32;  // decode attention: key blocks to aim for (M5 Max: 32 beats 64 by 0.9% at 2K and 32K)
  bool nax = false;  // prefill matmuls on the neural accelerators (set in compile())
  bool wide_global = false;  // 64-row prefill attention on M4
  int dkb = getenv("GL_DKB") ? atoi(getenv("GL_DKB")) : 32;  // decode attention: smallest key block
  int ndisp = 0;
  double enc_s = 0;
  // --dump-layers: H after the attention half and after each layer, for the prompt's tokens
  std::vector<int> dump_at;  // layers dumped (each gives mid and out, then one buffer for the embedding); empty: off
  std::vector<id<MTLBuffer>> dumpb;
  int dump_n = 0;

  void init(const std::string& dir, int ctx);
  void compile();
  void alloc();
  GMat mat(const std::string& n, int rows, int K);
  size_t put(const std::vector<float>& v);
  id<MTLBuffer> raw(size_t bytes, bool shared = false);
  id<MTLBuffer> mk(size_t bytes, bool shared = false) { id<MTLBuffer> b = raw(bytes, shared); wiper.hold(b); return b; }
  Wiper wiper;  // of mk()'s buffers; raw() is for weights and what is let go earlier (as in struct Engine)
  id<MTLComputePipelineState> pso(const char* name);

  int mvnsg = getenv("GL_MVNSG") ? atoi(getenv("GL_MVNSG")) : 2;  // decode matvec: simdgroups per threadgroup
  // per-matrix matvec shapes, GL_MVS="o=4,1,32;down=2,2,16" (which = qkvg, o, gu, down, head): simdgroups, rows
  // per simdgroup, weights per lane; a matrix not named uses mvnsg, mvr, 16
  std::map<std::string, std::array<int, 3>> mvs;
  int mvr = getenv("GL_MVR") ? atoi(getenv("GL_MVR")) : 1;        // decode matvec: rows per simdgroup (1: 2.3% faster pass than 4, M4 Max)
  // encoding
  id<MTLCommandBuffer> cb;
  id<MTLComputeCommandEncoder> enc;
  void bind(id<MTLBuffer> b, size_t off, int i) { [enc setBuffer:b offset:off atIndex:i]; }
  void bytes(const void* p, size_t n, int i) { [enc setBytes:p length:n atIndex:i]; }
  void bmat(const GMat& m, int i) { bind(m.wb, m.w, i); bind(m.sb, m.s, i + 1); bind(m.ob, m.o, i + 2); }
  // GL_SKIP=name,name: those kernels are not dispatched (timing only, with --decode-at: what each one costs inside
  // the real pass; the output is garbage)
  std::string skip = getenv("GL_SKIP") ? std::string(",") + getenv("GL_SKIP") + "," : "";
  void go(const char* k, MTLSize grid, MTLSize tg) {
    if (!skip.empty() && skip.find(std::string(",") + k + ",") != std::string::npos) return;
    [enc setComputePipelineState:pso(k)];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    ++ndisp;
    if (prof) prof_cut(k);
  }
  // --profile: every dispatch in its own command buffer, GPU time summed by label (kernel name, or the matrix a
  // matvec reads, with the bytes it reads)
  bool prof = false;
  std::string plabel; double pbytes = 0, pflops = 0;
  struct PStat { double s = 0, bytes = 0, flops = 0; int n = 0; };
  std::map<std::string, PStat> pstat;
  void prof_cut(const char* k);
  // passes
  void mv(const char* k, const char* which, const GMat* m, int nm, id<MTLBuffer> x, size_t xo, int ldx, id<MTLBuffer> y,
          size_t yo, int ldy, float omul = 0, float cap = 0, int nt = 1);
  void copy_rows(id<MTLBuffer> src, size_t so, int src_ld, id<MTLBuffer> dst, size_t dof, int dst_ld, int rows, int cols);
  void mm(const char* k, const GMat* m, int nm, id<MTLBuffer> x, int ldx, id<MTLBuffer> y, int ldy, int M,
          size_t xo = 0, size_t yo = 0, float omul = 0, float cap = 0);
  // --fast-verify (the CLI's and serve's default where tensor ops exist): verify passes of at least fv_min rows run their
  // matvecs as g_nx (tensor-op tiles, exact bf16 weights, split-K), not as g_mvn; drafted output then is not
  // bit-identical to plain greedy
  bool fast_verify = false;
  bool nxmode = getenv("GL_NX") != nullptr;  // every matvec as g_nx (tensor ops, split-K), any width
  id<MTLBuffer> NXB;  // g_nx partials
  bool nx(const GMat* m, int nm, bool gu, id<MTLBuffer> x, size_t xo, int ldx, id<MTLBuffer> y, size_t yo, int ldy,
          float omul, float cap, int nt);
  int fv_min = getenv("GL_FV_MIN") ? atoi(getenv("GL_FV_MIN")) : 6;
  void layer(int li, int pos0, int nt);       // one layer over nt rows at positions pos0.. (decode: nt 1)
  void head(int row, int slot);  // final norm already in X: lm_head of row, soft cap, argmax -> tok[0], tok[1 + slot]
  void dump(int li, int which, int pos0, int nt);  // --dump-layers: H after layer li's attention half (0) or layer (1)
  static void wait_ok(id<MTLCommandBuffer> c, const char* what);
  // prefill tokens [0, n) of ids at positions pos0..: chunks of CMAX, one command buffer each; the last one ends
  // with the head of the last token. Returns that token (greedy).
  int prefill(const std::vector<int>& toks, int pos0);
  // decode: encode one pass reading its input token from `tok` (the previous pass's argmax) at position pos
  id<MTLCommandBuffer> decode_pass(int pos, int slot);
  // verify: nt rows (tokens in vtok) at positions pos.., decode arithmetic per row, argmax of each row into vout.
  // Encodes into the open command buffer (or a new one); commit: end and commit it.
  id<MTLCommandBuffer> verify_pass(int pos, int nt, bool commit);
  bool cb_open = false;  // a round's command buffer (inject, draft, verify) is being encoded
  void open_cb();
  id<MTLCommandBuffer> commit_cb();
  // the DFlash 2 drafter (glimmer_draft.mm), loaded when df_dir is set before init
  std::string df_dir;
  struct DCfg { int L = 0, QH = 0, KH = 0, FF = 0, B = 0, W = 0, mask = -1, CG = 0, RANK = 0, TOPK = 0; double eps = 0, theta = 0; std::vector<int> taps; };
  struct BMat { id<MTLBuffer> buf; size_t off = 0; };  // a BF16 matrix
  struct DLay { GMat q, k, v, o, gate, up, down; BMat akp, mkp; size_t abase = 0, mbase = 0, in_norm = 0, post_norm = 0, qn = 0, kn = 0; };
  DCfg D;
  std::vector<DLay> DL;
  Store dst;
  GMat dfc;
  BMat selP, selA, selB;
  std::vector<float> dsmallv;
  size_t d_hnorm = 0, d_fnorm = 0, d_invf = 0;
  id<MTLBuffer> dsmall, dRK, dRV, dH, dXn, dXc, dDyn, dQKV, dQo, dKb, dVb, dOp, dML, dAo, dO, dAct, dLog, dCand, dUn, dHp;
  id<MTLBuffer> dU, dQc, dQp;  // sampled drafting: a uniform per slot; each slot's 16 candidates and their q (shared)
  bool df_sample = false;     // df_draft draws each slot from q (d_walk_s) instead of the greedy walk
  float df_scale = 1.f;       // q = softmax(df_scale * selector score): the logit scale over the temperature
  id<MTLBuffer> capP, capV;  // captured target features: the prompt's last W positions; a verify pass's rows
  bool has_df = false;
  int df_n = 0;  // positions whose features are in the drafter's ring
  bool df_sel = !getenv("GL_DFSEL") || atoi(getenv("GL_DFSEL"));   // the candidate selector's walk (else each slot's argmax)
  uint32_t df_logit = getenv("GL_DFLOGIT") ? atoi(getenv("GL_DFLOGIT")) : 0;  // selector unary: 0 raw logit, 1 x output_multiplier, 2 also soft-capped
  int df_vocab = getenv("GL_DFVOCAB") ? atoi(getenv("GL_DFVOCAB")) : 1 << 30;  // drafts score the first ids only (multiple of 64)
  void df_config();
  void df_load();
  GMat dmat(const std::string& n, int rows, int K);
  BMat dbf(const std::string& n, int rows, int K);
  size_t dput(const std::vector<float>& v);
  void dsm(size_t off, int i);
  // encode: features of cap rows r0.. (positions pos0..) into the ring; a block of `rows` rows (anchor vtok[0], then
  // mask tokens) at position df_n, its nd drafts into vtok[1..nd]
  void df_inject(id<MTLBuffer> cap, int r0, int n, int pos0);
  void df_draft(int nd, int rows);
  int read_tok() const { return *(const int*)tok.contents; }
  // ---- the live state (glimmer_state.mm): what `eryth serve` keeps between commands. n_tokens positions hold KV;
  // nextlog holds the logits that follow them.
  int n_tokens = 0;
  std::vector<int> live_toks;
  std::vector<float> nextlog;
  // kv_hi: one past the highest position any pass may have written KV for (a verify pass writes its drafts' rows
  // past n_tokens); a rewind needs every local-layer key of the window before its new end still in the ring
  int kv_hi = 0;
  void reset() { n_tokens = 0; live_toks.clear(); nextlog.clear(); live_imgs.clear(); df_n = 0; kv_hi = 0; }
  // how far back rewind() may go from a kv_hi past the ring's end: the ring holds window + one chunk, so writes up to a chunk past the new
  // end only overwrite keys older than its window
  int rewind_max() const { return ring - S.WIN; }
  // "" and the live state ends at n (0 < n <= n_tokens), or why it cannot (too far back, or n inside an image). The
  // next-token logits are gone: prefill at least one token before a generate.
  std::string rewind(int n);
  void live_prefill(const std::vector<int>& toks);  // append toks (prefill at position n_tokens)
  // decode up to maxn tokens after the live state, greedy (temperature 0, pipelined) or sampled; every returned token
  // is fed into the state. on_tokens (may be null) gets each new batch and returns true to stop.
  struct SampleP { float temperature = 0.f, top_p = 1.f, min_p = 0.f; int top_k = 0; uint64_t seed = 0; };
  std::function<bool(const int*, int)> on_tokens;
  int passes = 0;
  // greedy generates draft with DFlash (when the drafter is loaded) up to df_max tokens a round (0: plain decoding);
  // the last generate's drafted / accepted counts per draft position 1..3, and verify rounds
  int df_max = 15;
  int pld = getenv("GL_PLD") ? atoi(getenv("GL_PLD")) : 3;  // prompt lookup N-gram length in drafted generates (0: off)
  bool df_sampled = !getenv("GL_DFSAMPLED") || atoi(getenv("GL_DFSAMPLED"));  // sampled generates draft too
  double df_qmul = getenv("GL_QMUL") ? atof(getenv("GL_QMUL")) : 4.0;  // q's logit scale: OMUL times this
  long spec_drafted[3] = {0, 0, 0}, spec_accepted[3] = {0, 0, 0}, spec_dn = 0, spec_an = 0;  // and totals
  int spec_rounds = 0;
  double spec_draft_ms = 0, spec_verify_ms = 0;
  std::vector<int> live_generate(int maxn, const SampleP& p, const std::vector<int>& stop_ids, bool& hit_stop,
                                 class JsonConstraint* grammar = nullptr);
  // snapshots: copies of the KV the live state's tokens need (globals: positions 0..n-1; locals: the ring)
  // kv: the target's KV, then (drafter loaded) the drafter's whole ring, which holds positions up to df_n
  // kv_hi: the live state's when it was copied; the ring's slots can hold rows of positions past n
  struct Snap { std::string name; int n = 0, df_n = 0, kv_hi = 0; std::vector<int> toks; std::vector<ImgSpan> imgs; std::vector<float> nextlog; id<MTLBuffer> kv; uint64_t used = 0; };
  std::vector<Snap> snaps;
  std::vector<std::string> evicted;
  uint64_t use_clock = 0;
  size_t snap_bytes(const Snap& s) const { return (s.kv ? s.kv.length : 0) + s.nextlog.size() * 4 + s.toks.size() * 4; }
  size_t snap_budget() const;
  void erase_snap(size_t i);
  void purge();       // reset(), and in a private process overwrite what the live state was; snapshots stay
  bool evict_snap();  // drop the least recently used one; false: there is none
  bool snap_is_prefix(const Snap& s) const;  // of the live state: the same tokens and images
  size_t take_snapshot(const std::string& name);  // 0: does not fit the budget
  Snap* find_snap(const std::string& name);
  void restore_snapshot(Snap& s);
  void drop_snap(const std::string& name);
  void snap_copy(const Snap& s, bool save);  // blit the KV between the live buffers and s.kv
  // ---- images (glimmer_vision.mm, docs/glimmer-vision.md)
  std::shared_ptr<GVision> vis;  // the tower; the first image maps its weights and compiles its kernels
  std::string vis_err; bool vis_checked = false;
  std::vector<ImgSpan> live_imgs;                // the images in the live state
  id<MTLBuffer> img_feat = nil, img_rows = nil;  // features for the prefill in progress, and a chunk's rows in them
  std::vector<int> img_at;                       // feature row of token img_pos0 + i of that prefill, -1: text
  int img_pos0 = 0;
  const std::string& vision_error();  // "": this model takes images, else why not
  int image_token();                  // -1: it takes none
  int image_tokens(const ImageIn& im);
  std::string vision_load();
  void vision_run(const ImageIn& im, id<MTLBuffer> out, int out_row);
  // Before a prefill of ids at n_tokens: run its images through the tower and add them to the live state. Returns ""
  // or why they were refused (the state is then unchanged). drop_features() after the prefill.
  std::string add_images(const std::vector<int>& ids, const std::vector<ImageIn>& imgs, double* ms);
  void drop_features();
  void merge_images(int nt, int pos0);
  int hist_tok(int slot) const { return ((const int*)tok.contents)[1 + slot % 4095]; }
};

// speculative decoding (glimmer_spec.mm)
struct SpecRun {
  // Structured decoding samples the masked target at each verified position. Fixed ids bypass drafting.
  std::function<int(float*)> choose;
  std::function<int(int*, int)> forced;
  int K = 15;                // drafts per round, at most
  std::vector<int> truth;    // --draft-test FILE: drafts read from this token list (a plain greedy output)
  bool wrong = false;        // --draft-test FILE:wrong: some drafts deliberately wrong
  int rounds = 0;
  std::vector<long> acc_at, tried_at;          // per draft position 1..K: accepted, tried
  std::map<int, std::vector<double>> gpu_ms;   // per verify width (rows): GPU ms of each round
  std::map<int, std::vector<double>> draft_ms; // per draft count: GPU ms of the round's inject + draft
  std::vector<double> gap_ms;                  // GPU idle between a round's draft and its verify
  int rows = 0;                                // drafter block rows (0: nd + 1), at least nd + 1
  bool adapt = true;                           // adaptive width (else K drafts every round)
  // prompt lookup (pld >= 2, --pld N): when the last N tokens occurred earlier in hist + output, the tokens after
  // their latest occurrence are a second draft source; each round verifies the source (and count) with the more
  // expected tokens per ms, and a lookup round skips the drafter. hist: the tokens at positions 0 .. P0 - 1
  int pld = getenv("GL_PLD") ? atoi(getenv("GL_PLD")) : 3;
  const std::vector<int>* hist = nullptr;
  size_t hist_size() const { return hist ? hist->size() : 0; }
  int pld_rounds = 0;
  long pld_drafted = 0, pld_accepted = 0;
  // at the end: positions fed (P0 .. end_pos - 1); verified rows whose features are in capV rows 0..pend-1
  // (positions pend_pos..) but not yet in the drafter's ring
  int end_pos = 0, pend = 0, pend_pos = 0;
  double qscale = 1;  // sampled rounds: q = softmax(qscale / temperature * selector score)
};
void glimmer_spec_decode(Glimmer& e, SpecRun& sr, int first, int P0, int gen, std::vector<int>& out,
                         std::vector<double>& tok_t, const std::function<bool(int)>& stop);
// sampled requests (temperature > 0): speculative sampling, the output distributed as plain sampling's
void glimmer_spec_sample(Glimmer& e, SpecRun& sr, int first, int P0, int gen, std::vector<int>& out,
                         const Glimmer::SampleP& sp, std::mt19937_64& rng, const std::function<bool(int)>& stop);
void glimmer_verify_bench(Glimmer& e, int pos, int reps, int first);
int glimmer_verify_check(Glimmer& e, int pos, int n, int first);  // --verify-check: rows that differ from decode

int glimmer_main(int argc, char** argv);
void page_in(Store& st);  // touch every weight page once (glimmer_cli.mm)
int glimmer_serve_main(int argc, char** argv);  // `eryth serve` for a Muse Glimmer model (glimmer_serve.mm)
