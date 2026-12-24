// struct Engine: the model's weights, buffers and kernels, and the passes that run them. Its larger
// member functions are in engine_*.mm, by subsystem.
#pragma once
#include "common.h"
#include "json.h"
#include "shape.h"
#include "vision.h"
#include "wipe.h"
#include <memory>
#include "store.h"

// ------------------------------------------------------------------ engine
class JsonConstraint;
struct JsonSampler;

struct Layer {
  bool linear;
  QMat hcA_down, hcA_inj, hcA_up, hcM_down, hcM_inj, hcM_up;
  size_t hcA_norm, hcM_norm;  // offsets (floats) into small buffer
  // delta
  QMat qkv, z, b, a, out;
  size_t d_normw, d_convw, d_A, d_dt;
  int lin_idx = -1;
  // attention
  QMat q, k, v, idx, o;
  size_t qn, kn, iqn, ikn;
  int att_idx = -1;
  // moe
  bool router_dense;
  id<MTLBuffer> rd_buf; size_t rd_off = 0;
  QMat router_q, sgate, eg, eu, ed, sg_, su, sd;
  bool gate_alt = false;  // router and shared-expert gates at gate_bits, not the model's bits
};

struct Engine {
  std::string model_dir;
  Shape S;  // the model's shapes (config.json), set in init before any weight is read
  id<MTLDevice> dev; id<MTLCommandQueue> queue; id<MTLLibrary> lib;
  Store st;
  bool vlm = false;  // mlx-vlm key layout
  std::string pre;   // "model." or "language_model.model."
  int bits = 4, nsg = 2, maxctx = 32768;
  int gate_bits = 0;  // the gates' bit width where a snapshot keeps them wider than the model's (0: none do)
  std::vector<Layer> L;
  QMat embed, lmhead, mix_down, mix_up; size_t mix_norm = 0;
  // PLE
  QMat ple_key, ple_val; size_t ple_mk, ple_mq, ple_mc, ple_cw; PleP pleP{}; id<MTLBuffer> pleTabs;
  // buffers
  uint32_t ssq_np = 0;
  bool nossq = getenv("QW_NOSSQ") != nullptr;  // partial count of the sum-of-squares of H published by the last kernel that wrote H
  id<MTLBuffer> ssq, rdone, fcnt;
  int gusg = getenv("QW_GUSG") ? atoi(getenv("QW_GUSG")) : 4;
  int mdsg = getenv("QW_MDSG") ? atoi(getenv("QW_MDSG")) : 8;
  int hsplit = getenv("QW_HSPLIT") ? atoi(getenv("QW_HSPLIT")) : 4;
  int gur = getenv("QW_GUR") ? atoi(getenv("QW_GUR")) : 2;  // rows per simdgroup in moe_gate_up (GUR in kernels.metal)
  int dx = getenv("QW_DX") ? (int)strtol(getenv("QW_DX"), nullptr, 0) : 0x721301;  // decode kernel variants (DX in kernels.metal)
  // prefill matmuls on the GPU's neural accelerators (Metal 4 tensor ops): -1 auto (M5 and later, macOS 26.2+),
  // 0 off (--no-nax or QW_NAX=0: the simdgroup-matrix kernels), 1 forced (QW_NAX=1, for testing other GPUs)
  int nax_req = -1; bool nax = false; std::string gpu_arch;
  int nbk = getenv("QW_NBK") ? atoi(getenv("QW_NBK")) : 32;  // K step of the tensor-op tiles
  int qbk = getenv("QW_QBK") ? atoi(getenv("QW_QBK")) : 32;  // K step of the simdgroup-matrix prefill tiles
  id<MTLBuffer> small, H, proj, hcx, rinv, mixed, conv_out, zb, ba, yb, gx, dconv, dpend, dstate, logits_r, hout, route;
  id<MTLBuffer> qraw, kraw, vraw, iraw, Qb, IQ, Ob, ML, attn_x, scores, sel, emb, pk, pv, pconv, ppend, fx, part, amax, logits, tok_in, hist, invf;
  std::vector<id<MTLBuffer>> Kc, Vc, IK, BK;
  std::map<std::string, id<MTLComputePipelineState>> P;
  int nlin = 0, natt = 0;
  int cur = 0;            // delta-state slot holding the current state
  int pending_commit = 0; // tokens of the last pass not yet folded into conv states
  int lm_ntg = 0;
  bool dump_layers = false; id<MTLBuffer> dumpbuf;
  // QW_DUMP2=file: H of the last prompt token after each half layer (both prefill paths), for path comparisons
  id<MTLBuffer> dump2;
  void dump_h(id<MTLBuffer> src, size_t off, int idx);
  // --probe L: H of every token before layer L, after its attention half, and after it ([3][ctx][8192] bf16)
  int probe_layer = -1, probe_cap = 0; id<MTLBuffer> probebuf;
  void snap(int which);
  std::vector<float> smallv;

  size_t put(const std::vector<float>& v) { size_t o = smallv.size(); smallv.insert(smallv.end(), v.begin(), v.end()); while (smallv.size() % 4) smallv.push_back(0); return o; }
  // Qwen4ExpRMSNorm weights: mlx-lm layout stores the multiplier (1 + w); mlx-vlm layout and the MTP file store w.
  std::vector<float> norm_mult(const std::string& n, size_t count, bool zero_centered);
  // QW_MAXTG=1 (experiment, off by default): the decode kernels' pipelines are built on first use, each for the
  // threadgroup size it is always dispatched with (maxTotalThreadsPerThreadgroup), instead of all at init. Same code,
  // same arithmetic (outputs bit-identical). On an M4 Max (2026-12-17) 2K decode is
  // ~0.1 ms per token faster this way, but only when built on first use: the same pipelines built at init (in parallel
  // or serially, in dispatch order, before or after alloc) gain nothing, and the cause is not understood. The first
  // request pays the pipeline builds. A dispatch with a larger threadgroup than its pipeline allows stops in dispatch().
  int decode_tg(const std::string& name) const;
  id<MTLComputePipelineState> make_pso(id<MTLFunction> f, const std::string& name, NSError** err);
  id<MTLComputePipelineState> pso(const std::string& name);
  id<MTLBuffer> raw(size_t bytes, bool shared = false);
  id<MTLBuffer> mk(size_t bytes, bool shared = false) { id<MTLBuffer> b = raw(bytes, shared); wiper.hold(b); return b; }
  // Buffers from mk() are scratch and state that purge() may overwrite; what holds weights comes from raw(), and so does
  // what is let go earlier than the engine, which is shredded then.
  Wiper wiper;
  // Wait for a command buffer and stop the engine if the GPU did not complete it: state it was mutating (KV, delta
  // states, snapshot copies) is then unknown, so nothing may be published from it. The server restarts the engine.
  static void wait_ok(id<MTLCommandBuffer> cb, const char* what);

  // KV cache: 16 = bf16 (default, the reference numerics); 8 = q8_0 rows (HD int8 + HD/32 fp16 scales per position
  // and KV head). With kv 8 the indexer block keys are q8_0 too unless QW_BK8=0.
  int kvbits = 16;
  bool bk8 = false;
  int kspl = 64, NSPLIT = 0;  // attention keys per split (QW_KS) and splits per head
  size_t krow = 0, bkrow = 0;  // bytes per K/V row (one position, one KV head) and per BK block
  size_t kv_bytes_per_token() const { return (size_t)natt * (4 * krow + S.IHD * 2 + bkrow / S.CR); }
  void init(const std::string& dir, int nsg_override, int ctx);

  // A weight matrix of the model or the MTP head. The kernels are compiled for its size and for the model's bit width
  // (that of embed_tokens), so anything else in the files would be read out of bounds or as noise.
  QMat mat(const std::string& n, int rows, int K) const;
  void hc_mats(const std::string& p, QMat& down, QMat& inj, QMat& up, size_t& norm);

  // ------------------------------------------------------------ DFlash 2 block drafter (optional, --dflash DIR)
  // RadixArk/Qwen4-35B-A3B-Dflash2: 5 layers that draft a block of up to 7 tokens in one pass from the anchor token and
  // the features of 5 tapped target layers. Its linears are quantized here to the model's bit width (affine, g64), so
  // the drafter runs on the decode matvecs; the target's verify pass decides every emitted token.
  struct DFLayer { QMat q, k, v, o, gate, up, down, akp, mkp; size_t in_norm = 0, post_norm = 0, qn = 0, kn = 0, abase = 0, mbase = 0; };
  std::string df_path;
  bool has_df = false;
  int df_B = 8, df_W = 2048, df_mask = 248077, df_ntap = 5, df_tapmode = 0;
  std::vector<int> df_taps;
  std::vector<int> df_slot_of;  // capture slot by target layer index at which the tap is read, -1 if none
  float df_eps = 1e-6f, df_theta = 1e7f;
  QMat df_fc, df_selp;           // df_selp: candidate_selector.hidden_projection [256, 2048]
  size_t df_hnorm = 0, df_fnorm = 0, df_invf = 0;
  bool df_has_sel = false, df_sel_cfg = false;  // the file has the selector; its config is the supported one
  int df_bits = 8;               // drafter linears: the model's bits, or 4 (QW_DFBITS=4)
  id<MTLBuffer> df_selA, df_selB, dfCand, dfUn, dfHp;  // selector codebooks (bf16 [vocab, 256]) and scratch
  std::vector<DFLayer> DL;
  std::vector<id<MTLBuffer>> df_wbufs;
  id<MTLBuffer> dfRK, dfRV, dfCapP, dfH, dfXn, dfXc, dfDyn, dfQ, dfK, dfV, dfQo, dfKb, dfVb, dfOp, dfML, dfAo, dfO, dfGt, dfUp, dfAct, dfT;
  int df_n = 0;                  // context positions entered into the drafter's KV ring (positions 0..df_n-1)
  // the KV ring (dfRK, dfRV): per layer, df_W slots of 2 KV heads x 128 bf16; position p lives in slot p % df_W
  static const int DF_LAYERS = 5;
  static const size_t DF_SLOT_BYTES = (size_t)2 * 128 * 2;
  int df_from = INT_MAX;         // capture: target rows at positions >= df_from go to df_dst row (pos - df_from)
  id<MTLBuffer> df_dst;
  int df_k = 0;                  // drafts per round in live generation (0: off)
  // A margin (fast_margin) keeps a near-miss because it was drafted, so the drafter's context decides the output. When
  // DFlash requests can have one (margin_df), the loops that do not draft with DFlash enter the rows they generate into
  // its KV ring too: those slots would otherwise hold what an older request left there. Without a margin DFlash drafts
  // cannot change the output, and these loops capture nothing. live_generate starts it (df_from); df_gen_pass goes
  // before each pass of rows at position p, and enters the captured rows when the pass would not fit next to them;
  // df_gen_end enters the rest, up to end_pos.
  static const int DF_PEND = 64;  // captured rows waiting for entry, at most (the smallest window df_config takes)
  void df_gen_pass(id<MTLCommandBuffer> cb, int p, int rows);
  void df_gen_end(int end_pos);
  struct DFP { uint32_t rows, pos0, nctx, W; float eps; uint32_t side, src_ld, dst_ld, cols; int32_t mask_tok; };

  // quantize a BF16 [rows, K] tensor of the drafter file to the model's affine format (groups of 64)
  QMat df_quant(const Store& s, const std::string& name, int rows_, int K_);
  // config.json of the drafter: every value the kernels index with is checked here
  void df_config();
  void build_df();
  void alloc_df();

  // ------------------------------------------------------------ MTP head (optional, --mtp-weights FILE)
  // Qwen4's multi-token-prediction block: one more decoder block (QSA attention + MoE behind hyper-connections, its
  // own KV cache) that predicts token p+2 from the target's final hyper-connection state at p (before the output
  // mixer) and the embedding of token p+1; then its own mixer and the shared lm_head. Mirrors mlx-vlm's
  // qwen4_exp_mtp drafter. The file comes from tools/mtp_extract.py.
  std::string mtp_path;
  bool has_mtp = false;
  Layer mtpL;
  QMat mtp_fce, mtp_fch, mtp_mixd, mtp_mixu;
  size_t mtp_me = 0, mtp_mh = 0, mtp_mixn = 0;
  void build_mtp();
  // one decoder block (gated-delta or QSA attention, then MoE, each behind a hyper-connection); p ends with '.'
  void load_block(Layer& l, const std::string& p);
  void build_model();

  void setup_ple(const std::string& pp);

  void compile();

  void alloc();

  void reset();

  // ------------------------------------------------------------ live state + snapshots (serve mode)
  // The live state is: attention KV / indexer keys by position (Kc, Vc, IK, BK), the gated-delta recurrent state
  // (slot `cur` of dstate) and conv states (dconv), the PLE conv state (pconv), the token history (hist) and the
  // logits for the next token. A snapshot copies the small recurrent part; attention KV stays shared with the live
  // buffers for positions [0, s) and is copied out (copy-on-write) only when the live state is about to overwrite
  // positions below s. BK (block summaries of 4 keys) is position-indexed by block; only complete blocks matter.
  int n_tokens = 0;
  std::vector<int> live_toks;
  std::vector<float> nextlog;  // logits after live_toks (empty when n_tokens == 0)
  struct Snap {
    std::string name;
    int n = 0, s = 0;          // tokens; positions [0, s) shared with live, [s, n) in kv
    std::vector<int> toks;
    std::vector<float> nextlog;
    id<MTLBuffer> rec, kv;      // rec: rec_layout(df_slots); kv: private KV for [s, n)
    std::vector<ImgSpan> imgs;  // the images in toks
    uint64_t used = 0;          // last created/restored (eviction order: least recently used first)
    int df_n = 0, df_slots = 0; // the DFlash drafter's context end, and the KV ring slots [0, df_slots) in rec
    bool mtp_gap = false;
  };
  std::vector<Snap> snaps;
  uint64_t snap_tick = 0;
  // GPU memory budget for snapshots: copies (copy-on-write KV, recurrent state) are allocated only while the device's
  // allocated bytes plus the new allocation stay below it; otherwise least recently used snapshots are evicted first
  // (names in `evicted`, the server learns of them from snapshot_bytes). Budget: the GPU working set minus a reserve
  // for activations (and the batched-prefill buffers if not yet allocated). Tests: QW_SNAP_BUDGET=bytes, or
  // QW_SNAP_HEADROOM=bytes (the allocation at the first budget check plus that many bytes).
  std::vector<std::string> evicted;
  mutable size_t snap_base = 0;
  size_t snap_budget() const;
  bool fits(size_t need) const { return (size_t)dev.currentAllocatedSize + need <= snap_budget(); }
  // evict the least recently used snapshot other than keep; false if there is none
  bool evict_lru(const Snap* keep);
  // What a snapshot's rec buffer holds, in order: the delta states (slot cur), delta conv states, PLE conv state,
  // with an MTP head the pending MTP row (hkeep row 0), and with a DFlash drafter slots [0, df_slots) of each layer
  // of its KV ring, so a restored state drafts as the state it was taken from (not from slots a later generation
  // wrote, read back as older positions); with a margin the drafts decide the output. Pure: selftest-snap.
  enum RecBuf { REC_DSTATE, REC_DCONV, REC_PCONV, REC_HKEEP, REC_DFRK, REC_DFRV };
  struct RecPart { RecBuf buf; size_t live, rec, size; };  // live buffer offset, rec offset, bytes
  std::vector<RecPart> rec_layout(int df_slots) const;
  size_t rec_bytes(int df_slots) const;
  // the ring slots a snapshot keeps: every slot a position below max(df_n, n_tokens) maps to (the drafter reads
  // positions up to df_n, and a later prefill enters only positions from n_tokens on)
  int df_snap_slots() const { return has_df ? std::min(df_W, std::max(df_n, n_tokens)) : 0; }
  size_t state_bytes() const { return (size_t)S.NVH * S.DV * S.DK * 4; }  // one delta layer's recurrent state
  size_t pconv_bytes() const { return (size_t)(S.PLE_CONVK - 1) * S.NGRAM * S.HCD * 2; }  // the PLE conv state
  // a snapshot's KV segment per attention layer: K and V rows of each KV head, indexer keys, block keys
  size_t kv_layer_bytes(int L, int B) const { return (size_t)2 * S.NKV * L * krow + (size_t)L * S.IHD * 2 + (size_t)B * bkrow; }
  size_t snap_bytes(const Snap& s) const { return (s.rec ? s.rec.length : 0) + (s.kv ? s.kv.length : 0) + s.nextlog.size() * 4 + s.toks.size() * 4; }
  // where the KV of position p / block b lives: the live buffers or a snapshot's private segment
  struct KVV { id<MTLBuffer> buf; int s, n; };  // buf nil = live
  void kv_loc(const KVV& v, int a, int kind, int h, int idx, __strong id<MTLBuffer>& b, size_t& off);
  // copy positions [p0, p1) and blocks [b0, b1) from view src to view dst
  void kv_copy(id<MTLBlitCommandEncoder> bl, const KVV& src, const KVV& dst, int p0, int p1, int b0, int b1);
  // the live state is about to write positions >= q (and block q/CR): give every snapshot still sharing them its copy.
  // With an MTP head it also writes the MTP layer's entry q - 1, which waits for the token at q: a snapshot that goes
  // past q holds that entry for its own next token, so its copy starts there.
  int kv_from(const Snap& y, int q) const { return has_mtp && y.n > q ? std::max(0, q - 1) : q; }
  void kv_release(int q, const Snap* except = nullptr);
  // fold the conv rows of the last pass into the conv states, so the live recurrent state is self-contained
  void flush_commit();
  // copy the recurrent state between the live buffers and a snapshot's rec buffer
  void rec_copy(id<MTLBlitCommandEncoder> bl, id<MTLBuffer> rec, bool to_snap, int df_slots);
  // the CPU side of take_snapshot / restore_snapshot: tokens, images, logits, positions, drafter context end
  Snap snap_meta(const std::string& name);
  void restore_meta(const Snap& x);
  Snap* find_snap(const std::string& name);
  void drop_snap(const std::string& name) {
    for (size_t i = 0; i < snaps.size(); ++i) if (snaps[i].name == name) { erase_snap(i); return; }
  }
  void erase_snap(size_t i) {
    Wiper::shred(queue, {snaps[i].rec, snaps[i].kv});
    snaps.erase(snaps.begin() + i);
  }
  void purge();  // reset(), and in a private process overwrite what the live state was; snapshots stay
  // the snapshot's size in bytes, or 0 if it does not fit in the memory budget even after evicting all others
  size_t take_snapshot(const std::string& name);
  void restore_snapshot(Snap& x0);

  // ------------------------------------------------------------ images (vision.mm, docs/vision.md)
  std::shared_ptr<Vision> vis;  // the tower; its kernels are compiled for the first image
  std::string vis_err; bool vis_checked = false;
  NSDictionary* kernel_macros = nil;  // what compile() built the kernels with
  std::map<std::string, id<MTLComputePipelineState>> P3;  // the kernels that use positions, with 3 axes
  std::vector<ImgSpan> live_imgs;     // the images in the live state
  id<MTLBuffer> rope_tab = nil;       // positions of its first rope_nd[0] tokens; nil: no images, text kernels
  int rope_nd[2] = {0, 0};            // later tokens: index + rope_nd[1]
  id<MTLBuffer> img_feat = nil, img_rows = nil;  // features for the prefill in progress, and a chunk's rows in them
  std::vector<int> img_at;            // feature row of token img_pos0 + i of that prefill, -1: text
  int img_pos0 = 0;
  const std::string& vision_error();  // "": this model takes images, else why not
  int image_token();
  int image_tokens(const ImageIn& im);
  void vision_compile();
  void vision_run(const ImageIn& im, id<MTLBuffer> out, int out_row);
  // Before a batched prefill of ids at n_tokens: run its images through the tower and add them to the live state.
  // Returns "" or why they were refused (the state is then unchanged). drop_features() after the prefill.
  std::string add_images(const std::vector<int>& ids, const std::vector<ImageIn>& imgs, double* ms);
  void drop_features();
  void set_positions();  // rope_tab from live_imgs
  std::string rope_kernel(const std::string& k, int i);
  void merge_images(int C, int pos0);

  // ------------------------------------------------------------ encoding helpers
  id<MTLComputeCommandEncoder> enc;
  StepP sp;
  int nt;
  std::string sfx() { return "_" + std::to_string(nt); }
  // row split (default 1; QW_RSPLIT=0 or --fast-rsplit 0 turns it off): a pass of nt > R rows runs hc_pre, hc_post and
  // out_inject as nt/R threadgroup rows of the R-row kernel (grid y), when R divides nt. Every token row's arithmetic
  // is the same as in the nt-row kernel (the kernels are row-invariant), so tokens and logits do not change; small
  // kernels whose cost grew with nt (per-row compute in few threadgroups) spread over the GPU instead. Default since
  // 2026-12-17: plain 1-token decode unchanged within noise on M5 Max and M4 Pro, verify passes 5-10% cheaper
  // (docs/design.md, fast exact mode).
  int rsplit = getenv("QW_RSPLIT") ? atoi(getenv("QW_RSPLIT")) : 1;
  // parallel sorted unique-expert list in route_tg (default 1; QW_PUNIQ=0 turns it off): the same list, built by all
  // threads instead of one
  int puniq = getenv("QW_PUNIQ") ? atoi(getenv("QW_PUNIQ")) : 1;
  int mvh = getenv("QW_MVH") ? atoi(getenv("QW_MVH")) : 0;
  // TILE mode (DX & 0x1000000): 8-row simdgroup-matrix blocks per simdgroup in the tiled dense kernels (1, 2 or 4)
  int tlb = getenv("QW_TLB") ? atoi(getenv("QW_TLB")) : 2;
  // TILE mode on M5+: the tiled kernels that have a tensor-op variant use it (QW_TLNX=1; needs tensor ops)
  int tlnx = getenv("QW_TLNX") ? atoi(getenv("QW_TLNX")) : 0;
  int ecap = getenv("QW_ECAP") ? atoi(getenv("QW_ECAP")) : 0;  // thousandths of the routing weight (ECAP)
  // approximate head (lossy, --fast-head): a 4-bit (8-bit model) or 2-bit (4-bit model) copy of lm_head scores the
  // vocab, the candidates within fh_delta logits of its maximum get exact logits (kernels.metal head_rescore)
  int fhead = getenv("QW_FHEAD") ? atoi(getenv("QW_FHEAD")) : 0;
  double fh_delta = getenv("QW_FHDELTA") ? atof(getenv("QW_FHDELTA")) : -1;  // -1: 4.0 (4-bit copy), 12.0 (2-bit: 8.0 missed once on prose 2K)
  id<MTLBuffer> fhW = nil, fhS = nil, fhB = nil, fhAlog = nil, fhStats = nil;
  // fhead 2 (certified head, exact): per vocab row the bound coefficient of kernels.metal head_cert, and device
  // scratch for its candidate ids and exact logits (NTMAX x vocab each)
  id<MTLBuffer> fhCerr = nil, fhCand = nil, fhCval = nil;
  double fh_build_s = 0;
  void fhead_build();
  // tiled: a TILE-mode kernel (DX & 0x1000000) reads each weight once for all nt rows, so it is not split
  void go_rows(const std::string& k, int tgs, int threads, bool tiled = false);
  void setq(const QMat& m, int i) {
    bind(m.buf, m.w, i); bind(m.sbuf, m.s, i + 1); bind(m.bbuf, m.b, i + 2);
  }
  void setsm(size_t off, int i) { bind(small, off * 4, i); }
  // bindings are recorded and applied at dispatch, so profile mode can give every dispatch its own encoder
  struct Bind { __unsafe_unretained id<MTLBuffer> b; size_t off; int idx; int nbytes; };
  std::vector<Bind> pend;
  std::vector<uint8_t> arena;
  void bind(id<MTLBuffer> b, size_t off, int idx) { pend.push_back(Bind{b, off, idx, -1}); }
  void bytes(const void* p, size_t n, int idx) {
    size_t o = arena.size();
    arena.resize(o + n);
    memcpy(arena.data() + o, p, n);
    pend.push_back(Bind{nil, o, idx, (int)n});
  }
  // profiling: one encoder per dispatch with start/end timestamps
  bool profile = false;
  id<MTLCommandBuffer> pcb;
  id<MTLCounterSampleBuffer> csb;
  std::vector<std::string> pnames;
  std::string pname_override;
  static const int PROF_SAMPLES = 4096;  // timestamp slots: two per dispatch
  void open_enc();
  void apply();
  long ndisp = 0;     // dispatches encoded so far
  double enc_s = 0;   // CPU seconds spent encoding passes
  // timing experiments only (outputs are garbage): QW_NULLK=1 runs an empty kernel in place of every dispatch,
  // QW_SKIP=a,b,... drops the dispatches whose kernel name starts with one of the prefixes
  const char* nullk = getenv("QW_NULLK");
  std::vector<std::string> skips = [] { std::vector<std::string> v; const char* e = getenv("QW_SKIP"); std::string x = e ? e : "", c;
    for (char ch : x + ",") { if (ch == ',') { if (!c.empty()) v.push_back(c); c.clear(); } else c += ch; } return v; }();
  void dispatch(const std::string& k, MTLSize grid, MTLSize tgsz, bool threads, id<MTLBuffer> ind = nil, size_t ind_off = 0);
  // QW_PSTAGE=1 with --profile: one command buffer per run of dispatches of the same stage, each committed and waited
  // for, its GPU time summed per stage: mometal's MOMETAL_QWEN4_PROFILE method, so the two engines' stage times compare
  bool pstage = getenv("QW_PSTAGE") != nullptr, pst_open = false;
  std::string pst_cur;
  std::map<std::string, double> pst_us;
  static std::string stage_of(const std::string& k);
  void pstage_flush();
  void pstage_cut(const std::string& k);
  void go(const std::string& k, int tgs, int threads) {
    dispatch(k, MTLSizeMake(tgs, 1, 1), MTLSizeMake(threads, 1, 1), false);
  }
  void go_threads(const std::string& k, int total, int tgsz) {
    dispatch(k, MTLSizeMake(total, 1, 1), MTLSizeMake(tgsz, 1, 1), true);
  }
  void step_bytes(int i) { bytes(&sp, sizeof(sp), i); }

  // hyper-connection of the nt rows of H starting at row h0 (pre: norm + down/inject projection; post: mix)
  void hc(const QMat& down, const QMat& inj, const QMat& up, size_t norm, id<MTLBuffer> out, int h0 = 0);
  // rows per simdgroup of mm4 and lm_head: 8 with the tile matvec (DX & 0x800000), whose row blocks must not straddle
  // two matrices
  int rps() const { return (dx & 0x800000) ? 8 : 4; }
  int mm4_rps() const;
  void mm4_check(const MM4P& p) const;
  void mm4(id<MTLBuffer> x, std::vector<std::pair<QMat, id<MTLBuffer>>> mats);
  void out_inject(int xm, id<MTLBuffer> x, size_t normw, const QMat& w);

  void layer(int li) { block(L[li], li); }
  // one decoder block over the nt rows of H; li is the layer index (PLE, probes, dumps), -1 for the MTP block
  void block(Layer& l, int li);

  // Encode one forward pass of nt tokens at positions pos0.. into cb. tokens come from tok_in (or the
  // previous argmax when chain). The argmax of every token lands in amax[ring_slot*8 + t].
  void encode_pass(id<MTLCommandBuffer> cb, int nt_, int pos0, int smode, bool chain, int chain_slot, int out_slot,
                   bool want_head, bool write_logits);
  void encode_pass_(id<MTLCommandBuffer> cb, int nt_, int pos0, int smode, bool chain, int chain_slot, int out_slot,
                    bool want_head, bool write_logits);

  // ------------------------------------------------------------ MTP passes
  // MTP entry p (its KV at position p) pairs the target's final state at p with token p+1, so the entry of the last
  // fed position waits for the next token: hkeep row 0 keeps that state (mtp_pend = 1 between calls).
  id<MTLBuffer> mtpE, mtpHn, hkeep, mtp_tok, mtp_logits;
  int mtp_pend = 0;
  // The live state holds a DFlash reply, whose positions have no MTP entries (dflash_loop keeps them only while --draft
  // auto probes): there the MTP head reads what an older request left, so its drafts are kept without a margin.
  bool mtp_gap = false;
  void begin(id<MTLCommandBuffer> cb);
  void end() { [enc endEncoding]; }
  void copy_buf(id<MTLBuffer> src, size_t so, id<MTLBuffer> dst, size_t dof, size_t nbytes);
  // Encode the MTP block (into the open encoder) over nr rows at positions pos0..pos0+nr-1: target states from hs
  // (rows of HCD bf16 at hs_off), the token after each row from tk (ints at tk_off). With head, the MTP mixer,
  // lm_head and argmax of the last row: the token lands in out (at out_off) and, with write_logits, its logits in
  // mtp_logits row lrow. Afterwards H holds the MTP block's own output state (what a chained draft step reads).
  void encode_mtp(int nr, int pos0, id<MTLBuffer> hs, size_t hs_off, id<MTLBuffer> tk, size_t tk_off, bool head = false,
                  id<MTLBuffer> out = nil, size_t out_off = 0, bool write_logits = false, int lrow = 0);
  // the pending MTP entry (last fed position, pos) once the token after it is known
  void mtp_flush_pending(int tok, int pos);
  // The end of a generate with pend MTP rows waiting (hkeep rows [0, pend), the last of them at position pos_end - 1;
  // toks[r] follows row r): enter all but the last, which moves to hkeep row 0 and waits for the next token. Between
  // calls at most one row waits: the callers hold only that row's token (mtp_flush_pending, the generate loops).
  int mtp_settle(int pend, const std::vector<int>& toks, int pos_end);

  // ------------------------------------------------------------ DFlash 2 passes (into the open encoder)
  void df_bytes(const DFP& p, int i) { bytes(&p, sizeof(p), i); }
  DFP dfp(int rows) { DFP p{}; p.rows = rows; p.W = df_W; p.eps = df_eps; p.mask_tok = df_mask; p.src_ld = S.HID; p.dst_ld = S.HID; p.cols = S.HID; return p; }
  // mm4 with an input offset, over nt rows (nt is set by the caller)
  void mm4o(id<MTLBuffer> x, size_t xoff, std::vector<std::pair<QMat, id<MTLBuffer>>> mats);
  // copy the tapped features of target rows (rows of src at stride src_ld bf16) into capture rows; mean: HC mean
  void df_capture(id<MTLBuffer> src, int pos0, int rows, size_t src_ld, int slot, bool mean);
  // enter n captured rows (capture rows r0.., positions pos0..) into the drafter's KV ring: fc, hidden_norm, k/v
  void encode_df_inject(int n, int pos0, id<MTLBuffer> cap, int r0);
  // draft nd tokens after the anchor tok_in[0] (at position df_n): they land in tok_in[1..nd]
  void encode_df_draft(int nd);

  // ------------------------------------------------------------ batched prefill: chunks of up to CMAX tokens per pass
  // Dense projections, hyper-connections, router and experts run as simdgroup-matrix matmuls over the whole chunk;
  // MoE pairs are grouped by expert so each expert's weights are read once per chunk tile; the gated-delta
  // recurrence, attention (dense and QSA sparse) and all norms/roundings reuse the decode math per token.
  int CMAX = getenv("QW_CMAX") ? atoi(getenv("QW_CMAX")) : 2048;
  int PMIN = getenv("QW_PMIN") ? atoi(getenv("QW_PMIN")) : 16;  // shorter prompts use the 8-token passes
  int prefill_mode = getenv("QW_PREFILL") ? (std::string(getenv("QW_PREFILL")) == "old" ? 1 : 2) : 0;
  static const int ATT_SUB = 128, BMG = 32;
  bool pb_ready = false;
  id<MTLBuffer> pTok, pH, pSsq, pRinv, pProj, pUp, pMixed, pQkv, pConv, pZ, pBa, pY, pGx, pBr, pK, pV, pIr, pQ, pIQ, pAx;
  id<MTLBuffer> pO, pML, pSel, pScores, pEmb, pPk, pPv, pPend, pSg, pLog, pRe, pRsc, pRsh, pList, pTiles, pArgs, pHout, pYd;
  void ensure_pbuf();
  struct QPh { uint64_t ew, es; uint32_t M, N, K, ldx, ldy, xmul, xadd, ymul, yadd, xdiv, ks; };
  static QPh qp(int M, int N, int K, int ldx, int ldy) { return QPh{0, 0, (uint32_t)M, (uint32_t)N, (uint32_t)K, (uint32_t)ldx, (uint32_t)ldy, 1, 0, 1, 0, 1, 1}; }
  id<MTLBuffer> pPart;
  static const size_t PART_BYTES = (size_t)32 << 20;
  // k: kernel host name; em 2 tiles are 32 outputs wide; args_off >= 0: grouped, indirect dispatch
  void qmm(const char* k, int bm, id<MTLBuffer> X, size_t xo, const QMat& w, const QMat* w2, id<MTLBuffer> Y, size_t yo,
           const QPh& q, size_t mult = 0, long args_off = -1);
  void hc_p(int C, uint32_t npart, const QMat& down, const QMat& inj, const QMat& up, size_t norm, id<MTLBuffer> out);
  void layer_p(int li, int C, int pos0, uint32_t& npart) { block_p(L[li], li, C, pos0, npart); }
  void block_p(Layer& l, int li, int C, int pos0, uint32_t& npart);
  // one chunk of C tokens at pos0 (tokens already in pTok); with want_head, the logits of the last token land in
  // logits row 0 and its argmax in amax[0]
  // next_tok: the token after the chunk (the next chunk's first), or -1 at the end of the prompt (MTP entries only)
  void encode_prefill_chunk(id<MTLCommandBuffer> cb, int C, int pos0, bool want_head, int next_tok = -1);
#include "prefill_sg.inc"
  // ------------------------------------------------------------ fast mode (--fast; lossy, off by default)
  // Fast verify (QW_FASTVP=1): a DFlash verify pass of C = 1 + drafts rows (C <= NTMAX) through the batched prefill
  // kernels, whose matmuls read each weight once for all rows. An exact pass through the decode kernels costs 3.75x
  // a 1-row pass at 8 rows (M5 Max, 4-bit, 2K, --verify-bench): about 37% of the added time is the MoE (8 rows reach
  // 28.7 distinct experts per layer instead of 8), the rest the dense kernels' per-row arithmetic (--profile;
  // docs/design.md, adaptive width). Rollback works as after a decode verify pass: the delta state
  // is written to one slot per row (smode 0), the conv and PLE rows stay pending in dpend/ppend for the next pass's
  // commit, KV is overwritten by position. The head runs on every row (logits + argmax into amax[out_slot]).
  // The prefill matmuls sum in a different order than the decode matvecs, so a verified row is not bit-identical
  // to sequential decode: near-ties can resolve differently. That is the lossy part.
  bool pverify = false;
  id<MTLBuffer> pFvGU = nil;  // fast verify: fp32 shared-expert gate/up rows
  int fast_head = getenv("QW_FASTHEAD") ? atoi(getenv("QW_FASTHEAD")) : 1;  // 1: batched head (qmm_f + argmax_rows)
  int fvk_tg = getenv("QW_FVKTG") ? atoi(getenv("QW_FVKTG")) : 512;   // fast verify: split-K threadgroup goal
  int fvk_min = getenv("QW_FVKMIN") ? atoi(getenv("QW_FVKMIN")) : 128;  // fast verify: smallest K slice
  void encode_verify_p(id<MTLCommandBuffer> cb, int C, int pos0, int out_slot);
  // relaxed acceptance (margin in logits, 0 = exact argmax; --fast-accept / QW_FASTACC through preset_apply): draft d
  // at verify row r is kept when the target's logit for d is within the margin of the row's maximum (the same
  // normalizer, so a log-prob margin)
  int fast_vp = getenv("QW_FASTVP") ? atoi(getenv("QW_FASTVP")) : 0;
  double fast_margin = 0.0;
  bool margin_mtp = false, margin_df = false;  // a request may draft with MTP / DFlash and a margin (preset_apply)
  int fast_relaxed = 0;  // drafts kept that were not the verify row's argmax
  double fast_slope = getenv("QW_FASTSLOPE") ? atof(getenv("QW_FASTSLOPE")) : 0.12;
  // near-tie guard (QW_FASTGUARD = tau in logits, 0 = off): a fast-verified row whose top-2 logit gap is below tau may
  // have its argmax flipped by the batched kernels' summation order, so its token is not taken from the fast pass:
  // the round keeps the rows before it and the next step decides that token with an exact decode pass
  double fast_guard = getenv("QW_FASTGUARD") ? atof(getenv("QW_FASTGUARD")) : 0.0;
  int fast_guarded = 0;  // rounds cut by the guard (each followed by one exact decode step)
  // prompt lookup in DFlash rounds (pld_n > 0, --fast-pld N): when the last N tokens (2 or 3) occurred earlier in the
  // prompt or output, the round drafts the up to pld_k tokens that followed that earlier occurrence instead of running
  // the drafter. Lossless (a draft only decides what the verify pass checks); saves the drafter pass on those rounds.
  int pld_n = getenv("QW_PLD") ? atoi(getenv("QW_PLD")) : 0;
  int pld_k = getenv("QW_PLDK") ? atoi(getenv("QW_PLDK")) : 4;
  int pld_rounds = 0, pld_drafted = 0, pld_accepted = 0;
  // max - second max of a logits row (0 when the maximum is tied); 16 lanes of (max, second), ~30 us per row on M5
  static float top2_gap(const float* L, int vocab);
  bool draft_ok(const int* va, const int* ti, const float* lg, int r, double margin) const;

  // MTP entries of a prefill chunk, batched like the chunk: row t pairs the target state at pos0+t (pH) with token
  // pos0+t+1. The prompt's last row waits in hkeep for the token after it.
  void encode_prefill_mtp(int C, int pos0, int next_tok);
  // The entry of the last token before a batched prefill (hkeep row 0, position pos), whose next token, tok, starts it.
  // mtp_flush_pending writes it with the decode kernels, which do not give the batched ones' bits. That cannot change
  // exact output, but with a margin the drafts would depend on where a cached prefix ends. So when requests can draft
  // with MTP and a margin, the batched kernels write it, as in one prefill of the whole prompt.
  void mtp_flush_batched(int tok, int pos);
  int prefill_batched(const std::vector<int>& toks, int pos0);

  // ------------------------------------------------------------ prefill: batched, or chunks of 8 (then 4,2,1), one CB
  // with a DFlash drafter, the last df_W prompt positions' tapped features are captured and entered into its KV ring
  int prefill(const std::vector<int>& toks, int pos0, bool write_logits);
  int prefill_(const std::vector<int>& toks, int pos0, bool write_logits);
  void encode_pass_tok(id<MTLCommandBuffer> cb, int c, int pos0, int tok_slot, bool head, bool write_logits);
  size_t tok_off = 0;
  int last_c = 1;

  // ------------------------------------------------------------ serve-mode operations on the live state
  // append ids to the live state; leaves the logits for the next token in nextlog
  void live_prefill(const std::vector<int>& ids);
  struct SampleP { float temperature = 0.f, top_p = 1.f, min_p = 0.f; int top_k = 0; uint64_t seed = 0; };
  static int argmax_first(const float* lg, int vocab);
  // The sampling distribution: temperature, then top-k, softmax, top-p, min-p. idx is sorted by probability, w holds
  // the unnormalised weights of the kept tokens and tot their sum.
  struct Dist { std::vector<int> idx; std::vector<double> w; double tot = 0; };
  // a logit as the samplers order it: not a number counts as -infinity (it would break the sort's ordering)
  static float lkey(float x) { return x == x ? x : -INFINITY; }
  // below this logits / temperature can leave the range of a float; the distribution is the argmax long before
  static constexpr float MIN_TEMP = 1e-30f;
  static Dist dist(const float* lg, int vocab, const SampleP& p);
  static int draw(const Dist& d, std::mt19937_64& rng);
  static int sample(const float* lg, int vocab, const SampleP& p, std::mt19937_64& rng);
  // Speculative sampling (Leviathan et al. 2023, Chen et al. 2023): draft d was drawn from q. Accept it with
  // probability min(1, p(d) / q(d)); otherwise draw the replacement from max(0, p - q), renormalised. The emitted token
  // is then distributed exactly as p. qv is q as a dense probability vector.
  static bool spec_accept(const Dist& p, const std::vector<double>& qv, int d, std::mt19937_64& rng, int* repl);
  // spec_accept with q given sparsely: nq (token, probability) pairs, zero elsewhere (Muse Glimmer's drafter)
  static bool spec_accept_sparse(const Dist& p, const int* qidx, const float* qp, int nq, int d, std::mt19937_64& rng,
                                 int* repl);
  static std::vector<double> dense(const Dist& d, int vocab);

  // serve-mode streaming (docs/protocol.md, generate "stream"): when set, live_generate hands over tokens as they become
  // known, after the pass that produced them has completed (no extra sync), never past the first stop token. A true
  // return stops generation as if maxn were reached: every token handed over is still fed. Reset per request.
  std::function<bool(const int*, int)> on_tokens;
  size_t streamed = 0;
  bool stream_out(const std::vector<int>& out, int stop_at);
  // ------------------------------------------------------------ generation on the live state
  struct GenStats {
    int passes = 0, drafted = 0, accepted = 0;
    int drafted_at[NTMAX] = {}, accepted_at[NTMAX] = {};    // by draft position
    int verify_n[NTMAX + 1] = {};                            // verify passes by tokens per pass
    double gpu_draft_s = 0, gpu_verify_s = 0, gpu_verify_at[NTMAX + 1] = {};
    std::vector<double> tok_t;                               // wall time at which each token after the first was known
  };
  GenStats gs;
  int mtp_wrong = getenv("QW_MTP_WRONG") ? atoi(getenv("QW_MTP_WRONG")) : 0;  // test: 1 every draft wrong, 2 some

  // Generate up to maxn tokens. Every emitted token is fed (feed_final: the last one too, so the live state holds it
  // and nextlog the logits after it). Unconstrained plain greedy chains two passes on the GPU argmax.
  // Prompt lookup (spec) works for greedy and JSON requests. MTP also supports ordinary sampling.
  // With a grammar, JsonSampler decides every emitted token from the target row, even during verification.
  std::vector<int> live_generate(int maxn, const SampleP& sp_, const std::vector<int>& stop_ids, bool& hit_stop,
                                 int spec = 0, int mtp = 0, bool feed_final = true, JsonConstraint* grammar = nullptr);
  // DFlash 2 speculative decoding (greedy or constrained). Each round: enter the rows the last verify kept into the drafter's KV
  // ring, draft up to df_k tokens after the anchor (the last emitted token) in one drafter pass, then verify anchor +
  // drafts in one target pass (smode 0, delta state per row) that also captures the rows' tapped features. The
  // longest agreeing prefix plus the target's next token is kept. The verify pass runs the decode kernels, whose
  // per-row arithmetic does not depend on the pass width (MTLMathModeSafe), so the output equals plain greedy
  // decode token for token. Invariant at the top of the loop: every emitted token but the last is fed.
  template <typename StopF>
  void dflash_loop(std::vector<int>& out, int& stop_at, int maxn, bool feed_final, StopF is_stop, JsonSampler* json);
  int df_wrong = getenv("QW_DF_WRONG") ? atoi(getenv("QW_DF_WRONG")) : 0;  // test: 1 every draft wrong, 2 some
  const bool df_trace = getenv("QW_DFTRACE") != nullptr;  // print every DFlash round's width and time
  int df_adapt = getenv("QW_DFADAPT") ? atoi(getenv("QW_DFADAPT")) : 1;  // 0: always draft df_k
  int df_vocab = getenv("QW_DFVOCAB") ? atoi(getenv("QW_DFVOCAB")) : 65536;  // token ids the drafter scores
  double df_alpha = getenv("QW_DFALPHA") ? atof(getenv("QW_DFALPHA")) : 0.03;  // acceptance-rate EMA weight
  double df_hyst = getenv("QW_DFHYST") ? atof(getenv("QW_DFHYST")) : 0.9;    // keep drafting above this x plain
  int df_auto = 0;        // --draft auto: DFlash or MTP per run, after probing both (needs --mtp-weights)
  int df_autop = getenv("QW_DFAUTOP") ? atoi(getenv("QW_DFAUTOP")) : 24;  // auto: probe rounds
  int df_mtp_rounds = 0;  // auto mode: probe rounds that drafted with the MTP head
  int df_auto_pick = 0;   // auto mode: 1 DFlash, 2 MTP (0: the run ended while probing)
  double df_auto_rate[2] = {0, 0};  // auto mode: probe tokens per wall ms of DFlash, MTP
  int df_sel = getenv("QW_DFSEL") ? atoi(getenv("QW_DFSEL")) : 0;  // 1: candidate selector walk (no gain at width 2-3 on M5 Max)
  int df_split = getenv("QW_DFSPLIT") ? atoi(getenv("QW_DFSPLIT")) : 0;  // 1: draft and verify in separate buffers

  // Speculative decoding. Each round verifies the next token plus up to K drafts in one pass and keeps the longest
  // prefix the model agrees with (greedy) or the speculative-sampling prefix (sampled), so the output is the target's
  // own: a verify pass reproduces sequential decode bit for bit (MTLMathModeSafe, see docs/design.md). The conv rows are
  // committed and the delta-state slot advanced only for kept tokens; KV is overwritten by position. Drafts come from
  // the MTP head (use_mtp) or prompt lookup. With an MTP head loaded, every round first enters the MTP entries of the
  // positions the last pass kept (drafting or not), so they stay complete for later requests.
  // Invariant at the top of the loop: every emitted token but the last is fed, none of them is a stop.
  template <typename StopF>
  void spec_loop(std::vector<int>& out, int& stop_at, int maxn, const SampleP& sp_, std::mt19937_64& rng, int K,
                 bool use_mtp, bool feed_final, StopF is_stop, JsonSampler* json, int fed0 = 0, const std::vector<int>* ptok0 = nullptr);


  // One pass with an encoder per dispatch and GPU timestamps; prints time per kernel family.
  void profile_pass(int nt_, int pos0);
  // false (nothing encoded) when the device has no timestamp counters
  template <typename F> bool profile_run(F&& encode, const char* what, int nt_, int pos0) {
    id<MTLCounterSet> ts = nil;
    for (id<MTLCounterSet> c in dev.counterSets) if ([c.name isEqualToString:MTLCommonCounterSetTimestamp]) ts = c;
    if (!ts) { fprintf(stderr, "[profile] no timestamp counters\n"); return false; }
    MTLCounterSampleBufferDescriptor* d = [MTLCounterSampleBufferDescriptor new];
    d.counterSet = ts; d.storageMode = MTLStorageModeShared; d.sampleCount = PROF_SAMPLES;
    NSError* err = nil;
    csb = [dev newCounterSampleBufferWithDescriptor:d error:&err];
    if (!csb) { fprintf(stderr, "[profile] %s\n", err.localizedDescription.UTF8String); return false; }
    profile = true; pnames.clear();
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    if (pstage) {
      pst_us.clear();
      encode(cb);
      pstage_flush();
      profile = false;
      double tot = 0;
      for (auto& a : pst_us) tot += a.second;
      fprintf(stderr, "[profile] %s nt=%d pos=%d: stage command buffers, sum %.1f us\n", what, nt_, pos0, tot);
      for (auto& a : pst_us) fprintf(stderr, "  %-14s %8.1f us  %5.1f%%\n", a.first.c_str(), a.second, 100 * a.second / tot);
      return true;
    }
    encode(cb);
    profile = false;
    MTLTimestamp c0, g0, c1, g1;
    [dev sampleTimestamps:&c0 gpuTimestamp:&g0];
    [cb commit];
    wait_ok(cb, "profile");
    [dev sampleTimestamps:&c1 gpuTimestamp:&g1];
    double ns_per_tick = g1 > g0 ? (double)(c1 - c0) / (double)(g1 - g0) : 1.0;
    NSData* r = [csb resolveCounterRange:NSMakeRange(0, 2 * pnames.size())];
    const MTLCounterResultTimestamp* t = (const MTLCounterResultTimestamp*)r.bytes;
    std::map<std::string, std::pair<double, int>> agg;
    double tot = 0;
    for (size_t i = 0; i < pnames.size(); ++i) {
      double us = (double)(t[2 * i + 1].timestamp - t[2 * i].timestamp) * ns_per_tick / 1e3;
      std::string k = pnames[i];
      size_t u = k.rfind('_');
      if (u != std::string::npos) k = k.substr(0, u);
      agg[k].first += us; agg[k].second += 1; tot += us;
    }
    double span = (double)(t[2 * pnames.size() - 1].timestamp - t[0].timestamp) * ns_per_tick / 1e3;
    fprintf(stderr, "[profile] %s nt=%d pos=%d: %zu dispatches, sum of kernel times %.1f us, span %.1f us (GPU cb %.1f us)\n",
            what, nt_, pos0, pnames.size(), tot, span, (cb.GPUEndTime - cb.GPUStartTime) * 1e6);
    std::vector<std::pair<double, std::string>> v;
    for (auto& a : agg) v.push_back({a.second.first, a.first});
    std::sort(v.rbegin(), v.rend());
    for (auto& a : v) fprintf(stderr, "  %-16s %8.1f us  %5.1f%%  x%d\n", a.second.c_str(), a.first, 100 * a.first / tot, agg[a.second].second);
    return true;
  }
};
