// Breeze TTS 2 CLI, JSON-lines `serve` protocol (with cancel & streaming float32 PCM), and CPU selftests.
#include "breeze.h"

namespace {

// Strict base64 encoder (for float32 PCM chunks over stdin/stdout JSON lines)
std::string b64_encode(const uint8_t* data, size_t n) {
  static const char T[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((n + 2) / 3) * 4);
  for (size_t i = 0; i < n; i += 3) {
    uint32_t v = (uint32_t)data[i] << 16;
    if (i + 1 < n) v |= (uint32_t)data[i + 1] << 8;
    if (i + 2 < n) v |= (uint32_t)data[i + 2];
    out.push_back(T[(v >> 18) & 63]);
    out.push_back(T[(v >> 12) & 63]);
    out.push_back((i + 1 < n) ? T[(v >> 6) & 63] : '=');
    out.push_back((i + 2 < n) ? T[v & 63] : '=');
  }
  return out;
}

std::string json_escape(const std::string& s) {
  std::string r;
  r.reserve(s.size() + 8);
  for (unsigned char c : s) {
    if (c == '"') r += "\\\"";
    else if (c == '\\') r += "\\\\";
    else if (c == '\n') r += "\\n";
    else if (c == '\r') r += "\\r";
    else if (c == '\t') r += "\\t";
    else if (c < 0x20) {
      char buf[8];
      int k = snprintf(buf, sizeof(buf), "\\u%04x", c);
      if (k > 0) r.append(buf, (size_t)k);
    } else r.push_back((char)c);
  }
  return r;
}

void write_line(const std::string& s) {
  fwrite(s.data(), 1, s.size(), stdout);
  fputc('\n', stdout);
  fflush(stdout);
}

void reply_err(const std::string& msg) {
  write_line("{\"ok\":false,\"error\":\"" + json_escape(msg) + "\"}");
}

bool parse_int_array(const JV* v, int lo, int hi, std::vector<int>& out, std::string& err, const char* name) {
  if (!v) return true;
  if (v->t != JV::ARR) { err = std::string(name) + " must be an array of integers"; return false; }
  out.clear();
  out.reserve(v->a.size());
  for (const JV& e : v->a) {
    long long x = 0;
    if (!e.is_int(lo, hi, &x)) { err = std::string(name) + " contains invalid or out-of-range integer"; return false; }
    out.push_back((int)x);
  }
  return true;
}

std::vector<int> load_ids_arg(const std::string& arg) {
  std::vector<int> out;
  FILE* f = fopen(arg.c_str(), "rb");
  std::string txt;
  if (f) {
    char buf[4096];
    while (size_t n = fread(buf, 1, sizeof(buf), f)) txt.append(buf, n);
    fclose(f);
  } else {
    txt = arg; // allow inline comma/space-separated ids
  }
  const char* p = txt.c_str();
  while (*p) {
    while (*p && (isspace((unsigned char)*p) || *p == ',')) ++p;
    if (!*p) break;
    char* end = nullptr;
    long v = strtol(p, &end, 10);
    if (end == p) die("breeze: malformed id in %s", arg.c_str());
    out.push_back((int)v);
    p = end;
  }
  return out;
}

std::vector<int32_t> load_i32_bin(const std::string& path) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) die("breeze: cannot open %s", path.c_str());
  fseek(f, 0, SEEK_END);
  long sz = ftell(f);
  fseek(f, 0, SEEK_SET);
  if (sz < 0 || (sz % 4) != 0) { fclose(f); die("breeze: bad i32 file %s", path.c_str()); }
  std::vector<int32_t> v((size_t)sz / 4);
  if (!v.empty() && fread(v.data(), 4, v.size(), f) != v.size()) { fclose(f); die("breeze: short read %s", path.c_str()); }
  fclose(f);
  return v;
}

bool stdin_has_data() {
  struct pollfd pfd{};
  pfd.fd = STDIN_FILENO;
  pfd.events = POLLIN;
  return poll(&pfd, 1, 0) > 0 && (pfd.revents & (POLLIN | POLLHUP));
}

// ------------------------------------------------------------------ JSON-lines Serve Loop
int run_serve(Breeze& br) {
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    JP jp{line.data(), line.data() + line.size()};
    JV req = jp.doc();
    if (jp.bad || req.t != JV::OBJ) { reply_err("invalid JSON object"); continue; }
    const JV* cmdv = req.get("cmd");
    if (!cmdv || cmdv->t != JV::STR) { reply_err("missing string field cmd"); continue; }
    const std::string& cmd = cmdv->s;

    if (cmd == "info") {
      char buf[512];
      int n = snprintf(buf, sizeof(buf),
          "{\"ok\":true,\"model_type\":\"breeze_tts\",\"protocol\":1,\"stream\":true,"
          "\"sample_rate\":%d,\"num_codebooks\":%d,\"vocab_size\":%d,\"codec_vocab_size\":%d,"
          "\"upsample_rate\":%d,\"max_ctx\":%d,\"cached_voices\":%zu}",
          br.S.sample_rate, br.S.num_codebooks, br.S.vocab_size, br.S.codec_vocab_size,
          br.S.upsample_rate, br.max_ctx, br.prefix_map.size());
      if (n <= 0 || n >= (int)sizeof(buf)) die("breeze: info format overflow");
      write_line(std::string(buf, (size_t)n));
      continue;
    }
    if (cmd == "cancel") {
      write_line("{\"ok\":true}");
      continue;
    }
    if (cmd == "clear_cache") {
      br.prefix_lru.clear();
      br.prefix_map.clear();
      br.prefix_bytes = 0;
      write_line("{\"ok\":true}");
      continue;
    }
    const bool check = cmd == "check";  // validate a synthesize request without running it
    if (cmd != "synthesize" && !check) {
      reply_err("unknown cmd: " + cmd);
      continue;
    }

    // Strict validation of synthesize request
    BreezeReq r;
    std::string err;
    const JV* cids = req.get("cond_ids");
    if (!cids || !parse_int_array(cids, 0, br.S.te_vocab - 1, r.cond_ids, err, "cond_ids") || r.cond_ids.empty()) {
      reply_err(err.empty() ? "cond_ids must be a non-empty array of integers" : err);
      continue;
    }
    if (!parse_int_array(req.get("uncond_ids"), 0, br.S.te_vocab - 1, r.uncond_ids, err, "uncond_ids")) {
      reply_err(err); continue;
    }
    if (!parse_int_array(req.get("ref_text_ids"), 0, br.S.te_vocab - 1, r.ref_text_ids, err, "ref_text_ids")) {
      reply_err(err); continue;
    }
    if (const JV* v = req.get("ref_audio_path")) {
      if (v->t == JV::STR) r.ref_audio_path = v->s;
      else if (v->t != JV::NUL) { reply_err("ref_audio_path must be string or null"); continue; }
    }
    if (const JV* v = req.get("voice_key")) {
      if (v->t == JV::STR) r.voice_key = v->s;
      else if (v->t != JV::NUL) { reply_err("voice_key must be string or null"); continue; }
    }
    if (const JV* v = req.get("cfg_scale")) {
      if (v->t != JV::NUM || v->n <= 0.0 || v->n > 20.0) { reply_err("cfg_scale must be in (0, 20]"); continue; }
      r.cfg_scale = (float)v->n;
    }
    if (const JV* v = req.get("temperature")) {
      if (v->t != JV::NUM || v->n < 0.0 || v->n > 10.0) { reply_err("temperature must be in [0, 10]"); continue; }
      r.temperature = (float)v->n;
    }
    if (const JV* v = req.get("top_p")) {
      if (v->t != JV::NUM || v->n <= 0.0 || v->n > 1.0) { reply_err("top_p must be in (0, 1]"); continue; }
      r.top_p = (float)v->n;
    }
    if (const JV* v = req.get("top_k")) {
      long long x = 0;
      if (!v->is_int(0, 65536, &x)) { reply_err("top_k must be int in [0, 65536]"); continue; }
      r.top_k = (int)x;
    }
    if (const JV* v = req.get("repetition_penalty")) {
      if (v->t != JV::NUM || v->n <= 0.0 || v->n > 10.0) { reply_err("repetition_penalty must be in (0, 10]"); continue; }
      r.repetition_penalty = (float)v->n;
    }
    if (const JV* v = req.get("seed")) {
      long long x = 0;
      if (v->t == JV::NUL) {
        r.seed = (uint64_t)std::random_device{}();
      } else if (v->is_int(0, LLONG_MAX, &x)) {
        r.seed = (uint64_t)x;
      } else { reply_err("seed must be non-negative int or null"); continue; }
    }
    if (const JV* v = req.get("max_tokens")) {
      long long x = 0;
      if (!v->is_int(1, br.max_ctx - 1, &x)) { reply_err("max_tokens out of range"); continue; }
      r.max_tokens = (int)x;
    }
    if (const JV* v = req.get("stream")) {
      if (v->t != JV::BOOL) { reply_err("stream must be bool"); continue; }
      r.stream = v->n != 0.0;
    }
    if (const JV* v = req.get("first_chunk_frames")) {
      long long x = 0;
      if (!v->is_int(1, br.max_chunk, &x)) { reply_err("first_chunk_frames out of range"); continue; }
      r.first_chunk_frames = (int)x;
    }
    if (const JV* v = req.get("chunk_frames")) {
      long long x = 0;
      if (!v->is_int(1, br.max_chunk, &x)) { reply_err("chunk_frames out of range"); continue; }
      r.chunk_frames = (int)x;
    }
    if (const JV* v = req.get("max_audio_s")) {
      if (v->t != JV::NUL && (v->t != JV::NUM || v->n <= 0.0 || v->n > 3600.0)) {
        reply_err("max_audio_s must be in (0, 3600] or null"); continue;
      }
      if (v->t == JV::NUM) r.max_audio_s = (float)v->n;
    }
    if (const JV* v = req.get("max_pause_s")) {
      if (v->t != JV::NUM || v->n > 60.0 || (v->n < 0.0 && v->n != -1.0)) {
        reply_err("max_pause_s must be in [0, 60] or -1 (keep every pause)"); continue;
      }
      r.max_pause_s = (float)v->n;
    }
    if (const JV* v = req.get("stop_silence_s")) {
      if (v->t != JV::NUM || v->n < 0.0 || v->n > 60.0) { reply_err("stop_silence_s must be in [0, 60]"); continue; }
      r.stop_silence_s = (float)v->n;
    }
    if (!r.ref_audio_path.empty()) {
      std::string werr;
      if (!read_wav_mono_24k(r.ref_audio_path, r.ref_pcm, werr)) {
        reply_err(werr);
        continue;
      }
    }
    err = br.too_long(r, r.ref_pcm.size());
    if (!err.empty()) { reply_err(err); continue; }
    if (check) { write_line("{\"ok\":true}"); continue; }

    std::vector<float> all_pcm;
    BreezeStats st = br.generate(
        r,
        [&](const float* pcm, int n_samples, int n_frames) -> bool {
          if (r.stream) {
            std::string b64 = b64_encode((const uint8_t*)pcm, (size_t)n_samples * 4);
            char hdr[160];
            int k = snprintf(hdr, sizeof(hdr), "{\"event\":\"audio\",\"samples\":%d,\"frames\":%d,\"f32_b64\":\"",
                             n_samples, n_frames);
            if (k <= 0 || k >= (int)sizeof(hdr)) die("breeze: audio event header overflow");
            std::string ev(hdr, (size_t)k);
            ev += b64;
            ev += "\"}";
            write_line(ev);
          } else {
            all_pcm.insert(all_pcm.end(), pcm, pcm + n_samples);
          }
          return true;
        },
        [&]() -> bool { return r.stream && stdin_has_data(); });

    std::string out_line;
    char meta[512];
    int k = snprintf(meta, sizeof(meta),
        "{\"ok\":true,\"frames\":%d,\"samples\":%d,\"sample_rate\":%d,"
        "\"prompt_ms\":%.2f,\"decode_ms\":%.2f,\"codec_ms\":%.2f,\"ttfa_ms\":%.2f,"
        "\"total_ms\":%.2f,\"rtf\":%.4f,\"cache_hit\":%s,\"cancelled\":%s,"
        "\"stop\":\"%s\",\"trimmed_samples\":%d",
        st.frames, st.samples, br.S.sample_rate,
        st.prompt_ms, st.decode_ms, st.codec_ms, st.ttfa_ms,
        st.total_ms, st.rtf, st.cache_hit ? "true" : "false", st.cancelled ? "true" : "false",
        st.stop, st.trimmed_samples);
    if (k <= 0 || k >= (int)sizeof(meta)) die("breeze: reply format overflow");
    out_line.assign(meta, (size_t)k);
    if (!r.stream) {
      out_line += ",\"f32_b64\":\"";
      out_line += b64_encode((const uint8_t*)all_pcm.data(), all_pcm.size() * 4);
      out_line += "\"";
    }
    out_line += "}";
    write_line(out_line);
  }
  return 0;
}

} // namespace

// ------------------------------------------------------------------ CLI Entry Point
int breeze_main(int argc, char** argv) {
  bool is_serve = (argc > 1 && std::string(argv[1]) == "serve");
  std::string model_dir, cond_ids_arg, uncond_ids_arg, ref_ids_arg, ref_audio, voice_key;
  std::string out_wav, dump_te, dump_ref_codes, decode_codes, tf_codes, dump_bb_logits, dump_dd_logits;
  bool cache_check = false;
  int max_ctx = 1536, warmup = 0, bench = 1;
  BreezeReq req;

  auto need = [&](int& i, const char* f) -> std::string {
    if (i + 1 >= argc) die("breeze: missing value for %s", f);
    return argv[++i];
  };
  for (int i = is_serve ? 2 : 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--model") model_dir = need(i, "--model");
    else if (a == "--ctx") max_ctx = atoi(need(i, "--ctx").c_str());
    else if (a == "--cond-ids") cond_ids_arg = need(i, "--cond-ids");
    else if (a == "--uncond-ids") uncond_ids_arg = need(i, "--uncond-ids");
    else if (a == "--ref-text-ids") ref_ids_arg = need(i, "--ref-text-ids");
    else if (a == "--ref-audio") ref_audio = need(i, "--ref-audio");
    else if (a == "--voice-key") voice_key = need(i, "--voice-key");
    else if (a == "--cfg") req.cfg_scale = (float)atof(need(i, "--cfg").c_str());
    else if (a == "--temp") req.temperature = (float)atof(need(i, "--temp").c_str());
    else if (a == "--top-p") req.top_p = (float)atof(need(i, "--top-p").c_str());
    else if (a == "--top-k") req.top_k = atoi(need(i, "--top-k").c_str());
    else if (a == "--rep-penalty") req.repetition_penalty = (float)atof(need(i, "--rep-penalty").c_str());
    else if (a == "--seed") req.seed = (uint64_t)strtoull(need(i, "--seed").c_str(), nullptr, 10);
    else if (a == "--max-tokens") req.max_tokens = atoi(need(i, "--max-tokens").c_str());
    else if (a == "--stream") req.stream = true;
    else if (a == "--first-chunk") req.first_chunk_frames = atoi(need(i, "--first-chunk").c_str());
    else if (a == "--chunk") req.chunk_frames = atoi(need(i, "--chunk").c_str());
    else if (a == "--max-audio-s") req.max_audio_s = (float)atof(need(i, "--max-audio-s").c_str());
    else if (a == "--max-pause-s") req.max_pause_s = (float)atof(need(i, "--max-pause-s").c_str());
    else if (a == "--stop-silence-s") req.stop_silence_s = (float)atof(need(i, "--stop-silence-s").c_str());
    else if (a == "--out-wav") out_wav = need(i, "--out-wav");
    else if (a == "--warmup") warmup = atoi(need(i, "--warmup").c_str());
    else if (a == "--bench") bench = atoi(need(i, "--bench").c_str());
    else if (a == "--dump-text-emb") dump_te = need(i, "--dump-text-emb");
    else if (a == "--dump-ref-codes") dump_ref_codes = need(i, "--dump-ref-codes");
    else if (a == "--decode-codes") decode_codes = need(i, "--decode-codes");
    else if (a == "--tf-codes") tf_codes = need(i, "--tf-codes");
    else if (a == "--dump-bb-logits") dump_bb_logits = need(i, "--dump-bb-logits");
    else if (a == "--dump-depth-logits") dump_dd_logits = need(i, "--dump-depth-logits");
    else if (a == "--cache-check") cache_check = true;
    else if (a == "--quiet" || a == "--exact-plain") {}
    else die("breeze: unknown option %s", a.c_str());
  }
  if (model_dir.empty()) die("usage: eryth %s--model DIR ...", is_serve ? "serve " : "");

  double t0 = now_s();
  Breeze br;
  br.init(model_dir, max_ctx);
  fprintf(stderr, "[breeze] loaded %s in %.2f s (bb=%dL/%d dd=%dL/%d te=%dL/%d)\n",
          model_dir.c_str(), now_s() - t0, br.S.bb_nl, br.S.bb_h, br.S.dd_nl, br.S.dd_h, br.S.te_nl, br.S.te_h);

  if (is_serve) return run_serve(br);

  // Diagnostic modes
  if (!dump_te.empty()) {
    std::vector<int> ids = load_ids_arg(cond_ids_arg);
    std::vector<float> emb = br.run_text_encoder_f32(ids);
    FILE* f = fopen(dump_te.c_str(), "wb");
    if (!f) die("breeze: cannot write %s", dump_te.c_str());
    fwrite(emb.data(), 4, emb.size(), f);
    fclose(f);
    fprintf(stderr, "[breeze] dumped text_emb [%zu, %d] to %s\n", ids.size(), br.S.bb_h, dump_te.c_str());
    return 0;
  }
  if (!dump_ref_codes.empty()) {
    std::vector<float> pcm; std::string err;
    if (!read_wav_mono_24k(ref_audio, pcm, err)) die("breeze: %s", err.c_str());
    double t1 = now_s();
    std::vector<int32_t> codes = br.encode_mimi_ref(pcm);
    fprintf(stderr, "[breeze] mimi encoded %zu samples -> %zu frames in %.2f ms\n",
            pcm.size(), codes.size() / br.S.num_codebooks, (now_s() - t1) * 1e3);
    FILE* f = fopen(dump_ref_codes.c_str(), "wb");
    if (!f) die("breeze: cannot write %s", dump_ref_codes.c_str());
    fwrite(codes.data(), 4, codes.size(), f);
    fclose(f);
    return 0;
  }
  if (!decode_codes.empty()) {
    std::vector<int32_t> codes = load_i32_bin(decode_codes);
    int nf = (int)(codes.size() / br.S.num_codebooks);
    br.reset_codec_state();
    std::vector<float> wav;
    double t1 = now_s();
    int cs = req.chunk_frames;
    for (int i = 0; i < nf; i += cs) {
      int n = std::min(cs, nf - i);
      br.codec_streaming_step(codes.data() + (size_t)i * br.S.num_codebooks, n, wav);
    }
    fprintf(stderr, "[breeze] codec decoded %d frames (chunk %d) in %.2f ms (%.2f ms/frame)\n",
            nf, cs, (now_s() - t1) * 1e3, (now_s() - t1) * 1e3 / std::max(nf, 1));
    if (!out_wav.empty()) {
      std::string err;
      if (!write_wav_pcm16(out_wav, wav.data(), wav.size(), br.S.sample_rate, err)) die("breeze: %s", err.c_str());
    }
    return 0;
  }

  req.cond_ids = load_ids_arg(cond_ids_arg);
  if (!uncond_ids_arg.empty()) req.uncond_ids = load_ids_arg(uncond_ids_arg);
  if (!ref_ids_arg.empty()) req.ref_text_ids = load_ids_arg(ref_ids_arg);
  req.ref_audio_path = ref_audio;
  req.voice_key = voice_key;

  if (!tf_codes.empty()) {
    std::vector<int32_t> codes = load_i32_bin(tf_codes);
    int nf = (int)(codes.size() / br.S.num_codebooks);
    br.dump_teacher_forced(req, codes, nf, dump_bb_logits, dump_dd_logits);
    fprintf(stderr, "[breeze] teacher-forced %d frames dumped\n", nf);
    return 0;
  }

  if (cache_check) {
    // Compare logits from cached prefix vs uncached fresh prefill (same seed, temp=0, 1 frame)
    BreezeReq r = req;
    r.temperature = 0.0f; r.max_tokens = 1;
    std::vector<int32_t> dummy(br.S.num_codebooks, 100);
    std::string f1 = "/tmp/breeze_cc_cold.bin", f2 = "/tmp/breeze_cc_warm.bin";
    br.prefix_lru.clear(); br.prefix_map.clear(); br.prefix_bytes = 0;
    br.dump_teacher_forced(r, dummy, 1, f1, "");
    br.dump_teacher_forced(r, dummy, 1, f2, "");
    auto read_f = [](const std::string& p) {
      FILE* f = fopen(p.c_str(), "rb");
      fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
      std::vector<float> v((size_t)sz / 4);
      fread(v.data(), 4, v.size(), f); fclose(f); remove(p.c_str()); return v;
    };
    std::vector<float> a = read_f(f1), b = read_f(f2);
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) mx = std::max(mx, fabsf(a[i] - b[i]));
    fprintf(stderr, "[breeze] cache-check max |dlogit| = %.6g (n=%zu)\n", mx, a.size());
    return mx == 0.0f ? 0 : 1;
  }

  for (int w = 0; w < warmup; ++w) {
    br.generate(req, nullptr, nullptr);
  }
  std::vector<float> last_wav;
  for (int it = 0; it < bench; ++it) {
    last_wav.clear();
    BreezeStats st = br.generate(req, [&](const float* p, int n, int) {
      last_wav.insert(last_wav.end(), p, p + n);
      return true;
    }, nullptr);
    printf("{\"run\":%d,\"frames\":%d,\"samples\":%d,\"audio_s\":%.3f,\"prompt_ms\":%.2f,"
           "\"decode_ms\":%.2f,\"codec_ms\":%.2f,\"ttfa_ms\":%.2f,\"total_ms\":%.2f,"
           "\"ms_per_frame\":%.2f,\"rtf\":%.4f,\"cache_hit\":%s}\n",
           it, st.frames, st.samples, (double)st.samples / br.S.sample_rate,
           st.prompt_ms, st.decode_ms, st.codec_ms, st.ttfa_ms, st.total_ms,
           st.total_ms / std::max(st.frames, 1), st.rtf, st.cache_hit ? "true" : "false");
    fflush(stdout);
  }
  if (!out_wav.empty()) {
    std::string err;
    if (!write_wav_pcm16(out_wav, last_wav.data(), last_wav.size(), br.S.sample_rate, err))
      die("breeze: %s", err.c_str());
  }
  return 0;
}

// ------------------------------------------------------------------ CPU-Only Unit Tests (ASan/UBSan CI)
// Synthetic lines (220 Hz tones at speech and murmur levels, and zeros) fed to the gate in 320 ms codec chunks.
static int selftest_breeze_gate() {
  const int sr = 24000, frame = 1920;
  auto seg = [&](std::vector<float>& v, float secs, float amp) {
    int n = (int)(secs * sr);
    for (int i = 0; i < n; ++i) v.push_back(amp * sinf(2.0f * 3.14159265f * 220.0f * (float)(v.size()) / sr));
  };
  auto run = [&](const std::vector<float>& in, BreezeGate& g, std::vector<float>& out, int* stop_at) {
    std::vector<float> chunk;
    *stop_at = -1;
    for (size_t i = 0; i < in.size(); i += 4 * frame) {
      size_t m = std::min(in.size() - i, (size_t)(4 * frame));
      chunk.assign(in.begin() + (long)i, in.begin() + (long)(i + m));
      size_t k = g.process(chunk.data(), chunk.size());
      out.insert(out.end(), chunk.begin(), chunk.begin() + (long)k);
      if (g.stopped) { *stop_at = (int)(i + m); return; }
    }
  };
  // stalled line: levels from a real stall (speech windows up to -24 dBFS, pause near -56, murmur near -52, then zeros)
  std::vector<float> in;
  seg(in, 2.4f, 0.09f); seg(in, 3.0f, 0.0022f); seg(in, 3.2f, 0.09f); seg(in, 9.6f, 0.0035f); seg(in, 10.0f, 0.0f);
  BreezeGate g(sr, 0.6f, 4.0f);
  std::vector<float> out;
  int stop_at = -1;
  run(in, g, out, &stop_at);
  const float speech_end = 2.4f + 3.0f + 3.2f;
  if (stop_at < 0 || stop_at > (int)((speech_end + 4.0f + 0.33f) * sr) || stop_at < (int)((speech_end + 4.0f) * sr)) {
    fprintf(stderr, "selftest-breeze: gate stopped at %d samples, want 4 s after speech ends\n", stop_at);
    return 1;
  }
  // kept: both speech runs whole, at most 0.6 s of the pause and of the tail
  const float want_s = 2.4f + 0.6f + 3.2f + 0.6f;
  if (fabsf((float)out.size() / sr - want_s) > 0.05f) {
    fprintf(stderr, "selftest-breeze: gate kept %.3f s, want %.3f s\n", (float)out.size() / sr, want_s);
    return 1;
  }
  float loud2 = 0;  // the second speech run is in the output
  for (size_t i = (size_t)(3.1f * sr); i < (size_t)(6.1f * sr) && i < out.size(); ++i) loud2 = std::max(loud2, fabsf(out[i]));
  if (loud2 < 0.08f) {
    fprintf(stderr, "selftest-breeze: gate lost the speech after the pause\n");
    return 1;
  }
  // a normal line: 0.3 s gaps between words, ending on EOS; nothing trimmed, no stop
  std::vector<float> ok;
  for (int w = 0; w < 10; ++w) { seg(ok, 0.5f, 0.045f); seg(ok, 0.3f, 0.0f); }
  BreezeGate g2(sr, 0.6f, 4.0f);
  std::vector<float> out2;
  run(ok, g2, out2, &stop_at);
  if (stop_at >= 0 || out2.size() != ok.size() || g2.trimmed != 0) {
    fprintf(stderr, "selftest-breeze: gate changed a normal line (stop %d, kept %zu of %zu)\n", stop_at, out2.size(),
            ok.size());
    return 1;
  }
  // max_pause_s -1 and stop_silence_s 0 turn the gate off
  BreezeGate g3(sr, -1.0f, 0.0f);
  std::vector<float> out3;
  run(in, g3, out3, &stop_at);
  if (stop_at >= 0 || out3.size() != in.size()) {
    fprintf(stderr, "selftest-breeze: a gate turned off changed the audio\n");
    return 1;
  }
  return 0;
}

int selftest_breeze() {
  // 1. MXFP8 E4M3FN + E8M0 bit-for-bit verification against mlx.core.dequantize reference
  auto e4m3_ref = [](uint8_t b) -> float {
    float s = (b >> 7) ? -1.0f : 1.0f;
    int e = (b >> 3) & 0xF, m = b & 0x7;
    if (e == 15 && m == 7) return 0.0f;
    if (e == 0) return s * ((float)m / 8.0f) * (1.0f / 64.0f);
    return s * (1.0f + (float)m / 8.0f) * ldexpf(1.0f, e - 7);
  };
  auto e8m0_ref = [](uint8_t e) -> float {
    if (e == 0) return ldexpf(1.0f, -127);
    uint32_t bits = (uint32_t)e << 23;
    float f; memcpy(&f, &bits, 4); return f;
  };
  const uint32_t w_ref[2] = {1366617585u, 1113964144u};
  const float dq_ref[8] = {-0.03515625f, -0.025390625f, 0.046875f, 0.002197265625f,
                            0.03125f, -0.00042724609375f, 0.0126953125f, 0.0006103515625f};
  float sc = e8m0_ref(115);
  for (int i = 0; i < 8; ++i) {
    uint8_t byte = (uint8_t)((w_ref[i / 4] >> ((i % 4) * 8)) & 0xFFu);
    float got = e4m3_ref(byte) * sc;
    if (fabsf(got - dq_ref[i]) > 1e-7f) {
      fprintf(stderr, "selftest-breeze: MXFP8 mismatch at %d: got %.9g want %.9g\n", i, got, dq_ref[i]);
      return 1;
    }
  }

  // 2. Base64 sanity check
  const uint8_t b64_in[5] = {'h', 'e', 'l', 'l', 'o'};
  if (b64_encode(b64_in, 5) != "aGVsbG8=") {
    fprintf(stderr, "selftest-breeze: base64 mismatch\n");
    return 1;
  }

  // 3. WAV round-trip check
  std::string tmp_wav = "/tmp/eryth_breeze_selftest_" + std::to_string(getpid()) + ".wav";
  std::vector<float> orig = {0.0f, 0.5f, -0.5f, 0.99f, -0.99f};
  std::string err;
  if (!write_wav_pcm16(tmp_wav, orig.data(), orig.size(), 24000, err)) {
    fprintf(stderr, "selftest-breeze: write_wav failed: %s\n", err.c_str());
    return 1;
  }
  std::vector<float> back;
  bool ok = read_wav_mono_24k(tmp_wav, back, err);
  remove(tmp_wav.c_str());
  if (!ok || back.size() != orig.size()) {
    fprintf(stderr, "selftest-breeze: read_wav failed: %s\n", err.c_str());
    return 1;
  }
  for (size_t i = 0; i < orig.size(); ++i) {
    if (fabsf(orig[i] - back[i]) > 1e-3f) {
      fprintf(stderr, "selftest-breeze: wav sample %zu diff %.6f\n", i, fabsf(orig[i] - back[i]));
      return 1;
    }
  }

  // 4. Config error rejection check
  BShape bs;
  std::string cerr = breeze_shape("/nonexistent_breeze_dir_xyz", bs);
  if (cerr.empty() || is_breeze("/nonexistent_breeze_dir_xyz")) {
    fprintf(stderr, "selftest-breeze: failed to reject missing dir\n");
    return 1;
  }

  // 5. Length limits: a request that fits by one, and one past each limit
  struct { int cond, uncond, ref_text, prefix, max_tokens; const char* why; } fits[] = {
      {512, 512, 512, 273, 750, ""},          {513, 0, 0, 0, 750, "513 tokens"},
      {10, 513, 0, 0, 750, "513 tokens"},     {10, 0, 513, 600, 750, "transcript is 513 tokens"},
      {512, 0, 100, 274, 750, "274 positions"}, {1, 0, 1, INT_MAX, 750, "do not fit"}};
  for (const auto& f : fits) {
    const std::string why = breeze_fit(f.cond, f.uncond, f.ref_text, f.prefix, f.max_tokens, 512, 1536);
    if (*f.why ? why.find(f.why) == std::string::npos : !why.empty()) {
      fprintf(stderr, "selftest-breeze: fit(%d, %d, %d, %d, %d) says '%s', want '%s'\n", f.cond, f.uncond, f.ref_text,
              f.prefix, f.max_tokens, why.c_str(), f.why);
      return 1;
    }
  }

  // 6. Speech gate: a stalled line (speech, a 3 s pause, speech, a quiet murmur, then zeros) keeps both speech
  // runs, shortens the pause to max_pause_s and stops on the zeros; a line with only short pauses passes unchanged.
  if (int rc = selftest_breeze_gate()) return rc;

  printf("selftest-breeze: PASS (MXFP8, base64, WAV round-trip, config validation, length limits, speech gate)\n");
  return 0;
}
