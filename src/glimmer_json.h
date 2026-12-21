// Request-scoped handle to the Rust grammar in server-rs/src/constraint.rs.
// The implementation lives in the server library (absent in engine-only builds).
#pragma once
#include "engine.h"

#ifndef ERYTH_NO_SERVER
extern "C" {
void* eryth_json_create(const char* model, size_t vocab, const char* line);
void eryth_json_free(void*);
size_t eryth_json_forced(void*, int* out, size_t cap);
void eryth_json_mask(void*, float* row);
bool eryth_json_commit(void*, int id);
}
#endif

class GlimmerJson {
  void* state = nullptr;
public:
  GlimmerJson() = default;
  GlimmerJson(const GlimmerJson&) = delete;
  GlimmerJson& operator=(const GlimmerJson&) = delete;
  ~GlimmerJson() {
#ifndef ERYTH_NO_SERVER
    if (state) eryth_json_free(state);
#endif
  }
  bool init(const std::string& model, int vocab, const std::string& line) {
#ifndef ERYTH_NO_SERVER
    state = eryth_json_create(model.c_str(), vocab, line.c_str());
#else
    (void)model; (void)vocab; (void)line;
#endif
    return state != nullptr;
  }
  int forced(int* out, int cap) {
#ifndef ERYTH_NO_SERVER
    return (int)eryth_json_forced(state, out, cap);
#else
    (void)out; (void)cap;
    return 0;
#endif
  }
  // Only mutate a row consumed now. The final decode recreates the unmasked continuation logits.
  int choose(float* row, int vocab, const Engine::SampleP& p, std::mt19937_64& rng) {
#ifndef ERYTH_NO_SERVER
    int t;
    if (!forced(&t, 1)) {
      eryth_json_mask(state, row);
      t = Engine::sample(row, vocab, p, rng);
    }
    if (!eryth_json_commit(state, t)) die("invalid token in constrained Glimmer decode");
    return t;
#else
    return Engine::sample(row, vocab, p, rng);
#endif
  }
};
