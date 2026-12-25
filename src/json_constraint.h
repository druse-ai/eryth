// Request-scoped handle to the Rust grammar in server-rs/src/constraint.rs.
// The implementation lives in the server library (absent in engine-only builds).
#pragma once
#include "engine.h"

#ifndef ERYTH_NO_SERVER
extern "C" {
void* eryth_json_create(const char* model, size_t vocab, const char* line, int prompt_end);
void eryth_json_free(void*);
size_t eryth_json_forced(void*, int* out, size_t cap);
void eryth_json_mask(void*, float* row);
bool eryth_json_commit(void*, int id);
}
#endif

class JsonConstraint {
  void* state = nullptr;
public:
  JsonConstraint() = default;
  JsonConstraint(const JsonConstraint&) = delete;
  JsonConstraint& operator=(const JsonConstraint&) = delete;
  ~JsonConstraint() {
#ifndef ERYTH_NO_SERVER
    if (state) eryth_json_free(state);
#endif
  }
  // Qwen starts inside or after reasoning according to the last prompt token.
  // Glimmer always starts at a recipient choice (-1).
  bool init(const std::string& model, int vocab, const std::string& line, int prompt_end = -1) {
#ifndef ERYTH_NO_SERVER
    state = eryth_json_create(model.c_str(), vocab, line.c_str(), prompt_end);
#else
    (void)model; (void)vocab; (void)line; (void)prompt_end;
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
    if (!eryth_json_commit(state, t)) die("invalid token in constrained JSON decode");
    return t;
#else
    return Engine::sample(row, vocab, p, rng);
#endif
  }
};

// Greedy proposals, including for sampled requests. Only the target draws from
// the masked distribution. Stop at the first mismatch or the generation limit,
// leaving the logits after the final kept token untouched for cache reuse.
struct JsonSampler {
  JsonConstraint* grammar;
  int vocab;
  const Engine::SampleP& params;
  std::mt19937_64& rng;

  int choose(float* row) { return grammar->choose(row, vocab, params, rng); }

  template <typename StopF>
  int verify(float* rows, const int* drafts, int count, int room, StopF is_stop, int& next) {
    int n = 0;
    while (n < room) {
      next = choose(rows + (size_t)n * vocab);
      if (n == count || next != drafts[n]) break;
      ++n;
      if (is_stop(next)) break;
    }
    return n;
  }
};
