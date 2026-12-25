// Breeze TTS 2 speech gate: shortens long pauses in generated audio and says when a line has gone silent for good.
// A sampled line sometimes stalls: seconds of near-silence, then a quiet murmur, then digital zeros until max_tokens.
// The gate looks at 40 ms windows. A window is silent when its RMS is below `rel_db` under the loudest window so far
// (and below `abs_floor` before any speech). Silence past `max_pause_s` in one run is dropped from the output;
// silence that lasts `stop_s` ends the line. CPU only, so `selftest-breeze` tests it.
#pragma once
#include <cmath>
#include <cstddef>

struct BreezeGate {
  int win = 960;              // samples per window (40 ms at 24 kHz)
  long max_pause = 0;         // samples of one silent run kept in the output
  long stop_after = 0;        // samples of one silent run that end the line (0: never)
  float rel = 0.0794f;        // 10^(-22/20): silent below this fraction of the loudest window
  float abs_floor = 1e-3f;    // -60 dBFS: silent below this before any speech
  float peak = 0.0f;          // loudest window RMS so far
  long run = 0;               // samples in the current silent run
  long trimmed = 0;           // samples dropped so far
  bool stopped = false;

  BreezeGate(int sample_rate, float max_pause_s, float stop_s)
      : win(sample_rate / 25 > 0 ? sample_rate / 25 : 1),
        max_pause(max_pause_s < 0 ? -1 : (long)(max_pause_s * sample_rate)),
        stop_after(stop_s > 0 ? (long)(stop_s * sample_rate) : 0) {}

  // Compacts pcm[0, n) in place to the samples to play and returns how many there are. max_pause < 0 keeps all.
  size_t process(float* pcm, size_t n) {
    size_t out = 0;
    for (size_t i = 0; i < n; i += (size_t)win) {
      size_t m = n - i < (size_t)win ? n - i : (size_t)win;
      double sq = 0;
      for (size_t j = 0; j < m; ++j) sq += (double)pcm[i + j] * pcm[i + j];
      float rms = (float)std::sqrt(sq / (double)m);
      float thr = peak > 0 ? peak * rel : abs_floor;
      if (thr < abs_floor) thr = abs_floor;
      bool silent = rms < thr;
      if (!silent && rms > peak) peak = rms;
      long keep = (long)m;
      if (silent) {
        if (max_pause >= 0) {
          long room = max_pause - run;
          keep = room <= 0 ? 0 : (room < (long)m ? room : (long)m);
        }
        run += (long)m;
        if (stop_after > 0 && run >= stop_after) stopped = true;
      } else {
        run = 0;
      }
      for (long j = 0; j < keep; ++j) pcm[out++] = pcm[i + (size_t)j];
      trimmed += (long)m - keep;
    }
    return out;
  }
};
