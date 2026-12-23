// `eryth serve --private` (docs/secure-channel.md): chats leave nothing behind in this process's memory once they are
// purged. Freed memory is overwritten, and so are the GPU buffers that held prompts, activations or KV.
#pragma once
#include "common.h"

// Overwrite memory as it is freed from now on, in C++ and Rust, and write no core file. Before threads start.
void make_private();
bool is_private();
// why this process may not be private: an environment variable that writes or prints what it computes; "" if it may
std::string private_refused();

// The self-test looks into every buffer the engines allocate (weights are mapped files, not these).
extern std::vector<id<MTLBuffer>>* g_watched;
inline id<MTLBuffer> watched(id<MTLBuffer> b) {
  if (g_watched && b) g_watched->push_back(b);
  return b;
}

// An engine's GPU buffers that see chats, in a private process (elsewhere all of this does nothing).
struct Wiper {
  std::vector<id<MTLBuffer>> held;
  void hold(id<MTLBuffer> b) { if (is_private()) held.push_back(b); }  // lives as long as the engine; wipe() clears it
  void wipe(id<MTLCommandQueue> q) const { shred(q, held); }
  // Overwrite buffers with zeros, after the work already committed to q; returns once that has happened. Stops the
  // process if it cannot.
  static void shred(id<MTLCommandQueue> q, const std::vector<id<MTLBuffer>>& bufs);

  // Buffers held while a Scope exists are its own: overwritten, and let go, at its end.
  struct Scope {
    Wiper& w;
    id<MTLCommandQueue> q;
    std::vector<id<MTLBuffer>> outer;
    Scope(Wiper& wiper, id<MTLCommandQueue> queue) : w(wiper), q(queue) { outer.swap(w.held); }
    ~Scope() { outer.swap(w.held); shred(q, outer); }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
  };
};

// The stdio buffers of serve's stdin and stdout, in a private process: requests and replies pass through them.
struct WipedStdio {
  std::vector<char> in, out;
  WipedStdio();   // before the first read or write
  ~WipedStdio();
  WipedStdio(const WipedStdio&) = delete;
  WipedStdio& operator=(const WipedStdio&) = delete;
  void wipe();    // what was read and written; input that is still unread stays
};

int selftest_purge(int argc, char** argv);  // DIR: a private serve on this model, its memory searched after a purge
