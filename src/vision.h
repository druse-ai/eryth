// Images in the prompt (docs/vision.md): the vision tower that turns an image into embedding rows, the rotary positions
// of a context that holds images, and the messages that carry images to the engine. vision.mm.
#pragma once
#include "common.h"
#include "json.h"

// The tower's shapes, from the model's config.json (vision_config).
struct VisionCfg {
  int depth = 0, hid = 0, heads = 0, mlp = 0, out = 0;  // blocks, hidden size, heads, MLP width, feature width (HID)
  int patch = 0, merge = 0;                             // patch side in pixels; merge x merge patches make one token
  int pos_side = 0;                                     // the learned position grid is pos_side x pos_side
  int image_tok = 0;                                    // the token that stands for one feature row
  int side() const { return patch * merge; }            // pixels per token and axis
};

// An image as the server sends it: resized 8-bit RGB, its place in the ids of the same message, and a content hash.
struct ImageIn {
  int at = 0, w = 0, h = 0;
  std::string hash;
  std::vector<uint8_t> rgb;
};

// An image in the context: positions [pos, pos + gh * gw) hold its features, row by row.
struct ImgSpan {
  int pos = 0, gh = 0, gw = 0;
  std::string hash;
  int end() const { return pos + gh * gw; }
  bool operator==(const ImgSpan& o) const { return pos == o.pos && gh == o.gh && gw == o.gw && hash == o.hash; }
};

// Rotary positions (time, row, column) of the tokens up to the end of the last image, three ints each. Text counts up;
// an image starts at the next position and spans its rows and columns; the text after it goes on past the larger side.
// Returns position - index of every later token.
int rope_positions(const std::vector<ImgSpan>& imgs, std::vector<int>& tab);

// The `images` field of a prefill message: "" or what is wrong with it.
std::string parse_images(const JV* v, std::vector<ImageIn>& out);

// --image: the files decoded and resized as the server does it (main.mm, server-rs/src/vision.rs); min_pixels, max_pixels 0: its defaults
std::vector<ImageIn> load_images(const std::string& model, const std::vector<std::string>& files, uint64_t min_pixels,
                                 uint64_t max_pixels);

struct Vision;  // the tower's kernels and tensors (vision.mm)
int selftest_vision(int argc, char** argv);
