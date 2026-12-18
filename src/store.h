// The safetensors store: memory-mapped weight files as Metal buffers.
#pragma once
#include "common.h"
#include "json.h"

// ------------------------------------------------------------------ safetensors store
struct Tensor { int file; size_t off; size_t nbytes; std::string dtype; std::vector<int64_t> shape; };
// weight, scales and biases: in one file usually, but a shard boundary may separate them (mlx-vlm 8-bit)
struct QMat { id<MTLBuffer> buf, sbuf, bbuf; size_t w = 0, s = 0, b = 0; int rows = 0, K = 0, bits = 0; };

struct Store {
  std::vector<std::string> paths;
  std::vector<uint8_t*> maps;
  std::vector<size_t> sizes, bdelta;
  std::vector<bool> copied;
  std::vector<id<MTLBuffer>> bufs;
  std::map<std::string, Tensor> t;
  void open(const std::string& dir, id<MTLDevice> dev) {
    DIR* d = opendir(dir.c_str());
    if (!d) die("cannot open %s", dir.c_str());
    std::vector<std::string> names;
    while (dirent* e = readdir(d)) {
      std::string n = e->d_name;
      if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") names.push_back(n);
    }
    closedir(d);
    std::sort(names.begin(), names.end());
    for (auto& n : names) add_file(dir + "/" + n, dev);
    if (maps.empty()) die("no safetensors in %s", dir.c_str());
  }
  // map one safetensors file and index its tensors (names must not clash with the files already open)
  void add_file(const std::string& path, id<MTLDevice> dev) {
    size_t pg = getpagesize();
    int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);  // O_NONBLOCK: a FIFO must not hang the open
    if (fd < 0) die("cannot open %s: %s", path.c_str(), strerror(errno));
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) die("%s: not a regular file", path.c_str());
    uint64_t hl0 = 0;
    if (st.st_size < 8 || pread(fd, &hl0, 8, 0) != 8) die("%s: too short for a safetensors file", path.c_str());
    check_header_len(path, hl0, (uint64_t)st.st_size);
    // tensors are addressed with 4-byte loads on the GPU; data must start 16-aligned in the buffer.
    size_t delta = (16 - (8 + hl0) % 16) % 16;
    int fi = (int)maps.size();
    paths.push_back(path); sizes.push_back(st.st_size); bdelta.push_back(delta);
    id<MTLBuffer> b;
    uint8_t* m;
    if (delta == 0) {
      size_t len = ((size_t)st.st_size + pg - 1) / pg * pg;
      m = (uint8_t*)mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0);
      if (m == MAP_FAILED) die("mmap failed %s", path.c_str());
      // the mapping lives as long as the buffer (the drafter's file is dropped once its weights are quantized)
      b = [dev newBufferWithBytesNoCopy:m length:len options:MTLResourceStorageModeShared
                            deallocator:^(void* p, NSUInteger n) { munmap(p, n); }];
      copied.push_back(false);
    } else {
      // misaligned header (not padded to 16): copy the file into a shifted GPU buffer, bypassing the page cache
      b = [dev newBufferWithLength:(size_t)st.st_size + 16 options:MTLResourceStorageModeShared];
      if (!b) die("alloc %lld for %s failed", (long long)st.st_size, path.c_str());
      m = (uint8_t*)b.contents + delta;
      fcntl(fd, F_NOCACHE, 1);
      const int NTH = 8;
      size_t chunk = ((size_t)st.st_size + NTH - 1) / NTH;
      std::vector<std::thread> th;
      for (int k = 0; k < NTH; ++k)
        th.emplace_back([&, k]() {
          size_t o = k * chunk, end = std::min((size_t)st.st_size, o + chunk);
          while (o < end) {
            ssize_t r = pread(fd, m + o, std::min<size_t>(end - o, 64 << 20), o);
            if (r <= 0) die("read failed %s", path.c_str());
            o += r;
          }
        });
      for (auto& t : th) t.join();
      copied.push_back(true);
    }
    ::close(fd);
    if (!b) die("buffer failed for %s", path.c_str());
    maps.push_back(m);
    bufs.push_back(b);
    index(path, m, (uint64_t)st.st_size, hl0, fi);
  }
  // the limit of the safetensors format's own reader
  static constexpr uint64_t MAX_HEADER = 100000000;
  static void check_header_len(const std::string& path, uint64_t hl, uint64_t size) {
    if (size < 8 || hl > size - 8) die("%s: header length %llu beyond the file", path.c_str(), (unsigned long long)hl);
    if (hl > MAX_HEADER) die("%s: header length %llu (at most %llu)", path.c_str(), (unsigned long long)hl, (unsigned long long)MAX_HEADER);
  }
  static int elem_size(const std::string& t) {  // bytes per element, 0: not a dtype we know
    if (t == "BOOL" || t == "U8" || t == "I8" || t == "F8_E4M3" || t == "F8_E5M2") return 1;
    if (t == "BF16" || t == "F16" || t == "I16" || t == "U16") return 2;
    if (t == "U32" || t == "F32" || t == "I32") return 4;
    if (t == "I64" || t == "U64" || t == "F64" || t == "C64") return 8;
    return 0;
  }
  // index the tensors of file fi, whose size bytes are at m. Everything in the header is checked: each tensor's bytes
  // lie inside the file and are exactly its shape times its element size (no product may overflow).
  void index(const std::string& path, const uint8_t* m, uint64_t size, uint64_t hl0, int fi) {
    uint64_t hl; memcpy(&hl, m, 8);
    if (hl != hl0) die("%s: changed while it was read", path.c_str());
    check_header_len(path, hl, size);
    JP jp{(const char*)m + 8, (const char*)m + 8 + hl};
    JV h = jp.doc();
    if (jp.bad || h.t != JV::OBJ) die("%s: malformed safetensors header", path.c_str());
    const uint64_t data = size - 8 - hl;  // bytes after the header
    for (auto& kv : h.o) {
      if (kv.first == "__metadata__") continue;
      const char* fn = path.c_str(); const char* tn = kv.first.c_str();
      const JV* dt = kv.second.get("dtype"); const JV* sh = kv.second.get("shape"); const JV* of = kv.second.get("data_offsets");
      if (!dt || dt->t != JV::STR || !sh || sh->t != JV::ARR || !of || of->t != JV::ARR || of->a.size() != 2)
        die("%s: tensor %s: bad header entry", fn, tn);
      Tensor x; x.file = fi; x.dtype = dt->s;
      const int esz = elem_size(x.dtype);
      if (!esz) die("%s: tensor %s: unknown dtype %s", fn, tn, x.dtype.c_str());
      if (sh->a.size() > 8) die("%s: tensor %s: %zu dimensions", fn, tn, sh->a.size());
      uint64_t bytes = (uint64_t)esz;
      for (auto& s : sh->a) {
        long long d;
        if (!s.is_int(0, 1LL << 40, &d)) die("%s: tensor %s: bad shape", fn, tn);
        x.shape.push_back(d);
        if (__builtin_mul_overflow(bytes, (uint64_t)d, &bytes)) die("%s: tensor %s: shape overflows", fn, tn);
      }
      long long o0 = 0, o1 = 0;
      if (!of->a[0].is_int(0, (long long)data, &o0) || !of->a[1].is_int(o0, (long long)data, &o1))
        die("%s: tensor %s: data offsets outside the file", fn, tn);
      x.off = 8 + hl + (size_t)o0; x.nbytes = (size_t)(o1 - o0);
      if (bytes != x.nbytes) die("%s: tensor %s: %llu bytes for its shape, header says %zu", fn, tn, (unsigned long long)bytes, x.nbytes);
      if (t.count(kv.first)) die("tensor %s appears twice (%s)", tn, fn);
      t[kv.first] = x;
    }
  }
  bool has(const std::string& n) const { return t.count(n) > 0; }
  const Tensor& get(const std::string& n) const {
    auto it = t.find(n);
    if (it == t.end()) die("missing tensor %s", n.c_str());
    return it->second;
  }
  const uint8_t* ptr(const Tensor& x) const { return maps[x.file] + x.off; }
  QMat q(const std::string& base) const {
    const Tensor& w = get(base + ".weight");
    const Tensor& s = get(base + ".scales");
    const Tensor& b = get(base + ".biases");
    if (w.dtype != "U32") die("%s.weight is %s, expected U32", base.c_str(), w.dtype.c_str());
    if (s.dtype != "BF16" || b.dtype != "BF16") die("%s: scales/biases are %s/%s, expected BF16", base.c_str(), s.dtype.c_str(), b.dtype.c_str());
    // affine quantization, groups of 64: w [..., K*bits/32], scales = biases [..., K/64]
    if (w.shape.empty() || s.shape != b.shape || s.shape.size() != w.shape.size() ||
        !std::equal(w.shape.begin(), w.shape.end() - 1, s.shape.begin()) || s.shape.back() <= 0)
      die("%s: weight/scales/biases shapes do not match", base.c_str());
    QMat m; m.buf = bufs[w.file]; m.sbuf = bufs[s.file]; m.bbuf = bufs[b.file];
    m.w = w.off + bdelta[w.file]; m.s = s.off + bdelta[s.file]; m.b = b.off + bdelta[b.file];
    int64_t rows = 1;  // dimensions and products are bounded (Store::index): a zero or an overflow is refused here
    for (size_t i = 0; i + 1 < w.shape.size(); ++i)
      if (__builtin_mul_overflow(rows, w.shape[i], &rows)) die("%s: bad row count", base.c_str());
    if (rows <= 0 || rows > INT32_MAX) die("%s: bad row count", base.c_str());
    if (s.shape.back() > INT32_MAX / 64 || w.shape.back() <= 0 || w.shape.back() > INT32_MAX)
      die("%s: bad row width (weight %lld, scales %lld)", base.c_str(), (long long)w.shape.back(), (long long)s.shape.back());
    m.rows = (int)rows;
    m.K = (int)(s.shape.back() * 64);
    if ((w.shape.back() * 32) % m.K) die("%s: weight width %lld is not a whole bit width of K %d", base.c_str(), (long long)w.shape.back(), m.K);
    m.bits = (int)(w.shape.back() * 32 / m.K);
    if (m.bits != 4 && m.bits != 8) die("%s: %d-bit weights (4 or 8 supported)", base.c_str(), m.bits);
    if (m.w % 4 || m.s % 2 || m.b % 2) die("misaligned tensor %s", base.c_str());
    // 4 bytes is all the kernels need: they load 16 4-bit or 8-bit values as packed_uint2/packed_uint4 (ldw, ldq in
    // kernels.metal), because mlx-community files place many tensors at 4 mod 8/16
    return m;
  }
  // q() of a matrix whose size the kernels fix
  QMat q(const std::string& base, int rows, int K) const {
    QMat m = q(base);
    if (m.rows != rows || m.K != K) die("%s is %dx%d, expected %dx%d", base.c_str(), m.rows, m.K, rows, K);
    return m;
  }
  // a BF16 or F32 tensor as floats; count: the number of elements the kernels read (0: any)
  std::vector<float> f32(const std::string& n, size_t count) const {
    std::vector<float> r = f32(n);
    if (count && r.size() != count) die("%s has %zu elements, expected %zu", n.c_str(), r.size(), count);
    return r;
  }
  std::vector<float> f32(const std::string& n) const {
    const Tensor& x = get(n);
    std::vector<float> r;
    const uint8_t* p = ptr(x);
    if (x.dtype == "BF16") {
      size_t cnt = x.nbytes / 2; r.resize(cnt);
      for (size_t i = 0; i < cnt; ++i) { uint16_t h; memcpy(&h, p + 2 * i, 2); uint32_t u = (uint32_t)h << 16; memcpy(&r[i], &u, 4); }
    } else if (x.dtype == "F32") {
      r.resize(x.nbytes / 4); memcpy(r.data(), p, r.size() * 4);
    } else die("unsupported dtype %s for %s", x.dtype.c_str(), n.c_str());
    return r;
  }
};

inline QMat rows_view(const QMat& m, int r0, int nr) {
  QMat v = m;
  size_t rowbytes = (size_t)m.K * m.bits / 8, G = m.K / 64;
  v.w += r0 * rowbytes; v.s += r0 * G * 2; v.b += r0 * G * 2; v.rows = nr;
  return v;
}
