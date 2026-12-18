// A minimal, strict JSON reader (safetensors headers, config.json, tune profiles).
#pragma once
#include "common.h"

// ------------------------------------------------------------------ minimal JSON (safetensors header / config)
struct JV {
  enum T { NUL, NUM, STR, ARR, OBJ, BOOL } t = NUL;
  double n = 0; std::string s; std::vector<JV> a; std::vector<std::pair<std::string, JV>> o;  // NUM: s = its text
  const JV* get(const std::string& k) const { for (auto& p : o) if (p.first == k) return &p.second; return nullptr; }
  // an integer in [lo, hi] written without fraction or exponent
  bool is_int(long long lo, long long hi, long long* out) const {
    if (t != NUM || s.empty() || s.find_first_of(".eE") != std::string::npos) return false;
    errno = 0; char* end; long long x = strtoll(s.c_str(), &end, 10);
    if (errno || *end || x < lo || x > hi) return false;
    *out = x; return true;
  }
};
// Strict, bounded JSON reader: on any syntax error `bad` is set (and parsing stops); \uXXXX escapes (with surrogate
// pairs) become UTF-8.
struct JP {
  const char* p; const char* e;
  bool bad = false;
  int depth = 0;
  void fail() { bad = true; p = e; }
  void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p; }
  bool lit(const char* w) { size_t n = strlen(w); if ((size_t)(e - p) >= n && !strncmp(p, w, n)) { p += n; return true; } return false; }
  unsigned hex4() {
    if (e - p < 4) { fail(); return 0; }
    unsigned u = 0;
    for (int i = 0; i < 4; ++i) {
      char c = *p++; u <<= 4;
      if (c >= '0' && c <= '9') u |= c - '0'; else if (c >= 'a' && c <= 'f') u |= c - 'a' + 10;
      else if (c >= 'A' && c <= 'F') u |= c - 'A' + 10; else { fail(); return 0; }
    }
    return u;
  }
  static void utf8(std::string& r, unsigned c) {
    if (c < 0x80) r += (char)c;
    else if (c < 0x800) { r += (char)(0xC0 | c >> 6); r += (char)(0x80 | (c & 63)); }
    else if (c < 0x10000) { r += (char)(0xE0 | c >> 12); r += (char)(0x80 | (c >> 6 & 63)); r += (char)(0x80 | (c & 63)); }
    else { r += (char)(0xF0 | c >> 18); r += (char)(0x80 | (c >> 12 & 63)); r += (char)(0x80 | (c >> 6 & 63)); r += (char)(0x80 | (c & 63)); }
  }
  std::string str() {
    std::string r;
    if (p >= e || *p != '"') { fail(); return r; }
    ++p;
    while (p < e && *p != '"') {
      if (*p != '\\') { if ((unsigned char)*p < 0x20) { fail(); return r; } r += *p++; continue; }
      if (++p >= e) { fail(); return r; }
      char c = *p++;
      if (c == 'n') r += '\n'; else if (c == 't') r += '\t'; else if (c == 'r') r += '\r'; else if (c == 'b') r += '\b';
      else if (c == 'f') r += '\f'; else if (c == '"' || c == '\\' || c == '/') r += c;
      else if (c == 'u') {
        unsigned u = hex4();
        if (u >= 0xD800 && u < 0xDC00 && e - p >= 6 && p[0] == '\\' && p[1] == 'u') {
          p += 2; unsigned lo = hex4();
          if (lo >= 0xDC00 && lo < 0xE000) u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00); else { fail(); return r; }
        } else if (u >= 0xD800 && u < 0xE000) { fail(); return r; }
        if (bad) return r;
        utf8(r, u);
      } else { fail(); return r; }
    }
    if (p >= e) { fail(); return r; }
    ++p; return r;
  }
  JV val() {
    ws(); JV v;
    if (p >= e || ++depth > 64) { fail(); return v; }
    if (*p == '{') {
      v.t = JV::OBJ; ++p; ws();
      if (p < e && *p == '}') ++p;
      else while (!bad) {
        ws(); std::string k = str(); ws();
        if (p >= e || *p != ':') { fail(); break; }
        ++p; JV x = val(); v.o.emplace_back(k, std::move(x)); ws();
        if (p < e && *p == ',') { ++p; continue; }
        if (p < e && *p == '}') { ++p; break; }
        fail();
      }
    } else if (*p == '[') {
      v.t = JV::ARR; ++p; ws();
      if (p < e && *p == ']') ++p;
      else while (!bad) {
        v.a.push_back(val()); ws();
        if (p < e && *p == ',') { ++p; continue; }
        if (p < e && *p == ']') { ++p; break; }
        fail();
      }
    } else if (*p == '"') { v.t = JV::STR; v.s = str(); }
    else if (lit("true")) { v.t = JV::BOOL; v.n = 1; }
    else if (lit("false")) { v.t = JV::BOOL; }
    else if (lit("null")) {}
    else {
      const char* q = p;
      while (q < e && (isdigit((unsigned char)*q) || *q == '-' || *q == '+' || *q == '.' || *q == 'e' || *q == 'E')) ++q;
      std::string num(p, q);
      char* end; v.t = JV::NUM; v.n = strtod(num.c_str(), &end);
      if (num.empty() || *end || !std::isfinite(v.n)) fail();
      v.s = num; p = q;
    }
    --depth;
    return v;
  }
  // a whole document: one value and nothing but whitespace after it
  JV doc() { JV v = val(); ws(); if (p != e) fail(); return v; }
};
