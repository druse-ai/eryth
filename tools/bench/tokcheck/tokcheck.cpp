// ID adapter for the competitors' CLI `bench --raw --prompt TEXT` rows: encodes the prompt text with the engine's
// OWN tokenizer, exactly as its bench path does (cli_eval.cpp: tok.load(model_dir, arch); tok.encode(prompt,
// raw_prompt=true)), and compares the post-tokenization ids with the canonical ids file.
// Build against an engine's src/ (mometal d757431 or filliptm 76923b3 metal4_engine), see build.sh.
//   tokcheck MODEL_DIR PROMPT_FILE IDS_FILE   -> one JSON line, exit 1 on any difference
#include "core/tokenizer.hpp"
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
using mi::Tokenizer;
int main(int argc, char** argv) {
    if (argc != 4) { std::fprintf(stderr, "usage: tokcheck MODEL_DIR PROMPT_FILE IDS_FILE\n"); return 2; }
    std::ifstream pf(argv[2], std::ios::binary); std::stringstream ss; ss << pf.rdbuf(); std::string text = ss.str();
    std::ifstream idf(argv[3]); std::vector<int> want; for (std::string t; idf >> t;) want.push_back(std::stoi(t));
    Tokenizer tok; tok.load(argv[1], "qwen4");   // normalize_arch_name("qwen4_moe") == "qwen4" (weight_desc.hpp:42)
    std::vector<int> got = tok.encode(text, /*parse_special=*/true);  // --raw => tok.encode(prompt, raw_prompt=true)
    size_t i = 0; while (i < got.size() && i < want.size() && got[i] == want[i]) ++i;
    bool ok = got.size() == want.size() && i == got.size();
    std::printf("{\"engine_tokens\": %zu, \"canonical_tokens\": %zu, \"identical\": %s, \"first_mismatch\": %s}\n",
                got.size(), want.size(), ok ? "true" : "false", ok ? "null" : std::to_string(i).c_str());
    return ok ? 0 : 1;
}
