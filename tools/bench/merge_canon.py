#!/usr/bin/env python3
"""Merge the canonical rows of one machine into one results JSONL, with the provenance the rows do not carry
themselves. This is the merge that made the 2026-12-17 tables: the constants below (commits, weights, invalidated run
ids, machine conditions) are that run's, so a new run edits them first.

  merge_canon.py HOST RECORD_DIR TARGET.jsonl [--dry-run] [--replace]

HOST is the HOSTKIND label of the drivers (m4max, m4pro, m5max). RECORD_DIR holds raw/<host>/<phase>/ (each driver's
$W/out/<phase>/ copied back: results.jsonl, streams/, eryth_*.txt), state/<host>/<run id>/ (tools/bench.sh's
.scratch/state/<run id>/) and, optionally, rescan-pid-rule.json (a one-off re-judgment of the rows taken before
tools/rowguard.py existed; the script that made it is not published, and without the file no row is re-judged).

--replace first drops every row of this host's record (tag canon-0.2.1-<host>-2026-12-17*) from TARGET, then adds all
rows again: use it after a change to this script (2026-12-17: review fixes below).

Per row:
  provenance  tag, label/variant, eryth version/commit/source/binary SHA-1, the other engines' commits, weights bound to
              the file the row names (llama: the row's own `gguf` and `llama_commit`; a row naming an unknown GGUF or a
              commit that disagrees with the host's build is rejected), host_hw, host_conditions
  identity    `config` (host, kind, path, binary, weights, kv, flags, drafter/policy, prompt digest, ctx, gen requested,
              warmup) and `config_key` (its canonical JSON); canon_table.py keys columns on config_key and rejects rows
              whose identity is missing or ambiguous
  clocks      prefill_clock / decode_clock: which clock each tok/s figure uses (engine wall, GPU time, client wall,
              server timings, llama-bench internal)
  validity    invalid + invalid_reason for rows invalidated by run id (INVALID below); superseded for rows from a
              harness that was replaced (FAIR-aborted-*, FAIR-pre-rowguard); smoke rows are never merged;
              rescan_* fields from rescan-pid-rule.json (contention re-judged by process id) and
              contended_effective = contended OR the rescan's material verdict OR thermal (row started at pressure above nominal)
  wall_s from the row's machine-state window where the row has none; peak_ctx_tokens = prompt + first token + gen
  (gen_definition says what each kind's `gen` counts); state_dir rewritten to the copy under RECORD_DIR/state/<host>/.
Rows already in TARGET (same ts, kind and state_dir) are skipped unless --replace.
"""
import glob
import hashlib
import json
import os
import re
import shlex
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thermal_rescan  # noqa: E402  (start-of-row thermal state from state/<host>/<run id>/state.jsonl)
import stream_lossless as stream_check  # noqa: E402  (drafted streams vs their own plain greedy)

ERYTH_COMMON = {"eryth_version": "0.2.1", "eryth_commit": "f80562ff304cccd2c8f830879cba1cc10ef946d8",
                "engine_src_sha1": "engine.mm 311ffafaa98f kernels.metal 1bd32dcf3b03",
                "engine_src_sha1_full": {"engine.mm": "311ffafaa98f9f28e53a01dad7233f29a5f47e71",
                                         "kernels.metal": "1bd32dcf3b0392e9171e464f2274c7962e694ff8"},
                "engine_build": "./build.sh at tag v0.2.1 (with the Rust server), Apple clang 21.0.0 (clang-2100.3.34.2), cargo 1.100.0",
                "tune_profile": "none (the release ships no tune/ directory; knobs are the built-in defaults, in each row's `knobs`)"}
# eryth 0.2.2 phase (E022, 19:10): druse-ai/eryth origin/main 0e552c9, built fresh per machine (e022_driver.sh)
ERYTH022 = {"eryth_version": "0.2.2 (origin/main 0e552c9; the binary and pyproject still say 0.2.1)",
            "eryth_commit": "0e552c9ba3961fe70bd3f56a8aafdb13d2570cf0",
            "engine_src_sha1": "engine.mm 845e323b2c5e kernels.metal 41b3dba1b166",
            "engine_src_sha1_full": {"engine.mm": "845e323b2c5ebf78dfd6c8b3476f046d975ac74d",
                                     "kernels.metal": "41b3dba1b1668ab243a45e81a98ad5312323fdec"},
            "engine_build": "./build.sh at 0e552c9 (with the Rust server), fresh clone per host, built under the GPU lock",
            "tune_profile": "none (release defaults; no --nsg)",
            "drafters_found_via": "ERYTH_CACHE=<E>/drafter-cache: links to the machine's MTP heads "
                                  "(tools/mtp_extract.py output) and DFlash 2 in the `eryth drafters --with-dflash` layout"}
W4 = "mlx-community/Qwen4-35B-A3B-4bit@8f55c0174eea7d6ee46ccaefdc1b59b219800209 (7 shards, SHA-256 = HF LFS oids, checked on the host)"
W8 = "mlx-community/Qwen4-35B-A3B-8bit@b53e4e4ca4baad8b669c019e3d84f5235bbc3f91 (12 shards, SHA-256 = HF LFS oids, checked on the host)"
DF = "RadixArk/Qwen4-35B-A3B-Dflash2@162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 model.safetensors sha256 50dd263ecee4e8e8 (checked)"
MTP = {4: "qwen4-35b-a3b-mtp-4bit.safetensors sha256 829b60e221b213d1 (tools/mtp_extract.py output)",
       8: "qwen4-35b-a3b-mtp-8bit.safetensors sha256 6400bf18e22c7574 (tools/mtp_extract.py output)"}
MLXVLM = {"mlx_vlm_commit": "ec9a754288d3d6eeca34777c38bc918b497b513b", "python": "3.12.13", "weights": W4}
# GGUFs by file name; a llama row is bound to the file it names, never to a host default
GGUF = {
    "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf": ("UD-Q4_K_M", "unsloth/Qwen4-35B-A3B-GGUF@3260a77d6f04ad2a5b227b1915b6a1d148140fad "
                                                    "UD-Q4_K_M, 2 shards, 35.18 GB, 4.99 bits/weight (SHA-256 = LFS oids, checked)"),
    "Qwen4-35B-A3B-Q4_0.gguf": ("Q4_0", "bartowski/Qwen4-35B-A3B-GGUF@beca70cfdea28322e3ed11e224848936fb0ccfc6 Q4_0, 32.17 GB, "
                                        "4.56 bits/weight (SHA-256 5e11353aa0d491b3, checked)"),
}
LLAMA_BUILD = {"m4max": "add4be32f486fccc6fa992d6bb8ea4c70cb37340", "m4pro": "add4be32f486fccc6fa992d6bb8ea4c70cb37340",
               "m5max": "c4b6890"}
GMTP = "unsloth/Qwen4-35B-A3B-GGUF@3260a77 MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf (sha256 09ee7bbed8eb6e81, checked)"
GDF = "unsloth/Qwen4-35B-A3B-GGUF@3260a77 MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf (sha256 641fb7844ce53711, checked; GGUF of RadixArk DFlash2 162f0a5)"
COMMITS = {"mometal": "d757431c13ad3bf8532ca17b9f4789f2ab23c4d3", "filliptm": "76923b35c18db7a5b5147f595c08196ef3d3e2f3",
           "filliptm-qwen4-metal4": "76923b35c18db7a5b5147f595c08196ef3d3e2f3"}

# Invalidated by run id (state dir), kept in the record with the reason. Every table and chart excludes them.
INVALID = {
    ("m5max", "20261217-101625-mometal-default-2048"):
        "GPU collision: two eryth rows of another job (10:16:17-31 and from 10:16:31) ran on the GPU during this "
        "request after that job's lock holder was killed early. Decode 46.1 tok/s. "
        "The name-based contention flag missed it because the foreign process was an eryth build. Redone: COMP row 31 "
        "and the whole 2K block under one exclusive lock hold (phase COMP-X).",
}
SUPERSEDED = {"FAIR-aborted-1238": "first fairness start, stopped to add the memory gate (12:38)",
              "FAIR-pre-rowguard": "fairness rows taken before rowguard.py (contention by process id, GPU idle and memory "
                                   "checks inside the lock); rerun in FAIR"}

COND_COMMON = ("contention judged per row by a name-based ignore list until 13:25 (rescan_* fields re-judge every row by "
               "process id); rows after that run through rowguard.py")
HOSTS = {
    "m4max": {"hw": "m4max: MacBook Pro Mac16,6, Apple M4 Max (16-core CPU: 12P + 4E, 40-core GPU), 48 GB, "
                    "546 GB/s rated (Apple spec), macOS 26.6.2 (25G83), iogpu.wired_limit_mb 40960",
              "cond": "eryth 0.2.1 canonical rerun (eryth docs/benchmarks.md Method), tools/bench_compare.sh; the machine's "
                      "own services stopped; GPU lock per phase (canon) or per row (competitors), shared with other jobs; "
                      "no GUI login; " + COND_COMMON},
    "m5max": {"hw": "m5max: Mac Studio Mac17,14, Apple M5 Max (18-core CPU: 6 Super + 12 Performance, 40-core GPU), "
                    "128 GB, 614 GB/s rated (Apple spec), macOS 27.2 (26B118), iogpu.wired_limit_mb 122880; "
                    "weights on an external SSD",
              "cond": "eryth 0.2.1 canonical rerun: eryth rows (the mlx-vlm/llama.cpp rows of the earlier canonical run stay "
                      "valid) plus competitor rows at 4-bit; GPU lock per row/phase, shared with other jobs. The lock "
                      "did NOT always serialize: at 10:16:17-45 another job's rows ran during mometal-default-2048 "
                      "(invalidated, see invalid_reason) because its lock holder was killed while its workers kept running. "
                      "GUI login; a VM watchdog paused during the run; " + COND_COMMON},
    "m4pro": {"hw": "m4pro: MacBook Pro Mac16,7, Apple M4 Pro (14-core CPU: 10P + 4E, 20-core GPU), 48 GB, "
                    "273 GB/s rated (Apple spec), macOS 26.7.3 (25G342), iogpu.wired_limit_mb 40960",
              "cond": "eryth 0.2.1 canonical rerun: eryth rows, mlx-vlm 2K warm-up check, competitor rows; GPU lock per row/phase, "
                      "shared with other jobs; GUI login; a VM watchdog paused during the run; ~25 GB swap carried from "
                      "earlier work until an idle voice server was quit at ~12:00 (rows record swap_mb_start/end and d_swapins "
                      "from then on); " + COND_COMMON},
}

CLOCKS = {
    "eryth": ("engine host wall (mach time around the GPU-synced prefill, ends with the first token)",
              "engine host wall over the decode loop, (N-1)/t after the first token"),
    "mlx-vlm": ("Python perf_counter wall (tools/ref.py: input array built before t0, ends at the first yielded token)",
                "Python perf_counter wall over the yielded tokens, (N-1)/(t_last - t_first)"),
    "mlx-vlm-spec": ("Python perf_counter wall (mlxspec.py, same boundaries as ref.py)", "Python perf_counter wall, (N-1)/(t_last - t_first)"),
    "mlx-vlm-nospec": ("Python perf_counter wall (mlxspec.py, same boundaries as ref.py)", "Python perf_counter wall, (N-1)/(t_last - t_first)"),
    "race-client": ("client wall (time.time from request send to the first non-empty SSE text; prompt / TTFT)",
                    "client wall between the first and last SSE text, (usage - 1) / t; server-logged rate kept as server_decode_tps"),
    "llama-server-ids": ("llama-server internal timings (timings.prompt_per_second)",
                         "llama-server internal timings (timings.predicted_per_second); client wall in client_wall_s"),
    "llama-server-rc": ("client wall (race_client.py: request send to the first streamed token; prompt / TTFT); "
                        "llama-server's own rate kept as server_prefill_tps",
                        "client wall between the first and last streamed token, (usage - 1) / t; llama-server's own "
                        "rate kept as server_decode_tps"),
    "llama-bench": ("llama-bench internal (separate -p run, synthetic tokens, avg_ts)", "llama-bench internal (separate -n run at depth, avg_ts)"),
    "mometal-bench": ("engine wall (steady_clock, prefill incl. first token); GPU ms in prefill_gpu_ms",
                      "engine wall (steady_clock over 128 further forwards)"),
}
GEN_DEF = {"eryth": "decode intervals after the first token", "mlx-vlm": "decode intervals after the first token",
           "mlx-vlm-spec": "decode intervals after the first token", "mlx-vlm-nospec": "decode intervals after the first token",
           "race-client": "usage.completion_tokens (includes the first token)", "llama-server-ids": "timings.predicted_n",
           "llama-server-rc": "usage.completion_tokens (includes the first token)",
           "llama-bench": "-n tokens (separate run)", "mometal-bench": "forwards after the first token",
           "mometal-cli-bench": "tokens after the first", "filliptm-cli-bench": "tokens after the first"}


def gen_requested(label):
    m = re.search(r"-g(\d+)(-|$)", label)
    return int(m.group(1)) if m else 128


def server_flags(cmd):
    """Engine flags of a server command, without the binary, model path, port and context (keyed apart)."""
    t = shlex.split(cmd or "")
    out, i = [], 2  # binary, 'serve'
    while i < len(t):
        if t[i] in ("--port", "--max-seq", "--host"):
            i += 2; continue
        if i == 2 and not t[i].startswith("-"):
            i += 1; continue  # model path
        out.append(t[i]); i += 1
    return " ".join(out)


def identity(host, r, label, binsha):
    k = r["kind"]
    L = int(r.get("prompt_length") or r.get("ctx") or 0)
    c = {"host": host, "kind": k, "ctx": r.get("ctx") or L, "prompt_length": L, "gen_requested": gen_requested(label),
         "warmup": r.get("warmup")}
    if k == "eryth":
        pol = "plain"
        if r.get("drafted"):
            dc = str(r.get("draft_choice") or "")
            pol = ("mtp%d" % r["mtp"]) if r.get("mtp") and not dc.startswith("rule-") else \
                  "rule:" + dc[5:] if dc.startswith("rule-") else "dflash" if dc == "explicit" else "draft?"
        c.update(path="eryth CLI", binary=("eryth 0.2.2 (0e552c9) " if str(r.get("phase")).startswith("E022") else "eryth 0.2.1 ") +
                 str(r.get("engine_binary_sha1") or binsha.get("engine_binary_sha1", "?")),
                 weights="W%d" % r.get("bits"), kv=r.get("kv_bits"), flags="nsg %s" % r.get("nsg"), policy=pol,
                 prompt=r.get("prompt_sha256"))
    elif k == "mlx-vlm":
        c.update(path="mlx-vlm Python (ref.py)", binary="mlx-vlm ec9a754", weights="W%d" % (r.get("bits") or 4),
                 kv="bf16", flags="prefill_step %s" % r.get("prefill_step_size"), policy="plain", prompt=r.get("prompt_sha256"))
    elif k in ("mlx-vlm-spec", "mlx-vlm-nospec"):
        c.update(path="mlx-vlm Python (mlxspec.py)", binary="mlx-vlm ec9a754", weights="W4", kv="bf16",
                 flags=("block %s" % r["draft_block_size"]) if r.get("draft_block_size") else
                       ("block default (%s)" % (r.get("draft_stats") or {}).get("config_block_size", "?")
                        if r.get("draft_kind") else "no draft"), policy=r.get("draft_kind") or "plain",
                 prompt=r.get("prompt_sha256"))
    elif k == "race-client":
        eng = r.get("engine")
        fl = server_flags(r.get("server_cmd"))
        kv = re.search(r"--kv-bits (\d+)", fl)
        pol = "dflash" if "--dflash" in fl and "--no-dflash" not in fl else "plain"
        if pol == "dflash" and "--no-pld" not in fl:
            pol = "dflash+pld"
        c.update(path=f"{eng} HTTP server (race_client)", binary=f"{eng} {r.get('commit')}", weights="W4",
                 kv=int(kv.group(1)) if kv else "engine default",
                 flags=fl + (" env " + r["server_env"] if r.get("server_env") else ""), policy=pol, prompt=r.get("prompt_sha256"))
    elif k == "llama-server-rc":
        q = GGUF.get(r.get("gguf"), (None,))[0]
        ex = r.get("extra_args") or ""
        pol = "draft-mtp" if "draft-mtp" in ex else "draft-dflash2" if "draft-dflash2" in ex else "plain"
        c.update(path="llama-server HTTP (race_client, client clock)", binary="llama.cpp " + str(r.get("llama_commit")),
                 weights=q, kv="f16", flags=json.dumps(r.get("settings"), sort_keys=True) + (" " + ex if ex else ""),
                 policy=pol, prompt=r.get("prompt_sha256"))
    elif k in ("llama-server-ids", "llama-bench"):
        q = GGUF.get(r.get("gguf"), (None,))[0]
        ex = r.get("extra_args") or ""
        pol = "draft-mtp" if "draft-mtp" in ex else "draft-dflash2" if "draft-dflash2" in ex else "plain"
        c.update(path="llama-server HTTP (ids)" if k == "llama-server-ids" else "llama-bench (synthetic)",
                 binary="llama.cpp " + str(r.get("llama_commit")), weights=q, kv="f16",
                 flags=json.dumps(r.get("settings"), sort_keys=True) + (" " + ex if ex else ""), policy=pol,
                 prompt=r.get("prompt_sha256") or "synthetic")
    elif k == "mometal-bench":
        fl = re.sub(r"--(prompt-tokens|max-seq) \d+ ?", "", r.get("cmd") or "").strip()
        kv = re.search(r"--kv-bits (\d+)", fl)
        c.update(path="mometal bench CLI (realistic prompt)", binary="mometal d757431", weights="W4",
                 kv=int(kv.group(1)) if kv else "engine default", flags=fl, policy="plain",
                 prompt="mometal realistic %d tok" % r.get("prompt", 0))
    elif k in ("mometal-cli-bench", "filliptm-cli-bench"):
        fl = r.get("extra_args") or ""
        kv = re.search(r"--kv-bits (\d+)", fl)
        c.update(path=k.replace("-cli-bench", "") + " bench CLI (canonical text)", binary=k.split("-")[0],
                 weights="W4", kv=int(kv.group(1)) if kv else "engine default", flags=fl,
                 policy="dflash" if "--dflash" in fl and "--no-dflash" not in fl else "plain",
                 prompt=r.get("ids_sha256") or r.get("prompt_file_sha256"))
    return c


def exactness(c):
    """exact: the target computation is the model's own math at full precision for its weights (KV 16-bit or more,
    full lm_head, no approximate fast path, no speculation). speculative-exact-target: an exact target with a
    speculative drafter or prompt lookup that its authors call lossless (the streams' first divergence checks that).
    lossy: anything else (KV8, mometal FastLmHead auto / ANE-Split / w8a8 ANE prefill, filliptm ANE input
    projections). Returns (class, reason)."""
    k, fl, pol = c["kind"], str(c.get("flags") or ""), c.get("policy")
    spec = pol not in ("plain", None)
    if k == "eryth":
        if c.get("kv") != 16:
            return "lossy", "eryth kv8"
        return ("speculative-exact-target", "eryth kv16 + " + pol) if spec else ("exact", "eryth plain kv16")
    if k in ("mlx-vlm", "mlx-vlm-spec", "mlx-vlm-nospec", "mlx-vlm-prefill-diag"):
        return ("speculative-exact-target", "mlx-vlm bf16 KV + " + pol) if spec else ("exact", "mlx-vlm bf16 KV, plain")
    if k in ("llama-bench", "llama-server-ids", "llama-server-rc"):
        return ("speculative-exact-target", "llama.cpp f16 KV + " + pol) if spec else ("exact", "llama.cpp f16 KV")
    words = fl.split()
    kv16 = "--kv-bits 16" in fl
    noane = "--ane-models off" in fl
    nodf = "--no-dflash" in words or "--dflash" not in words
    nopld = "--no-pld" in words
    eng = "mometal" if k.startswith("mometal") or "mometal" in str(c.get("binary")) else "filliptm"
    if eng == "mometal":
        ok, why = kv16 and "--invariant" in words and noane, "needs --kv-bits 16 --invariant --ane-models off"
    else:
        ok, why = kv16 and noane and "--mtp off" in fl, "needs --kv-bits 16 --ane-models off --mtp off"
    if not ok:
        return "lossy", f"{eng}: {why} (GUARANTEES.md Default Quality Budget / runtime.mm ANE default)"
    if nodf and nopld:
        return "exact", f"{eng}: exact flags, no speculation"
    return "speculative-exact-target", f"{eng}: exact flags + " + ("DFlash" if not nodf else "") + \
        (" + PLD" if not nopld else "")


def main():
    host, rec, target = sys.argv[1:4]
    dry, replace = "--dry-run" in sys.argv, "--replace" in sys.argv
    hcfg = HOSTS[host]
    thermal_rescan.REC = rec   # start-of-row thermal state is read from RECORD_DIR/state/<host>/
    tag = f"canon-0.2.1-{host}-2026-12-17"
    binsha = {}
    vf = os.path.join(rec, "raw", host, "versions.txt")
    if os.path.exists(vf):
        m = re.search(r"binary sha1 ([0-9a-f]{40})", open(vf).read())
        if m:
            binsha = {"engine_binary_sha1": m.group(1)[:12]}
    binsha022 = {}
    df = os.path.join(rec, "raw", host, "E022", "driver.log")
    if os.path.exists(df):
        m = re.search(r"binary sha1 ([0-9a-f]{12})", open(df).read())
        if m:
            binsha022 = {"engine_binary_sha1": m.group(1)}
    schecks = stream_check.checks(rec, host)
    host_has_rc = any('"llama-server-rc"' in open(f).read()
                      for f in glob.glob(os.path.join(rec, "raw", host, "*", "results.jsonl")))
    rescan = {}
    rp = os.path.join(rec, "rescan-pid-rule.json")
    if os.path.exists(rp):
        for x in json.load(open(rp)).get(host, []):
            rescan[(x["state_dir"], x["kind"], x["decode_tps"])] = x
    keep, seen = [], set()
    if os.path.exists(target):
        for line in open(target):
            if line.startswith("{"):
                r = json.loads(line)
                if replace and (str(r.get("tag", "")).startswith(tag) or
                                str(r.get("tag", "")).startswith(tag.replace("0.2.1", "0.2.2", 1))):
                    continue
                seen.add((r.get("ts"), r.get("kind"), r.get("state_dir")))
            keep.append(line.rstrip("\n"))
    rel = os.path.relpath(os.path.join(rec, "state", host),
                          os.path.join(os.path.dirname(os.path.abspath(target)), "..", ".."))
    out, rejected = [], []
    srcs = [f for n in ("results.jsonl", "rerun_rows.jsonl", "diag_rows.jsonl")
            for f in glob.glob(os.path.join(rec, "raw", host, "*", n))]
    for src in sorted(srcs):
        phase = os.path.basename(os.path.dirname(src))
        for line in open(src):
            if not line.startswith("{"):
                continue
            r = json.loads(line)
            base = os.path.basename(r["state_dir"])
            r["state_dir"] = os.path.join(rel, base)
            if (r.get("ts"), r.get("kind"), r["state_dir"]) in seen:
                continue
            label = base.split("-", 2)[2]  # 20261217-091500-eryth-mtp1-2048 -> eryth-mtp1-2048
            r["bench_label"], r["phase"] = label, phase
            r.setdefault("label", label)
            parts = label.split("-")
            r["variant"] = "-".join(parts[1:-1]) if parts[0] in ("eryth", "eryth022") and len(parts) > 2 else \
                (parts[1] if parts[0] == "mlxvlm" and len(parts) > 2 else "plain")
            sfx = {"FAIR": "-fair", "COMP": "-comp", "COMP-X": "-comp", "COMP-F": "-comp"}.get(phase, "")
            if phase in SUPERSEDED:
                sfx = "-fair-superseded"
                r["superseded"] = SUPERSEDED[phase]
            if not r.get("tag") or r.get("tag") == "compare" or phase in SUPERSEDED:
                r["tag"] = tag + sfx
            if phase == "COMP-X":
                r["block_exclusive_lock"] = True
            if r["kind"] == "llama-server-ids" and host_has_rc:
                r["superseded"] = ("speed clock: llama-server's own timings, client wall only in total; rerun as "
                                   "llama-server-rc (race_client.py, client clock per phase). Its token streams still "
                                   "count for the drafted modes' losslessness checks")
            k = r["kind"]
            if k == "eryth":
                r.update(ERYTH_COMMON)
                r.update(binsha)
                if phase.startswith("E022"):
                    r.update(ERYTH022)
                    r.update(binsha022)
                r["weights"] = W8 if r.get("bits") == 8 else W4
                if r.get("dflash") or r.get("draft_choice") in ("explicit", "rule-dflash"):
                    r["drafter_dflash"] = DF
                if r.get("mtp"):
                    r["drafter_mtp"] = MTP[8 if r.get("bits") == 8 else 4]
                # the label and the recorded draft state must agree, else the row is ambiguous
                drafted_label = r["variant"] in ("mtp1", "dflash", "rule") or (
                    phase.startswith("E022") and re.sub(r"-g\d+$", "", r["variant"]).endswith("default"))
                if bool(r.get("drafted")) != drafted_label:
                    rejected.append((label, "label variant %s but drafted=%s" % (r["variant"], r.get("drafted"))))
                    continue
            elif k == "mlx-vlm":
                r.update(MLXVLM)
            elif k.startswith("llama"):
                g = r.get("gguf")
                if g not in GGUF:
                    rejected.append((label, "unknown GGUF %r" % g)); continue
                if not LLAMA_BUILD[host].startswith(str(r.get("llama_commit", ""))[:7]):
                    rejected.append((label, "llama_commit %s != host build %s" % (r.get("llama_commit"), LLAMA_BUILD[host])))
                    continue
                r["llama_commit_full"] = LLAMA_BUILD[host]
                r["quant"] = GGUF[g][0]
                r["weights"] = GGUF[g][1]
                r["compiler"] = "AppleClang 21.0.0.21000334" if host != "m5max" else "the M5 Max's existing build"
                ex = r.get("extra_args") or ""
                if "draft-mtp" in ex:
                    r["drafter"] = GMTP
                elif "draft-dflash2" in ex:
                    r["drafter"] = GDF
            elif k == "mometal-bench":
                r.update({"mometal_commit": COMMITS["mometal"], "weights": W4})
                r["prompt_set"] = "mometal bench built-in 'realistic' prompt (not the canonical ids, not synthetic)"
                r["prompt_note"] = "mometal bench without --synthetic builds its 'realistic' prompt (topic paragraphs + a C++ question)"
            elif k in ("mometal-cli-bench", "filliptm-cli-bench"):
                r["engine_commit_full"] = COMMITS[k.split("-")[0]]
                fl = r.get("extra_args", "")
                r["weights_detail"] = W4 + ("; " + DF if "--dflash" in fl and "--no-dflash" not in fl else "")
                if not (r.get("ids_check") or {}).get("identical"):
                    rejected.append((label, "CLI input ids not verified (tokcheck)")); continue
            elif k.startswith("mlx-vlm-"):
                r.update(MLXVLM)
                r["prompt_set"] = "eryth-prompts-v1"
                if r.get("draft_kind") == "dflash":
                    r["drafter"] = DF
                elif r.get("draft_kind") == "mtp":
                    mb = r.get("draft_made_by") or {}
                    r["drafter"] = ("mlx-vlm's own MTP drafter: %s from Qwen/Qwen4-35B-A3B c93e56b shards 31-33, "
                                    "model.safetensors sha256 %s" % (mb.get("how"),
                                    str(mb.get("model_safetensors_sha256"))[:16])) if mb else "unknown (no draft_made_by)"
            elif k == "race-client":
                sc = r.get("server_cmd", "")
                r["weights_detail"] = W4 + ("; " + DF if "--dflash" in sc and "--no-dflash" not in sc else "")
                r["engine_commit_full"] = COMMITS.get(r.get("engine"), "?")
            pc, dc = CLOCKS.get(k, (None, None))  # the row's own statement wins (clibench, mlxspec write theirs)
            r.setdefault("prefill_clock", pc)
            r.setdefault("decode_clock", dc)
            r["gen_definition"] = GEN_DEF.get(k, "see row")
            ms = r.get("machine_state") or {}
            r.setdefault("wall_s", ms.get("duration_s"))
            if k == "llama-bench":
                r["peak_ctx_tokens"] = (r.get("depth") or 0) + (r.get("gen") or 0)
            elif k == "race-client":
                r["peak_ctx_tokens"] = (r.get("prompt") or 0) + (r.get("gen") or 0)
            else:
                r["peak_ctx_tokens"] = (r.get("prompt") or 0) + (r.get("gen") or 0) + 1
            if (host, base) in INVALID:
                r["invalid"] = True
                r["invalid_reason"] = INVALID[(host, base)]
            x = rescan.get((base, k, r.get("decode_tps")))
            if x:
                r["rescan_contended_pid_rule"] = x["contended_pid_rule"]
                r["rescan_contended_material"] = x["contended_material"]
                r["rescan_foreign_cpu"] = x["foreign_cpu"]
                r["rescan_material_foreign"] = x["material_foreign"]
                r["rescan_gpu_busy_before_start"] = x["gpu_busy_before_start"]
            # thermal (2026-12-17): pressure at the row's start from its own state.jsonl (first sample); a row that
            # started above nominal counts as contended, like a foreign process
            ts_ = thermal_rescan.start_state((host, base)) or {}
            if r.get("thermal_start"):  # rows run under rowguard v3 carry the gate's own reading
                ts_["start_pressure"] = r["thermal_start"].get("thermal_pressure") or ts_.get("start_pressure")
            r["thermal_start_pressure"] = ts_.get("start_pressure")
            r["thermal_start_gpu_c"] = ts_.get("start_gpu_c")
            r["thermal_max_pressure"] = ts_.get("max_pressure")
            r["thermal_max_gpu_c"] = ts_.get("max_gpu_c")
            r["contended_thermal"] = ts_.get("start_pressure") not in (None, "nominal")
            g_ = r.get("rowguard") or {}
            if "foreign CPU by CPU seconds" in str(g_.get("rule")):
                # rowguard v5+ rows: foreign CPU judged by measured CPU seconds only (the name rule is a record)
                r["contended"] = bool(g_.get("contended_pid_rule")) or bool(g_.get("contended_thermal"))
            r["contended_effective"] = (bool(r.get("contended")) or bool(r.get("rescan_contended_material"))
                                        or r["contended_thermal"])
            cfg = identity(host, r, label, binsha)
            r["config"] = cfg
            r["config_key"] = json.dumps(cfg, sort_keys=True)
            r["config_id"] = hashlib.sha256(r["config_key"].encode()).hexdigest()[:10]
            r["exactness"], r["exactness_reason"] = exactness(cfg)
            # measured: a drafted mode stays speculative-exact-target only when all its streams equal its own plain
            # greedy; one divergence -> lossy, no compared stream -> unverified (stream_check.py)
            sname = re.sub(r"-g\d+$", "", "-".join(base.split("-")[2:-1]))
            if sname.startswith("llamarc-"):  # same server flags as llama-*; its token streams are those rows'
                sname = "llama-" + sname[len("llamarc-"):]
            skey = (sname, r.get("bits"), r.get("kv_bits")) if k == "eryth" else sname
            cs = schecks.get(skey)
            if r["exactness"] == "speculative-exact-target" or cs:
                v, note = stream_check.verdict(cs or [])
                r["stream_checks"] = cs or []
                r["stream_verdict"] = note
                if r["exactness"] == "speculative-exact-target":
                    r["exactness_flags"] = r["exactness"]
                    r["exactness"] = v
                r["exactness_reason"] += "; " + note
            r["exact"] = r["exactness"] == "exact"
            r["host_hw"] = hcfg["hw"]
            r["host_conditions"] = hcfg["cond"]
            out.append(r)
    print(f"{host}: {len(out)} rows to add; {len(rejected)} rejected" + ("; replacing" if replace else ""), file=sys.stderr)
    for lab, why in rejected:
        print(f"  rejected {lab}: {why}", file=sys.stderr)
    if not dry:
        with open(target + ".tmp", "w") as f:
            for line in keep:
                f.write(line + "\n")
            for r in out:
                f.write(json.dumps(r) + "\n")
        os.replace(target + ".tmp", target)


if __name__ == "__main__":
    main()
