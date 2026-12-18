#!/usr/bin/env python3
"""Parse one `mometal bench` / `qwen4-metal4 bench` output into a JSON row (see clibench.sh). Exits non-zero, with the
reason, when the output has no recognisable Prefill/Decode lines, when the engine's prompt is not L - 256 tokens, or
when the input identity checks fail; a parse failure is reported as a harness failure ("clibench_parse: ..."), never
as a competitor failure.

  clibench_parse.py OUT ERR --t0 T --t1 T --engine mometal|filliptm --length L --gen G --flags "..." \
      --prompt-file F --argv-equals-file true|false --tokcheck tokcheck/results.jsonl
  clibench_parse.py --selftest        parse the fixtures in tests/ and check the fields
"""
import argparse
import hashlib
import json
import os
import re
import socket
import sys
import time

PROMPT = re.compile(r"Prompt:\s+(\d+) tok \((\w+)\)")
# mometal d757431 cli_eval.cpp:1304
PF_WALL = re.compile(r"Prefill:\s+(\d+) tok in ([\d.]+) ms wall \(([\d.]+) tok/s \| gpu ([\d.]+) ms\)")
# filliptm 76923b3 cli_eval.cpp:586 (X ms and tok/s from pf.gpu_ms, line 516)
PF_GPU = re.compile(r"Prefill:\s+(\d+) tok in ([\d.]+) ms \(([\d.]+) tok/s\)")
DECODE = re.compile(r"Decode:\s+(\d+) tok in ([\d.]+) ms \(([\d.]+) tok/s \| avg ([\d.]+) ms/tok \| min ([\d.]+) ms/rnd"
                    r" \| max ([\d.]+) ms/rnd\)")
RSS = re.compile(r"(\d+)\s+maximum resident set size")


def parse(out):
    pm, dc = PROMPT.search(out), DECODE.search(out)
    r = {}
    m = PF_WALL.search(out)
    if m:
        n, wall_ms, tps, gpu_ms = int(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))
        r.update(prompt=n, prefill_s=wall_ms / 1e3, prefill_tps=tps, prefill_gpu_ms=gpu_ms,
                 prefill_gpu_tps=round(n / (gpu_ms / 1e3), 2) if gpu_ms else None,
                 prefill_clock="engine wall (steady_clock around the GPU-synced prefill, includes the first token)",
                 prefill_line_format="mometal: wall + gpu")
    else:
        m = PF_GPU.search(out)
        if not m:
            raise ValueError("no Prefill line in either known format")
        n, gpu_ms, tps = int(m.group(1)), float(m.group(2)), float(m.group(3))
        # filliptm prints GPU time only; there is no wall prefill to report, so prefill_tps is the GPU-time rate and
        # is labelled as such (prefill_clock); tables must not mix it with wall-clock prefill
        r.update(prompt=n, prefill_s=None, prefill_tps=tps, prefill_gpu_ms=gpu_ms, prefill_gpu_tps=tps,
                 prefill_clock="GPU time only (command-buffer GPU ms summed by the engine; no wall clock printed)",
                 prefill_line_format="filliptm: gpu only")
    if not dc:
        raise ValueError("no Decode line")
    r.update(prompt_mode=pm.group(2) if pm else None, gen=int(dc.group(1)), tokens_generated=int(dc.group(1)),
             decode_s=float(dc.group(2)) / 1e3, decode_tps=float(dc.group(3)), ms_per_token=float(dc.group(4)),
             min_ms_per_round=float(dc.group(5)), max_ms_per_round=float(dc.group(6)),
             decode_clock="engine wall (steady_clock over the decode loop; N tokens after the first, no EOS stop)")
    s = RSS.search(out)
    r["peak_rss_gb"] = round(int(s.group(1)) / 1e9, 2) if s else None
    r["spec_lines"] = [l.strip() for l in out.splitlines() if re.search(r"accept|spec|draft|rounds|tok/rnd", l, re.I)][:8]
    return r


def selftest():
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests")
    m = parse(open(os.path.join(here, "clibench_mometal.txt")).read())
    assert m["prompt"] == 1792 and m["prefill_line_format"].startswith("mometal") and m["prefill_s"] > 0, m
    f = parse(open(os.path.join(here, "clibench_filliptm.txt")).read())
    assert f["prompt"] == 1792 and f["prefill_s"] is None and f["prefill_gpu_tps"] == f["prefill_tps"], f
    assert m["decode_tps"] > 0 and f["decode_tps"] > 0
    print("clibench_parse selftest ok")


def main():
    if sys.argv[1:] == ["--selftest"]:
        return selftest()
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("err")
    for k in ("--t0", "--t1", "--engine", "--length", "--gen", "--flags", "--prompt-file", "--argv-equals-file",
              "--tokcheck"):
        ap.add_argument(k)
    a = ap.parse_args()
    text = open(a.out).read() + open(a.err).read()
    try:
        r = parse(text)
    except ValueError as e:
        sys.exit("clibench_parse: harness could not parse the engine output (%s); see %s" % (e, a.out))
    L = int(a.length)
    psha = hashlib.sha256(open(a.prompt_file, "rb").read()).hexdigest()
    tc = None
    if a.tokcheck and os.path.exists(a.tokcheck):
        for l in open(a.tokcheck):
            x = json.loads(l)
            if x.get("engine") == a.engine and x.get("prompt_sha256") == psha:
                tc = x
    row = {"kind": a.engine + "-cli-bench", "path": "cli-bench", "tag": os.environ.get("TAG", ""),
           "label": os.environ.get("LABEL", ""), "machine": socket.gethostname().split(".")[0],
           "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "cmd": "%s bench MODEL --raw --prompt \"$(cat prompt_%d.txt)\" --gen-tokens %s --max-seq %d %s"
                  % (a.engine, L, a.gen, L, a.flags),
           "extra_args": a.flags, "prompt_set": "eryth-prompts-v1", "prompt_file_sha256": psha,
           "argv_equals_prompt_file": a.argv_equals_file == "true",
           "ids_check": tc, "ids_sha256": tc.get("ids_sha256") if tc else None,
           "prompt_tokens_match": r["prompt"] == L - 256, "ctx": L,
           "peak_ctx": r["prompt"] + r["gen"] + 1, "wall_s": round(float(a.t1) - float(a.t0), 2)}
    row.update(r)
    row["header"] = [l.strip() for l in text.splitlines()[:4]]
    print(json.dumps(row))
    bad = []
    if r["prompt"] != L - 256:
        bad.append("prompt is %d tokens, expected %d" % (r["prompt"], L - 256))
    if a.argv_equals_file != "true":
        bad.append("argv prompt differs from the prompt file")
    if not (tc and tc.get("identical")):
        bad.append("no passing tokcheck entry for this engine and prompt file")
    if bad:
        sys.exit("clibench_parse: " + "; ".join(bad))


if __name__ == "__main__":
    main()
