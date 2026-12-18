#!/usr/bin/env python3
"""Preflight for an OpenAI-compatible LLM server, before a long benchmark run starts.

Catches runtime defaults that silently waste a run (2026-12-16: mlx-vlm ships prefix caching
off, APC_ENABLED=0, so a long 1M-context run re-prefilled 230K tokens on every request and
spent 2.6 of 3.9 hours on it before anyone noticed). Checks, with two real chat requests:

  timings    the reply carries speed (timings.predicted_n/ms or usage); else we can't record speed
  thinking   a reasoning model actually reasons (reasoning_content or <think>), when --thinking
  cache      the 2nd request, which extends the 1st, reuses the prefix (timings.cache_n or
             usage.prompt_tokens_details.cached_tokens >= --min-cache-frac of the 1st prompt)
  ctx        the server's context is at least --ctx (llama-server /props; others: reported, not checked)

Exit 1 if any check fails; the result JSON goes to --out. Stdlib only.

  llm_preflight.py --port 8104 [--model NAME] [--thinking] [--ctx 1048576] [--out preflight.json]
"""
import argparse, json, sys, time, urllib.request

FILLER = ("The quarterly inventory report lists every SKU with its on-hand count, reorder point, "
          "supplier and last receipt date. ")


def post(url, body, timeout):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r), (time.time() - t) * 1000


def cached(resp):
    tm = resp.get("timings") or {}
    if "cache_n" in tm:
        return int(tm["cache_n"])
    det = (resp.get("usage") or {}).get("prompt_tokens_details") or {}
    return int(det["cached_tokens"]) if "cached_tokens" in det else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--model", default="x")
    ap.add_argument("--thinking", action="store_true", help="the model must produce reasoning")
    ap.add_argument("--ctx", type=int, default=0, help="required context (tokens)")
    ap.add_argument("--min-cache-frac", type=float, default=0.8)
    ap.add_argument("--prompt-words", type=int, default=3000)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--out")
    a = ap.parse_args()
    base = f"http://{a.host}:{a.port}"
    checks, info = {}, {}

    reps = max(1, a.prompt_words // len(FILLER.split()))
    msgs = [{"role": "system", "content": "You are a careful assistant.\n\n" + FILLER * reps},
            {"role": "user", "content": "In one short sentence: what does the report list?"}]
    body = {"model": a.model, "messages": msgs, "max_tokens": 64, "temperature": 0}
    r1, ms1 = post(base + "/v1/chat/completions", body, a.timeout)
    m1 = r1["choices"][0]["message"]
    p1 = (r1.get("usage") or {}).get("prompt_tokens") or (r1.get("timings") or {}).get("prompt_n")
    tm = r1.get("timings") or {}
    checks["timings"] = bool(tm.get("predicted_n") and tm.get("predicted_ms")) or bool((r1.get("usage") or {}).get("completion_tokens"))
    info["server_timings"] = bool(tm.get("predicted_ms"))
    has_reasoning = bool(m1.get("reasoning_content")) or "<think>" in (m1.get("content") or "")
    info["reasoning_chars"] = len(m1.get("reasoning_content") or "")
    if a.thinking:
        checks["thinking"] = has_reasoning

    msgs2 = msgs + [{"role": "assistant", "content": m1.get("content") or ""},
                    {"role": "user", "content": "And who supplies the items? One sentence."}]
    r2, ms2 = post(base + "/v1/chat/completions", dict(body, messages=msgs2), a.timeout)
    c2 = cached(r2)
    info.update(prompt1_tokens=p1, req1_ms=round(ms1), req2_ms=round(ms2), cache_n_2=c2,
                prompt2_n=(r2.get("timings") or {}).get("prompt_n"))
    checks["cache"] = c2 is not None and p1 is not None and c2 >= a.min_cache_frac * p1

    n_ctx = None
    try:
        with urllib.request.urlopen(base + "/props", timeout=10) as r:
            props = json.load(r)
        n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx") or props.get("n_ctx")
    except Exception:
        pass
    info["server_ctx"] = n_ctx
    if a.ctx and n_ctx is not None:
        checks["ctx"] = int(n_ctx) >= a.ctx

    ok = all(checks.values())
    res = {"ok": ok, "checks": checks, "info": info, "t": time.strftime("%F %T")}
    line = json.dumps(res)
    print(line)
    if a.out:
        open(a.out, "w").write(line + "\n")
    if not ok:
        bad = [k for k, v in checks.items() if not v]
        print(f"PREFLIGHT FAILED: {', '.join(bad)}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
