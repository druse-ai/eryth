#!/usr/bin/env python3
"""One speed row for an engine that serves an OpenAI /v1/completions API and takes token-id prompts
(mometal, filliptm qwen4-metal4, llama-server, ...). Used by comp_driver.sh and fair_driver.sh; prints one JSON row (last
stdout line) so tools/bench.sh can merge in the machine state. Stdlib only, plus `tokenizers` when --tokenizer is given.

  race_client.py --engine mometal --server-cmd '<cmd with {port}>' --ids ids_2048.txt [--ref ref_2048.txt]
      [--gen 128] [--tokenizer tokenizer.json] [--log server.log] [--settings '{"kv": 16}'] [--weights NAME]

Steps: start the server, wait for it to answer, one warm-up request on a prompt that shares no prefix with the timed
one (ids[1:1025], 8 tokens, cache off), then one timed streaming request: the exact prompt token ids, greedy
(temperature 0, top_k 1), `max_tokens` = gen, prompt cache off. The client clock gives:
  - prefill_tps: prompt tokens / time to the first streamed token (includes the first decode step and HTTP),
  - decode_tps: (completion tokens - 1) / (time of the last streamed token - time of the first),
  - client_wall_s: whole request.
The server's own numbers are parsed from its log when it prints them (mometal `[req] ... ttft= decode=`).
Peak RSS of the server process is sampled every 0.5 s with ps (Metal buffers that are not resident in the process
are not counted; machine_state.py records wired and GPU memory for the whole machine).
Output agreement: the reference token ids (mlx-vlm greedy) are decoded one prefix at a time; tokens_matched_vs_ref is
the longest reference prefix whose text is a prefix of the engine's text.
"""
import argparse, json, os, re, shlex, socket, subprocess, sys, threading, time, urllib.request


def http_json(url, body=None, timeout=10):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def stream_completion(url, body, timeout=7200):
    """POST with stream=true; returns (text, event_times, usage, t_start, t_end, n_events)."""
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    text, times, usage, chunks = [], [], None, 0
    stream_completion.timings = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("timings"):  # llama-server: its own prompt/predicted timings ride on the stream's last event
                stream_completion.timings = ev["timings"]
            for ch in ev.get("choices") or []:
                t = ch.get("text")
                if t is None:
                    dl = ch.get("delta") or {}
                    t = (dl.get("reasoning_content") or "") + (dl.get("reasoning") or "") + (dl.get("content") or "")
                if t:
                    text.append(t)
                    times.append(time.time())
                    chunks += 1
    return "".join(text), times, usage, t0, time.time(), chunks


def rss_sampler(pid, out, stop):
    while not stop.is_set():
        try:
            v = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
            if v:
                out[0] = max(out[0], int(v) / 1e6)
        except Exception:
            pass
        stop.wait(0.5)


def load_tokenizer(path):
    """tokenizer.json through `tokenizers`: 0.x encodes with the Tokenizer itself, 1.x with Tokenizer.compile()."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(path)
    return tok if hasattr(tok, "encode") else tok.compile()


def matched_prefix(tok, ref_ids, text):
    n = 0
    for k in range(1, len(ref_ids) + 1):
        if text.startswith(tok.decode(ref_ids[:k], skip_special_tokens=False)):
            n = k
        else:
            break
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--server-cmd", required=True, help="server command line; {port} is replaced")
    ap.add_argument("--env", default="", help="extra env for the server, 'A=1 B=2'")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--chat-user", help="for engines that take no token ids: this file holds the ids decoded to text; "
                    "its user message is sent to /v1/chat/completions so the server renders the same chat template "
                    "(check usage.prompt_tokens == the id count); reasoning and content deltas are joined in order")
    ap.add_argument("--ref", help="mlx-vlm greedy token ids")
    ap.add_argument("--ref2", help="eryth greedy token ids")
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--port", type=int, default=8120)
    ap.add_argument("--tokenizer")
    ap.add_argument("--log")
    ap.add_argument("--out", help="write the engine's text here")
    ap.add_argument("--settings", default="{}", help="JSON object copied into the row")
    ap.add_argument("--weights", default="")
    ap.add_argument("--commit", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--health", default="/health")
    ap.add_argument("--load-timeout", type=int, default=900)
    ap.add_argument("--extra-body", default="{}", help="JSON merged into both request bodies")
    ap.add_argument("--row-extra", default="{}", help="JSON merged into the row last (e.g. kind, gguf, llama_commit)")
    a = ap.parse_args()

    ids = [int(x) for x in open(a.ids).read().replace(",", " ").split()]
    env = dict(os.environ)
    for kv in shlex.split(a.env):
        k, v = kv.split("=", 1)
        env[k] = v
    cmd = shlex.split(a.server_cmd.replace("{port}", str(a.port)))
    log = open(a.log, "w") if a.log else subprocess.DEVNULL
    t_launch = time.time()
    srv = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
    peak = [0.0]
    stop = threading.Event()
    threading.Thread(target=rss_sampler, args=(srv.pid, peak, stop), daemon=True).start()
    base = f"http://127.0.0.1:{a.port}"
    extra = json.loads(a.extra_body)
    try:
        probe = "no probe yet"
        while True:
            if srv.poll() is not None:
                sys.exit(f"server exited with {srv.returncode}; see {a.log}")
            try:
                with urllib.request.urlopen(base + a.health, timeout=2) as r:
                    if r.status == 200:
                        break
                    probe = f"status {r.status}"
            except Exception as e:
                probe = repr(e)
            if time.time() - t_launch > a.load_timeout:
                sys.exit(f"server did not come up in {a.load_timeout} s; last {base + a.health}: {probe}; see {a.log}")
            time.sleep(1)
        load_s = time.time() - t_launch
        url = base + "/v1/completions"
        common = {"temperature": 0, "top_k": 1, "top_p": 1.0, "presence_penalty": 0, "frequency_penalty": 0,
                  "repetition_penalty": 1.0, "cache_prompt": False, "stream": True,
                  "stream_options": {"include_usage": True}}
        common.update(extra)
        if a.chat_user:
            user = open(a.chat_user).read().split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]
            curl = base + "/v1/chat/completions"
            stream_completion(curl, {**common, "messages": [{"role": "user", "content": user[7:4103]}], "max_tokens": 8})
            text, times, usage, t0, t1, chunks = stream_completion(
                curl, {**common, "messages": [{"role": "user", "content": user}], "max_tokens": a.gen})
        else:
            stream_completion(url, {**common, "prompt": ids[1:1025], "max_tokens": 8})
            text, times, usage, t0, t1, chunks = stream_completion(url, {**common, "prompt": ids, "max_tokens": a.gen})
    finally:
        stop.set()
        srv.terminate()
        try:
            srv.wait(30)
        except subprocess.TimeoutExpired:
            srv.kill()
        if a.log:
            log.close()
    n_gen = (usage or {}).get("completion_tokens")
    tokens_from = "usage"
    if not n_gen and a.tokenizer:
        n_gen = len(load_tokenizer(a.tokenizer).encode(text, add_special_tokens=False).ids)
        tokens_from = "re-encoded text"
    n_prompt = len(ids)
    if a.chat_user and (usage or {}).get("prompt_tokens"):
        n_prompt = usage["prompt_tokens"]
    ttft = times[0] - t0 if times else None
    dec_s = times[-1] - times[0] if len(times) > 1 else None
    row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "kind": "race-client", "machine": socket.gethostname(),
           "engine": a.engine, "label": a.label, "tag": a.tag, "commit": a.commit, "weights": a.weights,
           "ids": os.path.basename(a.ids), "prompt": n_prompt, "prompt_ids_in_file": len(ids),
           "prompt_as": "chat user text (server renders the template)" if a.chat_user else "token ids", "gen": n_gen, "gen_tokens_from": tokens_from,
           "stream_events": chunks, "prefill_tps": round(n_prompt / ttft, 2) if ttft else None,
           "ttft_s": round(ttft, 3) if ttft else None,
           "decode_tps": round((n_gen - 1) / dec_s, 3) if (n_gen and dec_s) else None,
           "decode_s": round(dec_s, 3) if dec_s else None, "client_wall_s": round(t1 - t0, 3),
           "load_s": round(load_s, 1), "peak_rss_gb": round(peak[0], 2), "usage": usage,
           "settings": json.loads(a.settings), "server_cmd": a.server_cmd, "server_env": a.env}
    if a.log and os.path.exists(a.log):
        # mometal family: "[req] prompt=.. ttft=..ms decode=.. tok/s" or "[batch-req] prompt=.. ttft=..ms ... eff_decode=.. tok/s"
        reqs = [l.strip() for l in open(a.log, errors="replace") if l.startswith(("[req] prompt=", "[batch-req] prompt="))]
        if reqs:
            last = reqs[-1]
            row["server_req_line"] = last[:400]
            m = re.search(r"ttft=([\d.]+)ms", last)
            if m:
                row["server_ttft_ms"] = float(m.group(1))
            m = re.search(r"(?:eff_decode|decode)=([\d.]+) tok/s", last)
            if m:
                row["server_decode_tps"] = float(m.group(1))
            m = re.search(r"cached=(\d+)", last)
            if m:
                row["server_cached_tokens"] = int(m.group(1))
    tm = stream_completion.timings
    if tm:  # the server's clock next to the client's (llama-server); tables compare the client clock
        row["server_timings"] = tm
        if tm.get("prompt_per_second"):
            row["server_prefill_tps"] = round(tm["prompt_per_second"], 2)
        if tm.get("predicted_per_second"):
            row["server_decode_tps"] = round(tm["predicted_per_second"], 3)
        if "draft_n" in tm:
            row["draft_n"], row["draft_n_accepted"] = tm.get("draft_n"), tm.get("draft_n_accepted")
    row.update(json.loads(a.row_extra))
    if a.out:
        open(a.out, "w").write(text)
    if a.tokenizer:
        tok = load_tokenizer(a.tokenizer)
        for key, path in (("tokens_matched_vs_mlxvlm", a.ref), ("tokens_matched_vs_eryth", a.ref2)):
            if path and os.path.exists(path):
                ref = [int(x) for x in open(path).read().split()]
                row[key] = matched_prefix(tok, ref, text)
    print(json.dumps(row))


if __name__ == "__main__":
    main()
