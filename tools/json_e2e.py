#!/usr/bin/env python3
"""Exercise Qwen4 or Glimmer structured chat through a local eryth server with --test-hooks."""
import argparse
import json
import urllib.request


def complete(url, prompt, fmt, stream, temp, limit=512, effort="low", cached=False):
    body = {"model": "m", "messages": [{"role": "user", "content": prompt}], "max_tokens": limit,
            "temperature": temp, "top_k": 32, "top_p": 0.95, "seed": 123, "reasoning_effort": effort,
            "response_format": fmt, "stream": stream}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        if stream:
            parts = [json.loads(line[6:]) for line in r if line.startswith(b"data: ") and line.strip() != b"data: [DONE]"]
            choices = [p["choices"][0] for p in parts if p.get("choices")]
            message = {k: "".join(c["delta"].get(k) or "" for c in choices) for k in ("content", "reasoning_content")}
            finish = choices[-1]["finish_reason"]
        else:
            choice = json.load(r)["choices"][0]
            message, finish = choice["message"], choice["finish_reason"]
    with urllib.request.urlopen(url + "/test/last", timeout=10) as r:
        state = json.load(r)
    if cached:
        assert state["load"]["cache_n"] == len(state["prompt_ids"])
    g = state["gen"]
    assert g["n_tokens"] == len(state["prompt_ids"]) + len(g["ids"])
    print(fmt["type"], "stream", stream, finish, g["draft"], g["spec_accepted"], "/", g["spec_drafted"],
          "passes", g["passes"], "tokens", len(g["ids"]), "reasoning chars", len(message.get("reasoning_content") or ""),
          "answer", repr(message["content"]), flush=True)
    assert finish == g["finish"] == ("length" if limit == 1 else "stop")
    if limit == 1:
        assert len(g["ids"]) == 1
        return
    if effort == "none":
        assert not message.get("reasoning_content")
    elif cached:
        assert message.get("reasoning_content")
    value = json.loads(message["content"])
    assert isinstance(value, dict)
    return value, g


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("url")
    ap.add_argument("--qwen", action="store_true")
    ap.add_argument("--expect-draft", choices=["none", "dflash", "mtp", "lookup"], required=True)
    args = ap.parse_args()
    prompt = "Review this Python addition function. Give one short reason. def add(a,b): return a-b"
    fmt = {"type": "json_schema", "json_schema": {"name": "review", "strict": True, "schema": {
        "type": "object", "properties": {"verdict": {"type": "string", "enum": ["approve", "reject"]},
        "reason": {"type": "string"}, "review_id": {"const": "forced-check-987654321"}},
        "required": ["verdict", "reason", "review_id"], "additionalProperties": False}}}
    complete(args.url, prompt, fmt, True, 0, 1)
    for stream, temp in [(False, 0), (True, 0.7)]:
        v, g = complete(args.url, prompt, fmt, stream, temp, effort="none" if args.qwen and stream else "low",
                        cached=args.qwen and not stream)
        if not args.qwen:
            assert g["passes"] < len(g["ids"])
        assert g["draft"] == args.expect_draft
        if args.expect_draft != "none":
            assert g["spec_drafted"] > 0
        assert set(v) == {"verdict", "reason", "review_id"} and v["review_id"] == "forced-check-987654321"
        assert v["verdict"] in ("approve", "reject") and isinstance(v["reason"], str)
    value, _ = complete(args.url, 'Return just the JSON object {"ok":true}.', {"type": "json_object"}, True, 0,
                        effort="none" if args.qwen else "low")
    assert value == {"ok": True}
    print("JSON passed")


if __name__ == "__main__":
    main()
