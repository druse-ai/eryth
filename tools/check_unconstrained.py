#!/usr/bin/env python3
"""Compare Qwen4 serve builds without response_format, using the engine's generation clock."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess

from tokenizers import Tokenizer


def measure(args, binary, prompt, cases):
    command = [binary, "serve", "--model", args.model, "--ctx", "2048", "--preset", "none",
               "--mtp-weights", args.mtp_weights, "--dflash", args.dflash]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as engine:
        def call(cmd, **fields):
            print(json.dumps(dict(cmd=cmd, **fields)), file=engine.stdin, flush=True)
            result = json.loads(engine.stdout.readline())
            assert result["ok"], result
            return result

        info = call("info")
        assert info["mtp"] and info["dflash"], info
        for draft, temp, flags in cases:
            for length in (16, args.tokens):
                call("reset")
                call("prefill", ids=prompt, path="batched")
                result = call("generate", max_tokens=length, seed=42, top_k=20, temperature=temp,
                              stop_ids=[], **flags)
                assert result["draft"] == draft and len(result["ids"]) == length, result
                if draft != "none":
                    assert result["spec_drafted"] > 0, result
            yield (draft, temp), result
        engine.stdin.close()
        assert engine.wait() == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "model", "mtp-weights", "dflash"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--tokens", type=int, default=64)
    args = parser.parse_args()
    tok = Tokenizer.from_file(str(Path(args.model) / "tokenizer.json"))
    if not hasattr(tok, "encode"):
        tok = tok.compile()
    prompt = tok.encode("<|im_start|>user\nWrite Python code to parse a CSV file and sort rows by date."
                        "<|im_end|>\n<|im_start|>assistant\n<think></think>", add_special_tokens=False).ids
    cases = [("none", 0, {"draft": "none"}), ("none", 0.7, {"draft": "none"}),
             ("mtp", 0, {"mtp": 2}), ("mtp", 0.7, {"mtp": 2}), ("dflash", 0, {"dflash": 3})]
    reference, rates = {}, {}
    builds = [("baseline", args.baseline), ("candidate", args.candidate)]
    for repeat in range(3):
        for label, binary in builds:
            for key, result in measure(args, binary, prompt, cases):
                assert reference.setdefault(key, result["ids"]) == result["ids"], (label, repeat, key, result)
                rate = 1000 * args.tokens / result["predicted_ms"]
                rates.setdefault((key, label), []).append(rate)
                print(json.dumps(dict(build=label, repeat=repeat, draft=key[0], temperature=key[1],
                                      tokens=args.tokens, tps=rate, ids=result["ids"])), flush=True)
        builds.reverse()
        cases = cases[1:] + cases[:1]
    for (key, label), values in rates.items():
        print(label, key, "median %.2f range %.2f..%.2f" % (statistics.median(values), min(values), max(values)))


if __name__ == "__main__":
    main()
