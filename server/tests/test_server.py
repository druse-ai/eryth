"""The server against mock_engine.py: prompt cache, context limits, crash recovery, and the HTTP API as
an external agent harness uses it."""
import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from util import MODEL_DIR, SERVER, needs_model

from cases import SYSTEM, TOOLS
from backend import SERVER_CMD, ChatFormat, HTTPError, Server

MOCK = f"{sys.executable} {SERVER / 'mock_engine.py'}"
CALL_LS = ("Look first.</think><tool_call>\n<function=list_dir>\n<parameter=path>\n.\n</parameter>\n</function>\n"
           "</tool_call><|im_end|>")
CALL_READ = ("Now read it.</think><tool_call>\n<function=read_file>\n<parameter=path>\ncalc.py\n</parameter>\n"
             "</function>\n</tool_call><|im_end|>")
DONE = "All good.</think>The file is fine.<|im_end|>"
# the same reply in a non-canonical layout: re-rendering trims the whitespace, so the live state no longer matches
CALL_LS_LOOSE = ("\nLook first.\n</think>\n\n<tool_call>\n<function=list_dir>\n<parameter=path>\n.\n</parameter>\n"
                 "</function>\n</tool_call><|im_end|>")


def make_server(script=(), ctx=32768, snapshots=4, kv=None, cache_generated=False, snapshot_gb=0, max_queue=64,
                mtp=None, mtp_weights=None, server_args=(), stderr=None, spec=0, preset=None, dflash=None, model=None,
                **env):
    f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump(list(script), f)
    f.close()
    os.environ.update({"MOCK_SCRIPT": f.name, "MOCK_DEBUG": "1", "MOCK_STOP_IN_STATE": "1", "MOCK_DIE_AFTER": "0",
                       "MOCK_STREAM_CHUNKS": "1", "MOCK_TOKEN_S": "0", "MOCK_NO_STREAM": "0", "MOCK_SNAP_BUDGET": "0",
                       "MOCK_NO_SNAPSHOT_BYTES": "0", "MOCK_PREFILL_S": "0", "MOCK_NO_START": "", "MOCK_GARBAGE": "",
                       "MOCK_REFUSE_SEED": "-1", "MOCK_VISION": "0", "ERYTH_TEST_IMAGE_HELPER": "", "MOCK_PRESETS": "0",
                       **{k: str(v) for k, v in env.items()}})
    a = argparse.Namespace(model=str(model or MODEL_DIR), engine=MOCK, engine_args="", engine_log=None, ctx=ctx,
                           model_id="mock", snapshots=snapshots, snapshot_gb=snapshot_gb, spec=spec, stats_log=None,
                           kv=kv, cache_generated=cache_generated, max_queue=max_queue, mtp=mtp,
                           mtp_weights=mtp_weights, server_args=server_args, stderr=stderr, preset=preset,
                           dflash=dflash)
    srv = Server(a)
    srv.script_path = f.name
    srv.start_engine()
    return srv


def body(messages, **kw):
    return {"messages": messages, "tools": TOOLS, "tool_choice": "auto", "temperature": 1.0, "top_p": 0.95,
            "top_k": 20, "min_p": 0.0, "max_tokens": 4096, "chat_template_kwargs": {"preserve_thinking": True}, **kw}


def reply_msg(resp):
    m = resp["choices"][0]["message"]
    am = {"role": "assistant", "content": m.get("content") or ""}
    if m.get("tool_calls"):
        am["tool_calls"] = m["tool_calls"]
    if m.get("reasoning_content"):
        am["reasoning_content"] = m["reasoning_content"]
    return am


@needs_model
class TestCache(unittest.TestCase):
    def tearDown(self):
        self.srv.engine.stop()
        Path(self.srv.script_path).unlink(missing_ok=True)

    def turn(self, msgs, **kw):
        resp = self.srv.complete(body(msgs, **kw))
        # the engine held exactly the prompt when generation started
        self.assertEqual(self.srv.last["gen"]["state"], self.srv.last["prompt_ids"])
        return resp

    def test_agent_turns_prefill_only_the_suffix(self):
        # --cache-generated: the live state, generated tokens included, is reused (fast, not exact)
        self.srv = make_server([CALL_LS, CALL_READ, DONE], cache_generated=True)
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Check calc.py."}]
        r1 = self.turn(msgs)
        t1 = r1["timings"]
        p1 = r1["usage"]["prompt_tokens"]
        self.assertEqual((t1["cache_n"], t1["prompt_n"], t1["cache_source"]), (0, p1, "none"))
        self.assertEqual(r1["choices"][0]["finish_reason"], "tool_calls")
        call = r1["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(json.loads(call["function"]["arguments"]), {"path": "."})
        self.assertEqual(r1["choices"][0]["message"]["reasoning_content"], "Look first.")

        msgs += [reply_msg(r1), {"role": "tool", "tool_call_id": call["id"], "content": "calc.py\ntest_calc.py"}]
        r2 = self.turn(msgs)
        t2, p2 = r2["timings"], r2["usage"]["prompt_tokens"]
        gen1 = r1["usage"]["completion_tokens"]
        # canonical reply: the live state (prompt 1 + the whole reply, <|im_end|> included) is a prefix
        self.assertEqual(t2["cache_source"], "live")
        self.assertEqual(t2["cache_n"], p1 + gen1)
        self.assertEqual(t2["prompt_n"], p2 - t2["cache_n"])
        self.assertLess(t2["prompt_n"], 40)

        call2 = r2["choices"][0]["message"]["tool_calls"][0]
        msgs += [reply_msg(r2), {"role": "tool", "tool_call_id": call2["id"], "content": "def add(a, b): ..."}]
        r3 = self.turn(msgs)
        self.assertEqual(r3["timings"]["cache_source"], "live")
        self.assertEqual(r3["choices"][0]["message"]["content"], "The file is fine.")
        self.assertEqual(r3["choices"][0]["finish_reason"], "stop")
        tot = self.srv.cache.totals
        self.assertEqual((tot["requests"], tot["live_hits"], tot["misses"]), (3, 2, 1))

    def test_loose_reply_falls_back_to_snapshot(self):
        self.srv = make_server([CALL_LS_LOOSE, DONE])
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Check calc.py."}]
        r1 = self.turn(msgs)
        call = r1["choices"][0]["message"]["tool_calls"][0]
        msgs += [reply_msg(r1), {"role": "tool", "tool_call_id": call["id"], "content": "calc.py"}]
        r2 = self.turn(msgs)
        t2 = r2["timings"]
        self.assertEqual(t2["cache_source"], "p1")          # the snapshot at the end of prompt 1
        self.assertEqual(t2["cache_n"], r1["usage"]["prompt_tokens"])
        self.assertEqual(t2["prompt_n"], r2["usage"]["prompt_tokens"] - r1["usage"]["prompt_tokens"])

    def test_edited_history_uses_older_snapshot_and_eviction(self):
        self.srv = make_server(snapshots=2)
        base = [{"role": "system", "content": SYSTEM}]
        convo = list(base)
        for i in range(4):
            convo.append({"role": "user", "content": f"Question {i}?"})
            r = self.turn(convo)
            convo.append(reply_msg(r))
        self.assertEqual(list(self.srv.cache.snaps), ["p3", "p4"])
        info = self.srv.engine.call("info")
        self.assertEqual(sorted(info["snapshots"]), ["p3", "p4"])  # evicted ones were dropped in the engine too
        # rewrite the last user turn: the live state and p4 no longer match, p3 (end of prompt 3) does
        edited = convo[:-2] + [{"role": "user", "content": "A different question."}]
        r = self.turn(edited)
        self.assertEqual(r["timings"]["cache_source"], "p3")
        # rewrite the first question: nothing kept matches, full prefill
        r = self.turn(base + [{"role": "user", "content": "Brand new."}])
        self.assertEqual((r["timings"]["cache_source"], r["timings"]["cache_n"]), ("none", 0))

    def test_identical_retry_restores_without_prefill(self):
        self.srv = make_server()
        msgs = [{"role": "user", "content": "Hi"}]
        r1 = self.turn(msgs)
        r = self.turn(msgs)  # same prompt: the snapshot holds the next-token logits, nothing to prefill
        self.assertEqual((r["timings"]["cache_source"], r["timings"]["prompt_n"]), ("p1", 0))
        self.assertEqual(r["timings"]["cache_n"], r1["usage"]["prompt_tokens"])
        self.assertEqual(list(self.srv.cache.snaps), ["p1"])   # no duplicate snapshot

    def test_stop_token_outside_state(self):
        # an engine that does not feed the stop token: n_tokens tells the server, the cache still lines up
        self.srv = make_server([CALL_LS, DONE], MOCK_STOP_IN_STATE=0, cache_generated=True)
        msgs = [{"role": "user", "content": "Check calc.py."}]
        r1 = self.turn(msgs)
        call = r1["choices"][0]["message"]["tool_calls"][0]
        msgs += [reply_msg(r1), {"role": "tool", "tool_call_id": call["id"], "content": "calc.py"}]
        r2 = self.turn(msgs)
        self.assertEqual(r2["timings"]["cache_source"], "live")
        self.assertEqual(r2["timings"]["cache_n"], r1["usage"]["prompt_tokens"] + r1["usage"]["completion_tokens"] - 1)

    def test_context_overflow_and_length(self):
        self.srv = make_server(["x" * 3000 + "</think>never closed"], ctx=600)
        big = [{"role": "user", "content": "word " * 700}]
        with self.assertRaises(HTTPError) as e:
            self.srv.complete(body(big))
        self.assertEqual(e.exception.code, 400)
        self.assertIn("exceeds the available context size", e.exception.message)
        r = self.srv.complete(body([{"role": "user", "content": "Hi"}], tools=None, max_tokens=50))
        self.assertEqual(r["choices"][0]["finish_reason"], "length")
        self.assertEqual(r["usage"]["completion_tokens"], 50)
        self.assertEqual(r["choices"][0]["message"]["content"], "")    # still inside the reasoning

    def test_thinking_off_and_sampling_passthrough(self):
        self.srv = make_server(["Plain.<|im_end|>"])
        r = self.srv.complete(body([{"role": "user", "content": "Hi"}], seed=7,
                                   chat_template_kwargs={"enable_thinking": False}))
        m = r["choices"][0]["message"]
        self.assertEqual(m["content"], "Plain.")
        self.assertNotIn("reasoning_content", m)
        self.assertTrue(self.srv.last["prompt_text"].endswith("<think></think>"))
        self.assertEqual(self.srv.last["gen"]["sampling"],
                         {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "seed": 7})

    def test_kv_flag_passed_to_engine(self):
        self.srv = make_server(kv=8)
        self.assertEqual(self.srv.engine.cmd[-2:], ["--kv", "8"])
        self.assertEqual(self.srv.info["kv_bits"], 8)

    def test_mtp_flags(self):
        # --mtp-weights and --mtp K go to the engine, --mtp K also into every generate; the reply's timings report the drafts
        self.srv = make_server(mtp=2, mtp_weights="/nonexistent/mtp.safetensors")
        self.assertEqual(self.srv.engine.cmd[-2:], ["--mtp-weights", "/nonexistent/mtp.safetensors"])
        self.assertEqual(self.srv.engine.cmd[self.srv.engine.cmd.index("--mtp") + 1], "2")
        r = self.srv.complete(body([{"role": "user", "content": "Hi"}]))
        self.assertEqual(self.srv.last["gen"]["drafts"], {"spec": None, "mtp": 2})
        n = r["timings"]["predicted_n"]
        self.assertEqual((r["timings"]["draft_n"], r["timings"]["draft_n_accepted"]), (2 * n, n // 2))

    def test_engine_crash_restarts(self):
        # info, drop/reset at start = 2 commands; reset+prefill+snapshot+generate = 4 more; the 2nd request dies
        self.srv = make_server(MOCK_DIE_AFTER=7)
        self.srv.complete(body([{"role": "user", "content": "one"}]))
        os.environ["MOCK_DIE_AFTER"] = "0"
        r = self.srv.complete(body([{"role": "user", "content": "two"}]))
        self.assertEqual(self.srv.restarts, 1)
        self.assertEqual(r["timings"]["cache_source"], "none")
        self.assertEqual(self.srv.last["gen"]["state"], self.srv.last["prompt_ids"])


@needs_model
class TestReviewFixes(unittest.TestCase):
    """Exact prompt caching, snapshot sizes and eviction from the engine, request validation, tool_choice none,
    stop strings (stopped early, emitted vs computed tokens)."""

    def tearDown(self):
        self.srv.engine.stop()
        Path(self.srv.script_path).unlink(missing_ok=True)

    def turn(self, msgs, **kw):
        resp = self.srv.complete(body(msgs, **kw))
        self.assertEqual(self.srv.last["gen"]["state"], self.srv.last["prompt_ids"])
        return resp

    def test_exact_cache_never_reuses_generated_tokens(self):
        self.srv = make_server([CALL_LS, CALL_READ, DONE])
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Check calc.py."}]
        r1 = self.turn(msgs)
        call = r1["choices"][0]["message"]["tool_calls"][0]
        msgs += [reply_msg(r1), {"role": "tool", "tool_call_id": call["id"], "content": "calc.py\ntest_calc.py"}]
        r2 = self.turn(msgs)
        # the prompt extends the live state (prompt 1 + the reply), but the reply was decoded, not prefilled:
        # restore the snapshot of prompt 1 and prefill the reply with the tool result
        t2 = r2["timings"]
        self.assertEqual((t2["cache_source"], t2["cache_n"]), ("p1", r1["usage"]["prompt_tokens"]))
        self.assertEqual(t2["prompt_n"], r2["usage"]["prompt_tokens"] - r1["usage"]["prompt_tokens"])
        # every prefill took the split-invariant batched path
        self.assertEqual(set(self.srv.engine.call("info")["prefill_paths"]), {"batched"})
        # a retry of the same prompt still needs no prefill (the snapshot holds the prompt's logits)
        r3 = self.turn(msgs)
        self.assertEqual((r3["timings"]["cache_source"], r3["timings"]["prompt_n"]), ("p2", 0))

    def test_shared_prefix_is_reused_by_rewinding(self):
        # two passes over the same long text that differ only in their last instruction (a reviewer's critic and
        # judge): the second shares all but the end of the first's snapshot
        doc = "Review this change carefully. " + " ".join(f"line {i} of the diff" for i in range(200))
        first = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": doc + "\nPass: critic."}]
        second = [first[0], {"role": "user", "content": doc + "\nPass: judge, decide which findings stand."}]
        for rewind, hit in ((0, False), (4, False), (64, True)):
            with self.subTest(rewind=rewind):
                self.srv = srv = make_server([DONE, DONE], MOCK_REWIND=rewind)
                # every server stops, also when an assertion below fails (tearDown stops the last one again)
                self.addCleanup(lambda srv=srv: (srv.engine.stop(), Path(srv.script_path).unlink(missing_ok=True)))
                r1 = self.turn(first)
                r2 = self.turn(second)
                t2, n1 = r2["timings"], r1["usage"]["prompt_tokens"]
                if hit:  # restored p1, rewound to the shared prefix, prefilled the rest
                    self.assertEqual(t2["cache_source"], "p1")
                    self.assertTrue(n1 - rewind <= t2["cache_n"] < n1, t2)
                    self.assertEqual(t2["prompt_n"], r2["usage"]["prompt_tokens"] - t2["cache_n"])
                    self.assertEqual(self.srv.cache.totals["rewinds"], 1)
                else:  # an engine that cannot rewind (or not that far): the whole prompt again
                    self.assertEqual((t2["cache_source"], t2["cache_n"]), ("none", 0))

    def test_snapshot_sizes_follow_the_engine(self):
        self.srv = make_server()
        convo = [{"role": "system", "content": SYSTEM}]
        for i in range(3):
            convo.append({"role": "user", "content": f"Question {i}?"})
            convo.append(reply_msg(self.turn(convo)))
        sizes = self.srv.engine.call("info")["snapshot_bytes"]
        self.assertEqual({k: v["bytes"] for k, v in self.srv.cache.snaps.items()}, sizes)
        # a different conversation: the live state no longer shares the snapshots' KV (the mock's copy-on-write
        # makes them bigger), and the server's sizes follow
        self.turn([{"role": "user", "content": "Something else."}])
        sizes = self.srv.engine.call("info")["snapshot_bytes"]
        self.assertEqual({k: v["bytes"] for k, v in self.srv.cache.snaps.items()}, sizes)
        self.assertGreater(sizes["p1"], 1000 + 10 * len(self.srv.cache.snaps["p1"]["ids"]))

    def test_engine_eviction_is_followed(self):
        # a budget of about two snapshots (~13 KB each in the mock): the engine evicts the oldest, the server
        # forgets them and goes on
        self.srv = make_server(MOCK_SNAP_BUDGET=30000)
        convo = [{"role": "system", "content": SYSTEM}]
        for i in range(4):
            convo.append({"role": "user", "content": f"Question {i}?"})
            convo.append(reply_msg(self.turn(convo)))
        held = sorted(self.srv.engine.call("info")["snapshot_bytes"])
        self.assertEqual(sorted(self.srv.cache.snaps), held)
        self.assertLess(len(held), 4)
        self.assertGreater(self.srv.cache.totals["evicted"], 0)
        # an edit before the surviving snapshots: nothing usable is left, a full prefill (no restore of a ghost)
        r = self.turn(convo[:2] + [{"role": "user", "content": "Edited."}])
        self.assertEqual(r["timings"]["cache_source"], "none")

    def test_snapshot_out_of_memory_leaves_prompt_uncached(self):
        self.srv = make_server(["Hello.</think>Hi.<|im_end|>"] * 2, MOCK_SNAP_BUDGET=500)
        msgs = [{"role": "user", "content": "Hi"}]
        r1 = self.turn(msgs)
        self.assertEqual(r1["choices"][0]["message"]["content"], "Hi.")
        self.assertEqual(self.srv.cache.snaps, {})
        self.assertEqual(self.srv.cache.totals["snapshot_failed"], 1)
        r2 = self.turn(msgs)                       # nothing cached: prefilled again, still answered
        self.assertEqual((r2["timings"]["cache_source"], r2["choices"][0]["finish_reason"]), ("none", "stop"))

    def test_engine_without_snapshot_bytes(self):
        self.srv = make_server(snapshots=2, MOCK_NO_SNAPSHOT_BYTES=1)
        convo = [{"role": "system", "content": SYSTEM}]
        for i in range(3):
            convo.append({"role": "user", "content": f"Question {i}?"})
            convo.append(reply_msg(self.turn(convo)))
        self.assertEqual(list(self.srv.cache.snaps), ["p2", "p3"])
        self.assertTrue(all(s["bytes"] > 0 for s in self.srv.cache.snaps.values()))

    def test_tool_choice_none_gives_no_tool_calls(self):
        self.srv = make_server([CALL_LS])
        r = self.turn([{"role": "user", "content": "Check calc.py."}], tool_choice="none")
        m = r["choices"][0]["message"]
        self.assertNotIn("tool_calls", m)
        self.assertEqual(r["choices"][0]["finish_reason"], "stop")
        self.assertIn("<function=list_dir>", m["content"])
        self.assertNotIn("<tools>", self.srv.last["prompt_text"])   # the model was not shown the tools either

    def test_invalid_sampling_is_400(self):
        self.srv = make_server(["Fine.</think>Ok.<|im_end|>"] * 8)
        msgs = [{"role": "user", "content": "Hi"}]
        for bad in ({"temperature": "hot"}, {"temperature": -1}, {"top_p": 1.5}, {"top_p": "x"}, {"top_k": 2.5},
                    {"top_k": -2}, {"min_p": -0.1}, {"max_tokens": "10"}, {"max_tokens": 0}, {"max_tokens": -5},
                    {"seed": "abc"}, {"seed": 1.5}, {"temperature": True}, {"stop": 5}, {"stop": ["a", 1]},
                    {"chat_template_kwargs": "x"}):
            with self.assertRaises(HTTPError, msg=bad) as e:
                self.srv.complete(body(msgs, **bad))
            self.assertEqual(e.exception.code, 400, bad)
            self.assertIn(next(iter(bad)), e.exception.message, bad)
        # null means "not set": defaults, a random seed (the same in both servers)
        r = self.srv.complete(body(msgs, seed=None, temperature=None, top_p=None, top_k=None, min_p=None,
                                   max_tokens=None))
        self.assertEqual(r["choices"][0]["finish_reason"], "stop")
        samp = self.srv.last["gen"]["sampling"]
        self.assertIsInstance(samp["seed"], int)
        g = json.loads((MODEL_DIR / "generation_config.json").read_text())
        self.assertEqual((samp["temperature"], samp["top_p"], samp["top_k"], samp["min_p"]),
                         (g.get("temperature", 1.0), g.get("top_p", 1.0), g.get("top_k", 0), 0.0))
        r = self.srv.complete(body(msgs, max_tokens=-1, top_k=-1))   # -1: no limit / off (llama.cpp's meaning)
        self.assertEqual(self.srv.last["gen"]["sampling"]["top_k"], 0)

    def test_logits_dump_is_not_reachable_over_http(self):
        self.srv = make_server()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x")
            for dump in (path, "x", None):
                with self.assertRaises(urllib.error.HTTPError) as e:
                    self.srv.post("/test/engine", {"cmd": "logits", "dump": dump})
                self.assertEqual(e.exception.code, 400)
            self.assertEqual(os.listdir(d), [])

    def test_stop_strings_earliest_match_and_token_accounting(self):
        reply = "x</think>abcdef and more" + " words" * 40 + "<|im_end|>"
        self.srv = make_server([reply] * 3, MOCK_STREAM_CHUNKS=8, MOCK_TOKEN_S=0.002)
        msgs = [{"role": "user", "content": "Go."}]
        r = self.srv.complete(body(msgs, tools=None, stop=["bc", "abc"]))
        self.assertEqual(r["choices"][0]["message"]["content"], "")    # both complete at "c"; "abc" starts first
        self.assertEqual(r["choices"][0]["finish_reason"], "stop")
        r = self.srv.complete(body(msgs, tools=None, stop=["abcdef", "cd"]))
        self.assertEqual(r["choices"][0]["message"]["content"], "ab")  # "cd" completes before "abcdef"
        t, u = r["timings"], r["usage"]
        # the engine was stopped at the stop string (the reply has 40 more words), and the tokens it computed past
        # it (in the same chunk of 8) are not part of the answer
        self.assertEqual(t["cancelled"], "stop_string")
        self.assertLess(t["predicted_n"], len(ChatFormat(MODEL_DIR).encode(reply)) - 20)
        self.assertEqual(u["completion_tokens"] + t.get("discarded_n", 0), t["predicted_n"])
        self.assertGreater(t.get("discarded_n", 0), 0)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@needs_model
class TestPresets(unittest.TestCase):
    """--preset reaches the engine, its settings come back over HTTP, and requests use the preset's drafts unless
    --spec or --mtp say otherwise."""

    def serve(self, **kw):
        srv = self.srv = make_server(**{"spec": None, "MOCK_PRESETS": 1, **kw})
        self.addCleanup(lambda: (srv.engine.stop(), os.unlink(srv.script_path)))
        return srv

    def drafts(self):
        r = self.srv.complete(body([{"role": "user", "content": "hi"}]))
        return {k: v for k, v in self.srv.last["gen"]["drafts"].items() if v is not None}, r["timings"]

    def test_default(self):
        srv = self.serve()
        self.assertFalse({"--preset", "--mtp-weights", "--dflash"} & set(srv.engine.cmd))  # the engine's default
        d, t = self.drafts()
        self.assertEqual((d, t["draft"]), ({"draft": "preset"}, "mtp"))
        self.assertEqual((t["draft_n"], t["draft_n_accepted"]), (2 * t["predicted_n"], t["predicted_n"] // 2))
        p = srv.get("/props")
        self.assertEqual((p["preset"], p["settings"]["draft"], p["draft_default"]), ("balanced", "mtp", "preset"))
        self.assertEqual(p["default_generation_settings"]["n_ctx"], p["settings"]["ctx"])

    def test_named(self):
        for name in ("exact", "fastest", "max-context", "fast-lossy"):
            srv = self.serve(preset=name)
            self.assertEqual(srv.engine.cmd[srv.engine.cmd.index("--preset") + 1], name)
            props, meta = srv.get("/props"), srv.get("/v1/models")["data"][0]["meta"]
            self.assertEqual((props["preset"], meta["preset"]), (name, name))
            # the engine's settings reach apps unchanged: fast-lossy says it is lossy, the others that they are not
            for st in (props["settings"], meta["settings"]):
                self.assertEqual((st["lossy"], st["fast_accept"]), (True, 2) if name == "fast-lossy" else (False, 0))

    def test_fast_accept(self):
        # --fast-accept reaches the engine (CLI, serve and server take it alike); the engine's settings then say lossy
        for preset, m, want in (("balanced", "1.5", (True, 1.5)), ("fast-lossy", "0", (False, 0))):
            srv = self.serve(preset=preset, server_args=("--fast-accept", m))
            self.assertEqual(srv.engine.cmd[srv.engine.cmd.index("--fast-accept") + 1], m)
            st = srv.get("/props")["settings"]
            self.assertEqual((st["lossy"], st["fast_accept"]), want)
        for bad in ("inf", "-1", "nan"):
            p = subprocess.run([*SERVER_CMD, "--model", str(MODEL_DIR), "--fast-accept", bad], capture_output=True, text=True)
            self.assertEqual(p.returncode, 2, bad)
            self.assertIn("argument --fast-accept: invalid value", p.stderr)

    def test_unknown(self):
        p = subprocess.run([*SERVER_CMD, "--model", str(MODEL_DIR), "--preset", "turbo"], capture_output=True, text=True)
        self.assertEqual(p.returncode, 2)
        self.assertIn("fastest, balanced, fast-lossy, max-context, exact, none", p.stderr)

    def test_flags_win(self):
        srv = self.serve(mtp=0)
        d, t = self.drafts()
        self.assertEqual(d, {})
        self.assertNotIn("draft_n", t)
        self.assertEqual(srv.engine.cmd[-4:], ["--dflash", "off", "--mtp-weights", "off"])  # nothing loaded for nothing
        self.assertEqual(srv.get("/props")["draft_default"], {"spec": 0, "mtp": 0})

    def test_mtp_flag(self):
        self.serve(mtp=1)
        self.assertNotIn("--mtp-weights", self.srv.engine.cmd)  # the engine finds the head
        self.assertEqual(self.drafts()[0], {"mtp": 1})

    def test_mtp_flag_without_head(self):
        with self.assertRaisesRegex(RuntimeError, "exited 1"):
            make_server(spec=None, mtp=1, MOCK_PRESETS="nohead")

    def test_none_and_engine_without_presets(self):
        self.serve(preset="none")
        self.assertEqual(self.drafts()[0], {})
        self.serve(MOCK_PRESETS=0)                              # an engine that reports no settings
        self.assertEqual(self.drafts()[0], {})


@needs_model
class TestHTTP(unittest.TestCase):
    """`eryth server` as a process, driven by an external agent loop (run_agent + chat)."""

    @classmethod
    def setUpClass(cls):
        cls.port = free_port()
        cls.script = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump([CALL_LS, CALL_READ, DONE], cls.script)
        cls.script.close()
        cls.stats = tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False).name
        env = {**os.environ, "MOCK_SCRIPT": cls.script.name, "MOCK_LOAD_S": "1.5", "MOCK_DIE_AFTER": "0",
               "MOCK_PRESETS": "1"}
        cls.proc = subprocess.Popen([*SERVER_CMD, "--model", str(MODEL_DIR),
                                     "--engine", MOCK, "--port", str(cls.port), "--ctx", "65536",
                                     "--stats-log", cls.stats], env=env, stderr=subprocess.DEVNULL)
        cls.base = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()
        cls.proc.wait(10)
        os.unlink(cls.script.name)
        os.unlink(cls.stats)

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=5) as r:
            return r.status, json.load(r)

    def test_flow(self):
        codes = []
        for _ in range(100):
            try:
                codes.append(self.get("/health")[0])
                break
            except urllib.error.HTTPError as e:
                codes.append(e.code)
            except OSError:
                pass
            time.sleep(0.1)
        self.assertIn(503, codes)            # loading
        self.assertEqual(codes[-1], 200)
        st, models = self.get("/v1/models")
        self.assertEqual(models["data"][0]["id"], MODEL_DIR.name)  # default id: the model dir name
        self.assertEqual(models["data"][0]["meta"]["preset"], "balanced")
        self.assertEqual(models["data"][0]["meta"]["settings"]["draft"], "mtp")
        props = self.get("/props")[1]
        self.assertEqual((props["preset"], props["settings"]["ctx"]), ("balanced", 65536))

        ts = Path(os.environ.get("AGENT_HARNESS_DIR", ""))  # a directory with an agent.py exposing run_agent
        if not os.environ.get("AGENT_HARNESS_DIR") or not (ts / "agent.py").is_file():
            self.skipTest("set AGENT_HARNESS_DIR to a directory with agent.py")
        sys.path.insert(0, str(ts))
        import agent  # noqa: E402

        class FakeSandbox:
            calls = []

            def call(self, name, args):
                self.calls.append((name, args))
                return {"list_dir": "calc.py\ntest_calc.py", "read_file": "1: def add(a, b): return a + b"}[name]

        sb = FakeSandbox()
        params = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "max_tokens": 16384,
                  "chat_template_kwargs": {"preserve_thinking": True}}
        stats = agent.run_agent(sb, "Check calc.py.", self.base, params, max_steps=10, keep_reasoning=True,
                                tools=TOOLS)
        self.assertEqual(stats["stop_reason"], "done", stats)
        self.assertEqual(sb.calls, [("list_dir", {"path": "."}), ("read_file", {"path": "calc.py"})])
        self.assertEqual((stats["req_n"], stats["timings_missing"], stats["tool_calls"]), (3, 0, 2))
        self.assertGreater(stats["predicted_ms"], 0)
        rows = [json.loads(x) for x in Path(self.stats).read_text().splitlines()]
        # exact caching (default): each turn restores the snapshot of the previous prompt, never generated tokens
        self.assertEqual([r["cache_source"] for r in rows], ["none", "p1", "p2"])
        self.assertEqual(stats["prompt_n"], sum(r["prompt_n"] for r in rows))

        # an oversized prompt surfaces as agent.ContextOverflow, like llama-server's
        with self.assertRaises(agent.ContextOverflow):
            agent.chat(self.base, [{"role": "user", "content": "hello " * 70000}], params, tools=TOOLS)

        # stream=true over the real process (details in test_stream.py): role chunk, deltas, finish, [DONE]
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(
            {"messages": [{"role": "user", "content": "hi"}], "stream": True}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            events = [x for x in r.read().decode().split("\n\n") if x]
        self.assertEqual(events[-1], "data: [DONE]")
        chunks = [json.loads(e[6:]) for e in events[:-1]]
        self.assertGreater(len(chunks), 4)
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
        self.assertIn("timings", chunks[-1])


if __name__ == "__main__":
    unittest.main()
