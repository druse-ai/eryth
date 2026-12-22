"""Token streaming (stream=true) against mock_engine.py: the server in-process behind a real HTTP socket, so the
SSE bytes, disconnects and the engine state afterwards can all be checked. Every streamed answer is compared with
the non-streaming answer to the same request (same scripted completion)."""
import http.client
import json
import os
import socket
import time
import unittest

from util import MODEL_DIR, needs_model

from cases import TOOLS
from backend import BIN, ChatFormat, IncrementalDecoder, StreamParser, parse_output, serve_http
from test_server import CALL_LS, body, make_server

THINK = "Let me think about this.\nIt is 4.</think>\n\nThe answer is **4**.<|im_end|>"
UTF8 = "Grüße 🦜🎉 日本語 ꙮ</think>Parrot 🦜, party 🎉, 𝔘𝔫𝔦 and 日本語.<|im_end|>"
STOPPY = "Count.</think>one two three STOP four five six<|im_end|>"
LONG = "Long.</think>" + "word " * 300 + "<|im_end|>"


@needs_model
class TestStream(unittest.TestCase):
    def start(self, script, **env):
        self.srv = make_server(script, **env)
        self.port, self.shutdown = serve_http(self.srv)

    def tearDown(self):
        self.shutdown()
        self.srv.engine.stop()
        os.unlink(self.srv.script_path)

    def post(self, b):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        c.request("POST", "/v1/chat/completions", json.dumps(b), {"Content-Type": "application/json"})
        return c, c.getresponse()

    def plain(self, b):
        c, r = self.post({**b, "stream": False})
        out = json.load(r)
        c.close()
        return out

    def stream(self, b):
        """-> (chunk objects, raw lines); checks the SSE framing."""
        c, r = self.post({**b, "stream": True})
        self.assertEqual(r.status, 200)
        self.assertEqual(r.getheader("Content-Type"), "text/event-stream")
        lines = [x.decode() for x in r.read().split(b"\n\n") if x]
        c.close()
        self.assertTrue(all(x.startswith("data: ") for x in lines), lines)
        self.assertEqual(lines[-1], "data: [DONE]")
        return [json.loads(x[6:]) for x in lines[:-1]], lines

    def merged(self, chunks):
        """Chunks -> (message like the non-streaming one, finish_reason, last chunk)."""
        self.assertEqual(chunks[0]["choices"][0]["delta"], {"role": "assistant", "content": ""})
        ids = {c["id"] for c in chunks}
        self.assertEqual(len(ids), 1)
        self.assertTrue(all(c["object"] == "chat.completion.chunk" for c in chunks))
        msg = {"role": "assistant", "content": ""}
        finish = None
        for c in chunks[1:]:
            if not c["choices"]:
                continue
            ch = c["choices"][0]
            self.assertIsNone(finish, "a chunk after the finish chunk")
            d = ch["delta"]
            for k in ("content", "reasoning_content"):
                if k in d:
                    self.assertTrue(d[k], f"empty {k} delta")
                    msg[k] = msg.get(k, "") + d[k]
            for tc in d.get("tool_calls", []):
                msg.setdefault("tool_calls", [])
                self.assertEqual(tc["index"], len(msg["tool_calls"]))
                msg["tool_calls"].append({k: v for k, v in tc.items() if k != "index"})
            finish = ch["finish_reason"]
        self.assertIsNotNone(finish)
        return msg, finish, chunks[-1]

    def same(self, smsg, pmsg):
        """Streamed message == non-streamed message (tool-call ids are random per request)."""
        strip = lambda m: {**m, "tool_calls": [{**c, "id": None} for c in m["tool_calls"]]} if "tool_calls" in m else m
        pm = dict(pmsg)
        if "reasoning_content" in pm and not pm["reasoning_content"]:
            pm.pop("reasoning_content")              # an empty reasoning sends no delta
        self.assertEqual(strip(smsg), strip(pm))

    def check_state(self):
        """The engine holds exactly what the server's cache thinks, and a follow-up request starts from it."""
        info = self.srv.engine.call("info")
        self.assertEqual(info["n_tokens"], len(self.srv.cache.live))

    def test_qwen_json(self):
        choices = ["Free text, not JSON!", "</think>", "n"]
        self.start([choices, choices, ["n"], ['{"', "ok", '"', "t", "}"], THINK], MOCK_JSON_BIN=BIN)
        schema = {"type": "object", "properties": {"verdict": {"enum": ["yes", "no"]}, "code": {"const": "fixed"}},
                  "additionalProperties": False}
        fmt = {"type": "json_schema", "json_schema": {"schema": schema, "strict": True}}
        b = body([{"role": "user", "content": "Repeat the schema verbatim."}], response_format=fmt, top_k=1)
        first = self.srv.complete(b)["choices"][0]
        self.assertEqual(first["finish_reason"], "stop")
        msg = first["message"]
        self.assertEqual(msg["reasoning_content"], "Free text, not JSON!")
        self.assertEqual(json.loads(msg["content"]), {"verdict": "no", "code": "fixed"})
        compact = json.dumps(schema, separators=(",", ":"))
        self.assertEqual(self.srv.last["prompt_text"].count(compact), 1)
        chunks, _ = self.stream({**b, "temperature": 0})
        streamed, finish, last = self.merged(chunks)
        self.same(streamed, msg)
        self.assertEqual(finish, "stop")
        self.assertGreater(last["timings"]["cache_n"], 0)
        b["messages"].insert(0, {"role": "system", "content": "Use " + json.dumps(schema, indent=2)})
        b["reasoning_effort"] = "none"
        answer = self.srv.complete(b)["choices"][0]["message"]
        self.assertFalse(answer.get("reasoning_content"))
        self.assertEqual(answer["content"], msg["content"])
        self.assertEqual(self.srv.last["prompt_text"].count("verdict"), 1)
        del b["response_format"]
        b["chat_template_kwargs"] = {"response_format": {"type": "json_object"}}
        self.assertEqual(self.plain(b)["choices"][0]["message"]["content"], '{"ok":true}')
        plain = self.plain(body(b["messages"], response_format={"type": "text"}))
        self.assertIn("**4**", plain["choices"][0]["message"]["content"])

    def test_qwen_json_rejected_before_stream(self):
        self.start([], MOCK_JSON_BIN=BIN)
        for fmt, stop in [("json_object", None), ({"type": "json_schema"}, None),
                          ({"type": "json_object"}, "}"), ({"type": "json_schema", "json_schema": {
                              "schema": {"type": "object", "required": 1}}}, None)]:
            c, r = self.post(body([{"role": "user", "content": "Hi"}], response_format=fmt, stop=stop, stream=True))
            self.assertEqual(r.status, 400)
            self.assertIn("stop" if stop else "response_format", json.load(r)["error"]["message"])
            c.close()

    def test_qwen_json_requires_engine_support(self):
        self.start([], MOCK_JSON_BIN="")
        c, r = self.post(body([{"role": "user", "content": "Hi"}], response_format={"type": "json_object"}))
        self.assertEqual(r.status, 400)
        self.assertIn("engine", json.load(r)["error"]["message"])
        c.close()

    def test_reasoning_and_content(self):
        self.start([THINK, THINK])
        b = body([{"role": "user", "content": "2+2?"}], tools=None)
        p = self.plain(b)
        chunks, _ = self.stream(b)
        msg, finish, last = self.merged(chunks)
        self.same(msg, p["choices"][0]["message"])
        self.assertEqual(finish, "stop")
        n_r = sum("reasoning_content" in c["choices"][0]["delta"] for c in chunks if c["choices"])
        n_c = sum("content" in c["choices"][0]["delta"] for c in chunks[1:] if c["choices"])
        self.assertGreater(n_r, 3)                      # really streamed, token by token
        self.assertGreater(n_c, 1)
        # no reasoning after content started
        kinds = [k for c in chunks[1:] if c["choices"] for k in c["choices"][0]["delta"]]
        self.assertEqual(kinds, sorted(kinds, key=lambda k: k != "reasoning_content"))
        # timings on the last chunk, no usage without include_usage
        self.assertIn("timings", last)
        self.assertNotIn("usage", last)
        t = last["timings"]
        self.assertEqual(t["predicted_n"], p["timings"]["predicted_n"])
        self.assertIsNotNone(t["ttft_ms"])
        self.check_state()

    def test_include_usage(self):
        self.start([THINK])
        chunks, _ = self.stream(body([{"role": "user", "content": "2+2?"}], tools=None,
                                     stream_options={"include_usage": True}))
        last = chunks[-1]
        self.assertEqual(last["choices"], [])
        self.assertEqual(set(last["usage"]), {"prompt_tokens", "completion_tokens", "total_tokens",
                                              "prompt_tokens_details"})
        self.assertIn("timings", last)
        self.assertNotIn("timings", chunks[-2])
        self.assertEqual(chunks[-2]["choices"][0]["finish_reason"], "stop")

    def test_content_thinking_off_multi_token_chunks(self):
        reply = "Plain answer, no thinking: " + " ".join(f"w{i}" for i in range(40)) + ".<|im_end|>"
        self.start([reply, reply], MOCK_STREAM_CHUNKS="1,3,2,5")
        b = body([{"role": "user", "content": "Hi"}], tools=None, chat_template_kwargs={"enable_thinking": False})
        p = self.plain(b)
        msg, finish, _ = self.merged(self.stream(b)[0])
        self.same(msg, p["choices"][0]["message"])
        self.assertNotIn("reasoning_content", msg)

    def test_tool_call(self):
        reply = "Look first.</think>I will list it.\n<tool_call>\n<function=list_dir>\n<parameter=path>\n.\n" \
                "</parameter>\n</function>\n</tool_call><|im_end|>"
        self.start([reply, reply])
        b = body([{"role": "user", "content": "Check calc.py."}])
        p = self.plain(b)
        chunks, lines = self.stream(b)
        msg, finish, _ = self.merged(chunks)
        self.same(msg, p["choices"][0]["message"])
        self.assertEqual(finish, "tool_calls")
        self.assertEqual(msg["content"], "I will list it.")
        self.assertEqual(json.loads(msg["tool_calls"][0]["function"]["arguments"]), {"path": "."})
        self.assertTrue(msg["tool_calls"][0]["id"].startswith("call_"))
        raw = "".join(lines)
        for tag in ("tool_call>", "<function", "<parameter"):    # no markup leaked anywhere
            self.assertNotIn(tag, raw)
        # one delta carries the whole call
        n = sum("tool_calls" in c["choices"][0]["delta"] for c in chunks if c["choices"])
        self.assertEqual(n, 1)

    def test_two_tool_calls_each_sent_when_closed(self):
        self.start([CALL_LS.replace("</tool_call>", "</tool_call><tool_call>\n<function=read_file>\n"
                                    "<parameter=path>\ncalc.py\n</parameter>\n</function>\n</tool_call>", 1)])
        msg, finish, _ = self.merged(self.stream(body([{"role": "user", "content": "Check calc.py."}]))[0])
        self.assertEqual([c["function"]["name"] for c in msg["tool_calls"]], ["list_dir", "read_file"])
        self.assertEqual(finish, "tool_calls")

    def test_stop_sequence(self):
        self.start([STOPPY, STOPPY], MOCK_TOKEN_S=0.005)
        b = body([{"role": "user", "content": "Count."}], tools=None, stop=["STOP", "never"])
        p = self.plain(b)
        chunks, lines = self.stream(b)
        msg, finish, last = self.merged(chunks)
        self.same(msg, p["choices"][0]["message"])
        self.assertEqual(msg["content"], "one two three")
        self.assertEqual(finish, "stop")
        raw = "".join(lines)
        for word in ("STOP", "ST", "four"):                       # nothing past the stop, not even part of it
            self.assertNotIn(f'"{word}', raw.replace('"STOP"', ""))
        self.assertNotIn("four", raw)
        # generation was stopped early at the stop string, streamed or not (the script goes on for 6 more words)
        n_all = len(ChatFormat(MODEL_DIR).encode(STOPPY))
        self.assertLess(last["timings"]["predicted_n"], n_all - 2)   # how much less depends on when cancel lands
        self.assertLess(p["timings"]["predicted_n"], n_all - 2)
        self.assertEqual(last["timings"]["cancelled"], "stop_string")
        self.assertEqual(p["timings"]["cancelled"], "stop_string")
        self.check_state()

    def test_stop_string_split_across_tokens(self):
        reply = "x</think>alpha beta<|endmarker|>gamma<|im_end|>"
        self.start([reply, reply])
        b = body([{"role": "user", "content": "Go."}], tools=None, stop="<|endmarker|>")
        p = self.plain(b)
        msg, finish, _ = self.merged(self.stream(b)[0])
        self.same(msg, p["choices"][0]["message"])
        self.assertEqual(msg["content"], "alpha beta")

    def test_utf8_split_across_tokens(self):
        self.start([UTF8, UTF8])
        b = body([{"role": "user", "content": "Emoji?"}], tools=None)
        p = self.plain(b)
        chunks, _ = self.stream(b)
        for c in chunks:
            for v in (c["choices"][0]["delta"].values() if c["choices"] else []):
                if isinstance(v, str):
                    self.assertNotIn("�", v)
        msg, _, _ = self.merged(chunks)
        self.same(msg, p["choices"][0]["message"])
        self.assertIn("🦜", msg["content"])
        self.assertTrue(msg["reasoning_content"].startswith("Grüße 🦜🎉"))

    def test_disconnect_stops_generation(self):
        self.start([LONG, THINK], MOCK_TOKEN_S=0.01, MOCK_DEBUG=1)
        b = {**body([{"role": "user", "content": "Talk."}], tools=None), "stream": True}
        data = json.dumps(b).encode()
        s = socket.create_connection(("127.0.0.1", self.port))
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                  b"Content-Length: %d\r\n\r\n%s" % (len(data), data))
        got = b""
        while got.count(b"data: ") < 6:
            got += s.recv(65536)
        s.close()                                   # gone after a few deltas
        # the worker notices, cancels, and is free for the next request well before 300 tokens * 10 ms
        t0 = time.time()
        r = self.plain(body([{"role": "user", "content": "2+2?"}], tools=None))
        self.assertLess(time.time() - t0, 2.0)
        self.assertEqual(r["choices"][0]["message"]["content"], "The answer is **4**.")
        # the cancelled generation kept the engine and the cache in step: the next request started from a state
        # holding exactly its prompt (MOCK_DEBUG reports the engine state when generation started)
        self.assertEqual(self.srv.last["gen"]["state"], self.srv.last["prompt_ids"])
        self.check_state()

    def test_disconnect_then_continue_conversation(self):
        # cancelled reply re-sent as history: the engine's live state (prompt + partial reply) is still usable
        self.start([LONG, THINK], MOCK_TOKEN_S=0.01, MOCK_DEBUG=1)
        msgs = [{"role": "user", "content": "Talk."}]
        c, r = self.post({**body(msgs, tools=None), "stream": True})
        for _ in range(8):
            r.fp.readline()
        c.sock.shutdown(socket.SHUT_RDWR)
        c.close()
        time.sleep(0.3)
        self.check_state()
        self.assertLess(len(self.srv.cache.live) - len(self.srv.cache.snaps["p1"]["ids"]), 200)
        r2 = self.plain(body(msgs + [{"role": "assistant", "content": "word word"},
                                     {"role": "user", "content": "2+2?"}], tools=None))
        self.assertEqual(r2["choices"][0]["finish_reason"], "stop")
        self.assertEqual(self.srv.last["gen"]["state"], self.srv.last["prompt_ids"])

    def test_error_before_stream_is_plain_json(self):
        self.start([], ctx=600)
        c, r = self.post({**body([{"role": "user", "content": "word " * 700}]), "stream": True})
        self.assertEqual(r.status, 400)
        self.assertIn("exceeds the available context size", json.load(r)["error"]["message"])
        c.close()

    def test_length_finish(self):
        self.start([LONG])
        msg, finish, last = self.merged(self.stream(body([{"role": "user", "content": "Talk."}], tools=None,
                                                         max_tokens=20))[0])
        self.assertEqual(finish, "length")
        self.assertEqual(last["timings"]["predicted_n"], 20)

    def test_engine_without_streaming(self):
        # a protocol v0 engine sends no token events: the answer goes out whole at the end, and the stream metrics
        # that would only measure the server's own parsing are null
        self.start([THINK, THINK], MOCK_NO_STREAM=1)
        b = body([{"role": "user", "content": "2+2?"}], tools=None)
        p = self.plain(b)
        msg, finish, last = self.merged(self.stream(b)[0])
        self.same(msg, p["choices"][0]["message"])
        t = last["timings"]
        self.assertEqual((t["engine_streamed"], t["ttft_ms"], t["stream_per_second"]), (False, None, None))
        self.assertGreater(t["predicted_n"], 5)

    def test_engine_streamed_flag(self):
        self.start([THINK])
        _, _, last = self.merged(self.stream(body([{"role": "user", "content": "2+2?"}], tools=None))[0])
        self.assertIs(last["timings"]["engine_streamed"], True)
        self.assertIsNotNone(last["timings"]["stream_per_second"])

    def test_error_before_first_token_is_plain_json(self):
        # the engine dies at generate, again after the restart: nothing was streamed, so no 200 went out
        self.start([], MOCK_DIE_AFTER=5)              # info, reset; reset, prefill, snapshot; generate dies
        c, r = self.post({**body([{"role": "user", "content": "Hi"}], tools=None), "stream": True})
        self.assertEqual(r.status, 500)
        self.assertEqual(r.getheader("Content-Type"), "application/json")
        self.assertIn("error", json.load(r))
        c.close()

    def test_invalid_request_is_400_before_streaming(self):
        self.start([])
        c, r = self.post({**body([{"role": "user", "content": "Hi"}]), "temperature": "warm", "stream": True})
        self.assertEqual(r.status, 400)
        self.assertIn("temperature", json.load(r)["error"]["message"])
        c.close()

    def test_queue_full_is_503(self):
        self.start([], max_queue=0)
        c, r = self.post(body([{"role": "user", "content": "Hi"}]))
        self.assertEqual(r.status, 503)
        self.assertIn("busy", json.load(r)["error"]["message"])
        c.close()

    def test_body_too_large(self):
        self.start([])
        s = socket.create_connection(("127.0.0.1", self.port))
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                  b"Content-Length: %d\r\n\r\n{" % (1 << 30))
        head = s.recv(4096)
        s.close()
        self.assertTrue(head.startswith(b"HTTP/1.1 413"), head[:40])

    def test_stop_strings_same_streamed_or_not(self):
        reply = "x</think>abcdef" + " more" * 40 + "<|im_end|>"
        self.start([reply] * 6, MOCK_TOKEN_S=0.002, MOCK_STREAM_CHUNKS="1,3,2")
        for stop in (["bc", "abc"], ["abcdef", "cd"], "f m"):
            b = body([{"role": "user", "content": "Go."}], tools=None, stop=stop)
            p = self.plain(b)
            msg, finish, last = self.merged(self.stream(b)[0])
            self.same(msg, p["choices"][0]["message"])
            self.assertEqual(finish, "stop")
            self.assertEqual(last["timings"]["cancelled"], "stop_string")


@needs_model
class TestStreamPieces(unittest.TestCase):
    """The detokenizer and the parser without the server."""

    @classmethod
    def setUpClass(cls):
        cls.fmt = ChatFormat(MODEL_DIR)

    def test_incremental_decode_never_splits_a_character(self):
        text = "Grüße 🦜🎉 日本語 ꙮ 𝔘𝔫𝔦 done"
        ids = self.fmt.encode(text)
        d = IncrementalDecoder(self.fmt)
        pieces = [d.add([i]) for i in ids] + [d.flush()]
        self.assertEqual("".join(pieces), text)
        self.assertFalse(any("�" in p for p in pieces))
        self.assertIn("", pieces)                    # some tokens were held back (a character split over tokens)

    def test_parser_matches_parse_output_for_any_split(self):
        import random
        from test_parse import TWO_CALLS
        texts = [TWO_CALLS, THINK.replace("<|im_end|>", ""), "Still thinking about <tool_call> things",
                 " <think>x</think> hi <tool_call>\n<function=list_dir>\n<parameter=path>\n.\n</parameter>\n"
                 "</function>\n</tool_call>", "a</think>b <tool_call>\nbroken</tool_call>",
                 "a</think>b <tool_call>\n<function=read_file>\n<parameter=path>\nx", "x</thinkk> y </think>  c  "]
        for t in texts:
            for finished in (True, False):
                for thinking in (True, False):
                    for seed in range(20):
                        rng = random.Random(seed)
                        p, ds, i = StreamParser(thinking, TOOLS), [], 0
                        while i < len(t):
                            n = rng.randint(1, 6)
                            ds += p.feed(t[i:i + n])
                            i += n
                        ds += p.finish(finished)
                        r = "".join(d.get("reasoning_content", "") for d in ds)
                        c = "".join(d.get("content", "") for d in ds)
                        calls = [x["function"] for d in ds for x in d.get("tool_calls", [])]
                        R, C, CALLS = parse_output(t, thinking, TOOLS, finished=finished)
                        self.assertEqual((r, c, calls), (R or "", C, [x["function"] for x in CALLS]),
                                         (t, finished, thinking, seed))

    def test_parser_stop_strings(self):
        p = StreamParser(False, stop=["END", "xyz"])
        out = [d for piece in ["hello E", "N", "D world"] for d in p.feed(piece)] + p.finish(True)
        self.assertEqual("".join(d.get("content", "") for d in out), "hello")
        self.assertTrue(p.stopped)
        p = StreamParser(False, stop=["END"])           # a partial stop that never completes is sent at the end
        out = [d for piece in ["hello E", "N"] for d in p.feed(piece)] + p.finish(False)
        self.assertEqual("".join(d.get("content", "") for d in out), "hello EN")


if __name__ == "__main__":
    unittest.main()
