"""Muse Glimmer through the server: the template against transformers (ref_glimmer.json, made by make_ref.py), its
output format parsed into OpenAI fields, streamed or not, and a tool-call round trip against mock_engine.py."""
import datetime
import hashlib
import json
import os
import random
import subprocess
import unittest
from pathlib import Path

from util import GLIMMER_MODEL_DIR, needs_glimmer

import test_stream
from backend import BIN, ChatFormat, StreamParser, TemplateError, normalize_messages, parse_output, serve_http, \
    template_kwargs
from cases import TOOLS, call
from cases_glimmer import CASES
from test_server import body, make_server, reply_msg

REF = json.loads((Path(__file__).parent / "ref_glimmer.json").read_text())
G = "glimmer"


def atem(name, **params):
    s = f'<atem:function_calls>\n<atem:invoke name="{name}">\n'
    for k, v in params.items():
        s += f'<atem:parameter name="{k}">{v}</atem:parameter>\n'
    return s + "</atem:invoke>\n</atem:function_calls>"


def msg(to, text, end="<|eom|>"):
    return f" to={to}<|message|>{text}{end}"


# replies as the model writes them after the generation prompt `<|start|>assistant`
CALLS = (msg("self", "List, then read.") + "<|start|>assistant" + msg("commentary", "Checking.") +
         "<|start|>assistant" + msg("list_dir", atem("list_dir", path=".", recursive="true", limit="50")) +
         "<|start|>assistant" + msg("read_file", atem("read_file", path="calc.py", start_line="1"), "<|eot|>"))
DONE = msg("self", "It subtracts.") + "<|start|>assistant" + msg("user", "add() used `-`; use `+`.", "<|eot|>")


@needs_glimmer
class TestGlimmerTemplate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fmt = ChatFormat(GLIMMER_MODEL_DIR)

    def test_same_template(self):
        sha = hashlib.sha256((GLIMMER_MODEL_DIR / "chat_template.jinja").read_bytes()).hexdigest()
        self.assertEqual(sha, REF["template_sha256"])

    def test_cases_match_transformers(self):
        self.assertEqual(len(CASES), len(REF["cases"]))
        for c in CASES:
            with self.subTest(case=c["name"]):
                ref = REF["cases"][c["name"]]
                text = self.fmt.render(normalize_messages(c["messages"], G), tools=c["tools"], **c["kwargs"])
                self.assertEqual(text, ref["text"])
                self.assertEqual(self.fmt.encode(text), ref["ids"])

    def test_format_and_stop_ids(self):
        self.assertEqual(self.fmt.dialect, "glimmer")
        self.assertEqual(self.fmt.stop_ids, [200001, 200008])           # generation_config.json's eos_token_id
        self.assertEqual(self.fmt.encode("<|start|><|message|><|eom|><|eot|>"), [200022, 200023, 200007, 200008])
        # special tokens reach the parser
        self.assertEqual(self.fmt.decode([200022, 200023, 200007]), "<|start|><|message|><|eom|>")

    def test_engine_masks_schema_echo_and_refuses_early_stop_ids(self):
        schema = {"type": "object", "properties": {
            "verdict": {"enum": ["pass", "concerns", "block"]},
            "findings": {"type": "array", "items": {"type": "object"}}},
            "required": ["verdict", "findings"], "additionalProperties": False}
        config = json.loads((GLIMMER_MODEL_DIR / "config.json").read_text())
        request = {"response_format": {"type": "json_schema", "json_schema": {"schema": schema, "strict": True}},
                   "stop_ids": self.fmt.stop_ids, "vocab": config["text_config"]["vocab_size"],
                   "proposal": self.fmt.encode("type")[0], "top_k": 1, "temperature": 1,
                   "choices": [i for piece in ("=user", "p", "]") for i in self.fmt.encode(piece)]}

        def sampler(**overrides):
            return subprocess.run([BIN, "selftest-glimmer-json", GLIMMER_MODEL_DIR],
                                  input=json.dumps({**request, **overrides}), text=True, capture_output=True)

        result = sampler()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.fmt.decode(json.loads(result.stdout)["ids"]),
                         msg("user", '{"verdict":"pass","findings":[]}', "<|eot|>"))
        self.assertEqual(sampler(stop_ids=self.fmt.stop_ids + self.fmt.encode("<|message|>")).returncode, 1)
        self.assertEqual(sampler(response_format={"type": "json_schema", "json_schema": False}).returncode, 1)

    def test_current_date_defaults_to_today(self):
        text = self.fmt.render([{"role": "user", "content": "Hi"}])
        self.assertIn(f"Current date: {datetime.date.today():%Y-%m-%d}.", text)
        self.assertTrue(text.startswith("<|begin_of_text|><|start|>system<|message|>"))
        self.assertTrue(text.endswith("<|start|>user<|message|>Hi<|eot|><|start|>assistant"))

    def test_template_errors_are_400s(self):
        with self.assertRaisesRegex(TemplateError, "Unsupported reasoning_effort: off"):
            self.fmt.render([{"role": "user", "content": "x"}], reasoning_effort="off")
        with self.assertRaisesRegex(TemplateError, "no name and no matching tool_call_id"):
            self.fmt.render([{"role": "user", "content": "x"}, {"role": "tool", "content": "out"}])
        # arguments must be a mapping: a JSON string is decoded first, anything else is refused
        m = [{"role": "assistant", "content": None, "tool_calls": [call("c1", "rollback")]}]
        self.assertIn("<atem:invoke", self.fmt.render(normalize_messages(m, G)))
        bad = [{"role": "assistant", "content": None, "tool_calls": [
            {"id": "1", "type": "function", "function": {"name": "f", "arguments": "[1]"}}]}]
        with self.assertRaises(TemplateError):
            normalize_messages(bad, G)

    def test_kwargs(self):
        self.assertEqual(template_kwargs({"reasoning_effort": "medium"}, G), {"reasoning_effort": "medium"})
        self.assertEqual(template_kwargs({"reasoning_effort": "minimal"}, G), {"reasoning_effort": "low"})
        self.assertEqual(template_kwargs({"reasoning_effort": "none"}, G), {"reasoning_effort": "low"})
        self.assertEqual(template_kwargs({"reasoning_effort": "low", "chat_template_kwargs": {
            "reasoning_effort": "xhigh"}}, G), {"reasoning_effort": "xhigh"})


class TestGlimmerParse(unittest.TestCase):
    def parse(self, text, tools=TOOLS, finished=True):
        return parse_output(text, thinking=False, tools=tools, finished=finished, dialect=G)

    def test_calls_typed_by_schema(self):
        r, c, calls = self.parse(CALLS[:-len("<|eot|>")])
        self.assertEqual((r, c), ("List, then read.", "Checking."))
        self.assertEqual([x["function"]["name"] for x in calls], ["list_dir", "read_file"])
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"path": ".", "recursive": True, "limit": 50})
        self.assertEqual(json.loads(calls[1]["function"]["arguments"]), {"path": "calc.py", "start_line": 1})

    def test_without_tools_calls_are_content(self):
        text = msg("rollback", atem("rollback"), "")
        self.assertEqual(self.parse(text, tools=None), ("", atem("rollback"), []))

    def test_cut_off(self):
        text = msg("self", "Plan.") + "<|start|>assistant" + msg("read_file", atem("read_file", path="a")[:40], "")
        self.assertEqual(self.parse(text, finished=False), ("Plan.", atem("read_file", path="a")[:40], []))

    def test_stream_matches_parse_for_any_split(self):
        rng = random.Random(7)
        for text, finished in ((CALLS[:-7], True), (DONE[:-7], True), (CALLS[:-60], False)):
            want = self.parse(text, finished=finished)
            for _ in range(20):
                p = StreamParser(False, TOOLS, None, dialect=G)
                cuts = sorted(rng.sample(range(1, len(text)), 8))
                deltas = []
                for a, b in zip([0] + cuts, cuts + [len(text)]):
                    deltas += p.feed(text[a:b])
                deltas += p.finish(finished)
                r = "".join(d.get("reasoning_content", "") for d in deltas)
                c = "".join(d.get("content", "") for d in deltas)
                calls = [tc for d in deltas for tc in d.get("tool_calls", [])]
                self.assertEqual((r, c), want[:2])
                self.assertEqual([x["function"] for x in calls], [x["function"] for x in want[2]])


@needs_glimmer
class TestGlimmerServer(unittest.TestCase):
    """The OpenAI API in front of a (mock) Glimmer engine: replies are token ids of Glimmer's tokenizer."""
    stream = test_stream.TestStream.stream
    post = test_stream.TestStream.post
    plain = test_stream.TestStream.plain
    merged = test_stream.TestStream.merged
    same = test_stream.TestStream.same

    def start(self, script, **kw):
        self.srv = make_server(script, model=GLIMMER_MODEL_DIR, **kw)
        self.port, self.shutdown = serve_http(self.srv)

    def tearDown(self):
        self.shutdown()
        self.srv.engine.stop()
        os.unlink(self.srv.script_path)

    def test_constrained_sampling(self):
        # The scripted choices omit every fixed id, including punctuation and literal suffixes.
        script = ["=self", "Not JSON!", "<|eom|>", "=user", "n"]
        self.start([script, script, ["=user", '{"', "ok", '"', "t", "}"], DONE], MOCK_JSON_BIN=BIN, MOCK_STREAM_CHUNKS="1,3,2")
        fmt = {"type": "json_schema", "json_schema": {"name": "review", "strict": True, "schema": {
            "type": "object", "properties": {"verdict": {"enum": ["yes", "no"]}, "code": {"const": "fixed"}},
            "required": ["verdict", "code"], "additionalProperties": False}}}
        b = body([{"role": "user", "content": "Review it."}], tools=[], response_format=fmt, top_k=1)
        p = self.srv.complete(b)["choices"][0]
        self.assertIn("verdict", self.srv.last["prompt_text"])
        self.assertGreater(self.srv.last["gen"]["longest_run"], 1)
        self.assertEqual(p["finish_reason"], "stop")
        self.assertEqual(p["message"]["reasoning_content"], "Not JSON!")
        self.assertEqual(json.loads(p["message"]["content"]), {"verdict": "no", "code": "fixed"})
        system = "Use this schema " + json.dumps(fmt["json_schema"]["schema"], separators=(",", ":"))
        b["messages"].insert(0, {"role": "system", "content": system})
        chunks, _ = self.stream({**b, "temperature": 0})
        self.assertEqual(self.srv.last["prompt_text"].count("verdict"), 2)
        msg, finish, _ = self.merged(chunks)
        self.same(msg, p["message"])
        self.assertEqual(finish, "stop")
        del b["response_format"]
        b["chat_template_kwargs"] = {"response_format": {"type": "json_object"}}
        self.assertEqual(self.plain(b)["choices"][0]["message"]["content"], '{"ok":true}')
        del b["chat_template_kwargs"]
        self.assertEqual(self.plain(b)["choices"][0]["message"]["content"], "add() used `-`; use `+`.")

    def test_invalid_json_format(self):
        self.start([], MOCK_JSON_BIN=BIN)
        fmt = {"type": "json_schema", "json_schema": {"schema": {"type": "object", "required": 1}}}
        for f in (fmt, "json_object", {"type": "json_schema"}, {"type": "json_object", "schema": {}}):
            c, r = self.post(body([{"role": "user", "content": "Hi"}], response_format=f, stream=True))
            self.assertEqual(r.status, 400)
            self.assertIn("response_format", json.load(r)["error"]["message"])
            c.close()

    def test_tool_call_round_trip(self):
        self.start([CALLS, DONE], cache_generated=True)
        msgs = [{"role": "system", "content": "You fix code."}, {"role": "user", "content": "Fix calc.py."}]
        r1 = self.srv.complete(body(msgs, chat_template_kwargs={"current_date": "2026-03-02"}))
        m1 = r1["choices"][0]["message"]
        self.assertEqual(r1["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual((m1["reasoning_content"], m1["content"]), ("List, then read.", "Checking."))
        calls = m1["tool_calls"]
        self.assertEqual([json.loads(c["function"]["arguments"]) for c in calls],
                         [{"path": ".", "recursive": True, "limit": 50}, {"path": "calc.py", "start_line": 1}])
        # the prompt is the template's, ending in the generation prompt; the engine held exactly it
        last = self.srv.last
        prompt = last["prompt_text"]
        self.assertEqual(ChatFormat(GLIMMER_MODEL_DIR).encode(prompt), last["prompt_ids"])
        self.assertEqual(last["gen"]["state"], last["prompt_ids"])
        self.assertTrue(prompt.endswith("<|start|>user<|message|>Fix calc.py.<|eot|><|start|>assistant"))

        # results answered out of order, by tool_call_id
        msgs += [reply_msg(r1), {"role": "tool", "tool_call_id": calls[1]["id"], "content": "def add(a, b): a - b"},
                 {"role": "tool", "tool_call_id": calls[0]["id"], "content": "calc.py"}]
        r2 = self.srv.complete(body(msgs, chat_template_kwargs={"current_date": "2026-03-02"}))
        self.assertEqual(r2["choices"][0]["finish_reason"], "stop")
        self.assertEqual(r2["choices"][0]["message"]["content"], "add() used `-`; use `+`.")
        prompt = self.srv.last["prompt_text"]
        self.assertIn('<|start|>tool read_file<|message|><tool_output name="read_file">\ndef add(a, b): a - b\n'
                      '</tool_output><|eot|><|start|>tool list_dir<|message|>', prompt)
        # the reply re-renders as the model wrote it, so the live state (prompt 1 + reply, <|eot|> included) is
        # a prefix of prompt 2
        t2 = r2["timings"]
        self.assertEqual(t2["cache_source"], "live")
        self.assertEqual(t2["cache_n"], r1["usage"]["prompt_tokens"] + r1["usage"]["completion_tokens"])

    def test_streamed_equals_plain(self):
        cut = DONE[:-15]  # no stop token: cut off by max_tokens, in the answer
        self.start([CALLS, CALLS, DONE, DONE, cut, cut], MOCK_STREAM_CHUNKS="1,3,2")
        for reply, finish in ((CALLS, "tool_calls"), (DONE, "stop"), (cut, "length")):
            with self.subTest(finish=finish):
                b = body([{"role": "user", "content": "Fix calc.py."}])
                p = self.plain(b)
                chunks, lines = self.stream(b)
                m, f, _ = self.merged(chunks)
                self.same(m, p["choices"][0]["message"])
                self.assertEqual((f, p["choices"][0]["finish_reason"]), (finish, finish))
                for tag in ("<|", "atem:", "to="):  # no markup leaked
                    self.assertNotIn(tag, "".join(lines))

    def test_tool_choice_none_and_effort(self):
        self.start([CALLS])
        r = self.srv.complete(body([{"role": "user", "content": "Hi"}], tool_choice="none", reasoning_effort="low"))
        m = r["choices"][0]["message"]
        self.assertNotIn("tool_calls", m)
        self.assertIn('<atem:invoke name="list_dir">', m["content"])
        prompt = self.srv.last["prompt_text"]
        self.assertIn("Reasoning strength: 8.", prompt)
        self.assertNotIn("<atem:function_calls>\" block", prompt)  # no tools shown


if __name__ == "__main__":
    unittest.main()
