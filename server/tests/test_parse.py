"""Reasoning / tool-call parsing of sample Qwen4 outputs (the text after the `<think>` generation prompt)."""
import json
import unittest

from util import MODEL_DIR, needs_model

from cases import TOOLS
from backend import ChatFormat, StreamParser, find_stop, normalize_messages, parse_output

TWO_CALLS = ("I need the listing and the file.</think><tool_call>\n<function=list_dir>\n<parameter=path>\n.\n"
             "</parameter>\n<parameter=recursive>\ntrue\n</parameter>\n<parameter=limit>\n50\n</parameter>\n"
             "</function>\n</tool_call><tool_call>\n<function=read_file>\n<parameter=path>\n123\n</parameter>\n"
             "<parameter=start_line>\n10\n</parameter>\n</function>\n</tool_call>")


def args(call):
    return json.loads(call["function"]["arguments"])


class TestParse(unittest.TestCase):
    def test_reasoning_and_content(self):
        r, c, calls = parse_output("\nShort thought.\n</think>\n\nThe answer is 4.", thinking=True)
        self.assertEqual((r, c, calls), ("Short thought.", "The answer is 4.", []))

    def test_two_typed_calls(self):
        r, c, calls = parse_output(TWO_CALLS, thinking=True, tools=TOOLS)
        self.assertEqual(r, "I need the listing and the file.")
        self.assertEqual(c, "")
        self.assertEqual([x["function"]["name"] for x in calls], ["list_dir", "read_file"])
        self.assertEqual(args(calls[0]), {"path": ".", "recursive": True, "limit": 50})
        self.assertEqual(args(calls[1]), {"path": "123", "start_line": 10})  # path is a string in the schema
        self.assertTrue(all(x["id"].startswith("call_") and x["type"] == "function" for x in calls))
        self.assertNotEqual(calls[0]["id"], calls[1]["id"])

    def test_multiline_string_and_array(self):
        code = "import os\n\nprint(os.listdir('.'))\n"
        out = (f"Run it.</think>Let me check.\n<tool_call>\n<function=run_python>\n<parameter=code>\n{code}\n"
               "</parameter>\n</function>\n</tool_call><tool_call>\n<function=batch>\n<parameter=ops>\n"
               '[{"op": "move", "src": "a", "dst": "b"}]\n</parameter>\n</function>\n</tool_call>')
        r, c, calls = parse_output(out, thinking=True, tools=TOOLS)
        self.assertEqual(c, "Let me check.")
        self.assertEqual(args(calls[0]), {"code": code})          # one newline stripped each side, rest kept
        self.assertEqual(args(calls[1]), {"ops": [{"op": "move", "src": "a", "dst": "b"}]})

    def test_call_without_params(self):
        r, c, calls = parse_output("Undo.</think><tool_call>\n<function=rollback>\n</function>\n</tool_call>",
                                   thinking=True, tools=TOOLS)
        self.assertEqual(calls[0]["function"], {"name": "rollback", "arguments": "{}"})

    def test_json_form_call(self):
        out = 'x</think><tool_call>\n{"name": "read_file", "arguments": {"path": "a.txt"}}\n</tool_call>'
        _, _, calls = parse_output(out, thinking=True, tools=TOOLS)
        self.assertEqual((calls[0]["function"]["name"], args(calls[0])), ("read_file", {"path": "a.txt"}))

    def test_unclosed_reasoning_is_all_reasoning(self):
        r, c, calls = parse_output("Still thinking about <tool_call> things", thinking=True, tools=TOOLS,
                                   finished=False)
        self.assertEqual((r, c, calls), ("Still thinking about <tool_call> things", "", []))

    def test_cut_off_call_is_not_returned(self):
        out = "ok</think><tool_call>\n<function=write_file>\n<parameter=path>\nx.py\n</parameter>\n<parameter=con"
        r, c, calls = parse_output(out, thinking=True, tools=TOOLS, finished=False)
        self.assertEqual(calls, [])
        self.assertTrue(c.startswith("<tool_call>"))

    def test_calls_inside_reasoning_ignored(self):
        out = "Maybe <tool_call>\n<function=rollback>\n</function>\n</tool_call> no.</think>Nothing to do."
        r, c, calls = parse_output(out, thinking=True, tools=TOOLS)
        self.assertEqual((c, calls), ("Nothing to do.", []))

    def test_thinking_off(self):
        r, c, calls = parse_output("Plain answer.", thinking=False)
        self.assertEqual((r, c, calls), (None, "Plain answer.", []))


LS_CALL = "<tool_call>\n<function=list_dir>\n<parameter=path>\n.\n</parameter>\n</function>\n</tool_call>"


def streamed(text, thinking, tools, finished, stop=None, seed=0):
    """StreamParser over `text` in random pieces -> (reasoning, content, call functions, stopped)."""
    import random
    rng, p, ds, i = random.Random(seed), StreamParser(thinking, tools, stop), [], 0
    while i < len(text):
        n = rng.randint(1, 6)
        ds += p.feed(text[i:i + n])
        i += n
    ds += p.finish(finished)
    return ("".join(d.get("reasoning_content", "") for d in ds), "".join(d.get("content", "") for d in ds),
            [x["function"] for d in ds for x in d.get("tool_calls", [])], p.stopped)


class TestToolCallRules(unittest.TestCase):
    """Only declared tools, complete markup, object arguments become calls; the text around calls is kept."""

    def both(self, text, tools=TOOLS, finished=True, thinking=True):
        """parse_output and the stream parser (every split) agree -> (content, calls)."""
        r, c, calls = parse_output(text, thinking, tools, finished=finished)
        for seed in range(15):
            sr, sc, scalls, _ = streamed(text, thinking, tools, finished, seed=seed)
            self.assertEqual((sr, sc, scalls), (r or "", c, [x["function"] for x in calls]), (text, seed))
        return c, calls

    def test_second_close_with_thinking_off(self):
        # the prompt ends in "<think></think>"; the model sometimes closes the block again before it answers
        for text, want in (("</think>GATE 83", "GATE 83"), ("\n</think>\n\nGATE 83", "GATE 83"), ("</think>", ""),
                           ("GATE </think> 83", "GATE </think> 83"), ("</thin air", "</thin air"), ("</th", "</th"),
                           ("<b>83</b>", "<b>83</b>"), ("</think></think>x", "</think>x")):
            with self.subTest(text):
                self.assertEqual(self.both(text, thinking=False), (want, []))
        c, calls = self.both("</think>" + LS_CALL, thinking=False)
        self.assertEqual((c, len(calls)), ("", 1))

    def test_no_tools_means_no_calls(self):
        # tool_choice "none" (the server drops the tools) or no tools at all: the markup is plain content
        c, calls = self.both("ok</think>Here: " + LS_CALL, tools=None)
        self.assertEqual(calls, [])
        self.assertEqual(c, "Here: " + LS_CALL)

    def test_undeclared_tool_is_content(self):
        text = "ok</think>" + LS_CALL.replace("list_dir", "delete_everything")
        c, calls = self.both(text)
        self.assertEqual(calls, [])
        self.assertIn("<function=delete_everything>", c)

    def test_incomplete_call_at_eos_is_content(self):
        # ended on the stop token (finished) in the middle of a parameter: not a call with partial arguments
        text = "ok</think><tool_call>\n<function=read_file>\n<parameter=path>\ncalc"
        c, calls = self.both(text, finished=True)
        self.assertEqual(calls, [])
        self.assertTrue(c.startswith("<tool_call>"))
        # a closed function with only </tool_call> missing at the stop token is still a call
        c, calls = self.both("ok</think>" + LS_CALL.replace("</tool_call>", ""), finished=True)
        self.assertEqual([x["function"]["name"] for x in calls], ["list_dir"])
        # ... but not when the output was cut off (max_tokens)
        c, calls = self.both("ok</think>" + LS_CALL.replace("</tool_call>", ""), finished=False)
        self.assertEqual(calls, [])

    def test_stray_text_inside_function_is_content(self):
        text = "ok</think><tool_call>\n<function=list_dir>\nI think path=.\n</function>\n</tool_call>"
        c, calls = self.both(text)
        self.assertEqual(calls, [])

    def test_text_after_and_between_calls_is_kept(self):
        rf = LS_CALL.replace("list_dir", "read_file").replace("\n.\n", "\ncalc.py\n")
        c, calls = self.both("ok</think>First. " + LS_CALL + " then " + rf + "\nDone.")
        self.assertEqual([x["function"]["name"] for x in calls], ["list_dir", "read_file"])
        self.assertEqual(c, "First.  then \nDone.")

    def test_json_call_needs_object_arguments(self):
        for args in ('"a.txt"', '[1]', '"[1]"'):
            text = '<tool_call>\n{"name": "read_file", "arguments": %s}\n</tool_call>' % args
            c, calls = self.both(text, thinking=False)
            self.assertEqual(calls, [], args)
            self.assertTrue(c.startswith("<tool_call>"))


class TestStopMatcher(unittest.TestCase):
    """One stop-string matcher: the earliest completed match (ties: earliest start), the same in both modes."""

    def test_find_stop(self):
        self.assertEqual(find_stop("abc", ["bc", "abc"]), 0)
        self.assertEqual(find_stop("abcd", ["abcd", "bc"]), 1)       # "bc" is complete one character earlier
        self.assertEqual(find_stop("xabc", ["c", "ab"]), 1)
        self.assertEqual(find_stop("abc", ["zz"]), -1)

    def test_stream_cut_equals_whole_text_cut(self):
        import random
        rng = random.Random(1)
        for _ in range(300):
            text = "".join(rng.choice("abc ") for _ in range(rng.randint(1, 30)))
            stops = ["".join(rng.choice("abc") for _ in range(rng.randint(1, 4))) for _ in range(rng.randint(1, 3))]
            j = find_stop(text, stops)
            want = (text if j < 0 else text[:j]).strip()
            for seed in range(5):
                _, c, _, stopped = streamed(text, False, None, True, stop=stops, seed=seed)
                self.assertEqual((c, stopped), (want, j >= 0), (text, stops, seed))


@needs_model
class TestRoundTrip(unittest.TestCase):
    """When the model writes its reply in the template's own format, re-rendering the parsed message gives back
    the generated tokens, so the next turn's prompt extends the engine's live state (cache hit without a restore)."""

    def test_reply_rerenders_to_generated_tokens(self):
        fmt = ChatFormat(MODEL_DIR)
        msgs = [{"role": "user", "content": "List the files and read calc.py."}]
        p1 = fmt.encode(fmt.render(msgs, tools=TOOLS))
        gen = fmt.encode(TWO_CALLS + "<|im_end|>")
        r, c, calls = parse_output(TWO_CALLS, thinking=True, tools=TOOLS)
        msgs2 = msgs + [{"role": "assistant", "content": c, "reasoning_content": r, "tool_calls": calls},
                        {"role": "tool", "tool_call_id": calls[0]["id"], "content": "a\nb"},
                        {"role": "tool", "tool_call_id": calls[1]["id"], "content": "x"}]
        p2 = fmt.encode(fmt.render(normalize_messages(msgs2), tools=TOOLS))
        self.assertEqual(p2[:len(p1) + len(gen)], p1 + gen)


if __name__ == "__main__":
    unittest.main()
