"""Reasoning / tool-call parsing of sample Qwen4 outputs (the text after the `<think>` generation prompt)."""
import json
import unittest

from util import MODEL_DIR, needs_model

from cases import TOOLS
from qwen4chat import ChatFormat, normalize_messages, parse_output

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
