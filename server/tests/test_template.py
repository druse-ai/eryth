"""Our renderer + tokenizer against transformers' apply_chat_template (ref.json, made by make_ref.py)."""
import hashlib
import json
import unittest
from pathlib import Path

from util import MODEL_DIR, needs_model

from cases import CASES
from qwen4chat import ChatFormat, TemplateError, normalize_messages, template_kwargs

REF = json.loads((Path(__file__).parent / "ref.json").read_text())


@needs_model
class TestTemplate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fmt = ChatFormat(MODEL_DIR)

    def test_same_template(self):
        sha = hashlib.sha256((MODEL_DIR / "chat_template.jinja").read_bytes()).hexdigest()
        self.assertEqual(sha, REF["template_sha256"], "chat_template.jinja differs from the one ref.json was made with")

    def test_cases_match_transformers(self):
        self.assertEqual(len(CASES), len(REF["cases"]))
        for c in CASES:
            with self.subTest(case=c["name"]):
                ref = REF["cases"][c["name"]]
                text = self.fmt.render(normalize_messages(c["messages"]), tools=c["tools"], **c["kwargs"])
                self.assertEqual(text, ref["text"])
                self.assertEqual(self.fmt.encode(text), ref["ids"])

    def test_template_errors_are_400s(self):
        with self.assertRaises(TemplateError):
            self.fmt.render([{"role": "user", "content": "x"}], enable_thinking=False, reasoning_effort="high")
        with self.assertRaises(TemplateError):
            self.fmt.render([{"role": "bot", "content": "x"}])
        with self.assertRaises(TemplateError):
            normalize_messages([{"role": "assistant", "content": "", "tool_calls": [
                {"id": "1", "type": "function", "function": {"name": "f", "arguments": "{broken"}}]}])

    def test_kwargs(self):
        self.assertEqual(template_kwargs({"reasoning_effort": "medium"}), {"reasoning_effort": "high"})
        self.assertEqual(template_kwargs({"reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "xhigh"}}),
                         {"reasoning_effort": "xhigh"})
        self.assertEqual(template_kwargs({"chat_template_kwargs": {"preserve_thinking": False}}),
                         {"preserve_thinking": False})

    def test_stop_ids(self):
        self.assertEqual(self.fmt.stop_ids, [248044, 248046])
        self.assertEqual(self.fmt.encode("<|im_end|>"), [248046])


if __name__ == "__main__":
    unittest.main()
