"""Our renderer + tokenizer against transformers' apply_chat_template (ref.json, made by make_ref.py)."""
import hashlib
import json
import subprocess
import unittest
from pathlib import Path

from tokenizers import Tokenizer

from util import MODEL_DIR, needs_model

from cases import CASES
from backend import BIN, ChatFormat, TemplateError, normalize_messages, template_kwargs

REF = json.loads((Path(__file__).parent / "ref.json").read_text())


@needs_model
class TestTemplate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fmt = ChatFormat(MODEL_DIR)

    def test_qwen_json_masks_echo_and_padding(self):
        vocab = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json")).get_vocab_size() + 1

        def token(piece):
            [t] = self.fmt.encode(piece)
            return t

        schema = {"type": "object", "properties": {"verdict": {"enum": ["pass", "fail"]}}}
        request = {"response_format": {"type": "json_schema", "json_schema": {"schema": schema}},
                   "stop_ids": self.fmt.stop_ids, "vocab": vocab, "prompt_end": token("</think>"),
                   "choices": [token("p")], "top_k": 1, "temperature": 1, "proposal": token("type")}

        def sampler(**overrides):
            return subprocess.run([BIN, "selftest-json", MODEL_DIR], input=json.dumps({**request, **overrides}),
                                  text=True, capture_output=True)

        for proposal in (token("type"), vocab - 1):
            result = sampler(proposal=proposal)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(self.fmt.decode(json.loads(result.stdout)["ids"]), '{"verdict":"pass"}<|im_end|>')
        self.assertEqual(sampler(stop_ids=self.fmt.stop_ids + [token("p")]).returncode, 1)
        self.assertEqual(sampler(prompt_end=token("p")).returncode, 1)

        # Even a free-form object schema must not be returned verbatim. The
        # proposed closing brace becomes legal after a second field.
        request["response_format"]["json_schema"]["schema"] = {"type": "object"}
        pieces = ['{"', "type", '"', '"', "object", '"', ",", "ok", '"', "t", "}"]
        request["proposal"] = self.fmt.im_end
        self.assertEqual(sampler(choices=[token(s) for s in pieces[:6] + ["}"]]).returncode, 1)
        result = sampler(choices=[token(s) for s in pieces])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.fmt.decode(json.loads(result.stdout)["ids"]), '{"type":"object","ok":true}<|im_end|>')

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
