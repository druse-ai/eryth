"""Qwen4 chat formatting for the eryth server: prompt rendering, tokenization and output parsing.

Rendering mirrors transformers' apply_chat_template (utils/chat_template_utils.py): the model's own
chat_template.jinja in an ImmutableSandboxedEnvironment with trim_blocks/lstrip_blocks, loopcontrols, a
`{% generation %}` block that just renders its body, transformers' tojson (ensure_ascii=False, no HTML
escaping), raise_exception and strftime_now. The rendered string is tokenized with tokenizer.json and
add_special_tokens=False, like apply_chat_template(tokenize=True).

Requests come in OpenAI form, so before rendering we do what llama-server does for templates that read
tool-call arguments as objects: JSON-decode string `arguments`. Output parsing follows the template's own
format (and tokenizer_config.json's response_template): `<think>` is part of the generation prompt, so the
output is `reasoning</think>content<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n
</tool_call><|im_end|>`. Parameter values are strings unless the tool's schema says otherwise, as in
llama.cpp's and vLLM's Qwen3-Coder XML parsers.
"""
import json
import re
import secrets
from datetime import datetime
from pathlib import Path

import jinja2
from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

EFFORTS = ("xhigh", "high", "low", "off")


class TemplateError(ValueError):
    """The template refused the request (raise_exception) or the messages are malformed: HTTP 400."""


class _Generation(Extension):
    """transformers' AssistantTracker without the mask bookkeeping: `{% generation %}...{% endgeneration %}`
    renders its body unchanged."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.CallBlock(self.call_method("_body"), [], [], body).set_lineno(lineno)

    def _body(self, caller):
        return caller()


def _raise(message):
    raise jinja2.exceptions.TemplateError(message)


def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def compile_template(source):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=[_Generation, jinja2.ext.loopcontrols])
    env.filters["tojson"] = _tojson
    env.globals["raise_exception"] = _raise
    env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
    return env.from_string(source)


class ChatFormat:
    def __init__(self, model_dir):
        d = Path(model_dir)
        self.template = compile_template((d / "chat_template.jinja").read_text())
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        if not hasattr(self.tok, "encode"):  # tokenizers 1.x: encode/decode live on the compiled tokenizer
            self.tok = self.tok.compile()
        cfg = json.loads((d / "tokenizer_config.json").read_text())
        # apply_chat_template passes the tokenizer's special tokens to the template as variables
        self.special = {k: cfg[k] for k in ("bos_token", "eos_token", "pad_token", "unk_token") if cfg.get(k)}
        gen = d / "generation_config.json"
        self.gen_config = json.loads(gen.read_text()) if gen.exists() else {}
        eos = self.gen_config.get("eos_token_id", [])
        ids = [self.tok.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")]
        self.stop_ids = sorted({i for i in [*(eos if isinstance(eos, list) else [eos]), *ids] if i is not None})
        self.im_end = self.tok.token_to_id("<|im_end|>")

    # ---- prompt ----
    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        try:
            return self.template.render(messages=messages, tools=tools or None,
                                        add_generation_prompt=add_generation_prompt, **self.special, **kwargs)
        except jinja2.exceptions.TemplateError as e:
            raise TemplateError(f"chat template: {e}") from e

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)


def template_kwargs(body):
    """chat_template_kwargs plus the OpenAI-style top-level reasoning_effort. OpenAI's "medium" has no template
    equivalent and maps to "high" (the template default); "none"/"minimal" map to "off"."""
    kw = dict(body.get("chat_template_kwargs") or {})
    eff = body.get("reasoning_effort")
    if eff is not None and "reasoning_effort" not in kw:
        kw["reasoning_effort"] = {"medium": "high", "none": "off", "minimal": "off"}.get(eff, eff)
    return kw


def thinking_on(kwargs):
    if kwargs.get("enable_thinking") is False:
        return False
    return kwargs.get("reasoning_effort", "high") != "off"


def normalize_messages(messages):
    """OpenAI request messages -> what the template expects. Tool-call arguments become dicts (the template only
    reads dicts); image/audio parts stay (the template renders placeholders) but the engine has no vision tower,
    so they are replaced by a text note."""
    out = []
    for m in messages:
        if not isinstance(m, dict) or "role" not in m:
            raise TemplateError("every message needs a role")
        m = dict(m)
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                c = dict(c)
                fn = dict(c.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        fn["arguments"] = json.loads(args) if args.strip() else {}
                    except json.JSONDecodeError as e:
                        raise TemplateError(f"tool call {fn.get('name')!r}: arguments are not valid JSON ({e})")
                    if not isinstance(fn["arguments"], dict):
                        raise TemplateError(f"tool call {fn.get('name')!r}: arguments must be a JSON object")
                c["function"] = fn
                calls.append(c)
            m["tool_calls"] = calls
        if isinstance(m.get("content"), list):
            parts = []
            for p in m["content"]:
                if isinstance(p, dict) and p.get("type") not in (None, "text"):
                    parts.append({"type": "text", "text": f"[{p.get('type')} omitted: this server has no vision]"})
                else:
                    parts.append(p)
            m["content"] = parts
        out.append(m)
    return out


# ---- output parsing ----
_CALL = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.S)
_FUNC = re.compile(r"\s*<function=(.*?)>(.*?)(?:</function>|$)", re.S)
_PARAM = re.compile(r"<parameter=(.*?)>\r?\n?(.*?)\r?\n?</parameter>", re.S)


def _param_types(tools):
    types = {}
    for t in tools or []:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        props = ((fn.get("parameters") or {}).get("properties") or {})
        types[fn.get("name")] = {k: (v or {}).get("type") for k, v in props.items()}
    return types


def _convert(value, typ):
    """String unless the schema says otherwise (llama.cpp / vLLM qwen3coder behaviour)."""
    if typ == "string" or (isinstance(typ, list) and "string" in typ):
        return value
    if typ is None:  # unknown parameter: JSON if it parses as an object/array/number/bool, else the text
        try:
            v = json.loads(value)
            return v
        except (json.JSONDecodeError, ValueError):
            return value
    try:
        return json.loads(value)
    except (json.JSONDecodeError, ValueError):
        if typ in ("integer", "number"):
            try:
                return int(value) if typ == "integer" else float(value)
            except ValueError:
                pass
        return value


def _parse_call(body, types):
    """One <tool_call> body -> (name, args) or None. XML (the template's format), or the older JSON form."""
    m = _FUNC.match(body)
    if m:
        name = m.group(1).strip()
        ptypes = types.get(name, {})
        args = {k.strip(): _convert(v, ptypes.get(k.strip())) for k, v in _PARAM.findall(m.group(2))}
        return name, args
    try:
        obj = json.loads(body.strip())
        if isinstance(obj, dict) and "name" in obj:
            args = obj.get("arguments", obj.get("parameters", {}))
            if isinstance(args, str):
                args = json.loads(args)
            return obj["name"], args
    except (json.JSONDecodeError, ValueError):
        pass
    return None


def parse_output(text, thinking, tools=None, finished=True):
    """Generated text (stop token removed) -> (reasoning or None, content, tool_calls list). `thinking`: the
    prompt ended in an open `<think>`, so everything before `</think>` is reasoning (all of it if the model never
    closed the block). `finished`: the reply ended on a stop token; a cut-off tool call is then left in content
    rather than returned as a call with broken arguments."""
    reasoning = None
    if thinking:
        if "</think>" in text:
            reasoning, text = text.split("</think>", 1)
        else:
            reasoning, text = text, ""
        reasoning = reasoning.replace("<think>", "", 1) if reasoning.lstrip().startswith("<think>") else reasoning
        reasoning = reasoning.strip()
    calls = []
    i = text.find("<tool_call>")
    if i >= 0:
        types = _param_types(tools)
        head, rest = text[:i], text[i:]
        ok = True
        for m in _CALL.finditer(rest):
            closed = m.group(0).endswith("</tool_call>")
            parsed = _parse_call(m.group(1), types) if (closed or finished) else None
            if parsed is None:
                ok = False
                break
            name, args = parsed
            calls.append({"id": "call_" + secrets.token_hex(12), "type": "function",
                          "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
        if ok and calls:
            text = head
        else:
            calls = []
    return reasoning, text.strip(), calls
