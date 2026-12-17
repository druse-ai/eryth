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


# ---- stop strings ----
def stop_list(stop):
    """The request's `stop` (a string, a list of strings, or null) -> the non-empty stop strings."""
    stop = [stop] if isinstance(stop, str) else (stop or [])
    return [s for s in stop if isinstance(s, str) and s]


def find_stop(text, stops, start=0):
    """Where `text` is cut for the stop strings: the start of the match that is completed first (earliest end), ties
    going to the earliest start; -1 if none. That is what token-by-token generation sees, so the streaming parser
    (which calls this on the growing text) and the non-streaming path (on the whole text) cut at the same place for
    any chunking. Only matches starting at or after `start` count. Output "abc", stops ["bc", "abc"]: both end at 3,
    "abc" starts first -> "". Output "abcd", stops ["abcd", "bc"]: "bc" ends first -> "a"."""
    best = None
    for s in stops:
        j = text.find(s, start)
        if j >= 0 and (best is None or (j + len(s), j) < best):
            best = (j + len(s), j)
    return best[1] if best else -1


# ---- output parsing ----
_CALL = re.compile(r"<tool_call>(.*?)(</tool_call>|$)", re.S)
# a complete function block: <function=NAME> ... </function>, nothing but whitespace around it
_FUNC = re.compile(r"\s*<function=(.*?)>(.*?)</function>\s*", re.S)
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
    """One <tool_call> body -> (name, args) or None: left as content. A call must be complete (a closed
    `<function=...>` holding only closed parameters, or the JSON form), name a tool the request declared (`types`,
    from _param_types), and have object arguments. XML (the template's format), or the older JSON form."""
    m = _FUNC.fullmatch(body)
    if m:
        name = m.group(1).strip()
        if name not in types or _PARAM.sub("", m.group(2)).strip():
            return None                                  # undeclared tool, or text that is not a parameter
        ptypes = types[name]
        args = {k.strip(): _convert(v, ptypes.get(k.strip())) for k, v in _PARAM.findall(m.group(2))}
        return name, args
    try:
        obj = json.loads(body.strip())
        if isinstance(obj, dict) and isinstance(obj.get("name"), str) and obj["name"] in types:
            args = obj.get("arguments", obj.get("parameters", {}))
            if isinstance(args, str):
                args = json.loads(args)
            if isinstance(args, dict):
                return obj["name"], args
    except (json.JSONDecodeError, ValueError):
        pass
    return None


def parse_output(text, thinking, tools=None, finished=True):
    """Generated text (stop token removed) -> (reasoning or None, content, tool_calls list). `thinking`: the
    prompt ended in an open `<think>`, so everything before `</think>` is reasoning (all of it if the model never
    closed the block). `tools`: the request's tools; without them (none sent, or tool_choice "none") no output is
    a tool call. `finished`: the reply ended on a stop token or stop string; only then may the last call lack its
    `</tool_call>` (its function block must still be complete). If any call is malformed, undeclared or cut off,
    every call stays in content as text; otherwise the text around the calls (before, between, after) is content."""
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
    if i >= 0 and tools:
        types = _param_types(tools)
        head, rest = text[:i], text[i:]
        ok, around, pos = True, [head], 0
        for m in _CALL.finditer(rest):
            closed = bool(m.group(2))
            parsed = _parse_call(m.group(1), types) if (closed or finished) else None
            if parsed is None:
                ok = False
                break
            name, args = parsed
            calls.append({"id": "call_" + secrets.token_hex(12), "type": "function",
                          "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
            around.append(rest[pos:m.start()])
            pos = m.end()
        if ok and calls:
            text = "".join(around) + rest[pos:]
        else:
            calls = []
    return reasoning, text.strip(), calls


# ---- streaming ----
class IncrementalDecoder:
    """Token ids -> text pieces as they arrive, never splitting a UTF-8 character: a byte-level token can end in the
    middle of one (emoji, CJK), which decodes to U+FFFD until the rest arrives, so such text is held back. Decodes a
    small window (from the last emitted boundary), not the whole output, per token (vLLM's detokenize_incrementally).
    The pieces concatenate to decode(all ids) (checked by the server at the end)."""

    def __init__(self, fmt):
        self.fmt = fmt
        self.ids = []
        self.prefix = 0     # window start: a character boundary
        self.read = 0       # ids[:read] are emitted

    def add(self, ids):
        self.ids.extend(ids)
        if self.read == len(self.ids):
            return ""
        prev = self.fmt.decode(self.ids[self.prefix:self.read])
        new = self.fmt.decode(self.ids[self.prefix:])
        if len(new) > len(prev) and not new.endswith("�"):
            self.prefix, self.read = self.read, len(self.ids)
            return new[len(prev):]
        return ""

    def flush(self):
        """End of output: whatever is held back (an incomplete character stays U+FFFD, as in a full decode)."""
        prev = self.fmt.decode(self.ids[self.prefix:self.read])
        new = self.fmt.decode(self.ids[self.prefix:])
        self.prefix = self.read = len(self.ids)
        return new[len(prev):]


def _partial(text, tag):
    """Length of the longest suffix of text that is a proper prefix of tag (text that may still become tag)."""
    for n in range(min(len(tag) - 1, len(text)), 0, -1):
        if text.endswith(tag[:n]):
            return n
    return 0


class StreamParser:
    """parse_output() for text that arrives in pieces: feed() returns OpenAI delta dicts (reasoning_content, content,
    tool_calls) that never need taking back, and the deltas of a whole stream add up to what parse_output() returns
    for the whole text. Text that might still turn into a tag (`</think>`, `<tool_call>`, a stop string) or be
    stripped (trailing whitespace) is held back; tool-call markup is never sent as content, each call is sent once
    its `</tool_call>` arrives (or at the end, as parse_output does for a call cut off by the stop token).

    Stop strings: the text is cut where find_stop() says (the same matcher the non-streaming path uses) and
    `stopped` turns true; the caller then stops generation and calls finish(True).

    Tool calls follow parse_output's rules (declared tools only, complete markup, object arguments); text before,
    between and after the sent calls is content. One deliberate difference: if a later tool call is malformed
    after earlier ones were already sent, parse_output would turn every call into content; here the sent calls stay
    and only the malformed block (and what follows it) becomes content."""

    def __init__(self, thinking, tools=None, stop=None):
        self.thinking = thinking
        self.types = _param_types(tools)
        self.tools_on = bool(tools)   # as parse_output: without tools no text is a tool call
        self.stops = stop_list(stop)
        self.raw = ""             # decoded text, cut at a stop string once one is seen
        self.stopped = False
        self.searched = 0         # raw[:searched] holds no stop string
        self.think_end = -1       # index of "</think>" in raw
        self.think_searched = 0
        self.reasoning = ""       # sent so far
        self.content = ""
        self.calls = []
        self.call_end = 0         # in the tool-call tail: end of the last sent call
        self.between = ""         # in the tool-call tail: the text between the sent calls (content)
        self.broken = None        # in the tool-call tail: start of a malformed call (content from there on)
        self.done = False

    def feed(self, piece):
        if self.stopped or self.done or not piece:
            return []
        self.raw += piece
        if self.stops:
            j = find_stop(self.raw, self.stops, max(0, self.searched - max(len(s) for s in self.stops) + 1))
            if j >= 0:
                self.raw = self.raw[:j]
                self.stopped = True
            self.searched = len(self.raw)
        return self._emit(final=False, finished=False)

    def finish(self, finished):
        """End of output. finished: it ended on a stop token or stop string (not max_tokens / a cut-off)."""
        if self.done:
            return []
        d = self._emit(final=True, finished=finished or self.stopped)
        self.done = True
        return d

    def _emit(self, final, finished):
        # Targets are strip()ped like parse_output's; strip(prefix) is always a prefix of strip(longer text), so
        # trailing whitespace is held back until something follows it, and each delta is target minus what was sent.
        text = self.raw
        if not final and not self.stopped and self.stops:
            text = text[:len(text) - max(_partial(text, s) for s in self.stops)]
        out = []
        rest = text
        if self.thinking:
            if self.think_end < 0:
                self.think_end = text.find("</think>", max(0, self.think_searched - 7))
                self.think_searched = len(text)
            if self.think_end >= 0:
                r, rest, closed = text[:self.think_end], text[self.think_end + 8:], True
            elif final:
                r, rest, closed = text, "", True
            else:
                r, rest, closed = text[:len(text) - _partial(text, "</think>")], None, False
            r = r.lstrip()
            if not closed and "<think>".startswith(r):
                r = ""                                    # may still become the <think> parse_output drops
            elif r.startswith("<think>"):
                r = r[7:]
            out += self._delta("reasoning_content", "reasoning", r.strip())
        if rest is None:
            return out
        i = rest.find("<tool_call>") if self.tools_on else -1
        if i < 0:
            src = rest if final or not self.tools_on else rest[:len(rest) - _partial(rest, "<tool_call>")]
            return out + self._delta("content", "content", src.strip())
        head, tail = rest[:i], rest[i:]
        new_calls = []
        if self.broken is None and (final or tail.find("</tool_call>", self.call_end) >= 0):
            for m in _CALL.finditer(tail, self.call_end):
                closed = bool(m.group(2))
                if not closed and not final:
                    break                                 # still arriving
                parsed = _parse_call(m.group(1), self.types) if (closed or finished) else None
                if parsed is None:
                    self.broken = m.start()
                    break
                name, args = parsed
                call = {"id": "call_" + secrets.token_hex(12), "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
                new_calls.append({"index": len(self.calls), **call})
                self.calls.append(call)
                self.between += tail[self.call_end:m.start()]
                self.call_end = m.end()
        after = tail[self.call_end:]                      # after the last sent call (all of it once one is broken)
        if self.broken is None and not final:             # held back from a next call on (or what may become one)
            j = after.find("<tool_call>")
            after = after[:j] if j >= 0 else after[:len(after) - _partial(after, "<tool_call>")]
        src = head + self.between + after
        out += self._delta("content", "content", src.strip())
        if new_calls:
            out.append({"tool_calls": new_calls})
        return out

    def _delta(self, key, attr, target):
        sent = getattr(self, attr)
        if len(target) <= len(sent):
            return []
        if not target.startswith(sent):  # cannot happen for monotone targets; never resend, never drop silently
            raise AssertionError(f"stream {attr} diverged: sent {sent[-40:]!r}, now {target[:len(sent)][-40:]!r}")
        setattr(self, attr, target)
        return [{key: target[len(sent):]}]
