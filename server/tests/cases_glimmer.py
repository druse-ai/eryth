"""Message lists for the Muse Glimmer template tests, in OpenAI request form (tool-call arguments are JSON strings).

make_ref.py renders each with transformers' apply_chat_template into ref_glimmer.json; test_glimmer.py checks our
renderer and tokenizer against it. Every case fixes `current_date` (the template's default is strftime_now) so the
reference does not depend on the day it was made.
"""
from cases import SYSTEM, TOOLS, call

DATE = {"current_date": "2026-03-02"}

# namespace tools: an eager namespace, a deferred one, and a deferred one with one explicitly eager member
NS_TOOLS = [
    TOOLS[0],
    {"type": "namespace", "name": "git", "description": "Version control.", "tools": [
        {"type": "function", "function": {"name": "status", "description": "Show the status.",
                                          "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "log", "parameters": {
            "type": "object", "properties": {"n": {"type": "integer"}}, "additionalProperties": True}}},
    ]},
    {"type": "namespace", "name": "web", "description": "", "defer_loading": True, "tools": [
        {"name": "search", "description": "Search the web.", "parameters": {"type": "object", "properties": {}}},
    ]},
    {"type": "namespace", "name": "Db", "description": "Database.", "defer_loading": True, "tools": [
        {"name": "query", "description": "Run SQL.", "defer_loading": False,
         "parameters": {"type": "object", "properties": {"sql": {"type": "string"}}}},
        {"name": "schema", "description": "Show tables.", "defer_loading": True},
    ]},
    {"type": "function", "function": {"name": "lazy", "description": "Rarely used.", "defer_loading": True,
                                      "parameters": {"type": "object", "properties": {}}}},
]

# an agent session: reasoning, a commentary line with two parallel calls answered out of order (by tool_call_id),
# typed and escaped arguments, a final answer, then a new user turn with text the template escapes
AGENT = [
    {"role": "system", "content": SYSTEM + " Reasoning effort matters."},
    {"role": "user", "content": "Fix the failing test in calc.py and tell me what was wrong."},
    {"role": "assistant", "content": "Let me look.", "reasoning_content": "List the files, then read calc.py.",
     "tool_calls": [call("call_a1", "list_dir", path=".", recursive=True, limit=50),
                    call("call_a2", "read_file", path="calc.py", start_line=1)]},
    {"role": "tool", "tool_call_id": "call_a2", "content": "1 lines total\n1: def add(a, b): return a - b"},
    {"role": "tool", "tool_call_id": "call_a1", "content": "2 entries\ncalc.py\ntest_calc.py"},
    {"role": "assistant", "content": "", "reasoning_content": "add() subtracts.",
     "tool_calls": [call("call_b1", "edit_file", path="calc.py", old="a - b", new='a + b  # "fixed" <|x|> & \'ok\'',
                         replace_all=False),
                    call("call_b2", "batch", ops=[{"op": "run", "cmd": "pytest -q"}, {"n": 2, "ok": None}],
                         ratio=0.5, note=None)]},
    {"role": "tool", "name": "edit_file", "content": "edited calc.py (1 replacement)"},
    {"role": "tool", "tool_call_id": "call_b2", "content": "1 passed in 0.01s"},
    {"role": "assistant", "content": "add() used `-` instead of `+`; fixed.\n", "reasoning_content": "Done."},
    {"role": "user", "content": "Thanks. Check: ünïcödé ✓ \"quotes\" <tags> & 日本語 <|eot|> <image> line\r\nend"},
]

CASES = [
    {"name": "plain", "messages": [{"role": "user", "content": "Hello there."}], "tools": None, "kwargs": DATE},
    {"name": "system_no_tools", "messages": AGENT[:2], "tools": None, "kwargs": DATE},
    {"name": "agent", "messages": AGENT, "tools": TOOLS, "kwargs": DATE},
    {"name": "effort_low", "messages": AGENT[:5], "tools": TOOLS, "kwargs": {**DATE, "reasoning_effort": "low"}},
    {"name": "effort_medium", "messages": AGENT[:2], "tools": TOOLS,
     "kwargs": {**DATE, "reasoning_effort": "medium"}},
    {"name": "effort_high", "messages": AGENT[:2], "tools": None, "kwargs": {**DATE, "reasoning_effort": "high"}},
    {"name": "namespaces", "messages": [
        {"role": "user", "content": "What changed?"},
        {"role": "assistant", "content": None, "tool_calls": [call("g1", "git.log", n=3)]},
        {"role": "tool", "tool_call_id": "g1", "content": "abc fix"},
     ], "tools": NS_TOOLS, "kwargs": DATE},
    {"name": "namespaces_name_only", "messages": [{"role": "user", "content": "Hi"}], "tools": NS_TOOLS,
     "kwargs": {**DATE, "deferred_render_mode": "tool_name_only"}},
    {"name": "parts_developer_strength", "messages": [
        {"role": "developer", "content": [{"type": "text", "text": "Be brief. Reasoning strength: 4."}]},
        {"role": "user", "content": [{"type": "text", "text": "Part one. "}, {"type": "input_text", "text": "Two."}]},
        {"role": "assistant", "content": "Working on it.", "recipient": "commentary"},
        {"role": "assistant", "content": None, "tool_calls": [call("c9", "rollback")]},
        {"role": "tool", "tool_call_id": "c9", "content": "rolled back 0 changes"},
        {"role": "system", "content": "Mid-conversation note."},
        {"role": "assistant", "content": "", "reasoning_content": "Only thinking."},
     ], "tools": TOOLS, "kwargs": DATE},
    {"name": "response_format", "messages": [{"role": "user", "content": "Give JSON."}], "tools": None,
     "kwargs": {**DATE, "response_format": {"type": "json_schema", "json_schema": {
         "name": "r", "schema": {"type": "object", "properties": {"a": {"type": "number"}}}}}}},
]
