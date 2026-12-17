"""Message lists for the template tests, in OpenAI request form (tool-call arguments are JSON strings).

make_ref.py renders each with transformers' apply_chat_template (after the same argument decoding the server
does) into ref.json; test_template.py checks our renderer and tokenizer against it.
"""
import json
from pathlib import Path

TOOLS = json.loads((Path(__file__).parent / "tools_leanx.json").read_text())
SYSTEM = ("You are an agent working inside a workspace directory. Use the provided tools to inspect and change "
          "files. The current date and time is 2026-03-02 09:15 UTC.")


def call(cid, name, **args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


# an agent session: reasoning kept, two parallel calls answered out of order, then a final answer and a new user turn
AGENT = [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": "Fix the failing test in calc.py and tell me what was wrong."},
    {"role": "assistant", "content": "", "reasoning_content": "\nLet me look at the files first.\n",
     "tool_calls": [call("call_a1", "list_dir", path=".", recursive=True),
                    call("call_a2", "read_file", path="calc.py", start_line=1)]},
    {"role": "tool", "tool_call_id": "call_a2", "content": "1 lines total\n1: def add(a, b): return a - b"},
    {"role": "tool", "tool_call_id": "call_a1", "content": "2 entries\ncalc.py\ntest_calc.py"},
    {"role": "assistant", "content": "I'll fix the operator.",
     "reasoning_content": "add() subtracts. Edit it, then verify with the batch tool.",
     "tool_calls": [call("call_b1", "edit_file", path="calc.py", old="a - b", new="a + b", replace_all=False),
                    call("call_b2", "batch", ops=[{"op": "run", "cmd": "pytest -q"}, {"n": 2, "ok": True}])]},
    {"role": "tool", "tool_call_id": "call_b1", "content": "edited calc.py (1 replacement)"},
    {"role": "tool", "tool_call_id": "call_b2", "content": "1 passed in 0.01s"},
    {"role": "assistant", "content": "  add() used `-` instead of `+`; fixed and the test passes.  ",
     "reasoning_content": "Done. Summarize."},
    {"role": "user", "content": "Thanks. Now run the rollback tool and check: ünïcödé ✓ \"quotes\" <tags> & 日本語"},
]

CASES = [
    {"name": "plain", "messages": [{"role": "user", "content": "Hello there."}], "tools": None, "kwargs": {}},
    {"name": "system_no_tools", "messages": AGENT[:2], "tools": None, "kwargs": {}},
    {"name": "agent_keep", "messages": AGENT, "tools": TOOLS, "kwargs": {"preserve_thinking": True}},
    {"name": "agent_default", "messages": AGENT, "tools": TOOLS, "kwargs": {}},
    {"name": "agent_drop", "messages": AGENT, "tools": TOOLS, "kwargs": {"preserve_thinking": False}},
    {"name": "agent_nothink", "messages": AGENT, "tools": TOOLS, "kwargs": {"enable_thinking": False}},
    {"name": "effort_low", "messages": AGENT[:4], "tools": TOOLS, "kwargs": {"reasoning_effort": "low"}},
    {"name": "effort_xhigh_thinking", "messages": AGENT[:2], "tools": TOOLS,
     "kwargs": {"reasoning_effort": "xhigh", "enable_thinking": True}},
    {"name": "effort_off", "messages": AGENT[:6], "tools": TOOLS, "kwargs": {"reasoning_effort": "off"}},
    {"name": "parts_developer", "messages": [
        {"role": "developer", "content": "Be brief."},
        {"role": "user", "content": [{"type": "text", "text": "Part one. "}, {"type": "text", "text": "Part two."}]},
        {"role": "assistant", "content": None, "tool_calls": [call("c9", "rollback")]},
        {"role": "tool", "tool_call_id": "c9", "content": "rolled back 0 changes"},
     ], "tools": TOOLS, "kwargs": {}},
]
