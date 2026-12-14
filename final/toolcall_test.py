#!/usr/bin/env python3
"""Smoke test of agent tool calls (the thing GSM8K/IFEval do not check).

Sends prompts that need a tool, with OpenAI-style tool definitions, and checks that the server
(tool-call parser qwen3_coder) returns a well-formed call: right function, JSON arguments with the
required fields. Run against any config to compare, e.g. prod (FP8) vs final (NVFP4).

  python3 toolcall_test.py --url http://127.0.0.1:8090
"""
from __future__ import annotations

import argparse
import json
import urllib.request

TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a text file from the workspace",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "run_shell", "description": "Run a shell command and return its output",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"},
                                                     "timeout_s": {"type": "integer"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Create or overwrite a file",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"]}}},
]
CASES = [
    ("Open src/main.py and tell me what it does.", "read_file", ["path"]),
    ("Run the unit tests with pytest -q and show me the result.", "run_shell", ["command"]),
    ("Create a file notes/todo.md with a checklist of three items for releasing version 1.2.", "write_file", ["path", "content"]),
    ("How much free disk space is there? Use a command.", "run_shell", ["command"]),
    ("Show me the contents of the README.md in the project root.", "read_file", ["path"]),
    ("Write a Python script hello.py that prints the current date, save it to the workspace.", "write_file", ["path", "content"]),
    ("List all Python files in the repository recursively.", "run_shell", ["command"]),
    ("Read config/settings.yaml, I need the database port.", "read_file", ["path"]),
]


def call(url, model, prompt, think):
    body = {"model": model, "temperature": 0, "max_tokens": 1024, "tools": TOOLS, "tool_choice": "auto",
            "messages": [{"role": "system", "content": "You are a coding agent. Use the tools to act; do not ask the user."},
                         {"role": "user", "content": prompt}]}
    if not think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())["choices"][0]["message"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--model")
    ap.add_argument("--think", action="store_true")
    a = ap.parse_args()
    with urllib.request.urlopen(a.url + "/v1/models") as r:
        model = a.model or json.loads(r.read())["data"][0]["id"]
    ok = 0
    for prompt, want, fields in CASES:
        msg = call(a.url, model, prompt, a.think)
        calls = msg.get("tool_calls") or []
        verdict = "нет вызова"
        if calls:
            f = calls[0]["function"]
            try:
                args = json.loads(f["arguments"])
                good = f["name"] == want and all(k in args and args[k] not in ("", None) for k in fields)
                verdict = ("OK  " if good else "НЕ ТОТ ") + f"{f['name']}({json.dumps(args, ensure_ascii=False)[:90]})"
                ok += good
            except json.JSONDecodeError:
                verdict = "битый JSON: " + f["arguments"][:80]
        print(f"[{want:10}] {verdict}")
    print(f"\n{model}: корректных вызовов {ok} из {len(CASES)}")


if __name__ == "__main__":
    main()
