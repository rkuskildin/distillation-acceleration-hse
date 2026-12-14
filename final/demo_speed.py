#!/usr/bin/env python3
"""Live demo: send one chat request to the running vLLM server, stream the answer to the
terminal and print what matters for the defence:
  - time to first token (TTFT)
  - tokens per second of the answer (decode speed)
  - speculative decoding (MTP or n-gram): how many guessed tokens were accepted (from /metrics)

Only the standard library is used, so it runs with any python3.

  python3 demo_speed.py                       # short coding question
  python3 demo_speed.py --context doc.md -n 2 # long shared context, sent twice:
                                              # the 2nd TTFT shows the prefix cache
  python3 demo_speed.py --think               # let the model reason first (DeepSeek-R1 always does)
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request

DEFAULT_Q = ("Write a Python function that merges overlapping intervals, e.g. [[1,3],[2,6],[8,10]] -> "
             "[[1,6],[8,10]]. Give the code and two short tests.")
GREY, BOLD, END = "\033[90m", "\033[1m", "\033[0m"


def get(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.read().decode()


def spec_counters(base):
    """Accepted / drafted MTP tokens so far (0, 0 when the server has no speculative decoding)."""
    try:
        m = get(base + "/metrics")
    except Exception:
        return 0.0, 0.0, 0.0
    val = lambda name: sum(float(x) for x in re.findall(rf"^vllm:{name}{{[^}}]*}} ([0-9.e+]+)$", m, re.M))
    return val("spec_decode_num_accepted_tokens_total"), val("spec_decode_num_draft_tokens_total"), val("spec_decode_num_drafts_total")


def run(base, model, messages, max_tokens, think):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    if not think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); t_first = None; usage = {}; in_reasoning = False
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                piece = d.get("reasoning_content") or d.get("reasoning")
                if piece:
                    if not in_reasoning:
                        print(GREY + "[рассуждение] ", end=""); in_reasoning = True
                    print(piece, end="", flush=True)
                if d.get("content"):
                    if in_reasoning:
                        print(END + "\n" + BOLD + "[ответ]" + END); in_reasoning = False
                    print(d["content"], end="", flush=True)
                if (piece or d.get("content")) and t_first is None:
                    t_first = time.time()
    t_end = time.time()
    print(END)
    return t0, t_first or t_end, t_end, usage


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--model", help="served model name (default: the first one the server lists)")
    ap.add_argument("-q", "--question", default=DEFAULT_Q)
    ap.add_argument("--context", help="text file put into the system prompt (shared prefix)")
    ap.add_argument("-n", "--repeat", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--think", action="store_true")
    a = ap.parse_args()
    model = a.model or json.loads(get(a.url + "/v1/models"))["data"][0]["id"]
    system = "You are a precise senior engineer."
    if a.context:
        system += "\n\n<context>\n" + open(a.context, errors="ignore").read() + "\n</context>"
    for i in range(a.repeat):
        acc0, dr0, st0 = spec_counters(a.url)
        print(f"{BOLD}=== модель {model}, запрос {i + 1}/{a.repeat} ==={END}")
        t0, t1, t2, u = run(a.url, model, [{"role": "system", "content": system},
                                          {"role": "user", "content": a.question}], a.max_tokens, a.think)
        acc1, dr1, st1 = spec_counters(a.url)
        out = u.get("completion_tokens", 0)
        dec = out / (t2 - t1) if t2 > t1 and out > 1 else 0
        print(f"{BOLD}Промпт:{END} {u.get('prompt_tokens', '?')} токенов   "
              f"{BOLD}первый токен через:{END} {t1 - t0:.2f} с   "
              f"{BOLD}ответ:{END} {out} токенов за {t2 - t1:.1f} с = {BOLD}{dec:.0f} ток/с{END}")
        if st1 > st0:
            print(f"{BOLD}Спекуляция:{END} принято {acc1 - acc0:.0f} из {dr1 - dr0:.0f} угаданных токенов "
                  f"({(acc1 - acc0) / (dr1 - dr0):.0%}), в среднем {1 + (acc1 - acc0) / (st1 - st0):.2f} токена за проход модели")
        print()


if __name__ == "__main__":
    main()
