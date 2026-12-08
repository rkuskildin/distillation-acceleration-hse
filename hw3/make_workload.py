#!/usr/bin/env python3
"""Build the evaluation texts of HW3 from real text, not random tokens.

1. Agent-like serving workload (for `vllm bench serve --dataset-name custom`).
   It mimics the measured traffic of the real agent on this machine
   (OpenWork/OpenCode on top of the vllm-fp8 service, 27 requests):
   mean prompt 29.1k tokens, mean answer 1.48k tokens, 63% of prompt tokens
   served from the prefix cache. Every request here is
       [shared prefix ~18k tokens: agent instructions + project docs]
       [own part ~10k tokens: one source file of llama.cpp]
       [task: review / explain / refactor / write tests]
   so ~64% of each prompt is a shared prefix, as in the real traffic.
   Prompts are rendered with the model's chat template here (thinking off)
   and sent as plain completions (--skip-chat-template), so every config
   gets byte-identical input. Real text matters: MTP acceptance and decode
   speed on random token ids would be meaningless.

2. Quality texts for the token-level comparison (kl_eval.py):
   32 chunks of C/C++ code + 32 chunks of FineWeb-Edu web text, 2048 tokens
   each, from files NOT used in the workload.

Sources: llama.cpp a4d4f2f (docs/*.md, src/*.cpp, ggml/src), FineWeb-Edu
sample-10BT shard 000 (documents after the 200 000th, not used in HW2).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

TASKS = [
    "Review this file as a senior engineer: list the three most serious problems (bugs, races, "
    "performance) with line references and a concrete fix for each.",
    "Explain what this file does for a new team member: main data structures, control flow, and how "
    "it connects to the rest of the project described in the context.",
    "Propose a refactoring of the largest function in this file. Show the new code and explain why it "
    "is safer or faster.",
    "Write unit tests (C++, any common framework) for the public functions of this file, covering edge "
    "cases. Output only code with short comments.",
]

SYSTEM = (
    "You are a coding agent working in the llama.cpp repository. Follow the project conventions from "
    "the documentation below. Be precise, cite file names and functions, and prefer concrete code over "
    "general advice.\n\n<project_documentation>\n"
)


def take_tokens(tok, text: str, n: int) -> str:
    ids = tok(text, add_special_tokens=False)["input_ids"][:n]
    return tok.decode(ids)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, default=Path.home() / "llama.cpp")
    ap.add_argument("--fineweb", type=Path,
                    default=Path.home() / "heal/data/fineweb/sample/10BT/000_00000.parquet")
    ap.add_argument("--tokenizer", default=str(Path.home() / "models/qwen38-fp8"))
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--prefix-tokens", type=int, default=18000)
    ap.add_argument("--own-tokens", type=int, default=10000)
    ap.add_argument("--n-requests", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--n-chunks", type=int, default=32, help="per source (code, web)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    rng = random.Random(0)

    # ---- 1. serving workload ----------------------------------------------------
    docs = sorted((args.repo / "docs").rglob("*.md"))
    prefix = SYSTEM + take_tokens(tok, "\n\n".join(p.read_text(errors="ignore") for p in docs),
                                  args.prefix_tokens) + "\n</project_documentation>\n"
    big = sorted(p for p in list((args.repo / "src").rglob("*.cpp")) + list((args.repo / "ggml/src").rglob("*.c*"))
                 if p.stat().st_size > 40_000)
    rng.shuffle(big)
    work_files, quality_files = big[: args.n_requests], big[args.n_requests:]
    with (args.out / "agent_workload.jsonl").open("w") as f:
        for i, p in enumerate(work_files):
            own = take_tokens(tok, p.read_text(errors="ignore"), args.own_tokens)
            user = f"File `{p.relative_to(args.repo)}`:\n```\n{own}\n```\n\nTask: {TASKS[i % len(TASKS)]}"
            prompt = tok.apply_chat_template(
                [{"role": "system", "content": prefix}, {"role": "user", "content": user}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            f.write(json.dumps({"prompt": prompt}) + "\n")
    n_pref = len(tok(prefix)["input_ids"])
    lens = [len(tok(json.loads(l)["prompt"])["input_ids"]) for l in (args.out / "agent_workload.jsonl").open()]
    print(f"workload: {len(lens)} requests, prompt {min(lens)}-{max(lens)} tokens "
          f"(mean {sum(lens) / len(lens):.0f}), shared prefix {n_pref} tokens")

    # ---- 2. quality texts ---------------------------------------------------------
    chunks = []
    code_ids = tok("\n\n".join(p.read_text(errors="ignore") for p in quality_files), add_special_tokens=False)["input_ids"]
    for k in range(args.n_chunks):
        piece = code_ids[k * args.chunk:(k + 1) * args.chunk]
        if len(piece) == args.chunk:
            chunks.append({"source": "code", "ids": piece})
    web, n_doc = [], 0
    for batch in pq.ParquetFile(args.fineweb).iter_batches(columns=["text"], batch_size=512):
        for text in batch.column(0).to_pylist():
            n_doc += 1
            if n_doc > 200_000:
                web.extend(tok(text, add_special_tokens=False)["input_ids"] + [tok.eos_token_id])
        if len(web) > args.n_chunks * args.chunk:
            break
    for k in range(args.n_chunks):
        chunks.append({"source": "web", "ids": web[k * args.chunk:(k + 1) * args.chunk]})
    with (args.out / "quality_chunks.jsonl").open("w") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    print(f"quality: {len(chunks)} chunks x {args.chunk} tokens")


if __name__ == "__main__":
    main()
