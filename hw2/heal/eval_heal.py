#!/usr/bin/env python3
"""Step 4 of healing: evaluate healed vs unhealed pruned models.

Same metrics and commands as ../eval_models.py (WikiText-2 test PPL 40x512,
HellaSwag 400 tasks, llama-bench p512/tg128 x3), but:
  * llama.cpp rebuilt for the RTX PRO 5000 Blackwell (48 GB), so every model
    fits on the GPU (-ngl 99) and the speed numbers are NOT comparable with
    the RTX 3060 numbers of HW2 - only with each other;
  * a model can be given a LoRA adapter (GGUF, from convert_lora_to_gguf.py)
    that llama.cpp applies on top of the quantized weights at run time.

Reference models are re-measured with this build, so all rows of the table
come from the same binary and GPU.

Run from ~/hw2 (data/ paths):  python ~/heal/eval_heal.py --out ~/heal/results/eval_heal.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

HOME = Path.home()
BIN = HOME / "llama.cpp/build-bw/bin"
M = HOME / "models/qwen38"
LORA = HOME / "heal/results/lora_kd"

CONFIGS = [
    {"name": "q4_base", "model": M / "Qwen3.8-27B-UD-Q4_K_M.gguf"},
    {"name": "iq3_base", "model": M / "Qwen3.8-27B-UD-IQ3_XXS.gguf"},
    {"name": "q4_prune20", "model": M / "pruned/q4_prune20.gguf"},
    {"name": "q4_prune20_kd", "model": M / "pruned/q4_prune20.gguf", "lora": LORA / "adapter.gguf"},
]


def run(cmd) -> str:
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    return p.stdout + p.stderr


def lora_args(cfg):
    return ["--lora", cfg["lora"]] if cfg.get("lora") else []


def ppl(cfg):
    log = run([BIN / "llama-perplexity", "-m", cfg["model"], *lora_args(cfg), "-f", "data/wiki.test.raw",
               "-c", "512", "--chunks", "40", "-ngl", "99"])
    m = re.search(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)", log)
    return (float(m.group(1)), float(m.group(2))) if m else (float("nan"), float("nan"))


def hellaswag(cfg, tasks):
    log = run([BIN / "llama-perplexity", "-m", cfg["model"], *lora_args(cfg), "-f", "data/hellaswag_val_full.txt",
               "--hellaswag", "--hellaswag-tasks", tasks, "-c", "512", "-ngl", "99"])
    rows = re.findall(r"(?:^|\s)(\d+)\t\s*([0-9.]+)%\t\[", log)
    return float(rows[-1][1]) if rows else float("nan")


def bench(cfg):
    # llama-bench has no --lora option: the adapter's cost is measured by bbench()
    out = run([BIN / "llama-bench", "-m", cfg["model"], "-ngl", "99", "-p", "512", "-n", "128",
               "-r", "3", "-o", "jsonl"])
    res = {}
    for line in out.splitlines():
        if line.startswith("{"):
            d = json.loads(line)
            k = "prefill_tok_s" if d["n_prompt"] else "decode_tok_s"
            res[k], res[k + "_sd"] = round(d["avg_ts"], 2), round(d["stddev_ts"], 2)
    return res


def bbench(cfg):
    """Decode/prefill speed with the adapter applied (llama-bench cannot load a LoRA).
    Run for every config, so the adapter's cost is a like-for-like comparison."""
    log = run([BIN / "llama-batched-bench", "-m", cfg["model"], *lora_args(cfg), "-ngl", "99", "-c", "2048",
               "-npp", "512", "-ntg", "128", "-npl", "1", "--output-format", "jsonl"])
    for line in log.splitlines():
        if line.startswith("{"):
            d = json.loads(line)
            return {"bb_prefill_tok_s": round(d["speed_pp"], 2), "bb_decode_tok_s": round(d["speed_tg"], 2)}
    return {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hellaswag-tasks", type=int, default=400)
    ap.add_argument("--only", default="")
    ap.add_argument("--extra-lora", nargs="*", default=[], help="name=path.gguf, more adapters on q4_prune20")
    args = ap.parse_args()
    cfgs = CONFIGS + [{"name": n, "model": M / "pruned/q4_prune20.gguf", "lora": Path(p)}
                      for n, p in (x.split("=", 1) for x in args.extra_lora)]
    only = set(filter(None, args.only.split(",")))
    done = {json.loads(l)["name"] for l in args.out.read_text().splitlines()} if args.out.exists() else set()
    for cfg in cfgs:
        if cfg["name"] in done or (only and cfg["name"] not in only):
            continue
        rec = {"name": cfg["name"], "model": cfg["model"].name, "lora": str(cfg.get("lora") or "")}
        rec["ppl"], rec["ppl_err"] = ppl(cfg)
        print(cfg["name"], "PPL", rec["ppl"], flush=True)
        rec["hellaswag"] = hellaswag(cfg, args.hellaswag_tasks)
        print(cfg["name"], "HellaSwag", rec["hellaswag"], flush=True)
        if not cfg.get("lora"):
            rec.update(bench(cfg))
        rec.update(bbench(cfg))
        print(json.dumps(rec), flush=True)
        with args.out.open("a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
