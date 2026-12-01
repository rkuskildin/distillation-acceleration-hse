#!/usr/bin/env python3
"""Evaluate baseline and pruned models under identical conditions.

For every model configuration:
  1. build the GGUF if it is a pruned variant (prune_gguf.prune on Q4_K_M,
     using the layer lists found by search_layers.py, or a naive baseline
     that removes one contiguous block of deep layers);
  2. GPU placement: binary search for the largest number of whole layers
     (-ngl) with which llama-bench still runs, then record the CUDA/CPU
     buffer sizes at that placement;
  3. quality:  - perplexity on WikiText-2 *test* (40 x 512 tokens, as in HW1;
                 calibration used *train*, so the texts are disjoint)
               - HellaSwag accuracy (400 random tasks, fixed seed inside
                 llama.cpp), an out-of-domain commonsense check;
  4. speed:    llama-bench, prompt 512 (prefill) and 128 generated tokens
               (decode), 3 repetitions, with the number of GPU layers from (2).

Results are appended to results/eval.jsonl (one line per model), so the run
can be interrupted and resumed.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

from prune_gguf import prune

HOME = Path.home()
BIN = HOME / "llama.cpp/build/bin"
MODELS = HOME / "models/qwen38"
Q4 = MODELS / "Qwen3.8-27B-UD-Q4_K_M.gguf"
IQ3 = MODELS / "Qwen3.8-27B-UD-IQ3_XXS.gguf"
N_TRUNK = 64


def run(cmd: list[str]) -> str:
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    return p.stdout + p.stderr


def bench_ok(model: Path, ngl: int) -> bool:
    """Quick llama-bench probe: does the model run with `ngl` layers on the GPU?"""
    out = run([BIN / "llama-bench", "-m", model, "-ngl", ngl, "-p", "512", "-n", "8",
               "-r", "1", "-o", "jsonl"])
    return sum(line.startswith("{") for line in out.splitlines()) == 2


def max_gpu_layers(model: Path, n_layers: int) -> int:
    """Largest number of whole layers that fits on the GPU (binary search).

    Placement is done by whole layers (-ngl), the classic llama.cpp offload,
    so that all models are placed by the same rule. (llama.cpp's automatic
    --fit may instead move individual tensors to the CPU; it is used only for
    the quality runs, where placement does not affect the numbers.)
    n_layers counts the repeating layers plus the output layer (+1).
    """
    if bench_ok(model, n_layers):
        return n_layers
    lo, hi = 0, n_layers  # lo works (CPU only), hi does not
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if bench_ok(model, mid):
            lo = mid
        else:
            hi = mid
    return lo


def mem_info(model: Path, ngl: int) -> dict:
    """GPU/CPU buffers allocated at the chosen placement (short verbose run)."""
    log = run([BIN / "llama-perplexity", "-m", model, "-f", "data/wiki.test.raw",
               "-c", "512", "--chunks", "1", "-ngl", ngl, "-v"])
    info = {}
    for kind in ("model", "KV", "RS", "compute"):
        vals = re.findall(rf"CUDA0 {kind} buffer size\s*=\s*([0-9.]+) MiB", log)
        if vals:
            info[f"cuda_{kind.lower()}_MiB"] = round(sum(float(v) for v in vals), 1)
    cpu = re.findall(r"CPU_Mapped model buffer size\s*=\s*([0-9.]+) MiB", log)
    if cpu:
        info["cpu_model_MiB"] = round(sum(float(v) for v in cpu), 1)
    return info


def ppl(model: Path) -> tuple[float, float]:
    # placement left to llama.cpp's automatic fit: it does not change the result
    log = run([BIN / "llama-perplexity", "-m", model, "-f", "data/wiki.test.raw",
               "-c", "512", "--chunks", "40"])
    m = re.search(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)", log)
    return (float(m.group(1)), float(m.group(2))) if m else (float("nan"), float("nan"))


def hellaswag(model: Path, tasks: int) -> float:
    log = run([BIN / "llama-perplexity", "-m", model, "-f", "data/hellaswag_val_full.txt",
               "--hellaswag", "--hellaswag-tasks", tasks, "-c", "512"])
    # running table "<task>\t<acc_norm>%\t[ci_low%, ci_high%]"; the last row is the final score
    rows = re.findall(r"(?:^|\s)(\d+)\t\s*([0-9.]+)%\t\[", log)
    return float(rows[-1][1]) if rows else float("nan")


def bench(model: Path, ngl: int) -> dict:
    out = run([BIN / "llama-bench", "-m", model, "-ngl", ngl, "-p", "512", "-n", "128",
               "-r", "3", "-o", "jsonl"])
    res = {}
    for line in out.splitlines():
        if line.startswith("{"):
            d = json.loads(line)
            key = "prefill_tok_s" if d["n_prompt"] else "decode_tok_s"
            res[key] = round(d["avg_ts"], 2)
            res[key + "_sd"] = round(d["stddev_ts"], 2)
    return res


def configs(path_file: Path, ks: list[int], naive_ks: list[int]) -> list[dict]:
    path = {p["n_dropped"]: p["dropped"] for p in json.loads(path_file.read_text())}
    out = [
        {"name": "q4_base", "src": Q4, "drop": None},
        {"name": "iq3_base", "src": IQ3, "drop": None},
    ]
    for k in ks:
        out.append({"name": f"q4_prune{k}", "src": Q4, "drop": path[k]})
    for k in naive_ks:
        # naive baseline: one contiguous block of deep layers, the last layer kept
        out.append({"name": f"q4_naive{k}", "src": Q4, "drop": list(range(N_TRUNK - 1 - k, N_TRUNK - 1))})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--path", type=Path, default=Path("results/search_path.json"))
    ap.add_argument("--ks", default="8,12,16,20,24,28")
    ap.add_argument("--naive-ks", default="16,24")
    ap.add_argument("--hellaswag-tasks", type=int, default=400)
    ap.add_argument("--out", type=Path, default=Path("results/eval.jsonl"))
    ap.add_argument("--only", default="", help="comma-separated config names to run")
    args = ap.parse_args()

    done = set()
    if args.out.exists():
        done = {json.loads(l)["name"] for l in args.out.read_text().splitlines()}
    ks = [int(x) for x in args.ks.split(",") if x]
    naive = [int(x) for x in args.naive_ks.split(",") if x]
    only = set(filter(None, args.only.split(",")))

    for cfg in configs(args.path, ks, naive):
        if cfg["name"] in done or (only and cfg["name"] not in only):
            continue
        model = cfg["src"]
        rec = {"name": cfg["name"], "dropped": cfg["drop"]}
        if cfg["drop"] is not None:
            model = MODELS / "pruned" / f"{cfg['name']}.gguf"
            if not model.exists():
                prune(cfg["src"], model, cfg["drop"], drop_mtp=False)
        rec["file_GB"] = round(model.stat().st_size / 1e9, 3)
        n_layers = N_TRUNK - len(cfg["drop"] or []) + 1  # repeating layers + output
        ngl = max_gpu_layers(model, n_layers)
        rec["gpu_layers"], rec["total_layers"] = ngl, n_layers
        rec.update(mem_info(model, ngl))
        print(f"[{cfg['name']}] {rec['file_GB']} GB, GPU layers {ngl}/{n_layers}", flush=True)
        rec["ppl"], rec["ppl_err"] = ppl(model)
        print(f"[{cfg['name']}] PPL {rec['ppl']}", flush=True)
        rec["hellaswag"] = hellaswag(model, args.hellaswag_tasks)
        print(f"[{cfg['name']}] HellaSwag {rec['hellaswag']}", flush=True)
        rec.update(bench(model, ngl))
        print(f"[{cfg['name']}] {rec}", flush=True)
        with args.out.open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")


if __name__ == "__main__":
    main()
