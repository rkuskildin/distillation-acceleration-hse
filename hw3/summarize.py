#!/usr/bin/env python3
"""Collect results/<config>/ of every run into one table (results/summary.json + markdown).

Per config:
  memory   - weights GiB, KV-cache capacity (tokens) and how many 64k-token
             requests fit at once (as reported by vLLM), GPU memory used
  quality  - GSM8K (flexible / strict), IFEval (prompt / instruction level,
             strict), token-level metrics against BF16 (kl_eval.py)
  speed    - for every concurrency level: TTFT p50/p90, TTFT of the first
             (cold) request and of the rest (warm: shared prefix cached) when
             per-request data was saved, TPOT p50/p90, output tok/s,
             MTP acceptance length
"""
from __future__ import annotations

import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

R = Path(__file__).parent / "results"
REF = R / "bf16_offload" / "tokens.npz"


def memory(d: Path) -> dict:
    t = (d / "memory.txt").read_text() if (d / "memory.txt").exists() else ""
    out = {}
    if m := re.search(r"Model loading took ([0-9.]+) GiB", t):
        out["weights_GiB"] = float(m.group(1))
    if m := re.search(r"Available KV cache memory: ([0-9.]+) GiB", t):
        out["kv_GiB"] = float(m.group(1))
    if m := re.search(r"GPU KV cache size: ([0-9,]+) tokens", t):
        out["kv_tokens"] = int(m.group(1).replace(",", ""))
    if m := re.search(r"Maximum concurrency for ([0-9,]+) tokens per request: ([0-9.]+)x", t):
        out["max_conc_ctx"], out["max_conc"] = int(m.group(1).replace(",", "")), float(m.group(2))
    if m := re.search(r"^(\d+) MiB, (\d+) MiB", t, re.M):
        out["gpu_used_MiB"] = int(m.group(1))
    return out


def lm_eval(d: Path) -> dict:
    out = {}
    for f in sorted((d / "lm_eval").rglob("results_*.json")):
        res = json.loads(f.read_text())["results"]
        if "gsm8k" in res:
            g = res["gsm8k"]
            out["gsm8k_flex"] = g["exact_match,flexible-extract"]
            out["gsm8k_flex_se"] = g["exact_match_stderr,flexible-extract"]
            out["gsm8k_strict"] = g["exact_match,strict-match"]
        if "ifeval" in res:
            i = res["ifeval"]
            out["ifeval_prompt_strict"] = i["prompt_level_strict_acc,none"]
            out["ifeval_prompt_strict_se"] = i["prompt_level_strict_acc_stderr,none"]
            out["ifeval_inst_strict"] = i["inst_level_strict_acc,none"]
    return out


def bench(d: Path) -> dict:
    out = {}
    for f in sorted(d.glob("bench_c*.json")):
        b = json.loads(f.read_text())
        c = int(b["max_concurrency"])
        row = {k: round(b[k], 1) for k in ("p50_ttft_ms", "p90_ttft_ms", "p50_tpot_ms", "p90_tpot_ms",
                                           "output_throughput", "p50_e2el_ms") if k in b}
        row["mean_out_tokens"] = round(b["total_output_tokens"] / b["completed"])
        row["accept_len"] = round(b["spec_decode_acceptance_length"], 2) if b.get("spec_decode_acceptance_length") else None
        if c == 1 and b.get("ttfts"):
            row["ttft_cold_ms"] = round(b["ttfts"][0] * 1000)
            row["ttft_warm_ms_median"] = round(statistics.median(b["ttfts"][1:]) * 1000)
        out[c] = row
    return out


def main():
    summary = {}
    for d in sorted(p for p in R.iterdir() if p.is_dir()):
        summary[d.name] = {"memory": memory(d), "quality": lm_eval(d), "bench": bench(d)}
    # token-level quality against the BF16 reference (kl_eval.py compare, one config at a time)
    if REF.exists():
        for d in sorted(R.iterdir()):
            if (d / "tokens.npz").exists():
                p = subprocess.run([sys.executable, str(Path(__file__).parent / "kl_eval.py"), "compare", "--ref",
                                    str(REF), str(d / "tokens.npz")], check=True, capture_output=True, text=True)
                summary[d.name]["token_quality"] = json.loads(p.stdout)["tokens"]
    (R / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
