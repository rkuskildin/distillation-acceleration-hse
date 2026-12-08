#!/usr/bin/env python3
"""Token-level quality of a served model against the BF16 reference.

Task benchmarks (GSM8K, IFEval) on a few hundred questions have confidence
intervals of +-3-4 points, too wide to see the effect of FP8 vs FP4 weights.
A much more sensitive check is to compare the model's next-token
distribution with the BF16 model token by token on the same text
(64 chunks x 2048 tokens = 131k positions, quality_chunks.jsonl).

`collect`: ask the running vLLM server for prompt_logprobs (top-20 + the
actual token) for every chunk and save them.
`compare`: metrics of a config against the reference:
    ppl        - perplexity of the text (from the actual-token logprobs)
    ppl_ratio  - ppl / ppl_ref (1.00 = same quality)
    top1_agree - share of positions where the most likely token equals the
                 reference's most likely token
    mean_abs_dlogp - mean |logp(x_t) - logp_ref(x_t)| on the actual tokens
Each is reported for all text and separately for code and web text.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
from pathlib import Path

import numpy as np
import requests


def one(url: str, model: str, ids: list[int]):
    r = requests.post(url, json={"model": model, "prompt": ids, "max_tokens": 1, "temperature": 0,
                                 "prompt_logprobs": 20}, timeout=900)
    r.raise_for_status()
    plp = r.json()["choices"][0]["prompt_logprobs"]
    act, top1 = [], []
    for t in range(1, len(ids)):
        d = plp[t]
        act.append(d[str(ids[t])]["logprob"])
        top1.append(int(min(d.items(), key=lambda kv: kv[1]["rank"])[0]))
    return np.array(act, np.float32), np.array(top1, np.int32)


def collect(args):
    chunks = [json.loads(l) for l in args.chunks.open()]
    with cf.ThreadPoolExecutor(args.workers) as ex:
        res = list(ex.map(lambda c: one(args.url, args.model, c["ids"]), chunks))
    np.savez(args.out, act=np.stack([r[0] for r in res]), top1=np.stack([r[1] for r in res]),
             source=np.array([c["source"] for c in chunks]))
    print(f"saved {args.out}")


def metrics(z, ref, mask):
    act, ract = z["act"][mask], ref["act"][mask]
    ppl, rppl = math.exp(-act.mean()), math.exp(-ract.mean())
    return {"ppl": round(ppl, 4), "ppl_ratio": round(ppl / rppl, 4),
            "top1_agree": round(float((z["top1"][mask] == ref["top1"][mask]).mean()), 4),
            "mean_abs_dlogp": round(float(np.abs(act - ract).mean()), 4)}


def compare(args):
    ref = np.load(args.ref)
    out = {}
    for f in args.files:
        z = np.load(f)
        name = Path(f).stem
        out[name] = {"all": metrics(z, ref, np.ones(len(z["act"]), bool))}
        for s in ("code", "web"):
            out[name][s] = metrics(z, ref, z["source"] == s)
    print(json.dumps(out, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--url", default="http://127.0.0.1:8090/v1/completions")
    c.add_argument("--model", required=True)
    c.add_argument("--chunks", type=Path, default=Path("data/quality_chunks.jsonl"))
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--workers", type=int, default=4)
    m = sub.add_parser("compare")
    m.add_argument("--ref", required=True)
    m.add_argument("--json")
    m.add_argument("files", nargs="+")
    args = ap.parse_args()
    collect(args) if args.cmd == "collect" else compare(args)


if __name__ == "__main__":
    main()
