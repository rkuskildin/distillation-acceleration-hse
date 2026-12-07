#!/usr/bin/env python3
"""Step 1 of healing: collect the teacher's next-token distributions.

Teacher = the full 64-layer Qwen3.8-27B, served in FP8 by vLLM (the
`vllm-fp8` service, OpenAI-compatible API on 127.0.0.1:8082). For every
training sequence we send the token ids as the prompt and ask for
`prompt_logprobs=K`: vLLM returns, for every position, the K most likely
next tokens with their log-probabilities. Storing the full distribution
(vocab 248 320) would take ~1 MB per token, so only the top-K are kept;
this is the usual sparse / top-K knowledge distillation.

Data: FineWeb-Edu (sample-10BT, one parquet shard). Web text, deliberately
*not* Wikipedia and not HellaSwag, so that training does not overlap with
the evaluation sets (WikiText-2 test, HellaSwag val). Documents are joined
with the end-of-text token and cut into sequences of SEQ_LEN tokens.

Output (one .npz per shard of sequences, so the run can be resumed):
    ids    int32  [N, SEQ_LEN]        input tokens
    top_id int32  [N, SEQ_LEN-1, K]   teacher top-K tokens for position t+1
    top_lp float16[N, SEQ_LEN-1, K]   their log-probabilities (raw, T=1)
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import requests
from transformers import AutoTokenizer

URL = "http://127.0.0.1:8082/v1/completions"


def sequences(parquet: Path, tok, seq_len: int, n_seq: int, skip_docs: int):
    """Yield packed token sequences from the parquet's `text` column."""
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    buf: list[int] = []
    made = 0
    pf = pq.ParquetFile(parquet)
    doc_i = 0
    for batch in pf.iter_batches(columns=["text"], batch_size=256):
        for text in batch.column(0).to_pylist():
            doc_i += 1
            if doc_i <= skip_docs:
                continue
            buf.extend(tok(text, add_special_tokens=False)["input_ids"] + [eos])
            while len(buf) >= seq_len:
                yield buf[:seq_len]
                buf = buf[seq_len:]
                made += 1
                if made >= n_seq:
                    return


def teacher(ids: list[int], k: int) -> tuple[np.ndarray, np.ndarray]:
    r = requests.post(URL, json={"model": "qwen38-fp8", "prompt": ids, "max_tokens": 1,
                                 "prompt_logprobs": k, "temperature": 0}, timeout=600)
    r.raise_for_status()
    plp = r.json()["choices"][0]["prompt_logprobs"]  # [None, {tok: {logprob, rank}}, ...]
    L = len(ids)
    top_id = np.zeros((L - 1, k), np.int32)
    top_lp = np.full((L - 1, k), -1e4, np.float32)
    for t in range(1, L):
        # vLLM adds the actual token (any rank) to the top-K: keep only ranks 1..K
        items = sorted(((v["rank"], int(tid), v["logprob"]) for tid, v in plp[t].items()
                        if v["rank"] <= k))
        for j, (_, tid, lp) in enumerate(items[:k]):
            top_id[t - 1, j] = tid
            top_lp[t - 1, j] = lp
    return top_id, top_lp.astype(np.float16)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", type=Path, required=True)
    ap.add_argument("--tokenizer", default=str(Path.home() / "models/qwen38-fp8"))
    ap.add_argument("--out", type=Path, default=Path("data/teacher"))
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--n-seq", type=int, default=8192)
    ap.add_argument("--skip-docs", type=int, default=0, help="use a disjoint slice (validation set)")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--shard", type=int, default=256, help="sequences per output file")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    seqs = list(sequences(args.parquet, tok, args.seq_len, args.n_seq, args.skip_docs))
    print(f"{len(seqs)} sequences x {args.seq_len} tokens", flush=True)
    t0, done = time.time(), 0
    with cf.ThreadPoolExecutor(args.workers) as ex:
        for s0 in range(0, len(seqs), args.shard):
            path = args.out / f"shard_{s0 // args.shard:04d}.npz"
            chunk = seqs[s0:s0 + args.shard]
            if path.exists():
                done += len(chunk)
                continue
            res = list(ex.map(lambda ids: teacher(ids, args.k), chunk))
            np.savez(path, ids=np.array(chunk, np.int32),
                     top_id=np.stack([r[0] for r in res]), top_lp=np.stack([r[1] for r in res]))
            done += len(chunk)
            el = time.time() - t0
            print(f"{done}/{len(seqs)} seq, {done * args.seq_len / el:.0f} tok/s, {el / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
