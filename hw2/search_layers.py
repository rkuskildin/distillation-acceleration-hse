#!/usr/bin/env python3
"""Choose which layers to prune: iterative greedy search by calibration perplexity.

Idea (close to SLEB, Song et al. 2024, and to leave-one-out block importance):
the importance of a layer is how much the model gets worse when the layer is
removed. "Worse" = perplexity on a small *calibration* text that is disjoint
from the evaluation texts.

Algorithm
---------
    dropped = []
    round 1:  for every remaining layer i:
                  build model without dropped + [i]       (prune_gguf.prune)
                  score[i] = PPL(calibration)             (llama-perplexity)
              drop the `step` layers with the lowest score
    round r:  re-score only the `candidates` layers that looked least
              important in the previous round (saves time: important layers
              stay important), drop the next `step` lowest
    stop when len(dropped) == max_drop

Scoring is done on the IQ3_XXS file because it fits completely on the GPU
(~25 s per candidate). The resulting layer lists are then applied to the
Q4_K_M file; quantization of the remaining layers is unchanged by pruning, so
the ranking transfers (assumption, checked in the report by comparing PPL).

Every candidate evaluation is appended to a JSONL log, so the search can be
resumed and every number in the report can be traced.

Hyperparameters (defaults): step=4 layers per round, candidates=16,
max_drop=28, calibration = 12 chunks x 512 tokens of WikiText-2 *train*.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

from prune_gguf import prune

PPL_RE = re.compile(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)")


def perplexity(llama_bin: Path, model: Path, text: Path, chunks: int, ctx: int, ngl: int) -> tuple[float, float]:
    """Run llama-perplexity and return (PPL, standard error)."""
    cmd = [str(llama_bin / "llama-perplexity"), "-m", str(model), "-f", str(text),
           "-c", str(ctx), "--chunks", str(chunks), "-ngl", str(ngl)]
    out = subprocess.run(cmd, capture_output=True, text=True)
    m = PPL_RE.search(out.stdout + out.stderr)
    if not m:
        raise RuntimeError(f"perplexity failed for {model}:\n{(out.stdout + out.stderr)[-2000:]}")
    return float(m.group(1)), float(m.group(2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="model used for scoring (fits on GPU)")
    ap.add_argument("--calib", type=Path, required=True, help="calibration text")
    ap.add_argument("--llama-bin", type=Path, default=Path.home() / "llama.cpp/build/bin")
    ap.add_argument("--tmp", type=Path, default=Path.home() / "models/qwen38/pruned/_candidate.gguf")
    ap.add_argument("--log", type=Path, default=Path("results/search_log.jsonl"))
    ap.add_argument("--chunks", type=int, default=12)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--step", type=int, default=4)
    ap.add_argument("--candidates", type=int, default=16)
    ap.add_argument("--max-drop", type=int, default=28)
    ap.add_argument("--n-trunk", type=int, default=64)
    args = ap.parse_args()
    args.log.parent.mkdir(parents=True, exist_ok=True)

    # resume support: reuse evaluations already in the log
    done: dict[tuple[int, ...], float] = {}
    if args.log.exists():
        for line in args.log.read_text().splitlines():
            r = json.loads(line)
            done[tuple(r["dropped"])] = r["ppl"]

    def score(drop: list[int]) -> float:
        key = tuple(sorted(drop))
        if key in done:
            return done[key]
        t0 = time.time()
        prune(args.src, args.tmp, list(key), drop_mtp=False, quiet=True)
        ppl, err = perplexity(args.llama_bin, args.tmp, args.calib, args.chunks, args.ctx, ngl=99)
        rec = {"dropped": list(key), "n_dropped": len(key), "ppl": ppl, "err": err,
               "seconds": round(time.time() - t0, 1)}
        with args.log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        done[key] = ppl
        print(f"  drop {len(key):2d} | +{key[-1] if len(key) else '-'} ... ppl={ppl:.4f} ({rec['seconds']}s)", flush=True)
        return ppl

    dropped: list[int] = []
    base = score([])
    print(f"baseline calibration PPL = {base:.4f}")
    path = [{"n_dropped": 0, "dropped": [], "ppl": base}]
    ranking: list[int] = list(range(args.n_trunk))

    rnd = 0
    while len(dropped) < args.max_drop:
        rnd += 1
        remaining = [i for i in ranking if i not in dropped]
        pool = remaining if rnd == 1 else remaining[: args.candidates]
        print(f"round {rnd}: scoring {len(pool)} candidates, already dropped {len(dropped)}")
        scores = {i: score(dropped + [i]) for i in pool}
        # new ranking: scored candidates first (least important first), then the rest in old order
        ranking = sorted(pool, key=scores.get) + [i for i in remaining if i not in scores]
        take = ranking[: min(args.step, args.max_drop - len(dropped))]
        dropped = sorted(dropped + take)
        ppl = score(dropped)
        path.append({"n_dropped": len(dropped), "dropped": dropped, "ppl": ppl,
                     "round": rnd, "added": sorted(take),
                     "round_scores": {str(k): v for k, v in sorted(scores.items(), key=lambda kv: kv[1])}})
        print(f"round {rnd}: drop {sorted(take)} -> {len(dropped)} dropped, calibration PPL {ppl:.4f}")
        Path(args.log.parent / "search_path.json").write_text(json.dumps(path, indent=1))

    args.tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
