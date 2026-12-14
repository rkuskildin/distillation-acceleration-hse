#!/usr/bin/env python3
"""Re-tokenize the HW3 quality texts (hw3/data/quality_chunks.jsonl, Qwen3.8 token ids) for the
DeepSeek-R1-Distill tokenizer, so kl_eval.py can compare DeepSeek configs on the same text."""
import json, sys
from pathlib import Path
from transformers import AutoTokenizer

N = 1800
src, out = Path.home() / "hw3/data/quality_chunks.jsonl", Path(sys.argv[1])
qtok = AutoTokenizer.from_pretrained(str(Path.home() / "models/qwen38-fp8"))
dtok = AutoTokenizer.from_pretrained(str(Path.home() / "models/ds32-fp8"))
with out.open("w") as f:
    for line in src.open():
        c = json.loads(line)
        ids = dtok(qtok.decode(c["ids"]), add_special_tokens=False)["input_ids"]
        if len(ids) >= N:  # the same text gives a different number of tokens; equal length is needed to stack
            f.write(json.dumps({"source": c["source"], "ids": ids[:N]}) + "\n")
print("written", out)
