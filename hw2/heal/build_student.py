#!/usr/bin/env python3
"""Step 2 of healing: build the pruned BF16 student as a text-only HF model.

Takes the original BF16 checkpoint (Qwen3_5ForConditionalGeneration: text
model + vision tower + MTP head) and writes a text-only
Qwen3_5ForCausalLM checkpoint without the given trunk layers:

* `model.language_model.layers.{old}.*` -> `model.layers.{new}.*`
  for kept layers (same renumbering as prune_gguf.py, so the LoRA trained
  on this student maps 1:1 onto the pruned GGUF);
* embeddings, final norm and lm_head copied unchanged;
* vision tower and MTP head dropped (not needed for text training);
* config: text_config with num_hidden_layers and layer_types updated,
  so every kept layer keeps its type (linear vs full attention).

Tensors are streamed shard by shard (safetensors safe_open), so peak RAM is
one output shard (~4 GB), not the whole 55 GB model.

    python build_student.py SRC_DIR DST_DIR --drop-from ../results/search_path.json --k 20
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")
SHARD_BYTES = 4 * 1024**3


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--drop-from", type=Path, required=True, help="search_path.json from search_layers.py")
    ap.add_argument("--k", type=int, default=20, help="number of dropped layers (a point of the search path)")
    args = ap.parse_args()

    drop = next(p["dropped"] for p in json.loads(args.drop_from.read_text()) if p["n_dropped"] == args.k)
    cfg_full = json.loads((args.src / "config.json").read_text())
    tc = dict(cfg_full["text_config"])
    n = tc["num_hidden_layers"]
    keep = [i for i in range(n) if i not in set(drop)]
    remap = {old: new for new, old in enumerate(keep)}

    # ---- config ---------------------------------------------------------------
    tc["num_hidden_layers"] = len(keep)
    tc["layer_types"] = [tc["layer_types"][i] for i in keep]
    # mtp_num_hidden_layers stays as in the original: the MTP weights are not copied
    # (not trained), but llama.cpp's converter expects the key, and the pruned GGUF
    # keeps its MTP block, so block numbering of the LoRA GGUF matches it.
    tc["architectures"] = ["Qwen3_5ForCausalLM"]
    tc["model_type"] = "qwen3_5_text"
    tc["tie_word_embeddings"] = cfg_full.get("tie_word_embeddings", False)
    tc["pruning"] = {"dropped_layers": drop, "original_layers": n}
    args.dst.mkdir(parents=True, exist_ok=True)
    (args.dst / "config.json").write_text(json.dumps(tc, indent=2))
    for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
              "generation_config.json", "chat_template.jinja"):
        if (args.src / f).exists():
            shutil.copy(args.src / f, args.dst / f)

    # ---- tensors ----------------------------------------------------------------
    wmap = json.loads((args.src / "model.safetensors.index.json").read_text())["weight_map"]
    plan = {}  # new_name -> (file, old_name)
    for old_name, fname in wmap.items():
        m = LAYER_RE.match(old_name)
        if m:
            i = int(m.group(1))
            if i in remap:
                plan[f"model.layers.{remap[i]}.{m.group(2)}"] = (fname, old_name)
        elif old_name.startswith("model.language_model."):
            plan["model." + old_name[len("model.language_model."):]] = (fname, old_name)
        elif old_name == "lm_head.weight":
            plan[old_name] = (fname, old_name)
        # model.visual.*, mtp.* : dropped

    by_file: dict[str, list[tuple[str, str]]] = {}
    for new, (fname, old) in plan.items():
        by_file.setdefault(fname, []).append((new, old))

    out, size, idx, index = {}, 0, 0, {}

    def flush():
        nonlocal out, size, idx
        if out:
            name = f"model-{idx:05d}.safetensors"
            save_file(out, args.dst / name, metadata={"format": "pt"})
            index.update({k: name for k in out})
            print(f"  wrote {name}: {len(out)} tensors, {size / 1e9:.2f} GB", flush=True)
            out, size, idx = {}, 0, idx + 1

    for fname in sorted(by_file):
        with safe_open(args.src / fname, "pt") as f:
            for new, old in by_file[fname]:
                t = f.get_tensor(old)
                out[new] = t
                size += t.numel() * t.element_size()
                if size >= SHARD_BYTES:
                    flush()
    flush()
    total = sum((args.dst / f).stat().st_size for f in set(index.values()))
    (args.dst / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": dict(sorted(index.items()))}, indent=1))
    print(f"student: {n} -> {len(keep)} layers, dropped {drop}, {total / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
