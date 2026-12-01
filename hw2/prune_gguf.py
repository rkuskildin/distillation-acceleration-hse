#!/usr/bin/env python3
"""Structured depth pruning of a Qwen3.5/3.8-family GGUF model.

Removes whole decoder blocks (layers) from an already-quantized GGUF file and
writes a new, smaller GGUF that llama.cpp can load directly.

Why on the GGUF and not on the BF16 checkpoint
-----------------------------------------------
* The BF16 model (55 GB) fits neither in the 12 GB GPU nor in 30 GB of RAM.
* Copying quantized tensors byte-for-byte keeps the remaining layers
  *exactly* as in the baseline file. The only difference between baseline and
  pruned model is the set of removed layers, so the experiment isolates the
  effect of pruning from the effect of quantization.

Algorithm
---------
1. Read the GGUF header: number of trunk layers (block_count minus the MTP
   "next-n" layers) and the hybrid layout (every `full_attention_interval`-th
   layer is full attention, the rest are linear-attention / Gated-DeltaNet).
2. Build the list of kept trunk layers and an old->new index map
   (kept layers are renumbered 0..n_keep-1 so there are no holes).
3. The MTP layer (stored after the trunk, blk.64 for the 27B model) is either
   renumbered to sit right after the new trunk, or dropped with --drop-mtp.
4. Write an explicit per-layer `attention.recurrent_layers` bool array.
   Without it llama.cpp would re-derive layer types from the interval rule
   ((i+1) % 4 == 0 -> full attention), which is wrong as soon as an arbitrary
   subset of layers is removed. With it the kept layers keep their original
   type no matter where they end up.
5. Update block_count (and nextn_predict_layers if MTP is dropped), copy all
   other metadata unchanged, record the removed layers under `pruning.*` keys.
6. Copy tensors: skip tensors of removed blocks, rename `blk.{old}.` to
   `blk.{new}.` for the rest, write raw bytes unchanged.

Usage
-----
    python prune_gguf.py IN.gguf OUT.gguf --drop 13,14,15,16
    python prune_gguf.py IN.gguf OUT.gguf --drop-file layers.txt --drop-mtp
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import gguf  # from llama.cpp/gguf-py

BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")


def field_value(reader: gguf.GGUFReader, key: str):
    f = reader.fields.get(key)
    return None if f is None else f.contents()


def parse_drop(s: str | None, path: str | None) -> list[int]:
    text = (s or "") + "," + (Path(path).read_text() if path else "")
    return sorted({int(x) for x in re.split(r"[,\s]+", text) if x.strip()})


def prune(src: Path, dst: Path, drop: list[int], drop_mtp: bool, quiet: bool = False) -> dict:
    reader = gguf.GGUFReader(src, "r")
    arch = field_value(reader, "general.architecture")
    kv = lambda name: f"{arch}.{name}"

    # ---- 1. model layout ---------------------------------------------------
    n_block = int(field_value(reader, kv("block_count")))
    n_mtp = int(field_value(reader, kv("nextn_predict_layers")) or 0)
    n_trunk = n_block - n_mtp
    interval = int(field_value(reader, kv("full_attention_interval")) or 4)

    old_recurrent = field_value(reader, kv("attention.recurrent_layers"))
    if old_recurrent is None:
        # interval rule used by llama.cpp; MTP layers are never recurrent
        old_recurrent = [(i < n_trunk) and ((i + 1) % interval != 0) for i in range(n_block)]
    old_recurrent = [bool(x) for x in old_recurrent]

    bad = [i for i in drop if not 0 <= i < n_trunk]
    if bad:
        raise ValueError(f"layer indices out of trunk range 0..{n_trunk - 1}: {bad}")

    # ---- 2. old -> new index map for trunk layers --------------------------
    keep = [i for i in range(n_trunk) if i not in set(drop)]
    remap = {old: new for new, old in enumerate(keep)}

    # ---- 3. MTP layers go right after the new trunk (or are removed) -------
    new_mtp = 0 if drop_mtp else n_mtp
    if not drop_mtp:
        for k in range(n_mtp):
            remap[n_trunk + k] = len(keep) + k
    new_block = len(keep) + new_mtp

    # ---- 4. explicit per-layer type array ----------------------------------
    new_recurrent = [old_recurrent[i] for i in keep] + [False] * new_mtp

    # ---- 5. metadata -------------------------------------------------------
    overrides = {
        kv("block_count"): (new_block, gguf.GGUFValueType.UINT32, None),
        kv("nextn_predict_layers"): (new_mtp, gguf.GGUFValueType.UINT32, None),
    }
    writer = gguf.GGUFWriter(dst, arch=arch, endianess=reader.endianess)
    for field in reader.fields.values():
        # GGUFWriter writes these itself
        if field.name == "general.architecture" or field.name.startswith("GGUF."):
            continue
        if field.name == kv("attention.recurrent_layers"):
            continue  # rewritten below
        if field.name == kv("nextn_predict_layers") and n_mtp == 0:
            continue
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
        if field.name in overrides:
            value, val_type, sub_type = overrides[field.name]
        else:
            value = field.contents()
        writer.add_key_value(field.name, value, val_type, sub_type=sub_type)

    writer.add_array(kv("attention.recurrent_layers"), new_recurrent)
    # provenance, ignored by llama.cpp
    writer.add_string("pruning.method", "depth pruning (whole decoder blocks removed)")
    writer.add_array("pruning.dropped_layers", [int(i) for i in drop] or [-1])
    writer.add_uint32("pruning.original_trunk_layers", n_trunk)
    writer.add_bool("pruning.mtp_dropped", bool(drop_mtp and n_mtp))

    # ---- 6. tensors: skip removed blocks, renumber kept ones ---------------
    out_tensors = []
    for t in reader.tensors:
        m = BLK_RE.match(t.name)
        if m:
            old = int(m.group(1))
            if old not in remap:
                continue  # tensor of a removed layer
            name = f"blk.{remap[old]}.{m.group(2)}"
        else:
            name = t.name  # token_embd, output, output_norm
        out_tensors.append((name, t))

    for name, t in out_tensors:
        writer.add_tensor_info(name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for _, t in out_tensors:
        writer.write_tensor_data(t.data, tensor_endianess=reader.endianess)
    writer.close()

    stats = {
        "src": str(src),
        "dst": str(dst),
        "trunk_before": n_trunk,
        "trunk_after": len(keep),
        "dropped": drop,
        "dropped_full_attention": [i for i in drop if not old_recurrent[i]],
        "mtp_kept": new_mtp,
        "bytes_before": sum(int(t.n_bytes) for t in reader.tensors),
        "bytes_after": sum(int(t.n_bytes) for _, t in out_tensors),
    }
    if not quiet:
        print(
            f"{src.name}: {n_trunk} -> {len(keep)} layers "
            f"(dropped {len(drop)}, of them full-attention {len(stats['dropped_full_attention'])}), "
            f"MTP {n_mtp}->{new_mtp}, "
            f"{stats['bytes_before'] / 1e9:.2f} -> {stats['bytes_after'] / 1e9:.2f} GB",
            file=sys.stderr,
        )
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--drop", help="comma-separated trunk layer indices to remove (0-based)")
    ap.add_argument("--drop-file", help="file with layer indices to remove")
    ap.add_argument("--drop-mtp", action="store_true", help="also remove the MTP (next-n) layer")
    args = ap.parse_args()
    prune(args.src, args.dst, parse_drop(args.drop, args.drop_file), args.drop_mtp)


if __name__ == "__main__":
    main()
