#!/usr/bin/env python3
"""Step 3 of healing: LoRA knowledge distillation of the pruned student.

Student : Qwen3.8-27B without 20 layers (build_student.py), BF16, frozen.
Trained : LoRA adapters on all big linear layers of the kept blocks
          (attention / Gated-DeltaNet projections and the MLP).
Teacher : the full model; its top-K next-token distributions were collected
          beforehand (teacher_logits.py), so the teacher does not have to
          sit in GPU memory during training.

Loss per position t (predicting token t+1):
    KD = - sum_{j in topK} q_j * log p_student(j)       q = teacher top-K, renormalised
    CE = - log p_student(x_{t+1})                        ordinary LM loss
    L  = (1 - alpha) * KD + alpha * CE
KD with the renormalised top-K is the cross-entropy part of KL(q || p): it
differs from KL only by the teacher entropy, a constant for the student.

The vocabulary is 248k tokens, so logits for 1024 positions take 1 GB in
fp32. The loss is therefore computed in chunks of positions with activation
checkpointing (`chunked_loss`), so the full logits tensor never exists.

Hyperparameters are the argparse defaults below; every run writes its
arguments, a training log (JSONL) and the adapter to --out.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj",                # full attention
           "in_proj_qkv", "in_proj_z", "out_proj",                 # Gated-DeltaNet
           "gate_proj", "up_proj", "down_proj"]                    # MLP


def load_shards(d: Path):
    ids, tid, tlp = [], [], []
    for f in sorted(d.glob("shard_*.npz")):
        z = np.load(f)
        ids.append(z["ids"]); tid.append(z["top_id"]); tlp.append(z["top_lp"])
    return np.concatenate(ids), np.concatenate(tid), np.concatenate(tlp)


def chunk_loss(h, head_w, tgt, t_id, t_lp, alpha):
    """Loss for a chunk of positions. h: [c, d] hidden, tgt: [c], t_id/t_lp: [c, K]."""
    logp = F.log_softmax((h @ head_w.T).float(), dim=-1)              # [c, V]
    q = torch.softmax(t_lp.float(), dim=-1)                           # renormalised teacher top-K
    kd = -(q * logp.gather(1, t_id.long())).sum(-1)                   # [c]
    ce = -logp.gather(1, tgt[:, None].long()).squeeze(1)              # [c]
    return torch.stack([((1 - alpha) * kd + alpha * ce).sum(), kd.sum(), ce.sum()])


def chunked_loss(h, head_w, tgt, t_id, t_lp, alpha, chunk=256):
    tot = torch.zeros(3, device=h.device)
    for s in range(0, h.shape[0], chunk):
        e = s + chunk
        tot = tot + checkpoint(chunk_loss, h[s:e], head_w, tgt[s:e], t_id[s:e], t_lp[s:e], alpha,
                               use_reentrant=False)
    return tot / h.shape[0]


def forward_loss(model, head_w, ids, t_id, t_lp, alpha):
    """ids: [B, L]; teacher arrays: [B, L-1, K]. Returns (loss, kd, ce) averaged over tokens."""
    out = model.base_model.model.model(input_ids=ids)                 # decoder only, no lm_head
    h = out.last_hidden_state[:, :-1]                                 # predict t+1
    B, L1, D = h.shape
    return chunked_loss(h.reshape(B * L1, D), head_w, ids[:, 1:].reshape(-1),
                        t_id.reshape(B * L1, -1), t_lp.reshape(B * L1, -1), alpha)


@torch.no_grad()
def evaluate(model, head_w, data, alpha, dev, n=None):
    model.eval()
    ids, tid, tlp = data
    n = len(ids) if n is None else min(n, len(ids))
    acc = torch.zeros(3, device=dev)
    for i in range(n):
        acc += forward_loss(model, head_w, torch.from_numpy(ids[i:i + 1]).to(dev),
                            torch.from_numpy(tid[i:i + 1]).to(dev), torch.from_numpy(tlp[i:i + 1]).to(dev), alpha)
    model.train()
    loss, kd, ce = (acc / n).tolist()
    return {"loss": loss, "kd": kd, "ce": ce, "ppl": math.exp(ce)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--student", type=Path, required=True)
    ap.add_argument("--train", type=Path, default=Path("data/teacher"))
    ap.add_argument("--val", type=Path, default=Path("data/teacher_val"))
    ap.add_argument("--out", type=Path, default=Path("results/lora_kd"))
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--micro-batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16, help="sequences per optimizer step")
    ap.add_argument("--alpha", type=float, default=0.1, help="weight of plain CE in the loss")
    ap.add_argument("--max-steps", type=int, default=0, help="0 = one epoch")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--val-n", type=int, default=0, help="0 = all validation sequences")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "args.json").write_text(json.dumps(vars(args), indent=1, default=str))
    torch.manual_seed(args.seed)
    dev = "cuda"

    model = AutoModelForCausalLM.from_pretrained(args.student, dtype=torch.bfloat16, device_map=dev)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.lora_alpha, lora_dropout=0.0,
                                             target_modules=TARGETS, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    head_w = model.base_model.model.lm_head.weight                    # frozen

    train, val = load_shards(args.train), load_shards(args.val)
    n_seq = len(train[0])
    steps = args.max_steps or n_seq // (args.micro_batch * args.grad_accum)
    print(f"train {n_seq} seq, val {len(val[0])} seq, {steps} steps", flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    order = np.random.default_rng(args.seed).permutation(n_seq)
    log = (args.out / "train_log.jsonl").open("a")

    rec = {"step": 0, "val": evaluate(model, head_w, val, args.alpha, dev, args.val_n or None)}
    print(rec, flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
    t0, seen, pos = time.time(), 0, 0
    model.train()
    for step in range(1, steps + 1):
        acc = torch.zeros(3, device=dev)
        for _ in range(args.grad_accum // args.micro_batch):
            b = order[pos:pos + args.micro_batch]; pos += args.micro_batch
            ids = torch.from_numpy(train[0][b]).to(dev)
            l = forward_loss(model, head_w, ids, torch.from_numpy(train[1][b]).to(dev),
                             torch.from_numpy(train[2][b]).to(dev), args.alpha)
            (l[0] * args.micro_batch / args.grad_accum).backward()
            acc += l.detach() * args.micro_batch / args.grad_accum
            seen += ids.numel()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        loss, kd, ce = acc.tolist()
        rec = {"step": step, "loss": loss, "kd": kd, "ce": ce, "grad_norm": float(gn),
               "lr": sched.get_last_lr()[0], "tokens": seen, "tok_s": seen / (time.time() - t0),
               "min": (time.time() - t0) / 60}
        if step % args.eval_every == 0 or step == steps:
            rec["val"] = evaluate(model, head_w, val, args.alpha, dev, args.val_n or None)
        print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        if step % args.save_every == 0 or step == steps:
            model.save_pretrained(args.out / ("adapter" if step == steps else f"ckpt_{step:05d}"))


if __name__ == "__main__":
    main()
