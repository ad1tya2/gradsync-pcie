"""Does a one-step gradient delay on the first layers cost loss by itself? Plain single-process training, no dz, no communication: the selected parameters
are updated with the previous step's gradient (zeros at the first delayed step, as in dz), everything
else with the current one. Same optimizer as the harness (AdamW, betas 0.9/0.95, wd 0.1 on matrices, constant lr,
no clipping), real FineWeb-Edu tokens.

    python bench/stale_probe.py --data /path/fineweb_edu_gpt2 --stale root,h.0 --steps 1505 --seed 1234 --out x.json

--stale: comma list of groups (root = wte/wpe/ln_f, h.i = block i), 'none', or 'all'. --warmup N: linear LR
warmup over N steps. --stale-from N: delay only from step N on. --precision fp32|fp16 (fp16 = autocast +
GradScaler; delayed grads are kept unscaled so loss-scale changes cannot leak into them).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train.model import CONFIGS, GPT, GPTConfig  # noqa: E402


def groups_of(model):
    g = {"root": [model.transformer.wte.weight, model.transformer.wpe.weight,
                  *model.transformer.ln_f.parameters()]}
    for i, b in enumerate(model.transformer.h):
        g[f"h.{i}"] = list(b.parameters())
    return g


def batches(data, batch, seq, rng):
    starts = rng.integers(0, len(data) - seq, batch)
    w = torch.from_numpy(np.stack([data[s:s + seq + 1] for s in starts]).astype(np.int64))
    return w[:, :-1], w[:, 1:]


def main(argv=None):
    p = argparse.ArgumentParser()
    a = p.add_argument
    a("--data", required=True)
    a("--model", default=None, choices=sorted(CONFIGS), help="preset (overrides --layers/--heads/--embd)")
    a("--accum", type=int, default=1, help="micro-batches of --batch per step")
    a("--layers", type=int, default=8)
    a("--heads", type=int, default=8)
    a("--embd", type=int, default=512)
    a("--seq", type=int, default=256)
    a("--batch", type=int, default=16)
    a("--steps", type=int, default=1505)
    a("--lr", type=float, default=3e-4)
    a("--warmup", type=int, default=0)
    a("--stale", default="none")
    a("--stale-from", type=int, default=0)
    a("--precision", default="fp32", choices=["fp32", "fp16"])
    a("--seed", type=int, default=1234)
    a("--val-batches", type=int, default=50)
    a("--val-every", type=int, default=250)
    a("--out", required=True)
    args = p.parse_args(argv)

    dev = torch.device("cuda")
    torch.manual_seed(args.seed)
    if args.model:
        c = CONFIGS[args.model]
        args.layers, args.heads, args.embd = c.n_layer, c.n_head, c.n_embd
    cfg = GPTConfig(n_layer=args.layers, n_head=args.heads, n_embd=args.embd, block_size=args.seq)
    model = GPT(cfg).to(dev)
    G = groups_of(model)
    names = [] if args.stale == "none" else (list(G) if args.stale == "all" else args.stale.split(","))
    stale = [t for n in names for t in G[n]]
    sid = {id(t) for t in stale}
    prev = {id(t): None for t in stale}

    decay = [t for t in model.parameters() if t.dim() >= 2]
    nodecay = [t for t in model.parameters() if t.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95))
    fp16 = args.precision == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)

    d = args.data
    train = np.memmap(os.path.join(d, "train.bin"), dtype=np.uint16, mode="r")
    val = np.memmap(os.path.join(d, "val.bin"), dtype=np.uint16, mode="r")
    rng = np.random.default_rng(args.seed)          # data order depends only on the seed (same for every variant)
    vrng = np.random.default_rng(0)
    vset = [batches(val, args.batch, args.seq, vrng) for _ in range(args.val_batches)]

    @torch.no_grad()
    def evaluate():
        model.eval()
        tot = 0.0
        for x, y in vset:
            with torch.autocast("cuda", torch.float16, enabled=fp16):
                tot += model(x.to(dev), y.to(dev))[1].item()
        model.train()
        return tot / len(vset)

    log, vals, skipped = [], [], 0
    t0 = time.time()
    for step in range(args.steps):
        lr = args.lr * min(1.0, (step + 1) / args.warmup) if args.warmup else args.lr
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        lsum = 0.0
        for _ in range(args.accum):
            x, y = batches(train, args.batch, args.seq, rng)
            with torch.autocast("cuda", torch.float16, enabled=fp16):
                loss = model(x.to(dev), y.to(dev))[1] / args.accum
            scaler.scale(loss).backward()
            lsum += loss.item()
        scaler.unscale_(opt)
        finite = all(torch.isfinite(t.grad).all() for t in model.parameters() if t.grad is not None)
        if stale and step >= args.stale_from and finite:
            for t in stale:
                cur = t.grad.detach().clone()
                if prev[id(t)] is None:
                    t.grad.zero_()                 # first delayed step: zero gradient (dz's mgrad starts at 0)
                else:
                    t.grad.copy_(prev[id(t)])
                prev[id(t)] = cur
        before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if fp16 and scaler.get_scale() < before:
            skipped += 1
        log.append(round(lsum, 4))
        if (step + 1) % args.val_every == 0 or step + 1 == args.steps:
            v = evaluate()
            vals.append([step + 1, round(v, 4)])
            print(f"[probe] {args.stale} seed {args.seed} step {step + 1} train20 {np.mean(log[-20:]):.4f} "
                  f"val {v:.4f} {time.time() - t0:.0f}s", flush=True)
        if not math.isfinite(lsum):
            break
    out = {"args": vars(args), "stale_tensors": len(stale), "stale_params": sum(t.numel() for t in stale),
           "params": model.num_params(), "loss": log, "val": vals, "skipped": skipped,
           "device": torch.cuda.get_device_name(), "torch": torch.__version__, "seconds": time.time() - t0}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="\n") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
