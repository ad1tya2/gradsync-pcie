"""Ladder table from one job: every rung of the project at one model size, same node, rotated rounds.

    python -m train.analyze_ladder <jobdir> [--out ladder.md]

Reads <jobdir>/runs/<model>_<cfg>_r<N>.json (slurm/ladder.sbatch). Step time = bench/steady.py's steady
definition (first step of each window dropped, slowest rank, median window), mean over rounds; Δ vs the model's
reference rung (stock DDP at 350M, stock FSDP2 at 774M) and vs the previous rung; paired per round.
"""
import argparse
import glob
import json
import os
import re
import statistics
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from bench.steady import steady_ms  # noqa: E402

LADDER = {
    "350M": [
        ("ddp_stock", "DDP, stock PyTorch (fp32 all-reduce)"),
        ("ddp_fp16", "DDP + fp16 compression hook"),
        ("ddp_best", "DDP best: fp16 100 MB + tail_split + NCCL CTAs 4/32"),
        ("z2", "ZeRO-2 (FSDP2, fp16 RS/AG, prefetch 2)"),
        ("z2_ts_sep", "ZeRO-2 + tail_split, head on own communicator"),
        ("dz", "dz: replicas + int8 weight-delta all-gather"),
        ("dz4", "dz with int4 weight deltas"),
        ("g8", "dz + int8 gradient reduce-scatter"),
        ("g8b4", "dz int4 deltas + int8 gradients"),
    ],
    "774M": [
        ("fsdp_stock", "FSDP2 default (ZeRO-3, fp32 comm); DDP does not fit"),
        ("z2", "ZeRO-2 (FSDP2, fp16 RS/AG, prefetch 2)"),
        ("dz", "dz: replicas + int8 weight-delta all-gather"),
        ("dz4", "dz with int4 weight deltas"),
        ("g8", "dz + int8 gradient reduce-scatter"),
        ("g8b4", "dz int4 deltas + int8 gradients"),
    ],
}


def load(jobdir):
    runs = {}
    for p in glob.glob(os.path.join(jobdir, "runs", "*_r*.json")):
        m = re.match(r"(\d+M)_(.+)_r(\d+)\.json$", os.path.basename(p))
        if not m:
            continue
        with open(p) as f:
            d = json.load(f)
        if d.get("status") != "ok":
            continue
        mem = max((r.get("max_mem_reserved_gb") or 0) for r in d["ranks"])
        runs.setdefault((m.group(1), m.group(2)), {})[int(m.group(3))] = {
            "ms": steady_ms(d), "mem": mem, "tok": d["derived"]["tokens_per_step"],
            "skipped": d["derived"].get("grad_scaler", {}).get("skipped_steps")}
    return runs


def pct(a, b):
    return (a / b - 1) * 100


def render(runs, model):
    rungs = [(c, t) for c, t in LADDER[model] if (model, c) in runs]
    if not rungs:
        return f"## {model}\n\nno runs\n"
    ref = rungs[0][0]
    L = [f"## {model}", "",
         f"| rung | config | rounds | step ms (mean [min, max]) | tokens/s | Δ vs {ref} (paired median) "
         "| Δ vs previous rung (paired median) | mem GB |", "|---|---|---|---|---|---|---|---|"]
    prev = None
    for c, title in rungs:
        rr = runs[(model, c)]
        ms = [v["ms"] for v in rr.values()]
        mean = statistics.mean(ms)

        def paired(other):
            if other is None or (model, other) not in runs:
                return ""
            o = runs[(model, other)]
            d = [pct(rr[k]["ms"], o[k]["ms"]) for k in rr if k in o]
            return f"{statistics.median(d):+.1f}% [{min(d):+.1f}, {max(d):+.1f}]" if d else ""
        tok = next(iter(rr.values()))["tok"]
        L.append(f"| {title} | `{c}` | {len(ms)} | {mean:.1f} [{min(ms):.1f}, {max(ms):.1f}] | {tok / mean * 1e3:,.0f} "
                 f"| {'—' if c == ref else paired(ref)} | {paired(prev) if prev else '—'} "
                 f"| {max(v['mem'] for v in rr.values()):.2f} |")
        prev = c
    return "\n".join(L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("jobdir")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    runs = load(a.jobdir)
    md = "\n".join(render(runs, m) for m in LADDER)
    print(md)
    if a.out:
        with open(a.out, "w", newline="\n") as f:
            f.write(md)


if __name__ == "__main__":
    main()
