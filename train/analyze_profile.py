"""Where in a training step is communication exposed? Reads the torch.profiler chrome traces that train.py writes with
--profile-dir (one per rank) and attributes per step:
  exposed comm   NCCL kernel time not overlapped by any compute kernel (copies do not hide it),
  GPU idle       no kernel and no copy running (CPU-bound or waiting on the host),
by collective (AllGather / ReduceScatter / AllReduce / ...), by phase of the launching CPU code (FSDP:: annotations,
optimizer, autograd backward, else forward/other) and by tenth of the step. Idle gaps are attributed to the kernel that
ends them ("waiting before X"). Per-kernel categories can overlap (two NCCL streams at once); totals are unions.

    python -m train.analyze_profile <profile_dir> [--out prof.json] [--md prof.md] [--top 15]

Runs on the compute node (traces stay on $SCR); only the small JSON/MD come back.
"""
import argparse
import bisect
import glob
import json
import os
import re
import statistics
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from bench.profile_step import _covered, _merge  # noqa: E402

COLL = re.compile(r"(AllGather|ReduceScatter|AllReduce|Broadcast|Reduce|SendRecv|Send|Recv|AllToAll)", re.I)
DECILES = 10


def collective(name):
    m = COLL.search(name)
    return m.group(1) if m else "nccl_other"


def phase_of(stack):
    """stack: names of the CPU ranges enclosing the launch, outermost first."""
    for n in reversed(stack):
        if n.startswith("FSDP::"):
            return n
    for n in stack:
        if n.startswith("Optimizer.") or "optimizer" in n.lower():
            return "optimizer"
    if any(n.startswith("autograd::engine::evaluate_function") for n in stack):
        return "backward"
    return "forward/other"


def subtract(a, b):
    """Parts of sorted disjoint intervals `a` not covered by sorted disjoint intervals `b`."""
    out, j = [], 0
    for s, e in a:
        cur = s
        while j < len(b) and b[j][1] <= cur:
            j += 1
        k = j
        while k < len(b) and b[k][0] < e:
            if b[k][0] > cur:
                out.append((cur, b[k][0]))
            cur = max(cur, b[k][1])
            k += 1
        if cur < e:
            out.append((cur, e))
    return out


def enclosing(ranges, queries):
    """ranges: properly nested (start, end, name) on one thread; queries: (ts, key). Returns {key: [names...]}."""
    ranges = sorted(ranges, key=lambda r: (r[0], -r[1]))
    queries = sorted(queries)
    out, stack, i = {}, [], 0
    for ts, key in queries:
        while i < len(ranges) and ranges[i][0] <= ts:
            while stack and stack[-1][1] < ranges[i][0]:
                stack.pop()
            stack.append(ranges[i])
            i += 1
        while stack and stack[-1][1] < ts:
            stack.pop()
        out[key] = [r[2] for r in stack if r[0] <= ts <= r[1]]
    return out


def interesting(name):
    return (name.startswith("FSDP::") or name.startswith("Optimizer.") or "optimizer" in name.lower()
            or name.startswith("autograd::engine::evaluate_function") or name.startswith("ProfilerStep#"))


def analyze_rank(path, top):
    with open(path) as f:
        ev = json.load(f)["traceEvents"]
    X = [e for e in ev if e.get("ph") == "X" and "dur" in e]
    gpu = [e for e in X if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    launches = {e["args"]["correlation"]: e for e in X
                if e.get("cat") in ("cuda_runtime", "cuda_driver") and "correlation" in e.get("args", {})}
    steps = sorted((float(e["ts"]), float(e["ts"]) + float(e["dur"]), e["name"])
                   for e in X if e.get("cat") == "user_annotation" and e["name"].startswith("ProfilerStep#"))
    if not gpu or not steps:
        return {"error": f"{path}: {len(gpu)} GPU events, {len(steps)} ProfilerStep ranges"}

    # launch site of each GPU event -> enclosing CPU ranges on the launching thread
    by_tid, queries = {}, {}
    for e in X:
        if e.get("cat") in ("cpu_op", "user_annotation") and interesting(e["name"]):
            by_tid.setdefault((e["pid"], e["tid"]), []).append((float(e["ts"]), float(e["ts"]) + float(e["dur"]),
                                                                 e["name"]))
    for k, g in enumerate(gpu):
        L = launches.get(g.get("args", {}).get("correlation"))
        if L is not None:
            queries.setdefault((L["pid"], L["tid"]), []).append((float(L["ts"]), k))
    stacks = {}
    for tid, q in queries.items():
        stacks.update(enclosing(by_tid.get(tid, []), q))
    step_starts = [s for s, _, _ in steps]

    rows = []
    for k, g in enumerate(gpu):
        L = launches.get(g.get("args", {}).get("correlation"))
        lts = float(L["ts"]) if L is not None else float(g["ts"])
        si = bisect.bisect_right(step_starts, lts) - 1
        if si < 0 or lts > steps[si][1]:
            continue
        name = g["name"]
        kind = "copy" if g["cat"] != "kernel" else ("nccl" if "nccl" in name.lower() else "compute")
        rows.append({"s": float(g["ts"]), "e": float(g["ts"]) + float(g["dur"]), "step": si, "kind": kind,
                     "coll": collective(name) if kind == "nccl" else None,
                     "phase": phase_of(stacks.get(k, [])), "name": name})

    per_step, by_coll, by_phase, idle_phase = [], {}, {}, {}
    dec_exp, dec_idle, segments = [0.0] * DECILES, [0.0] * DECILES, []
    nsteps = len(steps)
    for si in range(nsteps):
        rs = sorted((r for r in rows if r["step"] == si), key=lambda r: r["s"])
        if not rs:
            continue
        w0 = rs[0]["s"]
        nxt = [r["s"] for r in rows if r["step"] == si + 1]
        w1 = min(nxt) if nxt else max(r["e"] for r in rs)
        span = w1 - w0
        comp_m = _merge([(r["s"], r["e"]) for r in rs if r["kind"] == "compute"])
        nccl_m = _merge([(r["s"], r["e"]) for r in rs if r["kind"] == "nccl"])
        any_m = _merge([(r["s"], min(r["e"], w1)) for r in rs])
        meas = lambda m: sum(e - s for s, e in m)

        def add_dec(arr, s, e):
            for d in range(DECILES):
                a, b = w0 + span * d / DECILES, w0 + span * (d + 1) / DECILES
                arr[d] += max(0.0, min(e, b) - max(s, a))

        # exposed pieces of the NCCL union, attributed to the NCCL kernel with most overlap
        exposed_total = 0.0
        nccl_rows = [r for r in rs if r["kind"] == "nccl"]
        for piece in subtract(nccl_m, comp_m):
            exposed_total += piece[1] - piece[0]
            add_dec(dec_exp, *piece)
            owner = max(nccl_rows, key=lambda r: min(r["e"], piece[1]) - max(r["s"], piece[0]))
            segments.append({"step": si, "kind": "exposed_comm", "at_ms": (piece[0] - w0) / 1e3,
                             "at_frac": (piece[0] - w0) / span, "ms": (piece[1] - piece[0]) / 1e3,
                             "what": owner["coll"], "phase": owner["phase"]})
        for r in nccl_rows:  # per-kernel exposure (may double count concurrent NCCL streams)
            x = (r["e"] - r["s"]) - _covered(comp_m, r["s"], r["e"])
            by_coll[r["coll"]] = by_coll.get(r["coll"], 0.0) + x
            key = f'{r["coll"]} @ {r["phase"]}'
            by_phase[key] = by_phase.get(key, 0.0) + x
        # idle gaps, attributed to the event that ends them
        idle_total, prev = 0.0, w0
        for s, e in any_m + [(w1, w1)]:
            if s > prev:
                idle_total += s - prev
                add_dec(dec_idle, prev, s)
                after = next((r for r in rs if r["s"] >= s), None)
                what = (after["coll"] or after["kind"]) if after else "next step"
                ph = after["phase"] if after else "-"
                key = f"before {what} @ {ph}"
                idle_phase[key] = idle_phase.get(key, 0.0) + (s - prev)
                segments.append({"step": si, "kind": "gpu_idle", "at_ms": (prev - w0) / 1e3,
                                 "at_frac": (prev - w0) / span, "ms": (s - prev) / 1e3, "what": what, "phase": ph})
            prev = max(prev, e)
        per_step.append({"step": si, "span_ms": span / 1e3, "compute_busy_ms": meas(comp_m) / 1e3,
                         "nccl_busy_ms": meas(nccl_m) / 1e3, "exposed_comm_ms": exposed_total / 1e3,
                         "gpu_idle_ms": idle_total / 1e3})

    n = len(per_step)
    norm = lambda d: {k: v / 1e3 / n for k, v in sorted(d.items(), key=lambda kv: -kv[1])}
    segments.sort(key=lambda s: -s["ms"])
    return {
        "trace": os.path.basename(path), "steps": n,
        "per_step": per_step,
        "median": {k: statistics.median(p[k] for p in per_step) for k in per_step[0] if k != "step"},
        "exposed_by_collective_ms": norm(by_coll),
        "exposed_by_collective_phase_ms": norm(by_phase),
        "idle_by_next_event_ms": norm(idle_phase),
        "exposed_by_tenth_ms": [v / 1e3 / n for v in dec_exp],
        "idle_by_tenth_ms": [v / 1e3 / n for v in dec_idle],
        "top_segments": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}
                         for s in segments[:top]],
        "phases_seen": sorted({r["phase"] for r in rows}),
    }


def render(label, ranks):
    ok = [r for r in ranks if "error" not in r]
    med = lambda f: statistics.median(f(r) for r in ok)
    L = [f"### {label} ({len(ok)} ranks, {ok[0]['steps'] if ok else 0} profiled steps each; ms per step, median over ranks)",
         ""]
    if not ok:
        return "\n".join(L + [str(ranks)])
    L += ["| span | compute busy | NCCL busy | exposed comm | GPU idle |", "|---|---|---|---|---|",
          "| " + " | ".join(f"{med(lambda r: r['median'][k]):.1f}" for k in
                           ("span_ms", "compute_busy_ms", "nccl_busy_ms", "exposed_comm_ms", "gpu_idle_ms")) + " |", ""]
    for title, key in (("Exposed comm by collective @ phase", "exposed_by_collective_phase_ms"),
                       ("GPU idle by the event that ends it", "idle_by_next_event_ms")):
        keys = sorted({k for r in ok for k in r[key]}, key=lambda k: -med(lambda r: r[key].get(k, 0.0)))
        L += [f"{title}:", ""] + [f"- {k}: {med(lambda r: r[key].get(k, 0.0)):.2f}" for k in keys[:12]] + [""]
    for title, key in (("Exposed comm by tenth of step", "exposed_by_tenth_ms"), ("GPU idle by tenth", "idle_by_tenth_ms")):
        L.append(f"{title}: " + " ".join(f"{med(lambda r: r[key][d]):.1f}" for d in range(DECILES)))
    L += ["", "Largest segments (rank 0): " + "; ".join(
        f"{s['kind']} {s['ms']:.1f} ms at {s['at_frac']:.0%} ({s['what']} @ {s['phase']})"
        for s in ok[0]["top_segments"][:8]), ""]
    return "\n".join(L)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("profile_dir")
    p.add_argument("--out", default=None)
    p.add_argument("--md", default=None)
    p.add_argument("--label", default=None)
    p.add_argument("--top", type=int, default=15)
    a = p.parse_args(argv)
    paths = sorted(glob.glob(os.path.join(a.profile_dir, "rank*.pt.trace.json")))
    if not paths:
        sys.exit(f"no rank*.pt.trace.json in {a.profile_dir}")
    ranks = []
    for path in paths:
        try:
            ranks.append(analyze_rank(path, a.top))
        except Exception as ex:  # one broken trace should not hide the others
            ranks.append({"error": f"{path}: {type(ex).__name__}: {ex}"})
    label = a.label or os.path.basename(os.path.normpath(a.profile_dir))
    md = render(label, ranks)
    print(md)
    if a.out:
        with open(a.out, "w", newline="\n") as f:
            json.dump({"label": label, "ranks": ranks}, f, indent=1)
    if a.md:
        with open(a.md, "w", newline="\n") as f:
            f.write(md + "\n")


if __name__ == "__main__":
    main()
