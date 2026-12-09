"""Route vs compute contention. Same routes and timing protocol as bench/routes.py,
with an 8192x8192 fp16 GEMM looped on a separate stream on every GPU while the route runs.

    torchrun --standalone --nproc_per_node=4 bench/contention.py --out DIR [--routes ...] [--sizes ...]

Per (route, size), in this job:
  1. route alone: the routes.py protocol (barrier, CUDA events, max over ranks), `--reps` reps.
  2. GEMM alone: median of --gemm-alone back-to-back GEMMs (measured once).
  3. contended: every rank enqueues a GEMM loop (one timing event between consecutive GEMMs), waits until the first
     GEMM has finished (so the GPU is busy), then runs m route reps with the same protocol. m is chosen so the
     window covers >= --min-gemms GEMMs. All events of a rank share one timeline (elapsed_time from a reference event),
     so:  route_slowdown = median(contended reps fully inside the GEMM loop) / median(route alone)
          gemm_slowdown  = median(GEMMs fully inside [first route start, last route end]) / median(GEMM alone)
     The window includes the short barrier gaps between reps, so `duty` (route-active fraction of the window) is
     reported; gemm_slowdown_active = 1 + (gemm_slowdown - 1) / duty estimates the slowdown while the route is active.
  Reduction routes run on all-zero data in the contended phase (numerics were verified in step 1; zeros keep
  repeated in-place sums finite and cost the same).
Copy routes run in 'conc' mode only (all four GPUs copy, all four compute).
"""
import argparse
import json
import math
import os
import statistics
import sys

import torch
import torch.distributed as dist

from bench import routes as R

DEFAULT_ROUTES = ("nccl_*,ce_staged*,cpu_reduce*,link_d2h_conc,link_h2d_conc,link_bidir_conc,"
                  "zerocopy_write_*_conc,zerocopy_read_*_conc")


class Gemm:
    def __init__(self, ctx, dim):
        g = torch.Generator(device=ctx.dev).manual_seed(7 + ctx.rank)
        self.a = torch.randn(dim, dim, device=ctx.dev, dtype=torch.float16, generator=g)
        self.b = torch.randn(dim, dim, device=ctx.dev, dtype=torch.float16, generator=g)
        self.c = torch.empty_like(self.a)
        self.stream = torch.cuda.Stream()
        self.flop = 2 * dim ** 3

    def enqueue(self, n, after):
        """n GEMMs on self.stream after event `after`; returns the n+1 boundary events."""
        evs = [R._ev() for _ in range(n + 1)]
        self.stream.wait_event(after)
        with torch.cuda.stream(self.stream):
            evs[0].record()
            for i in range(n):
                torch.mm(self.a, self.b, out=self.c)
                evs[i + 1].record()
        return evs

    def alone_ms(self, n):
        start = R._ev()
        start.record()
        evs = self.enqueue(n, start)
        evs[-1].synchronize()
        return statistics.median(evs[i].elapsed_time(evs[i + 1]) for i in range(1, n))  # first one is ramp-up


def contended(ctx, route, x0, gemm, gemm_ms, route_ms, args):
    """One contended window on every rank (see module doc). Returns the per-rank result dicts (gathered)."""
    m = max(args.reps, math.ceil(args.min_gemms * gemm_ms / max(route_ms + args.gap_ms, 1e-3)))
    m = min(m, args.max_reps)
    n_gemm = math.ceil((m * (route_ms + args.gap_ms) * 1.5 + 4 * gemm_ms) / gemm_ms) + 4
    route.reset(x0)  # once: sums of zeros stay zero, so no per-rep reset copy competes with the GEMM
    torch.cuda.synchronize()
    ctx.barrier()
    ref = R._ev()
    ref.record(ctx.main)
    gev = gemm.enqueue(n_gemm, ref)
    while not gev[1].query():  # GPU is busy with GEMMs before the first route rep starts
        pass
    spans = []
    for _ in range(m):
        ctx.barrier()  # previous rep already synchronised on its end event (main waits for all route streams)
        s, e = R._ev(), R._ev()
        with torch.cuda.stream(ctx.main):
            s.record()
            route.run()
            e.record()
        e.synchronize()
        spans.append((s, e))
    gev[-1].synchronize()
    t = lambda ev: ref.elapsed_time(ev)  # noqa: E731 - ms since the reference event, one timeline per GPU
    g0, g1 = t(gev[0]), t(gev[-1])
    w0, w1 = t(spans[0][0]), t(spans[-1][1])
    inside = [t(s) >= g0 and t(e) <= g1 for s, e in spans]
    r_in = [s.elapsed_time(e) for (s, e), ok in zip(spans, inside) if ok]
    g_in = [gev[i].elapsed_time(gev[i + 1]) for i in range(n_gemm) if t(gev[i]) >= w0 and t(gev[i + 1]) <= w1]
    active = sum(s.elapsed_time(e) for s, e in spans)
    mine = {"reps": m, "gemms": n_gemm, "route_reps_inside": len(r_in), "gemms_inside": len(g_in),
            "route_ms_contended": statistics.median(r_in) if r_in else None,
            "gemm_ms_contended": statistics.median(g_in) if g_in else None,
            "duty": active / max(w1 - w0, 1e-9), "all_route_ms": [s.elapsed_time(e) for s, e in spans],
            "inside": inside}
    return ctx.gather(mine)


def main(argv=None):
    p = R.add_common_args(argparse.ArgumentParser(description=__doc__.split("\n")[0]))
    p.set_defaults(routes=DEFAULT_ROUTES, tag=None)
    p.add_argument("--gemm-dim", type=int, default=8192)
    p.add_argument("--gemm-alone", type=int, default=20, help="GEMMs for the alone baseline")
    p.add_argument("--min-gemms", type=int, default=10, help="GEMMs the contended window must cover")
    p.add_argument("--gap-ms", type=float, default=0.3, help="estimated barrier gap between reps (sizing only)")
    p.add_argument("--max-reps", type=int, default=400)
    args = p.parse_args(argv)
    ctx = R.init(args)
    registry = R.build_registry(args, ctx.sm_count, ctx.allowed_cpus)
    names = [n for n in R.select(registry, args.routes, args.skip) if not n.endswith("_alone")]
    tag = args.tag or f"contention_{args.dtype}_{args.numa}"
    if args.list:
        if ctx.rank == 0:
            print("\n".join(names))
        dist.destroy_process_group()
        return
    from env.meta import collect_meta
    gemm = Gemm(ctx, args.gemm_dim)
    gemm.alone_ms(3)  # cuBLAS heuristics / clocks warm-up
    g_alone = ctx.gather(gemm.alone_ms(args.gemm_alone))
    if ctx.rank == 0:
        print(f"[contention] GEMM {args.gemm_dim}^3 fp16 alone per rank ms {['%.2f' % v for v in g_alone]} "
              f"({gemm.flop / statistics.median(g_alone) / 1e9:.1f} TFLOP/s)", flush=True)
    doc = {"meta": collect_meta() if ctx.rank == 0 else None, "args": vars(args),
           "env": {"numa_per_rank": ctx.gather(ctx.numa_info), "sm_count": ctx.sm_count,
                   "allowed_cpus": ctx.allowed_cpus, "gpu": torch.cuda.get_device_name(ctx.dev),
                   "nccl_env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("NCCL_")}},
           "gemm": {"dim": args.gemm_dim, "dtype": "fp16", "alone_ms_per_rank": g_alone,
                    "tflops_alone": gemm.flop / statistics.median(g_alone) / 1e9},
           "results": []}
    dtype = R.DTYPES[args.dtype]
    es = torch.finfo(dtype).bits // 8
    inputs = {}
    for name in names:
        cls, params = registry[name]
        route = cls(ctx, **params)
        for mb in R.parse_list(args.sizes):
            size_bytes = int(mb * R.MB)
            n = size_bytes // es
            if mb not in inputs:
                x = R.make_input(ctx, n, dtype, args.seed)
                inputs[mb] = (x, R.nccl_reference(x), torch.zeros_like(x))
            x, ref, zeros = inputs[mb]
            route.setup(n, dtype)
            numerics = R.check_numerics(ctx, name, route, x, ref, args.dtype)
            pages, pages_ok = R.placement(ctx, route)
            reps = args.reps_small if mb <= 4 else args.reps
            rep_max, rep_ranks, phases = R.time_route(ctx, route, x, reps, args.warmup)
            alone = R.summarize(name, route, size_bytes, args.dtype, args.numa, rep_max, rep_ranks, phases,
                                numerics, reps, args.warmup)
            per_rank = contended(ctx, route, zeros if route.kind == "allreduce" else x, gemm,
                                 statistics.median(g_alone), alone["median_ms"], args)
            route.teardown()
            # same statistic as the alone run: per rep, max over ranks; only reps inside every rank's GEMM loop
            rep_in = [max(d["all_route_ms"][i] for d in per_rank) for i in range(len(per_rank[0]["inside"]))
                      if all(d["inside"][i] for d in per_rank)]
            r_ms = [statistics.median(rep_in)] if rep_in else [None]
            g_ms = [d["gemm_ms_contended"] for d in per_rank]
            # per-rep arrays stay out of the JSON: with up to --max-reps reps x 4 ranks x every (route, size) the
            # file passed 5 MB and slurm/common.sh's copy_back skipped it
            summary = [{k: v for k, v in d.items() if k not in ("all_route_ms", "inside")} for d in per_rank]
            row = {"route": name, "kind": route.kind, "params": route.params, "size_bytes": size_bytes,
                   "size_mb": mb, "dtype": args.dtype, "numa": args.numa,
                   "route_alone": {k: alone[k] for k in ("median_ms", "min_ms", "max_ms", "per_rank_median_ms")},
                   "contended_per_rank": summary, "numerics": numerics, "placement": pages,
                   "placement_ok": pages_ok}
            ok = all(v is not None for v in r_ms + g_ms)
            if ok:
                row["route_ms_contended"] = r_ms[0]
                row["route_reps_inside"] = len(rep_in)
                row["route_slowdown"] = r_ms[0] / alone["median_ms"]
                gs = [g / a for g, a in zip(g_ms, g_alone)]
                row["gemm_slowdown_per_rank"] = gs
                row["gemm_slowdown"] = statistics.mean(gs)
                duty = statistics.mean(d["duty"] for d in per_rank)
                row["duty"] = duty
                row["gemm_slowdown_active"] = 1 + (row["gemm_slowdown"] - 1) / max(duty, 1e-3)
            else:
                row["warning"] = "insufficient overlap between GEMM loop and route reps; raise --min-gemms"
            doc["results"].append(row)
            if ctx.rank == 0:
                msg = (f"route x{row['route_slowdown']:.3f}  gemm x{row['gemm_slowdown']:.3f} "
                       f"(active x{row['gemm_slowdown_active']:.3f}, duty {row['duty']:.2f})" if ok else row["warning"])
                print(f"[contention] {name:28s} {mb:6g} MB  alone {alone['median_ms']:8.3f} ms  {msg}", flush=True)
        route.close()
        torch.cuda.empty_cache()
        if ctx.rank == 0:
            os.makedirs(args.out, exist_ok=True)
            with open(os.path.join(args.out, f"routes_{tag}.json"), "w") as f:
                json.dump(doc, f, separators=(",", ":"), default=str)  # compact: must stay < 5 MB for copy_back
    ctx.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    sys.exit(main())
