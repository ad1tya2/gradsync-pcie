"""Per-kernel NCCL durations from a torch.profiler chrome trace, split by whether compute kernels overlap them.

    python bench/nccl_kernels.py rank0.pt.trace.json [more traces] --out nccl_kernels.json

For each NCCL kernel: start/duration (ms, relative to the first kernel in the trace), the fraction of its duration
covered by non-NCCL GPU kernels (compute overlap), and its name. Summary per trace: NCCL kernels grouped by
overlap > 0.5 ("under compute") vs <= 0.5 ("alone"), with total and median duration. The traces themselves are large
and stay on $SCR; only this JSON is copied back.
"""
import argparse
import json
import os
import statistics


def _merge(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def _covered(merged, s, e):
    c = 0.0
    for a, b in merged:
        if b <= s:
            continue
        if a >= e:
            break
        c += min(b, e) - max(a, s)
    return c


def analyze(path):
    with open(path) as f:
        ev = json.load(f).get("traceEvents", [])
    kern = [e for e in ev if e.get("ph") == "X" and e.get("cat") == "kernel"]
    if not kern:
        return {"trace": os.path.basename(path), "error": "no GPU kernels"}
    t0 = min(e["ts"] for e in kern)
    nccl = sorted((e for e in kern if "nccl" in e["name"].lower()), key=lambda e: e["ts"])
    comp = _merge([(e["ts"], e["ts"] + e["dur"]) for e in kern if "nccl" not in e["name"].lower()])
    rows = []
    for e in nccl:
        s, d = e["ts"], e["dur"]
        rows.append({"start_ms": (s - t0) / 1e3, "dur_ms": d / 1e3,
                     "compute_overlap": _covered(comp, s, s + d) / d if d else 0.0, "name": e["name"][:80]})

    def summ(rs):
        ds = [r["dur_ms"] for r in rs]
        return {"n": len(ds), "total_ms": sum(ds), "median_ms": statistics.median(ds) if ds else None}
    kinds = {}
    for r in rows:
        nm = r["name"].lower()
        k = next((k for k in ("reducescatter", "allgather", "allreduce", "sendrecv", "alltoall") if k in nm), "other")
        d = kinds.setdefault(k, {"n": 0, "total_ms": 0.0, "exposed_ms": 0.0})
        d["n"] += 1
        d["total_ms"] += r["dur_ms"]
        d["exposed_ms"] += r["dur_ms"] * (1.0 - r["compute_overlap"])  # NCCL time with no compute kernel running
    # compact compute-busy intervals (ms, merged, gaps < 0.05 ms joined) for timeline figures; the trace stays on $SCR
    cb = []
    for s, e in comp:
        s, e = (s - t0) / 1e3, (e - t0) / 1e3
        if cb and s - cb[-1][1] < 0.05:
            cb[-1][1] = e
        else:
            cb.append([round(s, 3), round(e, 3)])
    marks = sorted(((e["ts"] - t0) / 1e3, e["name"][:40]) for e in ev
                   if e.get("ph") == "X" and e.get("cat") == "user_annotation" and "ProfilerStep" in e.get("name", ""))
    return {"trace": os.path.basename(path), "n_kernels": len(kern), "kernels": rows, "by_kind": kinds,
            "compute_busy": cb, "profiler_steps": marks,
            "under_compute": summ([r for r in rows if r["compute_overlap"] > 0.5]),
            "alone": summ([r for r in rows if r["compute_overlap"] <= 0.5])}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("traces", nargs="+")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    res = [analyze(t) for t in a.traces]
    with open(a.out, "w", newline="\n") as f:
        json.dump(res, f, separators=(",", ":"))
    for r in res:
        print(f"[nccl_kernels] {r['trace']}: under compute {r.get('under_compute')}, alone {r.get('alone')}, "
              f"by kind {r.get('by_kind')}")


if __name__ == "__main__":
    main()
