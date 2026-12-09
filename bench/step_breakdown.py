"""Where one training step's time goes, from a torch.profiler chrome trace (rank 0).

    python bench/step_breakdown.py rank0.pt.trace.json --out breakdown.json [--label cfg]

Each GPU kernel gets a phase and a class:
  phase  : backward if the CPU thread that launched it is not the main thread (autograd's device thread runs
           backward, incl. FSDP2/dz reduce-scatter copy-in), optimizer if its name is an optimizer/unscale/dz-codec
           kernel, else forward (main thread: forward compute, FSDP2 all-gather copy-out, loss, data copies).
  class  : nccl_ag / nccl_rs / nccl_other, matmul, attention, adam, codec (dz int8 quantize / dequantize-add),
           other (elementwise, norms, softmax, copies).
Step windows: kernels are grouped by the ProfilerStep#N mark their launch falls in; a step's window runs from its
first kernel to the next step's first kernel (the last step ends at its last kernel).
Exclusive breakdown (sums to the step time): at each instant the time goes to the first active item of
  forward > backward > optimizer > gather only (link busy, no compute) > reduce-scatter only > other comm only > idle
so compute hides any NCCL running under it; "hidden" comm (under compute) is reported separately.
Kernel totals per class (non-exclusive) are reported too, also split by phase (`class_ms_by_phase`).
`by_kernel` (per step): for every compute-kernel name, count and total ms, split by what NCCL was doing at the kernel's
midpoint: "none", "ag" (an all-gather kernel active), "rs" (reduce-scatter), "both". NCCL intervals here are global
(every NCCL kernel in the trace, whatever step launched it): dz's weight all-gather is launched in one step and may run
in the next.
`exclusive_global_ms`: the exclusive breakdown with global NCCL and compute intervals: every kernel in the trace is
placed by its own GPU time, whatever step launched it (`exclusive_ms` keeps the per-step-launch version).
`timeline.carry_in_compute_ms`: compute time in this window from kernels launched in earlier steps. `timeline`: per step, ms relative to the step's first kernel: span of
each compute phase and the merged global all-gather / reduce-scatter intervals that overlap the step window. The same kernel names repeat
in every layer, so the mean duration inside vs outside an all-gather is a within-run control for contention, and a changed count between configs means different work rather than slower work.
Output: per-step dicts and the median over steps (the median block omits by_kernel and class_ms_by_phase).
"""
import bisect
import argparse
import json
import os
import re
import statistics

# dz weight-delta codec (int8 _quant_k/_deq_add_k, int4 _quant4_k/_deq4_add_k): optimizer phase + codec class.
# g8 gradient codec (_gquant_k/_gdeq_sum_k): codec class only; its phase stays the launching thread's (backward).
OPT_RE = re.compile(r"adam|multi_tensor|non_finite|unscale|_quant4?_k|_deq4?_add_k|fused_adam", re.I)
CODEC_RE = re.compile(r"_quant4?_k|_deq4?_add_k|_gquant_k|_gdeq_sum_k", re.I)
MM_RE = re.compile(r"gemm|cutlass|xmma|s1688|h1688|s884|h884|cublas|turing_|volta_|ampere_|sm75_|sm80_", re.I)
ATT_RE = re.compile(r"flash|fmha|attention|sdpa|efficient_attention", re.I)
ORDER = ["forward", "backward", "optimizer", "gather_only", "rs_only", "comm_other_only"]


def _merge(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def _inside(merged, t):
    """t inside one of the merged, sorted intervals?"""
    i = bisect.bisect_right(merged, [t, float("inf")]) - 1
    return i >= 0 and merged[i][0] <= t <= merged[i][1]


def _klass(name):
    n = name.lower()
    if "nccl" in n:
        return "nccl_ag" if "allgather" in n else "nccl_rs" if "reducescatter" in n else "nccl_other"
    if CODEC_RE.search(name):
        return "codec"
    if OPT_RE.search(name):
        return "adam"
    if ATT_RE.search(name):
        return "attention"
    if MM_RE.search(name):
        return "matmul"
    return "other"


def _exclusive(items, t0, t1):
    """items: {key: merged intervals}; returns {key: ms} by priority ORDER plus idle, within [t0, t1]."""
    pts = {t0, t1}
    for iv in items.values():
        for a, b in iv:
            if b > t0 and a < t1:
                pts.add(max(a, t0))
                pts.add(min(b, t1))
    pts = sorted(pts)
    out = {k: 0.0 for k in ORDER + ["idle"]}
    idx = {k: 0 for k in items}
    for a, b in zip(pts, pts[1:]):
        if b <= a:
            continue
        mid = (a + b) / 2
        hit = "idle"
        for k in ORDER:
            iv = items.get(k, [])
            i = idx.get(k, 0)
            while i < len(iv) and iv[i][1] <= mid:
                i += 1
            idx[k] = i
            if i < len(iv) and iv[i][0] <= mid:
                hit = k
                break
        out[hit] += (b - a) / 1e3
    return out


def analyze(path, label=""):
    with open(path) as f:
        ev = json.load(f).get("traceEvents", [])
    marks = sorted((e["ts"], e["ts"] + e["dur"], e.get("tid")) for e in ev
                   if e.get("ph") == "X" and e.get("cat") == "user_annotation" and "ProfilerStep" in e.get("name", ""))
    if not marks:
        return {"trace": os.path.basename(path), "label": label, "error": "no ProfilerStep marks"}
    main_tid = marks[0][2]
    launch = {}
    for e in ev:
        # NCCL (>= 2.19) and Triton launch through the driver API (cuLaunchKernel[Ex], cat "cuda_driver"); matching
        # only cuda_runtime dropped every NCCL and dz-codec kernel
        if e.get("ph") == "X" and e.get("cat") in ("cuda_runtime", "cuda_driver") and "args" in e:
            c = e["args"].get("correlation")
            if c is not None:
                launch[c] = (e["ts"], e.get("tid"))
    kern = []
    for e in ev:
        if e.get("ph") != "X" or e.get("cat") != "kernel":
            continue
        c = e.get("args", {}).get("correlation")
        lt, tid = launch.get(c, (None, None))
        kern.append((e["ts"], e["ts"] + e["dur"], e["name"], lt, tid))
    starts = [m[0] for m in marks]

    def step_of(lt):
        if lt is None:
            return None
        i = None
        for j, s in enumerate(starts):
            if lt >= s:
                i = j
        return i
    per, orphans = {}, []
    for k in kern:
        i = step_of(k[3])
        if i is not None:
            per.setdefault(i, []).append(k)
        elif k[3] is None:
            orphans.append(k)
    # kernels with no launch record: put each in the step whose GPU window holds its start (phase from name only)
    idxs0 = sorted(per)
    win_starts = [min(k[0] for k in per[i]) for i in idxs0]
    n_orphan = 0
    for k in orphans:
        j = None
        for n, w in enumerate(win_starts):
            if k[0] >= w:
                j = n
        if j is not None:
            per[idxs0[j]].append(k)
            n_orphan += 1
    g_ag = _merge([[k[0], k[1]] for k in kern if _klass(k[2]) == "nccl_ag"])
    g_rs = _merge([[k[0], k[1]] for k in kern if _klass(k[2]) == "nccl_rs"])
    g_oth = _merge([[k[0], k[1]] for k in kern if _klass(k[2]) == "nccl_other"])

    def _phase(cl, tid):
        return "optimizer" if cl in ("adam", "codec") else "backward" if tid is not None and tid != main_tid \
            else "forward"
    g_comp = {}
    for a, b, name, lt, tid in kern:
        cl = _klass(name)
        if not cl.startswith("nccl"):
            g_comp.setdefault(_phase(cl, tid), []).append([a, b])
    g_comp = {k: _merge(v) for k, v in g_comp.items()}
    g_all = _merge([iv for v in g_comp.values() for iv in v])
    steps = []
    idxs = sorted(per)
    for n, i in enumerate(idxs):
        ks = per[i]
        t0 = min(k[0] for k in ks)
        t1 = min(k[0] for k in per[idxs[n + 1]]) if n + 1 < len(idxs) else max(k[1] for k in ks)
        groups = {k: [] for k in ORDER}
        cls_ms, phase_ms, cls_phase = {}, {}, {}
        ag, rs, oth, comp_all, comp_k = [], [], [], [], []
        for a, b, name, lt, tid in ks:
            cl = _klass(name)
            cls_ms[cl] = cls_ms.get(cl, 0.0) + (b - a) / 1e3
            if cl.startswith("nccl"):
                (ag if cl == "nccl_ag" else rs if cl == "nccl_rs" else oth).append([a, b])
                continue
            ph = _phase(cl, tid)
            phase_ms[ph] = phase_ms.get(ph, 0.0) + (b - a) / 1e3
            cp = cls_phase.setdefault(ph, {})
            cp[cl] = cp.get(cl, 0.0) + (b - a) / 1e3
            comp_k.append((a, b, name, cl, ph))
            groups[ph].append([a, b])
            comp_all.append([a, b])
        groups = {k: _merge(v) for k, v in groups.items()}
        groups["gather_only"], groups["rs_only"], groups["comm_other_only"] = _merge(ag), _merge(rs), _merge(oth)
        ex = _exclusive(groups, t0, t1)
        comp = _merge(comp_all)

        def hidden(iv):
            tot = sum(b - a for a, b in iv)
            only = _exclusive({"forward": comp, "gather_only": iv}, t0, t1)["gather_only"] * 1e3
            return tot / 1e3, (tot - only) / 1e3
        ag_t, ag_h = hidden(_merge(ag))
        rs_t, rs_h = hidden(_merge(rs))
        ag_m, rs_m = g_ag, g_rs
        gx = {k: g_comp.get(k, []) for k in ("forward", "backward", "optimizer")}
        gx["gather_only"], gx["rs_only"], gx["comm_other_only"] = g_ag, g_rs, g_oth
        ex_g = _exclusive(gx, t0, t1)
        # compute launched in an earlier step that runs in this window (e.g. dz's optimizer/codec tail)
        carry = _exclusive({"forward": comp, "backward": g_all}, t0, t1)["backward"]

        def rel(iv):
            return [[round((max(a, t0) - t0) / 1e3, 3), round((min(b, t1) - t0) / 1e3, 3)] for a, b in iv
                    if b > t0 and a < t1]
        spans = {}
        for a, b, name, cl, ph in comp_k:
            sp = spans.setdefault(ph, [a, b])
            sp[0], sp[1] = min(sp[0], a), max(sp[1], b)
        timeline = {"phase_span_ms": {ph: [round((a - t0) / 1e3, 3), round((b - t0) / 1e3, 3)]
                                      for ph, (a, b) in spans.items()},
                    "ag_ms": rel(g_ag), "rs_ms": rel(g_rs), "carry_in_compute_ms": round(carry, 3)}
        by_kernel = {}
        for a, b, name, cl, ph in comp_k:
            mid = (a + b) / 2
            st = {(False, False): "none", (True, False): "ag", (False, True): "rs", (True, True): "both"}[
                (_inside(ag_m, mid), _inside(rs_m, mid))]
            d = by_kernel.setdefault(name[:160], {"class": cl, "phase": ph, "n": 0, "ms": 0.0})
            d["n"] += 1
            d["ms"] += (b - a) / 1e3
            d["n_" + st] = d.get("n_" + st, 0) + 1
            d["ms_" + st] = d.get("ms_" + st, 0.0) + (b - a) / 1e3
        steps.append({"step_ms": (t1 - t0) / 1e3, "exclusive_ms": ex, "kernel_ms_by_class": cls_ms,
                      "kernel_ms_by_phase": phase_ms, "class_ms_by_phase": cls_phase, "by_kernel": by_kernel,
                      "exclusive_global_ms": ex_g, "timeline": timeline,
                      "gather_ms": ag_t, "gather_hidden_ms": ag_h,
                      "rs_ms": rs_t, "rs_hidden_ms": rs_h})

    def med(get):
        vals = [get(s) for s in steps]
        return statistics.median(vals) if vals else None
    keys = ORDER + ["idle"]
    summary = {"step_ms": med(lambda s: s["step_ms"]),
               "exclusive_ms": {k: med(lambda s, k=k: s["exclusive_ms"][k]) for k in keys},
               "kernel_ms_by_class": {k: med(lambda s, k=k: s["kernel_ms_by_class"].get(k, 0.0))
                                      for k in sorted({c for s in steps for c in s["kernel_ms_by_class"]})},
               "gather_ms": med(lambda s: s["gather_ms"]), "gather_hidden_ms": med(lambda s: s["gather_hidden_ms"]),
               "rs_ms": med(lambda s: s["rs_ms"]), "rs_hidden_ms": med(lambda s: s["rs_hidden_ms"])}
    return {"trace": os.path.basename(path), "label": label, "n_steps": len(steps), "n_orphan_kernels": n_orphan,
            "steps": steps,
            "median": summary}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--out", required=True)
    p.add_argument("--label", default="")
    a = p.parse_args(argv)
    r = analyze(a.trace, a.label)
    with open(a.out, "w", newline="\n") as f:
        json.dump(r, f, indent=1)
    m = r.get("median") or {}
    ex = m.get("exclusive_ms") or {}
    print(f"[breakdown] {a.label} steps={r.get('n_steps')} step={m.get('step_ms')} "
          + " ".join(f"{k}={v:.1f}" for k, v in ex.items() if v is not None), r.get("error", ""))


if __name__ == "__main__":
    main()
