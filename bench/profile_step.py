"""Where does a GPT DDP training step spend its time on this machine?

    python bench/profile_step.py --out $SCR/step --scratch $SCR/raw            # full profile
    python bench/profile_step.py --smoke --out $SCR/step --scratch $SCR/raw    # quick check

Runs train/train.py under torchrun once per configuration (fresh processes, so NCCL options and memory are clean),
then for each model size:
  0. micro-batch fit probe: largest candidate that runs a few steps without OOM (774M with activation checkpointing;
     if even micro-batch 1 OOMs, the model is reported as not fitting on 11 GB and skipped),
  a. exposed communication = step(stock) - step(noop hook), as a fraction of step(stock),
  b. the same from torch.profiler: time NCCL kernels run while no compute kernel runs, per rank. Chrome traces stay in
     --scratch (node-local, never copied back); only the extracted numbers go into the JSON,
  c. bucket timeline (train/bucket_trace.py): sum of launch-minus-ready gaps as % of step, last bucket size/layers and
     its exposed time after backward ends,
  d. gradient accumulation: stock vs noop at each --accum value (DDP no_sync on all but the last micro-step, so the
     all-reduce happens once per optimizer step), base bucket size,
  e. sweep bucket_cap_mb x NCCL max_ctas (stock, accum 1), plus noop and a traced run per bucket size.
Per-model lists use MODEL=v1/v2 syntax, e.g. --accum 124M=1/4,350M=1/4/8 --sweep-buckets 124M=5/10/25,350M=5/25.
Writes runs/<model>_<config>.json (one per train.py run), logs/ and step_profile.json (aggregate) in --out.
Tokens are synthetic (host-generated, pinned, H2D every step); compute fp16 autocast, gradients reduced in fp32.
"""
import argparse
import bisect
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

# Largest first; the probe takes the first that runs. 124M ~0.9 GB of activations+logits per sequence at T=1024.
MB_CANDIDATES = {"124M": [12, 8, 6, 4, 2], "350M": [6, 4, 3, 2, 1], "774M": [2, 1], "tiny": [2]}
CKPT_DEFAULT = {"774M"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a = p.add_argument
    a("--out", required=True, help="small outputs (JSON, md, logs); $SCR/<x> in a job")
    a("--scratch", required=True, help="big outputs (profiler chrome traces); node-local, never copied back")
    a("--models", default="124M,350M,774M")
    a("--mb", default="", help="fixed micro-batches, e.g. 124M=8,350M=2 (others are probed)")
    a("--ckpt-models", default=",".join(sorted(CKPT_DEFAULT)), help="models run with activation checkpointing")
    a("--sweep-models", default="124M,350M", help="models that get the bucket x ctas sweep")
    a("--sweep-buckets", default="5,10,25,50,100", help="list for every sweep model, or MODEL=b1/b2,... per model")
    a("--sweep-ctas", default="default", help="max_ctas values ('default' = NCCL's choice); 8/16 were no-ops")
    a("--accum", default="", help="grad-accumulation steps per model, e.g. 124M=1/4,350M=1/4/8 (default 1)")
    a("--base-bucket", type=float, default=25.0, help="bucket_cap_mb of the baseline runs (DDP default)")
    a("--warmup", type=int, default=5)
    a("--windows", type=int, default=5)
    a("--window-steps", type=int, default=10)
    a("--trace-steps", type=int, default=5)
    a("--profile-steps", type=int, default=3)
    a("--nproc", type=int, default=4)
    a("--device", default="cuda", choices=["cuda", "cpu"], help="cpu only to dry-run the driver (tiny model)")
    a("--run-timeout", type=float, default=900, help="seconds per train.py run before it is killed")
    a("--probe-only", default="", help="models whose micro-batch fit is probed but not profiled (smoke: 350M,774M)")
    a("--smoke", action="store_true", help="assert timeline/profiler sanity and exit non-zero on any failure")
    return p.parse_args(argv)


def per_model(spec, model, default):
    """'1,4' -> same list for every model; '124M=1/4,350M=1/4/8' -> per model (missing model: default)."""
    spec = (spec or "").strip()
    if not spec:
        return list(default)
    if "=" not in spec:
        return [x for x in spec.split(",") if x]
    for kv in spec.split(","):
        k, _, v = kv.partition("=")
        if k.strip() == model:
            return [x for x in v.split("/") if x]
    return list(default)


# -- launching train.py -------------------------------------------------------------------------
def launch(name, targs, a, log_dir, run_dir):
    """One torchrun job. Returns {'name', 'status': ok|oom|fail|timeout, 'result', 'seconds', 'oom'}."""
    out = os.path.join(run_dir, f"{name}.json")
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={a.nproc}",
           "-m", "train.train", *map(str, targs), "--device", a.device, "--out", out]
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 8) // max(a.nproc, 1) // 2)))
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less fragmentation near the 11 GB edge
    env["PYTHONPATH"] = REPO + os.pathsep + env.get("PYTHONPATH", "")
    t0 = time.time()
    print(f"[profile_step] {name}: {' '.join(map(str, targs))}", flush=True)
    status = "fail"
    # own process group, so a timeout kills torchrun AND its worker ranks (they hold the GPUs)
    p = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         start_new_session=(os.name == "posix"))
    try:
        text, _ = p.communicate(timeout=a.run_timeout)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            os.killpg(p.pid, signal.SIGKILL)
        else:
            p.kill()
        text, _ = p.communicate()
        text, rc, status = (text or "") + "\n[profile_step] TIMEOUT", None, "timeout"
    with open(os.path.join(log_dir, f"{name}.log"), "w") as f:
        f.write(" ".join(cmd) + "\n\n" + text[-200_000:])
    oom = re.findall(r"PAIA_OOM .*", text)
    if rc == 0 and os.path.exists(out):
        status = "ok"
    elif oom or "OutOfMemoryError" in text:
        status = "oom"
    res = None
    if status == "ok":
        with open(out) as f:
            res = json.load(f)
    dt = time.time() - t0
    line = [l for l in text.splitlines() if l.startswith("[train]")]
    print(f"[profile_step] {name}: {status} in {dt:.0f}s {line[-1] if line else ''}", flush=True)
    return {"name": name, "status": status, "result": res, "seconds": round(dt, 1), "oom": oom[:1]}


def common_args(a, model, mb, ckpt, probe=False):
    t = ["--model", model, "--micro-batch", mb, "--precision", "fp16" if a.device == "cuda" else "fp32"]
    t += ["--warmup", 3, "--windows", 1, "--window-steps", 2] if probe else \
        ["--warmup", a.warmup, "--windows", a.windows, "--window-steps", a.window_steps]
    return t + (["--checkpoint"] if ckpt else [])


# -- torch.profiler chrome-trace analysis -------------------------------------------------------
def _merge(iv):
    iv = sorted(iv)
    out = []
    for s, e in iv:
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def _covered(merged, s, e):
    """Length of [s, e) covered by sorted disjoint intervals `merged`."""
    starts = [m[0] for m in merged]
    i = max(bisect.bisect_right(starts, s) - 1, 0)
    tot = 0.0
    while i < len(merged) and merged[i][0] < e:
        tot += max(0.0, min(e, merged[i][1]) - max(s, merged[i][0]))
        i += 1
    return tot


def profiler_overlap(path, steps):
    """Exposed NCCL time from one rank's chrome trace: NCCL kernel time not overlapped by any compute kernel."""
    with open(path) as f:
        ev = json.load(f)["traceEvents"]
    kern = [e for e in ev if e.get("ph") == "X" and e.get("cat") == "kernel"]
    copies = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("gpu_memcpy", "gpu_memset")]
    iv = lambda es: [(float(e["ts"]), float(e["ts"]) + float(e["dur"])) for e in es]  # microseconds
    nccl = iv([e for e in kern if "nccl" in e["name"].lower()])
    comp = iv([e for e in kern if "nccl" not in e["name"].lower()])
    if not kern:
        return {"error": f"no GPU kernels in {path}"}
    allv = nccl + comp + iv(copies)
    span = max(e for _, e in allv) - min(s for s, _ in allv)
    comp_m, nccl_m, any_m = _merge(comp), _merge(nccl), _merge(allv)
    measure = lambda m: sum(e - s for s, e in m)
    nccl_busy = measure(nccl_m)
    exposed = sum((e - s) - _covered(comp_m, s, e) for s, e in nccl_m)
    us2ms = 1e-3 / steps
    return {
        "steps": steps, "span_ms_per_step": span * us2ms, "compute_busy_ms_per_step": measure(comp_m) * us2ms,
        "nccl_busy_ms_per_step": nccl_busy * us2ms, "nccl_exposed_ms_per_step": exposed * us2ms,
        "gpu_idle_ms_per_step": (span - measure(any_m)) * us2ms,
        "exposed_frac": exposed / span if span else None, "n_nccl_kernels": len(nccl), "n_kernels": len(kern),
    }


# -- summaries ----------------------------------------------------------------------------------
def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def exposed(stock, noop):
    s, n = stock["step_ms"], noop["step_ms"]
    d = s["median"] - n["median"]
    return {"stock_ms": s["median"], "noop_ms": n["median"], "noop_min_ms": n["min"], "noop_max_ms": n["max"],
            "exposed_ms": d, "exposed_frac": d / s["median"],
            # conservative range from the window spreads of both runs
            "exposed_frac_range": [(s["min"] - n["max"]) / s["median"], (s["max"] - n["min"]) / s["median"]]}


def timeline_summary(res):
    rows = res["timeline_rank0"]
    if not rows:
        return None
    last = [b for b in rows[-1]["buckets"] if b["is_last"]] or rows[-1]["buckets"][-1:]
    lb = last[0]
    big = [b for r in rows for b in r["buckets"] if b["bytes"] >= 4 << 20 and b["comm_ms"] > 0]
    return {
        "steps": len(rows), "n_buckets": rows[-1]["n_buckets"],
        "step_ms": med(r["step_ms"] for r in rows),
        "sum_gap_ms": med(r["sum_gap_ms"] for r in rows),
        "sum_gap_pct": med(100 * r["sum_gap_ms"] / r["step_ms"] for r in rows),
        "sum_fill_wait_ms": med(sum(b["fill_wait_ms"] or 0 for b in r["buckets"]) for r in rows),
        "tail_ms": med(r["tail_ms"] for r in rows),
        "tail_pct": med(100 * r["tail_ms"] / r["step_ms"] for r in rows if r["tail_ms"] is not None),
        "backward_end_ms": med(r["backward_end_ms"] for r in rows),
        "last_bucket": {"index": lb["index"], "bytes": lb["bytes"], "n_params": lb["n_params"], "layers": lb["layers"],
                        "comm_ms": med(b["comm_ms"] for r in rows for b in r["buckets"] if b["index"] == lb["index"]),
                        "exposed_after_backward_ms": med(r["tail_ms"] for r in rows)},
        "bucket_algbw_gbs": med(b["bytes"] / b["comm_ms"] / 1e6 for b in big),
        "buckets_last_step": [{k: b[k] for k in ("index", "bytes", "layers", "ready_ms", "launch_ms", "done_ms",
                                                   "gap_ms", "fill_wait_ms", "comm_ms")} for b in rows[-1]["buckets"]],
        "problems": res["timeline_problems"],
    }


def profile_model(a, model, dirs, fixed_mb):
    log_dir, run_dir = dirs
    ckpt = model in a.ckpt_models.split(",")
    out = {"model": model, "checkpoint": ckpt, "runs": {}}

    def go(name, extra, mb):
        r = launch(f"{model}_{name}", common_args(a, model, mb, ckpt) + extra, a, log_dir, run_dir)
        out["runs"][name] = {k: r[k] for k in ("status", "seconds", "oom")}
        return r

    # 0. micro-batch
    if model in fixed_mb:
        mb = fixed_mb[model]
    else:
        mb, probes = None, []
        for cand in MB_CANDIDATES[model]:
            r = launch(f"{model}_probe_mb{cand}", common_args(a, model, cand, ckpt, probe=True), a, log_dir, run_dir)
            peak = max((x["max_mem_reserved_gb"] or 0) for x in r["result"]["ranks"]) if r["result"] else None
            probes.append({"micro_batch": cand, "status": r["status"], "peak_reserved_gb": peak, "oom": r["oom"]})
            if r["status"] == "ok":
                mb = cand
                break
            if r["status"] != "oom":
                break  # a real failure: do not mask it as "does not fit"
        out["probes"] = probes
    out["micro_batch"] = mb
    if mb is None and out.get("probes") and out["probes"][-1]["status"] != "oom":
        out["fits"] = None  # unknown: the probe crashed or hung, which is not "does not fit"
        out["note"] = (f"probe failed ({out['probes'][-1]['status']}, not OOM), see "
                       f"logs/{model}_probe_mb{out['probes'][-1]['micro_batch']}.log")
        return out
    if mb is None:
        out["fits"] = False
        out["note"] = (f"{model} did not fit on 11 GB at micro-batch {MB_CANDIDATES[model][-1]}"
                       f"{' with activation checkpointing' if ckpt else ''}, fp16 autocast, fp32 AdamW state")
        return out
    out["fits"] = True
    if model in a.probe_only.split(","):
        out["probe_only"] = True
        return out
    base = ["--bucket-cap-mb", a.base_bucket]

    # a. stock vs noop, python-hook overhead
    stock, noop = go("stock", base, mb), go("noop", base + ["--hook", "noop"], mb)
    stock_py = go("stock_py", base + ["--hook", "stock-py"], mb)
    if stock["result"] and noop["result"]:
        out["exposed"] = exposed(stock["result"], noop["result"])
        out["memory_gb"] = max(x["max_mem_reserved_gb"] or 0 for x in stock["result"]["ranks"])
        out["step_stock"], out["step_noop"] = stock["result"]["step_ms"], noop["result"]["step_ms"]
        out["tokens_per_step"] = stock["result"]["derived"]["tokens_per_step"]
    if stock_py["result"]:
        out["step_stock_py"] = stock_py["result"]["step_ms"]

    # b. torch.profiler cross-check (stock, base bucket)
    pdir = os.path.join(a.scratch, f"prof_{model}")
    prof = go("prof", base + ["--profile-dir", pdir, "--profile-steps", a.profile_steps], mb)
    if prof["result"]:
        per_rank = []
        for path in prof["result"]["profiler_traces"]:
            try:
                per_rank.append(profiler_overlap(path, a.profile_steps))
            except Exception as e:  # a parse failure must not lose the rest of the profile
                per_rank.append({"error": f"{path}: {e}"})
        out["profiler"] = {"per_rank": per_rank,
                           "exposed_frac_median": med(r.get("exposed_frac") for r in per_rank),
                           "nccl_exposed_ms_median": med(r.get("nccl_exposed_ms_per_step") for r in per_rank),
                           "traces_on_scratch": pdir,
                           # ~1.0 = profiled GPU span matches the CUDA-event step time (window edge effects small)
                           "span_over_step": (med(r.get("span_ms_per_step") for r in per_rank) or 0)
                           / prof["result"]["step_ms"]["median"]}

    # c. bucket timeline (stock as a python hook + tracer; its step time also measures tracer overhead)
    tr = go("buckets", base + ["--trace-buckets", a.trace_steps], mb)
    if tr["result"]:
        out["timeline"] = timeline_summary(tr["result"])
        out["step_traced"] = tr["result"]["step_ms"]

    # d. gradient accumulation (base bucket): exposed comm per optimizer step vs accum
    accs = sorted({int(x) for x in per_model(a.accum, model, ["1"])} | {1})
    if len(accs) > 1:
        rows = []
        for k in accs:
            if k == 1:
                sres, nres = stock["result"], noop["result"]
            else:
                ga = ["--grad-accum", k]
                sres = go(f"stock_a{k}", base + ga, mb)["result"]
                nres = go(f"noop_a{k}", base + ga + ["--hook", "noop"], mb)["result"]
            row = {"accum": k, "bucket_cap_mb": a.base_bucket, "status": "ok" if sres and nres else "failed"}
            if sres:
                row.update(step_ms=sres["step_ms"], tokens_per_step=sres["derived"]["tokens_per_step"])
            if sres and nres:
                row.update(exposed(sres, nres))
            rows.append(row)
        out["accum"] = rows

    # e. sweep (accum 1)
    if model in a.sweep_models.split(","):
        sweep = []
        for b in [float(x) for x in per_model(a.sweep_buckets, model, [])]:
            bb = ["--bucket-cap-mb", b]
            nres = noop["result"] if b == a.base_bucket else go(f"noop_b{b:g}", bb + ["--hook", "noop"], mb)["result"]
            tres = tr["result"] if b == a.base_bucket else go(f"buckets_b{b:g}", bb + ["--trace-buckets", a.trace_steps],
                                                              mb)["result"]
            for c in a.sweep_ctas.split(","):
                if b == a.base_bucket and c == "default":
                    sres = stock["result"]
                else:
                    sres = go(f"stock_b{b:g}_c{c}", bb + ([] if c == "default" else ["--max-ctas", c]), mb)["result"]
                row = {"bucket_cap_mb": b, "max_ctas": c, "status": "ok" if sres else "failed"}
                if sres:
                    row.update(step_ms=sres["step_ms"])
                    if nres:
                        row.update(exposed(sres, nres))
                if tres and c == "default":
                    t = timeline_summary(tres)
                    row.update(n_buckets=t["n_buckets"], sum_gap_pct=t["sum_gap_pct"], tail_ms=t["tail_ms"],
                               last_bucket_bytes=t["last_bucket"]["bytes"])
                sweep.append(row)
        out["sweep"] = sweep
    return out


def smoke_checks(models):
    errs = []
    for m in models:
        if m.get("fits") is None:
            errs.append(f"{m['model']}: {m.get('note')}")
        if not m.get("fits") or m.get("probe_only"):
            continue
        for name, r in m["runs"].items():
            if r["status"] != "ok":
                errs.append(f"{m['model']} {name}: {r['status']}")
        t = m.get("timeline")
        if not t:
            errs.append(f"{m['model']}: no bucket timeline")
        else:
            errs += [f"{m['model']} timeline: {p}" for p in t["problems"]]
            bw = t["bucket_algbw_gbs"]
            # measured: 4-GPU NCCL all-reduce ~5.9 GB/s algbw at 64 MB; far outside means the done event is wrong
            if bw is not None and not 0.5 <= bw <= 20:
                errs.append(f"{m['model']} timeline: bucket all-reduce algbw {bw:.2f} GB/s outside [0.5, 20]")
        p = m.get("profiler")
        if not p or not p["per_rank"] or any("error" in r or not r.get("n_nccl_kernels") for r in p["per_rank"]):
            errs.append(f"{m['model']}: profiler cross-check missing or no NCCL kernels seen")
    return errs


def main(argv=None):
    a = parse_args(argv)
    from env.meta import collect_meta
    log_dir, run_dir = os.path.join(a.out, "logs"), os.path.join(a.out, "runs")
    for d in (log_dir, run_dir, a.scratch):
        os.makedirs(d, exist_ok=True)
    fixed = {k: int(v) for k, v in (kv.split("=") for kv in a.mb.split(",") if kv)}
    t0 = time.time()
    models = []
    names = [x for x in a.models.split(",") if x]
    for m in names + [x for x in a.probe_only.split(",") if x and x not in names]:
        models.append(profile_model(a, m, (log_dir, run_dir), fixed))
        _write(a, models, collect_meta, t0)  # keep partial results if the job dies later
    errs = smoke_checks(models) if a.smoke else []
    _write(a, models, collect_meta, t0, errs)
    if errs:
        print("[profile_step] SMOKE FAILED:\n  " + "\n  ".join(errs), flush=True)
        sys.exit(1)
    print(f"[profile_step] done in {time.time() - t0:.0f}s -> {a.out}", flush=True)


def _write(a, models, collect_meta, t0, errs=None):
    agg = {"kind": "step_profile", "meta": collect_meta(), "args": vars(a), "smoke_errors": errs,
           "elapsed_s": round(time.time() - t0), "data": "synthetic tokens (uniform, host-generated, pinned, H2D each step)",
           "precision": "fp16 autocast compute, fp32 params/grads (buckets all-reduced in fp32), GradScaler",
           "models": models}
    with open(os.path.join(a.out, "step_profile.json"), "w") as f:
        json.dump(agg, f, indent=1)


if __name__ == "__main__":
    main()
