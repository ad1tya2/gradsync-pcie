"""Per-bucket DDP timeline: when each bucket's gradients became ready, when its reduction was launched, when it was done.

    tracer = BucketTracer(model, device)                 # registers per-parameter grad-ready hooks (idle by default)
    ddp.register_comm_hook(*tracer.wrap(state, hook))    # wraps any comm hook (stock all-reduce, noop, a scheduler)
    tracer.begin_step()                                  # step origin t0; arms recording
    ... forward / backward / optimizer ...
    row = tracer.end_step()                              # syncs, returns the step's timeline (ms since t0)

Stamps are CUDA events on GPU (read after a synchronize, so no host syncs inside backward) and perf_counter() on CPU.
  ready  : register_post_accumulate_grad_hook fires after a parameter's .grad is accumulated (before DDP marks it
           ready); the event is recorded on the backward stream, so it completes when that gradient exists on the GPU.
  launch : event at comm-hook entry, i.e. when DDP hands the bucket over (DDP launches buckets strictly in index order).
  done   : event recorded inside the hook future's .then() callback. For a CUDA future (NCCL) torch runs the callback
           on a pool stream that first waits on the work's completion events, so the event fires when the all-reduce
           kernel has finished. For an already-completed future (noop hook) done == launch.
Derived per bucket: ready = last param ready, gap = launch - ready (bucket ready but held back by in-order launch),
fill_wait = launch - first param ready (time a smaller bucket could save), comm_start = max(launch, previous bucket's
done) (one NCCL stream, buckets reduce one after another), comm = done - comm_start.
Per step: backward_end = last parameter ready, tail = last bucket done - backward_end (exposed post-backward comm).

Overhead when installed but not armed: one Python call per parameter per backward plus the hook wrapper. Only steps
between begin_step() and end_step() record anything. Bucket membership is only meaningful from iteration 2 on (DDP
rebuilds buckets in gradient-ready order after iteration 1); callers trace after warmup.
"""
import re
import threading
import time

import torch


class BucketTracer:
    def __init__(self, model, device):
        self.cuda = torch.device(device).type == "cuda"
        self.names = {id(p): n for n, p in model.named_parameters()}  # tied weights appear once
        self.armed = False
        self._lock = threading.Lock()  # gloo/NCCL future callbacks may run on another thread
        self._handles = [p.register_post_accumulate_grad_hook(self._on_ready)
                         for p in model.parameters() if p.requires_grad]
        self._reset()

    # -- stamps ---------------------------------------------------------------------------------
    def _stamp(self):
        if self.cuda:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()  # on the current stream of the calling context
            return ev
        return time.perf_counter()

    def _ms(self, s):
        return self.t0.elapsed_time(s) if self.cuda else (s - self.t0) * 1e3

    # -- hooks ----------------------------------------------------------------------------------
    def _on_ready(self, p):
        if self.armed:
            st = self._stamp()
            with self._lock:
                self.ready[id(p)] = st

    def wrap(self, state, hook):
        """Return (state, wrapped_hook) recording launch/done around `hook(state, bucket) -> Future[Tensor]`."""

        def traced(st, bucket):
            if not self.armed:
                return hook(st, bucket)
            rec = {"index": bucket.index(), "is_last": bucket.is_last(), "launch": self._stamp(),
                   "bytes": bucket.buffer().numel() * bucket.buffer().element_size(),
                   "params": [id(p) for p in bucket.parameters()]}
            with self._lock:
                self.buckets.append(rec)
            fut = hook(st, bucket)

            def done(f):
                rec["done"] = self._stamp()
                return f.value()

            return fut.then(done)

        return state, traced

    def remove(self):
        for h in self._handles:
            h.remove()

    # -- per step -------------------------------------------------------------------------------
    def _reset(self):
        self.ready, self.buckets, self.t0 = {}, [], None

    def begin_step(self):
        self._reset()
        self.t0 = self._stamp()
        self.armed = True

    def end_step(self):
        end = self._stamp()
        self.armed = False
        if self.cuda:
            torch.cuda.synchronize()
        ready = {pid: self._ms(s) for pid, s in self.ready.items()}
        rows = []
        prev_done = 0.0
        for b in sorted(self.buckets, key=lambda r: r["index"]):
            if "done" not in b:
                raise RuntimeError(f"bucket {b['index']} has no done stamp (hook future never completed?)")
            rt = [ready[p] for p in b["params"] if p in ready]
            launch, done = self._ms(b["launch"]), self._ms(b["done"])
            start = max(launch, prev_done)
            names = [self.names.get(p, "?") for p in b["params"]]
            rows.append({
                "index": b["index"], "is_last": b["is_last"], "bytes": b["bytes"], "n_params": len(names),
                "layers": layer_span(names), "params": names,
                "ready_first_ms": min(rt) if rt else None, "ready_ms": max(rt) if rt else None,
                "launch_ms": launch, "done_ms": done,
                "gap_ms": launch - max(rt) if rt else None, "fill_wait_ms": launch - min(rt) if rt else None,
                "comm_start_ms": start, "comm_ms": done - start,
            })
            prev_done = max(prev_done, done)
        step_ms = self._ms(end)
        bwd_end = max(ready.values()) if ready else None
        last_done = max((r["done_ms"] for r in rows), default=None)
        out = {"step_ms": step_ms, "backward_end_ms": bwd_end, "last_done_ms": last_done,
               "tail_ms": (last_done - bwd_end) if rows and bwd_end is not None else None,
               "sum_gap_ms": sum(r["gap_ms"] or 0.0 for r in rows), "n_buckets": len(rows), "buckets": rows}
        self._reset()
        return out


def layer_span(names):
    """Compress parameter names into the modules they belong to, e.g. ['h.10', 'h.11', 'ln_f', 'wte']."""
    seen = []
    for n in names:
        m = re.match(r"(?:transformer\.)?(h\.\d+|[a-z_]+)", n)
        key = m.group(1) if m else n
        if key not in seen:
            seen.append(key)
    return seen


def sanity_problems(step, tol_ms=0.05):
    """Ordering checks for one end_step() row: ready <= launch <= done per bucket. Returns a list of strings."""
    probs = []
    for r in step["buckets"]:
        if r["ready_ms"] is not None and r["launch_ms"] < r["ready_ms"] - tol_ms:
            probs.append(f"bucket {r['index']}: launch {r['launch_ms']:.3f} < ready {r['ready_ms']:.3f}")
        if r["done_ms"] < r["launch_ms"] - tol_ms:
            probs.append(f"bucket {r['index']}: done {r['done_ms']:.3f} < launch {r['launch_ms']:.3f}")
        if r["done_ms"] > step["step_ms"] + tol_ms:
            probs.append(f"bucket {r['index']}: done {r['done_ms']:.3f} after step end {step['step_ms']:.3f}")
    return probs
