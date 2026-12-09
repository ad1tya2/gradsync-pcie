"""Where does a run's peak GPU memory sit? Replays a CUDA allocator snapshot from train.py --mem-snapshot.

    python bench/mem_peak.py SNAPSHOT.pickle --out x.json --md x.md [--run-json run.json] [--device N]

train.py --mem-snapshot (rank 0) records allocator history from model build through the warmup and tags every event
with a phase label (user_metadata): init, s<k>/m<j>/fwd, s<k>/m<j>/bwd, s<k>/opt, end.

Replay:
  - Anchor = the snapshot's `segments` (state at dump time): active blocks (active_allocated / active_pending_free)
    and segment sizes. Walking the trace backwards from there gives the state before the first retained event, so
    tensors allocated before recording (or before a full ring buffer's window) are counted. The forward replay must
    end at the anchor again (`consistent` in the JSON).
  - active bytes = alloc .. free_completed (memory the allocator cannot reuse yet); allocated = alloc ..
    free_requested (torch's allocated_bytes); reserved = segment_alloc/segment_map - segment_free/segment_unmap.
  - Sizes are the trace's REQUESTED bytes, not the allocator's rounded block sizes (a few hundred bytes per tensor,
    more where a block was not split), so they read slightly below torch.cuda.max_memory_allocated.
  - Peak = max of active bytes after an event, within the last complete step (labels s<k>/...); the per-step table
    shows whether the last warmup step is representative.
Live allocations at the peak are grouped by the innermost frame in our code (train/delta_z.py:<func>, ...). Tensors
from the autograd engine have no Python frame; they and train.py:step are split by the phase they were allocated in.
"""
import argparse
import json
import os
import pickle
import re
import sys
from collections import defaultdict

SEG_UP = ("segment_alloc", "segment_map")
SEG_DOWN = ("segment_free", "segment_unmap")
OUR = re.compile(r"(?:^|/)((?:train|bench|reorder|matmul|compression|env)/[^/]+\.py)$")
STEP = re.compile(r"^s(\d+)/")
GB, MB = 2 ** 30, 2 ** 20


class Blk:
    __slots__ = ("size", "frames", "label", "stream", "origin", "pending", "idx")

    def __init__(self, size, frames, label, stream, origin, pending=False, idx=None):
        self.size, self.frames, self.label, self.stream = size, frames or [], label, stream
        self.origin, self.pending, self.idx = origin, pending, idx

    def copy(self):
        return Blk(self.size, self.frames, self.label, self.stream, self.origin, self.pending, self.idx)


# -- snapshot access ----------------------------------------------------------------------------
def pick_device(snap, device=None):
    traces = snap.get("device_traces") or []
    if device is None:
        device = max(range(len(traces)), key=lambda d: len(traces[d])) if traces else 0
    return device, (traces[device] if device < len(traces) else [])


def end_state(snap, device):
    """Active blocks and reserved bytes per stream at dump time."""
    live, reserved = {}, defaultdict(int)
    for seg in snap.get("segments", []):
        if seg.get("device", device) != device:
            continue
        reserved[seg.get("stream", 0)] += seg["total_size"]
        for b in seg.get("blocks", []):
            st = b.get("state", "")
            if st.startswith("active"):
                size = b.get("requested_size") or b["size"]
                live[b["address"]] = Blk(size, b.get("frames"), None, seg.get("stream", 0), "end",
                                         pending=st == "active_pending_free")
    return live, dict(reserved)


def rewind(events, live_end, reserved_end):
    """State before events[0], from the end state and the trace walked backwards."""
    live = {a: b.copy() for a, b in live_end.items()}
    reserved = defaultdict(int, reserved_end)
    problems = defaultdict(int)
    for e in reversed(events):
        act, addr = e["action"], e.get("addr")
        if act == "alloc":
            if live.pop(addr, None) is None:
                problems["alloc_of_non_live_block"] += 1
        elif act == "free_requested":
            if addr in live:
                live[addr].pending = False
        elif act == "free_completed":
            if addr in live:
                problems["free_of_live_block"] += 1
            live[addr] = Blk(e["size"], [], None, e.get("stream", 0), "pre-window", pending=True)
        elif act in SEG_UP:
            reserved[e.get("stream", 0)] -= e["size"]
        elif act in SEG_DOWN:
            reserved[e.get("stream", 0)] += e["size"]
    return live, dict(reserved), dict(problems)


def label_of(e):
    return e.get("user_metadata") or ""


def fill_labels(events):
    """user_metadata is per thread: the autograd engine's thread logs ''. Such events get the label set last on the
    main thread (it is blocked in backward() meanwhile). Returns (labels, number filled)."""
    out, last, filled = [], "", 0
    for e in events:
        lab = label_of(e)
        if lab:
            last = lab
        else:
            lab, filled = last, filled + (1 if last else 0)
        out.append(lab)
    return out, filled


def replay(events, live0, reserved0, stop=None, labels=None, without=None):
    """Forward replay. Returns (series, live, reserved, peak_without): series = per event (active, allocated,
    reserved) after it; with stop=i, replay ends after event i and the live dict is the state at that point.
    without=(lo, hi, groups): peak_without[g] = max over events lo..hi of (active - live bytes of group g), i.e. the
    step's peak if group g's tensors did not exist (everything else unchanged)."""
    live = {a: b.copy() for a, b in live0.items()}
    reserved = defaultdict(int, reserved0)
    active = sum(b.size for b in live.values())
    alloc = sum(b.size for b in live.values() if not b.pending)
    res = sum(reserved.values())
    series = []
    gbytes, peak_without = defaultdict(int), {}
    if without:
        for b in live.values():
            gbytes[group_of(b)] += b.size
        peak_without = {g: 0 for g in without[2]}
    for i, e in enumerate(events):
        act, addr = e["action"], e.get("addr")
        if act == "alloc":
            old = live.get(addr)
            if old is not None:  # inconsistent trace: drop the stale block
                active -= old.size
                alloc -= 0 if old.pending else old.size
                if without:
                    gbytes[group_of(old)] -= old.size
            b = live[addr] = Blk(e["size"], e.get("frames"), labels[i] if labels else label_of(e),
                                 e.get("stream", 0), "trace", idx=i)
            active += e["size"]
            alloc += e["size"]
            if without:
                gbytes[group_of(b)] += b.size
        elif act == "free_requested":
            b = live.get(addr)
            if b is not None and not b.pending:
                b.pending = True
                alloc -= b.size
        elif act == "free_completed":
            b = live.pop(addr, None)
            if b is not None:
                active -= b.size
                alloc -= 0 if b.pending else b.size
                if without:
                    gbytes[group_of(b)] -= b.size
        elif act in SEG_UP:
            reserved[e.get("stream", 0)] += e["size"]
            res += e["size"]
        elif act in SEG_DOWN:
            reserved[e.get("stream", 0)] -= e["size"]
            res -= e["size"]
        series.append((active, alloc, res))
        if without and without[0] <= i <= without[1]:
            for g in peak_without:
                peak_without[g] = max(peak_without[g], active - gbytes[g])
        if stop is not None and i == stop:
            break
    return series, live, dict(reserved), peak_without


# -- grouping -----------------------------------------------------------------------------------
def _norm(fn):
    return (fn or "").replace("\\", "/")


def our_frame(frames):
    for f in frames or []:
        fn = _norm(f.get("filename"))
        if "site-packages" in fn or "dist-packages" in fn:
            continue
        m = OUR.search(fn)
        if m:
            return f"{m.group(1)}:{f.get('name')}"
    return None


def phase_kind(label):
    if not label:
        return "?"
    m = STEP.match(label)
    return label[m.end():].split("/")[-1] if m else label


def group_of(b):
    if b.origin == "pre-window":
        return "allocated before the first retained event (before recording or ring buffer full)"
    key = our_frame(b.frames)
    if key is None:
        if b.origin == "end" and not b.frames:
            return "allocated before recording started"
        key = ("no Python frame (autograd engine / C++)" if not b.frames else
               f"other: {os.path.basename(_norm(b.frames[0].get('filename')))}:{b.frames[0].get('name')}")
        return f"{key} [{phase_kind(b.label)}]"
    if key == "train/train.py:step":
        return f"{key} [{phase_kind(b.label)}]"
    return key


def fmt_frames(frames, n=4):
    out = []
    for f in (frames or [])[:n]:
        fn = _norm(f.get("filename"))
        m = OUR.search(fn)
        short = m.group(1) if m else os.path.basename(fn)
        out.append(f"{short}:{f.get('line')}:{f.get('name')}")
    return " < ".join(out)


# -- analysis -----------------------------------------------------------------------------------
def step_ranges(labels):
    rng = {}
    for i, lab in enumerate(labels):
        m = STEP.match(lab)
        if m:
            k = int(m.group(1))
            lo, hi = rng.get(k, (i, i))
            rng[k] = (min(lo, i), max(hi, i))
    return rng


def _point(events, labels, series, live0, res0, i):
    """State after event i: totals, per stream, what triggered it. Returns (dict, live blocks)."""
    _, live, res, _ = replay(events, live0, res0, stop=i, labels=labels)
    act, alc, rsv = series[i]
    by_stream = defaultdict(lambda: [0, 0])
    for b in live.values():
        by_stream[b.stream][0] += b.size
    for st, r in res.items():
        by_stream[st][1] += r
    e = events[i]
    return {
        "event": i, "phase": labels[i], "own_label": label_of(e), "action": e["action"], "stream": e.get("stream", 0),
        "trigger": {"size": e.get("size"), "frames": fmt_frames(e.get("frames"), 6)},
        "active_bytes": act, "allocated_bytes": alc, "reserved_bytes": rsv, "reserved_minus_active": rsv - act,
        "by_stream": [{"stream": st, "active_bytes": a, "reserved_bytes": r}
                      for st, (a, r) in sorted(by_stream.items(), key=lambda kv: -kv[1][1])],
    }, live


def _groups(live, lo, upto):
    groups = {}
    for b in live.values():
        k = group_of(b)
        g = groups.setdefault(k, {"group": k, "bytes": 0, "count": 0, "bytes_this_step": 0, "largest": 0})
        g["bytes"] += b.size
        g["count"] += 1
        g["largest"] = max(g["largest"], b.size)
        if b.idx is not None and lo <= b.idx <= upto:
            g["bytes_this_step"] += b.size
    return sorted(groups.values(), key=lambda g: -g["bytes"])


def analyze(snap, device=None, top=15, step=None):
    device, events = pick_device(snap, device)
    live_end, res_end = end_state(snap, device)
    live0, res0, problems = rewind(events, live_end, res_end)
    labels, filled = fill_labels(events)
    series, live_fin, res_fin, _ = replay(events, live0, res0, labels=labels)
    consistent = ({a: b.size for a, b in live_fin.items()} == {a: b.size for a, b in live_end.items()}
                  and sum(res_fin.values()) == sum(res_end.values()))
    first_label = next((lab for lab in labels if lab), "")
    truncated = bool(events) and first_label != "init"  # train.py labels everything from model build on
    rng = step_ranges(labels)
    n = len(events)

    steps = []
    for k in sorted(rng):
        lo, hi = rng[k]
        # train.py dumps after the last step (and a barrier); only the oldest step of a full ring can be cut
        complete = not (truncated and k == min(rng, key=lambda j: rng[j][0]))
        seg = [e for e in events[lo:hi + 1] if e["action"] in SEG_UP + SEG_DOWN]
        pk = max(range(lo, hi + 1), key=lambda i: series[i][0])
        steps.append({
            "step": k, "first_event": lo, "last_event": hi, "complete": complete,
            "peak_active_bytes": series[pk][0], "peak_event": pk, "peak_phase": labels[pk],
            "max_allocated_bytes": max(series[i][1] for i in range(lo, hi + 1)),
            "max_reserved_bytes": max(series[i][2] for i in range(lo, hi + 1)),
            "start_reserved_bytes": series[lo - 1][2] if lo else sum(res0.values()),
            "segment_up": sum(1 for e in seg if e["action"] in SEG_UP),
            "segment_up_bytes": sum(e["size"] for e in seg if e["action"] in SEG_UP),
            "segment_down": sum(1 for e in seg if e["action"] in SEG_DOWN),
            "segment_down_bytes": sum(e["size"] for e in seg if e["action"] in SEG_DOWN),
            "oom_events": sum(1 for e in events[lo:hi + 1] if e["action"] == "oom"),
        })
    done = [s for s in steps if s["complete"]]
    if step is not None:
        chosen = next((s for s in steps if s["step"] == step), None)
    else:
        chosen = done[-1] if done else None
    if chosen is not None:
        lo, hi = chosen["first_event"], chosen["last_event"]
        scope = f"step {chosen['step']}"
    else:
        lo, hi = 0, n - 1
        scope = "whole trace (no complete step label found)"
    out = {
        "device": device, "n_events": n, "first_label": first_label, "ring_truncated": truncated,
        "consistent": consistent, "replay_problems": problems, "labels_inherited": filled,
        "start_active_bytes": sum(b.size for b in live0.values()), "start_reserved_bytes": sum(res0.values()),
        "end_active_bytes": sum(b.size for b in live_end.values()), "end_reserved_bytes": sum(res_end.values()),
        "allocator_settings": snap.get("allocator_settings"),
        "steps": steps, "scope": scope,
        "trace_peak_active_bytes": max((s[0] for s in series), default=0),
        "trace_max_reserved_bytes": max((s[2] for s in series), default=0),
        "oom_events": sum(1 for e in events if e["action"] == "oom"),
    }
    if not n:
        out["peak"] = None
        return out
    pk = max(range(lo, hi + 1), key=lambda i: series[i][0])
    out["peak"], live = _point(events, labels, series, live0, res0, pk)
    out["peak"]["max_reserved_in_scope"] = max(series[i][2] for i in range(lo, hi + 1))
    # where reserved memory peaks: in scope and over the whole trace
    for key, a, b in (("reserved_peak_in_scope", lo, hi), ("reserved_peak_trace", 0, n - 1)):
        rp = max(range(a, b + 1), key=lambda i: series[i][2])
        out[key], rlive = _point(events, labels, series, live0, res0, rp)
        out[key]["groups"] = _groups(rlive, lo, rp)[:10]
    # phase table within the scope
    phases = {}
    for i in range(lo, hi + 1):
        lab = labels[i]
        p = phases.setdefault(lab, {"phase": lab, "first_event": i, "peak_active_bytes": 0, "max_reserved_bytes": 0})
        p["peak_active_bytes"] = max(p["peak_active_bytes"], series[i][0])
        p["max_reserved_bytes"] = max(p["max_reserved_bytes"], series[i][2])
    out["phases"] = sorted(phases.values(), key=lambda p: p["first_event"])
    # groups at the peak, and the step's peak if a group's tensors did not exist (live-at-peak overstates the saving
    # when another moment of the step is almost as high without that group)
    groups = _groups(live, lo, pk)
    _, _, _, without = replay(events, live0, res0, labels=labels, without=(lo, hi, {g["group"] for g in groups}))
    for g in groups:
        g["peak_without_bytes"] = without[g["group"]]
        g["saving_bytes"] = out["peak"]["active_bytes"] - without[g["group"]]
    out["groups"] = groups
    out["top"] = [{"bytes": b.size, "group": group_of(b), "alloc_phase": b.label, "stream": b.stream,
                   "pending_free": b.pending, "frames": fmt_frames(b.frames)}
                  for b in sorted(live.values(), key=lambda b: -b.size)[:top]]
    out["live_count"] = len(live)
    return out


# -- report -------------------------------------------------------------------------------------
def _gb(x):
    return f"{x / GB:.3f}"


def _mb(x):
    return f"{x / MB:.1f}"


def markdown(res, title, run_info=None):
    L = [f"# mem_peak: {title}", ""]
    pk = res.get("peak")
    L.append(f"Device {res['device']}, {res['n_events']} events, first label `{res['first_label']}`"
             f"{' (RING BUFFER FULL: early events lost)' if res['ring_truncated'] else ''}; replay "
             f"{'consistent with the end state' if res['consistent'] else 'INCONSISTENT with the end state'}"
             f"{', problems ' + json.dumps(res['replay_problems']) if res['replay_problems'] else ''}. "
             f"{res['labels_inherited']} events from other threads (autograd) carry the main thread's last label. "
             "Sizes are requested bytes (GB = 2^30)."
             f"{' **OOM events in the trace: ' + str(res['oom_events']) + '**' if res['oom_events'] else ''}")
    if run_info:
        L.append(f"Run JSON (rank 0, whole run): max allocated {run_info.get('max_mem_alloc_gb')} GB, max reserved "
                 f"{run_info.get('max_mem_reserved_gb')} GB.")
    L += ["", "## Steps", "", "| step | complete | peak active GB | peak phase | max alloc GB | max reserved GB | "
          "segment grow (n, MB) | release (n, MB) | OOM |", "|---:|:-:|---:|---|---:|---:|---:|---:|---:|"]
    for s in res["steps"]:
        L.append(f"| {s['step']} | {'y' if s['complete'] else 'n'} | {_gb(s['peak_active_bytes'])} | "
                 f"`{s['peak_phase']}` | {_gb(s['max_allocated_bytes'])} | {_gb(s['max_reserved_bytes'])} | "
                 f"{s['segment_up']}, {_mb(s['segment_up_bytes'])} | {s['segment_down']}, {_mb(s['segment_down_bytes'])} | "
                 f"{s['oom_events']} |")
    if not pk:
        return "\n".join(L) + "\n"
    L += ["", f"## Peak ({res['scope']})", "",
          f"- event {pk['event']} (`{pk['action']}`, phase `{pk['phase']}`"
          f"{'' if pk['own_label'] else ', autograd thread'}), triggered by {_mb(pk['trigger']['size'] or 0)} MB at "
          f"`{pk['trigger']['frames'] or 'no Python frame'}`",
          f"- active {_gb(pk['active_bytes'])} GB, allocated {_gb(pk['allocated_bytes'])} GB, reserved "
          f"{_gb(pk['reserved_bytes'])} GB: reserved - active = {_mb(pk['reserved_minus_active'])} MB; max reserved in "
          f"scope {_gb(pk['max_reserved_in_scope'])} GB",
          "", "| stream | active MB | reserved MB | reserved - active MB |", "|---|---:|---:|---:|"]
    for s in pk["by_stream"]:
        L.append(f"| {s['stream']} | {_mb(s['active_bytes'])} | {_mb(s['reserved_bytes'])} | "
                 f"{_mb(s['reserved_bytes'] - s['active_bytes'])} |")
    for key, what in (("reserved_peak_in_scope", "Reserved peak in scope"),
                      ("reserved_peak_trace", "Reserved peak over the whole trace")):
        r = res[key]
        L += ["", f"## {what}", "",
              f"- event {r['event']} (`{r['action']}` on stream {r['stream']}, phase `{r['phase']}`"
              f"{'' if r['own_label'] else ', autograd thread'}), {_mb(r['trigger']['size'] or 0)} MB at "
              f"`{r['trigger']['frames'] or 'no Python frame'}`",
              f"- reserved {_gb(r['reserved_bytes'])} GB, active {_gb(r['active_bytes'])} GB, allocated "
              f"{_gb(r['allocated_bytes'])} GB; per stream (active / reserved MB): "
              + ", ".join(f"{s['stream']}: {_mb(s['active_bytes'])} / {_mb(s['reserved_bytes'])}"
                          for s in r["by_stream"]),
              "- live groups (MB): " + "; ".join(f"{g['group']} {_mb(g['bytes'])}" for g in r["groups"][:6])]
    L += ["", "## Phases in scope", "", "| phase | peak active GB | max reserved GB |", "|---|---:|---:|"]
    for p in res["phases"]:
        L.append(f"| `{p['phase']}` | {_gb(p['peak_active_bytes'])} | {_gb(p['max_reserved_bytes'])} |")
    L += ["", f"## Live at the peak ({res['live_count']} tensors) by innermost frame in our code", "",
          "Saving = step peak minus the step's peak with that group's tensors absent (upper bound for removing it).",
          "", "| group | MB | tensors | of which allocated this step, MB | largest MB | saving MB |",
          "|---|---:|---:|---:|---:|---:|"]
    for g in res["groups"]:
        L.append(f"| {g['group']} | {_mb(g['bytes'])} | {g['count']} | {_mb(g['bytes_this_step'])} | "
                 f"{_mb(g['largest'])} | {_mb(g['saving_bytes'])} |")
    L += ["", "## Largest single allocations at the peak", "", "| MB | group | alloc phase | stream | frames (innermost first) |",
          "|---:|---|---|---|---|"]
    for t in res["top"]:
        L.append(f"| {_mb(t['bytes'])} | {t['group']} | `{t['alloc_phase'] or '-'}` | {t['stream']} | "
                 f"`{t['frames'] or '-'}` |")
    return "\n".join(L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("snapshot")
    p.add_argument("--out", required=True)
    p.add_argument("--md", default=None)
    p.add_argument("--run-json", default=None, help="train.py result JSON: its rank-0 max_mem_* go in the report")
    p.add_argument("--device", type=int, default=None)
    p.add_argument("--step", type=int, default=None, help="analyse this step label instead of the last complete one")
    p.add_argument("--top", type=int, default=15)
    p.add_argument("--no-meta", action="store_true", help="skip env.meta.collect_meta() (tests)")
    a = p.parse_args(argv)
    with open(a.snapshot, "rb") as f:
        snap = pickle.load(f)
    res = analyze(snap, a.device, a.top, a.step)
    run_info = None
    if a.run_json and os.path.exists(a.run_json):
        with open(a.run_json) as f:
            r = json.load(f)
        r0 = (r.get("ranks") or [{}])[0]
        run_info = {"path": a.run_json, "label": r.get("config", {}).get("label"),
                    "max_mem_alloc_gb": r0.get("max_mem_alloc_gb"), "max_mem_reserved_gb": r0.get("max_mem_reserved_gb"),
                    "step_ms": r.get("step_ms")}
    meta = None
    if not a.no_meta:
        from env.meta import collect_meta
        meta = collect_meta()
    doc = {"kind": "mem_peak", "snapshot": os.path.abspath(a.snapshot), "command": " ".join(sys.argv),
           "meta": meta, "run": run_info, **res}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="\n") as f:
        json.dump(doc, f, indent=1)
    md = markdown(res, os.path.basename(a.snapshot), run_info)
    if a.md:
        with open(a.md, "w", newline="\n") as f:
            f.write(md)
    pk = res.get("peak")
    if pk:
        print(f"[mem_peak] {a.snapshot}: {res['scope']} peak active {_gb(pk['active_bytes'])} GB reserved "
              f"{_gb(pk['reserved_bytes'])} GB at `{pk['phase']}`; top group {res['groups'][0]['group']} "
              f"{_mb(res['groups'][0]['bytes'])} MB; consistent={res['consistent']}", flush=True)
    return doc


if __name__ == "__main__":
    main()
