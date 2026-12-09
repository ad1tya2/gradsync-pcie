"""bench/mem_peak.py: allocator-snapshot replay (synthetic dict with hand-computed answers, a truncated ring buffer,
a real CUDA snapshot vs torch's own peak counter, and train.py --mem-snapshot end to end on 1 NCCL rank)."""
import json
import pickle
import socket

import pytest
import torch
import torch.distributed as dist

from bench import mem_peak

ROOT = "/repo"
F_TORCH = {"filename": "/venv/lib/python3.12/site-packages/torch/nn/functional.py", "line": 1, "name": "linear"}
F_MODEL = {"filename": f"{ROOT}/train/model.py", "line": 50, "name": "forward"}
F_STEP = {"filename": f"{ROOT}/train/train.py", "line": 370, "name": "step"}
F_WRAP = {"filename": "C:\\src\\repo\\train\\delta_z.py", "line": 10, "name": "wrap"}
F_GQ = {"filename": f"{ROOT}/train/delta_z.py", "line": 200, "name": "gquantize"}


def _e(action, addr, size, label, frames=(), stream=0):
    return {"action": action, "addr": addr, "size": size, "stream": stream, "user_metadata": label,
            "frames": list(frames)}


def _synthetic():
    """End state: A (100 B, allocated before recording) and C (50 B, delta_z.wrap at init) in one 1000 B segment.
    P (70 B) was allocated before recording and is freed in step 1. Hand-computed: step 0 peaks at 720 B (event 3,
    s0/m0/bwd, reserved 1500); step 1 peaks at 480 B (event 17, s1/opt; 250 B of it pending free)."""
    ev = [
        _e("alloc", 100, 50, "init", [F_WRAP, F_STEP]),                       # 0  C
        _e("alloc", 200, 200, "s0/m0/fwd", [F_TORCH, F_MODEL, F_STEP]),       # 1  X
        _e("segment_map", 1000, 500, "s0/m0/bwd"),                            # 2
        _e("alloc", 1000, 300, ""),                                           # 3  Y (autograd thread: no label)
        _e("free_requested", 200, 200, "s0/m0/bwd"),                          # 4
        _e("free_completed", 200, 200, "s0/m0/bwd"),                          # 5
        _e("alloc", 400, 30, "s0/opt", [F_GQ, F_STEP]),                       # 6  Z
        _e("free_requested", 1000, 300, "s0/opt"),                            # 7
        _e("free_completed", 1000, 300, "s0/opt"),                            # 8
        _e("free_requested", 400, 30, "s0/opt"),                              # 9
        _e("free_completed", 400, 30, "s0/opt"),                              # 10
        _e("segment_unmap", 1000, 500, "s0/opt"),                             # 11
        _e("alloc", 200, 250, "s1/m0/fwd", [F_TORCH, F_MODEL, F_STEP]),       # 12 X2
        _e("free_requested", 600, 70, "s1/m0/bwd"),                           # 13 P
        _e("free_completed", 600, 70, "s1/m0/bwd"),                           # 14
        _e("alloc", 400, 60, "s1/m0/bwd", [F_GQ], stream=7),                  # 15 Z2 on a side stream
        _e("free_requested", 200, 250, "s1/m0/bwd"),                          # 16 X2 pending
        _e("alloc", 700, 20, "s1/opt", [F_STEP]),                             # 17 W -> peak 480
        _e("free_completed", 200, 250, "s1/opt"),                             # 18
        _e("free_requested", 700, 20, "s1/opt"),                              # 19
        _e("free_completed", 700, 20, "s1/opt"),                              # 20
        _e("free_requested", 400, 60, "s1/opt", stream=7),                    # 21
        _e("free_completed", 400, 60, "s1/opt", stream=7),                    # 22
    ]
    seg = {"device": 0, "address": 0, "total_size": 1000, "stream": 0, "blocks": [
        {"address": 0, "size": 100, "requested_size": 100, "state": "active_allocated", "frames": []},
        {"address": 100, "size": 512, "requested_size": 50, "state": "active_allocated", "frames": [F_WRAP, F_STEP]},
        {"address": 612, "size": 388, "requested_size": 70, "state": "inactive", "frames": []}]}
    return {"segments": [seg], "device_traces": [ev], "allocator_settings": {"expandable_segments": True}}


def test_synthetic_replay_hand_computed():
    r = mem_peak.analyze(_synthetic())
    assert r["consistent"] and not r["replay_problems"] and not r["ring_truncated"] and r["labels_inherited"] == 1
    assert r["start_active_bytes"] == 170 and r["start_reserved_bytes"] == 1000  # A + P; the map/unmap cancel
    s0, s1 = r["steps"]
    assert (s0["peak_active_bytes"], s0["peak_event"], s0["peak_phase"]) == (720, 3, "s0/m0/bwd")
    assert s0["max_reserved_bytes"] == 1500 and (s0["segment_up"], s0["segment_up_bytes"]) == (1, 500)
    assert (s0["segment_down"], s0["segment_down_bytes"]) == (1, 500) and s0["complete"] and s1["complete"]
    assert r["scope"] == "step 1"
    pk = r["peak"]
    assert (pk["event"], pk["phase"], pk["active_bytes"], pk["allocated_bytes"], pk["reserved_bytes"]) == \
        (17, "s1/opt", 480, 230, 1000)
    assert pk["reserved_minus_active"] == 520
    assert {s["stream"]: (s["active_bytes"], s["reserved_bytes"]) for s in pk["by_stream"]} == \
        {0: (420, 1000), 7: (60, 0)}
    g = {x["group"]: (x["bytes"], x["count"], x["bytes_this_step"]) for x in r["groups"]}
    assert g == {"allocated before recording started": (100, 1, 0), "train/delta_z.py:wrap": (50, 1, 0),
                 "train/model.py:forward": (250, 1, 250), "train/delta_z.py:gquantize": (60, 1, 60),
                 "train/train.py:step [opt]": (20, 1, 20)}
    sv = {x["group"]: x["saving_bytes"] for x in r["groups"]}  # live at the peak overstates gquantize's saving
    assert sv == {"allocated before recording started": 100, "train/delta_z.py:wrap": 50,
                  "train/model.py:forward": 250, "train/delta_z.py:gquantize": 10, "train/train.py:step [opt]": 10}
    rp = r["reserved_peak_trace"]
    assert (rp["event"], rp["action"], rp["phase"], rp["reserved_bytes"], rp["active_bytes"]) == \
        (2, "segment_map", "s0/m0/bwd", 1500, 420)
    assert r["reserved_peak_in_scope"]["reserved_bytes"] == 1000 and r["oom_events"] == 0
    assert [t["bytes"] for t in r["top"]] == [250, 100, 60, 50, 20]
    assert r["top"][0]["pending_free"] and r["top"][0]["alloc_phase"] == "s1/m0/fwd"
    assert r["top"][0]["frames"].startswith("functional.py:1:linear < train/model.py:50:forward")
    ph = {p["phase"]: p["peak_active_bytes"] for p in r["phases"]}
    assert ph == {"s1/m0/fwd": 470, "s1/m0/bwd": 470, "s1/opt": 480}
    assert r["trace_peak_active_bytes"] == 720 and r["trace_max_reserved_bytes"] == 1500
    # step 0 on request: Y has no Python frame -> autograd group split by phase
    r0 = mem_peak.analyze(_synthetic(), step=0)
    g0 = {x["group"]: x["bytes"] for x in r0["groups"]}
    assert r0["peak"]["active_bytes"] == 720 and r0["peak"]["own_label"] == "" and g0["no Python frame (autograd engine / C++) [bwd]"] == 300
    assert g0["allocated before the first retained event (before recording or ring buffer full)"] == 70


def test_truncated_ring_buffer():
    snap = _synthetic()
    snap["device_traces"][0] = snap["device_traces"][0][3:]  # lost: C's alloc, X's alloc, the segment map
    r = mem_peak.analyze(snap)
    assert r["ring_truncated"] and r["consistent"] and not r["replay_problems"] and r["first_label"] == "s0/m0/bwd"
    assert not r["steps"][0]["complete"] and r["steps"][1]["complete"] and r["scope"] == "step 1"
    assert r["start_reserved_bytes"] == 1500
    assert r["peak"]["active_bytes"] == 480 and r["peak"]["event"] == 14
    g = {x["group"]: x["bytes"] for x in r["groups"]}
    assert g["train/delta_z.py:wrap"] == 50  # frames survive in the end-state block


def test_cli_writes_json_and_md(tmp_path):
    p = tmp_path / "s.pickle"
    p.write_bytes(pickle.dumps(_synthetic()))
    doc = mem_peak.main([str(p), "--out", str(tmp_path / "o.json"), "--md", str(tmp_path / "o.md"), "--no-meta"])
    assert doc["peak"]["active_bytes"] == 480
    assert json.loads((tmp_path / "o.json").read_text())["kind"] == "mem_peak"
    md = (tmp_path / "o.md").read_text()
    assert "train/delta_z.py:gquantize" in md and "consistent with the end state" in md


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@needs_cuda
def test_real_cuda_snapshot_matches_torch_peak():
    """Pre-existing tensor freed mid-recording + a ring buffer too small for the whole run: the last step's peak
    equals torch.cuda.max_memory_allocated (all sizes are 512 B multiples >= 1 MB, so requested == block size)."""
    dev = torch.device("cuda", 0)
    torch.cuda.synchronize()
    pre = torch.empty(8 << 20, dtype=torch.uint8, device=dev)
    torch.cuda.reset_peak_memory_stats(dev)
    mem = torch.cuda.memory
    mem._record_memory_history(max_entries=40, stacks="python")
    try:
        mem._set_memory_metadata("init")
        for k in range(3):
            mem._set_memory_metadata(f"s{k}/m0/fwd")
            xs = [torch.empty((k + 2) << 20, dtype=torch.uint8, device=dev) for _ in range(5)]
            mem._set_memory_metadata(f"s{k}/m0/bwd")
            if k == 1:
                del pre
            y = torch.empty(16 << 20, dtype=torch.uint8, device=dev)
            del xs
            mem._set_memory_metadata(f"s{k}/opt")
            del y
        torch.cuda.synchronize()
        snap = mem._snapshot()
    finally:
        mem._record_memory_history(enabled=None)
        mem._set_memory_metadata("")
    r = mem_peak.analyze(snap, device=0)
    assert r["consistent"] and r["ring_truncated"] and r["scope"] == "step 2"
    peak = torch.cuda.max_memory_allocated(dev)
    assert abs(r["peak"]["allocated_bytes"] - peak) < (1 << 20), (r["peak"]["allocated_bytes"], peak)
    assert r["peak"]["phase"] == "s2/m0/bwd"
    assert r["end_active_bytes"] <= torch.cuda.memory_allocated(dev) < r["end_active_bytes"] + (1 << 20)


def _port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.skipif(not torch.cuda.is_available() or not dist.is_nccl_available(), reason="needs CUDA + NCCL")
def test_train_mem_snapshot_dz_end_to_end(tmp_path):
    from train import delta_z
    from train.train import parse_args, run
    if delta_z.triton is None:
        pytest.skip("needs Triton")
    snap, out = tmp_path / "mem" / "dz.pickle", tmp_path / "dz.json"
    # in a full pytest run, earlier tests in this process can leave CUDA tensors alive; they show up as
    # "allocated before recording started" and are not this run's
    pre = torch.cuda.memory_allocated()
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{_port()}", rank=0, world_size=1)
    try:
        run(parse_args(["--model", "tiny", "--device", "cuda", "--precision", "fp16", "--strategy", "dz",
                        "--dz-bits", "8", "--micro-batch", "2", "--grad-accum", "2", "--warmup", "3", "--windows", "1",
                        "--window-steps", "2", "--mem-snapshot", str(snap), "--out", str(out)]))
    finally:
        dist.destroy_process_group()
    res = json.loads(out.read_text())
    assert res["status"] == "ok" and res["config"]["mem_snapshot"] == str(snap)
    doc = mem_peak.main([str(snap), "--out", str(tmp_path / "m.json"), "--md", str(tmp_path / "m.md"),
                         "--run-json", str(out), "--no-meta"])
    assert doc["consistent"] and not doc["ring_truncated"] and doc["first_label"] == "init"
    assert [s["step"] for s in doc["steps"]] == [0, 1, 2] and all(s["complete"] for s in doc["steps"])
    assert doc["scope"] == "step 2"
    phases = [p["phase"] for p in doc["phases"]]
    assert phases == ["s2/m0/fwd", "s2/m0/bwd", "s2/m1/fwd", "s2/m1/bwd", "s2/opt"], phases
    groups = [g["group"] for g in doc["groups"]]
    assert any(g.startswith("train/delta_z.py:") for g in groups), groups
    assert doc["peak"]["allocated_bytes"] <= res["ranks"][0]["max_mem_alloc_gb"] * 2 ** 30 + (1 << 20)
    assert "allocated before recording started" not in groups or \
        next(g for g in doc["groups"] if g["group"] == "allocated before recording started")["bytes"] < pre + (1 << 20)
