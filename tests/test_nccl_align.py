"""bench/nccl_align.py: the dz size arithmetic against train/delta_z.py, buffer alignment, and a CPU
dry run of the whole driver on 4 gloo processes. Correctness only."""
import json
import os
import socket

import pytest
import torch
import torch.multiprocessing as mp

from bench import nccl_align as NA


def test_group_numels_match_model():
    from train.model import CONFIGS, GPT
    for m in ("124M", "350M"):
        with torch.device("meta"):
            g = GPT(CONFIGS[m])
        blocks = list(g.transformer.h)
        assert NA.group_numels(m)[1][1] == sum(p.numel() for p in blocks[0].parameters())
        in_b = {p for b in blocks for p in b.parameters()}
        assert NA.group_numels(m)[0][1] == sum(p.numel() for p in g.parameters() if p not in in_b)


def test_residues_as_in_results_44():
    from train.delta_z import grow_bytes
    os.environ.pop("PAIA_DZ_A2A_PAD", None)
    z = {m: NA.dz_sizes(m) for m in ("350M", "774M")}
    assert all(g["payload"] % 16 == 4 for g in z["774M"]["groups"])  # 774M: every group 4 off
    g350 = z["350M"]["groups"]
    assert g350[0]["payload"] % 16 == 0 and all(g["payload"] % 16 == 8 for g in g350[1:])
    u350, u774 = z["350M"]["units"], z["774M"]["units"]
    assert u350[0]["name"] == "root-h.2" and u350[0]["bytes"] % 16 == 8  # unit 0 8 bytes off
    assert u350[-1]["name"] == "h.23" and u350[-1]["bytes"] % 16 == 8
    assert u774[-1]["name"] == "h.35" and u774[-1]["bytes"] % 16 == 4 and u774[0]["bytes"] % 16 == 0
    for m in z:
        for g in z[m]["groups"]:
            assert g["payload_pad"] == grow_bytes(g["S"], 128) and g["S"] % 128 == 0
        assert all(u["bytes_pad"] % 16 == 0 for u in z[m]["units"])
    assert z["774M"]["groups"][1]["payload"] == 5073156  # 42: S + S/32 bytes per 774M block


def test_variants():
    base, v = NA.size_variants("a2a", 5073156, 5073168, NA.RESIDUES + NA.A2A_EXTRA)
    assert base % 256 == 0 and base == 5073152
    d = dict(v)
    assert d["r4"] == d["real"] == 5073156 and d["real_pad"] == 5073168 and d["r128"] - d["r0"] == 128
    base, v = NA.size_variants("rs", 4919424, 4919424, NA.RS_RESIDUES)
    assert base % 128 == 0 and [lb for lb, _ in v] == [f"r{r}" for r in NA.RS_RESIDUES]  # real == r0: no extra row
    ov = NA.offset_variants([1, 4])
    assert ov[0] == ("o0", 0, "none") and len(ov) == 7 and ("o4_in", 4, "in") in ov
    for dt, es in ((torch.uint8, 1), (torch.float16, 2)):
        for off in (0, 1, 2, 4, 8):
            x = NA.aligned_view(1000, dt, off, "cpu")
            assert x.numel() == 1000 and x.dtype == dt and x.data_ptr() % 256 == off * es


def test_plan_deterministic_and_filtered():
    import argparse
    a = argparse.Namespace(ops="a2a,ag,rs", sweeps="size,offset", groups=None, residues=None, no_real=False,
                           offsets="0,1,2,4,8,16", scale=1.0)
    b1, b2 = NA.plan(a, 4), NA.plan(a, 4)
    assert [(x[0], x[1], x[2], len(x[5])) for x in b1] == [(x[0], x[1], x[2], len(x[5])) for x in b2]
    names = {(x[0], x[1], x[2]) for x in b1}
    assert ("ag", "size", "350M_unit0") in names and ("a2a", "offset", "774M_block") in names
    for op, sweep, group, real, real_pad, vs in b1:
        if sweep == "offset":
            assert all(v["n"] * NA.elem_size(op) % 256 == 0 for v in vs)
            if op == "rs":
                assert {v["offset_bytes"] for v in vs} == {0, 2, 4, 8, 16}
        else:
            assert vs[0]["label"] == "r0" and vs[0]["residue_bytes"] == 0
    a.groups, a.sweeps = "774M_block", "size"
    assert {x[2] for x in NA.plan(a, 4)} == {"774M_block"}


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _worker(rank, port, out, ops):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE="4",
                      LOCAL_RANK=str(rank))
    torch.set_num_threads(1)
    NA.main(["--out-dir", out, "--tag", "cpu", "--backend", "gloo", "--device", "cpu", "--scale", "1e-4",
             "--reps", "2", "--warmup", "1", "--ops", ops, "--offsets", "0,1,4"])


@pytest.mark.parametrize("ops", ["a2a,ag", "rs"])
def test_cpu_dry_run(tmp_path, ops):
    mp.start_processes(_worker, args=(_free_port(), str(tmp_path), ops), nprocs=4, start_method="spawn")
    r = json.loads((tmp_path / "align_cpu.json").read_text())
    assert r["world"] == 4 and r["meta"]["hostname"]
    assert {b["op"] for b in r["blocks"]} == set(ops.split(","))
    for b in r["blocks"]:
        for v in b["variants"]:
            assert v["ok"], (b["op"], b["group"], v["label"])
            assert len(v["times_ms"]) == 2 and len(v["ptr_mod256_by_rank"]) == 4
            if b["sweep"] == "offset":
                es = NA.elem_size(b["op"])
                assert v["ptr_mod256_by_rank"][0] == [v["off_in"] * es, v["off_out"] * es]
    assert (tmp_path / "align_cpu.md").read_text().count("| r0 |") >= 1



def _trace(tmp_path):
    """Layout as on the node: compute stream 7, NCCL's internal stream 19, dz's cs stream 20."""
    ev = [{"ph": "X", "cat": "user_annotation", "name": "ProfilerStep#1", "ts": 0, "dur": 100, "tid": 1},
          {"ph": "X", "cat": "user_annotation", "name": "ProfilerStep#2", "ts": 100, "dur": 100, "tid": 1},
          {"ph": "X", "cat": "user_annotation", "name": "dz_ag_root-h.2", "ts": 50, "dur": 2, "tid": 1},
          {"ph": "X", "cat": "user_annotation", "name": "dz_rs_h.1", "ts": 106, "dur": 3, "tid": 2},
          {"ph": "X", "cat": "gpu_user_annotation", "name": "dz_ag_h.3-h.6", "ts": 144, "dur": 8, "tid": 19}]
    corr = [0]

    def k(name, a, b, launch_ts, tid, stream):
        corr[0] += 1
        if launch_ts is not None:
            ev.append({"ph": "X", "cat": "cuda_driver", "name": "cuLaunchKernelEx", "ts": launch_ts, "dur": 1,
                       "tid": tid, "args": {"correlation": corr[0]}})
        ev.append({"ph": "X", "cat": "kernel", "name": name, "ts": a, "dur": b - a, "tid": stream,
                   "args": {"correlation": corr[0] if launch_ts is not None else -1, "stream": stream}})
    k("ncclDevKernel_AllGather_RING_LL", 100, 130, 51, 1, 19)  # optimizer of step 0, runs into step 1
    k("volta_h884gemm_fwd", 102, 110, 101, 1, 7)               # step 1 forward
    k("volta_h884gemm_bwd", 110, 115, 105, 2, 7)               # step 1 backward
    k("vectorized_elementwise_kernel_div", 115, 116, 106, 2, 20)  # dz_rs_h.1 on cs: ready 115 (gemm), not queued
    k("ncclDevKernel_ReduceScatter_Sum_f16_RING_LL", 130, 140, 107, 2, 19)  # ready 116 (div), queued 116-130
    k("ncclDevKernel_AllGather_RING_LL", 145, 150, None, None, 19)  # no launch record: tagged by gpu annotation
    k("ncclDevKernel_AllGather_RING_LL", 160, 162, None, None, 19)  # untagged: counted by name
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"traceEvents": ev}))
    return str(p)


